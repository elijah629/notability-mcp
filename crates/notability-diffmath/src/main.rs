mod cache;
mod checkpoint;
mod config;
mod corpus;
mod hip_graph;
mod model;
mod profile;
mod optim;
mod relast;
mod render;
mod run_log;
mod runtime;
mod sampling;
#[path = "training/timing.rs"]
mod timing;
mod training;
mod terminal;

use std::{ffi::OsString, path::PathBuf};

use anyhow::{Context, Result, bail, ensure};
use config::{Config, Stage};

const USAGE: &str = "\
Usage: nix run .#notability-train -- <action>

  device     Show the selected ROCm device
  datasets   List available dataset archives
  import --sets a,b   Import archives directly to binary SQLite (CPU only)
  status RUN Show saved step and checkpoint provenance (no GPU)
  model vae <operation>        Train, resume, evaluate, or inspect the adaptive VAE
  model dit <operation>        Train or resume DiT with a timed adaptive VAE
  model --help                 Model command reference
  prepare --sets a,b   Build the selected combined corpus
  inspect --sets a,b [--vocab PATH]   Show full combined corpus statistics
  inspect_json --sets a,b [--vocab PATH]  Export full statistics as JSON
  vocab --sets a,b [--vocab PATH]     Export observed training tokens as a JSON array
  export-inference RUN  Package trained DiT and VAE weights

The trainer uses built-in defaults.
Relative paths are based at library/ml/diffmath when that directory exists.";

const MODEL_USAGE: &str = "\
Usage: notability-train model <vae|dit> <operation>

Use model vae --help or model dit --help.";

const DIT_USAGE: &str = "\
Usage: notability-train model dit <operation>

  train --vae CHECKPOINT [--size compact|diffmath] [--batch-size N] [--accumulation-steps N]\n    [--steps N] [--raw-latents] [--train-length-features] [--sample-every N] [--no-cache] [--cpu]
  resume RUN [--steps N] [--sample-every N] [--no-cache] [--cpu]
  status RUN
  migrate RUN --sets NAME[,NAME...] [--vocab PATH]

The VAE checkpoint selects the training corpus. Batch size is per microbatch.
Steps are total optimizer updates; training is uncapped by default.";

const ADAPTIVE_USAGE: &str = "\
Usage: notability-train model vae <operation>

  train --sets NAME[,NAME...] [--batch-size N] [--steps N] [--device-packing] [--cpu]
  resume RUN [--steps N] [--device-packing] [--cpu]
  evaluate CHECKPOINT [--split valid|test] [--max-batches N] [--cpu]
  status RUN
  migrate RUN --sets NAME[,NAME...] [--vocab PATH]

Steps are total optimizer updates. Training is uncapped by default.";

enum DitOperation {
    Train {
        vae: PathBuf,
        batch_size: Option<usize>,
        accumulation: Option<usize>,
        size: config::DitSize,
        raw_latents: bool,
        train_length_features: bool,
    },
    Resume(PathBuf),
}

enum AdaptiveOperation {
    Train { sets: Vec<String>, steps: Option<usize>, batch_size: Option<usize> },
    Resume { run: PathBuf, steps: Option<usize> },
    Evaluate { checkpoint: PathBuf, split: Option<String>, max_batches: Option<usize> },
}

fn parse_sets(value: OsString) -> Result<Vec<String>> {
    let value = value.into_string().map_err(|_| anyhow::anyhow!("dataset names must be UTF-8"))?;
    let names: Vec<_> = value.split(',').map(|s| {
        let name = s.trim();
        if name == "crohme" { "crohme23".to_owned() } else { name.to_owned() }
    }).collect();
    ensure!(names.iter().all(|s| !s.is_empty()), "empty dataset name");
    let unique: std::collections::HashSet<_> = names.iter().collect();
    ensure!(unique.len() == names.len(), "duplicate dataset name");
    Ok(names)
}

fn generated_run(stage: Stage, names: &[String]) -> Result<PathBuf> {
    let mut names = names.to_vec();
    names.sort();
    let timestamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_millis();
    let sets = names.join("-");
    let sets: String = sets.chars().take(64).collect();
    std::fs::create_dir_all("runs")?;
    // Reserve the directory atomically, even when multiple processes launch together.
    for suffix in 0..1000 {
        let run = PathBuf::from(format!("runs/{}-base-{sets}-{timestamp}-{suffix}", stage.name()));
        match std::fs::create_dir(&run) {
            Ok(()) => return Ok(run),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
    bail!("could not allocate a unique run directory")
}

enum Action {
    Device,
    Datasets,
    Status(PathBuf),
    ModelStatus(Stage, PathBuf),
    Migrate(Stage, PathBuf, Vec<String>, Option<PathBuf>),
    Adaptive(AdaptiveOperation, bool, bool),
    Dit(DitOperation, Option<usize>, bool, bool, Option<usize>),
    SelectedCorpus(String, Vec<String>, Option<PathBuf>),
    ExportInference(PathBuf),
    Help(&'static str),
}

fn parse_corpus_flags(mut args: impl Iterator<Item = OsString>) -> Result<(Vec<String>, Option<PathBuf>)> {
    let mut sets = None;
    let mut vocab = None;
    while let Some(arg) = args.next() {
        let text = arg.to_str().context("option must be UTF-8")?;
        let (flag, inline) = text.split_once('=').map_or((text, None), |(f,v)| (f, Some(v)));
        let value = inline.map(OsString::from).or_else(|| args.next())
            .filter(|v| !v.is_empty() && !v.as_encoded_bytes().starts_with(b"--"))
            .with_context(|| format!("{flag} requires a value"))?;
        match flag {
            "--sets" if sets.is_none() => sets = Some(parse_sets(value)?),
            "--vocab" if vocab.is_none() => vocab = Some(PathBuf::from(value)),
            _ => bail!("unknown or repeated option {flag}"),
        }
    }
    Ok((sets.context("--sets NAME[,NAME...] is required")?, vocab))
}

impl Action {
    fn parse(name: &str, mut args: impl Iterator<Item = OsString>) -> Result<Self> {
        let action = match name {
            "device" => Self::Device,
            "datasets" => Self::Datasets,
            "status" => Self::Status(args.next().context("status requires a run directory or checkpoint")?.into()),
            "import" | "prepare" | "inspect" | "inspect_json" | "vocab" => {
                let (sets, vocab) = parse_corpus_flags(args)?;
                ensure!(name != "import" || vocab.is_none(), "import is unfiltered; use prepare or inspect with --vocab");
                return Ok(Self::SelectedCorpus(name.into(), sets, vocab));
            }
            "model" => return Self::parse_model(args),
            "export-inference" => Self::ExportInference(
                args.next().context("export-inference requires a run or checkpoint")?.into(),
            ),
            "-h" | "--help" => Self::Help(USAGE),
            _ => bail!("unknown action {name:?}\n\n{USAGE}"),
        };
        ensure!(args.next().is_none(), "unexpected argument\n\n{USAGE}");
        Ok(action)
    }

    fn parse_adaptive(mut args: impl Iterator<Item = OsString>) -> Result<Self> {
        let operation = args.next().context(ADAPTIVE_USAGE)?;
        let operation = operation.to_str().context("operation must be UTF-8")?;
        let mut rest: Vec<_> = args.collect();
        if matches!(operation, "--help" | "-h") || rest.iter().any(|arg| arg == "--help" || arg == "-h") {
            return Ok(Self::Help(ADAPTIVE_USAGE));
        }
        let path = match operation {
            "train" => None,
            "resume" | "evaluate" | "status" | "migrate" => {
                ensure!(!rest.is_empty() && !rest[0].is_empty() && !rest[0].as_encoded_bytes().starts_with(b"--"),
                    "expected a run/checkpoint path");
                Some(PathBuf::from(rest.remove(0)))
            }
            _ => bail!("{ADAPTIVE_USAGE}"),
        };
        let mut cpu = false;
        let mut sets = None;
        let mut steps = None;
        let mut batch_size = None;
        let mut device_packing = false;
        let mut split = None;
        let mut max_batches = None;
        let mut rest = rest.into_iter();
        if operation == "status" {
            ensure!(rest.len() == 0, "unexpected status argument");
            return Ok(Self::ModelStatus(Stage::AdaptiveVae, path.unwrap()));
        }
        if operation == "migrate" {
            let (sets, vocab) = parse_corpus_flags(rest)?;
            return Ok(Self::Migrate(Stage::AdaptiveVae, path.unwrap(), sets, vocab));
        }
        while let Some(arg) = rest.next() {
            let option = arg.to_str().context("option must be UTF-8")?;
            if option == "--cpu" {
                ensure!(!cpu, "repeated --cpu");
                cpu = true;
                continue;
            }
            if option == "--device-packing" {
                ensure!(operation != "evaluate" && !device_packing, "unexpected or repeated --device-packing");
                device_packing = true;
                continue;
            }
            let (flag, inline) = option.split_once('=').map_or((option, None), |(flag, value)| (flag, Some(value)));
            let value = inline.map(OsString::from).or_else(|| rest.next())
                .filter(|value| !value.is_empty() && !value.as_encoded_bytes().starts_with(b"--"))
                .with_context(|| format!("{flag} requires a value"))?;
            let positive = || -> Result<usize> {
                let value = value.to_str().context("limit must be UTF-8")?.parse()?;
                ensure!(value > 0, "{flag} must be positive");
                Ok(value)
            };
            match flag {
                "--sets" if operation == "train" && sets.is_none() => sets = Some(parse_sets(value)?),
                "--steps" if operation != "evaluate" && steps.is_none() => steps = Some(positive()?),
                "--batch-size" if operation == "train" && batch_size.is_none() => {
                    let size = positive()?;
                    ensure!(size <= 32766, "--batch-size must be at most 32766");
                    batch_size = Some(size);
                }
                "--split" if operation == "evaluate" && split.is_none() => {
                    let value = value.into_string().map_err(|_| anyhow::anyhow!("split must be UTF-8"))?;
                    ensure!(matches!(value.as_str(), "valid" | "test"), "--split must be valid or test");
                    split = Some(value);
                }
                "--max-batches" if operation == "evaluate" && max_batches.is_none() => max_batches = Some(positive()?),
                _ => bail!("unknown or repeated option {flag} for {operation}"),
            }
        }
        let request = match operation {
            "train" => AdaptiveOperation::Train { sets: sets.context("--sets is required")?, steps, batch_size },
            "resume" => AdaptiveOperation::Resume { run: path.unwrap(), steps },
            "evaluate" => AdaptiveOperation::Evaluate { checkpoint: path.unwrap(), split, max_batches },
            _ => unreachable!(),
        };
        Ok(Self::Adaptive(request, cpu, device_packing))
    }

    fn parse_model(mut args: impl Iterator<Item = OsString>) -> Result<Self> {
        let stage = match args.next().as_deref().and_then(|s| s.to_str()) {
            Some("vae") => return Self::parse_adaptive(args),
            Some("dit") => Stage::Dit,
            Some("--help" | "-h") => return Ok(Self::Help(MODEL_USAGE)),
            _ => bail!("{MODEL_USAGE}"),
        };
        let operation = args.next().context(DIT_USAGE)?;
        let operation = operation.to_str().context("operation must be UTF-8")?;
        if matches!(operation, "--help" | "-h") { return Ok(Self::Help(DIT_USAGE)); }
        let mut rest: Vec<OsString> = args.collect();
        if rest.iter().any(|arg| arg == "--help" || arg == "-h") {
            return Ok(Self::Help(DIT_USAGE));
        }
        let take_path = |rest: &mut Vec<OsString>| -> Result<PathBuf> {
            ensure!(!rest.is_empty() && !rest[0].is_empty() && !rest[0].as_encoded_bytes().starts_with(b"--"), "expected a run/checkpoint path");
            Ok(rest.remove(0).into())
        };
        if operation == "status" {
            let run = take_path(&mut rest)?;
            ensure!(rest.is_empty(), "unexpected status argument");
            return Ok(Self::ModelStatus(stage, run));
        }
        if operation == "migrate" {
            let run = take_path(&mut rest)?;
            let (sets, vocab) = parse_corpus_flags(rest.into_iter())?;
            return Ok(Self::Migrate(stage, run, sets, vocab));
        }
        ensure!(matches!(operation, "train" | "resume"), "unknown model operation {operation:?}");
        let run = if operation == "resume" { Some(take_path(&mut rest)?) } else { None };
        let mut vae = None;
        let mut steps = None;
        let mut batch_size = None;
        let mut cpu = false;
        let mut no_cache = false;
        let mut train_length_features = false;
        let mut size = None;
        let mut raw_latents = false;
        let mut accumulation = None;
        let mut sample_every = None;
        let mut rest = rest.into_iter();
        while let Some(arg) = rest.next() {
            let option = arg.to_str().context("option must be UTF-8")?;
            match option {
                "--cpu" if !cpu => { cpu = true; continue; }
                "--no-cache" if !no_cache => { no_cache = true; continue; }
                "--raw-latents" if run.is_none() && !raw_latents => { raw_latents = true; continue; }
                "--train-length-features" if run.is_none() && !train_length_features => {
                    train_length_features = true;
                    continue;
                }
                _ => {}
            }
            let (flag, inline) = option.split_once('=').map_or((option, None), |(flag, value)| (flag, Some(value)));
            let value = inline.map(OsString::from).or_else(|| rest.next())
                .filter(|value| !value.is_empty() && !value.as_encoded_bytes().starts_with(b"--"))
                .with_context(|| format!("{flag} requires a value"))?;
            let positive = || -> Result<usize> {
                let value = value.to_str().context("limit must be UTF-8")?.parse()?;
                ensure!(value > 0, "{flag} must be positive");
                Ok(value)
            };
            match flag {
                "--vae" if run.is_none() && vae.is_none() => vae = Some(value.into()),
                "--size" if run.is_none() && size.is_none() => {
                    size = Some(match value.to_str() {
                        Some("compact") => config::DitSize::Compact,
                        Some("diffmath") => config::DitSize::DiffMath,
                        _ => bail!("--size must be compact or diffmath"),
                    });
                }
                "--accumulation-steps" if run.is_none() && accumulation.is_none() => accumulation = Some(positive()?),
                "--sample-every" if sample_every.is_none() => sample_every = Some(positive()?),
                "--steps" if steps.is_none() => steps = Some(positive()?),
                "--batch-size" if run.is_none() && batch_size.is_none() => {
                    let size = positive()?;
                    ensure!(size <= 32766, "--batch-size must be at most 32766");
                    batch_size = Some(size);
                }
                _ => bail!("unknown or repeated option {flag} for {operation}"),
            }
        }
        let request = match run {
            Some(run) => DitOperation::Resume(run),
            None => DitOperation::Train {
                vae: vae.context("--vae is required")?,
                batch_size,
                accumulation,
                size: size.unwrap_or_default(),
                raw_latents,
                train_length_features,
            },
        };
        Ok(Self::Dit(request, steps, cpu, no_cache, sample_every))
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let name = args.next().with_context(|| USAGE)?;
    let action = Action::parse(name.to_str().context("action must be valid UTF-8")?, args)?;
    match &action {
        Action::Help(usage) => {
            crate::term_out!("{usage}");
            return Ok(());
        }
        _ => {}
    }
    let training_dir = std::path::Path::new(config::TRAINING_DIR);
    if training_dir.is_dir() {
        std::env::set_current_dir(training_dir)?;
    }
    let mut settings = Config::default();
    settings.data.prepared_dir = Some("prepared".into());

    match action {
        Action::ExportInference(source) => {
            let output = std::path::Path::new("math.safetensors");
            training::export_inference(&source, output)?;
            crate::term_out!("Exported {}", output.canonicalize()?.display());
        }
        Action::Status(run) => training::status(&run)?,
        Action::ModelStatus(stage, run) => training::status_stage(&run, Some(stage))?,
        Action::Migrate(stage, run, sets, vocab) => {
            if vocab.is_some() { settings.data.vocab_file = vocab; }
            training::migrate(&settings, stage, &run, &sets)?;
        }
        Action::Datasets => {
            let root = &settings.data.dataset_dir;
            crate::term_out!("Datasets in {}:", root.display());
            if root.is_dir() {
                let mut names = Vec::new();
                for item in std::fs::read_dir(root)? {
                    let item = item?;
                    let name = item.file_name().to_string_lossy().into_owned();
                    if !name.starts_with('.') && !name.to_ascii_lowercase().contains("casia") && corpus::dataset_available(root, &name) {
                        names.push(name);
                    }
                }
                names.sort();
                for name in names { crate::term_out!("  {name}"); }
            } else { crate::term_out!("  none; place the native dataset archives under data/ first"); }
        }
        Action::Device => {
            let gpu = runtime::rocm(&settings.runtime)?;
            crate::term_out!(
                "{}  ({} visible)",
                gpu.description(),
                gpu.visible
            );
        }
        Action::SelectedCorpus(action, sets, vocab) => {
            if vocab.is_some() { settings.data.vocab_file = vocab; }
            if action == "import" {
                for path in corpus::import_selected(&settings.data, &sets)? {
                    crate::term_out!("Prepared: {}", path.display());
                    let meta = corpus::metadata(&path)?;
                    for line in meta.report_lines() { crate::term_out!("{line}"); }
                }
                return Ok(());
            }
            settings.data.database = corpus::prepare_selected(&settings.data, &sets)?;
            settings.data.train_splits = vec!["train".into()];
            match action.as_str() {
                "prepare" | "inspect" => {
                    crate::term_out!("Corpus: {}", settings.data.database.display());
                    let meta = if action == "inspect" {
                        corpus::inspection_metadata(&settings.data.database)?
                    } else {
                        corpus::metadata(&settings.data.database)?
                    };
                    let lines = if action == "inspect" { meta.detailed_report_lines() } else { meta.report_lines() };
                    for line in lines { crate::term_out!("{line}"); }
                }
                "inspect_json" => {
                    let meta = corpus::inspection_metadata(&settings.data.database)?;
                    println!("{}", serde_json::to_string_pretty(&meta)?);
                }
                "vocab" => {
                    let meta = corpus::metadata(&settings.data.database)?;
                    // JSON only on stdout so Nushell can pipe this directly to save.
                    let tokens = corpus::fit_vocabulary(&meta, &["train".into()])?;
                    println!("{}", serde_json::to_string_pretty(&tokens)?);
                }
                _ => unreachable!(),
            }
        }
        Action::Adaptive(request, cpu, device_packing) => {
            let stage = Stage::AdaptiveVae;
            settings.adaptive_vae.device_packing = device_packing;
            match request {
                AdaptiveOperation::Train { sets, steps, batch_size } => {
                    settings.data.validate_prepare()?;
                    settings.adaptive_vae.routing.validate()?;
                    settings.data.database = corpus::prepare_selected(&settings.data, &sets)?;
                    settings.data.train_splits = vec!["train".into()];
                    let run = generated_run(stage, &sets)?;
                    crate::term_out!("Run: {}", run.display());
                    settings.adaptive_vae.training.run = Some(run);
                    if steps.is_some() { settings.adaptive_vae.training.steps = steps; }
                    if let Some(batch_size) = batch_size { settings.adaptive_vae.training.batch_size = batch_size; }
                    training::train_adaptive(&settings, false, cpu)?;
                }
                AdaptiveOperation::Resume { run, steps } => {
                    if let Some(path) = training::checkpoint_corpus(&settings, &run, stage)? {
                        settings.data.database = path;
                    }
                    settings.data.train_splits = vec!["train".into()];
                    settings.adaptive_vae.training.run = Some(run);
                    if steps.is_some() { settings.adaptive_vae.training.steps = steps; }
                    training::train_adaptive(&settings, true, cpu)?;
                }
                AdaptiveOperation::Evaluate { checkpoint, split, max_batches } => {
                    if let Some(path) = training::checkpoint_corpus(&settings, &checkpoint, stage)? {
                        settings.data.database = path;
                    }
                    settings.evaluation.checkpoint = Some(checkpoint);
                    if let Some(split) = split { settings.evaluation.split = split; }
                    if max_batches.is_some() { settings.evaluation.max_batches = max_batches; }
                    training::evaluate_adaptive(&settings, cpu)?;
                }
            }
        }
        Action::Dit(request, steps, cpu, no_cache, sample_every) => {
            let (checkpoint, stage) = match &request {
                DitOperation::Train { vae, .. } => (vae, Stage::AdaptiveVae),
                DitOperation::Resume(run) => (run, Stage::Dit),
            };
            if let Some(path) = training::checkpoint_corpus(&settings, checkpoint, stage)? {
                settings.data.database = path;
            }
            settings.data.train_splits = vec!["train".into()];
            settings.dit.cache_latents = !no_cache;
            settings.dit.training.steps = steps;
            let resume = match request {
                DitOperation::Train { vae, batch_size, accumulation, size, raw_latents, train_length_features } => {
                    settings.dit.apply_size(size);
                    settings.dit.standardize_latents = !raw_latents;
                    if let Some(steps) = accumulation { settings.dit.accumulation_steps = steps; }
                    settings.dit.model.train_length_features = train_length_features;
                    let meta = corpus::metadata(&settings.data.database)?;
                    let sets: Vec<_> = meta.datasets.into_keys().collect();
                    let run = generated_run(Stage::Dit, &sets)?;
                    crate::term_out!("Run: {}", run.display());
                    settings.dit.training.run = Some(run);
                    settings.dit.vae_checkpoint = Some(vae);
                    if let Some(size) = batch_size { settings.dit.training.batch_size = size; }
                    false
                }
                DitOperation::Resume(run) => {
                    settings.dit.training.run = Some(run);
                    true
                }
            };
            if let Some(every) = sample_every { settings.dit.sampling.enable_fixed_probes(every); }
            training::train_dit(&settings, resume, cpu)?;
        }
        Action::Help(_) => unreachable!(),
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        crate::term_err!("diffmath: {error:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn inspection_commands_preserve_vocab_and_dataset_options() -> Result<()> {
        for action in ["inspect", "inspect_json", "vocab"] {
            let args = ["--vocab=vocab.json", "--sets", "mathwriting,hwrt"];
            let Action::SelectedCorpus(name, sets, vocab) = Action::parse(action, args.into_iter().map(OsString::from))? else {
                panic!("incorrect corpus command");
            };
            assert_eq!(name, action);
            assert_eq!(sets, vec!["mathwriting", "hwrt"]);
            assert_eq!(vocab.as_deref(), Some(Path::new("vocab.json")));
        }
        assert!(Action::parse("import", ["--sets", "hwrt", "--vocab", "vocab.json"].into_iter().map(OsString::from)).is_err());
        Ok(())
    }

    #[test]
    fn legacy_execution_is_unavailable() -> Result<()> {
        let parse = |args: &[&str]| Action::parse("model", args.iter().copied().map(OsString::from));
        assert!(matches!(parse(&["dit", "status", "runs/dit-old"])?, Action::ModelStatus(Stage::Dit, _)));
        assert!(parse(&["dit", "train", "--sets", "mathwriting"]).is_err());
        assert!(matches!(parse(&["dit", "resume", "runs/dit-test", "--steps=2"])?, Action::Dit(DitOperation::Resume(_), Some(2), false, false, None)));
        assert!(matches!(
            parse(&["dit", "train", "--vae=runs/adaptive-vae-test", "--batch-size=4", "--steps", "1", "--cpu", "--no-cache"])?,
            Action::Dit(DitOperation::Train { batch_size: Some(4), .. }, Some(1), true, true, None)
        ));
        assert!(parse(&["vae", "fine_tune", "runs/vae-old"]).is_err());
        assert!(Action::parse("train_vae", std::iter::empty()).is_err());
        assert!(parse(&["adaptive-vae", "train", "--sets", "mathwriting"]).is_err());
        Ok(())
    }

    #[test]
    fn dit_training_can_opt_into_shared_length_gradients() -> Result<()> {
        let parse = |args: &[&str]| Action::parse("model", args.iter().copied().map(OsString::from));
        assert!(matches!(
            parse(&["dit", "train", "--vae", "runs/vae", "--train-length-features"])?,
            Action::Dit(DitOperation::Train { train_length_features: true, .. }, None, false, false, None)
        ));
        assert!(parse(&["dit", "resume", "runs/dit", "--train-length-features"]).is_err());
        assert!(parse(&["dit", "train", "--vae", "runs/vae", "--train-length-features", "--train-length-features"]).is_err());
        Ok(())
    }

    #[test]
    fn full_dit_preserves_shape_and_cli_overrides() -> Result<()> {
        let parse = |args: &[&str]| Action::parse("model", args.iter().copied().map(OsString::from));
        assert!(matches!(
            parse(&["dit", "train", "--vae", "runs/vae", "--size=diffmath", "--batch-size=2", "--accumulation-steps=4", "--raw-latents", "--sample-every=1000"])?,
            Action::Dit(DitOperation::Train {
                size: config::DitSize::DiffMath, batch_size: Some(2), accumulation: Some(4), raw_latents: true, ..
            }, None, false, false, Some(1000))
        ));
        for option in ["--size=diffmath", "--accumulation-steps=4", "--raw-latents"] {
            assert!(parse(&["dit", "resume", "runs/dit", option]).is_err());
        }
        let mut dit = config::Dit::default();
        dit.apply_size(config::DitSize::DiffMath);
        dit.validate()?;
        dit.model.validate()?;
        assert_eq!((dit.model.width, dit.model.layers, dit.model.heads), (768, 16, 12));
        assert!(dit.model.dit_rope);
        Ok(())
    }

    #[test]
    fn adaptive_commands_allow_defaults_and_reject_weight_import() -> Result<()> {
        let parse = |args: &[&str]| Action::parse("model", args.iter().copied().map(OsString::from));
        assert!(matches!(
            parse(&["vae", "train", "--sets=crohme23", "--steps", "4", "--batch-size", "8", "--device-packing", "--cpu"])?,
            Action::Adaptive(AdaptiveOperation::Train { steps: Some(4), batch_size: Some(8), .. }, true, true)
        ));
        assert!(matches!(
            parse(&["vae", "evaluate", "runs/adaptive-vae-test", "--split=test", "--max-batches=2"])?,
            Action::Adaptive(AdaptiveOperation::Evaluate { max_batches: Some(2), .. }, false, false)
        ));
        assert!(matches!(parse(&["vae", "train", "--sets", "crohme23"])?,
            Action::Adaptive(AdaptiveOperation::Train { steps: None, .. }, false, false)));
        let mut training = Config::default().adaptive_vae.training;
        assert_eq!(training.step_limit(), None);
        training.steps = Some(4);
        assert_eq!(training.step_limit(), Some(4));
        assert!(parse(&["vae", "resume", "runs/adaptive-vae-test", "--steps", "0"]).is_err());
        assert!(parse(&["vae", "resume", "runs/adaptive-vae-test", "--batch-size", "8"]).is_err());
        assert!(parse(&["vae", "train", "--sets", "crohme23", "--steps", "4", "--vae-checkpoint", "old"]).is_err());
        assert!(parse(&["vae", "fine_tune", "old"]).is_err());
        Ok(())
    }

}
