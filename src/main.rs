mod cache;
mod checkpoint;
mod config;
mod corpus;
mod hip_graph;
mod model;
mod optim;
mod relast;
mod render;
mod run_log;
mod runtime;
mod training;

use std::{ffi::OsString, path::PathBuf, str::FromStr};

use anyhow::{Context, Result, bail, ensure};
use config::{Config, Stage};
use training::SampleRequest;

const USAGE: &str = "\
Usage: nix run .#pipeline -- [--config PATH] <action>

  device     Show the selected ROCm device
  prepare    Build the MathWriting database
  inspect    Show database statistics
  train_vae [--resume]  Train the trajectory autoencoder
  train_dit [--resume]  Train the latent diffusion model
  finetune_dit [--resume]  Adapt a trained DiT to your handwriting
  evaluate   Measure held-out losses
  sample '<latex>' [options]  Generate SVG ink from LaTeX

Config selection: --config PATH, then DIFFMATH_CONFIG, then diffmath.toml.";

const FINETUNE_USAGE: &str = "\
Usage: nix run .#pipeline -- --config diffmath-personal.toml finetune_dit [--resume]

Set [data] to your prepared handwriting corpus and [finetune].base_checkpoint
to a trained DiT run directory or checkpoint file. Adjust steps, batch_size,
and learning_rate_scale in [finetune]. Checkpoints are saved to [finetune].run.
Use --resume to continue the personal run from its own checkpoint.";

const SAMPLE_USAGE: &str = "\
Usage: nix run .#pipeline -- sample '<latex>' [options]

  --checkpoint PATH          Override the configured DiT or personal run
  --svg PATH                 SVG output (default: sample.svg beside the checkpoint)
  --json PATH                Also write stroke data to a new JSON file
  --seed N                   Reuse a seed (default: random)
  --steps N                  DDIM sampling steps (default: 64)
  --points N                 Force the point count (default: predict it)
  --guidance N               Classifier-free guidance scale (default: 2)
  --length-variation N       Variation in predicted length (default: 0.6)
  --pen-threshold N          Stroke-break probability threshold (default: 0.5)
  --padding N                SVG viewbox padding (default: 0.055)
  --pen-width N              SVG stroke width (default: 0.012)
  -h, --help                 Show this help";

enum Action {
    Device,
    Prepare,
    Inspect,
    Train(Stage, bool),
    Finetune(bool),
    Evaluate,
    Sample(String, SampleRequest),
    Help(&'static str),
}

impl Action {
    fn parse(name: &str, mut args: impl Iterator<Item = OsString>) -> Result<Self> {
        let action = match name {
            "device" => Self::Device,
            "prepare" => Self::Prepare,
            "inspect" => Self::Inspect,
            "train_vae" | "train_dit" => {
                let stage = if name == "train_vae" {
                    Stage::Vae
                } else {
                    Stage::Dit
                };
                let resume = match args.next().as_deref() {
                    None => false,
                    Some(flag) if flag == "--resume" => true,
                    _ => bail!("Usage: nix run .#pipeline -- {name} [--resume]"),
                };
                Self::Train(stage, resume)
            }
            "finetune_dit" | "finetune-dit" => match args.next().as_deref() {
                None => Self::Finetune(false),
                Some(flag) if flag == "--resume" => Self::Finetune(true),
                Some(flag) if flag == "--help" || flag == "-h" => Self::Help(FINETUNE_USAGE),
                _ => bail!("{FINETUNE_USAGE}"),
            },
            "evaluate" => Self::Evaluate,
            "sample" => return Self::parse_sample(args),
            "-h" | "--help" => Self::Help(USAGE),
            _ => bail!("unknown action {name:?}\n\n{USAGE}"),
        };
        ensure!(args.next().is_none(), "unexpected argument\n\n{USAGE}");
        Ok(action)
    }

    fn parse_sample(mut args: impl Iterator<Item = OsString>) -> Result<Self> {
        let mut latex = None;
        let mut request = SampleRequest::default();
        let mut options = true;
        while let Some(arg) = args.next() {
            let arg = arg
                .into_string()
                .map_err(|_| anyhow::anyhow!("LaTeX and option names must be valid UTF-8"))?;
            if options && matches!(arg.as_str(), "-h" | "--help") {
                return Ok(Self::Help(SAMPLE_USAGE));
            }
            if options && arg == "--" {
                options = false;
                continue;
            }
            if options && arg.starts_with("--") {
                let (flag, inline) = arg
                    .split_once('=')
                    .map_or((arg.as_str(), None), |(flag, value)| (flag, Some(value)));
                let mut value = || {
                    inline
                        .map(OsString::from)
                        .or_else(|| args.next())
                        .filter(|value| {
                            !value.is_empty()
                                && (inline.is_some() || !value.as_encoded_bytes().starts_with(b"--"))
                        })
                        .with_context(|| format!("{flag} requires a value"))
                };
                match flag {
                    "--checkpoint" => request.checkpoint = Some(value()?.into()),
                    "--svg" => request.svg = Some(value()?.into()),
                    "--json" => request.json = Some(value()?.into()),
                    "--seed" => request.seed = Some(sample_number(flag, value()?)?),
                    "--steps" => request.steps = sample_number(flag, value()?)?,
                    "--points" => request.points = Some(sample_number(flag, value()?)?),
                    "--guidance" => request.guidance = sample_number(flag, value()?)?,
                    "--length-variation" => request.length_variation = sample_number(flag, value()?)?,
                    "--pen-threshold" => request.pen_threshold = sample_number(flag, value()?)?,
                    "--padding" => request.padding = sample_number(flag, value()?)?,
                    "--pen-width" => request.pen_width = sample_number(flag, value()?)?,
                    _ => bail!("unknown sample option {flag:?}\n\n{SAMPLE_USAGE}"),
                }
            } else {
                ensure!(
                    latex.is_none(),
                    "pass one quoted LaTeX formula\n\n{SAMPLE_USAGE}"
                );
                ensure!(!arg.trim().is_empty(), "LaTeX is empty\n\n{SAMPLE_USAGE}");
                latex = Some(arg);
            }
        }
        Ok(Self::Sample(latex.context(SAMPLE_USAGE)?, request))
    }
}

fn sample_number<T: FromStr>(flag: &str, value: OsString) -> Result<T> {
    value
        .to_str()
        .and_then(|value| value.parse().ok())
        .with_context(|| format!("{flag} has an invalid number {value:?}"))
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut name = args.next().with_context(|| USAGE)?;
    let config_path = if name == "--config" {
        let path = args
            .next()
            .filter(|path| !path.is_empty() && !path.as_encoded_bytes().starts_with(b"--"))
            .context("--config requires a path")?;
        name = args.next().with_context(|| USAGE)?;
        Some(PathBuf::from(path))
    } else {
        None
    };
    let action = Action::parse(name.to_str().context("action must be valid UTF-8")?, args)?;
    match &action {
        Action::Help(usage) => {
            println!("{usage}");
            return Ok(());
        }
        _ => {}
    }
    let settings = Config::read(config_path)?;
    match action {
        Action::Prepare => {
            let data = &settings.data;
            data.validate_prepare()?;
            let metadata = corpus::prepare(
                &data.archive,
                &data.database,
                &data.prepare_splits,
                data.prepare_limit_per_split,
                data.max_points,
                data.max_tokens,
                data.point_spacing,
            )?;
            print_metadata(&metadata)?;
        }
        Action::Inspect => print_metadata(&corpus::metadata(&settings.data.database)?)?,
        Action::Device => {
            let gpu = runtime::rocm(&settings.runtime)?;
            println!(
                "{}  ({} visible)",
                gpu.description(),
                gpu.visible
            );
        }
        Action::Train(stage, resume) => training::train(&settings, stage, resume)?,
        Action::Finetune(resume) => training::finetune(settings, resume)?,
        Action::Evaluate => training::evaluate(&settings)?,
        Action::Sample(latex, request) => training::sample(&settings, &latex, &request)?,
        Action::Help(_) => unreachable!(),
    }
    Ok(())
}

fn print_metadata(metadata: &corpus::Metadata) -> Result<()> {
    let mut value = serde_json::to_value(metadata)?;
    if let Some(frequencies) = value
        .get_mut("frequencies")
        .and_then(serde_json::Value::as_object_mut)
    {
        for counts in frequencies.values_mut() {
            let count = counts.as_object().map_or(0, serde_json::Map::len);
            *counts = serde_json::json!(count);
        }
    }
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("diffmath: {error:#}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn finetune_command_distinguishes_start_resume_and_help() -> Result<()> {
        let parse = |args: &[&str]| {
            Action::parse("finetune_dit", args.iter().copied().map(OsString::from))
        };
        assert!(matches!(parse(&[])?, Action::Finetune(false)));
        assert!(matches!(parse(&["--resume"])?, Action::Finetune(true)));
        assert!(matches!(parse(&["--help"])?, Action::Help(FINETUNE_USAGE)));
        assert!(parse(&["--resume", "--unknown"]).is_err());
        Ok(())
    }

    #[test]
    fn sample_flags_preserve_quoted_latex_and_override_defaults() -> Result<()> {
        let latex = r"\frac{x + 1}{2}";
        let args = [
            "--checkpoint", "weights/latest.ot", "--seed=42", "--steps", "16", latex, "--points",
            "65", "--guidance", "1.5", "--length-variation", "0", "--pen-threshold", "0.4",
            "--padding", "0.1", "--pen-width", "0.02", "--svg", "out dir/fraction.svg", "--json",
            "out dir/fraction.json",
        ];
        let Action::Sample(formula, request) = Action::parse("sample", args.into_iter().map(Into::into))? else {
            panic!("expected a sampling request");
        };
        assert_eq!(formula, latex);
        assert_eq!(request.checkpoint.as_deref(), Some(Path::new("weights/latest.ot")));
        assert_eq!(request.svg.as_deref(), Some(Path::new("out dir/fraction.svg")));
        assert_eq!(request.json.as_deref(), Some(Path::new("out dir/fraction.json")));
        assert_eq!(request.seed, Some(42));
        assert_eq!(request.steps, 16);
        assert_eq!(request.points, Some(65));
        assert_eq!(request.guidance, 1.5);
        assert_eq!(request.length_variation, 0.);
        assert_eq!(request.pen_threshold, 0.4);
        assert_eq!(request.padding, 0.1);
        assert_eq!(request.pen_width, 0.02);
        Ok(())
    }
}
