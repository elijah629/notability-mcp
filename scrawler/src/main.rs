mod ink;
mod layers;
mod tracer;
mod writer;

use anyhow::{Context, Result, bail, ensure};
use burn::prelude::Device;
use ink::{Line, Stroke};
use std::{env, fs, path::PathBuf, process::ExitCode};
use tracer::Tracer;
use writer::Writer;

const HELP: &str = "Scrawler · English online handwriting

Usage:
  scrawler generate --text TEXT --reference IMAGE [OPTIONS]
  scrawler trace --reference IMAGE [OPTIONS]

References:
  --reference PATH          Cropped JPEG, PNG, or WebP of one handwritten line
  --reference-strokes PATH  Reuse a line from trace's strokes.json (generate only)
  --reference-text TEXT     Optional transcription of the preceding reference
                            Repeat --reference or --reference-strokes for a sample set

Generation:
  --text TEXT               English text to write
  --text-file PATH          Read English text from a UTF-8 file with one line per output line
  --steps N                 Denoising steps from 2 to 100 (default 32)
  --attempts N              Candidates per line, ranked by recognition (default 2)

Common:
  --device cpu|rocm         Defaults to cpu when available
  --weights PATH            Prepared weights folder (also SCRAWLER_WEIGHTS)
  --output PATH             Output directory (default scrawler-output)
  --seed N                  Random seed (default 0)
  -h, --help                Show this help

Outputs: strokes.json (ordered xy paths separated at pen lifts) and line.svg.
";

enum Sample {
    Photo(PathBuf),
    Strokes(PathBuf),
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("scrawler: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        print!("{HELP}");
        return Ok(());
    };
    if command == "-h" || command == "--help" {
        print!("{HELP}");
        return Ok(());
    }
    let generate = command == "generate";
    ensure!(
        generate || command == "trace",
        "unknown command {:?}; see --help",
        command
    );
    let mut samples: Vec<(Sample, Option<String>)> = Vec::new();
    let mut text = None;
    let mut weights = env::var_os("SCRAWLER_WEIGHTS").map(PathBuf::from);
    let mut output = PathBuf::from("scrawler-output");
    let mut backend = if cfg!(feature = "cpu") { "cpu" } else { "rocm" }.to_owned();
    let mut seed = 0_u64;
    let mut steps = 32;
    let mut attempts = 2;
    while let Some(flag) = args.next() {
        let flag = flag.to_str().context("option must be valid UTF-8")?;
        if flag == "--help" || flag == "-h" {
            print!("{HELP}");
            return Ok(());
        }
        let value = args
            .next()
            .with_context(|| format!("missing value for {flag}"))?;
        let utf8 = || {
            value
                .to_str()
                .with_context(|| format!("{flag} requires valid UTF-8"))
        };
        match flag {
            "--reference" => samples.push((Sample::Photo(value.into()), None)),
            "--reference-strokes" if generate => {
                samples.push((Sample::Strokes(value.into()), None))
            }
            "--reference-text" => {
                let (_, text) = samples
                    .last_mut()
                    .context("--reference-text follows a reference")?;
                ensure!(text.is_none(), "reference already has a transcription");
                *text = Some(utf8()?.to_owned());
            }
            "--text" | "--text-file" if generate => {
                ensure!(text.is_none(), "provide a single --text or --text-file");
                text = Some(if flag == "--text" {
                    utf8()?.to_owned()
                } else {
                    fs::read_to_string(&value).with_context(|| format!("read {value:?}"))?
                });
            }
            "--steps" if generate => steps = utf8()?.parse().context("invalid --steps")?,
            "--attempts" if generate => attempts = utf8()?.parse().context("invalid --attempts")?,
            "--seed" => seed = utf8()?.parse().context("invalid --seed")?,
            "--device" => backend = utf8()?.to_owned(),
            "--weights" => weights = Some(value.into()),
            "--output" => output = value.into(),
            _ => bail!("unknown option {flag} for {command:?}; see --help"),
        }
    }
    ensure!(
        !samples.is_empty(),
        "provide at least one --reference image"
    );
    ensure!(
        (2..=100).contains(&steps),
        "--steps must be between 2 and 100"
    );
    ensure!(
        (1..=16).contains(&attempts),
        "--attempts must be between 1 and 16"
    );
    let lines: Vec<_> = text
        .as_deref()
        .unwrap_or("")
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    ensure!(
        !generate || !lines.is_empty(),
        "provide --text or --text-file with English text"
    );
    let device = select_device(&backend)?;
    let weights = weights.unwrap_or_else(|| {
        ["scrawler/weights", "weights"]
            .into_iter()
            .map(PathBuf::from)
            .find(|dir| dir.join("writer.safetensors").exists())
            .unwrap_or_else(|| PathBuf::from("scrawler/weights"))
    });
    let tracer = samples
        .iter()
        .any(|(sample, _)| matches!(sample, Sample::Photo(_)))
        .then(|| Tracer::open(&weights, &device))
        .transpose()
        .context("load photo weights (run scrawler/prepare_weights.py or set --weights)")?;
    let mut references = Vec::new();
    for (i, (sample, transcription)) in samples.into_iter().enumerate() {
        match sample {
            Sample::Photo(path) => {
                eprintln!("Tracing {}", path.display());
                let strokes = tracer
                    .as_ref()
                    .unwrap()
                    .image(&path, seed.wrapping_add(i as u64))
                    .with_context(|| format!("trace {}", path.display()))?;
                eprintln!(
                    "Traced {} strokes and {} points",
                    strokes.len(),
                    strokes.iter().map(Vec::len).sum::<usize>()
                );
                references.push((strokes, transcription));
            }
            Sample::Strokes(path) => {
                let data = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
                let parsed: Vec<Line> =
                    serde_json::from_slice(&data).context("read strokes.json")?;
                ensure!(
                    parsed.len() == 1,
                    "{} needs one line of strokes",
                    path.display()
                );
                let line = parsed.into_iter().next().unwrap();
                references.push((
                    line.strokes,
                    transcription.or(Some(line.text).filter(|s| !s.is_empty())),
                ));
            }
        }
    }
    drop(tracer);
    let output_lines = if generate {
        eprintln!(
            "Loading English writer and encoding {} reference(s)",
            references.len()
        );
        let writer = Writer::load(&weights, &device)
            .context("load English weights (run scrawler/prepare_weights.py or set --weights)")?;
        let reference = writer.reference(&references)?;
        lines
            .into_iter()
            .enumerate()
            .map(|(i, text)| {
                eprintln!("Generating line {} with {steps} denoising steps", i + 1);
                writer.generate(
                    text,
                    &reference,
                    seed.wrapping_add(i as u64),
                    steps,
                    attempts,
                )
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        references
            .into_iter()
            .map(|(strokes, text): (Vec<Stroke>, _)| Line {
                text: text.unwrap_or_default(),
                strokes,
                character_error_rate: None,
            })
            .collect()
    };
    ink::write(&output, &output_lines)?;
    println!("{}", output.join("strokes.json").display());
    println!("{}", output.join("line.svg").display());
    Ok(())
}

fn select_device(name: &str) -> Result<Device> {
    match name {
        #[cfg(feature = "cpu")]
        "cpu" => Ok(Device::flex()),
        #[cfg(feature = "rocm")]
        "rocm" => Device::enumerate(burn::tensor::DeviceType::Rocm)
            .into_vec()
            .into_iter()
            .next()
            .context("no ROCm device found"),
        name if matches!(name, "cpu" | "rocm") => {
            bail!("rebuild Scrawler with the {name} Cargo feature")
        }
        _ => bail!("unknown device {name:?}; expected cpu or rocm"),
    }
}
