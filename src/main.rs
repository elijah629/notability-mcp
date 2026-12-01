mod cache;
mod config;
mod corpus;
mod model;
mod optim;
mod relast;
mod render;
mod run_log;
mod runtime;
mod training;

use std::ffi::OsString;

use anyhow::{Context, Result, bail, ensure};
use config::{Config, Stage};

const USAGE: &str = "\
Usage: nix run .#pipeline -- <action>

  device     Show the selected ROCm device
  prepare    Build the MathWriting database
  inspect    Show database statistics
  train_vae [--resume]  Train the trajectory autoencoder
  train_dit [--resume]  Train the latent diffusion model
  evaluate   Measure held-out losses
  sample '<latex>'  Generate SVG ink from LaTeX

Pipeline settings come from diffmath.toml.";

const SAMPLE_USAGE: &str = "Usage: nix run .#pipeline -- sample '<latex>'";

enum Action {
    Device,
    Prepare,
    Inspect,
    Train(Stage, bool),
    Evaluate,
    Sample(String),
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
            "evaluate" => Self::Evaluate,
            "sample" => {
                let latex = args.next().context(SAMPLE_USAGE)?;
                match latex.to_str().context("LaTeX must be valid UTF-8")? {
                    "-h" | "--help" => Self::Help(SAMPLE_USAGE),
                    value if value.trim().is_empty() => bail!("LaTeX is empty\n\n{SAMPLE_USAGE}"),
                    value => Self::Sample(value.to_owned()),
                }
            }
            "-h" | "--help" => Self::Help(USAGE),
            _ => bail!("unknown action {name:?}\n\n{USAGE}"),
        };
        let usage = if name == "sample" {
            SAMPLE_USAGE
        } else {
            USAGE
        };
        ensure!(args.next().is_none(), "unexpected argument\n\n{usage}");
        Ok(action)
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let name = args.next().with_context(|| USAGE)?;
    let action = Action::parse(name.to_str().context("action must be valid UTF-8")?, args)?;
    if let Action::Help(usage) = action {
        println!("{usage}");
        return Ok(());
    }
    let mut settings = Config::read()?;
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
                tch::Cuda::device_count()
            );
        }
        Action::Train(stage, resume) => {
            settings.training.resume |= resume;
            training::train(&settings, stage)?;
        }
        Action::Evaluate => training::evaluate(&settings)?,
        Action::Sample(latex) => training::sample(&settings, &latex)?,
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
