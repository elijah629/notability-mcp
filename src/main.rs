mod config;
mod corpus;
mod model;
mod optim;
mod relast;
mod render;
mod runtime;
mod training;

use anyhow::{Context, Result, bail, ensure};
use config::{Config, Stage};

const USAGE: &str = "\
Usage: nix run .#pipeline -- <action>

  device     Show the selected ROCm device
  prepare    Build the MathWriting database
  inspect    Show database statistics
  train_vae  Train the trajectory autoencoder
  train_dit  Train the latent diffusion model
  evaluate   Measure held-out losses
  sample     Generate SVG ink from LaTeX

All pipeline settings come from diffmath.toml.";

enum Action {
    Device,
    Prepare,
    Inspect,
    TrainVae,
    TrainDit,
    Evaluate,
    Sample,
}

impl Action {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "device" => Self::Device,
            "prepare" => Self::Prepare,
            "inspect" => Self::Inspect,
            "train_vae" => Self::TrainVae,
            "train_dit" => Self::TrainDit,
            "evaluate" => Self::Evaluate,
            "sample" => Self::Sample,
            _ => bail!("unknown action {name:?}\n\n{USAGE}"),
        })
    }
}

fn run() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let name = args.next().with_context(|| USAGE)?;
    ensure!(args.next().is_none(), "expected one action\n\n{USAGE}");
    if name == "--help" || name == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let action = Action::parse(name.to_str().context("action must be valid UTF-8")?)?;
    let settings = Config::read()?;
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
        Action::TrainVae => training::train(&settings, Stage::Vae)?,
        Action::TrainDit => training::train(&settings, Stage::Dit)?,
        Action::Evaluate => training::evaluate(&settings)?,
        Action::Sample => training::sample(&settings)?,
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
