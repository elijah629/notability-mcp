mod config;
mod corpus;
mod model;
mod optim;
mod relast;
mod render;
mod runtime;
mod training;

use anyhow::{Result, ensure};
use config::{Action, Config, Stage};

fn run() -> Result<()> {
    ensure!(
        std::env::args_os().len() == 1,
        "edit diffmath.toml to select the action and settings"
    );
    let settings = Config::read()?;
    match settings.action {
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
            let (_, bf16) = runtime::rocm(&settings.runtime)?;
            println!(
                "ROCm device {} (of {} visible), {}",
                settings.runtime.gpu_index,
                tch::Cuda::device_count(),
                if bf16 { "BF16 autocast" } else { "FP32" }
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
