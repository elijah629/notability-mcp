pub mod ink;
mod layers;
mod models;
mod math_scale;
mod tracer;
pub mod worksheet;
pub mod writer;

use anyhow::{Context, Result, bail, ensure};
use burn::prelude::Device;
use ink::{Line, Stroke};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tracer::Tracer;

pub use diffmath::Runner as Math;
pub use models::{Models, Style};

pub const ENGLISH_STEPS: usize = 16;
pub const MATH_STEPS: u32 = 32;

pub fn default_device() -> &'static str {
    if cfg!(feature = "metal") {
        "metal"
    } else if cfg!(feature = "rocm") {
        "rocm"
    } else {
        "cpu"
    }
}

pub enum Sample {
    Photo(PathBuf),
    Strokes(PathBuf),
}

pub type ReferenceLine = (Vec<Stroke>, Option<String>);

pub fn reference_lines(
    samples: Vec<(Sample, Option<String>)>,
    weights: &Path,
    device: &Device,
    seed: u64,
) -> Result<Vec<ReferenceLine>> {
    let tracer = samples
        .iter()
        .any(|(sample, _)| matches!(sample, Sample::Photo(_)))
        .then(|| Tracer::open(weights, device))
        .transpose()
        .context("load photo weights (see the Scrawler setup in the model deployment guide)")?;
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
    Ok(references)
}

pub fn select_device(name: &str) -> Result<Device> {
    match name {
        #[cfg(feature = "cpu")]
        "cpu" => Ok(Device::flex()),
        #[cfg(feature = "rocm")]
        "rocm" => Device::enumerate(burn::tensor::DeviceType::Rocm)
            .into_vec()
            .into_iter()
            .next()
            .context("no ROCm device found"),
        #[cfg(feature = "metal")]
        "metal" => Ok(Device::metal(Default::default())),
        name if matches!(name, "cpu" | "rocm" | "metal") => {
            bail!("rebuild the runner with the {name} Cargo feature")
        }
        _ => bail!("unknown device {name:?}; expected cpu, rocm, or metal"),
    }
}

pub use diffmath::profile;
