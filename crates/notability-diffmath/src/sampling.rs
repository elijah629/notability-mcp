use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

#[cfg(feature = "inference")]
use anyhow::Context;
use anyhow::{Result, ensure};
use burn::{prelude::*, tensor::activation};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};

#[cfg(feature = "inference")]
use crate::checkpoint::{self, Archive, ModelWeights, Parameters};
use crate::{
    model::{
        ModelConfig,
        adaptive::AdaptiveVae,
        dit::{MathDit, SampleOptions},
        vae::MathVae,
    },
    relast, render,
};

#[derive(Deserialize, Serialize)]
struct VaeMetadata {
    model: ModelConfig,
    tokens: Vec<String>,
}

#[derive(Deserialize, Serialize)]
pub(crate) struct InferenceManifest {
    version: usize,
    stage: String,
    step: usize,
    #[serde(default)]
    relast_version: u32,
    max_points: usize,
    max_tokens: usize,
    tokens: Vec<String>,
    model: ModelConfig,
    vae: Option<VaeMetadata>,
}

impl InferenceManifest {
    pub fn read(archive: &SafeTensors<'_>) -> Result<Self> {
        let manifest: Self = serde_json::from_slice(archive.tensor("manifest")?.data())?;
        ensure!(
            manifest.version == 1,
            "Unsupported checkpoint version {}",
            manifest.version
        );
        manifest.model.validate()?;
        Ok(manifest)
    }
}

pub(crate) enum DecodeModel<'a> {
    Adaptive(&'a AdaptiveVae),
    Fixed(&'a MathVae),
}

pub(crate) struct Decoder<'a> {
    pub vae: DecodeModel<'a>,
    pub mean: &'a Tensor<1>,
    pub std: &'a Tensor<1>,
}

pub struct SampleRequest {
    pub json: Option<PathBuf>,
    pub seed: Option<u64>,
    pub steps: i64,
    pub points: Option<i64>,
    pub guidance: f64,
    pub length_variation: f64,
    pub pen_threshold: f64,
    pub padding: f64,
    pub pen_width: f64,
}

impl Default for SampleRequest {
    fn default() -> Self {
        Self {
            json: None,
            seed: None,
            steps: 64,
            points: None,
            guidance: 2.0,
            length_variation: 0.6,
            pen_threshold: 0.5,
            padding: 0.055,
            pen_width: 0.012,
        }
    }
}

#[cfg(feature = "inference")]
enum InferenceVae {
    Adaptive(Box<AdaptiveVae>),
    Fixed(Box<MathVae>),
}

#[cfg(feature = "inference")]
pub struct Runner {
    dit: MathDit,
    vae: InferenceVae,
    mean: Tensor<1>,
    std: Tensor<1>,
    vocab: HashMap<String, i64>,
    max_points: usize,
    max_tokens: usize,
    device: Device,
}

#[cfg(feature = "inference")]
impl Runner {
    pub fn load(checkpoint: &Path, device: &Device) -> Result<Self> {
        let _profile = crate::profile::Span::new("math.weights.load");
        let archive = Archive::open(checkpoint)?;
        let archive = archive.tensors()?;
        let saved = InferenceManifest::read(&archive)?;
        ensure!(
            saved.stage == "dit" && saved.step > 0,
            "sampling requires a trained DiT checkpoint"
        );
        if saved.relast_version != relast::VERSION {
            crate::term_err!(
                "WARNING: checkpoint used an older ReLaST representation; current sampling uses v{}",
                relast::VERSION
            );
        }
        let vocab = relast::encoding_vocabulary(&saved.tokens);
        let weights = Parameters::new(Some(&archive), "model", device);
        let dit = MathDit::load(
            &ModelWeights::new(&weights, false, false),
            &saved.model,
            saved.tokens.len(),
            device,
        )?;
        let metadata = saved
            .vae
            .context("DiT checkpoint is missing VAE metadata")?;
        metadata.model.validate()?;
        let weights = Parameters::new(Some(&archive), "vae", device);
        let weights = ModelWeights::new(&weights, false, false);
        let (vae, channels) = if metadata.model.adaptive.is_some() {
            (
                InferenceVae::Adaptive(Box::new(AdaptiveVae::load(&weights, &metadata.model, device)?)),
                AdaptiveVae::diffusion_channels(),
            )
        } else {
            (
                InferenceVae::Fixed(Box::new(MathVae::load(
                    &weights, &metadata.model, metadata.tokens.len(), device,
                )?)),
                metadata.model.latent as usize,
            )
        };
        ensure!(channels == saved.model.latent as usize, "VAE and DiT latent dimensions differ");
        let mean = checkpoint::float(&archive, "latent.mean", [channels], device)?;
        let std = checkpoint::float(&archive, "latent.std", [channels], device)?;
        Ok(Self {
            dit,
            vae,
            mean,
            std,
            vocab,
            max_points: saved.max_points,
            max_tokens: saved.max_tokens,
            device: device.clone(),
        })
    }

    fn decoder(&self) -> Decoder<'_> {
        Decoder {
            vae: match &self.vae {
                InferenceVae::Adaptive(vae) => DecodeModel::Adaptive(vae),
                InferenceVae::Fixed(vae) => DecodeModel::Fixed(vae),
            },
            mean: &self.mean,
            std: &self.std,
        }
    }

    fn prompt<'a>(&self, latex: &'a str) -> Result<SamplePrompt<'a>> {
        sample_prompt(latex, &relast::parse(latex)?, &self.vocab, self.max_tokens)
    }

    pub fn strokes(&self, latex: &str, steps: u32, seed: u64) -> Result<Vec<Vec<[f32; 2]>>> {
        ensure!(
            (1..=1024).contains(&steps),
            "Math steps must be between 1 and 1024"
        );
        let request = SampleRequest {
            steps: steps.into(),
            seed: Some(seed),
            ..Default::default()
        };
        let _profile = crate::profile::Span::new("math.segment.total");
        let prompt = crate::profile::measure("math.prompt", || self.prompt(latex))?;
        let (points, _) = generate_points(
            &prompt,
            &request,
            self.max_points,
            &self.dit,
            self.decoder(),
            &self.device,
        )?;
        crate::profile::measure("math.strokes", || render::pen_strokes(&points, request.pen_threshold))
    }
}

pub(crate) struct SamplePrompt<'a> {
    latex: &'a str,
    tree: Vec<i64>,
    count: f32,
}

pub(crate) fn sample_prompt<'a>(
    latex: &'a str,
    rows: &[relast::Row],
    vocab: &HashMap<String, i64>,
    max_tokens: usize,
) -> Result<SamplePrompt<'a>> {
    ensure!(
        rows.len() <= max_tokens,
        "expression exceeds the {max_tokens} node limit"
    );
    let mut unknown: Vec<_> = rows
        .iter()
        .map(|row| row.0.as_str())
        .filter(|&name| relast::resolve_symbol(name, vocab).is_none())
        .collect();
    unknown.sort_unstable();
    unknown.dedup();
    ensure!(
        unknown.is_empty(),
        "symbols outside the training vocabulary: {}",
        unknown.join(", ")
    );
    Ok(SamplePrompt {
        latex,
        tree: relast::encode(rows, vocab),
        count: relast::symbol_count(rows) as f32,
    })
}

pub(crate) fn render_sample(
    prompt: &SamplePrompt<'_>,
    request: &SampleRequest,
    svg: &Path,
    max_points: usize,
    dit: &MathDit,
    decoder: Decoder<'_>,
    device: &Device,
) -> Result<(usize, u64)> {
    let (points, seed) = generate_points(prompt, request, max_points, dit, decoder, device)?;
    let strokes = render::save_sample(
        &points,
        render::Sample {
            svg,
            raw: request.json.as_deref(),
            threshold: request.pen_threshold,
            seed,
            latex: prompt.latex,
            padding: request.padding,
            pen_width: request.pen_width,
        },
    )?;
    Ok((strokes, seed))
}

type SampledPoints = (Vec<[f32; 3]>, u64);

fn generate_points(
    prompt: &SamplePrompt<'_>,
    request: &SampleRequest,
    max_points: usize,
    dit: &MathDit,
    decoder: Decoder<'_>,
    device: &Device,
) -> Result<SampledPoints> {
    let tree = Tensor::from_data(
        TensorData::new(prompt.tree.clone(), [1, prompt.tree.len() / 4, 4]),
        device,
    );
    let count = Tensor::from_data(TensorData::new(vec![prompt.count], [1]), device);
    let seed = request.seed.unwrap_or_else(rand::random);
    device.seed(seed);
    let adaptive = matches!(&decoder.vae, DecodeModel::Adaptive(_));
    ensure!(!adaptive || request.points.is_none(), "adaptive DiT predicts its own point count");
    let options = SampleOptions {
        adaptive,
        max_points,
        steps: request.steps as usize,
        points: request.points.map(|points| points as usize),
        guidance: request.guidance,
        length_variation: request.length_variation,
    };
    // GPU submission can be asynchronous. The combined span includes the readback.
    let _gpu = crate::profile::Span::new("math.gpu.total");
    let detail = std::env::var("NOTABILITY_PROFILE_GPU_DETAIL").as_deref() == Ok("1");
    if detail {
        crate::timing::begin(device);
    }
    let generated = crate::profile::measure("math.diffusion.submit", || dit.generate(tree, count, &options));
    if detail {
        match crate::timing::finish() {
            Ok(summary) => eprintln!("notability_profile phase=math.gpu.synchronized {summary}"),
            Err(_) => eprintln!("notability_profile phase=math.gpu.synchronized unavailable"),
        }
    }
    let (latent, valid, points) = generated?;
    let latent =
        latent * decoder.std.clone().unsqueeze::<3>() + decoder.mean.clone().unsqueeze::<3>();
    let ink = crate::profile::measure("math.vae.submit", || match decoder.vae {
        DecodeModel::Adaptive(vae) => vae.decode_diffusion(latent, max_points),
        DecodeModel::Fixed(vae) => Ok(vae.decode(latent, valid).slice([0..1, 0..points, 0..3])),
    })?;
    let points = ink.dims()[1];
    let coords = ink.clone().slice([0..1, 0..points, 0..2]);
    let pen = activation::sigmoid(ink.slice([0..1, 0..points, 2..3]));
    let data = crate::profile::measure("math.readback", || -> Result<Vec<f32>> {
        Ok(Tensor::cat(vec![coords, pen], 2).try_into_data_as::<f32>()?.try_to_vec::<f32>()?)
    })?;
    let points: Vec<_> = data
        .chunks_exact(3)
        .map(|row| [row[0], row[1], row[2]])
        .collect();
    Ok((points, seed))
}
