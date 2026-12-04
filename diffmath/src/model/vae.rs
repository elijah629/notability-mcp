mod paper;

use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{Distribution, FloatDType, activation},
};

use crate::checkpoint::ModelWeights;

use super::{
    Loss, ModelConfig,
    layers::{
        Attention, AttentionMask, Convolution, FeedForward, Linear, frequencies, indices,
        layer_norm, sinusoidal,
    },
};

struct Stage {
    resample: Convolution,
    mix: Convolution,
    norm: nn::LayerNorm,
    ff: FeedForward,
}
impl Stage {
    fn load(
        parameters: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        up: bool,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            resample: Convolution::load(parameters, &format!("{path}.resample"), width, 4, 2, up)?,
            mix: Convolution::load(parameters, &format!("{path}.local.mix"), width, 3, 1, false)?,
            norm: layer_norm(parameters, &format!("{path}.local.norm"), width, device)?,
            ff: FeedForward::load(
                parameters,
                &format!("{path}.local.ff"),
                width,
                width * 2,
                device,
            )?,
        })
    }

    fn forward(&self, input: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
        let x = self.resample.forward(input);
        let normalized = self.norm.forward(x.clone().cast(FloatDType::F32));
        let mixed = self.mix.forward(mask(normalized, valid));
        mask(x + self.ff.forward(mixed, activation::silu), valid)
    }
}

pub struct MathVae {
    config: ModelConfig,
    input: Linear,
    encoder: Vec<Stage>,
    encoder_projection: Option<Linear>,
    posterior: Linear,
    decode_input: Linear,
    decoder: Vec<Stage>,
    trajectory: Linear,
    recognition: Recognition,
}

enum Recognition {
    Paper(paper::PaperHeads),
    Legacy(LegacyRecognition),
}

struct LegacyRecognition {
    ocr_input: Linear,
    ocr_attn: Attention,
    ocr_norm: nn::LayerNorm,
    ocr_ff: FeedForward,
    ocr_frequencies: Tensor<2>,
    symbol: Linear,
    relation: Linear,
    depth: Linear,
}

impl MathVae {
    pub fn load(
        p: &ModelWeights<'_, '_>,
        cfg: &ModelConfig,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let w = cfg.width as usize;
        let z = cfg.latent as usize;
        let first_width = if cfg.paper_vae { w / 2 } else { w };
        Ok(Self {
            config: cfg.clone(),
            input: Linear::load(p, "input", 4, first_width, true, device)?,
            encoder: vec![
                Stage::load(p, "encoder.0", first_width, false, device)?,
                Stage::load(p, "encoder.1", w, false, device)?,
            ],
            encoder_projection: cfg
                .paper_vae
                .then(|| Linear::load(p, "encoder_projection", first_width, w, true, device))
                .transpose()?,
            posterior: Linear::load(p, "posterior", w, z * 2, true, device)?,
            decode_input: Linear::load(p, "decode_input", z, w, true, device)?,
            decoder: (0..2)
                .map(|i| Stage::load(p, &format!("decoder.{i}"), w, true, device))
                .collect::<Result<Vec<_>>>()?,
            trajectory: Linear::load(
                p,
                "trajectory",
                w,
                if cfg.paper_vae { paper::OUTPUTS } else { 3 },
                true,
                device,
            )?,
            recognition: if cfg.paper_vae {
                Recognition::Paper(paper::PaperHeads::load(p, cfg, vocabulary, device)?)
            } else {
                Recognition::Legacy(LegacyRecognition::load(
                    p,
                    w,
                    z,
                    cfg.heads as usize,
                    vocabulary,
                    device,
                )?)
            },
        })
    }

    pub fn encode(&self, ink: Tensor<3>) -> (Tensor<3>, Tensor<3>, Tensor<2, Bool>) {
        let mut valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let mut x = mask(self.input.forward(ink), &valid);
        for (index, stage) in self.encoder.iter().enumerate() {
            if let (1, Some(project)) = (index, &self.encoder_projection) {
                x = mask(project.forward(x), &valid);
            }
            let [b, l] = valid.dims();
            valid = valid.reshape([b, l / 2, 2]).any_dim(2).squeeze_dim(2);
            x = stage.forward(x, &valid);
        }
        let mut z = self
            .posterior
            .forward(x)
            .cast(FloatDType::F32)
            .chunk(2, 2)
            .into_iter();
        let mean = mask(z.next().unwrap(), &valid);
        let logvar = mask(z.next().unwrap().clamp(-10., 4.), &valid);
        (mean, logvar, valid)
    }

    pub fn decode(&self, latent: Tensor<3>, valid: Tensor<2, Bool>) -> Tensor<3> {
        let output = self.decode_parameters(latent, valid);
        match &self.recognition {
            Recognition::Paper(_) => paper::render(output),
            Recognition::Legacy(_) => output,
        }
    }

    fn decode_parameters(&self, latent: Tensor<3>, mut valid: Tensor<2, Bool>) -> Tensor<3> {
        let mut x = mask(self.decode_input.forward(latent), &valid);
        for stage in &self.decoder {
            let [batch, length] = valid.dims();
            valid = valid
                .unsqueeze_dim::<3>(2)
                .expand([batch, length, 2])
                .reshape([batch, length * 2]);
            x = stage.forward(x, &valid);
        }
        if let Recognition::Paper(heads) = &self.recognition {
            x = heads.trajectory(x, &valid);
        }
        self.trajectory.forward(x).cast(FloatDType::F32)
    }

    pub fn loss(&self, ink: Tensor<3>, tree: Tensor<3, Int>, train: bool, step: usize) -> Loss {
        let cfg = &self.config;
        let [b, p, _] = ink.dims();
        let valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let (mean, logvar, zmask) = self.encode(ink.clone());
        let z = if train {
            mean.clone()
                + Tensor::random(mean.dims(), Distribution::Normal(0., 1.), &mean.device())
                    * (logvar.clone() * 0.5).exp()
        } else {
            mean.clone()
        };
        let z = mask(z, &zmask);
        let width = mean.dims()[2];
        let kl = mean_masked(
            (logvar.clone() + 1. - mean.square() - logvar.exp()) * -0.5,
            zmask.clone(),
            width,
        );
        let warmup = cfg.kl_warmup.max(1) as usize;
        let kl_scale = step.saturating_add(1).min(warmup) as f64 / warmup as f64;
        let kl_weight = cfg.kl_weight * kl_scale;
        let recognition = match &self.recognition {
            Recognition::Paper(heads) => {
                let output = self.decode_parameters(z.clone(), zmask.clone());
                return heads.loss(output, ink, valid, z, zmask, tree, kl, kl_weight, cfg);
            }
            Recognition::Legacy(recognition) => recognition,
        };
        let xy_pen = self.decode_parameters(z.clone(), zmask.clone());
        let coords = xy_pen.clone().slice([0..b, 0..p, 0..2]);
        let truth = ink.clone().slice([0..b, 0..p, 0..2]);
        let coord = mean_masked(
            smooth(coords.clone(), truth.clone(), cfg.coord_beta),
            valid.clone(),
            2,
        );
        let pen_target = ink.select_dim::<2>(2, 2);
        let same = valid
            .clone()
            .slice([0..b, 1..p])
            .bool_and(pen_target.clone().slice([0..b, 1..p]).equal_elem(0.));
        let delta =
            |x: Tensor<3>| x.clone().slice([0..b, 1..p, 0..2]) - x.slice([0..b, 0..p - 1, 0..2]);
        let tangent = mean_masked(
            smooth(delta(coords), delta(truth), cfg.tangent_beta),
            same,
            2,
        );
        let logits = xy_pen.select_dim::<2>(2, 2);
        let bce = logits.clone().clamp_min(0.) - logits.clone() * pen_target.clone()
            + logits.abs().neg().exp().log1p();
        let focal = (bce.clone().neg().exp().neg() + 1.).powf_scalar(cfg.pen_focal_gamma);
        let pen = mean_masked(
            (pen_target * (cfg.pen_positive_weight - 1.) + 1.) * focal * bce,
            valid,
            1,
        );
        let (symbols, relations, depths) = recognition.forward(z, zmask, tree.dims()[1]);
        let ids = tree.clone().select_dim::<2>(2, 0);
        let tokens = ids.clone().not_equal_elem(0);
        let sym = classification(symbols, ids.clone(), ids.greater_elem(1));
        let rel = classification(
            relations,
            tree.clone().select_dim::<2>(2, 1),
            tokens.clone(),
        );
        let dep = classification(depths, tree.select_dim::<2>(2, 2).clamp_max(48), tokens);
        let total = coord.clone()
            + tangent.clone() * cfg.tangent_weight
            + pen.clone() * cfg.pen_weight
            + kl.clone() * kl_weight
            + sym.clone() * cfg.symbol_weight
            + rel.clone() * cfg.relation_weight
            + dep.clone() * cfg.depth_weight;
        Loss {
            total,
            metrics: vec![
                ("coord", coord),
                ("tangent", tangent),
                ("pen", pen),
                ("kl", kl),
                ("symbol", sym),
                ("relation", rel),
                ("depth", dep),
            ],
        }
    }
}

impl LegacyRecognition {
    fn load(
        p: &ModelWeights<'_, '_>,
        w: usize,
        z: usize,
        heads: usize,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            ocr_input: Linear::load(p, "ocr_input", z, w, true, device)?,
            ocr_attn: Attention::load(p, "ocr_attn", w, heads, false, device)?,
            ocr_norm: layer_norm(p, "ocr_norm", w, device)?,
            ocr_ff: FeedForward::load(p, "ocr_ff", w, w * 2, device)?,
            ocr_frequencies: frequencies(w / 2, w / 2 - 1, device).unsqueeze_dim::<2>(0),
            symbol: Linear::load(p, "symbol", w, vocabulary, true, device)?,
            relation: Linear::load(
                p,
                "relation",
                w,
                crate::relast::RELATIONS.len(),
                true,
                device,
            )?,
            depth: Linear::load(p, "depth", w, 49, true, device)?,
        })
    }

    fn forward(
        &self,
        latent: Tensor<3>,
        valid: Tensor<2, Bool>,
        tokens: usize,
    ) -> (Tensor<3>, Tensor<3>, Tensor<3>) {
        let [batch, length, _] = latent.dims();
        let w = self.ocr_frequencies.dims()[1] * 2;
        let device = latent.device();
        let memory = self.ocr_input.forward(latent);
        let dtype = FloatDType::from(memory.dtype());
        let position = |n| {
            sinusoidal(indices(n, &device), self.ocr_frequencies.clone())
                .unsqueeze_dim::<3>(0)
                .cast(dtype)
        };
        let memory = memory + position(length);
        let query = position(tokens).expand([batch, tokens, w]);
        let attention_mask = AttentionMask::new(valid, dtype);
        let features = query.clone() + self.ocr_attn.forward(query, memory, &attention_mask);
        let local = self.ocr_ff.forward(
            self.ocr_norm
                .forward(features.clone().cast(FloatDType::F32)),
            activation::gelu,
        );
        let features = features + local;
        (
            self.symbol.forward(features.clone()),
            self.relation.forward(features.clone()),
            self.depth.forward(features),
        )
    }
}

fn mask(x: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
    let dtype = FloatDType::from(x.dtype());
    x * valid.clone().cast(dtype).unsqueeze_dim::<3>(2)
}

fn smooth(prediction: Tensor<3>, target: Tensor<3>, beta: f64) -> Tensor<3> {
    if beta == 0. {
        (prediction - target).abs()
    } else {
        nn::loss::SmoothL1LossConfig::new()
            .with_beta(beta as f32)
            .init()
            .forward(prediction, target)
    }
}

fn mean_masked<const D: usize>(
    loss: Tensor<D>,
    valid: Tensor<2, Bool>,
    channels: usize,
) -> Tensor<1> {
    let [b, n] = valid.dims();
    let weights = valid.float().reshape([b, n, 1]);
    (loss.reshape([b, n, channels]) * weights.clone()).sum()
        / (weights.sum() * channels as f64).clamp_min(1.)
}

fn classification(logits: Tensor<3>, labels: Tensor<2, Int>, valid: Tensor<2, Bool>) -> Tensor<1> {
    let loss = activation::log_softmax(logits.cast(FloatDType::F32), 2)
        .gather(2, labels.unsqueeze_dim::<3>(2))
        .neg();
    mean_masked(loss, valid, 1)
}
