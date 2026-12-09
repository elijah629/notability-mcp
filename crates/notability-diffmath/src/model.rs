use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub paper_vae: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adaptive: Option<adaptive::Routing>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub paper_dit: bool,
    #[serde(skip_serializing_if = "is_one")]
    pub gmm_weight: f64,
    #[serde(skip_serializing_if = "is_one")]
    pub ctc_weight: f64,
    pub width: i64,
    pub latent: i64,
    pub heads: i64,
    pub layers: usize,
    pub coord_beta: f64,
    pub tangent_beta: f64,
    pub tangent_weight: f64,
    pub pen_weight: f64,
    pub pen_positive_weight: f64,
    pub pen_focal_gamma: f64,
    pub kl_weight: f64,
    pub kl_warmup: u64,
    pub symbol_weight: f64,
    pub relation_weight: f64,
    pub depth_weight: f64,
    pub diffusion_timesteps: i64,
    pub dit_rope: bool,
    pub condition_dropout: f64,
    pub length_weight: f64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            paper_vae: false,
            adaptive: None,
            paper_dit: false,
            gmm_weight: 1.,
            ctc_weight: 1.,
            width: 192,
            latent: 32,
            heads: 6,
            layers: 8,
            coord_beta: 0.06,
            tangent_beta: 0.02,
            tangent_weight: 0.5,
            pen_weight: 0.25,
            pen_positive_weight: 3.0,
            pen_focal_gamma: 2.0,
            kl_weight: 1e-4,
            kl_warmup: 1000,
            symbol_weight: 0.05,
            relation_weight: 0.04,
            depth_weight: 0.01,
            diffusion_timesteps: 1000,
            dit_rope: false,
            condition_dropout: 0.1,
            length_weight: 0.05,
        }
    }
}

fn is_one(value: &f64) -> bool {
    *value == 1.
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.width >= 16
                && self.width % 2 == 0
                && self.heads > 0
                && self.width % self.heads == 0,
            "model.width must be even, at least 16, and divisible by model.heads"
        );
        ensure!(
            self.latent > 0 && self.layers > 0 && (1..i64::MAX).contains(&self.diffusion_timesteps),
            "model.latent, model.layers, and model.diffusion_timesteps must be positive"
        );
        ensure!(
            !(self.dit_rope || self.paper_vae) || (self.width / self.heads) % 2 == 0,
            "RoPE requires an even attention head width"
        );
        for (name, value) in [
            ("gmm_weight", self.gmm_weight),
            ("ctc_weight", self.ctc_weight),
            ("coord_beta", self.coord_beta),
            ("tangent_beta", self.tangent_beta),
            ("tangent_weight", self.tangent_weight),
            ("pen_weight", self.pen_weight),
            ("pen_positive_weight", self.pen_positive_weight),
            ("pen_focal_gamma", self.pen_focal_gamma),
            ("kl_weight", self.kl_weight),
            ("symbol_weight", self.symbol_weight),
            ("relation_weight", self.relation_weight),
            ("depth_weight", self.depth_weight),
            ("length_weight", self.length_weight),
        ] {
            ensure!(
                value.is_finite() && value >= 0.,
                "model.{name} must be finite and nonnegative"
            );
        }
        ensure!(
            (0. ..1.).contains(&self.condition_dropout),
            "model.condition_dropout must be in [0, 1)"
        );
        Ok(())
    }
}

pub fn is_auxiliary(name: &str) -> bool {
    [
        "posterior.weight",
        "trajectory.weight",
        "symbol.weight",
        "relation.weight",
        "depth.weight",
        "output.weight",
        "length_head.last.weight",
    ]
    .iter()
    .any(|suffix| name == *suffix || name.strip_suffix(suffix).is_some_and(|p| p.ends_with('.')))
}

pub mod adaptive;
mod attention_softmax;
pub mod dit;
mod fixed_norm;
mod layers;
pub mod vae;

use burn::prelude::*;

pub struct Loss {
    pub total: Tensor<1>,
    pub metrics: Vec<(&'static str, Tensor<1>)>,
}
