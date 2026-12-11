use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    corpus::{SPLITS, TRAIN_SPLITS},
    model::ModelConfig,
    optim::OptimizerConfig,
};

pub const TRAINING_DIR: &str = "library/ml/diffmath";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    #[serde(rename = "vae")]
    FixedRateVae,
    AdaptiveVae,
    Dit,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Self::FixedRateVae => "vae",
            Self::AdaptiveVae => "adaptive-vae",
            Self::Dit => "dit",
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Precision {
    #[default]
    Auto,
    Fp32,
}

#[derive(Clone, Debug)]
pub struct Runtime {
    pub gpu_index: Option<usize>,
    pub vram_limit_gib: Option<u32>,
    pub require_hard_vram_limit: bool,
    pub precision: Precision,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            gpu_index: None,
            vram_limit_gib: None,
            require_hard_vram_limit: false,
            precision: Precision::Auto,
        }
    }
}

#[derive(Debug, Default)]
pub struct Config {
    pub runtime: Runtime,
    pub data: Data,
    pub adaptive_vae: AdaptiveVae,
    pub dit: Dit,
    pub evaluation: Evaluation,
}

impl Config {
    pub fn stage(&self, stage: Stage) -> &Training {
        match stage {
            Stage::FixedRateVae => unreachable!("legacy VAE cannot train"),
            Stage::AdaptiveVae => &self.adaptive_vae.training,
            Stage::Dit => &self.dit.training,
        }
    }

    pub fn model(&self, stage: Stage) -> ModelConfig {
        match stage {
            Stage::FixedRateVae => unreachable!("legacy VAE cannot train"),
            Stage::AdaptiveVae => ModelConfig {
                width: 128, latent: 192, heads: 4, layers: 3,
                adaptive: Some(self.adaptive_vae.routing.clone()),
                ..Default::default()
            },
            Stage::Dit => self.dit.model.clone(),
        }
    }

    pub fn optimizer(&self, stage: Stage) -> &OptimizerConfig {
        match stage {
            Stage::FixedRateVae => unreachable!("legacy VAE cannot train"),
            Stage::AdaptiveVae => &self.adaptive_vae.optimizer,
            Stage::Dit => &self.dit.optimizer,
        }
    }
}

#[derive(Debug)]
pub struct AdaptiveVae {
    pub device_packing: bool,
    pub routing: crate::model::adaptive::Routing,
    pub training: Training,
    pub optimizer: OptimizerConfig,
    pub accumulation_steps: usize,
    pub prefetch_batches: usize,
    pub training_precision: Precision,
}

impl Default for AdaptiveVae {
    fn default() -> Self {
        Self {
            device_packing: false,
            routing: Default::default(),
            training: Training { batch_size: 4, ..Default::default() },
            optimizer: Default::default(),
            accumulation_steps: 1,
            prefetch_batches: 2,
            training_precision: Precision::Fp32,
        }
    }
}

#[derive(Debug)]
pub struct Finetune {
    pub base_checkpoint: Option<PathBuf>,
    pub steps: usize,
    pub learning_rate_scale: f64,
}

impl Finetune {
    pub fn optimizer(&self, base: &OptimizerConfig) -> OptimizerConfig {
        OptimizerConfig {
            muon_lr: base.muon_lr * self.learning_rate_scale,
            adamw_lr: base.adamw_lr * self.learning_rate_scale,
            aux_lr: base.aux_lr * self.learning_rate_scale,
            warmup_steps: (self.steps / 10).min(50),
            dit_warmup_steps: (self.steps / 10).min(50),
            decay_steps: self.steps,
            decay_extension: None,
            ..base.clone()
        }
    }
}

#[derive(Debug)]
pub struct Data {
    pub database: PathBuf,
    pub dataset_dir: PathBuf,
    /// Optional separate root for processed dataset databases and unions.
    pub prepared_dir: Option<PathBuf>,
    pub vocab_file: Option<PathBuf>,
    pub prepare_splits: Vec<String>,
    pub prepare_limit_per_split: Option<usize>,
    pub train_splits: Vec<String>,
    pub train_fraction: f64,
    pub train_max_examples: Option<usize>,
    pub max_points: usize,
    pub max_tokens: usize,
    pub point_spacing: f64,
}

impl Default for Data {
    fn default() -> Self {
        Self {
            database: "data/mathwriting/mathwriting.sqlite".into(),
            dataset_dir: "data".into(),
            prepared_dir: None,
            vocab_file: None,
            prepare_splits: ["train", "valid", "test"].map(str::to_owned).to_vec(),
            prepare_limit_per_split: None,
            train_splits: vec!["train".into()],
            train_fraction: 1.0,
            train_max_examples: None,
            max_points: 512,
            max_tokens: 192,
            point_spacing: 0.022,
        }
    }
}

impl Data {
    pub fn prepared_dataset(&self, name: &str) -> PathBuf {
        self.prepared_dir.as_deref().unwrap_or(&self.dataset_dir).join(name)
    }
    pub fn union_cache(&self) -> PathBuf {
        self.prepared_dir.as_ref().map(|p| p.join("unions")).unwrap_or_else(|| self.dataset_dir.join(".cache"))
    }
    pub fn validate_prepare(&self) -> Result<()> {
        validate_splits(&self.prepare_splits, SPLITS)?;
        ensure!(
            self.prepare_limit_per_split != Some(0),
            "data.prepare_limit_per_split must be positive"
        );
        ensure!(
            self.max_points >= 4 && self.max_points.is_multiple_of(4),
            "data.max_points must be a positive multiple of four"
        );
        ensure!(self.max_tokens > 0, "data.max_tokens must be positive");
        ensure!(
            self.point_spacing.is_finite() && self.point_spacing > 0.0,
            "data.point_spacing must be finite and positive"
        );
        Ok(())
    }

    pub fn validate_training(&self) -> Result<()> {
        validate_splits(&self.train_splits, TRAIN_SPLITS)?;
        ensure!(
            self.train_fraction > 0.0 && self.train_fraction <= 1.0,
            "data.train_fraction must be in (0, 1]"
        );
        ensure!(
            self.train_max_examples != Some(0),
            "data.train_max_examples must be positive"
        );
        Ok(())
    }
}

fn validate_splits(splits: &[String], allowed: &[&str]) -> Result<()> {
    ensure!(!splits.is_empty(), "select at least one split");
    for (i, split) in splits.iter().enumerate() {
        ensure!(
            allowed.contains(&split.as_str()),
            "invalid split {split}; choose from {}",
            allowed.join(", ")
        );
        ensure!(!splits[..i].contains(split), "duplicate split {split}");
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, Default)]
pub enum DitSize {
    #[default]
    Compact,
    DiffMath,
}

#[derive(Debug)]
pub struct Dit {
    pub vae_checkpoint: Option<PathBuf>,
    pub training: Training,
    pub sampling: DitSampling,
    pub model: ModelConfig,
    pub optimizer: OptimizerConfig,
    pub accumulation_steps: usize,
    pub microbatch_pack: usize,
    pub hip_graph: bool,
    pub cache_latents: bool,
    pub standardize_latents: bool,
    pub prefetch_batches: usize,
    pub pin_prefetched_batches: bool,
}

impl Default for Dit {
    fn default() -> Self {
        Self {
            vae_checkpoint: None,
            training: Training::default(),
            sampling: DitSampling::default(),
            model: ModelConfig::default(),
            optimizer: OptimizerConfig::default(),
            accumulation_steps: 1,
            microbatch_pack: 1,
            hip_graph: false,
            cache_latents: false,
            standardize_latents: true,
            prefetch_batches: 2,
            pin_prefetched_batches: false,
        }
    }
}

impl Dit {
    pub fn apply_size(&mut self, size: DitSize) {
        if matches!(size, DitSize::DiffMath) {
            // Match MathDiT's backbone scale, not its distinct conditioning network or VAE.
            self.model.width = 768;
            self.model.layers = 16;
            self.model.heads = 12;
            self.model.dit_rope = true;
            self.training.batch_size = 8;
            self.accumulation_steps = 8;
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.microbatch_pack > 0 && self.microbatch_pack <= self.accumulation_steps,
            "dit.microbatch_pack must be between 1 and dit.accumulation_steps"
        );
        ensure!(
            self.microbatch_pack == 1 || self.cache_latents,
            "packing requires a latent cache"
        );
        ensure!(
            !self.hip_graph || self.microbatch_pack > 1,
            "dit.hip_graph requires packed cached DiT training"
        );
        ensure!(
            self.prefetch_batches <= 32,
            "dit.prefetch_batches must be at most 32"
        );
        ensure!(
            self.accumulation_steps > 0
                && self
                    .training
                    .batch_size
                    .checked_mul(self.accumulation_steps)
                    .is_some(),
            "dit.accumulation_steps must be positive and fit with dit.training.batch_size"
        );
        self.sampling.validate()?;
        Ok(())
    }
}

#[derive(Debug)]
pub struct DitSampling {
    pub every: usize,
    pub expressions: Vec<String>,
    pub seed: u64,
    pub steps: i64,
    pub guidance: Vec<f64>,
}

impl Default for DitSampling {
    fn default() -> Self {
        Self {
            every: 0,
            expressions: Vec::new(),
            seed: 2026,
            steps: 64,
            guidance: vec![2.0],
        }
    }
}

impl DitSampling {
    pub fn enable_fixed_probes(&mut self, every: usize) {
        self.every = every;
        self.steps = 32;
        self.seed = 42;
        self.expressions = [
            "3x^2-2x+1=0",
            r"\frac{a+b}{c-d}",
            r"\sqrt{x^2+y^2}",
            r"x=\frac{-b\pm\sqrt{b^2-4ac}}{2a}",
            r"\frac{x^2+2x+1}{x+1}=x+1",
            r"\int_0^1\frac{x^2+1}{\sqrt{1+x^2}}\,dx=\frac{\sqrt{2}+\ln(1+\sqrt{2})}{2}",
        ].into_iter().map(str::to_owned).collect();
    }

    fn validate(&self) -> Result<()> {
        if self.every == 0 {
            return Ok(());
        }
        ensure!(
            !self.expressions.is_empty(),
            "dit.sampling.expressions is empty"
        );
        ensure!(self.steps > 0, "dit.sampling.steps must be positive");
        ensure!(
            !self.guidance.is_empty()
                && self
                    .guidance
                    .iter()
                    .all(|scale| scale.is_finite() && *scale > 0.),
            "dit.sampling.guidance must contain positive finite values"
        );
        for expression in &self.expressions {
            crate::relast::parse(expression)
                .with_context(|| format!("invalid dit.sampling expression {expression:?}"))?;
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Training {
    pub run: Option<PathBuf>,
    pub steps: Option<usize>,
    pub batch_size: usize,
    pub seed: u64,
    pub log_every: usize,
    pub quiet: bool,
    pub save_every: usize,
    pub validate_every: usize,
    pub validation_batches: usize,
    pub profile_every: usize,
    /// Optional intrusive per-operation synchronized timing interval.
    pub profile_detail_every: usize,
}

impl Default for Training {
    fn default() -> Self {
        Self {
            run: None,
            steps: None,
            batch_size: 32,
            seed: 42,
            log_every: 25,
            quiet: false,
            save_every: 500,
            validate_every: 1_000,
            validation_batches: 16,
            profile_every: 0,
            profile_detail_every: 0,
        }
    }
}

impl Training {
    pub fn run(&self, stage: Stage) -> &Path {
        self.run.as_deref().unwrap_or_else(|| match stage {
            Stage::FixedRateVae => unreachable!("fixed-rate VAE cannot train"),
            Stage::AdaptiveVae => Path::new("runs/adaptive-vae-default"),
            Stage::Dit => Path::new("runs/dit-default"),
        })
    }

    pub fn validate_run(&self, stage: Stage) -> Result<()> {
        let path = self.run(stage);
        let label = stage.name();
        let valid_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                name.strip_prefix(label)
                    .and_then(|suffix| suffix.strip_prefix('-'))
                    .is_some_and(|suffix| !suffix.is_empty())
            });
        ensure!(
            path.parent() == Some(Path::new("runs")) && valid_name,
            "{label} run must use runs/{label}-<name>"
        );
        Ok(())
    }

    pub fn step_limit(&self) -> Option<usize> {
        self.steps.filter(|&limit| limit != 0)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            [
                self.batch_size,
                self.log_every,
                self.save_every,
                self.validation_batches,
            ]
            .into_iter()
            .all(|n| n > 0),
            "training batch sizes and intervals must be positive; validate_every = 0 disables validation"
        );
        Ok(())
    }
}

#[derive(Debug)]
pub struct Evaluation {
    pub checkpoint: Option<PathBuf>,
    pub split: String,
    pub batch_size: usize,
    pub max_batches: Option<usize>,
    pub seed: u64,
}

impl Default for Evaluation {
    fn default() -> Self {
        Self {
            checkpoint: None,
            split: "valid".into(),
            batch_size: 32,
            max_batches: None,
            seed: 2026,
        }
    }
}
