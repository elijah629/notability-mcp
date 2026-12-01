use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    corpus::{SPLITS, TRAIN_SPLITS},
    model::ModelConfig,
    optim::OptimizerConfig,
};

pub const CONFIG_PATH: &str = "diffmath.toml";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Vae,
    Dit,
}

impl Stage {
    pub fn name(self) -> &'static str {
        match self {
            Self::Vae => "vae",
            Self::Dit => "dit",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    #[default]
    Auto,
    Bf16,
    Fp32,
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Runtime {
    pub gpu_index: Option<usize>,
    pub precision: Precision,
    pub fast_fp32_matmul: bool,
    pub memory_efficient_attention: bool,
}

impl Default for Runtime {
    fn default() -> Self {
        Self {
            gpu_index: None,
            precision: Precision::Auto,
            fast_fp32_matmul: true,
            memory_efficient_attention: false,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default)]
    pub runtime: Runtime,
    #[serde(default)]
    pub data: Data,
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub optimizer: OptimizerConfig,
    #[serde(default)]
    pub training: Training,
    #[serde(default)]
    pub evaluation: Evaluation,
    #[serde(default)]
    pub sampling: Sampling,
}

impl Config {
    pub fn read() -> Result<Self> {
        let input = fs::read_to_string(CONFIG_PATH).with_context(|| {
            format!("Read {CONFIG_PATH} from the current directory. Run from the repository root.")
        })?;
        toml_edit::de::from_str(&input).with_context(|| {
            format!("Read settings from {CONFIG_PATH}. Select the action on the command line")
        })
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Data {
    pub archive: PathBuf,
    pub database: PathBuf,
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
            archive: "data/mathwriting-2024.tgz".into(),
            database: "data/mathwriting.sqlite".into(),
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

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Training {
    pub vae_run: PathBuf,
    pub dit_run: PathBuf,
    pub vae_checkpoint: Option<PathBuf>,
    pub resume: bool,
    pub steps: Option<usize>,
    pub vae_steps: usize,
    pub dit_steps: usize,
    pub dit_accumulation_steps: usize,
    pub dit_symbol_weight: f64,
    pub cache_latents: bool,
    pub prefetch_batches: usize,
    pub profile_every: usize,
    pub batch_size: usize,
    pub seed: u64,
    pub log_every: usize,
    pub quiet: bool,
    pub save_every: usize,
    pub validate_every: usize,
    pub validation_batches: usize,
    pub latent_stats_batches: usize,
    pub latent_std_floor: f64,
}

impl Default for Training {
    fn default() -> Self {
        Self {
            vae_run: "runs/vae-default".into(),
            dit_run: "runs/dit-default".into(),
            vae_checkpoint: None,
            resume: false,
            steps: None,
            vae_steps: 25_000,
            dit_steps: 0,
            dit_accumulation_steps: 1,
            dit_symbol_weight: 0.05,
            cache_latents: false,
            prefetch_batches: 2,
            profile_every: 0,
            batch_size: 32,
            seed: 42,
            log_every: 25,
            quiet: false,
            save_every: 500,
            validate_every: 1_000,
            validation_batches: 16,
            latent_stats_batches: 64,
            latent_std_floor: 0.05,
        }
    }
}

impl Training {
    pub fn run(&self, stage: Stage) -> &Path {
        match stage {
            Stage::Vae => &self.vae_run,
            Stage::Dit => &self.dit_run,
        }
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
                    || (name == label && self.resume && path.join("latest.ot").is_file())
            });
        ensure!(
            path.parent() == Some(Path::new("runs")) && valid_name,
            "training.{label}_run must use runs/{label}-<name>"
        );
        Ok(())
    }

    pub fn step_limit(&self, stage: Stage) -> Option<usize> {
        self.steps.or_else(|| {
            let limit = match stage {
                Stage::Vae => self.vae_steps,
                Stage::Dit => self.dit_steps,
            };
            (limit != 0).then_some(limit)
        })
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.dit_symbol_weight.is_finite() && self.dit_symbol_weight >= 0.,
            "training.dit_symbol_weight must be finite and nonnegative"
        );
        ensure!(self.steps != Some(0), "training.steps must be positive");
        ensure!(
            self.prefetch_batches <= 32,
            "training.prefetch_batches must be at most 32"
        );
        ensure!(
            self.dit_accumulation_steps > 0
                && self
                    .batch_size
                    .checked_mul(self.dit_accumulation_steps)
                    .is_some(),
            "training.dit_accumulation_steps must be positive and fit with training.batch_size"
        );
        ensure!(
            [
                self.batch_size,
                self.log_every,
                self.save_every,
                self.validation_batches,
                self.latent_stats_batches
            ]
            .into_iter()
            .all(|n| n > 0),
            "training batch sizes and intervals must be positive; validate_every = 0 disables validation"
        );
        ensure!(
            self.latent_std_floor.is_finite() && self.latent_std_floor > 0.0,
            "training.latent_std_floor must be finite and positive"
        );
        Ok(())
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Evaluation {
    pub checkpoint: PathBuf,
    pub split: String,
    pub batch_size: usize,
    pub max_batches: Option<usize>,
    pub seed: u64,
}

impl Default for Evaluation {
    fn default() -> Self {
        Self {
            checkpoint: "runs/dit-default".into(),
            split: "valid".into(),
            batch_size: 32,
            max_batches: None,
            seed: 2026,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Sampling {
    pub checkpoint: PathBuf,
    // Accept this key in configs created before the prompt moved to the CLI.
    #[serde(rename = "latex")]
    _legacy_latex: Option<String>,
    pub svg: PathBuf,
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

impl Default for Sampling {
    fn default() -> Self {
        Self {
            checkpoint: "runs/dit-default".into(),
            _legacy_latex: None,
            svg: "runs/dit-default/sample.svg".into(),
            json: None,
            seed: None,
            steps: 32,
            points: None,
            guidance: 3.0,
            length_variation: 0.6,
            pen_threshold: 0.5,
            padding: 0.055,
            pen_width: 0.012,
        }
    }
}
