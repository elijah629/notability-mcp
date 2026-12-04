use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecayExtension {
    pub end_step: usize,
    pub min_lr_factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anchor: Option<DecayAnchor>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecayAnchor {
    pub step: usize,
    pub factor: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OptimizerConfig {
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub full_adamw: bool,
    pub muon_lr: f64,
    pub aux_lr: f64,
    pub warmup_steps: usize,
    pub warmup_start_factor: f64,
    pub max_grad_norm: f64,
    pub muon_momentum: f64,
    pub muon_weight_decay: f64,
    pub muon_nesterov: bool,
    pub muon_bf16: bool,
    pub muon_ns_steps: usize,
    pub muon_ns_coefficients: [f64; 3],
    pub muon_epsilon: f64,
    pub rmsprop_alpha: f64,
    pub rmsprop_momentum: f64,
    pub rmsprop_epsilon: f64,
    pub adamw_lr: f64,
    pub adamw_beta1: f64,
    pub adamw_beta2: f64,
    pub adamw_epsilon: f64,
    pub adamw_weight_decay: f64,
    pub dit_warmup_steps: usize,
    pub decay_steps: usize,
    pub min_lr_factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decay_extension: Option<DecayExtension>,
}

impl Default for OptimizerConfig {
    fn default() -> Self {
        Self {
            full_adamw: false,
            muon_lr: 0.003,
            aux_lr: 0.0002,
            warmup_steps: 200,
            warmup_start_factor: 0.1,
            max_grad_norm: 1.0,
            muon_momentum: 0.95,
            muon_weight_decay: 0.01,
            muon_nesterov: true,
            muon_bf16: true,
            muon_ns_steps: 5,
            muon_ns_coefficients: [3.4445, -4.775, 2.0315],
            muon_epsilon: 1e-7,
            rmsprop_alpha: 0.99,
            rmsprop_momentum: 0.9,
            rmsprop_epsilon: 1e-8,
            adamw_lr: 0.0003,
            adamw_beta1: 0.9,
            adamw_beta2: 0.95,
            adamw_epsilon: 1e-8,
            adamw_weight_decay: 0.01,
            dit_warmup_steps: 1000,
            decay_steps: 150_000,
            min_lr_factor: 0.1,
            decay_extension: None,
        }
    }
}

impl OptimizerConfig {
    fn schedule_warmup(&self, adamw: bool) -> usize {
        if adamw || self.full_adamw {
            self.dit_warmup_steps
        } else {
            self.warmup_steps
        }
    }

    pub fn matches_for_resume(&self, configured: &Self, adamw: bool) -> bool {
        // The checkpoint includes both auxiliary optimizers. Only one is used per stage.
        let mut saved = self.clone();
        if adamw || configured.full_adamw {
            saved.aux_lr = configured.aux_lr;
            saved.warmup_steps = configured.warmup_steps;
            saved.rmsprop_alpha = configured.rmsprop_alpha;
            saved.rmsprop_momentum = configured.rmsprop_momentum;
            saved.rmsprop_epsilon = configured.rmsprop_epsilon;
        } else {
            saved.adamw_lr = configured.adamw_lr;
            saved.adamw_beta1 = configured.adamw_beta1;
            saved.adamw_beta2 = configured.adamw_beta2;
            saved.adamw_epsilon = configured.adamw_epsilon;
            saved.adamw_weight_decay = configured.adamw_weight_decay;
            saved.dit_warmup_steps = configured.dit_warmup_steps;
            saved.decay_steps = configured.decay_steps;
            saved.min_lr_factor = configured.min_lr_factor;
        }
        &saved == configured
    }

    /// Resolve only the explicitly requested LR schedule change. All original
    /// optimizer settings remain protected by the existing resume guard.
    pub fn resume_config(&self, configured: &Self, adamw: bool, completed: usize) -> Result<Self> {
        let mut saved_base = self.clone();
        saved_base.decay_extension = None;
        let mut requested_base = configured.clone();
        requested_base.decay_extension = None;
        ensure!(
            saved_base.matches_for_resume(&requested_base, adamw),
            "resume requires the original optimizer settings (use decay_extension to adjust the learning-rate schedule)"
        );
        self.validate()?;
        configured.validate()?;
        let mut resolved = self.clone();
        match (&self.decay_extension, &configured.decay_extension) {
            (None, None) => {}
            (Some(_), None) => anyhow::bail!(
                "resume requires the active decay_extension settings; do not remove them"
            ),
            (previous, Some(request)) => {
                ensure!(
                    request.anchor.is_none(),
                    "decay_extension.anchor is checkpoint-managed"
                );
                if let Some(previous) = previous {
                    ensure!(
                        previous.anchor.is_some(),
                        "checkpoint is missing its decay extension anchor"
                    );
                    if previous.end_step == request.end_step
                        && previous.min_lr_factor == request.min_lr_factor
                    {
                        return Ok(resolved);
                    }
                } else if adamw {
                    ensure!(
                        self.decay_steps != 0 && request.end_step > self.decay_steps,
                        "decay_extension.end_step must extend the original cosine schedule"
                    );
                }
                // Finish warmup first if the saved checkpoint predates its end.
                let anchor_step = completed.max(self.schedule_warmup(adamw));
                let factor = lr_multiplier(self, adamw, anchor_step.saturating_sub(1));
                ensure!(
                    request.end_step > anchor_step && request.min_lr_factor <= factor,
                    "extension must end after the anchor and must not increase the learning rate"
                );
                resolved.decay_extension = Some(DecayExtension {
                    end_step: request.end_step,
                    min_lr_factor: request.min_lr_factor,
                    anchor: Some(DecayAnchor {
                        step: anchor_step,
                        factor,
                    }),
                });
            }
        }
        resolved.validate()?;
        Ok(resolved)
    }

    /// A fresh run with an extension uses its full target horizon after warmup.
    pub fn fresh_config(&self, adamw: bool) -> Result<Self> {
        self.validate()?;
        let mut resolved = self.clone();
        if let Some(extension) = &mut resolved.decay_extension {
            let warmup = self.schedule_warmup(adamw);
            ensure!(
                extension.end_step > warmup,
                "decay_extension.end_step must be after warmup"
            );
            ensure!(
                extension.anchor.is_none(),
                "decay_extension.anchor is checkpoint-managed"
            );
            extension.anchor = Some(DecayAnchor {
                step: warmup,
                factor: 1.,
            });
        }
        resolved.validate()?;
        Ok(resolved)
    }

    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("muon_lr", self.muon_lr),
            ("aux_lr", self.aux_lr),
            ("max_grad_norm", self.max_grad_norm),
            ("muon_epsilon", self.muon_epsilon),
            ("rmsprop_epsilon", self.rmsprop_epsilon),
            ("adamw_lr", self.adamw_lr),
            ("adamw_epsilon", self.adamw_epsilon),
        ] {
            ensure!(
                value.is_finite() && value > 0.0,
                "{name} must be finite and positive"
            );
        }
        for (name, value) in [
            ("muon_momentum", self.muon_momentum),
            ("rmsprop_alpha", self.rmsprop_alpha),
            ("rmsprop_momentum", self.rmsprop_momentum),
            ("adamw_beta1", self.adamw_beta1),
            ("adamw_beta2", self.adamw_beta2),
        ] {
            ensure!((0.0..1.0).contains(&value), "{name} must be in [0, 1)");
        }
        ensure!(
            (0.0..=1.0).contains(&self.warmup_start_factor),
            "warmup_start_factor must be in [0, 1]"
        );
        ensure!(
            self.muon_weight_decay.is_finite() && self.muon_weight_decay >= 0.0,
            "muon_weight_decay must be finite and nonnegative"
        );
        ensure!(
            self.adamw_weight_decay.is_finite() && self.adamw_weight_decay >= 0.,
            "adamw_weight_decay must be finite and nonnegative"
        );
        ensure!(
            (0.0..=1.0).contains(&self.min_lr_factor),
            "min_lr_factor must be in [0, 1]"
        );
        ensure!(
            self.decay_steps == 0 || self.decay_steps > self.dit_warmup_steps,
            "decay_steps must be zero (disabled) or greater than dit_warmup_steps"
        );
        if let Some(extension) = &self.decay_extension {
            ensure!(
                extension.end_step > 0
                    && (0.0..=1.0).contains(&extension.min_lr_factor),
                "invalid decay extension endpoint or LR floor"
            );
            if let Some(anchor) = &extension.anchor {
                ensure!(
                    anchor.step < extension.end_step
                        && (extension.min_lr_factor..=1.0).contains(&anchor.factor),
                    "invalid decay extension anchor"
                );
            }
        }
        ensure!(
            (1..100).contains(&self.muon_ns_steps),
            "muon_ns_steps must be in 1..100"
        );
        ensure!(
            self.muon_ns_coefficients
                .iter()
                .all(|value| value.is_finite()),
            "muon_ns_coefficients must all be finite"
        );
        Ok(())
    }
}

pub(super) fn lr_multiplier(config: &OptimizerConfig, adamw: bool, step: usize) -> f64 {
    let adamw = adamw || config.full_adamw;
    let warmup = config.schedule_warmup(adamw);
    let update = step.saturating_add(1);
    if update <= warmup {
        let progress = update as f64 / warmup.max(1) as f64;
        return config.warmup_start_factor + (1. - config.warmup_start_factor) * progress;
    }
    if let Some(extension) = &config.decay_extension
        && let Some(anchor) = &extension.anchor
        && update >= anchor.step
    {
        let progress = ((update - anchor.step) as f64
            / (extension.end_step - anchor.step) as f64)
            .min(1.);
        return extension.min_lr_factor
            + (anchor.factor - extension.min_lr_factor)
                * 0.5
                * (1. + (std::f64::consts::PI * progress).cos());
    }
    if !adamw || config.decay_steps == 0 {
        return 1.;
    }
    let progress = ((update - warmup) as f64 / (config.decay_steps - warmup) as f64).min(1.);
    config.min_lr_factor
        + (1. - config.min_lr_factor) * 0.5 * (1. + (std::f64::consts::PI * progress).cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vae_cosine_schedule_resumes_from_saved_rate() -> Result<()> {
        let saved = OptimizerConfig::default();
        let requested = OptimizerConfig {
            decay_extension: Some(DecayExtension {
                end_step: 75_000,
                min_lr_factor: 0.1,
                anchor: None,
            }),
            ..saved.clone()
        };
        let resumed = saved.resume_config(&requested, false, 51_000)?;
        assert_eq!(lr_multiplier(&resumed, false, 50_999), 1.);
        assert!((lr_multiplier(&resumed, false, 62_999) - 0.55).abs() < 1e-12);
        assert_eq!(lr_multiplier(&resumed, false, 74_999), 0.1);
        assert_eq!(resumed.resume_config(&requested, false, 63_000)?, resumed);

        let fresh = requested.fresh_config(false)?;
        assert_eq!(lr_multiplier(&fresh, false, 199), 1.);
        assert_eq!(lr_multiplier(&fresh, false, 74_999), 0.1);
        Ok(())
    }
}
