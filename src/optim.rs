//! Muon for hidden matrices, AdamW for DiT auxiliary parameters, and RMSprop for VAE.
use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use burn::{
    optim::{
        AdamW, AdamWConfig, AdamWState, AdaptiveMomentumState, CenteredState, Muon, MuonConfig,
        Optimizer as BurnOptimizer, RecordState, RmsProp, RmsPropConfig, RmsPropMomentumState,
        RmsPropState, SquareAvgState, StateSink,
        momentum::{Momentum, MomentumConfig, MomentumState},
    },
    prelude::*,
    tensor::{FloatDType, Gradients},
};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};

use crate::{
    checkpoint::{Entry, Parameters, flat},
    model::is_auxiliary,
};
/// in the manifest so normal subsequent resumes retain the same schedule.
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
    pub fn matches_for_resume(&self, configured: &Self, adamw: bool) -> bool {
        // The checkpoint includes both auxiliary optimizers. Only one is used per stage.
        let mut saved = self.clone();
        if adamw {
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
            "resume requires the original optimizer settings (use decay_extension to adjust the DiT schedule)"
        );
        self.validate()?;
        configured.validate()?;
        ensure!(
            adamw || (self.decay_extension.is_none() && configured.decay_extension.is_none()),
            "decay_extension is only supported for DiT"
        );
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
                } else {
                    ensure!(
                        self.decay_steps != 0 && request.end_step > self.decay_steps,
                        "decay_extension.end_step must extend the original cosine schedule"
                    );
                }
                // Finish warmup first if the saved checkpoint predates its end.
                let anchor_step = completed.max(self.dit_warmup_steps);
                let factor = lr_multiplier(self, true, anchor_step.saturating_sub(1));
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
            ensure!(adamw, "decay_extension is only supported for DiT");
            ensure!(
                extension.anchor.is_none(),
                "decay_extension.anchor is checkpoint-managed"
            );
            extension.anchor = Some(DecayAnchor {
                step: self.dit_warmup_steps,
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
                extension.end_step > self.dit_warmup_steps
                    && (0.0..=1.0).contains(&extension.min_lr_factor),
                "invalid DiT decay extension endpoint or LR floor"
            );
            if let Some(anchor) = &extension.anchor {
                ensure!(
                    anchor.step >= self.dit_warmup_steps
                        && anchor.step < extension.end_step
                        && (extension.min_lr_factor..=1.0).contains(&anchor.factor),
                    "invalid DiT decay extension anchor"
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

fn lr_multiplier(config: &OptimizerConfig, adamw: bool, step: usize) -> f64 {
    let warmup = if adamw {
        config.dit_warmup_steps
    } else {
        config.warmup_steps
    };
    let update = step.saturating_add(1);
    if update <= warmup {
        let progress = update as f64 / warmup.max(1) as f64;
        return config.warmup_start_factor + (1. - config.warmup_start_factor) * progress;
    }
    if adamw {
        if let Some(extension) = &config.decay_extension {
            if let Some(anchor) = &extension.anchor {
                if update >= anchor.step {
                    let progress = ((update - anchor.step) as f64
                        / (extension.end_step - anchor.step) as f64)
                        .min(1.);
                    return extension.min_lr_factor
                        + (anchor.factor - extension.min_lr_factor)
                            * 0.5
                            * (1. + (std::f64::consts::PI * progress).cos());
                }
            }
        }
    }
    if !adamw || config.decay_steps == 0 {
        return 1.;
    }
    let progress = ((update - warmup) as f64 / (config.decay_steps - warmup) as f64).min(1.);
    config.min_lr_factor
        + (1. - config.min_lr_factor) * 0.5 * (1. + (std::f64::consts::PI * progress).cos())
}

fn state_key(name: &str, state: &str) -> String {
    format!("optimizer.{state}.{name}")
}

enum State {
    Muon(MomentumState<2>),
    AdamW(AdamWState<1>),
    RmsProp(RmsPropState<1>),
}

pub struct Optimizer {
    states: BTreeMap<String, State>,
    pub config: OptimizerConfig,
    adamw: bool,
    muon: Muon,
    muon_momentum: Momentum,
    adamw_matrix: AdamW,
    adamw_vector: AdamW,
    rmsprop: RmsProp,
}

fn uses_muon(name: &str, shape: &[usize], adamw: bool) -> bool {
    shape.len() == 2 && !is_auxiliary(name) && !(adamw && name == "input.weight")
}

impl Optimizer {
    pub fn new(
        p: &Parameters<'_>,
        config: OptimizerConfig,
        adamw: bool,
        archive: Option<&SafeTensors<'_>>,
    ) -> Result<Self> {
        let mut states = BTreeMap::new();
        for (name, param) in p.values.borrow().iter() {
            let device = param.value.device().without_autodiff();
            let load = |slot| -> Result<Tensor<1>> {
                match archive {
                    Some(archive) => flat(archive, &state_key(name, slot), &param.shape, &device),
                    None => Ok(Tensor::zeros(param.value.dims(), &device)),
                }
            };
            let momentum = load("momentum")?;
            let state = if uses_muon(name, &param.shape, adamw) {
                State::Muon(MomentumState::new(
                    momentum.reshape([param.shape[0], param.shape[1]]),
                ))
            } else if adamw {
                let updates = match archive {
                    Some(archive) => {
                        let key = state_key(name, "updates");
                        let view = archive
                            .tensor(&key)
                            .with_context(|| format!("read {key}"))?;
                        ensure!(
                            view.shape() == [1] && view.dtype() == Dtype::I64,
                            "invalid counter {key}"
                        );
                        usize::try_from(i64::from_le_bytes(view.data().try_into()?))
                            .with_context(|| format!("invalid counter {key}"))?
                    }
                    None => 0,
                };
                State::AdamW(AdamWState::new(AdaptiveMomentumState::new(
                    updates,
                    momentum,
                    load("square_avg")?,
                )))
            } else {
                let average = load("square_avg")?;
                let momentum =
                    (config.rmsprop_momentum > 0.).then(|| RmsPropMomentumState::new(momentum));
                State::RmsProp(RmsPropState::new(
                    SquareAvgState::new(average.clone()),
                    CenteredState::new(None, average),
                    momentum,
                ))
            };
            states.insert(name.clone(), state);
        }

        let [a, b, c] = config.muon_ns_coefficients;
        // Keep the checkpoint's FP32 EMA convention before Burn's orthogonalization.
        let muon_momentum = Momentum::new(
            &MomentumConfig::new()
                .with_momentum(config.muon_momentum)
                .with_dampening(config.muon_momentum),
        );
        let muon = MuonConfig::new()
            .with_momentum(MomentumConfig::new().with_momentum(0.).with_dampening(0.))
            .with_ns_coefficients((a as f32, b as f32, c as f32))
            .with_ns_steps(config.muon_ns_steps)
            .with_epsilon(config.muon_epsilon as f32)
            .build();
        let adamw_config = AdamWConfig::new()
            .with_beta_1(config.adamw_beta1 as f32)
            .with_beta_2(config.adamw_beta2 as f32)
            .with_epsilon(config.adamw_epsilon as f32);
        let adamw_matrix = adamw_config
            .clone()
            .with_weight_decay(config.adamw_weight_decay as f32)
            .build();
        let adamw_vector = adamw_config.with_weight_decay(0.).build();
        let rmsprop = RmsPropConfig::new()
            .with_alpha(config.rmsprop_alpha as f32)
            .with_momentum(config.rmsprop_momentum as f32)
            .with_epsilon(config.rmsprop_epsilon as f32)
            .build();
        Ok(Self {
            states,
            config,
            adamw,
            muon,
            muon_momentum,
            adamw_matrix,
            adamw_vector,
            rmsprop,
        })
    }

    pub fn accumulate(
        p: &Parameters<'_>,
        grads: &Gradients,
        total: &mut BTreeMap<String, Tensor<1>>,
    ) {
        for (name, parameter) in p.values.borrow().iter() {
            if let Some(grad) = parameter.value.grad(grads) {
                let grad = if let Some(previous) = total.remove(name) {
                    previous + grad
                } else {
                    grad
                };
                total.insert(name.clone(), grad);
            }
        }
    }

    pub fn step(
        &mut self,
        p: &Parameters<'_>,
        gradients: BTreeMap<String, Tensor<1>>,
        step: usize,
    ) -> Result<f64> {
        ensure!(!gradients.is_empty(), "backward pass produced no gradients");
        let norm = Tensor::cat(
            gradients
                .values()
                .map(|g| g.clone().square().sum())
                .collect(),
            0,
        )
        .sum()
        .sqrt()
        .try_into_scalar::<f32>()? as f64;
        ensure!(
            norm.is_finite(),
            "non-finite gradient norm at step {}",
            step + 1
        );
        let clip = (self.config.max_grad_norm / (norm + 1e-6)).min(1.);
        let scale = lr_multiplier(&self.config, self.adamw, step);
        let mut weights = p.values.borrow_mut();
        for (name, gradient) in gradients {
            let parameter = weights.get_mut(&name).unwrap();
            let weight = parameter.value.clone().without_autodiff();
            let gradient = gradient * clip;
            let state = self.states.get_mut(&name).unwrap();
            let value = match state {
                State::Muon(state) => {
                    let [rows, columns] = [parameter.shape[0], parameter.shape[1]];
                    let gradient = gradient.reshape([rows, columns]);
                    let (average, next) = self
                        .muon_momentum
                        .transform(gradient.clone(), Some(state.clone()));
                    *state = next;
                    let direction = if self.config.muon_nesterov {
                        gradient.clone() + (average - gradient) * self.config.muon_momentum
                    } else {
                        average
                    };
                    let direction = if rows > columns {
                        direction.transpose()
                    } else {
                        direction
                    };
                    let dtype = if self.config.muon_bf16 {
                        FloatDType::BF16
                    } else {
                        FloatDType::F32
                    };
                    let zero = Tensor::<2>::zeros(direction.dims(), &weight.device()).cast(dtype);
                    // A wide or square input has unit LR scaling in Burn. Apply the
                    // original shape scaling and decoupled decay to the FP32 weights.
                    let (negative_direction, _) =
                        self.muon.step(1., zero, direction.cast(dtype), None);
                    let negative_direction = if rows > columns {
                        negative_direction.transpose()
                    } else {
                        negative_direction
                    };
                    let lr = self.config.muon_lr * scale;
                    let shape_scale = (rows as f64 / columns as f64).max(1.).sqrt();
                    weight * (1. - lr * self.config.muon_weight_decay)
                        + negative_direction
                            .cast(FloatDType::F32)
                            .reshape([rows * columns])
                            * (lr * shape_scale)
                }
                State::AdamW(state) => {
                    let optimizer = if parameter.shape.len() >= 2 {
                        &self.adamw_matrix
                    } else {
                        &self.adamw_vector
                    };
                    let (weight, next) = optimizer.step(
                        self.config.adamw_lr * scale,
                        weight,
                        gradient,
                        Some(state.clone()),
                    );
                    *state = next.expect("AdamW returns its updated moments");
                    weight
                }
                State::RmsProp(state) => {
                    let (weight, next) = self.rmsprop.step(
                        self.config.aux_lr * scale,
                        weight,
                        gradient,
                        Some(state.clone()),
                    );
                    *state = next.expect("RMSprop returns its updated square average");
                    weight
                }
            };
            parameter.value = value.autodiff().require_grad();
        }
        Ok(norm)
    }

    pub fn entries(&self, p: &Parameters<'_>) -> Result<Vec<(String, Entry)>> {
        let mut entries = Vec::new();
        for (name, parameter) in p.values.borrow().iter() {
            let pack =
                |tensor: &Tensor<1>| Entry::float_as(tensor.clone(), parameter.shape.clone());
            let mut save = |slot, entry| entries.push((state_key(name, slot), entry));
            match &self.states[name] {
                State::Muon(state) => {
                    save(
                        "momentum",
                        recorded_tensor(state, "velocity", &parameter.shape)?,
                    );
                }
                State::AdamW(state) => {
                    save("momentum", pack(&state.momentum.moment_1)?);
                    save("square_avg", pack(&state.momentum.moment_2)?);
                    save("updates", Entry::counter(state.momentum.time.try_into()?));
                }
                State::RmsProp(state) => {
                    let momentum = match &state.momentum {
                        Some(state) => recorded_tensor(state, "buf", &parameter.shape)?,
                        None => Entry::float_as(
                            Tensor::<1>::zeros(
                                parameter.value.dims(),
                                &parameter.value.device().without_autodiff(),
                            ),
                            parameter.shape.clone(),
                        )?,
                    };
                    save("momentum", momentum);
                    save("square_avg", pack(&state.square_avg.square_avg)?);
                }
            }
        }
        Ok(entries)
    }
}

fn recorded_tensor(state: &impl RecordState, name: &str, shape: &[usize]) -> Result<Entry> {
    let mut sink = StateSink::default();
    state.state_flatten("", &mut sink);
    let (_, data) = sink
        .tensors
        .into_iter()
        .find(|(key, _)| key == name)
        .with_context(|| format!("Burn optimizer state is missing {name}"))?;
    Entry::float_data(data, shape.to_vec())
}
