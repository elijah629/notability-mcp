//! Muon for hidden matrices; AdamW for DiT auxiliary parameters, RMSprop for VAE.

use std::{
    collections::{BTreeMap, HashMap},
    ffi::{c_char, c_void},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use tch::{COptimizer, Kind, Tensor, nn, no_grad};

use crate::runtime::torch_result;

unsafe extern "C" {
    fn diffmath_gradient_norm(
        gradients: *const *const c_void, size: usize, norm: *mut f64,
    ) -> *const c_char;
    fn diffmath_optimizer_writeback(
        updates: *const OptimizerUpdate, size: usize, decay: f64,
    ) -> *const c_char;
}

#[repr(C)]
struct OptimizerUpdate {
    value: *const c_void,
    momentum: *const c_void,
    next_momentum: *const c_void,
    delta: *const c_void,
    square_avg: *const c_void,
    next_square_avg: *const c_void,
}

fn tensor_pointers<'a>(tensors: impl IntoIterator<Item = &'a Tensor>) -> Vec<*const c_void> {
    tensors.into_iter().map(|tensor| tensor.as_ptr().cast()).collect()
}

fn writeback(
    parameters: &[(&mut Parameter, Tensor)],
    momentum: &[Tensor],
    delta: &[Tensor],
    square_avg: Option<&[Tensor]>,
    decay: f64,
) -> Result<()> {
    let updates: Vec<_> = parameters.iter().enumerate().map(|(i, (parameter, _))| {
        let (square_avg, next_square_avg) = match square_avg {
            Some(next) => (
                parameter.square_avg.as_ref().expect("optimizer second moment").as_ptr().cast(),
                next[i].as_ptr().cast(),
            ),
            None => (std::ptr::null(), std::ptr::null()),
        };
        OptimizerUpdate {
            value: parameter.value.as_ptr().cast(),
            momentum: parameter.momentum.as_ptr().cast(),
            next_momentum: momentum[i].as_ptr().cast(),
            delta: delta[i].as_ptr().cast(),
            square_avg,
            next_square_avg,
        }
    }).collect();
    // All tensor handles and the array remain alive during the call.
    unsafe { torch_result(diffmath_optimizer_writeback(updates.as_ptr(), updates.len(), decay)) }
        .context("apply batched optimizer updates")
}

fn split_updates(flat: &Tensor, lengths: &[i64], parameters: &[(&mut Parameter, Tensor)]) -> Result<Vec<Tensor>> {
    flat.f_split_with_sizes(lengths, 0)?.into_iter().zip(parameters)
        .map(|(update, (parameter, _))| Ok(update.f_view(parameter.value.size().as_slice())?))
        .collect()
}

/// Opt-in DiT cosine extension. The anchor is resolved at resume and saved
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
                ensure!(request.anchor.is_none(), "decay_extension.anchor is checkpoint-managed");
                if let Some(previous) = previous {
                    ensure!(previous.anchor.is_some(), "checkpoint is missing its decay extension anchor");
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
                    anchor: Some(DecayAnchor { step: anchor_step, factor }),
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
            ensure!(extension.anchor.is_none(), "decay_extension.anchor is checkpoint-managed");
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

struct Parameter {
    name: String,
    value: Tensor,
    momentum: Tensor,
    square_avg: Option<Tensor>,
    updates: i64,
}

impl Parameter {
    fn new(name: String, value: Tensor, use_muon: bool) -> Self {
        let momentum = value.zeros_like();
        let square_avg = (!use_muon).then(|| value.zeros_like());
        Self {
            name,
            value,
            momentum,
            square_avg,
            updates: 0,
        }
    }
}

pub struct Optimizer {
    config: OptimizerConfig,
    adamw: bool,
    muon: BTreeMap<(i64, i64), Vec<Parameter>>,
    aux: Vec<Parameter>,
    // Only use LibTorch's optimizer to clear gradients with set_to_none semantics.
    clear_gradients: COptimizer,
}

pub enum OptimizerPhase {
    GradNorm,
    Muon,
    Auxiliary,
}

impl Optimizer {
    pub fn new(
        variables: &nn::VarStore,
        config: OptimizerConfig,
        adamw: bool,
        auxiliary: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        config.validate()?;
        let mut muon = BTreeMap::<_, Vec<_>>::new();
        let mut aux = Vec::new();
        let mut clear_gradients = COptimizer::sgd(0.0, 0.0, 0.0, 0.0, false)?;
        let mut variables: Vec<_> = variables.variables().into_iter().collect();
        variables.sort_unstable_by(|left, right| left.0.cmp(&right.0));
        for (name, value) in variables {
            if !value.requires_grad() {
                continue;
            }
            clear_gradients.add_parameters(&value, 0)?;
            match value.size().as_slice() {
                [rows, columns] if !auxiliary(&name) => {
                    muon.entry((*rows, *columns))
                        .or_default()
                        .push(Parameter::new(name, value, true));
                }
                _ => aux.push(Parameter::new(name, value, false)),
            }
        }
        ensure!(
            !muon.is_empty() && !aux.is_empty(),
            "expected both Muon and auxiliary parameters"
        );
        Ok(Self {
            config,
            adamw,
            muon,
            aux,
            clear_gradients,
        })
    }

    pub fn zero_grad(&self) -> Result<()> {
        Ok(self.clear_gradients.zero_grad()?)
    }

    pub fn step(&mut self, step: usize, mut finish: impl FnMut(OptimizerPhase)) -> Result<f64> {
        no_grad(|| {
            let gradients: Vec<_> = self
                .parameters()
                .filter_map(|parameter| {
                    let grad = parameter.value.grad();
                    grad.defined().then(|| grad.flatten(0, -1))
                })
                .collect();
            ensure!(!gradients.is_empty(), "backward pass produced no gradients");
            let pointers = tensor_pointers(&gradients);
            let mut norm = 0.;
            // The tensors and pointer array stay alive for the call.
            unsafe { torch_result(diffmath_gradient_norm(pointers.as_ptr(), pointers.len(), &mut norm)) }
                .context("compute global gradient norm")?;
            ensure!(
                norm.is_finite(),
                "non-finite gradient norm at step {}",
                step + 1
            );
            let coefficient = (self.config.max_grad_norm / (norm + 1e-6)).min(1.0);
            let multiplier = lr_multiplier(&self.config, self.adamw, step);
            let muon_lr = multiplier * self.config.muon_lr;
            let aux_lr = multiplier * if self.adamw {
                self.config.adamw_lr
            } else {
                self.config.aux_lr
            };
            finish(OptimizerPhase::GradNorm);
            for (&shape, group) in &mut self.muon {
                step_muon(group, shape, &self.config, muon_lr, coefficient)?;
            }
            finish(OptimizerPhase::Muon);
            if self.adamw {
                step_adamw(&mut self.aux, &self.config, aux_lr, coefficient)?;
            } else {
                step_rmsprop(&mut self.aux, &self.config, aux_lr, coefficient)?;
            }
            finish(OptimizerPhase::Auxiliary);
            Ok(norm)
        })
    }

    pub fn state(&self) -> Vec<(String, Tensor)> {
        let mut values = Vec::new();
        for parameter in self.parameters() {
            values.push((
                state_key(&parameter.name, "momentum"),
                parameter.momentum.shallow_clone(),
            ));
            if let Some(square_avg) = &parameter.square_avg {
                values.push((
                    state_key(&parameter.name, "square_avg"),
                    square_avg.shallow_clone(),
                ));
                if self.adamw {
                    values.push((
                        state_key(&parameter.name, "updates"),
                        Tensor::from_slice(&[parameter.updates]).to_device(parameter.value.device()),
                    ));
                }
            }
        }
        values
    }

    pub fn restore(&mut self, values: &mut HashMap<String, Tensor>) -> Result<()> {
        for parameter in self.muon.values_mut().flatten().chain(self.aux.iter_mut()) {
            restore_tensor(values, &parameter.name, "momentum", &mut parameter.momentum)?;
            if let Some(square_avg) = &mut parameter.square_avg {
                restore_tensor(values, &parameter.name, "square_avg", square_avg)?;
                if self.adamw {
                    let key = state_key(&parameter.name, "updates");
                    let updates = values.remove(&key)
                        .with_context(|| format!("checkpoint missing {key}"))?;
                    ensure!(updates.size() == [1] && updates.kind() == Kind::Int64,
                        "invalid AdamW update counter {key}");
                    parameter.updates = updates.int64_value(&[0]);
                    ensure!(parameter.updates >= 0, "negative AdamW update counter {key}");
                }
            }
        }
        ensure!(
            !values.keys().any(|key| key.starts_with("optimizer.")),
            "checkpoint contains optimizer state for unknown parameters"
        );
        Ok(())
    }

    fn parameters(&self) -> impl Iterator<Item = &Parameter> {
        self.muon.values().flatten().chain(&self.aux)
    }
}

// Step is zero-based; warmup and decay use completed-update counts.
fn lr_multiplier(config: &OptimizerConfig, adamw: bool, step: usize) -> f64 {
    let warmup = if adamw { config.dit_warmup_steps } else { config.warmup_steps };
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
                        / (extension.end_step - anchor.step) as f64).min(1.);
                    return extension.min_lr_factor
                        + (anchor.factor - extension.min_lr_factor)
                            * 0.5 * (1. + (std::f64::consts::PI * progress).cos());
                }
            }
        }
    }
    if !adamw || config.decay_steps == 0 {
        return 1.;
    }
    let progress = ((update - warmup) as f64 / (config.decay_steps - warmup) as f64).min(1.);
    config.min_lr_factor + (1. - config.min_lr_factor) *
        0.5 * (1. + (std::f64::consts::PI * progress).cos())
}

fn state_key(name: &str, state: &str) -> String {
    format!("optimizer.{state}.{name}")
}

fn restore_tensor(
    values: &mut HashMap<String, Tensor>,
    name: &str,
    state: &str,
    destination: &mut Tensor,
) -> Result<()> {
    let key = state_key(name, state);
    let source = values
        .remove(&key)
        .with_context(|| format!("checkpoint missing {key}"))?;
    ensure!(
        source.size() == destination.size() && source.kind() == destination.kind(),
        "checkpoint tensor {key} has an incompatible shape or dtype"
    );
    Ok(destination.f_copy_(&source)?)
}

fn active(parameters: &mut [Parameter]) -> Vec<(&mut Parameter, Tensor)> {
    parameters
        .iter_mut()
        .filter_map(|parameter| {
            let grad = parameter.value.grad();
            grad.defined().then_some((parameter, grad))
        })
        .collect()
}

fn step_muon(
    parameters: &mut [Parameter],
    (rows, columns): (i64, i64),
    config: &OptimizerConfig,
    lr: f64,
    clip: f64,
) -> Result<()> {
    let parameters = active(parameters);
    if parameters.is_empty() {
        return Ok(());
    }
    let gradients: Vec<_> = parameters.iter().map(|(_, grad)| grad).collect();
    let gradients = Tensor::f_stack(&gradients, 0)?.f_mul_scalar(clip)?;
    let buffers: Vec<_> = parameters
        .iter()
        .map(|(parameter, _)| &parameter.momentum)
        .collect();
    let buffers = Tensor::f_stack(&buffers, 0)?.f_lerp(&gradients, 1.0 - config.muon_momentum)?;
    let update = if config.muon_nesterov {
        gradients.f_lerp(&buffers, config.muon_momentum)?
    } else {
        buffers.shallow_clone()
    };

    // With rows <= columns the Gram matrix has the smaller dimension. Batch
    // matrices of equal shape without sharing their norms or polynomial terms.
    let transposed = rows > columns;
    let update = if transposed {
        update.f_transpose(1, 2)?
    } else {
        update
    };
    let kind = if config.muon_bf16 {
        Kind::BFloat16
    } else {
        Kind::Float
    };
    let update = update.f_to_kind(kind)?;
    let norm = update
        .f_norm_scalaropt_dim(2.0, [1, 2], true)?
        .f_clamp_min(config.muon_epsilon)?;
    let mut update = update.f_div(&norm)?;
    let [a, b, c] = config.muon_ns_coefficients;
    for _ in 0..config.muon_ns_steps {
        let gram = update.f_bmm(&update.f_transpose(1, 2)?)?;
        let polynomial = gram.f_baddbmm(&gram, &gram, b, c)?;
        update = update.f_baddbmm(&polynomial, &update, a, 1.0)?;
    }
    let update = if transposed {
        update.f_transpose(1, 2)?
    } else {
        update
    };

    let shape_scale = (rows as f64 / columns as f64).max(1.0).sqrt();
    let delta = update
        .f_to_kind(gradients.kind())?
        .f_mul_scalar(lr * shape_scale)?;
    let decay = 1.0 - lr * config.muon_weight_decay;
    writeback(&parameters, &buffers.f_unbind(0)?, &delta.f_contiguous()?.f_unbind(0)?, None, decay)
}

fn step_rmsprop(
    parameters: &mut [Parameter],
    config: &OptimizerConfig,
    lr: f64,
    clip: f64,
) -> Result<()> {
    let parameters = active(parameters);
    if parameters.is_empty() {
        return Ok(());
    }
    let lengths: Vec<i64> = parameters
        .iter()
        .map(|(_, grad)| grad.numel() as i64)
        .collect();
    let flat = |get: for<'a> fn(&'a Parameter, &'a Tensor) -> &'a Tensor| -> Result<Tensor> {
        let views = parameters
            .iter()
            .map(|(parameter, grad)| get(parameter, grad).f_flatten(0, -1))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Tensor::f_cat(&views, 0)?)
    };
    let gradient = flat(|_, grad| grad)?.f_mul_scalar(clip)?;
    let avg = flat(|parameter, _| parameter.square_avg.as_ref().expect("RMSprop state"))?;
    let squared = gradient
        .f_square()?
        .f_mul_scalar(1.0 - config.rmsprop_alpha)?;
    let avg = avg.f_mul_scalar(config.rmsprop_alpha)?.f_add(&squared)?;
    let normalized = gradient.f_div(&avg.f_sqrt()?.f_add_scalar(config.rmsprop_epsilon)?)?;
    let momentum = flat(|parameter, _| &parameter.momentum)?
        .f_mul_scalar(config.rmsprop_momentum)?
        .f_add(&normalized)?;
    let delta = momentum.f_mul_scalar(lr)?;

    writeback(
        &parameters,
        &split_updates(&momentum, &lengths, &parameters)?,
        &split_updates(&delta, &lengths, &parameters)?,
        Some(&split_updates(&avg, &lengths, &parameters)?),
        1.,
    )
}

/// Batch AdamW by update count and decay policy. This preserves per-parameter
/// bias correction when a parameter has no gradient on some training steps.
fn step_adamw(
    parameters: &mut [Parameter],
    config: &OptimizerConfig,
    lr: f64,
    clip: f64,
) -> Result<()> {
    let mut groups = BTreeMap::<(i64, bool), Vec<(&mut Parameter, Tensor)>>::new();
    for (parameter, grad) in active(parameters) {
        parameter.updates += 1;
        let decay = parameter.value.dim() >= 2;
        groups.entry((parameter.updates, decay)).or_default().push((parameter, grad));
    }
    for ((step, decay), group) in groups {
        let lengths: Vec<i64> = group.iter().map(|(_, grad)| grad.numel() as i64).collect();
        let flat = |get: for<'a> fn(&'a Parameter, &'a Tensor) -> &'a Tensor| -> Result<Tensor> {
            let views = group.iter()
                .map(|(parameter, grad)| get(parameter, grad).f_flatten(0, -1))
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Tensor::f_cat(&views, 0)?)
        };
        let gradient = flat(|_, grad| grad)?.f_mul_scalar(clip)?;
        let momentum = flat(|parameter, _| &parameter.momentum)?
            .f_lerp(&gradient, 1. - config.adamw_beta1)?;
        let avg = flat(|parameter, _| parameter.square_avg.as_ref().expect("AdamW state"))?
            .f_lerp(&gradient.f_square()?, 1. - config.adamw_beta2)?;
        let correction1 = 1. - config.adamw_beta1.powf(step as f64);
        let correction2 = 1. - config.adamw_beta2.powf(step as f64);
        let denominator = avg.f_div_scalar(correction2)?.f_sqrt()?
            .f_add_scalar(config.adamw_epsilon)?;
        let delta = momentum.f_div(&denominator)?.f_mul_scalar(lr / correction1)?;
        writeback(
            &group,
            &split_updates(&momentum, &lengths, &group)?,
            &split_updates(&delta, &lengths, &group)?,
            Some(&split_updates(&avg, &lengths, &group)?),
            if decay { 1. - lr * config.adamw_weight_decay } else { 1. },
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch::Device;

    #[test]
    fn adamw_bias_correction_and_matrix_only_decay() {
        let config = OptimizerConfig::default();
        let matrix = Tensor::ones([1, 1], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        let scalar = Tensor::ones([1], (Kind::Float, Device::Cpu)).set_requires_grad(true);
        (&matrix.sum(Kind::Float) * 2. + &scalar.sum(Kind::Float) * 2.).backward();
        let mut parameters = [
            Parameter::new("matrix".into(), matrix, false),
            Parameter::new("scalar".into(), scalar, false),
        ];
        no_grad(|| step_adamw(&mut parameters, &config, 0.1, 1.)).unwrap();
        assert!((parameters[0].value.double_value(&[0, 0]) - 0.899).abs() < 1e-6);
        assert!((parameters[1].value.double_value(&[0]) - 0.9).abs() < 1e-6);
        no_grad(|| step_adamw(&mut parameters, &config, 0.1, 1.)).unwrap();
        assert!((parameters[0].value.double_value(&[0, 0]) - 0.798101).abs() < 1e-6);
        assert!((parameters[1].value.double_value(&[0]) - 0.8).abs() < 1e-6);
        assert_eq!(parameters[0].updates, 2);
    }

    #[test]
    fn extension_preserves_lr_and_survives_serialized_resume() -> Result<()> {
        let old = OptimizerConfig {
            dit_warmup_steps: 500,
            decay_steps: 125_000,
            ..Default::default()
        };
        // Verify old manifests still load without the optional field.
        let old: OptimizerConfig = serde_json::from_str(&serde_json::to_string(&old)?)?;
        let mut request = old.clone();
        request.decay_extension = Some(DecayExtension {
            end_step: 1_232_000,
            min_lr_factor: 0.01,
            anchor: None,
        });
        for completed in [250, 67_835, 125_000, 146_320] {
            let extended = old.resume_config(&request, true, completed)?;
            let start = completed.max(old.dit_warmup_steps);
            let old_lr = lr_multiplier(&old, true, start - 1);
            assert!((lr_multiplier(&extended, true, start - 1) - old_lr).abs() < 1e-12);
            assert!((lr_multiplier(&extended, true, start) - old_lr).abs() < 1e-9);
            assert!(lr_multiplier(&extended, true, start) <= old_lr + 1e-12);
            assert!((lr_multiplier(&extended, true, 1_231_999) - 0.01).abs() < 1e-12);
            assert!((lr_multiplier(&extended, true, 1_500_000) - 0.01).abs() < 1e-12);
            let persisted: OptimizerConfig = serde_json::from_str(&serde_json::to_string(&extended)?)?;
            let resumed = persisted.resume_config(&request, true, 200_000)?;
            assert_eq!(resumed, extended);
            assert_eq!(lr_multiplier(&resumed, true, 200_000), lr_multiplier(&extended, true, 200_000));
            assert!(extended.resume_config(&old, true, 200_000).is_err());
            let mut bad = request.clone();
            bad.muon_lr *= 2.;
            assert!(extended.resume_config(&bad, true, 200_000).is_err());
        }
        let fresh = request.fresh_config(true)?;
        assert_eq!(lr_multiplier(&fresh, true, 499), 1.);
        assert!((lr_multiplier(&fresh, true, 1_231_999) - 0.01).abs() < 1e-12);
        assert!(request.fresh_config(false).is_err());
        Ok(())
    }

    #[test]
    fn active_extension_can_shorten_from_the_current_rate() -> Result<()> {
        let original = OptimizerConfig {
            dit_warmup_steps: 500,
            decay_steps: 125_000,
            ..Default::default()
        };
        let mut request = original.clone();
        request.decay_extension = Some(DecayExtension {
            end_step: 1_232_000,
            min_lr_factor: 0.01,
            anchor: None,
        });
        let extended = original.resume_config(&request, true, 80_640)?;

        let completed = 105_836;
        let end_step = completed + 500;
        let floor = 0.1;
        request.decay_extension = Some(DecayExtension {
            end_step,
            min_lr_factor: floor,
            anchor: None,
        });
        assert!(original.resume_config(&request, true, completed).is_err());
        assert!(extended.resume_config(&request, true, end_step).is_err());
        let shortened = extended.resume_config(&request, true, completed)?;
        let anchor = lr_multiplier(&extended, true, completed - 1);
        assert!((lr_multiplier(&shortened, true, completed - 1) - anchor).abs() < 1e-12);
        assert!(lr_multiplier(&shortened, true, completed) <= anchor);
        assert!(lr_multiplier(&shortened, true, completed + 249) < anchor);
        for update in [end_step - 1, end_step, end_step + 500] {
            assert!((lr_multiplier(&shortened, true, update) - floor).abs() < 1e-12);
        }
        let persisted: OptimizerConfig = serde_json::from_str(&serde_json::to_string(&shortened)?)?;
        assert_eq!(persisted.resume_config(&request, true, end_step)?, shortened);
        request.decay_extension.as_mut().unwrap().min_lr_factor = 0.5;
        assert!(extended.resume_config(&request, true, completed).is_err());
        Ok(())
    }

    #[test]
    fn schedule_preserves_vae_and_reaches_dit_floor() {
        let config = OptimizerConfig::default();
        assert_eq!(lr_multiplier(&config, false, 199), 1.);
        assert_eq!(lr_multiplier(&config, false, 200_000), 1.);
        assert_eq!(lr_multiplier(&config, true, 999), 1.);
        assert!((lr_multiplier(&config, true, 75_499) - 0.55).abs() < 1e-10);
        assert!((lr_multiplier(&config, true, 149_999) - 0.1).abs() < 1e-10);
        assert!((lr_multiplier(&config, true, 200_000) - 0.1).abs() < 1e-10);
    }
}
