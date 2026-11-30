//! Muon for hidden matrices and RMSprop for auxiliary parameters.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use tch::{COptimizer, Kind, Tensor, nn, no_grad};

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
        }
    }
}

impl OptimizerConfig {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("muon_lr", self.muon_lr),
            ("aux_lr", self.aux_lr),
            ("max_grad_norm", self.max_grad_norm),
            ("muon_epsilon", self.muon_epsilon),
            ("rmsprop_epsilon", self.rmsprop_epsilon),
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
        }
    }
}

pub struct Optimizer {
    config: OptimizerConfig,
    muon: BTreeMap<(i64, i64), Vec<Parameter>>,
    aux: Vec<Parameter>,
    // Only use LibTorch's optimizer to clear gradients with set_to_none semantics.
    clear_gradients: COptimizer,
}

impl Optimizer {
    pub fn new(
        variables: &nn::VarStore,
        config: OptimizerConfig,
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
            "expected both Muon and RMSprop parameters"
        );
        Ok(Self {
            config,
            muon,
            aux,
            clear_gradients,
        })
    }

    pub fn zero_grad(&self) -> Result<()> {
        Ok(self.clear_gradients.zero_grad()?)
    }

    pub fn step(&mut self, step: usize) -> Result<f64> {
        no_grad(|| {
            let gradients: Vec<_> = self
                .parameters()
                .filter_map(|parameter| {
                    let grad = parameter.value.grad();
                    grad.defined().then(|| grad.flatten(0, -1))
                })
                .collect();
            ensure!(!gradients.is_empty(), "backward pass produced no gradients");
            let norm = f64::try_from(Tensor::f_cat(&gradients, 0)?.f_norm()?)?;
            ensure!(
                norm.is_finite(),
                "non-finite gradient norm at step {}",
                step + 1
            );
            let coefficient = (self.config.max_grad_norm / (norm + 1e-6)).min(1.0);
            let progress = ((step as f64 + 1.0) / self.config.warmup_steps.max(1) as f64).min(1.0);
            let multiplier = self.config.warmup_start_factor
                + (1.0 - self.config.warmup_start_factor) * progress;
            let muon_lr = multiplier * self.config.muon_lr;
            let aux_lr = multiplier * self.config.aux_lr;
            for (&shape, group) in &mut self.muon {
                step_muon(group, shape, &self.config, muon_lr, coefficient)?;
            }
            step_rmsprop(&mut self.aux, &self.config, aux_lr, coefficient)?;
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
            }
        }
        values
    }

    pub fn restore(&mut self, values: &mut HashMap<String, Tensor>) -> Result<()> {
        for parameter in self.muon.values_mut().flatten().chain(self.aux.iter_mut()) {
            restore_tensor(values, &parameter.name, "momentum", &mut parameter.momentum)?;
            if let Some(square_avg) = &mut parameter.square_avg {
                restore_tensor(values, &parameter.name, "square_avg", square_avg)?;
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
    let mut parameters = active(parameters);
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
    for (((parameter, _), momentum), delta) in parameters
        .iter_mut()
        .zip(buffers.f_unbind(0)?)
        .zip(delta.f_unbind(0)?)
    {
        parameter.momentum.f_copy_(&momentum)?;
        let _ = parameter.value.f_mul_scalar_(decay)?;
        let _ = parameter.value.f_sub_(&delta)?;
    }
    Ok(())
}

fn step_rmsprop(
    parameters: &mut [Parameter],
    config: &OptimizerConfig,
    lr: f64,
    clip: f64,
) -> Result<()> {
    let mut parameters = active(parameters);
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

    let updates = avg
        .f_split_with_sizes(&lengths, 0)?
        .into_iter()
        .zip(momentum.f_split_with_sizes(&lengths, 0)?)
        .zip(delta.f_split_with_sizes(&lengths, 0)?);
    for ((parameter, _), ((avg, momentum), delta)) in parameters.iter_mut().zip(updates) {
        let shape = parameter.value.size();
        parameter
            .square_avg
            .as_mut()
            .expect("RMSprop state")
            .f_copy_(&avg.f_reshape(shape.as_slice())?)?;
        parameter
            .momentum
            .f_copy_(&momentum.f_reshape(shape.as_slice())?)?;
        let _ = parameter
            .value
            .f_sub_(&delta.f_reshape(shape.as_slice())?)?;
    }
    Ok(())
}
