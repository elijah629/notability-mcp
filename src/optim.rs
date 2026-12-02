//! Shape-batched optimizers with FP32 master weights and checkpoint-compatible state.
mod adamw;
mod gradients;
mod muon;
mod rmsprop;
mod schedule;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use safetensors::{Dtype, SafeTensors};
use crate::{checkpoint::{Entry, Parameters, flat}, model::is_auxiliary, training::timing};
pub use schedule::OptimizerConfig;
#[cfg(test)]
pub use schedule::{DecayAnchor, DecayExtension};
use schedule::lr_multiplier;

// Bound fusion fan-in and temporary workspace. All operations within a group
// run on the device, without reading gradients or moments back to the host.
const GROUP_LIMIT: usize = 16;

struct State {
    momentum: Tensor<1>,
    square_avg: Option<Tensor<1>>,
    updates: usize,
}

struct Item {
    name: String,
    weight: Tensor<1>,
    gradient: Tensor<1>,
    momentum: Tensor<1>,
    square_avg: Option<Tensor<1>>,
}

struct Update {
    name: String,
    weight: Tensor<1>,
    momentum: Tensor<1>,
    square_avg: Option<Tensor<1>>,
    updates: usize,
}

fn cat(items: &[Item], select: impl Fn(&Item) -> Tensor<1>) -> Tensor<1> {
    Tensor::cat(items.iter().map(select).collect(), 0)
}

fn split(items: &[Item], weight: Tensor<1>, momentum: Tensor<1>,
         square_avg: Option<Tensor<1>>, updates: usize) -> Vec<Update> {
    let mut offset = 0;
    items.iter().map(|item| {
        let end = offset + item.weight.dims()[0];
        let range = offset..end;
        offset = end;
        Update {
            name: item.name.clone(),
            weight: weight.clone().slice_dim(0, range.clone()),
            momentum: momentum.clone().slice_dim(0, range.clone()),
            square_avg: square_avg.as_ref().map(|v| v.clone().slice_dim(0, range)),
            updates,
        }
    }).collect()
}

fn state_key(name: &str, state: &str) -> String {
    format!("optimizer.{state}.{name}")
}

fn uses_muon(name: &str, shape: &[usize], adamw: bool) -> bool {
    shape.len() == 2 && !is_auxiliary(name) && !(adamw && name == "input.weight")
}

pub struct Optimizer {
    states: BTreeMap<String, State>,
    pub config: OptimizerConfig,
    adamw: bool,
}

impl Optimizer {
    pub fn new(p: &Parameters<'_>, config: OptimizerConfig, adamw: bool,
               archive: Option<&SafeTensors<'_>>) -> Result<Self> {
        let adamw = adamw || config.full_adamw;
        let mut states = BTreeMap::new();
        for (name, param) in p.values.borrow().iter() {
            let device = param.value.device().without_autodiff();
            let load = |slot| -> Result<Tensor<1>> {
                match archive {
                    Some(archive) => flat(archive, &state_key(name, slot), &param.shape, &device),
                    None => Ok(Tensor::zeros(param.value.dims(), &device)),
                }
            };
            let muon = !config.full_adamw && uses_muon(name, &param.shape, adamw);
            let updates = if !muon && adamw {
                match archive {
                    Some(archive) => {
                        let key = state_key(name, "updates");
                        let view = archive.tensor(&key).with_context(|| format!("read {key}"))?;
                        ensure!(view.shape() == [1] && view.dtype() == Dtype::I64, "invalid counter {key}");
                        usize::try_from(i64::from_le_bytes(view.data().try_into()?))
                            .with_context(|| format!("invalid counter {key}"))?
                    }
                    None => 0,
                }
            } else { 0 };
            states.insert(name.clone(), State {
                momentum: load("momentum")?,
                square_avg: if muon { None } else { Some(load("square_avg")?) },
                updates,
            });
        }
        Ok(Self { states, config, adamw })
    }

    pub fn gradient_norm(gradients: &BTreeMap<String, Tensor<1>>) -> Result<Tensor<1>> {
        gradients::norm(gradients)
    }

    pub fn clip_factor(&self, norm: Tensor<1>) -> Tensor<1> {
        ((norm + 1e-6).recip() * self.config.max_grad_norm).clamp_max(1.)
    }

    pub fn step(&mut self, p: &Parameters<'_>, gradients: BTreeMap<String, Tensor<1>>,
                clip: Tensor<1>, step: usize,
                fixed: Option<&crate::hip_graph::FixedWeights>) -> Result<()> {
        let scale = lr_multiplier(&self.config, self.adamw, step);
        let mut weights = p.values.borrow_mut();
        let mut matrices = BTreeMap::<(usize, usize), Vec<Item>>::new();
        let mut auxiliary = BTreeMap::<(usize, bool), Vec<Item>>::new();
        for (name, gradient) in gradients {
            let parameter = &weights[&name];
            let state = &self.states[&name];
            let item = Item {
                name: name.clone(),
                weight: parameter.value.clone().without_autodiff(),
                gradient,
                momentum: state.momentum.clone(),
                square_avg: state.square_avg.clone(),
            };
            if !self.config.full_adamw && uses_muon(&name, &parameter.shape, self.adamw) {
                matrices.entry((parameter.shape[0], parameter.shape[1])).or_default().push(item);
            } else {
                let key = if self.adamw {
                    (state.updates.checked_add(1).context("AdamW counter overflow")?, parameter.shape.len() >= 2)
                } else { (0, false) };
                auxiliary.entry(key).or_default().push(item);
            }
        }

        let mut apply = |updates: Vec<Update>| -> Result<()> {
            for next in updates {
                let state = self.states.get_mut(&next.name).expect("optimizer state");
                state.momentum = next.momentum;
                state.square_avg = next.square_avg;
                state.updates = next.updates;
                let parameter = weights.get_mut(&next.name).expect("parameter");
                if let Some(fixed) = fixed {
                    // Graph-bound weights must retain their original storage.
                    // Materialize the sliced update before copying into that storage.
                    fixed.update(&next.name, next.weight + 0.)?;
                } else {
                    parameter.value = next.weight;
                }
            }
            Ok(())
        };
        let config = &self.config;
        for (shape, group) in matrices {
            for items in group.chunks(GROUP_LIMIT) {
                let next = timing::measure("muon_math", || muon::step(items, shape, config, config.muon_lr * scale, clip.clone()));
                timing::measure("optimizer_writeback", || apply(next))?;
            }
        }
        for ((updates, decay), group) in auxiliary {
            for items in group.chunks(GROUP_LIMIT) {
                let next = if self.adamw {
                    timing::measure("adamw_math", || adamw::step(items, config, config.adamw_lr * scale, clip.clone(), updates, decay))
                } else {
                    timing::measure("rmsprop_math", || rmsprop::step(items, config, config.aux_lr * scale, clip.clone()))
                };
                timing::measure("optimizer_writeback", || apply(next))?;
            }
        }
        Ok(())
    }

    pub fn entries(&self, p: &Parameters<'_>) -> Result<Vec<(String, Entry)>> {
        let mut entries = Vec::new();
        for (name, parameter) in p.values.borrow().iter() {
            let state = &self.states[name];
            let pack = |tensor: &Tensor<1>| Entry::float_as(tensor.clone(), parameter.shape.clone());
            entries.push((state_key(name, "momentum"), pack(&state.momentum)?));
            if let Some(avg) = &state.square_avg {
                entries.push((state_key(name, "square_avg"), pack(avg)?));
                if self.adamw {
                    entries.push((state_key(name, "updates"), Entry::counter(state.updates.try_into()?)));
                }
            }
        }
        Ok(entries)
    }
}
