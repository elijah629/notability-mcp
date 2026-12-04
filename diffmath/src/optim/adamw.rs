//! Group auxiliary parameters by bias-correction counter and decay policy.
use burn::prelude::*;
use super::{Item, Update, OptimizerConfig, cat, split};

pub(super) fn step(items: &[Item], cfg: &OptimizerConfig, lr: f64,
                   clip: Tensor<1>, updates: usize, decay: bool) -> Vec<Update> {
    let g = cat(items, |x| x.gradient.clone()) * clip;
    let m = cat(items, |x| x.momentum.clone()) * cfg.adamw_beta1
        + g.clone() * (1. - cfg.adamw_beta1);
    let v = cat(items, |x| x.square_avg.as_ref().expect("AdamW state").clone()) * cfg.adamw_beta2
        + g.square() * (1. - cfg.adamw_beta2);
    let correction1 = 1. - cfg.adamw_beta1.powf(updates as f64);
    let correction2 = 1. - cfg.adamw_beta2.powf(updates as f64);
    let delta = m.clone() / ((v.clone() / correction2).sqrt() + cfg.adamw_epsilon)
        * (lr / correction1);
    let decay = if decay { 1. - lr * cfg.adamw_weight_decay } else { 1. };
    let weight = cat(items, |x| x.weight.clone()) * decay - delta;
    split(items, weight, m, Some(v), updates)
}
