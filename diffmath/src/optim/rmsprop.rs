//! Group VAE auxiliary tensors without changing their checkpoint layout.
use burn::prelude::*;
use super::{Item, Update, OptimizerConfig, cat, split};

pub(super) fn step(items: &[Item], cfg: &OptimizerConfig, lr: f64, clip: Tensor<1>) -> Vec<Update> {
    let g = cat(items, |x| x.gradient.clone()) * clip;
    let v = cat(items, |x| x.square_avg.as_ref().expect("RMSprop state").clone()) * cfg.rmsprop_alpha
        + g.clone().square() * (1. - cfg.rmsprop_alpha);
    let m = cat(items, |x| x.momentum.clone()) * cfg.rmsprop_momentum
        + g / (v.clone().sqrt() + cfg.rmsprop_epsilon);
    let weight = cat(items, |x| x.weight.clone()) - m.clone() * lr;
    split(items, weight, m, Some(v), 0)
}
