//! Batched Newton–Schulz orthogonalization, one independent matrix per batch row.
use burn::{prelude::*, tensor::FloatDType};
use super::{Item, Update, OptimizerConfig, cat, split};

pub(super) fn step(items: &[Item], (rows, cols): (usize, usize),
                   cfg: &OptimizerConfig, lr: f64, clip: Tensor<1>) -> Vec<Update> {
    let g = cat(items, |x| x.gradient.clone()) * clip;
    let m = cat(items, |x| x.momentum.clone()) * cfg.muon_momentum
        + g.clone() * (1. - cfg.muon_momentum);
    let direction = if cfg.muon_nesterov {
        g * (1. - cfg.muon_momentum) + m.clone() * cfg.muon_momentum
    } else { m.clone() };
    let direction = direction.reshape([items.len(), rows, cols]);
    let direction = if rows > cols { direction.swap_dims(1, 2) } else { direction };
    let dtype = if cfg.muon_bf16 { FloatDType::BF16 } else { FloatDType::F32 };
    let direction = direction.cast(dtype);
    // Independent Frobenius norms, with FP32 accumulation for BF16 inputs.
    let norm = direction.clone().cast(FloatDType::F32).square()
        .sum_dim(2).sum_dim(1).sqrt().clamp_min(cfg.muon_epsilon).cast(dtype);
    let mut x = direction / norm;
    let [a, b, c] = cfg.muon_ns_coefficients;
    for _ in 0..cfg.muon_ns_steps {
        let gram = x.clone().matmul(x.clone().swap_dims(1, 2));
        let polynomial = gram.clone() * b + gram.clone().matmul(gram) * c;
        x = x.clone() * a + polynomial.matmul(x);
    }
    let x = if rows > cols { x.swap_dims(1, 2) } else { x };
    let shape_scale = (rows as f64 / cols as f64).max(1.).sqrt();
    let delta = x.cast(FloatDType::F32).flatten(0, 2) * (lr * shape_scale);
    let weight = cat(items, |x| x.weight.clone()) * (1. - lr * cfg.muon_weight_decay) - delta;
    split(items, weight, m, None, 0)
}
