//! Explicit forward and backward stages for the eager training path.
use super::*;
use crate::model::dit::Tables;

pub(super) fn forward_packed(model: &MathDit, inputs: &Inputs, tables: &Tables<'_>,
                             groups: &[usize], rows: usize) -> Loss {
    let (total, diffusion, length_nll) = model.grouped_loss(inputs, tables, groups, rows);
    Loss { total, metrics: vec![("diffusion", diffusion), ("length_nll", length_nll)] }
}

pub(super) fn backward(weights: &ModelWeights<'_, '_>, loss: Loss, weight: f64) {
    let total = if weight == 1. { loss.total } else { loss.total * weight };
    let gradients = timing::measure("autodiff_backward", || total.backward());
    timing::measure("gradient_accumulate", || weights.accumulate(gradients));
}
