//! Bounded multi-tensor reduction; retain the scalar on the GPU for clipping.
use std::collections::BTreeMap;
use anyhow::{Result, ensure};
use burn::prelude::*;

pub(super) fn norm(gradients: &BTreeMap<String, Tensor<1>>) -> Result<Tensor<1>> {
    ensure!(!gradients.is_empty(), "backward pass produced no gradients");
    let mut squares: Vec<_> = gradients.values().cloned().collect::<Vec<_>>()
        .chunks(super::GROUP_LIMIT)
        .map(|group| Tensor::cat(group.to_vec(), 0).square().sum())
        .collect();
    while squares.len() > 1 {
        squares = squares.chunks(super::GROUP_LIMIT)
            .map(|group| Tensor::cat(group.to_vec(), 0).sum()).collect();
    }
    Ok(squares.pop().expect("nonempty gradients").sqrt())
}
