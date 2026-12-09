use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{FloatDType, activation},
};

use crate::checkpoint::ModelWeights;

use super::{
    super::layers::{Attention, AttentionMask, FeedForward, Rotary, layer_norm},
    ModelConfig, mask,
};

const MIXTURES: usize = 20;
const PARAMETERS: usize = MIXTURES * 6;
pub(super) const OUTPUTS: usize = PARAMETERS + 3;

struct Block {
    attention: Attention,
    attention_norm: nn::LayerNorm,
    feed_forward: FeedForward,
    feed_forward_norm: nn::LayerNorm,
}

impl Block {
    fn load(
        p: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        heads: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            attention: Attention::load(
                p,
                &format!("{path}.attention"),
                width,
                heads,
                true,
                device,
            )?,
            attention_norm: layer_norm(p, &format!("{path}.attention_norm"), width, device)?,
            feed_forward: FeedForward::load(p, &format!("{path}.ff"), width, width * 4, device)?,
            feed_forward_norm: layer_norm(p, &format!("{path}.ff_norm"), width, device)?,
        })
    }

    fn forward(&self, x: Tensor<3>, valid: &AttentionMask, rotary: &Rotary) -> Tensor<3> {
        let dtype = FloatDType::from(x.dtype());
        let normalized = self
            .attention_norm
            .forward(x.clone().cast(FloatDType::F32))
            .cast(dtype);
        let x = x + self.attention.self_attend(normalized, valid, Some(rotary));
        let normalized = self
            .feed_forward_norm
            .forward(x.clone().cast(FloatDType::F32));
        x + self.feed_forward.forward(normalized, activation::gelu)
    }
}

pub(super) struct PaperDecoder {
    trajectory: Vec<Block>,
    head_width: usize,
}

impl PaperDecoder {
    pub(super) fn load(
        p: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        let (width, heads) = (config.width as usize, config.heads as usize);
        Ok(Self {
            trajectory: (0..config.layers)
                .map(|i| Block::load(p, &format!("trajectory_blocks.{i}"), width, heads, device))
                .collect::<Result<_>>()?,
            head_width: width / heads,
        })
    }

    pub(super) fn trajectory(&self, mut x: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
        let rotary = Rotary::new(x.dims()[1], self.head_width, &x.device());
        let attention_mask = AttentionMask::new(valid.clone(), FloatDType::from(x.dtype()));
        for block in &self.trajectory {
            x = mask(block.forward(x, &attention_mask, &rotary), valid);
        }
        x
    }
}

fn split(output: Tensor<3>) -> (Tensor<4>, Tensor<3>) {
    let [batch, points, _] = output.dims();
    (
        output
            .clone()
            .slice_dim(2, 0..PARAMETERS)
            .reshape([batch, points, MIXTURES, 6]),
        output.slice_dim(2, PARAMETERS..OUTPUTS),
    )
}

fn components(mixture: Tensor<4>) -> [Tensor<3>; 6] {
    std::array::from_fn(|i| mixture.clone().select_dim::<3>(3, i))
}

fn log_sum_exp(x: Tensor<3>) -> Tensor<3> {
    let maximum = x.clone().max_dim(2).detach();
    (x - maximum.clone()).exp().sum_dim(2).log() + maximum
}

pub(super) fn render(output: Tensor<3>) -> Tensor<3> {
    let (mixture, pen) = split(output);
    let [mx, my, _, _, _, weights] = components(mixture);
    let best = weights.argmax(2);
    let other = log_sum_exp(
        pen.clone()
            .select(2, Tensor::from_data([0, 2], &pen.device())),
    );
    let stroke_start = pen.slice_dim(2, 1..2) - other;
    Tensor::cat(
        vec![mx.gather(2, best.clone()), my.gather(2, best), stroke_start],
        2,
    )
}
