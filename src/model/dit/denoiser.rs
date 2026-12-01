use anyhow::Result;
use burn::{
    module::{Param, ParamId},
    nn,
    prelude::*,
    tensor::activation,
};

use crate::checkpoint::{Init, Parameters};

use super::super::{
    ModelConfig,
    layers::{
        Attention, AttentionMask, Convolution, FeedForward, Linear, Rotary, chunks, frequencies,
        indices, sinusoidal,
    },
};

struct Block {
    self_attention: Attention,
    cross_attention: Attention,
    feed_forward: FeedForward,
    modulation: Linear,
}

impl Block {
    fn load(
        archive: &Parameters<'_>,
        path: &str,
        width: usize,
        heads: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            self_attention: Attention::load(
                archive,
                &format!("{path}.self_attn"),
                width,
                heads,
                device,
            )?,
            cross_attention: Attention::load(
                archive,
                &format!("{path}.cross_attn"),
                width,
                heads,
                device,
            )?,
            feed_forward: FeedForward::load(
                archive,
                &format!("{path}.ff"),
                width,
                width * 4,
                device,
            )?,
            modulation: Linear::load(
                archive,
                &format!("{path}.modulation"),
                width,
                width * 9,
                true,
                device,
            )?,
        })
    }

    fn forward(&self, x: Tensor<3>, context: &BlockContext<'_>) -> Tensor<3> {
        let modulation = self
            .modulation
            .forward(context.condition.clone())
            .unsqueeze_dim::<3>(1);
        let [
            shift,
            scale,
            gate,
            cross_shift,
            cross_scale,
            cross_gate,
            ff_shift,
            ff_scale,
            ff_gate,
        ] = chunks(modulation, 2);
        let y = affine_norm(x.clone(), context.norm, shift, scale);
        let x = x + gate
            * self
                .self_attention
                .forward(y.clone(), y, context.self_mask, context.rotary);
        let y = affine_norm(x.clone(), context.norm, cross_shift, cross_scale);
        let x = x + cross_gate
            * self
                .cross_attention
                .forward(y, context.graph.clone(), context.graph_mask, None);
        let y = affine_norm(x.clone(), context.norm, ff_shift, ff_scale);
        x + ff_gate * self.feed_forward.forward(y, activation::gelu_approximate)
    }
}

fn affine_norm(
    x: Tensor<3>,
    norm: &nn::LayerNorm,
    shift: Tensor<3>,
    scale: Tensor<3>,
) -> Tensor<3> {
    shift + norm.forward(x) * (scale + 1.)
}

fn fixed_norm(width: usize, device: &Device) -> nn::LayerNorm {
    let mut norm = nn::LayerNormConfig::new(width)
        .with_bias(false)
        .init(device);
    norm.gamma = Param::initialized(ParamId::new(), Tensor::ones([width], device));
    norm
}

struct BlockContext<'a> {
    graph: &'a Tensor<3>,
    self_mask: &'a AttentionMask,
    graph_mask: &'a AttentionMask,
    condition: &'a Tensor<2>,
    norm: &'a nn::LayerNorm,
    rotary: Option<&'a Rotary>,
}

pub struct Positions {
    rope: Option<Rotary>,
    sequence: Option<Tensor<3>>,
    alignment: Tensor<2>,
}

pub struct DenoiserInput {
    pub noisy: Tensor<3>,
    pub valid: Tensor<2, Bool>,
    pub graph: Tensor<3>,
    pub graph_valid: Tensor<2, Bool>,
    pub time: Tensor<1>,
    pub counts: Tensor<1>,
}

pub struct Denoiser {
    input: Linear,
    output: Linear,
    condition: FeedForward,
    positional_convolution: Option<Convolution>,
    count_scale: Tensor<1>,
    norm: nn::LayerNorm,
    time_frequencies: Tensor<2>,
    blocks: Vec<Block>,
    width: usize,
    heads: usize,
    steps: usize,
    latent: usize,
    condition_dropout: f64,
}

impl Denoiser {
    pub(crate) fn diffusion_steps(&self) -> usize {
        self.steps
    }
    pub(crate) fn condition_dropout(&self) -> f64 {
        self.condition_dropout
    }
    pub(crate) fn latent(&self) -> usize {
        self.latent
    }
    pub fn load(archive: &Parameters<'_>, config: &ModelConfig, device: &Device) -> Result<Self> {
        let (width, latent, heads) = (
            config.width as usize,
            config.latent as usize,
            config.heads as usize,
        );
        let (layers, diffusion_timesteps, dit_rope) = (
            config.layers,
            config.diffusion_timesteps as usize,
            config.dit_rope,
        );
        Ok(Self {
            input: Linear::load(archive, "model.input", latent + width, width, true, device)?,
            output: Linear::load(archive, "model.output", width, latent, true, device)?,
            condition: FeedForward::load(archive, "model.condition", width, width, device)?,
            positional_convolution: dit_rope
                .then(|| Convolution::load(archive, "model.position", width, 3, 1, false))
                .transpose()?,
            count_scale: archive.get("model.count_scale", [1], Init::Zero)?,
            norm: fixed_norm(width, device),
            time_frequencies: frequencies(width / 2, width / 2 - 1, device).unsqueeze_dim::<2>(0),
            blocks: (0..layers)
                .map(|i| Block::load(archive, &format!("model.blocks.{i}"), width, heads, device))
                .collect::<Result<_>>()?,
            width,
            heads,
            steps: diffusion_timesteps,
            latent,
            condition_dropout: config.condition_dropout,
        })
    }

    pub fn positions(&self, length: usize, device: &Device) -> Positions {
        let alignment = indices(length, device).unsqueeze_dim::<2>(0);
        let (rope, sequence) = if self.positional_convolution.is_some() {
            (
                Some(nn::RotaryEncodingConfig::new(length, self.width / self.heads).init(device)),
                None,
            )
        } else {
            (
                None,
                Some(
                    sinusoidal(indices(length, device), self.time_frequencies.clone())
                        .unsqueeze_dim::<3>(0),
                ),
            )
        };
        Positions {
            rope,
            sequence,
            alignment,
        }
    }

    pub fn forward(&self, input: &DenoiserInput, positions: &Positions) -> Tensor<3> {
        let time_features = sinusoidal(
            input.time.clone() * self.steps as f64,
            self.time_frequencies.clone(),
        );
        let scale = self.count_scale.clone().tanh()
            * (input.time.clone().neg() + 1.)
            * input.counts.clone().log1p()
            + 1.;
        let condition =
            self.condition.forward(time_features, activation::silu) * scale.unsqueeze_dim::<2>(1);
        let valid = input.valid.clone().float();
        let graph_valid = input.graph_valid.clone().float();
        let aligned = align_content(
            input.graph.clone(),
            graph_valid,
            valid.clone(),
            positions.alignment.clone(),
        );
        let x = self
            .input
            .forward(Tensor::cat(vec![input.noisy.clone(), aligned], 2));
        let pos = match &self.positional_convolution {
            Some(conv) => conv.forward(x.clone() * valid.clone().unsqueeze_dim::<3>(2)),
            None => positions
                .sequence
                .as_ref()
                .expect("expected sequence positions")
                .clone(),
        };
        let valid_values = valid.unsqueeze_dim::<3>(2);
        let mut x = (x + pos) * valid_values.clone();
        let length = input.noisy.dims()[1];
        let self_mask = AttentionMask::new(input.valid.clone(), self.heads, length);
        let graph_mask = AttentionMask::new(input.graph_valid.clone(), self.heads, length);
        let context = BlockContext {
            graph: &input.graph,
            self_mask: &self_mask,
            graph_mask: &graph_mask,
            condition: &condition,
            norm: &self.norm,
            rotary: positions.rope.as_ref(),
        };
        for block in &self.blocks {
            x = block.forward(x, &context);
        }
        self.output.forward(self.norm.forward(x)) * valid_values
    }
}

fn align_content(
    graph: Tensor<3>,
    graph_valid: Tensor<2>,
    valid: Tensor<2>,
    positions: Tensor<2>,
) -> Tensor<3> {
    let [batch, keys, width] = graph.dims();
    let length = valid.dims()[1];
    let source = graph_valid.sum_dim(1).clamp_min(1.);
    let target = valid.clone().sum_dim(1).clamp_min(1.);
    let index = ((positions + 0.5) * source.clone() / target - 0.5)
        .clamp_min(0.)
        .min_pair(source - 1.);
    let left = index.clone().floor();
    let fraction = (index - left.clone()).unsqueeze_dim::<3>(2);
    let left = left.int();
    let right = (left.clone() + 1).clamp_max(keys as i64 - 1);
    let gather = |index: Tensor<2, Int>| {
        graph.clone().gather(
            1,
            index
                .expand([batch, length])
                .unsqueeze_dim::<3>(2)
                .expand([batch, length, width]),
        )
    };
    let low = gather(left);
    let high = gather(right);
    (low.clone() + (high - low) * fraction) * valid.unsqueeze_dim::<3>(2)
}
