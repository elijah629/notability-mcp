use anyhow::Result;
use burn::{
    prelude::*,
    tensor::{FloatDType, activation},
};

use crate::{
    checkpoint::{Init, ModelWeights},
    timing,
};

use super::super::{
    ModelConfig,
    fixed_norm::fixed_norm,
    layers::{
        Attention, AttentionMask, Convolution, CrossKv, FeedForward, Linear, Rotary, chunks, frequencies,
        indices, sinusoidal,
    },
};

struct Block {
    self_attention: Attention,
    cross_attention: Option<Attention>,
    feed_forward: FeedForward,
    modulation: Linear,
}

impl Block {
    fn load(
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        heads: usize,
        cross_attention: bool,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            self_attention: Attention::load(
                archive,
                &format!("{path}.self_attn"),
                width,
                heads,
                true,
                device,
            )?,
            cross_attention: cross_attention
                .then(|| {
                    Attention::load(
                        archive,
                        &format!("{path}.cross_attn"),
                        width,
                        heads,
                        false,
                        device,
                    )
                })
                .transpose()?,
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
                width * if cross_attention { 9 } else { 6 },
                true,
                device,
            )?,
        })
    }

    fn forward(&self, x: Tensor<3>, context: &BlockContext<'_>, cached: Option<&CrossKv>) -> Tensor<3> {
        let modulation = timing::measure("modulation", || {
            self.modulation
                .forward(context.condition.clone())
                .unsqueeze_dim::<3>(1)
        });
        let (shift, scale, gate, cross_modulation, ff_shift, ff_scale, ff_gate) =
            if self.cross_attention.is_some() {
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
                (
                    shift,
                    scale,
                    gate,
                    Some((cross_shift, cross_scale, cross_gate)),
                    ff_shift,
                    ff_scale,
                    ff_gate,
                )
            } else {
                let [shift, scale, gate, ff_shift, ff_scale, ff_gate] = chunks(modulation, 2);
                (shift, scale, gate, None, ff_shift, ff_scale, ff_gate)
            };
        let y = timing::measure("affine_norm", || affine_norm(x.clone(), shift, scale));
        let x = timing::measure("self_attention", || {
            x + gate
                * self
                    .self_attention
                    .self_attend(y, context.self_mask, context.rotary)
        });
        let x = match (&self.cross_attention, cross_modulation, context.graph) {
            (Some(attention), Some((shift, scale, gate)), Some((graph, mask))) => {
                let y = timing::measure("affine_norm", || affine_norm(x.clone(), shift, scale));
                timing::measure("cross_attention", || {
                    let value = match cached {
                        Some(kv) => attention.attend_projected(y, kv, mask),
                        None => attention.forward(y, graph.clone(), mask),
                    };
                    x + gate * value
                })
            }
            _ => x,
        };
        let y = timing::measure("affine_norm", || affine_norm(x.clone(), ff_shift, ff_scale));
        timing::measure("feed_forward", || {
            x + ff_gate * self.feed_forward.forward(y, activation::gelu_approximate)
        })
    }
}

fn affine_norm(x: Tensor<3>, shift: Tensor<3>, scale: Tensor<3>) -> Tensor<3> {
    let dtype = FloatDType::from(shift.dtype());
    shift + fixed_norm(x).cast(dtype) * (scale + 1.)
}

struct BlockContext<'a> {
    graph: Option<(&'a Tensor<3>, &'a AttentionMask)>,
    self_mask: &'a AttentionMask,
    condition: &'a Tensor<2>,
    rotary: Option<&'a Rotary>,
}

pub struct Positions {
    rope: Option<Rotary>,
    sequence: Option<Tensor<3>>,
    alignment: Tensor<2>,
    time_frequencies: Tensor<2>,
}

/// Prompt-dependent values that do not change during one inference sample.
pub struct PreparedSampling {
    dtype: FloatDType,
    aligned: Tensor<3>,
    valid: Tensor<3>,
    self_mask: AttentionMask,
    graph: Option<(Tensor<3>, AttentionMask)>,
    block_kv: Vec<Option<CrossKv>>,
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
    blocks: Vec<Block>,
    cross_attention: bool,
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
    pub fn load(
        archive: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        graph_width: usize,
        device: &Device,
    ) -> Result<Self> {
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
            input: Linear::load(
                archive,
                "model.input",
                latent + graph_width,
                width,
                true,
                device,
            )?,
            output: Linear::load(archive, "model.output", width, latent, true, device)?,
            condition: FeedForward::load(archive, "model.condition", width, width, device)?,
            positional_convolution: dit_rope
                .then(|| Convolution::load(archive, "model.position", width, 3, 1, false))
                .transpose()?,
            count_scale: archive.get("model.count_scale", [1], Init::Zero)?,
            blocks: (0..layers)
                .map(|i| {
                    Block::load(
                        archive,
                        &format!("model.blocks.{i}"),
                        width,
                        heads,
                        !config.paper_dit,
                        device,
                    )
                })
                .collect::<Result<_>>()?,
            cross_attention: !config.paper_dit,
            width,
            heads,
            steps: diffusion_timesteps,
            latent,
            condition_dropout: config.condition_dropout,
        })
    }

    pub fn positions(&self, length: usize, device: &Device) -> Positions {
        let alignment = indices(length, device).unsqueeze_dim::<2>(0);
        let half = self.width / 2;
        let time_frequencies = frequencies(half, half - 1, device).unsqueeze_dim::<2>(0);
        let (rope, sequence) = if self.positional_convolution.is_some() {
            (
                Some(Rotary::new(length, self.width / self.heads, device)),
                None,
            )
        } else {
            (
                None,
                Some(
                    sinusoidal(indices(length, device), time_frequencies.clone())
                        .unsqueeze_dim::<3>(0)
                        .cast(self.input.dtype()),
                ),
            )
        };
        Positions {
            rope,
            sequence,
            alignment,
            time_frequencies,
        }
    }

    pub fn prepare_sampling(
        &self, valid: &Tensor<2, Bool>, graph: &Tensor<3>,
        graph_valid: &Tensor<2, Bool>, positions: &Positions,
    ) -> PreparedSampling {
        let dtype = self.input.dtype();
        let valid_float = valid.clone().float();
        let aligned = align_content(
            graph.clone(), graph_valid.clone().float(), valid_float.clone(), positions.alignment.clone(),
        ).cast(dtype);
        let graph = self.cross_attention.then(|| (graph.clone().cast(dtype), AttentionMask::new(graph_valid.clone(), dtype)));
        let block_kv = graph.as_ref().map_or_else(Vec::new, |(values, _)| {
            self.blocks.iter().map(|block| block.cross_attention.as_ref()
                .map(|attention| attention.project_cross_context(values.clone()))).collect()
        });
        PreparedSampling {
            dtype, aligned, graph, block_kv,
            valid: valid_float.unsqueeze_dim::<3>(2).cast(dtype),
            self_mask: AttentionMask::new(valid.clone(), dtype),
        }
    }

    pub fn forward(&self, input: &DenoiserInput, positions: &Positions) -> Tensor<3> {
        self.forward_impl(input, positions, None)
    }

    pub fn forward_sampling(&self, input: &DenoiserInput, positions: &Positions, prepared: &PreparedSampling) -> Tensor<3> {
        self.forward_impl(input, positions, Some(prepared))
    }

    fn forward_impl(&self, input: &DenoiserInput, positions: &Positions, prepared: Option<&PreparedSampling>) -> Tensor<3> {
        let time_features = sinusoidal(
            input.time.clone() * self.steps as f64,
            positions.time_frequencies.clone(),
        );
        let scale = self.count_scale.clone().tanh()
            * (input.time.clone().neg() + 1.)
            * input.counts.clone().log1p()
            + 1.;
        let condition = self.condition.forward(time_features, activation::silu);
        let dtype = FloatDType::from(condition.dtype());
        let condition = condition * scale.unsqueeze_dim::<2>(1).cast(dtype);
        // Fall back to the ordinary path if a future model uses mixed weight dtypes.
        let prepared = prepared.filter(|cached| cached.dtype == dtype);
        let aligned = prepared.map(|cache| cache.aligned.clone()).unwrap_or_else(|| {
            align_content(input.graph.clone(), input.graph_valid.clone().float(),
                input.valid.clone().float(), positions.alignment.clone()).cast(dtype)
        });
        let x = self.input.forward(Tensor::cat(vec![input.noisy.clone().cast(dtype), aligned], 2));
        let valid_values = prepared.map(|cache| cache.valid.clone()).unwrap_or_else(|| {
            input.valid.clone().float().unsqueeze_dim::<3>(2).cast(dtype)
        });
        let pos = match &self.positional_convolution {
            Some(conv) => conv.forward(x.clone() * valid_values.clone()),
            None => positions
                .sequence
                .as_ref()
                .expect("expected sequence positions")
                .clone(),
        };
        let mut x = (x + pos) * valid_values;
        let owned_self_mask;
        let owned_graph;
        let (self_mask, graph, block_kv) = if let Some(cache) = prepared {
            (&cache.self_mask, cache.graph.as_ref(), cache.block_kv.as_slice())
        } else {
            owned_self_mask = AttentionMask::new(input.valid.clone(), dtype);
            owned_graph = self.cross_attention.then(|| {
                (input.graph.clone().cast(dtype), AttentionMask::new(input.graph_valid.clone(), dtype))
            });
            (&owned_self_mask, owned_graph.as_ref(), &[][..])
        };
        let context = BlockContext {
            graph: graph.map(|(graph, mask)| (graph, mask)),
            self_mask,
            condition: &condition,
            rotary: positions.rope.as_ref(),
        };
        for (idx, block) in self.blocks.iter().enumerate() {
            x = block.forward(x, &context, block_kv.get(idx).and_then(Option::as_ref));
        }
        self.output.forward(fixed_norm(x)).cast(FloatDType::F32)
            * input.valid.clone().float().unsqueeze_dim::<3>(2)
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
    let low = gather(left).cast(FloatDType::F32);
    let high = gather(right).cast(FloatDType::F32);
    (low.clone() + (high - low) * fraction) * valid.unsqueeze_dim::<3>(2)
}
