use anyhow::Result;
use burn::{
    module::{Param, ParamId},
    nn,
    prelude::*,
    tensor::{FloatDType, module, ops::AttentionModuleOptions},
};

use crate::checkpoint::{Init, Parameters};

pub(crate) struct Linear(nn::Linear);

impl Linear {
    pub(crate) fn load(
        archive: &Parameters<'_>,
        path: &str,
        input: usize,
        output: usize,
        bias: bool,
        _device: &Device,
    ) -> Result<Self> {
        let init = if path.ends_with(".modulation") || path == "model.output" {
            Init::Zero
        } else {
            Init::Uniform(input)
        };
        let weight = archive.get(&format!("{path}.weight"), [output, input], init)?;
        let bias = bias
            .then(|| parameter(archive, &format!("{path}.bias"), [output], init))
            .transpose()?;
        Ok(Self(nn::Linear {
            weight: Param::initialized(ParamId::new(), weight.transpose()),
            bias,
        }))
    }

    pub(crate) fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        let input_type = input.dtype();
        let input = crate::runtime::compute_float(input);
        if input.dtype() == input_type {
            return self.0.forward(input);
        }
        let weight = crate::runtime::compute_float(self.0.weight.val());
        let bias = self
            .0
            .bias
            .as_ref()
            .map(|param| crate::runtime::compute_float(param.val()));
        module::linear(input, weight, bias).cast(FloatDType::F32)
    }
}

pub(super) struct FeedForward {
    first: Linear,
    last: Linear,
}

impl FeedForward {
    pub(super) fn load(
        archive: &Parameters<'_>,
        path: &str,
        width: usize,
        hidden: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            first: Linear::load(
                archive,
                &format!("{path}.first"),
                width,
                hidden,
                true,
                device,
            )?,
            last: Linear::load(
                archive,
                &format!("{path}.last"),
                hidden,
                width,
                true,
                device,
            )?,
        })
    }

    pub(super) fn forward<const D: usize>(
        &self,
        input: Tensor<D>,
        activate: fn(Tensor<D>) -> Tensor<D>,
    ) -> Tensor<D> {
        self.last.forward(activate(self.first.forward(input)))
    }
}

pub(crate) struct Attention {
    heads: usize,
    query: Linear,
    key_value: Linear,
    output: Linear,
}

impl Attention {
    pub(crate) fn load(
        archive: &Parameters<'_>,
        path: &str,
        width: usize,
        heads: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            heads,
            query: Linear::load(archive, &format!("{path}.q"), width, width, false, device)?,
            key_value: Linear::load(
                archive,
                &format!("{path}.kv"),
                width,
                width * 2,
                false,
                device,
            )?,
            output: Linear::load(archive, &format!("{path}.out"), width, width, false, device)?,
        })
    }

    fn split(&self, input: Tensor<3>) -> Tensor<4> {
        let [batch, length, width] = input.dims();
        input
            .reshape([batch, length, self.heads, width / self.heads])
            .swap_dims(1, 2)
    }

    pub(crate) fn forward(
        &self,
        query: Tensor<3>,
        context: Tensor<3>,
        mask: &AttentionMask,
        rotary: Option<&Rotary>,
    ) -> Tensor<3> {
        let [batch, length, width] = query.dims();
        let q = self.split(self.query.forward(query));
        let [k, v] = chunks(self.key_value.forward(context), 2);
        let (k, v) = (self.split(k), self.split(v));
        let (q, k) = match rotary {
            Some(rotary) => {
                let interleave = |x: Tensor<4>| {
                    let [batch, heads, length, width] = x.dims();
                    x.reshape([batch, heads, length, 2, width / 2])
                        .swap_dims(3, 4)
                        .reshape([batch, heads, length, width])
                };
                (rotary.forward(interleave(q)), rotary.forward(interleave(k)))
            }
            None => (q, k),
        };
        // The nn attention layers own separate K/V projections and do not expose a
        // rotary hook. Keep packed K/V and dispatch SDPA through Burn's backend.
        let training = q.is_autodiff();
        let attention_input = |value| {
            let value = crate::runtime::compute_float(value);
            if training {
                value.cast(FloatDType::F32)
            } else {
                value
            }
        };
        let y = module::attention(
            attention_input(q),
            attention_input(k),
            attention_input(v),
            Some(mask.excluded.clone()),
            None,
            AttentionModuleOptions::default(),
        )
        .cast(FloatDType::F32)
            * mask.has_keys.clone();
        self.output
            .forward(y.swap_dims(1, 2).reshape([batch, length, width]))
    }

    pub(crate) fn self_attend(&self, input: Tensor<3>, valid: Tensor<2, Bool>) -> Tensor<3> {
        let mask = AttentionMask::new(valid, self.heads, input.dims()[1]);
        self.forward(input.clone(), input, &mask, None)
    }
}

pub(crate) struct AttentionMask {
    excluded: Tensor<4, Bool>,
    has_keys: Tensor<4>,
}

impl AttentionMask {
    pub(crate) fn new(valid: Tensor<2, Bool>, heads: usize, queries: usize) -> Self {
        let [batch, keys] = valid.dims();
        let has_keys = valid.clone().any_dim(1);
        // Softmax needs one row of finite logits even when the caller masks every key.
        let excluded = valid
            .bool_not()
            .bool_and(has_keys.clone())
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim::<4>(1)
            .expand([batch, heads, queries, keys]);
        Self {
            excluded,
            has_keys: has_keys.float().reshape([batch, 1, 1, 1]),
        }
    }
}

pub(super) fn chunks<const N: usize>(input: Tensor<3>, axis: usize) -> [Tensor<3>; N] {
    input
        .chunk(N, axis)
        .try_into()
        .unwrap_or_else(|_| unreachable!("invalid model width"))
}

pub(crate) type Rotary = nn::RotaryEncoding;
pub(crate) fn indices(length: usize, device: &Device) -> Tensor<1> {
    Tensor::<1, Int>::arange(0..length as i64, device).float()
}

pub(crate) fn frequencies(half: usize, denominator: usize, device: &Device) -> Tensor<1> {
    (indices(half, device) * (-10000_f64.ln() / denominator as f64)).exp()
}

pub(crate) fn sinusoidal(index: Tensor<1>, frequencies: Tensor<2>) -> Tensor<2> {
    let phase = index.unsqueeze_dim::<2>(1) * frequencies;
    Tensor::cat(vec![phase.clone().sin(), phase.cos()], 1)
}

pub(super) fn layer_norm(
    archive: &Parameters<'_>,
    path: &str,
    width: usize,
    device: &Device,
) -> Result<nn::LayerNorm> {
    let mut layer = nn::LayerNormConfig::new(width).init(device);
    layer.gamma = parameter(archive, &format!("{path}.weight"), [width], Init::One)?;
    layer.beta = Some(parameter(
        archive,
        &format!("{path}.bias"),
        [width],
        Init::Zero,
    )?);
    Ok(layer)
}

pub(super) fn parameter<const D: usize>(
    archive: &Parameters<'_>,
    name: &str,
    dimensions: [usize; D],
    init: Init,
) -> Result<Param<Tensor<D>>> {
    Ok(Param::initialized(
        ParamId::new(),
        archive.get(name, dimensions, init)?,
    ))
}

pub(super) enum Convolution {
    Down(nn::conv::Conv1d),
    Up(nn::conv::ConvTranspose1d),
}

impl Convolution {
    pub(super) fn load(
        archive: &Parameters<'_>,
        path: &str,
        width: usize,
        kernel_size: usize,
        stride: usize,
        up: bool,
    ) -> Result<Self> {
        let fan_in = width * kernel_size;
        let weight = archive.get(
            &format!("{path}.weight"),
            [width, fan_in],
            Init::Uniform(fan_in),
        )?;
        let weight =
            Param::initialized(ParamId::new(), weight.reshape([width, width, kernel_size]));
        let bias = Some(parameter(
            archive,
            &format!("{path}.bias"),
            [width],
            Init::Zero,
        )?);
        Ok(if up {
            Self::Up(nn::conv::ConvTranspose1d {
                weight,
                bias,
                stride,
                kernel_size,
                padding: 1,
                padding_out: 0,
                dilation: 1,
                groups: 1,
                channels: [width, width],
            })
        } else {
            Self::Down(nn::conv::Conv1d {
                weight,
                bias,
                stride,
                kernel_size,
                padding: nn::PaddingConfig1d::Explicit(1, 1),
                dilation: 1,
                groups: 1,
            })
        })
    }

    pub(super) fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let input = input.swap_dims(1, 2);
        let output = match self {
            Self::Down(layer) => layer.forward(input),
            Self::Up(layer) => layer.forward(input),
        };
        output.swap_dims(1, 2)
    }
}
