use anyhow::Result;
use burn::{
    module::{Param, ParamId},
    nn,
    prelude::*,
    tensor::{FloatDType, module, ops::AttentionModuleOptions},
};

use crate::checkpoint::{Init, ModelWeights};

use super::attention_softmax;

pub(crate) struct Linear {
    weight: Tensor<2>,
    bias: Option<Tensor<1>>,
}

impl Linear {
    pub(crate) fn load(
        archive: &ModelWeights<'_, '_>,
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
        let name = format!("{path}.weight");
        let weight = archive.bind(
            archive
                .raw(&name, [output, input], init)?
                .cast(archive.dtype)
                .transpose(),
            [name.as_str()],
            |gradient| [gradient.transpose().flatten(0, 1)],
        );
        let bias = bias
            .then(|| compute_vector(archive, &format!("{path}.bias"), output, init))
            .transpose()?;
        Ok(Self { weight, bias })
    }

    pub(crate) fn forward<const D: usize>(&self, input: Tensor<D>) -> Tensor<D> {
        let input = input.cast(self.dtype());
        if D > 2 && self.dtype() == FloatDType::BF16 {
            let mut output = input.dims();
            let rows = output[..D - 1].iter().product::<usize>();
            let features = output[D - 1];
            output[D - 1] = self.weight.dims()[1];
            return module::linear(
                input.reshape([rows, features]),
                self.weight.clone(),
                self.bias.clone(),
            )
            .reshape(output);
        }
        module::linear(input, self.weight.clone(), self.bias.clone())
    }

    pub(crate) fn dtype(&self) -> FloatDType {
        FloatDType::from(self.weight.dtype())
    }
}

pub(super) fn compute_vector(
    archive: &ModelWeights<'_, '_>,
    name: &str,
    width: usize,
    init: Init,
) -> Result<Tensor<1>> {
    Ok(archive.bind(
        archive.raw(name, [width], init)?.cast(archive.dtype),
        [name],
        |gradient| [gradient],
    ))
}

pub(super) struct FeedForward {
    first: Linear,
    last: Linear,
}

impl FeedForward {
    pub(super) fn load(
        archive: &ModelWeights<'_, '_>,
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
    projection: Projection,
    output: Linear,
}

pub(crate) struct CrossKv {
    k: Tensor<4>,
    v: Tensor<4>,
}

enum Projection {
    SelfAttention(Linear),
    CrossAttention { query: Linear, key_value: Linear },
}

impl Attention {
    pub(crate) fn load(
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        heads: usize,
        self_attention: bool,
        device: &Device,
    ) -> Result<Self> {
        let projection = if self_attention {
            let query = format!("{path}.q.weight");
            let key_value = format!("{path}.kv.weight");
            let q = archive.raw(&query, [width, width], Init::Uniform(width))?;
            let kv = archive.raw(&key_value, [width * 2, width], Init::Uniform(width))?;
            let weight = archive.bind(
                Tensor::cat(vec![q, kv], 0).cast(archive.dtype).transpose(),
                [query.as_str(), key_value.as_str()],
                move |gradient| {
                    let gradient = gradient.transpose();
                    [
                        gradient.clone().slice_dim(0, 0..width).flatten(0, 1),
                        gradient.slice_dim(0, width..width * 3).flatten(0, 1),
                    ]
                },
            );
            Projection::SelfAttention(Linear { weight, bias: None })
        } else {
            Projection::CrossAttention {
                query: Linear::load(archive, &format!("{path}.q"), width, width, false, device)?,
                key_value: Linear::load(
                    archive,
                    &format!("{path}.kv"),
                    width,
                    width * 2,
                    false,
                    device,
                )?,
            }
        };
        Ok(Self {
            heads,
            projection,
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
    ) -> Tensor<3> {
        let kv = self.project_cross_context(context);
        self.attend_projected(query, &kv, mask)
    }

    pub(crate) fn project_cross_context(&self, context: Tensor<3>) -> CrossKv {
        let Projection::CrossAttention { key_value, .. } = &self.projection else {
            unreachable!("cross-attention projection");
        };
        let [k, v] = chunks(key_value.forward(context), 2);
        CrossKv { k: self.split(k), v: self.split(v) }
    }

    pub(crate) fn attend_projected(
        &self,
        query: Tensor<3>,
        kv: &CrossKv,
        mask: &AttentionMask,
    ) -> Tensor<3> {
        let Projection::CrossAttention { query: q, .. } = &self.projection else {
            unreachable!("cross-attention projection");
        };
        self.attend(self.split(q.forward(query)), kv.k.clone(), kv.v.clone(), mask)
    }

    fn attend(&self, q: Tensor<4>, k: Tensor<4>, v: Tensor<4>, mask: &AttentionMask) -> Tensor<3> {
        let [batch, heads, queries, head_width] = q.dims();
        let dtype = FloatDType::from(q.dtype());
        let keys = k.dims()[2];
        let training = q.is_autodiff() || k.is_autodiff() || v.is_autodiff();
        let y = if training && dtype == FloatDType::BF16 {
            // Burn 0.22's Flash Attention has no backward. Use the same
            // differentiable SDPA with BF16 matmuls and FP32 softmax.
            let scores =
                q.matmul(k.transpose()).cast(FloatDType::F32) * (head_width as f64).sqrt().recip();
            let scores = scores.mask_fill(mask.excluded.clone(), f32::NEG_INFINITY);
            attention_softmax::forward(scores).cast(dtype).matmul(v)
        } else {
            module::attention(
                q,
                k,
                v,
                Some(mask.excluded.clone().expand([batch, heads, queries, keys])),
                None,
                AttentionModuleOptions::default(),
            )
        };
        let y = y * mask.has_keys.clone();
        self.output.forward(
            y.swap_dims(1, 2)
                .reshape([batch, queries, heads * head_width]),
        )
    }

    pub(crate) fn self_attend(
        &self,
        input: Tensor<3>,
        mask: &AttentionMask,
        rotary: Option<&Rotary>,
    ) -> Tensor<3> {
        let Projection::SelfAttention(projection) = &self.projection else {
            unreachable!("self-attention projection");
        };
        let projected = projection.forward(input);
        if let Some(rotary) = rotary {
            let [batch, length, packed_width] = projected.dims();
            let width = packed_width / 3;
            let dtype = FloatDType::from(projected.dtype());
            let qk = projected
                .clone()
                .slice_dim(2, 0..width * 2)
                .reshape([batch, length, self.heads * 2, width / self.heads])
                .swap_dims(1, 2);
            let qk = rotary.forward(qk).cast(dtype);
            let q = qk.clone().slice_dim(1, 0..self.heads);
            let k = qk.slice_dim(1, self.heads..self.heads * 2);
            let v = self.split(projected.slice_dim(2, width * 2..packed_width));
            self.attend(q, k, v, mask)
        } else {
            let [q, k, v] = chunks(projected, 2);
            self.attend(self.split(q), self.split(k), self.split(v), mask)
        }
    }
}

pub(crate) struct AttentionMask {
    excluded: Tensor<4, Bool>,
    has_keys: Tensor<4>,
}

impl AttentionMask {
    pub(crate) fn new(valid: Tensor<2, Bool>, dtype: FloatDType) -> Self {
        let [batch, _] = valid.dims();
        let has_keys = valid.clone().any_dim(1);
        // Softmax needs one row of finite logits even when the caller masks every key.
        let excluded = valid
            .bool_not()
            .bool_and(has_keys.clone())
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim::<4>(1);
        Self {
            excluded,
            has_keys: has_keys.cast(dtype).reshape([batch, 1, 1, 1]),
        }
    }
}

pub(super) fn chunks<const N: usize>(input: Tensor<3>, axis: usize) -> [Tensor<3>; N] {
    input
        .chunk(N, axis)
        .try_into()
        .unwrap_or_else(|_| unreachable!("invalid model width"))
}

pub(crate) struct Rotary {
    signed_sin: Tensor<5>,
    cos: Tensor<5>,
}

impl Rotary {
    pub(crate) fn new(length: usize, width: usize, device: &Device) -> Self {
        let phase = indices(length, device).unsqueeze_dim::<2>(1)
            * frequencies(width / 2, width / 2, device).unsqueeze_dim::<2>(0);
        let sin = phase.clone().sin().reshape([1, 1, length, 1, width / 2]);
        Self {
            signed_sin: Tensor::cat(vec![sin.clone().neg(), sin], 3),
            cos: phase.cos().reshape([1, 1, length, 1, width / 2]),
        }
    }

    fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let shape @ [batch, heads, length, width] = input.dims();
        let halves = input
            .reshape([batch, heads, length, 2, width / 2])
            .cast(FloatDType::F32);
        // Applying the same channel permutation to Q and K preserves their
        // dot product. Keep the projected split-half layout through rotary.
        (halves.clone() * self.cos.clone() + halves.flip([3]) * self.signed_sin.clone())
            .reshape(shape)
    }
}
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
    archive: &ModelWeights<'_, '_>,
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
    archive: &ModelWeights<'_, '_>,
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
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        kernel_size: usize,
        stride: usize,
        up: bool,
    ) -> Result<Self> {
        Self::load_with_dilation(archive, path, width, kernel_size, stride, up, 1)
    }

    pub(super) fn local(
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        dilation: usize,
    ) -> Result<Self> {
        Self::load_with_dilation(archive, path, width, 3, 1, false, dilation)
    }

    fn load_with_dilation(
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        kernel_size: usize,
        stride: usize,
        up: bool,
        dilation: usize,
    ) -> Result<Self> {
        let fan_in = width * kernel_size;
        let name = format!("{path}.weight");
        let weight = archive
            .raw(&name, [width, fan_in], Init::Uniform(fan_in))?
            .reshape([width, width, kernel_size])
            .cast(archive.dtype);
        let weight = archive.bind(weight, [name.as_str()], |gradient| [gradient.flatten(0, 2)]);
        let weight = Param::initialized(ParamId::new(), weight);
        let bias = Some(Param::initialized(
            ParamId::new(),
            compute_vector(archive, &format!("{path}.bias"), width, Init::Zero)?,
        ));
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
                padding: nn::PaddingConfig1d::Explicit(dilation, dilation),
                dilation,
                groups: 1,
            })
        })
    }

    pub(super) fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let input = input.swap_dims(1, 2);
        let output = match self {
            Self::Down(layer) => {
                layer.forward(input.cast(FloatDType::from(layer.weight.val().dtype())))
            }
            Self::Up(layer) => {
                layer.forward(input.cast(FloatDType::from(layer.weight.val().dtype())))
            }
        };
        output.swap_dims(1, 2)
    }
}
