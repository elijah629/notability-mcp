//! Inference layers and PyTorch checkpoint layout adapters for Scrawler.
use anyhow::{Context, Result, bail};
use burn::{
    prelude::{Device, Int, Tensor, TensorData},
    tensor::DType,
    tensor::{
        activation::{gelu, relu, sigmoid, softmax},
        module::{conv_transpose2d, conv1d, conv2d, embedding, layer_norm, linear},
        ops::{ConvOptions, ConvTransposeOptions},
    },
};
use half::f16;
use safetensors::{Dtype, SafeTensors};
use std::{collections::HashMap, fs, path::Path};

enum Weight {
    Vector(Tensor<1>),
    Matrix(Tensor<2>),
    Conv1(Tensor<3>),
    Conv2(Tensor<4>),
}

pub struct Weights {
    tensors: HashMap<String, Weight>,
    pub device: Device,
}

impl Weights {
    pub fn open(dir: &Path, name: &str, device: &Device) -> Result<Self> {
        let path = dir.join(format!("{name}.safetensors"));
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let file = SafeTensors::deserialize(&bytes)
            .with_context(|| format!("parse {}", path.display()))?;
        let mut tensors = HashMap::new();
        for (key, tensor) in file.tensors() {
            let data = match tensor.dtype() {
                #[cfg(target_endian = "little")]
                Dtype::F32 => TensorData::from_bytes_vec(
                    tensor.data().to_vec(), tensor.shape(), DType::F32,
                ),
                #[cfg(target_endian = "big")]
                Dtype::F32 => TensorData::new(
                    tensor.data().chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>(),
                    tensor.shape(),
                ),
                Dtype::F16 => TensorData::new(
                    tensor.data().chunks_exact(2)
                        .map(|b| f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32())
                        .collect::<Vec<_>>(),
                    tensor.shape(),
                ),
                dtype => bail!("{name}/{key} has unsupported type {dtype:?}"),
            };
            let weight = match tensor.shape().len() {
                1 => Weight::Vector(Tensor::from_data(data, device)),
                2 => Weight::Matrix(Tensor::from_data(data, device)),
                3 => Weight::Conv1(Tensor::from_data(data, device)),
                4 => Weight::Conv2(Tensor::from_data(data, device)),
                rank => bail!("{name}/{key} has unsupported rank {rank}"),
            };
            tensors.insert(key, weight);
        }
        Ok(Self {
            tensors,
            device: device.clone(),
        })
    }

    pub fn vector(&self, key: &str) -> Tensor<1> {
        match self.tensors.get(key) {
            Some(Weight::Vector(value)) => value.clone(),
            _ => panic!("expected checkpoint vector {key}"),
        }
    }

    pub fn matrix(&self, key: &str) -> Tensor<2> {
        match self.tensors.get(key) {
            Some(Weight::Matrix(value)) => value.clone(),
            _ => panic!("expected checkpoint matrix {key}"),
        }
    }

    pub fn linear<const D: usize>(&self, layer: &str, x: Tensor<D>) -> Tensor<D> {
        let weight = self.matrix(&format!("{layer}.weight")).transpose();
        let bias = self.vector(&format!("{layer}.bias"));
        linear(x, weight, Some(bias))
    }

    pub fn lookup(&self, layer: &str, indices: Tensor<2, Int>) -> Tensor<3> {
        embedding(self.matrix(&format!("{layer}.weight")), indices)
    }

    pub fn norm<const D: usize>(&self, layer: &str, x: Tensor<D>) -> Tensor<D> {
        layer_norm(
            x,
            self.vector(&format!("{layer}.weight")),
            Some(self.vector(&format!("{layer}.bias"))),
            1e-5,
        )
    }

    pub fn conv1(
        &self,
        layer: &str,
        x: Tensor<3>,
        stride: usize,
        pad: usize,
        dilation: usize,
        groups: usize,
    ) -> Tensor<3> {
        let key = format!("{layer}.weight");
        let Some(Weight::Conv1(weight)) = self.tensors.get(&key) else {
            panic!("expected checkpoint convolution {key}");
        };
        conv1d(
            x,
            weight.clone(),
            Some(self.vector(&format!("{layer}.bias"))),
            ConvOptions::new([stride], [pad], [dilation], groups),
        )
    }

    pub fn conv2(
        &self,
        layer: &str,
        x: Tensor<4>,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) -> Tensor<4> {
        let key = format!("{layer}.weight");
        let Some(Weight::Conv2(weight)) = self.tensors.get(&key) else {
            panic!("expected checkpoint convolution {key}");
        };
        let bias = self
            .tensors
            .contains_key(&format!("{layer}.bias"))
            .then(|| self.vector(&format!("{layer}.bias")));
        conv2d(
            x,
            weight.clone(),
            bias,
            ConvOptions::new([stride; 2], [pad; 2], [dilation; 2], 1),
        )
    }

    pub fn upsample(&self, layer: &str, x: Tensor<4>) -> Tensor<4> {
        let key = format!("{layer}.weight");
        let Some(Weight::Conv2(weight)) = self.tensors.get(&key) else {
            panic!("expected checkpoint transposed convolution {key}");
        };
        conv_transpose2d(
            x,
            weight.clone(),
            Some(self.vector(&format!("{layer}.bias"))),
            ConvTransposeOptions::new([2; 2], [0; 2], [0; 2], [1; 2], 1),
        )
    }

    pub fn group_norm(&self, layer: &str, x: Tensor<4>) -> Tensor<4> {
        let [batch, channels, height, width] = x.dims();
        let grouped = x.reshape([batch, 8, channels / 8 * height * width]);
        let centered = grouped.clone() - grouped.mean_dim(2);
        let var = centered.clone().square().mean_dim(2);
        let norm = (centered / (var + 1e-5).sqrt()).reshape([batch, channels, height, width]);
        norm * self
            .vector(&format!("{layer}.weight"))
            .reshape([1, channels, 1, 1])
            + self
                .vector(&format!("{layer}.bias"))
                .reshape([1, channels, 1, 1])
    }

    pub fn transformer(&self, layer: &str, x: Tensor<3>, heads: usize) -> Tensor<3> {
        let qkv = linear(
            self.norm(&format!("{layer}.norm1"), x.clone()),
            self.matrix(&format!("{layer}.self_attn.in_proj_weight"))
                .transpose(),
            Some(self.vector(&format!("{layer}.self_attn.in_proj_bias"))),
        );
        let [q, k, v] = split3(qkv);
        let attended = attend(heads_of(q, heads), heads_of(k, heads), heads_of(v, heads));
        let x = x + self.linear(&format!("{layer}.self_attn.out_proj"), attended);
        let h = self.norm(&format!("{layer}.norm2"), x.clone());
        let h = relu(self.linear(&format!("{layer}.linear1"), h));
        x + self.linear(&format!("{layer}.linear2"), h)
    }

    /// Both directions have the same length. Keep them in one batched recurrence
    /// so an accelerator can dispatch each timestep once for the pair.
    pub fn recurrent(&self, name: &str, mut x: Tensor<3>, layers: usize, lstm: bool) -> Tensor<3> {
        for layer in 0..layers {
            let weights = |kind| {
                let direction = |suffix| {
                    self.matrix(&format!("{name}.weight_{kind}_l{layer}{suffix}"))
                        .transpose()
                        .unsqueeze_dim::<3>(0)
                };
                Tensor::cat(vec![direction(""), direction("_reverse")], 0)
            };
            let bias = |kind| {
                let direction = |suffix| {
                    self.vector(&format!("{name}.bias_{kind}_l{layer}{suffix}"))
                        .unsqueeze_dim::<2>(0)
                };
                Tensor::cat(vec![direction(""), direction("_reverse")], 0).unsqueeze_dim::<3>(1)
            };
            let [batch, length, features] = x.dims();
            let recurrent_weights = weights("hh");
            let [_, hidden, gates] = recurrent_weights.dims();
            let recurrent_bias = bias("hh");
            let input = Tensor::cat(
                vec![
                    x.clone().reshape([1, batch * length, features]),
                    x.flip([1]).reshape([1, batch * length, features]),
                ],
                0,
            );
            let input = (input.matmul(weights("ih")) + bias("ih"))
                .reshape([2, batch, length, gates])
                .swap_dims(1, 2);
            let mut h = Tensor::zeros([2, batch, hidden], &self.device);
            let mut cell = h.clone();
            let mut output = Vec::with_capacity(length);
            for i in 0..length {
                let p = input
                    .clone()
                    .slice([0..2, i..i + 1, 0..batch, 0..gates])
                    .squeeze_dim::<3>(1);
                let q = h.clone().matmul(recurrent_weights.clone()) + recurrent_bias.clone();
                h = if lstm {
                    let [i, f, g, o]: [_; 4] = (p + q).chunk(4, 2).try_into().unwrap();
                    cell = sigmoid(f) * cell + sigmoid(i) * g.tanh();
                    sigmoid(o) * cell.clone().tanh()
                } else {
                    let [pr, pz, pn] = split3(p);
                    let [qr, qz, qn] = split3(q);
                    let reset = sigmoid(pr + qr);
                    let update = sigmoid(pz + qz);
                    let candidate = (pn + reset * qn).tanh();
                    candidate.clone() + update * (h - candidate)
                };
                output.push(h.clone().unsqueeze_dim::<4>(2));
            }
            let result = Tensor::cat(output, 2);
            let forward = result
                .clone()
                .slice([0..1, 0..batch, 0..length, 0..hidden])
                .squeeze_dim::<3>(0);
            let backward = result
                .slice([1..2, 0..batch, 0..length, 0..hidden])
                .squeeze_dim::<3>(0)
                .flip([1]);
            x = Tensor::cat(vec![forward, backward], 2);
        }
        x
    }

    pub fn reference_stem(&self, prefix: &str, mut x: Tensor<3>) -> Tensor<3> {
        x = x.swap_dims(1, 2);
        for (i, stride) in [1, 2, 2].into_iter().enumerate() {
            x = gelu(self.conv1(&format!("{prefix}stem.{}", i * 2), x, stride, 2, 1, 1));
        }
        self.recurrent(&format!("{prefix}gru"), x.swap_dims(1, 2), 2, false)
    }
}

pub fn split3(x: Tensor<3>) -> [Tensor<3>; 3] {
    x.chunk(3, 2).try_into().unwrap()
}

pub fn heads_of(x: Tensor<3>, heads: usize) -> Tensor<4> {
    let [batch, length, dim] = x.dims();
    x.reshape([batch, length, heads, dim / heads])
        .swap_dims(1, 2)
}

pub fn attend(q: Tensor<4>, k: Tensor<4>, v: Tensor<4>) -> Tensor<3> {
    let [batch, heads, length, dim] = q.dims();
    let score = q.matmul(k.swap_dims(2, 3)) / (dim as f32).sqrt();
    softmax(score, 3)
        .matmul(v)
        .swap_dims(1, 2)
        .reshape([batch, length, heads * dim])
}

pub fn floats<const D: usize>(values: Vec<f32>, dims: [usize; D], device: &Device) -> Tensor<D> {
    Tensor::from_data(TensorData::new(values, dims), device)
}

pub fn ints(values: Vec<i64>, device: &Device) -> Tensor<2, Int> {
    let length = values.len();
    Tensor::from_data(TensorData::new(values, [1, length]), device)
}

pub fn values<const D: usize>(x: Tensor<D>) -> Vec<f32> {
    x.into_data_as::<f32>()
        .try_into_vec()
        .expect("float32 tensor")
}

pub fn unit(x: Tensor<2>) -> Tensor<2> {
    x.clone() / x.square().sum_dim(1).clamp_min(1e-12).sqrt()
}
