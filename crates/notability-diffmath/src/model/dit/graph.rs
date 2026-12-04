use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{FloatDType, activation},
};

use crate::checkpoint::{Init, ModelWeights};

use super::super::{
    ModelConfig,
    layers::{
        Attention, AttentionMask, Convolution, Linear, compute_vector, frequencies, layer_norm,
        sinusoidal,
    },
};

const MAX_DEPTH: usize = 48;
const RELATIONS: usize = crate::relast::RELATIONS.len();

pub(super) struct GraphEncoder {
    symbol: nn::Embedding,
    relation: nn::Embedding,
    depth: nn::Embedding,
    mixer: Mixer,
}

enum Mixer {
    Legacy(LegacyMixer),
    Paper(PaperMixer),
}

struct LegacyMixer {
    parent_projection: Linear,
    local_norm: nn::LayerNorm,
    local_mix: Convolution,
    local_first: Linear,
    local_last: Linear,
    norm: nn::LayerNorm,
    attention: Attention,
    length_first: Linear,
    length_last: Linear,
}

pub(super) struct Encoding {
    pub(super) features: Tensor<3>,
    pub(super) valid: Tensor<2, Bool>,
    pub(super) location: Tensor<1>,
    pub(super) log_scale: Tensor<1>,
}

impl GraphEncoder {
    pub(super) fn positions(&self, range: Tensor<1>) -> Tensor<3> {
        let half = self.symbol.weight.val().dims()[1] / 2;
        let frequencies = frequencies(half, half - 1, &range.device()).unsqueeze_dim::<2>(0);
        sinusoidal(range, frequencies)
            .unsqueeze_dim::<3>(0)
            .cast(FloatDType::from(self.symbol.weight.val().dtype()))
    }

    pub(super) fn load(
        archive: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        width: usize,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            symbol: embedding(archive, "model.graph.symbol.weight", vocabulary, width)?,
            relation: embedding(archive, "model.graph.relation.weight", RELATIONS, width)?,
            depth: embedding(archive, "model.graph.depth.weight", MAX_DEPTH + 1, width)?,
            mixer: if config.paper_dit {
                Mixer::Paper(PaperMixer::load(archive, width, device)?)
            } else {
                Mixer::Legacy(LegacyMixer::load(
                    archive,
                    width,
                    config.heads as usize,
                    device,
                )?)
            },
        })
    }

    pub(super) fn forward(
        &self,
        tree: Tensor<3, Int>,
        counts: Tensor<1>,
        positions: Tensor<3>,
    ) -> Encoding {
        let [batch, tokens, _] = tree.dims();
        let weight = self.symbol.weight.val();
        let width = weight.dims()[1];
        let dtype = FloatDType::from(weight.dtype());
        let ids = tree.clone().select_dim::<2>(2, 0);
        let valid = ids.clone().not_equal_elem(0);
        let symbols = self.symbol.forward(ids) * valid.clone().cast(dtype).unsqueeze_dim::<3>(2);
        let parents = tree.clone().select_dim::<2>(2, 3);
        let relations = self.relation.forward(tree.clone().select_dim::<2>(2, 1));
        let depths = self
            .depth
            .forward(tree.select_dim::<2>(2, 2).clamp_max(MAX_DEPTH as i64));
        let symbols = match &self.mixer {
            Mixer::Legacy(mixer) => {
                let device = symbols.device();
                let parents = parents.unsqueeze_dim::<3>(2).expand([batch, tokens, width]);
                let parent_features = Tensor::cat(
                    vec![
                        Tensor::zeros([batch, 1, width], (&device, dtype.into())),
                        symbols.clone(),
                    ],
                    1,
                )
                .gather(1, parents);
                symbols + depths + mixer.parent_projection.forward(parent_features)
            }
            Mixer::Paper(_) => symbols + depths,
        };
        let graph =
            Tensor::stack::<4>(vec![relations, symbols], 2).reshape([batch, tokens * 2, width]);
        let valid = valid
            .unsqueeze_dim::<3>(2)
            .expand([batch, tokens, 2])
            .reshape([batch, tokens * 2]);
        match &self.mixer {
            Mixer::Legacy(mixer) => mixer.forward(graph, counts, positions, valid),
            Mixer::Paper(mixer) => mixer.forward(graph, counts, positions, valid),
        }
    }
}

impl LegacyMixer {
    fn load(
        archive: &ModelWeights<'_, '_>,
        width: usize,
        heads: usize,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            parent_projection: Linear::load(
                archive,
                "model.graph.parent_projection",
                width,
                width,
                true,
                device,
            )?,
            local_norm: layer_norm(archive, "model.graph.local.norm", width, device)?,
            local_mix: Convolution::load(archive, "model.graph.local.mix", width, 3, 1, false)?,
            local_first: Linear::load(
                archive,
                "model.graph.local.ff.first",
                width,
                width * 2,
                true,
                device,
            )?,
            local_last: Linear::load(
                archive,
                "model.graph.local.ff.last",
                width * 2,
                width,
                true,
                device,
            )?,
            norm: layer_norm(archive, "model.graph.norm", width, device)?,
            attention: Attention::load(
                archive,
                "model.graph.attention",
                width,
                heads,
                true,
                device,
            )?,
            length_first: Linear::load(
                archive,
                "model.graph.length_head.first",
                width + 1,
                width,
                true,
                device,
            )?,
            length_last: Linear::load(
                archive,
                "model.graph.length_head.last",
                width,
                2,
                true,
                device,
            )?,
        })
    }

    fn forward(
        &self,
        graph: Tensor<3>,
        counts: Tensor<1>,
        positions: Tensor<3>,
        valid: Tensor<2, Bool>,
    ) -> Encoding {
        let dtype = FloatDType::from(graph.dtype());
        let mask = valid.clone().cast(dtype).unsqueeze_dim::<3>(2);
        let features = self.local_mix.forward(
            self.local_norm
                .forward(graph.clone().cast(FloatDType::F32))
                .cast(dtype)
                * mask.clone(),
        );
        let graph = (graph
            + self
                .local_last
                .forward(activation::silu(self.local_first.forward(features))))
            * mask.clone()
            + positions;
        let normalized = self.norm.forward(graph.clone().cast(FloatDType::F32));
        let attention_mask = AttentionMask::new(valid.clone(), dtype);
        let features = (graph
            + self
                .attention
                .self_attend(normalized, &attention_mask, None))
            * mask;
        let pooled = features
            .clone()
            .cast(FloatDType::F32)
            .sum_dim(1)
            .squeeze_dim::<2>(1)
            / valid.clone().float().sum_dim(1).clamp_min(1.);
        let length = self
            .length_last
            .forward(activation::silu(self.length_first.forward(Tensor::cat(
                vec![pooled.detach(), counts.log1p().unsqueeze_dim::<2>(1)],
                1,
            ))))
            .cast(FloatDType::F32);
        Encoding {
            features,
            valid,
            location: length.clone().select_dim::<1>(1, 0) + 64_f64.ln(),
            log_scale: length.select_dim::<1>(1, 1).clamp(-2.5, 1.),
        }
    }
}

struct PaperMixer {
    blocks: Vec<ConvNeXt>,
}

impl PaperMixer {
    fn load(archive: &ModelWeights<'_, '_>, width: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            blocks: (0..3)
                .map(|i| {
                    ConvNeXt::load(archive, &format!("model.graph.convnext.{i}"), width, device)
                })
                .collect::<Result<_>>()?,
        })
    }

    fn forward(
        &self,
        graph: Tensor<3>,
        counts: Tensor<1>,
        positions: Tensor<3>,
        valid: Tensor<2, Bool>,
    ) -> Encoding {
        let mask = valid
            .clone()
            .cast(FloatDType::from(graph.dtype()))
            .unsqueeze_dim::<3>(2);
        let mut features = (graph + positions) * mask.clone();
        for block in &self.blocks {
            features = block.forward(features, &mask);
        }
        // Fixed sampling prior based on the point counts in the prepared training set.
        let location = (counts * 14. + 100.).log();
        Encoding {
            features,
            valid,
            log_scale: location.clone().zeros_like() - 1.2,
            location,
        }
    }
}

struct ConvNeXt {
    depthwise: nn::conv::Conv1d,
    norm: nn::LayerNorm,
    expand: Linear,
    project: Linear,
    gamma: Tensor<1>,
    beta: Tensor<1>,
}

impl ConvNeXt {
    fn load(
        archive: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        device: &Device,
    ) -> Result<Self> {
        let name = format!("{path}.depthwise.weight");
        let weight = archive
            .raw(&name, [width, 7], Init::Uniform(7))?
            .reshape([width, 1, 7])
            .cast(archive.dtype);
        let weight = archive.bind(weight, [name.as_str()], |gradient| [gradient.flatten(0, 2)]);
        let bias = compute_vector(
            archive,
            &format!("{path}.depthwise.bias"),
            width,
            Init::Zero,
        )?;
        let hidden = width * 4;
        Ok(Self {
            depthwise: nn::conv::Conv1d {
                weight: burn::module::Param::initialized(burn::module::ParamId::new(), weight),
                bias: Some(burn::module::Param::initialized(
                    burn::module::ParamId::new(),
                    bias,
                )),
                stride: 1,
                kernel_size: 7,
                dilation: 1,
                groups: width,
                padding: nn::PaddingConfig1d::Explicit(3, 3),
            },
            norm: layer_norm(archive, &format!("{path}.norm"), width, device)?,
            expand: Linear::load(
                archive,
                &format!("{path}.expand"),
                width,
                hidden,
                true,
                device,
            )?,
            project: Linear::load(
                archive,
                &format!("{path}.project"),
                hidden,
                width,
                true,
                device,
            )?,
            gamma: compute_vector(archive, &format!("{path}.grn.gamma"), hidden, Init::Zero)?,
            beta: compute_vector(archive, &format!("{path}.grn.beta"), hidden, Init::Zero)?,
        })
    }

    fn forward(&self, x: Tensor<3>, mask: &Tensor<3>) -> Tensor<3> {
        let local = self
            .depthwise
            .forward(x.clone().swap_dims(1, 2))
            .swap_dims(1, 2);
        let normalized = self.norm.forward(local.cast(FloatDType::F32));
        let activated = activation::gelu(self.expand.forward(normalized)).cast(FloatDType::F32)
            * mask.clone().cast(FloatDType::F32);
        let norm = (activated.clone().square().sum_dim(1) + 1e-12).sqrt();
        let response = norm.clone() / (norm.mean_dim(2) + 1e-6);
        let gamma = self.gamma.clone().cast(FloatDType::F32).unsqueeze::<3>();
        let beta = self.beta.clone().cast(FloatDType::F32).unsqueeze::<3>();
        let calibrated = activated.clone() + gamma * activated * response + beta;
        (x + self.project.forward(calibrated)) * mask.clone()
    }
}

fn embedding(
    archive: &ModelWeights<'_, '_>,
    name: &str,
    rows: usize,
    width: usize,
) -> Result<nn::Embedding> {
    let values = archive
        .raw(name, [rows, width], Init::Normal)?
        .cast(archive.dtype);
    let weight = archive.bind(values, [name], |gradient| [gradient.flatten(0, 1)]);
    Ok(nn::Embedding {
        weight: burn::module::Param::initialized(burn::module::ParamId::new(), weight),
    })
}
