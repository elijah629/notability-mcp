use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{FloatDType, activation},
};

use crate::checkpoint::{Init, ModelWeights};

use super::super::{
    ModelConfig,
    layers::{Attention, AttentionMask, Convolution, Linear, frequencies, layer_norm, sinusoidal},
};

const MAX_DEPTH: usize = 48;
const RELATIONS: usize = crate::relast::RELATIONS.len();

pub(super) struct GraphEncoder {
    symbol: nn::Embedding,
    relation: nn::Embedding,
    depth: nn::Embedding,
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
            .cast(self.parent_projection.dtype())
    }

    pub(super) fn load(
        archive: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let width = config.width as usize;
        Ok(Self {
            symbol: embedding(archive, "model.graph.symbol.weight", vocabulary, width)?,
            relation: embedding(archive, "model.graph.relation.weight", RELATIONS, width)?,
            depth: embedding(archive, "model.graph.depth.weight", MAX_DEPTH + 1, width)?,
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
                config.heads as usize,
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
        let device = tree.device();
        let symbols = self.symbol.forward(ids) * valid.clone().cast(dtype).unsqueeze_dim::<3>(2);
        let parents = tree
            .clone()
            .select_dim::<2>(2, 3)
            .unsqueeze_dim::<3>(2)
            .expand([batch, tokens, width]);
        let parents = Tensor::cat(
            vec![
                Tensor::zeros([batch, 1, width], (&device, dtype.into())),
                symbols.clone(),
            ],
            1,
        )
        .gather(1, parents);
        let relations = self.relation.forward(tree.clone().select_dim::<2>(2, 1));
        let depths = self
            .depth
            .forward(tree.select_dim::<2>(2, 2).clamp_max(MAX_DEPTH as i64));
        let symbols = symbols + depths + self.parent_projection.forward(parents);
        let graph =
            Tensor::stack::<4>(vec![relations, symbols], 2).reshape([batch, tokens * 2, width]);
        let valid = valid
            .unsqueeze_dim::<3>(2)
            .expand([batch, tokens, 2])
            .reshape([batch, tokens * 2]);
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
