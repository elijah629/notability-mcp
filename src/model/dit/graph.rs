use anyhow::Result;
use burn::{nn, prelude::*, tensor::activation};

use crate::checkpoint::{Init, Parameters};

use super::super::{
    ModelConfig,
    layers::{Attention, Convolution, Linear, frequencies, layer_norm, parameter},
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
    pub(super) frequencies: Tensor<2>,
}

pub(super) struct Encoding {
    pub(super) features: Tensor<3>,
    pub(super) valid: Tensor<2, Bool>,
    pub(super) location: Tensor<1>,
    pub(super) log_scale: Tensor<1>,
}

impl GraphEncoder {
    pub(super) fn load(
        archive: &Parameters<'_>,
        config: &ModelConfig,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let width = config.width as usize;
        Ok(Self {
            symbol: nn::Embedding {
                weight: parameter(
                    archive,
                    "model.graph.symbol.weight",
                    [vocabulary, width],
                    Init::Normal,
                )?,
            },
            relation: nn::Embedding {
                weight: parameter(
                    archive,
                    "model.graph.relation.weight",
                    [RELATIONS, width],
                    Init::Normal,
                )?,
            },
            depth: nn::Embedding {
                weight: parameter(
                    archive,
                    "model.graph.depth.weight",
                    [MAX_DEPTH + 1, width],
                    Init::Normal,
                )?,
            },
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
            frequencies: frequencies(width / 2, width / 2 - 1, device).unsqueeze_dim::<2>(0),
        })
    }

    pub(super) fn forward(
        &self,
        tree: Tensor<3, Int>,
        counts: Tensor<1>,
        positions: Tensor<3>,
    ) -> Encoding {
        let [batch, tokens, _] = tree.dims();
        let width = self.symbol.weight.val().dims()[1];
        let ids = tree.clone().select_dim::<2>(2, 0);
        let valid = ids.clone().not_equal_elem(0);
        let device = tree.device();
        let symbols = self.symbol.forward(ids) * valid.clone().float().unsqueeze_dim::<3>(2);
        let parents = tree
            .clone()
            .select_dim::<2>(2, 3)
            .unsqueeze_dim::<3>(2)
            .expand([batch, tokens, width]);
        let parents = Tensor::cat(
            vec![Tensor::zeros([batch, 1, width], &device), symbols.clone()],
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
        let mask = valid.clone().float().unsqueeze_dim::<3>(2);
        let features = self
            .local_mix
            .forward(self.local_norm.forward(graph.clone()) * mask.clone());
        let graph = (graph
            + self
                .local_last
                .forward(activation::silu(self.local_first.forward(features))))
            * mask.clone()
            + positions;
        let normalized = self.norm.forward(graph.clone());
        let features = (graph + self.attention.self_attend(normalized, valid.clone())) * mask;
        let pooled = features.clone().sum_dim(1).squeeze_dim::<2>(1)
            / valid.clone().float().sum_dim(1).clamp_min(1.);
        let length = self
            .length_last
            .forward(activation::silu(self.length_first.forward(Tensor::cat(
                vec![pooled.detach(), counts.log1p().unsqueeze_dim::<2>(1)],
                1,
            ))));
        Encoding {
            features,
            valid,
            location: length.clone().select_dim::<1>(1, 0) + 64_f64.ln(),
            log_scale: length.select_dim::<1>(1, 1).clamp(-2.5, 1.),
        }
    }
}
