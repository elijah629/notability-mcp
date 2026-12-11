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
        Attention, AttentionMask, Convolution, Linear, frequencies, layer_norm,
        sinusoidal,
    },
};

const MAX_DEPTH: usize = 48;
const RELATIONS: usize = crate::relast::RELATIONS.len();

pub(super) struct GraphEncoder {
    symbol: nn::Embedding,
    relation: nn::Embedding,
    depth: nn::Embedding,
    mixer: GraphMixer,
}

struct GraphMixer {
    parent_projection: Linear,
    local_norm: nn::LayerNorm,
    local_mix: Convolution,
    local_first: Linear,
    local_last: Linear,
    norm: nn::LayerNorm,
    attention: Attention,
    length_first: Linear,
    length_last: Linear,
    train_length_features: bool,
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
            mixer: GraphMixer::load(
                archive, width, config.heads as usize, config.train_length_features, device,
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
        let symbols = self.symbol.forward(ids) * valid.clone().cast(dtype).unsqueeze_dim::<3>(2);
        let parents = tree.clone().select_dim::<2>(2, 3);
        let relations = self.relation.forward(tree.clone().select_dim::<2>(2, 1));
        let depths = self
            .depth
            .forward(tree.select_dim::<2>(2, 2).clamp_max(MAX_DEPTH as i64));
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
        let symbols = symbols + depths + self.mixer.parent_projection.forward(parent_features);
        let graph =
            Tensor::stack::<4>(vec![relations, symbols], 2).reshape([batch, tokens * 2, width]);
        let valid = valid
            .unsqueeze_dim::<3>(2)
            .expand([batch, tokens, 2])
            .reshape([batch, tokens * 2]);
        self.mixer.forward(graph, counts, positions, valid)
    }
}

impl GraphMixer {
    fn load(
        archive: &ModelWeights<'_, '_>,
        width: usize,
        heads: usize,
        train_length_features: bool,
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
            train_length_features,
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
        // The baseline keeps length supervision out of the shared prompt encoder.
        let length_features = if self.train_length_features { pooled } else { pooled.detach() };
        let length = self
            .length_last
            .forward(activation::silu(self.length_first.forward(Tensor::cat(
                vec![length_features, counts.log1p().unsqueeze_dim::<2>(1)],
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Parameters;

    #[test]
    fn length_loss_can_train_shared_prompt_features() -> Result<()> {
        let device = Device::flex();
        for train_length_features in [false, true] {
            let config = ModelConfig {
                width: 32,
                heads: 4,
                train_length_features,
                ..Default::default()
            };
            let master = Parameters::new(None, "model", &device);
            let weights = ModelWeights::new(&master, true, false);
            let encoder = GraphEncoder::load(&weights, &config, 32, 16, &device)?;
            let tree = Tensor::from_data([[[2i64, 0, 0, 0], [3, 1, 1, 1]]], &device);
            let positions = encoder.positions(super::super::super::layers::indices(4, &device));
            let encoding = encoder.forward(tree, Tensor::from_data([2.], &device), positions);
            let distance = (encoding.location - 12_f64.ln()) * encoding.log_scale.clone().neg().exp();
            let length_nll = (distance.square() * 0.5 + encoding.log_scale).mean();
            weights.accumulate(length_nll.backward());
            let gradients = weights.finish();
            assert!(gradients.contains_key("graph.length_head.last.weight"));
            let symbol_gradient = gradients.get("graph.symbol.weight");
            assert_eq!(symbol_gradient.is_some(), train_length_features);
            if let Some(gradient) = symbol_gradient {
                assert!(gradient.clone().abs().sum().try_into_scalar::<f32>()? > 0.);
            }
        }
        Ok(())
    }
}
