use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{FloatDType, activation, module},
};

use crate::checkpoint::ModelWeights;

use super::{
    super::layers::{Attention, AttentionMask, FeedForward, Linear, Rotary, layer_norm},
    Loss, ModelConfig, mask, mean_masked,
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

pub(super) struct PaperHeads {
    trajectory: Vec<Block>,
    ocr_input: Linear,
    ocr: Block,
    ocr_output: Linear,
    vocabulary: usize,
    head_width: usize,
}

impl PaperHeads {
    pub(super) fn load(
        p: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let (width, latent, heads) = (
            config.width as usize,
            config.latent as usize,
            config.heads as usize,
        );
        Ok(Self {
            trajectory: (0..config.layers)
                .map(|i| Block::load(p, &format!("trajectory_blocks.{i}"), width, heads, device))
                .collect::<Result<_>>()?,
            ocr_input: Linear::load(p, "ctc.input", latent, width, true, device)?,
            ocr: Block::load(p, "ctc.block", width, heads, device)?,
            ocr_output: Linear::load(
                p,
                "ctc.output",
                width,
                4 * (vocabulary + crate::relast::RELATIONS.len()),
                true,
                device,
            )?,
            vocabulary,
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

    fn ctc(
        &self,
        z: Tensor<3>,
        frames: Tensor<2, Bool>,
        tree: Tensor<3, Int>,
    ) -> (Tensor<1>, Tensor<1>) {
        let [batch, length, _] = z.dims();
        let tokens = tree.dims()[1];
        let features = self.ocr_input.forward(z);
        let rotary = Rotary::new(length, self.head_width, &features.device());
        let attention_mask = AttentionMask::new(frames.clone(), FloatDType::from(features.dtype()));
        // Predict four independently parameterized emissions for each quarter-rate latent.
        let logits = self
            .ocr_output
            .forward(self.ocr.forward(features, &attention_mask, &rotary))
            .cast(FloatDType::F32)
            .reshape([
                batch,
                length * 4,
                self.vocabulary + crate::relast::RELATIONS.len(),
            ]);
        let symbols = tree.clone().select_dim::<2>(2, 0);
        let relations = tree.select_dim::<2>(2, 1) + self.vocabulary as i64;
        let targets =
            Tensor::stack::<3>(vec![relations, symbols.clone()], 2).reshape([batch, tokens * 2]);
        let input_lengths = (frames.int().sum_dim(1) * 4).squeeze_dim::<1>(1);
        let target_lengths = (symbols.not_equal_elem(0).int().sum_dim(1) * 2).squeeze_dim::<1>(1);
        // Very short ink can have fewer emissions than labels. Pass a feasible
        // empty alignment for those rows, then omit them from the reduction.
        let feasible = input_lengths.clone().greater_equal(target_lengths.clone());
        let target_lengths = target_lengths.mask_fill(feasible.clone().bool_not(), 0);
        let losses = module::ctc_loss(
            activation::log_softmax(logits, 2).swap_dims(0, 1),
            targets,
            input_lengths,
            target_lengths.clone(),
            0,
        );
        let weights = feasible.float();
        let loss = ((losses / target_lengths.float().clamp_min(1.)) * weights.clone()).sum()
            / weights.clone().sum().clamp_min(1.);
        (loss, 1. - weights.mean())
    }

    pub(super) fn loss(
        &self,
        output: Tensor<3>,
        ink: Tensor<3>,
        valid: Tensor<2, Bool>,
        z: Tensor<3>,
        frames: Tensor<2, Bool>,
        tree: Tensor<3, Int>,
        kl: Tensor<1>,
        kl_weight: f64,
        config: &ModelConfig,
    ) -> Loss {
        let [batch, points, _] = ink.dims();
        let (mixture, pen_logits) = split(output);
        let [mx, my, log_sx, log_sy, correlation, weights] = components(mixture);
        let log_sx = log_sx.clamp(-7., 4.);
        let log_sy = log_sy.clamp(-7., 4.);
        let x = (ink.clone().select_dim::<2>(2, 0).unsqueeze_dim::<3>(2) - mx)
            * log_sx.clone().neg().exp();
        let y = (ink.clone().select_dim::<2>(2, 1).unsqueeze_dim::<3>(2) - my)
            * log_sy.clone().neg().exp();
        let rho = correlation.tanh() * 0.999;
        let variance = rho.clone().square().neg() + 1.;
        let squared = x.clone().square() + y.clone().square();
        let quadratic = (squared - x * y * rho * 2.) / variance.clone();
        let log_pdf = (quadratic + variance.log()) * -0.5
            - log_sx
            - log_sy
            - (2. * std::f64::consts::PI).ln();
        let gmm = mean_masked(
            log_sum_exp(activation::log_softmax(weights, 2) + log_pdf).neg(),
            valid.clone(),
            1,
        );

        // Our ink marks stroke starts. Give multi-point stroke endings their
        // own class, retaining the start marker for single-point strokes.
        let starts = ink.select_dim::<2>(2, 2).int();
        let continued = valid.clone().bool_and(starts.clone().equal_elem(0));
        let next_continues = Tensor::cat(
            vec![
                continued.slice_dim(1, 1..points),
                Tensor::full([batch, 1], false, &valid.device()),
            ],
            1,
        );
        let ends = starts
            .clone()
            .equal_elem(0)
            .bool_and(next_continues.bool_not());
        let pen_target = starts.mask_fill(ends, 2);
        let pen_nll = activation::log_softmax(pen_logits, 2)
            .gather(2, pen_target.unsqueeze_dim::<3>(2))
            .neg();
        let focal = (pen_nll.clone().neg().exp().neg() + 1.).powf_scalar(config.pen_focal_gamma);
        let pen = mean_masked(focal * pen_nll, valid, 1);
        let (ctc, ctc_skipped) = self.ctc(z, frames, tree);
        let total = gmm.clone() * config.gmm_weight
            + pen.clone() * config.pen_weight
            + kl.clone() * kl_weight
            + ctc.clone() * config.ctc_weight;
        Loss {
            total,
            metrics: vec![
                ("gmm", gmm),
                ("pen", pen),
                ("kl", kl),
                ("ctc", ctc),
                ("ctc_skipped", ctc_skipped),
            ],
        }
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
