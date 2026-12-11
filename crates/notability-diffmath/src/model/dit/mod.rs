mod denoiser;
mod graph;

use std::collections::{BTreeMap, btree_map::Entry};

use anyhow::Result;
use burn::{prelude::*, tensor::ops::PadMode};

use crate::{checkpoint::{Init, ModelWeights}, timing};

use self::{
    denoiser::{Denoiser, DenoiserInput, Positions},
    graph::GraphEncoder,
};
use super::{
    ModelConfig,
    layers::{compute_vector, indices},
};

pub struct MathDit {
    denoiser: Denoiser,
    graph: GraphEncoder,
    null_graph: Tensor<1>,
    length_weight: f64,
}

pub struct Inputs {
    pub clean: Tensor<3>,
    pub valid: Tensor<2, Bool>,
    pub tree: Tensor<3, Int>,
    pub counts: Tensor<1>,
    pub length_targets: Tensor<1>,
    pub condition_drop: Tensor<1, Bool>,
    pub time: Tensor<1>,
    pub noise: Tensor<3>,
}

impl Inputs {
    pub fn bucketed(self) -> Self {
        let (length, tokens) = self.padded_shape();
        self.pad_to(length, tokens)
    }

    pub(crate) fn bucket_shape(length: usize, tokens: usize) -> (usize, usize) {
        // Keep the original batch plan and seed shapes. Only pad the DiT
        // kernel dimensions, and limit padding for short sequences.
        fn extra(length: usize, tile: usize) -> usize {
            let extra = (tile - length % tile) % tile;
            if extra <= length / 8 { extra } else { 0 }
        }

        (length + extra(length, 8), tokens + extra(tokens, 4))
    }

    fn padded_shape(&self) -> (usize, usize) {
        Self::bucket_shape(self.clean.dims()[1], self.tree.dims()[1])
    }

    pub(crate) fn pad_to(mut self, length: usize, tokens: usize) -> Self {
        let positions = length - self.clean.dims()[1];
        let tokens = tokens - self.tree.dims()[1];
        if positions > 0 {
            let empty = Tensor::full(
                [self.valid.dims()[0], positions],
                false,
                &self.valid.device(),
            );
            let zero = PadMode::Constant(0.);
            self.clean = self
                .clean
                .pad([(0, 0), (0, positions), (0, 0)], zero.clone());
            self.noise = self.noise.pad([(0, 0), (0, positions), (0, 0)], zero);
            self.valid = Tensor::cat(vec![self.valid, empty], 1);
        }
        if tokens > 0 {
            self.tree = self
                .tree
                .pad([(0, 0), (0, tokens), (0, 0)], PadMode::Constant(0.));
        }
        self
    }

    pub fn pack(inputs: Vec<Self>) -> Self {
        let (length, tokens) = inputs.iter().map(Self::padded_shape).fold(
            (0, 0),
            |(length, tokens), (next_length, next_tokens)| {
                (length.max(next_length), tokens.max(next_tokens))
            },
        );
        let inputs: Vec<_> = inputs
            .into_iter()
            .map(|input| input.pad_to(length, tokens))
            .collect();
        macro_rules! cat {
            ($field:ident) => {
                Tensor::cat(inputs.iter().map(|input| input.$field.clone()).collect(), 0)
            };
        }
        Self {
            clean: cat!(clean),
            valid: cat!(valid),
            tree: cat!(tree),
            counts: cat!(counts),
            length_targets: cat!(length_targets),
            condition_drop: cat!(condition_drop),
            time: cat!(time),
            noise: cat!(noise),
        }
    }
}

pub struct Loss {
    pub diffusion: Tensor<1>,
    pub validation_totals: Option<Tensor<1>>,
    pub length_nll: Tensor<1>,
    pub total: Tensor<1>,
}

pub struct Tables<'a> {
    denoiser: &'a Positions,
    conditioning: &'a ConditioningPositions,
}

struct ConditioningPositions {
    graph: Tensor<3>,
    null_mask: Tensor<2, Bool>,
}

#[derive(Default)]
pub struct TableCache {
    denoiser: BTreeMap<usize, Positions>,
    conditioning: BTreeMap<usize, ConditioningPositions>,
}

impl TableCache {
    pub fn get<'model>(
        &mut self,
        input: &Inputs,
        model: impl FnOnce() -> Result<&'model MathDit>,
    ) -> Result<Tables<'_>> {
        let length = input.clean.dims()[1];
        let tokens = input.tree.dims()[1];
        let denoiser = self.denoiser.entry(length);
        let conditioning = self.conditioning.entry(tokens);
        let (denoiser, conditioning) = match (denoiser, conditioning) {
            (Entry::Occupied(denoiser), Entry::Occupied(conditioning)) => {
                return Ok(Tables {
                    denoiser: denoiser.into_mut(),
                    conditioning: conditioning.into_mut(),
                });
            }
            entries => entries,
        };
        let model = model()?;
        let device = input.clean.device();
        let denoiser = denoiser.or_insert_with(|| model.denoiser.positions(length, &device));
        let conditioning = conditioning.or_insert_with(|| {
            let range = indices(tokens * 2, &device);
            ConditioningPositions {
                graph: model.graph.positions(range.clone()),
                null_mask: range.equal_elem(0).unsqueeze_dim::<2>(0),
            }
        });
        Ok(Tables {
            denoiser,
            conditioning,
        })
    }
}

impl MathDit {
    pub fn diffusion_steps(&self) -> usize {
        self.denoiser.diffusion_steps()
    }

    pub fn condition_dropout(&self) -> f64 {
        self.denoiser.condition_dropout()
    }

    pub fn load(
        archive: &ModelWeights<'_, '_>,
        config: &ModelConfig,
        vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let graph_width = config.width as usize;
        Ok(Self {
            denoiser: Denoiser::load(archive, config, graph_width, device)?,
            graph: GraphEncoder::load(archive, config, graph_width, vocabulary, device)?,
            null_graph: compute_vector(archive, "model.null_graph", graph_width, Init::Zero)?,
            length_weight: config.length_weight,
        })
    }

    pub fn forward(&self, input: &Inputs, tables: &Tables<'_>, validation: bool) -> Loss {
        let (prediction, nll, log_length) = self.predict(input, tables);
        let (error, mask) = Self::masked_error(input, &prediction);
        let validation_totals = validation.then(|| {
            // Near the start of sampling, little ink structure survives in the input.
            let high_noise = input.time.clone().greater_equal_elem(0.75).float().unsqueeze_dim::<2>(1);
            let channels = input.clean.dims()[2] as f64;
            let count = (mask.clone() * high_noise.clone()).sum() * channels;
            let sum = (error.clone() * high_noise.unsqueeze_dim::<3>(2)).sum();
            let length_error = log_length.exp().round().clamp_min(1.) - input.length_targets.clone();
            let length_mae = length_error.clone().abs().sum();
            let length_bias = length_error.sum();
            let rows = Tensor::full([1], input.length_targets.dims()[0] as f64, &input.clean.device());
            Tensor::cat(vec![sum, count, length_mae, length_bias, rows], 0)
        });
        let diffusion = error.sum() / (mask.sum() * input.clean.dims()[2] as f64).clamp_min(1.);
        let length_nll = nll.mean();
        let total = diffusion.clone() + length_nll.clone() * self.length_weight;
        Loss {
            diffusion,
            validation_totals,
            length_nll,
            total,
        }
    }

    pub fn grouped_loss(
        &self,
        input: &Inputs,
        tables: &Tables<'_>,
        groups: &[usize],
        total_rows: usize,
    ) -> (Tensor<1>, Tensor<1>, Tensor<1>) {
        let (prediction, nll, _) = self.predict(input, tables);
        let (error, mask) = Self::masked_error(input, &prediction);
        let [batch, positions, channels] = input.clean.dims();
        // Reduce to one value per row before slicing. Each slice's backward
        // otherwise scatters into a full copy of the packed activation shape.
        let error = error
            .reshape([batch, positions * channels])
            .sum_dim(1)
            .reshape([batch]);
        let count = mask.sum_dim(1).reshape([batch]);
        if let Some(&rows) = groups.first()
            && groups.iter().all(|&size| size == rows)
        {
            let shape = [groups.len(), rows];
            let error = error.reshape(shape).sum_dim(1);
            let count = count.reshape(shape).sum_dim(1);
            let weight = rows as f64 / total_rows as f64;
            let diffusion = (error / (count * channels as f64).clamp_min(1.)).sum() * weight;
            let length_nll = nll.reshape(shape).mean_dim(1).sum() * weight;
            let total = diffusion.clone() + length_nll.clone() * self.length_weight;
            return (total, diffusion, length_nll);
        }
        let mut start = 0;
        let (diffusion, length_nll) = groups
            .iter()
            .map(|&rows| {
                let weight = rows as f64 / total_rows as f64;
                let diffusion = error.clone().narrow(0, start, rows).sum()
                    / (count.clone().narrow(0, start, rows).sum() * channels as f64).clamp_min(1.);
                let length_nll = nll.clone().narrow(0, start, rows).mean();
                start += rows;
                (diffusion * weight, length_nll * weight)
            })
            .reduce(|(diffusion, nll), (next_diffusion, next_nll)| {
                (diffusion + next_diffusion, nll + next_nll)
            })
            .expect("packed inputs contain at least one microbatch");
        let total = diffusion.clone() + length_nll.clone() * self.length_weight;
        (total, diffusion, length_nll)
    }

    fn masked_error(input: &Inputs, prediction: &Tensor<3>) -> (Tensor<3>, Tensor<2>) {
        let mask = input.valid.clone().float();
        let error = (prediction.clone() - input.clean.clone()).square()
            * mask.clone().unsqueeze_dim::<3>(2);
        (error, mask)
    }

    fn predict(&self, input: &Inputs, tables: &Tables<'_>) -> (Tensor<3>, Tensor<1>, Tensor<1>) {
        let encoding = timing::measure("graph_encoder", || self.graph.forward(
            input.tree.clone(),
            input.counts.clone(),
            tables.conditioning.graph.clone(),
        ));
        let [batch, keys, width] = encoding.features.dims();
        let drop = input.condition_drop.clone();
        let graph = encoding.features.mask_where(
            drop.clone()
                .unsqueeze_dim::<2>(1)
                .unsqueeze_dim::<3>(2)
                .expand([batch, keys, width]),
            self.null_graph
                .clone()
                .unsqueeze::<3>()
                .expand([batch, keys, width]),
        );
        let graph_valid = encoding.valid.mask_where(
            drop.clone().unsqueeze_dim::<2>(1).expand([batch, keys]),
            tables.conditioning.null_mask.clone().expand([batch, keys]),
        );
        let counts = input.counts.clone().mask_fill(drop, 0.);
        let angle = (input.time.clone() * std::f64::consts::FRAC_PI_2).reshape([batch, 1, 1]);
        let noisy = angle.clone().cos().clamp_min(0.) * input.clean.clone()
            + angle.sin() * input.noise.clone();
        let prediction = timing::measure("denoiser_total", || self.denoiser.forward(
            &DenoiserInput {
                noisy,
                valid: input.valid.clone(),
                graph,
                graph_valid,
                time: input.time.clone(),
                counts,
            },
            tables.denoiser,
        ));
        let distance = (input.length_targets.clone().log() - encoding.location.clone())
            * encoding.log_scale.clone().neg().exp();
        (prediction, distance.square() * 0.5 + encoding.log_scale, encoding.location)
    }
}

pub struct SampleOptions {
    pub adaptive: bool,
    pub max_points: usize,
    pub steps: usize,
    pub points: Option<usize>,
    pub guidance: f64,
    pub length_variation: f64,
}

impl MathDit {
    pub fn generate(
        &self,
        tree: Tensor<3, Int>,
        count: Tensor<1>,
        opts: &SampleOptions,
    ) -> Result<(Tensor<3>, Tensor<2, Bool>, usize)> {
        use burn::tensor::Distribution;
        let device = count.device();
        let keys = tree.dims()[1] * 2;
        let width = self.null_graph.dims()[0];
        let range = indices(keys, &device);
        let positions = self.graph.positions(range.clone());
        let graph = self.graph.forward(tree, count.clone(), positions);
        let output_length = match opts.points {
            Some(value) => value,
            None => {
                let length_noise = Tensor::random([1], Distribution::Normal(0., 1.), &device);
                let estimated = (graph.location
                    + length_noise * graph.log_scale.exp() * opts.length_variation)
                    .clamp(0., (opts.max_points as f64).ln())
                    .exp()
                    .try_into_scalar::<f32>()?;
                (estimated.round() as usize).clamp(1, opts.max_points)
            }
        };
        let length = if opts.adaptive { output_length } else { output_length.div_ceil(4) };
        let channels = self.denoiser.latent();
        let valid = Tensor::<2, Bool>::ones([1, length], &device);
        let mut latent =
            Tensor::random([1, length, channels], Distribution::Normal(0., 1.), &device);
        let tables = self.denoiser.positions(length, &device);
        let guided = opts.guidance != 1.;
        let (graph_values, graph_valid, counts, denoise_valid) = if guided {
            let null = self
                .null_graph
                .clone()
                .unsqueeze::<3>()
                .expand([1, keys, width]);
            let null_valid = range.equal_elem(0).unsqueeze_dim::<2>(0);
            (
                Tensor::cat(vec![graph.features, null], 0),
                Tensor::cat(vec![graph.valid, null_valid], 0),
                Tensor::cat(vec![count, Tensor::zeros([1], &device)], 0),
                valid.clone().expand([2, length]),
            )
        } else {
            (graph.features, graph.valid, count, valid.clone())
        };
        // This cache lives only for the current sample and does not change the solver,
        // precision, branch order, model weights, seed, or number of steps.
        let prepared = (std::env::var_os("NOTABILITY_DISABLE_MATH_CACHE").is_none())
            .then(|| self.denoiser.prepare_sampling(&denoise_valid, &graph_values, &graph_valid, &tables));
        let branches = if guided { 2 } else { 1 };
        let shape = [1, length, channels];
        for i in 0..opts.steps {
            let current = 1. - i as f64 / opts.steps as f64;
            let next = 1. - (i + 1) as f64 / opts.steps as f64;
            let input = DenoiserInput {
                noisy: latent.clone().expand([branches, length, channels]),
                valid: denoise_valid.clone(),
                graph: graph_values.clone(),
                graph_valid: graph_valid.clone(),
                time: Tensor::full([branches], current, &device),
                counts: counts.clone(),
            };
            let prediction = if let Some(cache) = &prepared {
                self.denoiser.forward_sampling(&input, &tables, cache)
            } else {
                self.denoiser.forward(&input, &tables)
            };
            let estimate = if guided {
                let conditioned = prediction.clone().select_dim::<2>(0, 0).reshape(shape);
                let unconditioned = prediction.select_dim::<2>(0, 1).reshape(shape);
                unconditioned.clone() + (conditioned - unconditioned) * opts.guidance
            } else {
                prediction
            };
            let (noise, signal) = (current * std::f64::consts::FRAC_PI_2).sin_cos();
            let (next_noise, next_signal) = (next * std::f64::consts::FRAC_PI_2).sin_cos();
            let residual = (latent - estimate.clone() * signal.max(0.)) / noise.max(1e-5);
            latent = estimate * next_signal.max(0.) + residual * next_noise;
        }
        Ok((latent, valid, output_length))
    }
}
