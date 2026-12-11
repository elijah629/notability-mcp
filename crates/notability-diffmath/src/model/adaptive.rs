//! A learned segmentation bottleneck for resampled (x, y, stroke start) sequences.
//! Each record stores two little-endian u16 counts (tokens, points), followed by
//! exactly that many 192-channel FP16 tokens. Encoder partitions are discarded.
use anyhow::{Result, ensure};
use burn::{
    prelude::*,
    tensor::{Distribution, FloatDType, IndexingUpdateOp, activation, f16},
};
use serde::{Deserialize, Serialize};

use crate::checkpoint::ModelWeights;

use super::{
    Loss, ModelConfig,
    layers::{Attention, AttentionMask, Convolution, Linear, frequencies, indices},
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Routing {
    pub warmup_steps: usize,
    pub rate_weight: f64,
    pub threshold: f64,
    // Absent in the original threshold-routed checkpoints.
    #[serde(default)]
    pub target_rate: Option<f64>,
    #[serde(default)]
    pub timed_segments: bool,
}

impl Default for Routing {
    fn default() -> Self {
        Self {
            warmup_steps: 1000,
            rate_weight: 0.05,
            threshold: 0.5,
            target_rate: Some(0.16),
            timed_segments: true,
        }
    }
}

impl Routing {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.rate_weight.is_finite() && self.rate_weight >= 0.,
            "invalid token rate weight"
        );
        ensure!(
            self.threshold > 0. && self.threshold < 1.,
            "boundary threshold must be in (0, 1)"
        );
        ensure!(
            self.target_rate.is_none_or(|rate| rate > 0. && rate < 1.),
            "target token rate must be in (0, 1)"
        );
        Ok(())
    }
}

const CHANNELS: usize = 192;
const DURATION_REFERENCE: f32 = 8.;
const RATE_REFERENCE: f64 = 128.;
const RATE_OVERSHOOT_WEIGHT: f64 = 4.;

struct Layout {
    points: Vec<usize>,
    counts: Vec<usize>,
    durations: Vec<usize>,
}

impl Layout {
    fn token_slots(&self) -> (usize, Vec<i64>) {
        let width = self.counts.iter().copied().max().unwrap();
        let slots = self
            .counts
            .iter()
            .enumerate()
            .flat_map(|(row, &count)| (0..count).map(move |i| (row * width + i) as i64))
            .collect();
        (width, slots)
    }
}

struct Partition {
    layout: Layout,
    starts: Vec<i64>,
    ends: Vec<i64>,
    sizes: Vec<f32>,
    samples: Vec<i64>,
    groups: Vec<i64>,
}

/// Batch-local slots indexed by the learned boundaries. Only the largest
/// count is read on the host to size the existing dense Burn attention.
struct DevicePartition {
    counts: Tensor<2, Int>,
    groups: Tensor<1, Int>,
    starts: Tensor<1, Int>,
    sizes: Tensor<1, Int>,
    local_phase: Tensor<2>,
    valid: Tensor<2, Bool>,
    width: usize,
}

impl DevicePartition {
    fn new(boundaries: Tensor<2, Bool>, valid: Tensor<2, Bool>) -> Result<Self> {
        let [batch, length] = valid.dims();
        let device = valid.device();
        let point = Tensor::<1, Int>::arange(0..length as i64, &device)
            .unsqueeze_dim::<2>(0)
            .expand([batch, length]);
        let boundaries = boundaries
            .bool_or(point.clone().equal_elem(0))
            .bool_and(valid.clone());
        let counts = boundaries.clone().int().sum_dim(1);
        let width = counts.clone().max().try_into_scalar::<i32>()? as usize;
        ensure!(width > 0, "empty ink batch");
        let offset =
            Tensor::<1, Int>::arange(0..batch as i64, &device).unsqueeze_dim::<2>(1) * width as i64;
        let groups = (segment_prefix(boundaries.clone().int()) - 1).clamp_min(0) + offset;
        let groups = groups.reshape([batch * length]);
        let slot_shape = [batch * width];
        let slots = Tensor::<1, Int>::zeros(slot_shape, &device);
        let sizes = slots.clone().select_assign(
            0,
            groups.clone(),
            valid.clone().int().reshape([batch * length]),
            IndexingUpdateOp::Add,
        );
        let starts = slots.select_assign(
            0,
            groups.clone(),
            (point.clone() * boundaries.int()).reshape([batch * length]),
            IndexingUpdateOp::Add,
        );
        let slot_starts = starts
            .clone()
            .select(0, groups.clone())
            .reshape([batch, length]);
        let slot_sizes = sizes
            .clone()
            .select(0, groups.clone())
            .reshape([batch, length]);
        let phase_scale =
            Tensor::full([1, 1], 8., &device) / (slot_sizes.float() - 1.).clamp_min(1.);
        let local_phase = (point - slot_starts).float() * phase_scale;
        let offsets = Tensor::<1, Int>::arange(0..batch as i64, &device)
            .unsqueeze_dim::<2>(1)
            .expand([batch, width])
            .reshape(slot_shape)
            * length as i64;
        Ok(Self {
            counts,
            groups,
            starts: starts + offsets,
            sizes,
            local_phase,
            valid,
            width,
        })
    }

    fn pool(&self, hidden: Tensor<3>) -> Tensor<2> {
        let [batch, length, channels] = hidden.dims();
        let device = hidden.device();
        let flat = mask(hidden, &self.valid).reshape([batch * length, channels]);
        let sum = Tensor::zeros([batch * self.width, channels], &device).select_assign(
            0,
            self.groups.clone(),
            flat.clone(),
            IndexingUpdateOp::Add,
        );
        let sizes = self.sizes.clone().clamp_min(1);
        let ends = self.starts.clone() + sizes.clone() - 1;
        let mean = sum / sizes.float().unsqueeze_dim::<2>(1);
        Tensor::cat(
            vec![
                mean,
                flat.clone().select(0, self.starts.clone()),
                flat.select(0, ends),
            ],
            1,
        )
    }
}

fn segment_prefix(boundaries: Tensor<2, Int>) -> Tensor<2, Int> {
    // CubeCL's cumulative sum scans each prefix independently. Short tiles
    // bound the work at long point lengths without a host readback.
    const TILE: usize = 32;
    let [batch, length] = boundaries.dims();
    if length <= TILE {
        return boundaries.cumsum(1);
    }
    let tiles = length.div_ceil(TILE);
    let padding = tiles * TILE - length;
    let boundaries = if padding == 0 {
        boundaries
    } else {
        let zeros = Tensor::zeros([batch, padding], &boundaries.device());
        Tensor::cat(vec![boundaries, zeros], 1)
    };
    let within = boundaries.reshape([batch, tiles, TILE]).cumsum(2);
    let totals = within.clone().slice_dim(2, TILE - 1..TILE);
    let preceding = totals.clone().cumsum(1) - totals;
    (within + preceding)
        .reshape([batch, tiles * TILE])
        .slice_dim(1, 0..length)
}

impl Partition {
    fn new(points: &[usize], stride: usize, boundaries: &[i64], spacing: Option<usize>) -> Self {
        let mut partition = Self {
            layout: Layout {
                points: points.to_vec(),
                counts: Vec::new(),
                durations: Vec::new(),
            },
            starts: Vec::new(),
            ends: Vec::new(),
            sizes: Vec::new(),
            samples: Vec::new(),
            groups: Vec::new(),
        };
        for (row, &length) in points.iter().enumerate() {
            let offset = row * stride;
            let previous = partition.starts.len();
            let mut start = 0;
            for end in 1..=length {
                let split = end == length
                    || match spacing {
                        Some(spacing) => end % spacing == 0,
                        None => boundaries[offset + end] != 0,
                    };
                if split {
                    let group = partition.starts.len() as i64;
                    partition.starts.push((offset + start) as i64);
                    partition.ends.push((offset + end - 1) as i64);
                    partition.sizes.push((end - start) as f32);
                    partition.layout.durations.push(end - start);
                    partition
                        .samples
                        .extend((offset + start..offset + end).map(|i| i as i64));
                    partition
                        .groups
                        .extend(std::iter::repeat_n(group, end - start));
                    start = end;
                }
            }
            partition
                .layout
                .counts
                .push(partition.starts.len() - previous);
        }
        partition
    }

    fn from_probabilities(
        points: &[usize],
        stride: usize,
        probabilities: &[f32],
        routing: &Routing,
    ) -> Self {
        let mut boundaries = vec![0; probabilities.len()];
        for (length, (scores, boundaries)) in points.iter().copied().zip(
            probabilities
                .chunks_exact(stride)
                .zip(boundaries.chunks_exact_mut(stride)),
        ) {
            // Round the total boundary mass and place cuts at its successive
            // crossings. The first point always starts a segment.
            let mut mass = 0.5_f64;
            for i in 1..length {
                let score = f64::from(scores[i]);
                if routing.target_rate.is_some() {
                    mass += score;
                    if mass >= 1. {
                        boundaries[i] = 1;
                        mass -= 1.;
                    }
                } else {
                    boundaries[i] = i64::from(score >= routing.threshold);
                }
            }
        }
        Self::new(points, stride, &boundaries, None)
    }

    fn pool(&self, features: Tensor<3>) -> Tensor<2> {
        let [batch, length, width] = features.dims();
        let device = features.device();
        let flat = features.reshape([batch * length, width]);
        let index = |values: &[i64]| Tensor::<1, Int>::from_data(values, &device);
        let mean = Tensor::zeros([self.starts.len(), width], &device).select_assign(
            0,
            index(&self.groups),
            flat.clone().select(0, index(&self.samples)),
            IndexingUpdateOp::Add,
        ) / Tensor::<1>::from_data(self.sizes.as_slice(), &device).unsqueeze_dim::<2>(1);
        Tensor::cat(
            vec![
                mean,
                flat.clone().select(0, index(&self.starts)),
                flat.select(0, index(&self.ends)),
            ],
            1,
        )
    }

    fn row_sum(&self, tokens: Tensor<1>) -> Tensor<1> {
        let device = tokens.device();
        let rows: Vec<i64> = self
            .layout
            .counts
            .iter()
            .enumerate()
            .flat_map(|(row, &count)| std::iter::repeat_n(row as i64, count))
            .collect();
        Tensor::zeros([self.layout.counts.len()], &device).select_assign(
            0,
            Tensor::from_data(rows.as_slice(), &device),
            tokens,
            IndexingUpdateOp::Add,
        )
    }
}

struct Record {
    points: usize,
    values: Vec<f32>,
    durations: Vec<usize>,
}

impl Record {
    fn encode(points: usize, values: &[f32], durations: &[usize]) -> Result<Vec<u8>> {
        ensure!(
            values.len().is_multiple_of(CHANNELS),
            "incomplete latent token"
        );
        let count = values.len() / CHANNELS;
        ensure!(
            count > 0 && count <= points && points <= u16::MAX as usize,
            "invalid ink counts"
        );
        Self::validate_durations(durations, count, points)?;
        let mut bytes = Vec::with_capacity(4 + values.len() * 2 + durations.len() * 2);
        bytes.extend((count as u16).to_le_bytes());
        bytes.extend((points as u16).to_le_bytes());
        for &value in values {
            let value = f16::from_f32(value);
            ensure!(value.is_finite(), "nonfinite latent value");
            bytes.extend(value.to_bits().to_le_bytes());
        }
        for &duration in durations {
            bytes.extend((duration as u16).to_le_bytes());
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        ensure!(bytes.len() >= 4, "missing ink record header");
        let count = u16::from_le_bytes([bytes[0], bytes[1]]) as usize;
        let points = u16::from_le_bytes([bytes[2], bytes[3]]) as usize;
        let latent_end = 4 + count * CHANNELS * 2;
        ensure!(
            count > 0
                && count <= points
                && (bytes.len() == latent_end || bytes.len() == latent_end + count * 2),
            "invalid ink record size"
        );
        let values: Vec<_> = bytes[4..latent_end]
            .chunks_exact(2)
            .map(|pair| f16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
            .collect();
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "nonfinite latent value"
        );
        let durations = bytes[latent_end..]
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]) as usize)
            .collect::<Vec<_>>();
        Self::validate_durations(&durations, count, points)?;
        Ok(Self {
            points,
            values,
            durations,
        })
    }

    fn validate_durations(durations: &[usize], count: usize, points: usize) -> Result<()> {
        ensure!(
            durations.is_empty()
                || (durations.len() == count
                    && durations
                        .iter()
                        .all(|&duration| duration > 0 && duration <= points)
                    && durations.iter().sum::<usize>() == points),
            "invalid ink segment durations"
        );
        Ok(())
    }
}

pub struct AdaptiveVae {
    config: ModelConfig,
    routing: Routing,
    input: Linear,
    stem: Vec<Convolution>,
    q: Linear,
    k: Linear,
    boundary_bias: Tensor<1>,
    posterior: Linear,
    memory: Linear,
    cross: Attention,
    local: Convolution,
    output: Linear,
}

impl AdaptiveVae {
    pub fn load(
        weights: &ModelWeights<'_, '_>,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self> {
        let routing = cfg
            .adaptive
            .clone()
            .ok_or_else(|| anyhow::anyhow!("adaptive VAE routing config is missing"))?;
        ensure!(
            cfg.latent as usize == CHANNELS,
            "invalid adaptive VAE latent width"
        );
        routing.validate()?;
        let width = cfg.width as usize;
        let linear = |name, input, output| Linear::load(weights, name, input, output, true, device);
        Ok(Self {
            config: cfg.clone(),
            routing,
            input: linear("input", 3, width)?,
            stem: [1, 2, 4]
                .into_iter()
                .map(|dilation| {
                    Convolution::local(weights, &format!("stem.{dilation}"), width, dilation)
                })
                .collect::<Result<_>>()?,
            q: linear("router.q", width * 2, width)?,
            k: linear("router.k", width * 2, width)?,
            boundary_bias: weights.get(
                "router.boundary_bias",
                [1],
                crate::checkpoint::Init::Zero,
            )?,
            posterior: linear("posterior", width * 3, CHANNELS * 2)?,
            memory: linear("memory", CHANNELS, width)?,
            cross: Attention::load(weights, "cross", width, cfg.heads as usize, false, device)?,
            local: Convolution::local(weights, "local", width, 1)?,
            output: linear("trajectory", width, 3)?,
        })
    }

    fn features(&self, ink: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
        let mut hidden = mask(
            self.input.forward(mask(ink.slice_dim(2, 0..3), valid)),
            valid,
        );
        for layer in &self.stem {
            hidden = mask(
                hidden.clone() + activation::silu(layer.forward(hidden)),
                valid,
            );
        }
        hidden.cast(FloatDType::F32)
    }

    fn logits(&self, hidden: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<2> {
        let [batch, length, width] = hidden.dims();
        let mean = hidden.clone().sum_dim(1)
            / valid
                .clone()
                .float()
                .sum_dim(1)
                .clamp_min(1.)
                .unsqueeze_dim::<3>(2);
        let routed = Tensor::cat(vec![hidden, mean.expand([batch, length, width])], 2);
        let normalize = |x: Tensor<3>| {
            let x = x.cast(FloatDType::F32);
            x.clone() / (x.square().sum_dim(2) + 1e-6).sqrt()
        };
        let q = normalize(self.q.forward(routed.clone()));
        let k = normalize(self.k.forward(routed));
        let previous = Tensor::cat(
            vec![
                Tensor::zeros([batch, 1, width], &k.device()),
                k.slice_dim(1, 0..length.saturating_sub(1).max(1)),
            ],
            1,
        )
        .slice_dim(1, 0..length);
        (q * previous).sum_dim(2).squeeze_dim(2) * -4.
            + self.boundary_bias.clone().unsqueeze_dim::<2>(0)
            - 1.1
    }

    fn decode(&self, packed: Tensor<2>, layout: &Layout) -> Tensor<3> {
        let device = packed.device();
        let batch = layout.points.len();
        let point_width = layout.points.iter().copied().max().unwrap();
        let (token_width, slots) = layout.token_slots();
        let point_valid = prefix_mask(&layout.points, point_width, &device);
        let memory = Tensor::zeros([batch * token_width, CHANNELS], &device)
            .select_assign(
                0,
                Tensor::from_data(slots.as_slice(), &device),
                packed,
                IndexingUpdateOp::Add,
            )
            .reshape([batch, token_width, CHANNELS]);
        let local_layout = self.routing.timed_segments.then(|| {
            let mut indices = vec![0_i64; batch * point_width];
            let mut phases = vec![0_f32; batch * point_width];
            let mut durations = layout.durations.iter().copied();
            for (row, &count) in layout.counts.iter().enumerate() {
                let mut point = row * point_width;
                for (token, duration) in durations.by_ref().take(count).enumerate() {
                    indices[point..point + duration].fill((row * token_width + token) as i64);
                    let scale = 8. / duration.saturating_sub(1).max(1) as f32;
                    for (offset, phase) in phases[point..point + duration].iter_mut().enumerate() {
                        *phase = offset as f32 * scale;
                    }
                    point += duration;
                }
            }
            (
                Tensor::from_data(indices.as_slice(), &device),
                Tensor::<1>::from_data(phases.as_slice(), &device).reshape([batch, point_width]),
            )
        });
        self.decode_slots(
            memory,
            count_tensor(&layout.counts, &device),
            count_tensor(&layout.points, &device),
            &point_valid,
            local_layout,
        )
    }

    fn decode_slots(
        &self,
        memory: Tensor<3>,
        token_counts: Tensor<2>,
        point_counts: Tensor<2>,
        point_valid: &Tensor<2, Bool>,
        local_layout: Option<(Tensor<1, Int>, Tensor<2>)>,
    ) -> Tensor<3> {
        let [batch, token_width, _] = memory.dims();
        let [_, point_width] = point_valid.dims();
        let device = memory.device();
        let width = self.config.width as usize;
        let token_valid = indices(token_width, &device)
            .unsqueeze_dim::<2>(0)
            .lower(token_counts.clone());
        let projected = self.memory.forward(memory).cast(FloatDType::F32);
        let local_memory = local_layout.map(|(groups, phases)| {
            projected
                .clone()
                .reshape([batch * token_width, width])
                .select(0, groups)
                .reshape([batch, point_width, width])
                + position_encoding(phases, width, &device)
        });
        let memory = projected + positions(token_counts, token_width, width, &device);
        let queries = positions(point_counts, point_width, width, &device);
        let attention_mask = AttentionMask::new(token_valid, self.memory.dtype());
        let mut hidden = queries.clone()
            + self
                .cross
                .forward(queries, memory, &attention_mask)
                .cast(FloatDType::F32);
        if let Some(local_memory) = local_memory {
            hidden = hidden + local_memory;
        }
        let hidden = mask(hidden, point_valid);
        let local = activation::silu(self.local.forward(hidden.clone()).cast(FloatDType::F32));
        mask(
            self.output.forward(hidden + local).cast(FloatDType::F32),
            point_valid,
        )
    }

    fn decode_records(&self, records: &[Vec<u8>], device: &Device) -> Result<Tensor<3>> {
        let mut layout = Layout {
            points: Vec::new(),
            counts: Vec::new(),
            durations: Vec::new(),
        };
        let mut values = Vec::new();
        for bytes in records {
            let record = Record::decode(bytes)?;
            ensure!(
                self.routing.timed_segments != record.durations.is_empty(),
                "ink record timing does not match the checkpoint"
            );
            layout.points.push(record.points);
            layout.counts.push(record.values.len() / CHANNELS);
            layout.durations.extend(record.durations);
            values.extend(record.values);
        }
        ensure!(!layout.points.is_empty(), "no ink records");
        let rows = values.len() / CHANNELS;
        let packed = Tensor::from_data(TensorData::new(values, [rows, CHANNELS]), device);
        Ok(self.decode(packed, &layout))
    }

    pub(crate) fn diffusion_channels() -> usize {
        CHANNELS + 1
    }

    /// The last feature is log segment duration, centered at eight points.
    /// Training and generation use the same learned partition representation.
    #[cfg(feature = "training")]
    pub(crate) fn encode_diffusion(&self, ink: Tensor<3>) -> Result<(Tensor<3>, Tensor<2, Bool>)> {
        ensure!(self.routing.timed_segments, "DiT requires timed adaptive tokens");
        let [batch, width, _] = ink.dims();
        let device = ink.device();
        let valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let hidden = self.features(ink, &valid);
        let probabilities = activation::sigmoid(self.logits(hidden.clone(), &valid));
        let lengths = valid.float().sum_dim(1);
        // One readback for shape and routing. Posterior features stay on the device.
        let routing = Tensor::cat(vec![lengths, probabilities], 1).try_into_data_as::<f32>()?;
        let rows = routing.as_slice::<f32>()?.chunks_exact(width + 1);
        let points: Vec<_> = rows.clone().map(|row| row[0] as usize).collect();
        ensure!(points.iter().all(|&n| n > 0), "empty ink in DiT batch");
        let scores: Vec<_> = rows.flat_map(|row| row[1..].iter().copied()).collect();
        let partition = Partition::from_probabilities(&points, width, &scores, &self.routing);
        let mean = self
            .posterior
            .forward(partition.pool(hidden))
            .cast(FloatDType::F32)
            .slice_dim(1, 0..CHANNELS);
        let durations: Vec<_> = partition
            .layout
            .durations
            .iter()
            .map(|&n| (n as f32 / DURATION_REFERENCE).ln())
            .collect();
        let rows = durations.len();
        let durations = Tensor::from_data(TensorData::new(durations, [rows, 1]), &device);
        let packed = Tensor::cat(vec![mean, durations], 1);
        let (length, slots) = partition.layout.token_slots();
        let channels = Self::diffusion_channels();
        let padded = Tensor::zeros([batch * length, channels], &device)
            .select_assign(0, Tensor::from_data(slots.as_slice(), &device), packed, IndexingUpdateOp::Add)
            .reshape([batch, length, channels]);
        Ok((padded, prefix_mask(&partition.layout.counts, length, &device)))
    }

    pub(crate) fn decode_diffusion(&self, latent: Tensor<3>, max_points: usize) -> Result<Tensor<3>> {
        let [batch, count, channels] = latent.dims();
        ensure!(self.routing.timed_segments && batch == 1 && count > 0
            && count <= max_points && channels == Self::diffusion_channels(), "invalid adaptive DiT output shape");
        let raw = latent.clone().select_dim::<2>(2, CHANNELS).try_into_data_as::<f32>()?;
        let mut durations = Vec::with_capacity(count);
        let mut capacity = max_points - count;
        // Reserve one point for every token, then shrink excess proportionally.
        let extras: Vec<_> = raw.as_slice::<f32>()?.iter()
            .map(|&value| if value.is_finite() {
                (DURATION_REFERENCE * value.clamp(-12., (max_points as f32 / DURATION_REFERENCE).ln()).exp())
                    .round().max(1.) as usize - 1
            } else { 0 }).collect();
        let mut remaining: usize = extras.iter().sum();
        for extra in extras {
            let used = if remaining > capacity { extra * capacity / remaining } else { extra };
            durations.push(1 + used);
            capacity -= used;
            remaining -= extra;
        }
        let points = durations.iter().sum();
        let packed = latent.slice_dim(2, 0..CHANNELS).reshape([count, CHANNELS]);
        Ok(self.decode(packed, &Layout { points: vec![points], counts: vec![count], durations }))
    }

    fn records(&self, mean: Tensor<2>, layout: &Layout) -> Result<Vec<Vec<u8>>> {
        let data = mean.try_into_data_as::<f32>()?;
        let mut remaining = data.as_slice::<f32>()?;
        let mut durations = layout.durations.as_slice();
        let mut records = Vec::with_capacity(layout.points.len());
        for (&points, &count) in layout.points.iter().zip(&layout.counts) {
            let (row, rest) = remaining.split_at(count * CHANNELS);
            let lengths = if self.routing.timed_segments {
                let (lengths, rest) = durations.split_at(count);
                durations = rest;
                lengths
            } else {
                &[]
            };
            records.push(Record::encode(points, row, lengths)?);
            remaining = rest;
        }
        Ok(records)
    }

    fn cost(
        &self,
        partition: &Partition,
        hidden: Tensor<3>,
        ink: &Tensor<3>,
        train: bool,
        step: usize,
    ) -> Result<Reconstruction> {
        let mut posterior = self
            .posterior
            .forward(partition.pool(hidden))
            .cast(FloatDType::F32)
            .chunk(2, 1)
            .into_iter();
        let mean = posterior.next().unwrap();
        let logvar = posterior.next().unwrap().clamp(-10., 4.);
        let device = mean.device();
        let kl = (mean.clone().square() + logvar.clone().exp() - logvar.clone() - 1.)
            .mean_dim(1)
            .squeeze_dim::<1>(1)
            * 0.5;
        let kl = partition.row_sum(kl) / RATE_REFERENCE;
        let output = if train {
            let noise = Tensor::random(mean.dims(), Distribution::Normal(0., 1.), &device);
            let sampled = mean + noise * (logvar * 0.5).exp();
            let rounded = sampled.clone().cast(FloatDType::F16).cast(FloatDType::F32);
            let packed = sampled.clone() + (rounded - sampled).detach();
            self.decode(packed, &partition.layout)
        } else {
            self.decode_records(&self.records(mean, &partition.layout)?, &device)?
        };
        let [_, points, _] = output.dims();
        let valid = prefix_mask(&partition.layout.points, points, &device);
        Ok(self.reconstruction(output, ink, valid, kl, step))
    }

    fn device_cost(
        &self,
        partition: &DevicePartition,
        hidden: Tensor<3>,
        ink: &Tensor<3>,
        lengths: Tensor<2>,
        step: usize,
    ) -> Reconstruction {
        let [batch, _, _] = hidden.dims();
        let device = hidden.device();
        let mut posterior = self
            .posterior
            .forward(partition.pool(hidden))
            .cast(FloatDType::F32)
            .chunk(2, 1)
            .into_iter();
        let mean = posterior.next().unwrap();
        let logvar = posterior.next().unwrap().clamp(-10., 4.);
        let active = partition
            .sizes
            .clone()
            .greater_elem(0)
            .float()
            .reshape([batch, partition.width]);
        let kl = ((mean.clone().square() + logvar.clone().exp() - logvar.clone() - 1.)
            .mean_dim(1)
            .reshape([batch, partition.width])
            * active)
            .sum_dim(1)
            .squeeze_dim(1)
            * (0.5 / RATE_REFERENCE);
        let noise = Tensor::random(mean.dims(), Distribution::Normal(0., 1.), &device);
        let sampled = mean + noise * (logvar * 0.5).exp();
        let rounded = sampled.clone().cast(FloatDType::F16).cast(FloatDType::F32);
        let tokens = (sampled.clone() + (rounded - sampled).detach()).reshape([
            batch,
            partition.width,
            CHANNELS,
        ]);
        let output = self.decode_slots(
            tokens,
            partition.counts.clone().float(),
            lengths,
            &partition.valid,
            self.routing
                .timed_segments
                .then(|| (partition.groups.clone(), partition.local_phase.clone())),
        );
        self.reconstruction(output, ink, partition.valid.clone(), kl, step)
    }

    fn reconstruction(
        &self,
        output: Tensor<3>,
        ink: &Tensor<3>,
        valid: Tensor<2, Bool>,
        kl: Tensor<1>,
        step: usize,
    ) -> Reconstruction {
        let [_, points, _] = output.dims();
        let device = output.device();
        let ink = mask(ink.clone().slice_dim(1, 0..points), &valid);
        let truth = ink.clone().slice_dim(2, 0..2);
        let xy = output.clone().slice_dim(2, 0..2);
        let delta = xy - truth;
        let coord = average(
            smooth(delta.clone(), self.config.coord_beta)
                .mean_dim(2)
                .squeeze_dim(2),
            &valid,
        );
        let starts = ink.select_dim::<2>(2, 2);
        let tangent = if points > 1 {
            let same = valid
                .clone()
                .slice_dim(1, 1..points)
                .bool_and(starts.clone().slice_dim(1, 1..points).equal_elem(0.));
            let delta = delta.clone().slice_dim(1, 1..points) - delta.slice_dim(1, 0..points - 1);
            average(
                smooth(delta, self.config.tangent_beta)
                    .mean_dim(2)
                    .squeeze_dim(2),
                &same,
            )
        } else {
            Tensor::zeros(coord.dims(), &device)
        };
        let logits = output.select_dim::<2>(2, 2);
        // The first point always starts a stroke. Count only subsequent lifts.
        let internal = valid.clone().bool_and(
            indices(points, &device)
                .unsqueeze_dim::<2>(0)
                .greater_elem(0.)
                .expand(valid.dims()),
        );
        let predicted = logits
            .clone()
            .greater_equal_elem(0.)
            .bool_and(internal.clone())
            .float();
        let actual = starts.clone() * internal.float();
        let predicted_count = predicted.clone().sum_dim(1).squeeze_dim::<1>(1);
        let actual_count = actual.clone().sum_dim(1).squeeze_dim::<1>(1);
        let overlap = (predicted * actual).sum_dim(1).squeeze_dim::<1>(1);
        let denominator = predicted_count.clone() + actual_count.clone();
        let pen_f1 =
            (overlap * 2. + denominator.clone().equal_elem(0.).float()) / denominator.clamp_min(1.);
        let pen_count_error = (predicted_count - actual_count).abs();
        let pen = average(
            (logits.clone().clamp_min(0.) - logits.clone() * starts.clone()
                + logits.abs().neg().exp().log1p())
                * (starts * (self.config.pen_positive_weight - 1.) + 1.),
            &valid,
        );
        let kl_scale = (step + 1) as f64 / self.config.kl_warmup.max(1) as f64;
        let distortion = coord.clone()
            + tangent.clone() * self.config.tangent_weight
            + pen.clone() * self.config.pen_weight;
        let cost = distortion.clone() + kl.clone() * self.config.kl_weight * kl_scale.min(1.);
        Reconstruction {
            cost,
            distortion,
            coord,
            tangent,
            pen,
            kl,
            pen_f1,
            pen_count_error,
        }
    }

    pub fn loss(&self, ink: Tensor<3>, train: bool, step: usize) -> Result<Loss> {
        Ok(self.reconstruct(ink, train, step, false)?.0)
    }

    pub fn loss_with_device_packing(&self, ink: Tensor<3>, step: usize) -> Result<Loss> {
        Ok(self.reconstruct(ink, true, step, true)?.0)
    }

    pub fn evaluate(&self, ink: Tensor<3>, step: usize) -> Result<(Loss, Vec<usize>)> {
        self.reconstruct(ink, false, step, false)
    }

    fn reconstruct(
        &self,
        ink: Tensor<3>,
        train: bool,
        step: usize,
        device_packing: bool,
    ) -> Result<(Loss, Vec<usize>)> {
        let [batch, length, _] = ink.dims();
        let device = ink.device();
        let valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let hidden = self.features(ink.clone(), &valid);
        let logits = self.logits(hidden.clone(), &valid);
        let probabilities = activation::sigmoid(logits.clone());
        let warmup = train && step < self.routing.warmup_steps;
        let learn = train && !warmup;
        let decide = || {
            let random = Tensor::random([batch, length], Distribution::Uniform(0., 1.), &device);
            probabilities.clone().greater(random).int()
        };
        let first = learn.then(decide);
        let second = learn.then(decide);
        let lengths = valid.clone().float().sum_dim(1);
        let mean_points = lengths.clone().mean();
        let (reconstruction, token_mean, counts) = if device_packing {
            let (boundaries, hidden, ink, valid, lengths) =
                if let (Some(first), Some(second)) = (&first, &second) {
                    (
                        Tensor::cat(vec![first.clone(), second.clone()], 0).not_equal_elem(0),
                        Tensor::cat(vec![hidden.clone(), hidden], 0),
                        Tensor::cat(vec![ink.clone(), ink], 0),
                        Tensor::cat(vec![valid.clone(), valid.clone()], 0),
                        Tensor::cat(vec![lengths.clone(), lengths], 0),
                    )
                } else {
                    let spacing =
                        Tensor::<2>::random([batch, 1], Distribution::Uniform(0., 3.), &device)
                            .slice_dim(0, 0..1)
                            .int()
                            * 2
                            + 4;
                    let points =
                        Tensor::<1, Int>::arange(0..length as i64, &device).unsqueeze_dim::<2>(0);
                    (
                        points
                            .remainder(spacing)
                            .equal_elem(0)
                            .expand([batch, length]),
                        hidden,
                        ink,
                        valid.clone(),
                        lengths,
                    )
                };
            let partition = DevicePartition::new(boundaries, valid)?;
            let token_mean = partition.counts.clone().float().mean();
            (
                self.device_cost(&partition, hidden, &ink, lengths, step),
                token_mean,
                Vec::new(),
            )
        } else {
            let mut payloads = vec![lengths];
            if warmup {
                payloads.push(Tensor::<2>::random(
                    [batch, 1],
                    Distribution::Uniform(0., 3.),
                    &device,
                ));
            } else if let (Some(first), Some(second)) = (&first, &second) {
                payloads.extend([first.clone().float(), second.clone().float()]);
            } else {
                payloads.push(probabilities.clone());
            }
            // Read routing decisions once. Features and gradients stay on the device.
            let readback = Tensor::cat(payloads, 1).try_into_data_as::<f32>()?;
            let payload = readback.as_slice::<f32>()?;
            let rows: Vec<_> = payload.chunks_exact(payload.len() / batch).collect();
            let points: Vec<_> = rows.iter().map(|row| row[0] as usize).collect();
            ensure!(
                points
                    .iter()
                    .all(|&points| points > 0 && points <= u16::MAX as usize),
                "invalid point count"
            );
            let partition = if warmup {
                // Pretrain the decoder on a range of compact latent sequences.
                Partition::new(&points, length, &[], Some([4, 6, 8][rows[0][1] as usize]))
            } else if learn {
                // Group each draw into its own batch half. The encoder is shared,
                // and the posterior and decoder process both draws in one pass.
                let decisions: Vec<_> = [1, 1 + length]
                    .into_iter()
                    .flat_map(|offset| {
                        rows.iter().flat_map(move |row| {
                            row[offset..offset + length]
                                .iter()
                                .map(|&value| value as i64)
                        })
                    })
                    .collect();
                Partition::new(&points.repeat(2), length, &decisions, None)
            } else {
                let scores: Vec<_> = rows
                    .iter()
                    .flat_map(|row| row[1..].iter().copied())
                    .collect();
                Partition::from_probabilities(&points, length, &scores, &self.routing)
            };
            let (hidden, ink) = if learn {
                (
                    Tensor::cat(vec![hidden.clone(), hidden], 0),
                    Tensor::cat(vec![ink.clone(), ink], 0),
                )
            } else {
                (hidden, ink)
            };
            let reconstruction = self.cost(&partition, hidden, &ink, train, step)?;
            let tokens = partition.layout.counts.iter().sum::<usize>() as f64
                / partition.layout.counts.len() as f64;
            (
                reconstruction,
                Tensor::full([1], tokens, &device),
                partition.layout.counts[..batch].to_vec(),
            )
        };
        let point_index = indices(length, &device).unsqueeze_dim::<2>(0);
        let internal = valid
            .bool_and(point_index.greater_elem(0.).expand([batch, length]))
            .float();
        let mut total = reconstruction.cost.mean();
        let rate = (probabilities.clone() * internal.clone()).sum_dim(1).mean() + 1.;
        if warmup && let Some(target) = self.routing.target_rate {
            // Start policy training near the decoder's warm-up rates.
            total = total
                + (rate.clone() / mean_points.clone()
                    - (mean_points.clone().recip()).clamp_min(target))
                .square();
        }
        if let (Some(first), Some(second)) = (first, second) {
            let policy = paired_policy(
                &logits,
                &internal,
                first,
                second,
                &reconstruction.distortion.clone().slice_dim(0, 0..batch),
                &reconstruction.distortion.slice_dim(0, batch..batch * 2),
            );
            let p = probabilities.clamp(1e-6, 1. - 1e-6);
            let q = p.clone().neg() + 1.;
            let negative_entropy = (p.clone() * p.log() + q.clone() * q.log()) * internal;
            let exploration =
                0.01 * (1. - (step - self.routing.warmup_steps) as f64 / 1000.).max(0.);
            total = total
                + (policy.clone() - policy.detach())
                + rate_penalty(rate.clone(), mean_points.clone(), &self.routing)
                + negative_entropy.sum_dim(1).mean() * (exploration / RATE_REFERENCE);
        }
        let first_mean = |metric: Tensor<1>| metric.slice_dim(0, 0..batch).mean();
        let bytes_per_token = CHANNELS * 2 + usize::from(self.routing.timed_segments) * 2;
        let loss = Loss {
            total,
            metrics: vec![
                ("coord", first_mean(reconstruction.coord)),
                ("tangent", first_mean(reconstruction.tangent)),
                ("pen", first_mean(reconstruction.pen)),
                ("kl", first_mean(reconstruction.kl)),
                ("pen_f1", first_mean(reconstruction.pen_f1)),
                ("pen_count_mae", first_mean(reconstruction.pen_count_error)),
                ("points", mean_points),
                ("latent_tokens", token_mean.clone()),
                ("expected_tokens", rate),
                ("payload_bytes", token_mean * bytes_per_token as f64 + 4.),
            ],
        };
        Ok((loss, counts))
    }
}

fn rate_penalty(tokens: Tensor<1>, points: Tensor<1>, routing: &Routing) -> Tensor<1> {
    let Some(target) = routing.target_rate else {
        return tokens * (routing.rate_weight / RATE_REFERENCE);
    };
    // The budget applies to the batch total. Expressions can trade capacity.
    // One mandatory token per row still applies when all expressions are short.
    let rate = tokens / points.clone();
    let excess = (rate.clone() - points.recip().clamp_min(target)).clamp_min(0.);
    rate * routing.rate_weight + excess.square() * RATE_OVERSHOOT_WEIGHT
}

struct Reconstruction {
    cost: Tensor<1>,
    distortion: Tensor<1>,
    coord: Tensor<1>,
    tangent: Tensor<1>,
    pen: Tensor<1>,
    kl: Tensor<1>,
    pen_f1: Tensor<1>,
    pen_count_error: Tensor<1>,
}

fn paired_policy(
    logits: &Tensor<2>,
    internal: &Tensor<2>,
    first: Tensor<2, Int>,
    second: Tensor<2, Int>,
    first_cost: &Tensor<1>,
    second_cost: &Tensor<1>,
) -> Tensor<1> {
    // The Bernoulli log normalizer cancels when taking the difference.
    let log_ratio = (logits.clone() * (first - second).float() * internal.clone())
        .sum_dim(1)
        .squeeze_dim::<1>(1);
    ((first_cost.clone() - second_cost.clone()).detach() * log_ratio).mean() * 0.5
}

fn prefix_mask(counts: &[usize], width: usize, device: &Device) -> Tensor<2, Bool> {
    let counts: Vec<_> = counts.iter().map(|&n| n as f32).collect();
    indices(width, device)
        .unsqueeze_dim::<2>(0)
        .lower(Tensor::<1>::from_data(counts.as_slice(), device).unsqueeze_dim::<2>(1))
}

fn count_tensor(counts: &[usize], device: &Device) -> Tensor<2> {
    let counts: Vec<_> = counts.iter().map(|&count| count as f32).collect();
    Tensor::<1>::from_data(counts.as_slice(), device).unsqueeze_dim::<2>(1)
}

fn positions(counts: Tensor<2>, length: usize, width: usize, device: &Device) -> Tensor<3> {
    let scale = Tensor::full([1, 1], 32., device) / (counts - 1.).clamp_min(1.);
    let points = scale * indices(length, device).unsqueeze_dim::<2>(0);
    position_encoding(points, width, device)
}

fn position_encoding(points: Tensor<2>, width: usize, device: &Device) -> Tensor<3> {
    let phase = points.unsqueeze_dim::<3>(2)
        * frequencies(width / 2, width / 2, device).reshape([1, 1, width / 2]);
    Tensor::cat(vec![phase.clone().sin(), phase.cos()], 2)
}

fn mask(x: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
    let shape = x.dims();
    x.mask_fill(
        valid.clone().bool_not().unsqueeze_dim::<3>(2).expand(shape),
        0.,
    )
}

fn average(values: Tensor<2>, valid: &Tensor<2, Bool>) -> Tensor<1> {
    let valid = valid.clone().float();
    ((values * valid.clone()).sum_dim(1) / valid.sum_dim(1).clamp_min(1.)).squeeze_dim(1)
}

fn smooth(delta: Tensor<3>, beta: f64) -> Tensor<3> {
    let beta = beta.max(1e-6);
    let delta = delta.abs();
    let bounded = delta.clone().clamp_max(beta);
    bounded.clone().square() / (2. * beta) + delta - bounded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::Parameters;

    fn config() -> ModelConfig {
        ModelConfig {
            width: 32,
            latent: CHANNELS as i64,
            heads: 4,
            layers: 3,
            adaptive: Some(Routing {
                warmup_steps: 1,
                rate_weight: 0.,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
        tensor.into_data().try_to_vec::<f32>().unwrap()
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (a, b) in actual.iter().zip(expected) {
            assert!((a - b).abs() < 2e-5, "{a} != {b}");
        }
    }

    #[test]
    fn partitions_pack_only_real_tokens_in_order() {
        let device = Device::flex();
        let partition = Partition::new(&[3, 3], 4, &[1, 0, 1, 1, 1, 0, 0, 1], None);
        assert_eq!(partition.layout.counts, [2, 1]);
        let features =
            Tensor::<1>::from_data([1., 3., 8., 99., 4., 6., 2., 88.], &device).reshape([2, 4, 1]);
        let packed = partition.pool(features);
        assert_eq!(packed.dims(), [3, 3]);
        assert_eq!(values(packed), [2., 1., 3., 8., 8., 8., 4., 4., 2.]);
        let sums = partition.row_sum(Tensor::from_data([1., 2., 3.], &device));
        assert_eq!(values(sums), [3., 3.]);
    }

    #[test]
    fn device_partition_matches_packed_pool_and_decoder() -> Result<()> {
        let device = Device::flex();
        let partition = Partition::new(&[5, 3], 6, &[1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1], None);
        let valid = prefix_mask(&[5, 3], 6, &device);
        let boundaries =
            Tensor::<2, Int>::from_data([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]], &device);
        let routing = DevicePartition::new(boundaries.not_equal_elem(0), valid.clone())?;
        let (width, slots) = partition.layout.token_slots();
        assert_eq!(width, routing.width);
        assert_eq!(values(routing.counts.clone().float()), [3., 1.]);
        let slot = Tensor::<1, Int>::from_data(slots.as_slice(), &device);
        let features = Tensor::from_data(
            [
                [[1.], [2.], [3.], [4.], [5.], [999.]],
                [[8.], [7.], [6.], [999.], [999.], [999.]],
            ],
            &device,
        );
        assert_close(
            &values(routing.pool(features.clone()).select(0, slot.clone())),
            &values(partition.pool(features)),
        );
        let weights = Parameters::new(None, "model", &device);
        let model = AdaptiveVae::load(
            &ModelWeights::new(&weights, false, false),
            &config(),
            &device,
        )?;
        let tokens = Tensor::<2>::random([6, CHANNELS], Distribution::Uniform(-1., 1.), &device);
        let packed = model.decode(tokens.clone().select(0, slot), &partition.layout);
        let dense = model.decode_slots(
            tokens.reshape([2, width, CHANNELS]),
            routing.counts.float(),
            count_tensor(&[5, 3], &device),
            &valid,
            Some((routing.groups, routing.local_phase)),
        );
        assert_close(&values(dense.slice_dim(1, 0..5)), &values(packed));
        Ok(())
    }

    #[test]
    fn device_prefix_matches_reference_across_tiles() {
        let device = Device::flex();
        let input: Vec<i32> = (0..134).map(|point| i32::from(point % 5 == 0)).collect();
        let expected: Vec<f32> = input
            .chunks_exact(67)
            .flat_map(|row| {
                row.iter().scan(0, |sum, &value| {
                    *sum += value;
                    Some(*sum as f32)
                })
            })
            .collect();
        let tensor = Tensor::from_data(TensorData::new(input, [2, 67]), &device);
        assert_eq!(values(segment_prefix(tensor).float()), expected);
    }

    #[test]
    fn record_checks_counts_size_and_finiteness() -> Result<()> {
        let values = vec![0.5; CHANNELS * 3];
        let bytes = Record::encode(11, &values, &[])?;
        assert_eq!(&bytes[..4], &[3, 0, 11, 0]);
        assert_eq!(bytes.len(), 4 + 3 * 384);
        let decoded = Record::decode(&bytes)?;
        assert_eq!(decoded.points, 11);
        assert_eq!(decoded.values, values);
        assert!(Record::decode(&bytes[..bytes.len() - 1]).is_err());
        assert!(Record::encode(2, &values, &[]).is_err());
        assert!(Record::encode(3, &[f32::INFINITY; CHANNELS], &[]).is_err());
        let mut invalid = bytes;
        invalid[4..6].copy_from_slice(&0x7c00_u16.to_le_bytes());
        assert!(Record::decode(&invalid).is_err());
        let mut timed = Record::encode(11, &values, &[3, 5, 3])?;
        assert_eq!(timed.len(), 4 + 3 * 386);
        assert_eq!(Record::decode(&timed)?.durations, [3, 5, 3]);
        assert!(Record::encode(11, &values, &[0, 8, 3]).is_err());
        *timed.last_mut().unwrap() = 1;
        assert!(Record::decode(&timed).is_err());
        Ok(())
    }

    #[test]
    fn masked_encoder_and_record_only_decoder_are_batch_independent() -> Result<()> {
        let device = Device::flex();
        let weights = Parameters::new(None, "model", &device);
        let model = AdaptiveVae::load(
            &ModelWeights::new(&weights, false, false),
            &config(),
            &device,
        )?;
        let short = [0.25, 0.5, 1., 1., 0.5, 1., 0., 1.];
        let wider = [short.as_slice(), &[999., -999., 1., 0.]].concat();
        let other = [0., 1., 1., 1., 0., 0., 0., 1., 1., -1., 1., 1.];
        let encode = |data: &[f32], batch, width, lengths: &[usize]| -> Result<Vec<Vec<u8>>> {
            let data = Tensor::<1>::from_data(data, &device).reshape([batch, width, 4]);
            let valid = data.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
            let hidden = model.features(data, &valid);
            let decisions = activation::sigmoid(model.logits(hidden.clone(), &valid))
                .try_into_data_as::<f32>()?;
            let partition = Partition::from_probabilities(
                lengths,
                width,
                decisions.as_slice()?,
                &model.routing,
            );
            let mean = model
                .posterior
                .forward(partition.pool(hidden))
                .slice_dim(1, 0..CHANNELS);
            model.records(mean, &partition.layout)
        };
        let compare_records = |left: &[u8], right: &[u8]| -> Result<()> {
            let left = Record::decode(left)?;
            let right = Record::decode(right)?;
            assert_eq!(left.points, right.points);
            assert_eq!(left.durations, right.durations);
            assert_eq!(left.values.len(), right.values.len());
            for (&a, &b) in left.values.iter().zip(&right.values) {
                // Different batch shapes can round the same value to neighboring f16s.
                let tolerance = 2e-5 + 0.001 * a.abs().max(b.abs());
                assert!((a - b).abs() <= tolerance, "{a} != {b}");
            }
            Ok(())
        };
        let alone = encode(&short[..4], 1, 1, &[1])?;
        let padded = encode(&wider, 1, 3, &[2])?;
        let mut batched = encode(&[wider.as_slice(), &other].concat(), 2, 3, &[2, 3])?;
        compare_records(&padded[0], &batched[0])?;
        assert_eq!(alone[0].len(), 4 + 386);
        let unpadded = encode(&short[..8], 1, 2, &[2])?;
        compare_records(&unpadded[0], &padded[0])?;
        batched[0].clone_from(&unpadded[0]);
        let single = values(model.decode_records(&unpadded, &device)?);
        let mixed = values(model.decode_records(&batched, &device)?);
        assert_close(&single, &mixed[..6]);
        let swapped = [batched[1].clone(), batched[0].clone()];
        let swapped = values(model.decode_records(&swapped, &device)?);
        assert_close(&single, &swapped[9..15]);
        Ok(())
    }

    #[test]
    fn budget_routing_uses_learned_mass_and_ignores_padding() {
        let scores = [1., 0.05, 0.1, 0.2, 0.1, 1., 1., 0.05, 0.55, 0.2, 0.9, 1.];
        let routing = Routing::default();
        let partition = Partition::from_probabilities(&[5, 5], 6, &scores, &routing);
        assert_eq!(partition.layout.counts, [1, 3]);
        assert_eq!(partition.starts, [0, 6, 8, 10]);
        assert_eq!(partition.ends, [4, 7, 9, 10]);
    }

    #[cfg(feature = "training")]
    #[test]
    fn diffusion_tokens_round_trip_with_learned_durations() -> Result<()> {
        let device = Device::flex();
        let weights = Parameters::new(None, "model", &device);
        let model = AdaptiveVae::load(
            &ModelWeights::new(&weights, false, false),
            &config(),
            &device,
        )?;
        let ink = Tensor::from_data(
            [[[0., 0., 1., 1.], [0.4, 1., 0., 1.], [0.8, 0., 1., 1.], [0., 0., 0., 0.]]],
            &device,
        );
        let (latent, valid) = model.encode_diffusion(ink.clone())?;
        let tokens = valid.int().sum().try_into_scalar::<i64>()? as usize;
        assert_eq!(latent.dims(), [1, tokens, AdaptiveVae::diffusion_channels()]);

        let point_valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let hidden = model.features(ink, &point_valid);
        let scores = activation::sigmoid(model.logits(hidden.clone(), &point_valid))
            .try_into_data_as::<f32>()?;
        let partition = Partition::from_probabilities(&[3], 4, scores.as_slice()?, &model.routing);
        let mean = model.posterior.forward(partition.pool(hidden)).slice_dim(1, 0..CHANNELS);
        let expected = model.decode(mean, &partition.layout);
        let decoded = model.decode_diffusion(latent.clone(), 32)?;
        assert_eq!(decoded.dims(), [1, 3, 3]);
        assert_close(&values(decoded), &values(expected));

        let excessive = Tensor::cat(
            vec![latent.slice_dim(2, 0..CHANNELS), Tensor::full([1, tokens, 1], 100., &device)],
            2,
        );
        assert_eq!(model.decode_diffusion(excessive, 5)?.dims(), [1, 5, 3]);
        Ok(())
    }

    #[test]
    fn batching_two_segmentations_preserves_each_reconstruction_cost() -> Result<()> {
        let device = Device::flex();
        let weights = Parameters::new(None, "model", &device);
        let model = AdaptiveVae::load(
            &ModelWeights::new(&weights, false, false),
            &config(),
            &device,
        )?;
        let ink = Tensor::from_data(
            [[[0., 0., 1., 1.], [0.1, 0.5, 0., 1.], [0.3, 0.4, 1., 1.]]],
            &device,
        );
        let valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let hidden = model.features(ink.clone(), &valid);
        let first = Partition::new(&[3], 3, &[1, 0, 0], None);
        let second = Partition::new(&[3], 3, &[1, 1, 0], None);
        let paired = Partition::new(&[3, 3], 3, &[1, 0, 0, 1, 1, 0], None);
        let first = model.cost(&first, hidden.clone(), &ink, false, 1)?;
        let second = model.cost(&second, hidden.clone(), &ink, false, 1)?;
        let combined = model.cost(
            &paired,
            Tensor::cat(vec![hidden.clone(), hidden], 0),
            &Tensor::cat(vec![ink.clone(), ink], 0),
            false,
            1,
        )?;
        assert_close(
            &values(combined.distortion),
            &values(Tensor::cat(vec![first.distortion, second.distortion], 0)),
        );
        Ok(())
    }

    #[test]
    fn rate_budget_pushes_back_on_an_every_point_policy() {
        let device = Device::flex().autodiff();
        let routing = Routing::default();
        let one_budget = |point_rates: [f32; 2]| {
            rate_penalty(
                Tensor::<1>::from_data(point_rates, &device).mean() * 100.,
                Tensor::full([1], 100., &device),
                &routing,
            )
        };
        assert_close(
            &values(one_budget([0.16, 0.16])),
            &values(one_budget([0.08, 0.24])),
        );

        let rates = Tensor::from_data([0.16, 0.98], &device).require_grad();
        let penalty = rate_penalty(
            rates.clone() * 100.,
            Tensor::full([1], 100., &device),
            &routing,
        )
        .sum();
        let gradient = values(rates.grad(&penalty.backward()).unwrap());
        assert!(gradient[0] > 0.);
        assert!(gradient[1] > 50. * gradient[0]);
    }

    #[test]
    fn original_checkpoint_keeps_threshold_routing() -> Result<()> {
        let routing: Routing =
            serde_json::from_str(r#"{"warmup_steps":1000,"rate_weight":0.03,"threshold":0.5}"#)?;
        assert_eq!(routing.target_rate, None);
        let scores = [0., 0.49, 0.51, 0.1];
        let old = Partition::from_probabilities(&[4], 4, &scores, &routing);
        assert_eq!(old.starts, [0, 2]);
        Ok(())
    }

    #[test]
    fn paired_estimator_matches_enumerated_bernoulli_gradient() {
        let device = Device::flex().autodiff();
        let logits = Tensor::<2>::zeros([1, 2], &device).require_grad();
        let mask = Tensor::<2>::from_data([[0., 1.]], &device);
        let mut expectation = Tensor::<1>::zeros([1], &device);
        for a in 0..=1_i64 {
            for b in 0..=1_i64 {
                let decision = |value| Tensor::<2, Int>::from_data([[1, value]], &device);
                let cost = |value| Tensor::from_data([2. * (1. - value as f32)], &device);
                expectation = expectation
                    + paired_policy(&logits, &mask, decision(a), decision(b), &cost(a), &cost(b))
                        * 0.25;
            }
        }
        let grads = expectation.backward();
        let gradient = logits
            .grad(&grads)
            .unwrap()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(gradient, [0., -0.5]);
    }

    #[test]
    fn encoder_router_posterior_and_decoder_receive_joint_gradients() -> Result<()> {
        joint_gradients(false)?;
        joint_gradients(true)
    }

    fn joint_gradients(device_packing: bool) -> Result<()> {
        let device = Device::flex().autodiff();
        let weights = Parameters::new(None, "model", &device);
        let compute = ModelWeights::new(&weights, true, false);
        let mut cfg = config();
        cfg.adaptive.as_mut().unwrap().rate_weight = 0.03;
        let model = AdaptiveVae::load(&compute, &cfg, &device)?;
        let ink = Tensor::from_data(
            [[
                [0., 0., 1., 1.],
                [0.1, 0.5, 0., 1.],
                [0.3, 0.4, 1., 1.],
                [0.6, 0.3, 0., 1.],
            ]],
            &device,
        );
        let loss = if device_packing {
            model.loss_with_device_packing(ink, 1)?
        } else {
            model.loss(ink, true, 1)?
        };
        compute.accumulate(loss.total.backward());
        let grads = compute.finish();
        for name in [
            "input.weight",
            "stem.1.weight",
            "router.q.weight",
            "router.k.weight",
            "router.boundary_bias",
            "posterior.weight",
            "memory.weight",
            "trajectory.weight",
        ] {
            let grad = values(
                grads
                    .get(name)
                    .unwrap_or_else(|| panic!("missing gradient for {name}"))
                    .clone(),
            );
            assert!(
                grad.iter().all(|g| g.is_finite()),
                "{name} has nonfinite gradients"
            );
            assert!(grad.iter().any(|&g| g != 0.), "{name} has zero gradients");
        }
        Ok(())
    }
}
