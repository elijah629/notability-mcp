use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::{Float, kind::Autodiff},
};
use burn_backend::{Backend, cubecl::dtype_to_elem_type};
use burn_cubecl::{Cube, CubeBackend, cubecl::std::tensor::copy_into, tensor::CubeTensor};
use burn_dispatch::{Dispatch, DispatchGraph};

use crate::{
    cache::Prefetch,
    checkpoint::{ModelWeights, Parameters},
    model::{
        Loss, ModelConfig,
        dit::{Inputs, MathDit, Tables},
    },
    run_log::RunLog,
};

pub type Gradients = BTreeMap<String, Tensor<1>>;

trait GraphKind: Autodiff {
    fn resolve<const D: usize>(tensor: Tensor<D, Self>) -> Result<CubeTensor>;
}

macro_rules! graph_kind {
    ($kind:ty, $resolve:ident) => {
        impl GraphKind for $kind {
            fn resolve<const D: usize>(tensor: Tensor<D, Self>) -> Result<CubeTensor> {
                let tensor = tensor
                    .without_autodiff()
                    .try_into_primitive::<Cube>()
                    .map_err(|error| anyhow::anyhow!("{error:?}"))?;
                Ok(tensor.client.clone().$resolve::<CubeBackend>(tensor))
            }
        }
    };
}

graph_kind!(Float, resolve_tensor_float);
graph_kind!(Int, resolve_tensor_int);
graph_kind!(Bool, resolve_tensor_bool);

fn overwrite(destination: &CubeTensor, source: CubeTensor) -> Result<()> {
    ensure!(
        destination.device == source.device
            && destination.dtype == source.dtype
            && destination.meta.shape() == source.meta.shape()
            && !destination.meta.tiling.is_tiled()
            && !source.meta.tiling.is_tiled(),
        "incompatible HIP graph buffer refresh"
    );
    copy_into(
        &destination.client,
        source.binding(),
        destination.clone().binding(),
        dtype_to_elem_type(destination.dtype),
    );
    Ok(())
}

pub struct FixedWeights(BTreeMap<String, CubeTensor>);

impl FixedWeights {
    fn new(weights: &Parameters<'_>) -> Result<Self> {
        Ok(Self(
            weights
                .values
                .borrow()
                .iter()
                .map(|(name, weight)| Ok((name.clone(), Float::resolve(weight.value.clone())?)))
                .collect::<Result<_>>()?,
        ))
    }

    pub fn update(&self, name: &str, source: Tensor<1>) -> Result<()> {
        let destination = self.0.get(name).context("missing fixed HIP weight")?;
        overwrite(destination, Float::resolve(source)?)
    }
}

fn snapshot<const D: usize, K: GraphKind>(source: &Tensor<D, K>) -> Result<Tensor<D, K>> {
    let destination = source.empty_like().without_autodiff();
    overwrite(
        &K::resolve(destination.clone())?,
        K::resolve(source.clone())?,
    )?;
    Ok(destination)
}

fn overwrite_input<const D: usize, K: GraphKind>(
    destination: &Tensor<D, K>,
    source: &Tensor<D, K>,
) -> Result<()> {
    overwrite(
        &K::resolve(destination.clone())?,
        K::resolve(source.clone())?,
    )
}

macro_rules! input_fields {
    ($op:ident) => {
        $op!(
            clean,
            valid,
            tree,
            counts,
            point_counts,
            condition_drop,
            time,
            noise
        )
    };
}

fn snapshot_inputs(inputs: &Inputs) -> Result<Inputs> {
    macro_rules! save {
        ($($field:ident),*) => { Ok(Inputs {
            $($field: snapshot(&inputs.$field)?,)*
        }) };
    }
    input_fields!(save)
}

fn refresh_inputs(destination: &Inputs, source: &Inputs) -> Result<()> {
    macro_rules! refresh {
        ($($field:ident),*) => {{
            $(overwrite_input(&destination.$field, &source.$field)?;)*
            Ok(())
        }};
    }
    input_fields!(refresh)
}

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Shape {
    clean: [usize; 3],
    tree: [usize; 3],
    groups: Vec<usize>,
    rows: usize,
}

impl Shape {
    fn of(inputs: &Inputs, groups: &[usize], rows: usize) -> Self {
        Self {
            clean: inputs.clean.dims(),
            tree: inputs.tree.dims(),
            groups: groups.to_vec(),
            rows,
        }
    }

    fn attention_cells(&self) -> u128 {
        let latent = self.clean[1] as u128;
        let tree = self.tree[1] as u128 * 2;
        latent * latent + latent * tree + tree * tree
    }

    fn linear_cells(&self) -> u128 {
        self.clean[1] as u128 + 2 * self.tree[1] as u128
    }

    // Only pad masked sequence axes. Preserve per-microbatch loss weighting,
    // row counts, feature widths, and the random values already generated.
    fn fits(&self, target: &Self) -> bool {
        self.clean[0] == target.clean[0]
            && self.clean[2] == target.clean[2]
            && self.tree[0] == target.tree[0]
            && self.tree[2] == target.tree[2]
            && self.rows == target.rows
            && self.groups == target.groups
            && self.clean[1] <= target.clean[1]
            && self.tree[1] <= target.tree[1]
            && target.linear_cells() * 100 <= self.linear_cells() * 120
            && target.attention_cells() * 100 <= self.attention_cells() * 135
    }

    fn rounded(&self, latent_tile: usize, tree_tile: usize) -> Self {
        let mut target = self.clone();
        target.clean[1] = self.clean[1].div_ceil(latent_tile) * latent_tile;
        target.tree[1] = self.tree[1].div_ceil(tree_tile) * tree_tile;
        target
    }
}

// Select a representative shape using actual observed frequency rather
// than whichever exact shape happens to appear four times first. Prefer
// broad coverage, discounting each replay candidate for added GPU work.
fn hot_shape(observed: &BTreeMap<Shape, usize>) -> Option<Shape> {
    let mut candidates = std::collections::BTreeSet::new();
    for shape in observed.keys() {
        candidates.insert(shape.clone());
        for (latent, tree) in [(8, 4), (16, 8), (16, 4), (8, 8)] {
            let target = shape.rounded(latent, tree);
            if shape.fits(&target) {
                candidates.insert(target);
            }
        }
    }
    candidates.into_iter().max_by_key(|target| {
        let score = observed.iter().filter(|(shape, _)| shape.fits(target))
            .map(|(shape, count)| {
                // Discount by attention padding; exact matches score 1000.
                let cost = target.attention_cells().max(1);
                (*count as u128) * 1000 * shape.attention_cells() / cost
            }).sum::<u128>();
        (score, std::cmp::Reverse(target.attention_cells()))
    })
}

struct Output {
    loss: Loss,
    gradients: Gradients,
}

struct Capture {
    // Destroy the graph before dropping the tensors it references.
    graph: DispatchGraph,
    inputs: Inputs,
    output: Output,
    weights: FixedWeights,
}

#[derive(Default)]
pub struct PackedReplay {
    capture: Option<Capture>,
    candidate: Option<Shape>,
    observations: BTreeMap<Shape, usize>,
    observed_passes: usize,
    preferred: Option<Shape>,
    eligible: usize,
    padded: usize,
    last_shape: Option<Shape>,
    rejected: bool,
    attempts: usize,
    hits: usize,
    shape_changes: usize,
    captures: usize,
}

pub struct Model<'a, 'w> {
    pub weights: &'a Parameters<'w>,
    pub config: &'a ModelConfig,
    pub vocabulary: usize,
    pub device: &'a Device,
    pub bf16: bool,
}

impl PackedReplay {
    pub fn report(&self, log: &mut RunLog) -> Result<()> {
        log.line(format_args!(
            "HIP graph stats: attempts {} replays {} captures {} shape changes {} eligible {} padded {} rejected {}",
            self.attempts, self.hits, self.captures, self.shape_changes, self.eligible, self.padded, self.rejected
        ))?;
        Ok(())
    }

    // The input is padded only when it can use the selected graph, and only
    // within the cost limits above. Eager misses retain their original shape.
    pub fn prepare_inputs(&mut self, inputs: Inputs, groups: &[usize], rows: usize, log: &mut RunLog) -> Result<Inputs> {
        if self.rejected {
            return Ok(inputs);
        }
        let shape = Shape::of(&inputs, groups, rows);
        if self.preferred.is_none() {
            *self.observations.entry(shape.clone()).or_default() += 1;
            self.observed_passes += 1;
            if self.observed_passes >= 96 {
                self.preferred = hot_shape(&self.observations);
                if let Some(target) = &self.preferred {
                    let eligible = self.observations.iter()
                        .filter(|(shape, _)| shape.fits(target))
                        .map(|(_, count)| *count).sum::<usize>();
                    log.line(format_args!(
                        "HIP graph selected hot shape {:?}, tree tokens {}, observed coverage {}/{}",
                        target.clean, target.tree[1], eligible, self.observed_passes
                    ))?;
                }
                self.observations.clear();
            }
        }
        let Some(target) = &self.preferred else { return Ok(inputs); };
        if !shape.fits(target) {
            return Ok(inputs);
        }
        self.eligible += 1;
        if &shape == target {
            return Ok(inputs);
        }
        self.padded += 1;
        Ok(inputs.pad_to(target.clean[1], target.tree[1]))
    }

    pub fn fixed_weights(&self) -> Option<&FixedWeights> {
        self.capture.as_ref().map(|capture| &capture.weights)
    }

    pub fn discard(&mut self) {
        self.capture = None;
        self.candidate = None;
        self.last_shape = None;
    }

    pub fn run<T>(
        &mut self,
        model: &Model<'_, '_>,
        inputs: &Inputs,
        tables: &Tables<'_>,
        groups: &[usize],
        rows: usize,
        report: bool,
        snapshot_output: bool,
        prefetch: Option<&Prefetch<T>>,
        log: &mut RunLog,
    ) -> Result<Option<(Option<Loss>, Gradients)>>
    where
        T: Send + 'static,
    {
        self.attempts += 1;
        if self.rejected {
            return Ok(None);
        }
        // Autodiff records the gradient tape, but the underlying ROCm device
        // owns the stream and implements Burn's graph lifecycle operations.
        let graph_device = model.device.clone().without_autodiff();
        let shape = Shape::of(inputs, groups, rows);
        if self.last_shape.as_ref() != Some(&shape) {
            self.shape_changes += 1;
            self.last_shape = Some(shape.clone());
        }
        // Keep one workspace live. Shape selection and bounded padding are
        // performed before position tables are looked up.
        if self.preferred.as_ref() != Some(&shape) {
            return Ok(None);
        }
        let first_replay = self.capture.is_none();
        let capture = if let Some(capture) = &self.capture {
            if self.candidate.as_ref() != Some(&shape) {
                return Ok(None);
            }
            refresh_inputs(&capture.inputs, inputs)?;
            capture
        } else {
            self.candidate = Some(shape);
            let _pause = prefetch.map(Prefetch::pause_uploads);
            let stable = snapshot_inputs(inputs)?;
            let fixed_weights = FixedWeights::new(model.weights)?;
            let compute = || -> Result<Output> {
                let weights = ModelWeights::new(model.weights, true, model.bf16);
                let net = MathDit::load(&weights, model.config, model.vocabulary, model.device)?;
                let crate::model::dit::Loss {
                    total,
                    diffusion,
                    length_nll,
                    ..
                } = net.grouped_loss(&stable, tables, groups, rows);
                weights.accumulate(total.clone().backward());
                Ok(Output {
                    loss: Loss {
                        total,
                        metrics: vec![("diffusion", diffusion), ("length_nll", length_nll)],
                    },
                    gradients: weights.finish(),
                })
            };
            let record = || -> Result<(DispatchGraph, Output)> {
                let dispatch = graph_device.as_dispatch();
                Dispatch::graph_prepare(dispatch)?;
                for _ in 0..3 {
                    if let Err(error) = compute().and_then(|output| {
                        model.device.sync()?;
                        drop(output);
                        Ok(())
                    }) {
                        let _ = Dispatch::graph_stop_capture(dispatch);
                        return Err(error);
                    }
                }
                Dispatch::graph_start_capture(dispatch)?;
                let output = compute();
                let graph = Dispatch::graph_stop_capture(dispatch)?;
                Ok((graph, output?))
            };
            match record() {
                Ok((graph, output)) => self.capture.insert(Capture {
                    graph,
                    inputs: stable,
                    output,
                    weights: fixed_weights,
                }),
                Err(error) => {
                    self.rejected = true;
                    log.line(format_args!(
                        "HIP graph unavailable, using eager DiT: {error:#}"
                    ))?;
                    return Ok(None);
                }
            }
        };

        // All replay inputs and master weights have dedicated live bindings.
        // Prefetched data was copied into these bindings on this thread. The
        // graph owns its scratch pages. Outputs that could outlive another
        // replay within this update are copied below. Before the next update's
        // replay, Dispatch drains the pending optimizer and metric consumers.
        if let Err(error) =
            unsafe { Dispatch::graph_replay(graph_device.as_dispatch(), &capture.graph) }
        {
            self.rejected = true;
            self.discard();
            log.line(format_args!("HIP replay failed, using eager DiT: {error}"))?;
            return Ok(None);
        }
        self.hits += 1;
        if first_replay {
            self.captures += 1;
            log.line(format_args!(
                "HIP graph replay active for packed DiT {:?}, tree tokens {}",
                inputs.clean.dims(),
                inputs.tree.dims()[1]
            ))?;
        }

        let output = |value: &Tensor<1>| {
            if snapshot_output {
                snapshot(value)
            } else {
                Ok(value.clone())
            }
        };
        let loss = if report {
            Some(Loss {
                total: output(&capture.output.loss.total)?,
                metrics: capture
                    .output
                    .loss
                    .metrics
                    .iter()
                    .map(|(name, value)| Ok((*name, output(value)?)))
                    .collect::<Result<_>>()?,
            })
        } else {
            None
        };
        let gradients = capture
            .output
            .gradients
            .iter()
            .map(|(name, gradient)| Ok((name.clone(), output(gradient)?)))
            .collect::<Result<_>>()?;
        Ok(Some((loss, gradients)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(latent: usize, tree: usize) -> Shape {
        Shape { clean: [32, latent, 192], tree: [32, tree, 4], groups: vec![16, 16], rows: 128 }
    }

    #[test]
    fn hot_shape_covers_nearby_shapes_with_bounded_padding() {
        let observed = BTreeMap::from([
            (shape(56, 16), 20), (shape(64, 16), 20),
            (shape(64, 20), 20), (shape(128, 48), 1),
        ]);
        let target = hot_shape(&observed).unwrap();
        let coverage = observed.iter().filter(|(s, _)| s.fits(&target))
            .map(|(_, count)| *count).sum::<usize>();
        assert!(coverage >= 40);
        assert!(!shape(128, 48).fits(&target));
    }

    #[test]
    fn padding_never_changes_batch_or_loss_groups() {
        let source = shape(56, 16);
        assert!(source.fits(&shape(64, 16)));
        assert!(!source.fits(&shape(80, 32)));
        assert!(!source.fits(&shape(48, 16)));
        let mut target = shape(64, 16);
        target.rows = 127;
        assert!(!source.fits(&target));
        target.rows = 128;
        target.groups = vec![15, 17];
        assert!(!source.fits(&target));
    }
}
