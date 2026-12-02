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
            "HIP graph stats: attempts {} replays {} captures {} shape changes {} rejected {}",
            self.attempts, self.hits, self.captures, self.shape_changes, self.rejected
        ))?;
        Ok(())
    }

    pub fn fixed_weights(&self) -> Option<&FixedWeights> {
        self.capture.as_ref().map(|capture| &capture.weights)
    }

    pub fn discard(&mut self) {
        self.capture = None;
        self.candidate = None;
        self.observations.clear();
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
        let shape = Shape {
            clean: inputs.clean.dims(),
            tree: inputs.tree.dims(),
            groups: groups.to_vec(),
            rows,
        };
        if self.last_shape.as_ref() != Some(&shape) {
            self.shape_changes += 1;
            self.last_shape = Some(shape.clone());
        }
        // Retain only one captured workspace to bound VRAM usage. A shape
        // miss executes eagerly without evicting the captured hot shape.
        // Count nonconsecutive occurrences; shuffled handwriting batches
        // seldom contain three identical consecutive shapes.
        let first_replay = self.capture.is_none();
        let capture = if let Some(capture) = &self.capture {
            if self.candidate.as_ref() != Some(&shape) {
                return Ok(None);
            }
            refresh_inputs(&capture.inputs, inputs)?;
            capture
        } else {
            if self.observations.len() >= 64 && !self.observations.contains_key(&shape) {
                self.observations.clear();
            }
            let seen = self.observations.entry(shape.clone()).or_default();
            *seen += 1;
            if *seen < 4 {
                return Ok(None);
            }
            self.candidate = Some(shape);
            self.observations.clear();
            let _pause = prefetch.map(Prefetch::pause_uploads);
            let stable = snapshot_inputs(inputs)?;
            let fixed_weights = FixedWeights::new(model.weights)?;
            let compute = || -> Result<Output> {
                let weights = ModelWeights::new(model.weights, true, model.bf16);
                let net = MathDit::load(&weights, model.config, model.vocabulary, model.device)?;
                let (total, diffusion, length_nll) =
                    net.grouped_loss(&stable, tables, groups, rows);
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
