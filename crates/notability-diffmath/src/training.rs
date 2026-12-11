use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    future::{Future, poll_fn},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    task::Poll,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use burn::{
    prelude::*,
    tensor::{Distribution, Transaction},
};
use safetensors::SafeTensors;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    cache::{LatentBatch, LatentCache, Prefetch},
    checkpoint::{self, Archive, Entry, LATEST, ModelWeights, Parameters, last},
    config::{Config, DitSampling, Finetune, Runtime, Stage},
    corpus::{self, BatchSource, InkBatch},
    hip_graph::{self, PackedReplay},
    model::{
        Loss, ModelConfig,
        adaptive::AdaptiveVae,
        dit::{Inputs, MathDit, TableCache},
        vae::MathVae,
    },
    optim::{Optimizer, OptimizerConfig},
    relast,
    sampling::{self, Decoder, SampleRequest, render_sample, sample_prompt},
    timing,
    run_log::RunLog,
    runtime::{self, Gpu},
};

const VERSION: usize = 1;

mod passes;
mod update;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct DataSelection {
    splits: Vec<String>,
    fraction: f64,
    max_examples: Option<usize>,
    seed: u64,
}

#[derive(Clone, Serialize, Deserialize)]
struct VaeMetadata {
    model: ModelConfig,
    tokens: Vec<String>,
}

#[derive(Clone, Serialize, Deserialize)]
struct FinetuneOrigin {
    checkpoint: PathBuf,
    step: usize,
    learning_rate_scale: f64,
}

#[derive(Clone, Serialize, Deserialize)]
struct CorpusMigration {
    step: usize,
    previous: String,
    next: String,
    datasets: String,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: usize,
    stage: Stage,
    step: usize,
    corpus: String,
    #[serde(default)]
    relast_version: u32,
    max_points: usize,
    max_tokens: usize,
    tokens: Vec<String>,
    model: ModelConfig,
    optimizer: OptimizerConfig,
    #[serde(default)]
    dit_adamw: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vae: Option<VaeMetadata>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finetune: Option<FinetuneOrigin>,
    selection: DataSelection,
    batch_size: usize,
    #[serde(default = "single_batch")]
    accumulation_steps: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    migrations: Vec<CorpusMigration>,
}

fn single_batch() -> usize {
    1
}

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn stop(_: libc::c_int) {
    if STOP.swap(true, Ordering::Relaxed) {
        // A second interruption exits promptly. Published checkpoints are atomic.
        unsafe { libc::_exit(130) };
    }
}

fn catch_interrupts() -> Result<()> {
    for signal in [libc::SIGINT, libc::SIGTERM] {
        let previous = unsafe { libc::signal(signal, stop as *const () as libc::sighandler_t) };
        if previous == libc::SIG_ERR {
            return Err(std::io::Error::last_os_error()).context("install trainer signal handler");
        }
    }
    Ok(())
}

fn run_lock(path: &Path) -> Result<File> {
    fs::create_dir_all(path)?;
    let lock = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path.join(".lock"))?;
    lock.try_lock()
        .with_context(|| format!("lock run directory {}", path.display()))?;
    Ok(lock)
}

fn decode(archive: &SafeTensors<'_>) -> Result<Manifest> {
    let manifest: Manifest = serde_json::from_slice(archive.tensor("manifest")?.data())?;
    ensure!(
        manifest.version == VERSION,
        "unsupported checkpoint version {}",
        manifest.version
    );
    manifest.model.validate()?;
    ensure!(manifest.model.adaptive.is_some() == (manifest.stage == Stage::AdaptiveVae), "checkpoint model family mismatch");
    Ok(manifest)
}

enum FrozenModel {
    Adaptive(Box<AdaptiveVae>),
    Fixed(Box<MathVae>),
}

struct FrozenVae<'a> {
    model: FrozenModel,
    weights: Parameters<'a>,
    mean: Tensor<1>,
    std: Tensor<1>,
}

impl<'a> FrozenVae<'a> {
    fn load(
        archive: &'a SafeTensors<'a>,
        manifest: &Manifest,
        device: &Device,
    ) -> Result<Self> {
        let metadata = manifest
            .vae
            .as_ref()
            .context("DiT checkpoint is missing VAE metadata")?;
        metadata.model.validate()?;
        let embedded = archive.tensor("latent.mean").is_ok();
        let weights = Parameters::new(Some(archive), if embedded { "vae" } else { "model" }, device);
        let model = Self::load_model(&weights, metadata, device)?;
        let channels = manifest.model.latent as usize;
        let expected = match &model {
            FrozenModel::Adaptive(_) => AdaptiveVae::diffusion_channels(),
            FrozenModel::Fixed(_) => metadata.model.latent as usize,
        };
        ensure!(expected == channels, "VAE and DiT latent dimensions differ");
        let (mean, std) = if embedded {
            (checkpoint::float(archive, "latent.mean", [channels], device)?,
             checkpoint::float(archive, "latent.std", [channels], device)?)
        } else {
            (Tensor::zeros([channels], device), Tensor::ones([channels], device))
        };
        Ok(Self { model, weights, mean, std })
    }

    fn load_model(weights: &Parameters<'_>, metadata: &VaeMetadata, device: &Device) -> Result<FrozenModel> {
        let compute = ModelWeights::new(weights, false, false);
        if metadata.model.adaptive.is_some() {
            Ok(FrozenModel::Adaptive(Box::new(AdaptiveVae::load(&compute, &metadata.model, device)?)))
        } else {
            Ok(FrozenModel::Fixed(Box::new(MathVae::load(&compute, &metadata.model, metadata.tokens.len(), device)?)))
        }
    }

    fn adaptive(&self) -> bool {
        matches!(&self.model, FrozenModel::Adaptive(_))
    }

    fn encode(&self, ink: Tensor<3>) -> Result<(Tensor<3>, Tensor<2, Bool>)> {
        let (mean, valid) = self.encode_raw(ink)?;
        let clean = (mean - self.mean.clone().unsqueeze::<3>()) / self.std.clone().unsqueeze::<3>();
        Ok((clean * valid.clone().float().unsqueeze_dim::<3>(2), valid))
    }

    fn encode_raw(&self, ink: Tensor<3>) -> Result<(Tensor<3>, Tensor<2, Bool>)> {
        let (mean, valid) = match &self.model {
            FrozenModel::Adaptive(model) => model.encode_diffusion(ink)?,
            FrozenModel::Fixed(model) => {
                let (mean, _, valid) = model.encode(ink);
                (mean, valid)
            }
        };
        Ok((mean, valid))
    }

    fn fit_stats(&mut self, source: &mut BatchSource, device: &Device, log: &mut RunLog) -> Result<()> {
        let channels = self.mean.dims()[0];
        let mut stats = LatentStats::new(channels);
        let available = source.batches();
        let batches = available.min(64);
        log.line(format_args!("Fitting DiT normalization on {batches} training batches spanning the point-count range"))?;
        for i in 0..batches {
            ensure!(!STOP.load(Ordering::Relaxed), "latent statistics fitting interrupted");
            let index = (2 * i + 1) * available / (2 * batches);
            let ink = source.stroke_batch(index, device, false)?;
            let (latent, valid) = self.encode_raw(ink)?;
            let [latent, valid]: [TensorData; 2] = Transaction::default()
                .register(latent)
                .register(valid.int())
                .try_execute()?
                .try_into()
                .ok()
                .context("incomplete latent statistics readback")?;
            stats.add(latent.as_slice::<f32>()?, valid.convert::<i64>().as_slice::<i64>()?)?;
        }
        let (mean, std) = stats.finish()?;
        let min = std.iter().copied().fold(f32::INFINITY, f32::min);
        let max = std.iter().copied().fold(0., f32::max);
        log.line(format_args!("DiT normalization: {} real tokens, channel std {min:.4}..{max:.4}", stats.tokens))?;
        self.mean = Tensor::from_data(TensorData::new(mean, [channels]), device);
        self.std = Tensor::from_data(TensorData::new(std, [channels]), device);
        Ok(())
    }

    fn inference(&self, manifest: &Manifest, device: &Device) -> Result<FrozenVae<'static>> {
        let weights = self.weights.inference();
        let metadata = manifest.vae.as_ref().context("missing VAE metadata")?;
        let model = Self::load_model(&weights, metadata, device)?;
        Ok(FrozenVae {
            model,
            weights,
            mean: self.mean.clone().without_autodiff(),
            std: self.std.clone().without_autodiff(),
        })
    }

    fn decoder(&self) -> Decoder<'_> {
        let vae = match &self.model {
            FrozenModel::Adaptive(vae) => sampling::DecodeModel::Adaptive(vae),
            FrozenModel::Fixed(vae) => sampling::DecodeModel::Fixed(vae),
        };
        Decoder { vae, mean: &self.mean, std: &self.std }
    }
}

struct LatentStats {
    tokens: usize,
    sum: Vec<f64>,
    squared: Vec<f64>,
}

impl LatentStats {
    fn new(channels: usize) -> Self {
        Self { tokens: 0, sum: vec![0.; channels], squared: vec![0.; channels] }
    }

    fn add(&mut self, latents: &[f32], valid: &[i64]) -> Result<()> {
        ensure!(latents.len() == valid.len() * self.sum.len(), "invalid latent statistics shape");
        for (row, &valid) in latents.chunks_exact(self.sum.len()).zip(valid) {
            if valid == 0 {
                continue;
            }
            for ((sum, squared), &value) in self.sum.iter_mut().zip(&mut self.squared).zip(row) {
                ensure!(value.is_finite(), "non-finite encoder latent");
                let value = f64::from(value);
                *sum += value;
                *squared += value * value;
            }
            self.tokens += 1;
        }
        Ok(())
    }

    fn finish(&self) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(self.tokens > 0, "no real training latents for normalization");
        let tokens = self.tokens as f64;
        Ok(self.sum.iter().zip(&self.squared).map(|(&sum, &squared)| {
            let mean = sum / tokens;
            // Keep the transform invertible for constant or nearly constant channels.
            let std = (squared / tokens - mean * mean).max(0.).sqrt().max(0.01);
            (mean as f32, std as f32)
        }).unzip())
    }
}

enum Net {
    Adaptive(Box<crate::model::adaptive::AdaptiveVae>),
    Dit(Box<MathDit>),
}

enum Batch {
    Ink(InkBatch),
    Strokes(Tensor<3>),
    Latent(LatentBatch),
}

fn load_ink_batch(
    source: &mut BatchSource,
    index: usize,
    device: &Device,
    shuffled: bool,
    pin: bool,
    adaptive: bool,
) -> Result<Batch> {
    if adaptive {
        source.stroke_batch(index, device, shuffled).map(Batch::Strokes)
    } else {
        source.batch_with_staging(index, device, shuffled, pin).map(Batch::Ink)
    }
}

impl Net {
    fn load(weights: &ModelWeights<'_, '_>, manifest: &Manifest, device: &Device) -> Result<Self> {
        let (cfg, vocab) = (&manifest.model, manifest.tokens.len());
        Ok(match manifest.stage {
            Stage::FixedRateVae => bail!("legacy VAE execution is retired"),
            Stage::AdaptiveVae => Self::Adaptive(Box::new(crate::model::adaptive::AdaptiveVae::load(weights, cfg, device)?)),
            Stage::Dit => Self::Dit(Box::new(MathDit::load(weights, cfg, vocab, device)?)),
        })
    }

    fn for_update<'a>(
        net: &'a mut Option<Self>,
        weights: &ModelWeights<'_, '_>,
        manifest: &Manifest,
        device: &Device,
    ) -> Result<&'a Self> {
        if net.is_none() {
            *net = Some(Self::load(weights, manifest, device)?);
        }
        Ok(net.as_ref().expect("loaded training model"))
    }

    fn loss(
        &self,
        batch: Batch,
        frozen: Option<&FrozenVae<'_>>,
        step: usize,
        train: bool,
        device_packing: bool,
        device: &Device,
        tables: &mut TableCache,
    ) -> Result<(Loss, usize, Option<Tensor<1>>)> {
        let net = match self {
            Self::Adaptive(net) => {
                let Batch::Strokes(ink) = batch else { unreachable!() };
                let rows = ink.dims()[0];
                let loss = if train && device_packing {
                    net.loss_with_device_packing(ink, step)?
                } else {
                    net.loss(ink, train, step)?
                };
                return Ok((loss, rows, None));
            }
            Self::Dit(net) => net,
        };
        let vae = frozen.expect("DiT requires the frozen VAE");
        let (clean, valid, tree, counts, point_counts) = match batch {
            Batch::Ink((ink, tree, counts)) => {
                let points = ink.clone().select_dim::<2>(2, 3).sum_dim(1).squeeze_dim(1);
                let (clean, valid) = vae.encode(ink)?;
                (clean, valid, tree, counts, points)
            }
            Batch::Latent(batch) => (
                batch.clean,
                batch.valid,
                batch.tree,
                batch.count,
                batch.points,
            ),
            Batch::Strokes(_) => unreachable!(),
        };
        let rows = clean.dims()[0];
        let inputs = dit_inputs(
            LatentBatch {
                clean,
                valid,
                tree,
                count: counts,
                points: point_counts,
            },
            train,
            device,
            net.diffusion_steps(),
            net.condition_dropout(),
            vae.adaptive(),
        );
        let inputs = if train { inputs.bucketed() } else { inputs };
        let table = tables.get(&inputs, || Ok(net)).expect("loaded DiT model");
        let out = net.forward(&inputs, &table, !train);
        let loss = Loss {
            total: out.total,
            metrics: vec![("diffusion", out.diffusion), ("length_nll", out.length_nll)],
        };
        Ok((loss, rows, out.validation_totals))
    }
}

fn dit_inputs(
    batch: LatentBatch,
    train: bool,
    device: &Device,
    diffusion_steps: usize,
    condition_dropout: f64,
    adaptive: bool,
) -> Inputs {
    let rows = batch.clean.dims()[0];
    let steps = diffusion_steps as f64;
    let time =
        (Tensor::random([rows], Distribution::Uniform(0., steps), device).floor() + 1.) / steps;
    let noise = Tensor::random(batch.clean.dims(), Distribution::Normal(0., 1.), device);
    let condition_drop = if train {
        Tensor::<1>::random([rows], Distribution::Uniform(0., 1.), device)
            .lower_elem(condition_dropout)
    } else {
        Tensor::<1, Bool>::full([rows], false, device)
    };
    let output_lengths = if adaptive {
        batch.valid.clone().float().sum_dim(1).squeeze_dim(1)
    } else {
        batch.points
    };
    Inputs {
        clean: batch.clean,
        valid: batch.valid,
        tree: batch.tree,
        counts: batch.count,
        length_targets: output_lengths,
        condition_drop,
        time,
        noise,
    }
}

fn packed_batch_order(
    source: &mut BatchSource,
    cache: Option<&LatentCache>,
    update: std::ops::Range<usize>,
    pack: usize,
) -> Result<Vec<usize>> {
    let mut order = source.packed_batch_order(update, pack);
    let Some(cache) = cache.filter(|_| pack > 1 && order.len() / pack >= 2) else {
        return Ok(order);
    };
    let full = order.len() / pack * pack;
    let batch_rows = source.batch_len(order[0], true);
    if order[..full]
        .iter()
        .any(|&index| source.batch_len(index, true) != batch_rows)
    {
        return Ok(order);
    }
    let mut shapes = order[..full]
        .iter()
        .map(|&index| {
            let (length, tokens) = cache.batch_shape(&source.batch_ids(index, true))?;
            Ok(Inputs::bucket_shape(length, tokens))
        })
        .collect::<Result<Vec<_>>>()?;

    let combined = |group: &[(usize, usize)]| {
        group.iter().fold((0, 0), |(l, t), &(a, b)| (l.max(a), t.max(b)))
    };
    let fits =
        |shape: (usize, usize), limit: (usize, usize)| shape.0 <= limit.0 && shape.1 <= limit.1;
    let attention_cells = |(length, tokens): (usize, usize)| {
        let graph = tokens * 2;
        length * length + length * graph + graph * graph
    };
    // Generalize the two-microbatch pairing heuristic to any pack size.
    // Only exchange whole equal-row microbatches inside this optimizer update.
    // A swap must not increase either total padded axis or introduce a
    // larger workspace than one of the original packs.
    for left in (0..full).step_by(pack) {
        for right in (left + pack..full).step_by(pack) {
            loop {
                let before = [
                    combined(&shapes[left..left + pack]),
                    combined(&shapes[right..right + pack]),
                ];
                let total_before = (before[0].0 + before[1].0, before[0].1 + before[1].1);
                let cost_before = before.into_iter().map(attention_cells).sum::<usize>();
                let mut best = None;
                for a in left..left + pack {
                    for b in right..right + pack {
                        shapes.swap(a, b);
                        let after = [
                            combined(&shapes[left..left + pack]),
                            combined(&shapes[right..right + pack]),
                        ];
                        shapes.swap(a, b);
                        let total_after = (after[0].0 + after[1].0, after[0].1 + after[1].1);
                        let cost = after.into_iter().map(attention_cells).sum::<usize>();
                        if cost < cost_before
                            && fits(total_after, total_before)
                            && after.iter().all(|&shape| before.iter().any(|&limit| fits(shape, limit)))
                        {
                            let candidate = (cost, a, b);
                            if best.is_none_or(|previous| candidate < previous) {
                                best = Some(candidate);
                            }
                        }
                    }
                }
                let Some((_, a, b)) = best else { break; };
                shapes.swap(a, b);
                order.swap(a, b);
            }
        }
    }
    Ok(order)
}

fn seed(device: &Device, base: u64, key: usize) {
    let mut value = base.wrapping_add((key as u64).wrapping_mul(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    device.seed(value ^ (value >> 31));
}

#[derive(Default)]
struct Metrics {
    names: Vec<&'static str>,
    values: Option<Tensor<1>>,
}

impl Metrics {
    fn add(&mut self, loss: &Loss, weight: f64) {
        let values = std::iter::once(("loss", &loss.total))
            .chain(loss.metrics.iter().map(|(name, value)| (*name, value)));
        if self.names.is_empty() {
            self.names.extend(values.clone().map(|(name, _)| name));
        }
        let values = Tensor::cat(
            values
                .map(|(_, value)| value.clone().without_autodiff())
                .collect(),
            0,
        ) * weight;
        self.values = Some(match self.values.take() {
            Some(previous) => previous + values,
            None => values,
        });
    }

    fn text(mut self, weight: f64) -> Result<String> {
        let data = self
            .values
            .take()
            .context("no losses recorded")?
            .try_into_data_as::<f32>()?;
        self.format(data, weight)
    }

    fn format(self, data: TensorData, weight: f64) -> Result<String> {
        let values = data.try_to_vec::<f32>()?;
        Ok(self
            .names
            .into_iter()
            .zip(values)
            .map(|(name, value)| format!("{name} {:.5}", value as f64 / weight))
            .collect::<Vec<_>>()
            .join("  "))
    }
}

fn save(
    path: &Path,
    manifest: &Manifest,
    weights: &Parameters<'_>,
    optimizer: &Optimizer,
    frozen: Option<&FrozenVae<'_>>,
    log: &mut RunLog,
) -> Result<()> {
    let start = Instant::now();
    let mut entries = vec![(
        "manifest".into(),
        Entry::bytes(serde_json::to_vec(manifest)?),
    )];
    entries.extend(weights.entries("model")?);
    entries.extend(optimizer.entries(weights)?);
    if let Some(frozen) = frozen {
        entries.extend(frozen.weights.entries("vae")?);
        entries.push(("latent.mean".into(), Entry::float(frozen.mean.clone())?));
        entries.push(("latent.std".into(), Entry::float(frozen.std.clone())?));
    }
    checkpoint::save(path, entries)?;
    log.line(format_args!(
        "Saved step {} to {}  save_ms {:.1}",
        manifest.step,
        path.display(),
        start.elapsed().as_secs_f64() * 1000.
    ))
}

fn cache_keys(
    manifest: &Manifest,
    archive: &SafeTensors<'_>,
    cfg: &Config,
    frozen: &FrozenVae<'_>,
) -> Result<Vec<String>> {
    let mut digest = Sha256::new();
    // Gradient routing does not change the cached ink latents or prompt graphs.
    let mut cache_model = manifest.model.clone();
    cache_model.train_length_features = false;
    digest.update(serde_json::to_vec(&(
        &manifest.corpus,
        &manifest.tokens,
        &manifest.vae,
        &cache_model,
    ))?);
    // Cached graphs contain vocabulary IDs, so invalidate them only when alias
    // resolution changes a symbol in this corpus. Unaffected runs keep their caches.
    let meta = corpus::metadata(&cfg.data.database)?;
    let splits: Vec<_> = meta.frequencies.keys().cloned().collect();
    let aliases = meta.alias_matches(&splits, &manifest.tokens);
    if !aliases.is_empty() {
        digest.update(b"glyph-alias-v1");
        digest.update(serde_json::to_vec(&aliases)?);
    }
    let read_stats = || {
        Transaction::default()
            .register(frozen.mean.clone())
            .register(frozen.std.clone())
            .try_execute()
            .map_err(Into::into)
    };
    let mut current = digest.clone();
    current.update(b"burn-0.22.1-rocm-fp32");
    if frozen.adaptive() {
        current.update(b"adaptive-timed-log-duration-v1");
    }
    let mut keys = vec![hash_cache_tensors(
        current.clone(),
        archive,
        false,
        read_stats,
    )?];
    // Earlier versions hashed embedded normalization as named tensors.
    if archive.tensor("latent.mean").is_ok() {
        keys.push(hash_cache_tensors(current, archive, true, read_stats)?);
    }
    Ok(keys)
}

fn hash_cache_tensors(
    mut digest: Sha256,
    archive: &SafeTensors<'_>,
    named_stats: bool,
    read_stats: impl FnOnce() -> Result<Vec<TensorData>>,
) -> Result<String> {
    let embedded = archive.tensor("latent.mean").is_ok();
    let prefix = if embedded { "vae." } else { "model." };
    let tensors: BTreeMap<_, _> = archive
        .tensors()
        .into_iter()
        .filter_map(|(name, tensor)| {
            let name = name
                .strip_prefix(prefix)
                .or_else(|| (named_stats && name.starts_with("latent.")).then_some(name.as_str()))?;
            Some((name.to_owned(), tensor))
        })
        .collect();
    for (name, tensor) in tensors {
        digest.update(name.as_bytes());
        digest.update(serde_json::to_vec(tensor.shape())?);
        digest.update(tensor.data());
    }
    // Match the original fresh-training key: hash weights first, then raw mean/std.
    // Embedding the same FP32 statistics in a DiT checkpoint must preserve this key.
    if !embedded {
        for data in read_stats()? {
            digest.update(data.as_bytes());
        }
    } else if !named_stats {
        digest.update(archive.tensor("latent.mean")?.data());
        digest.update(archive.tensor("latent.std")?.data());
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn validation(
    net: &Net,
    frozen: Option<&FrozenVae<'_>>,
    source: &mut BatchSource,
    max_batches: usize,
    step: usize,
    base_seed: u64,
    cache: Option<&LatentCache>,
    device: &Device,
) -> Result<String> {
    let mut metrics = Metrics::default();
    let mut validation_totals: Option<Tensor<1>> = None;
    let mut tables = TableCache::default();
    let batches = max_batches.min(source.batches());
    for i in 0..batches {
        let index = i * source.batches() / batches;
        seed(device, base_seed, index + 1);
        let batch = if let Some(cache) = cache {
            Batch::Latent(cache.batch(&source.batch_ids(index, false), device, false)?)
        } else {
            load_ink_batch(source, index, device, false, false, matches!(net, Net::Adaptive(_)))?
        };
        let (loss, _, totals) = net.loss(
            batch,
            frozen,
            step,
            false,
            false,
            device,
            &mut tables,
        )?;
        metrics.add(&loss, 1.);
        if let Some(totals) = totals {
            let totals = totals.without_autodiff();
            validation_totals = Some(match validation_totals.take() {
                Some(previous) => previous + totals,
                None => totals,
            });
        }
    }
    let mut report = metrics.text(batches as f64)?;
    if let Some(validation_totals) = validation_totals {
        let data = validation_totals.try_into_data_as::<f32>()?;
        let values = data.as_slice::<f32>()?;
        if values[1] > 0. {
            report.push_str(&format!("  high_noise_diffusion {:.5}", values[0] / values[1]));
        }
        report.push_str(&format!(
            "  length_mae {:.3}  length_bias {:+.3}", values[2] / values[4], values[3] / values[4]
        ));
    }
    Ok(report)
}

/// Recover the exact immutable union used by a run, without asking the caller
/// to repeat the original --sets.
pub fn checkpoint_corpus(cfg: &Config, run: &Path, stage: Stage) -> Result<Option<PathBuf>> {
    let archive = Archive::open(run)?;
    let saved = decode(&archive.tensors()?)?;
    ensure!(
        saved.stage != Stage::FixedRateVae || stage != Stage::AdaptiveVae,
        "expected an adaptive VAE checkpoint; legacy VAE execution is retired"
    );
    ensure!(saved.stage == stage, "expected a {} checkpoint", stage.name());
    if corpus::metadata(&cfg.data.database).is_ok_and(|meta| meta.fingerprint == saved.corpus) {
        return Ok(None);
    }
    ensure!(saved.corpus.len() == 64 && saved.corpus.bytes().all(|b| b.is_ascii_hexdigit()), "invalid checkpoint corpus fingerprint");
    let path = cfg.data.union_cache().join(format!("union-{}.sqlite", saved.corpus));
    ensure!(path.is_file(), "checkpoint corpus is not cached at {}", path.display());
    let meta = corpus::metadata(&path)?;
    ensure!(meta.fingerprint == saved.corpus, "checkpoint corpus cache is invalid");
    Ok(Some(path))
}

fn log_aliases(meta: &corpus::Metadata, splits: &[String], tokens: &[String], log: &mut RunLog) -> Result<()> {
    let aliases = meta.alias_matches(splits, tokens);
    let recovered = aliases.iter().map(|(_, _, count)| count).sum::<usize>();
    log.line(format_args!("Symbol aliases: {} spellings mapped to existing IDs | {} recovered occurrences", aliases.len(), recovered))?;
    for (from, to, count) in aliases {
        log.line(format_args!("  alias {from:?} -> {to:?}: {count}"))?;
    }
    Ok(())
}

/// Migrate a base checkpoint independently of training. The checkpoint manifest
/// is the only tensor changed; model weights and optimizer state remain byte-exact.
pub fn migrate(cfg: &Config, stage: Stage, run: &Path, sets: &[String]) -> Result<()> {
    ensure!(run.is_dir(), "migration requires an existing run directory");
    ensure!(stage != Stage::FixedRateVae, "legacy VAE migration is retired");
    ensure!(!sets.is_empty(), "migration requires --sets");
    let _lock = run_lock(run)?;
    let latest = run.join(LATEST);
    let archive = Archive::open(&latest)?;
    let tensors = archive.tensors()?;
    let mut manifest = decode(&tensors)?;
    ensure!(manifest.stage == stage, "checkpoint stage does not match model command");
    ensure!(manifest.step > 0, "migration requires a trained checkpoint");
    ensure!(manifest.finetune.is_none(), "only base runs can migrate; fine-tune into a new run instead");
    let path = corpus::prepare_selected(&cfg.data, sets)?;
    let meta = corpus::metadata(&path)?;
    let mut log = RunLog::open(run, cfg.stage(stage).quiet)?;
    log.line(format_args!("=== {} | migrate (CPU only) ===", run.display()))?;
    for line in meta.report_lines() { log.line(format_args!("{line}"))?; }
    ensure!(meta.max_points <= manifest.max_points && meta.max_tokens <= manifest.max_tokens,
        "new corpus exceeds checkpoint limits ({} points, {} tokens)", manifest.max_points, manifest.max_tokens);
    let splits = vec!["train".to_owned()];
    log_aliases(&meta, &splits, &manifest.tokens, &mut log)?;
    let (total, unknown) = meta.unknown_symbols(&splits, &manifest.tokens);
    let occurrences = unknown.iter().map(|(_, count)| count).sum::<usize>();
    log.line(format_args!("Vocabulary: {} existing tokens | {} unknown types | {occurrences}/{total} occurrences",
        manifest.tokens.len(), unknown.len()))?;
    for (symbol, count) in &unknown {
        log.line(format_args!("  unknown symbol {symbol:?}: {count}"))?;
    }
    ensure!(stage != Stage::Dit || unknown.is_empty(),
        "DiT migration requires all training symbols to exist in the checkpoint vocabulary; train a fresh DiT to expand it");
    if !unknown.is_empty() {
        log.line(format_args!("WARNING: unknown VAE labels map to <unk>; trajectories are retained"))?;
    }
    if manifest.corpus == meta.fingerprint && manifest.selection.splits == splits {
        log.line(format_args!("Already migrated; step {} unchanged", manifest.step))?;
        return Ok(());
    }
    ensure!(manifest.corpus != meta.fingerprint, "cannot change the selection without changing the corpus");
    let backup = run.join(format!("before-data-migration-{}-{}.safetensors", manifest.step, manifest.migrations.len() + 1));
    match fs::hard_link(&latest, &backup) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(fs::read(&latest)? == fs::read(&backup)?, "migration backup exists with different contents");
        }
        Err(error) => return Err(error).context("preserve pre-migration checkpoint"),
    }
    manifest.migrations.push(CorpusMigration {
        step: manifest.step, previous: manifest.corpus.clone(),
        next: meta.fingerprint.clone(), datasets: meta.archive.clone(),
    });
    manifest.corpus = meta.fingerprint;
    manifest.relast_version = meta.relast_version;
    manifest.selection.splits = splits;
    checkpoint::replace_manifest(&latest, &tensors, &serde_json::to_vec(&manifest)?)?;
    log.line(format_args!("Migrated to {} | saved step {} | original checkpoint {}",
        meta.archive, manifest.step, backup.display()))?;
    log.line(format_args!("All weights and optimizer tensors preserved. No training updates executed."))?;
    if stage == Stage::AdaptiveVae {
        log.line(format_args!("Next: model vae resume {}", run.display()))?;
    }
    Ok(())
}

/// Report checkpoint provenance without initializing a GPU.
pub fn status(run: &Path) -> Result<()> {
    status_stage(run, None)
}

pub fn status_stage(run: &Path, stage: Option<Stage>) -> Result<()> {
    let archive = Archive::open(run)?;
    let manifest = decode(&archive.tensors()?)?;
    ensure!(stage.is_none_or(|stage| stage == manifest.stage), "checkpoint stage does not match model command");
    crate::term_out!("Run: {}", run.display());
    crate::term_out!("Stage: {} | mode: {} | saved step: {}", manifest.stage.name(),
        if manifest.finetune.is_some() { "fine-tune" } else { "base" }, manifest.step);
    crate::term_out!("Corpus: {} | vocabulary: {} tokens | ReLaST v{} | batch: {} x {}", manifest.corpus, manifest.tokens.len(), manifest.relast_version, manifest.batch_size, manifest.accumulation_steps);
    crate::term_out!("Model: width {} | latent {} | layers {} | heads {}", manifest.model.width, manifest.model.latent, manifest.model.layers, manifest.model.heads);
    if let Some(origin) = manifest.finetune {
        crate::term_out!("Parent: {} | parent step: {} | LR scale: {}", origin.checkpoint.display(), origin.step, origin.learning_rate_scale);
    }
    for migration in manifest.migrations {
        crate::term_out!("Migration at step {}: {} -> {} ({})", migration.step, migration.previous, migration.next, migration.datasets);
    }
    Ok(())
}

/// Determine branch provenance from the output checkpoint, not the original base file.
fn adaptive_device(cpu: bool, runtime: &Runtime) -> Result<Gpu> {
    if cpu { Ok(Gpu::cpu()) } else { runtime::rocm(runtime) }
}

pub fn train_adaptive(cfg: &Config, resume: bool, cpu: bool) -> Result<()> {
    train_run_on(cfg, Stage::AdaptiveVae, resume, None, |runtime| adaptive_device(cpu, runtime))
}

pub fn train_dit(cfg: &Config, resume: bool, cpu: bool) -> Result<()> {
    train_run_on(cfg, Stage::Dit, resume, None, |runtime| adaptive_device(cpu, runtime))
}

fn train_run_on(
    cfg: &Config,
    stage: Stage,
    resume: bool,
    finetune: Option<&Finetune>,
    device_for: impl FnOnce(&Runtime) -> Result<Gpu>,
) -> Result<()> {
    ensure!(stage != Stage::FixedRateVae, "fixed-rate VAE training is retired");
    let training = cfg.stage(stage);
    training.validate_run(stage)?;
    let run = training.run(stage);
    let _lock = run_lock(run)?;
    let mut log = RunLog::open(run, training.quiet)?;
    let mode = match (finetune.is_some(), resume) {
        (false, false) => "start",
        (false, true) => "resume",
        (true, false) => "fine-tune",
        (true, true) => "resume fine-tune",
    };
    log.line(format_args!("=== {} | {mode} ===", run.display()))?;
    let result = train_on(cfg, stage, resume, finetune, &mut log, device_for);
    if let Err(error) = &result
        && let Err(write_error) = log.write(format_args!("diffmath: {error:#}"))
    {
        crate::term_err!("diffmath: {write_error:#}");
    }
    result
}

fn train_on(
    cfg: &Config,
    stage: Stage,
    resume: bool,
    finetune: Option<&Finetune>,
    log: &mut RunLog,
    device_for: impl FnOnce(&Runtime) -> Result<Gpu>,
) -> Result<()> {
    let training = cfg.stage(stage);
    let data = &cfg.data;
    let dit = &cfg.dit;
    let run = training.run(stage);
    let latest = run.join(LATEST);
    let limit = training.step_limit();
    let (accumulation_steps, depth) = match stage {
        Stage::Dit => (dit.accumulation_steps, dit.prefetch_batches),
        Stage::FixedRateVae => unreachable!(),
        Stage::AdaptiveVae => (cfg.adaptive_vae.accumulation_steps, cfg.adaptive_vae.prefetch_batches),
    };
    data.validate_training()?;
    training.validate()?;
    if stage == Stage::Dit {
        dit.validate()?;
    } else {
        ensure!(depth <= 32, "{} prefetch_batches must be at most 32", stage.name());
    }
    if stage == Stage::AdaptiveVae {
        cfg.adaptive_vae.routing.validate()?;
        ensure!(
            cfg.adaptive_vae.routing.target_rate.is_some() && cfg.adaptive_vae.routing.timed_segments,
            "adaptive VAE training requires a target token rate and timed segments"
        );
    }
    let hip_graph = stage == Stage::Dit && dit.hip_graph;
    let pack = if stage == Stage::Dit {
        dit.microbatch_pack
    } else {
        1
    };
    if latest.exists() != resume {
        if resume {
            bail!(
                "No checkpoint at {}. Omit --resume to start.",
                latest.display()
            );
        }
        bail!(
            "{} exists. Use --resume or choose another run directory.",
            latest.display()
        );
    }
    let corpus = corpus::metadata(&data.database)?;
    log.line(format_args!("Corpus database: {}", data.database.display()))?;
    for line in corpus.report_lines() { log.line(format_args!("{line}"))?; }
    let selection = DataSelection {
        splits: data.train_splits.clone(),
        fraction: data.train_fraction,
        max_examples: data.train_max_examples,
        seed: training.seed,
    };
    let previous = resume.then(|| Archive::open(&latest)).transpose()?;
    let previous = previous.as_ref().map(Archive::tensors).transpose()?;
    let saved = previous.as_ref().map(decode).transpose()?;
    let batch_size = saved.as_ref().map_or(training.batch_size, |saved| saved.batch_size);
    let accumulation_steps = if stage == Stage::Dit {
        saved.as_ref().map_or(accumulation_steps, |saved| saved.accumulation_steps)
    } else {
        accumulation_steps
    };
    ensure!(
        (1..=32766).contains(&batch_size)
            && accumulation_steps > 0
            && batch_size.checked_mul(accumulation_steps).is_some(),
        "invalid effective training batch size"
    );
    if let Some(saved) = &saved {
        ensure!(
            saved.finetune.is_some() == finetune.is_some(),
            "checkpoint fine-tuning provenance does not match the requested run"
        );
    }
    let vae_archive = dit.vae_checkpoint.as_deref().filter(|_| stage == Stage::Dit && !resume)
        .map(Archive::open).transpose()?;
    let vae_archive = vae_archive.as_ref().map(Archive::tensors).transpose()?;
    let vae_manifest = vae_archive.as_ref().map(decode).transpose()?;
    if stage == Stage::Dit && finetune.is_none() {
        if resume {
            ensure!(saved.as_ref().and_then(|saved| saved.vae.as_ref())
                .is_some_and(|vae| vae.model.adaptive.is_some()), "resume requires an adaptive DiT checkpoint");
        } else {
            let vae = vae_manifest.as_ref().context("DiT training requires --vae CHECKPOINT")?;
            ensure!(vae.stage == Stage::AdaptiveVae && vae.step > 0
                && vae.model.adaptive.as_ref().is_some_and(|routing| routing.timed_segments && routing.target_rate.is_some()),
                "DiT requires a trained timed adaptive VAE");
            ensure!(vae.corpus == corpus.fingerprint, "DiT and VAE corpus must match");
        }
    }
    let base_path = finetune
        .filter(|_| !resume)
        .map(|settings| {
            settings.base_checkpoint.as_deref().context(
                "set finetune.base_checkpoint to a trained run directory or checkpoint file",
            )
        })
        .transpose()?;
    let base = base_path.map(Archive::open).transpose()?;
    let base = base.as_ref().map(Archive::tensors).transpose()?;
    let base_manifest = base.as_ref().map(decode).transpose()?;
    let inherited = finetune.and_then(|_| base_manifest.as_ref().or(saved.as_ref()));
    let vocab_source = saved.as_ref().or(inherited);
    let corpus_tokens = corpus::fit_vocabulary(&corpus, &selection.splits)?;
    let (tokens, max_points, max_tokens) = if let Some(source) = vocab_source {
        ensure!(
            source.stage == stage && source.step > 0 && (stage != Stage::Dit || source.vae.is_some()),
            "fine-tuning requires a trained checkpoint of the selected stage"
        );
        ensure!(
            corpus.max_points <= source.max_points && corpus.max_tokens <= source.max_tokens,
            "personal corpus limits exceed the base checkpoint. Prepare it with data.max_points <= {} and data.max_tokens <= {}",
            source.max_points,
            source.max_tokens
        );
        log_aliases(&corpus, &selection.splits, &source.tokens, log)?;
        let (total, unknown) = corpus.unknown_symbols(&selection.splits, &source.tokens);
        let occurrences = unknown.iter().map(|(_, count)| count).sum::<usize>();
        log.line(format_args!("Vocabulary: {} checkpoint tokens | {} corpus tokens | {} unknown types / {} occurrences ({:.4}% of training tokens)",
            source.tokens.len(), corpus_tokens.len(), unknown.len(), occurrences,
            100. * occurrences as f64 / total.max(1) as f64))?;
        for (symbol, count) in &unknown {
            log.line(format_args!("  unknown training symbol {symbol:?}: {count} occurrences"))?;
        }
        for split in ["valid", "test"] {
            let (total, unknown) = corpus.unknown_symbols(&[split.into()], &source.tokens);
            if total > 0 {
                let occurrences = unknown.iter().map(|(_, count)| count).sum::<usize>();
                log.line(format_args!("  {split} vocabulary: {} unknown types / {occurrences}/{total} occurrences", unknown.len()))?;
                for (symbol, count) in &unknown { log.line(format_args!("    {symbol:?}: {count}"))?; }
            }
        }
        if stage == Stage::Dit && finetune.is_some() {
            ensure!(unknown.is_empty(), "DiT cannot learn new symbol IDs without changing checkpoint shapes; start a fresh DiT to expand vocabulary");
        } else if !unknown.is_empty() {
            log.line(format_args!("WARNING: new symbols map to <unk>; trajectories are retained, not discarded. Checkpoint vocabulary and tensor shapes are unchanged."))?;
        }
        (source.tokens.clone(), source.max_points, source.max_tokens)
    } else {
        log.line(format_args!("Vocabulary: {} newly fitted tokens (including pad and unk)", corpus_tokens.len()))?;
        (corpus_tokens, corpus.max_points, corpus.max_tokens)
    };
    let mut model =
        saved.as_ref().filter(|_| stage == Stage::Dit).or(inherited)
            .map_or_else(|| cfg.model(stage), |source| source.model.clone());
    model.dit_rope &= stage == Stage::Dit;
    if stage == Stage::Dit {
        if let Some(saved) = &saved {
            model.train_length_features = saved.model.train_length_features;
        }
        if model.train_length_features {
            log.line(format_args!("Length loss trains shared prompt features"))?;
        }
    }
    if vae_manifest.is_some() {
        model.latent = AdaptiveVae::diffusion_channels() as i64;
    }
    model.validate()?;
    ensure!(model.adaptive.is_some() == (stage == Stage::AdaptiveVae), "model family mismatch");
    if stage == Stage::AdaptiveVae {
        ensure!(max_points <= u16::MAX as usize, "adaptive VAE point counts must fit u16");
    }
    let mut optimizer = cfg.optimizer(stage).clone();
    let mut origin = None;
    if let (Some(settings), Some(saved)) = (finetune, &saved) {
        let saved_origin = saved
            .finetune
            .as_ref()
            .context("missing fine-tune provenance")?;
        ensure!(
            saved_origin.learning_rate_scale == settings.learning_rate_scale
                && saved.optimizer.decay_steps == settings.steps,
            "fine-tune resume requires the original steps and learning_rate_scale"
        );
        optimizer = saved.optimizer.clone();
        origin = Some(saved_origin.clone());
    } else if let (Some(settings), Some(source), Some(path)) = (finetune, &base_manifest, base_path)
    {
        optimizer = settings.optimizer(&source.optimizer);
        origin = Some(FinetuneOrigin {
            checkpoint: last(path),
            step: source.step,
            learning_rate_scale: settings.learning_rate_scale,
        });
    }
    if let Some(origin) = &origin {
        log.line(format_args!(
            "Base {} {} at step {}  LR scale {}",
            stage.name(), origin.checkpoint.display(),
            origin.step,
            origin.learning_rate_scale
        ))?;
    }
    let mut manifest = Manifest {
        version: VERSION,
        stage,
        step: 0,
        corpus: corpus.fingerprint,
        relast_version: corpus.relast_version,
        max_points,
        max_tokens,
        tokens,
        model,
        optimizer,
        dit_adamw: stage == Stage::Dit,
        vae: vae_manifest.as_ref().map(|vae| VaeMetadata {
            model: vae.model.clone(),
            tokens: vae.tokens.clone(),
        }).or_else(|| inherited.and_then(|source| source.vae.clone())),
        finetune: origin,
        selection,
        batch_size,
        accumulation_steps,
        migrations: Vec::new(),
    };
    if let Some(saved) = saved {
        if stage == Stage::AdaptiveVae {
            ensure!(
                saved.model.adaptive.as_ref().is_some_and(|routing| routing.target_rate.is_some() && routing.timed_segments),
                "this checkpoint predates the timed compression format; start a fresh adaptive VAE run"
            );
        }
        ensure!(
            saved.corpus == manifest.corpus,
            "corpus changed; use model <vae|dit> migrate RUN --sets NAME[,NAME...]"
        );
        ensure!(saved.max_points == manifest.max_points && saved.max_tokens == manifest.max_tokens, "checkpoint point/token limits changed");
        manifest.migrations = saved.migrations;
        if let Some(vae) = saved.vae {
            manifest.model.latent = if vae.model.adaptive.is_some() {
                AdaptiveVae::diffusion_channels() as i64
            } else {
                vae.model.latent
            };
            manifest.vae = Some(vae);
        }
        ensure!(
            saved.stage == stage
                && saved.tokens == manifest.tokens
                && saved.selection == manifest.selection
                && saved.model == manifest.model
                && saved.batch_size == manifest.batch_size
                && saved.accumulation_steps == accumulation_steps
                && saved.dit_adamw == manifest.dit_adamw,
            "resume requires the original corpus, data selection, model, batch size, accumulation, seed, and optimizer settings"
        );
        manifest.step = saved.step;
        manifest.optimizer =
            saved
                .optimizer
                .resume_config(&manifest.optimizer, manifest.dit_adamw, saved.step)?;
    } else {
        manifest.optimizer = manifest.optimizer.fresh_config(manifest.dit_adamw)?;
    }
    if let Some(extension) = &manifest.optimizer.decay_extension
        && let Some(anchor) = &extension.anchor
    {
        log.line(format_args!(
            "LR decay: anchor update {} factor {:.8}; end update {} factor {:.8}",
            anchor.step, anchor.factor, extension.end_step, extension.min_lr_factor
        ))?;
    }
    log.line(format_args!("Progress: saved step {} | target {} | remaining {}", manifest.step,
        limit.map_or_else(|| "unlimited".into(), |n| n.to_string()),
        limit.map_or_else(|| "unlimited".into(), |n| n.saturating_sub(manifest.step).to_string())))?;
    if limit.is_some_and(|limit| manifest.step >= limit) {
        return log.line(format_args!("Run already reached step {}.", manifest.step));
    }
    let frozen_archive = if stage == Stage::Dit {
        Some(previous.as_ref().or(base.as_ref()).or(vae_archive.as_ref()).context("DiT requires a VAE checkpoint")?)
    } else {
        None
    };
    let make_source = || {
        BatchSource::new(
            &data.database,
            &manifest.selection.splits,
            batch_size,
            training.seed,
            &manifest.tokens,
            data.train_fraction,
            data.train_max_examples,
        )
    };
    let mut source = make_source()?;
    let mut valid = if training.validate_every != 0 && corpus.accepted.contains_key("valid") {
        Some(BatchSource::new(
            &data.database,
            &["valid".into()],
            batch_size,
            training.seed,
            &manifest.tokens,
            1.,
            None,
        )?)
    } else {
        None
    };
    // All additional reporting is CPU-only and happens before GPU setup.
    let effective_batch = batch_size * accumulation_steps;
    let batches_per_epoch = source.batches();
    let updates_per_epoch = batches_per_epoch as f64 / accumulation_steps as f64;
    let remaining = limit.map(|target| target.saturating_sub(manifest.step));
    log.line(format_args!("=== TRAINING PLAN | {} ===", stage.name()))?;
    log.line(format_args!("Selected samples: {} train ({} batches/epoch) | {} validation | {} checkpoint token IDs",
        source.len(), batches_per_epoch, valid.as_ref().map_or(0, BatchSource::len), manifest.tokens.len()))?;
    log.line(format_args!("Batch: {} microbatch × {} accumulation = {} maximum samples/update | {:.2} updates/epoch",
        batch_size, accumulation_steps, effective_batch, updates_per_epoch))?;
    log.line(format_args!("Model: width {} | latent {} | layers {} | heads {} | limits {} points / {} nodes",
        manifest.model.width, manifest.model.latent, manifest.model.layers, manifest.model.heads, manifest.max_points, manifest.max_tokens))?;
    if let Some(remaining) = remaining {
        log.line(format_args!("Remaining: {remaining} updates | approximately {:.2} epochs | at most {} sample presentations",
            remaining as f64 / updates_per_epoch, (remaining as u128) * (effective_batch as u128)))?;
    }
    log.line(format_args!("Intervals: metrics every {} | checkpoint every {} | validation every {} (0 disables) | profiling every {} / detail {}",
        training.log_every, training.save_every, training.validate_every, training.profile_every, training.profile_detail_every))?;
    let mut runtime_config = cfg.runtime.clone();
    runtime_config.precision = match stage {
        Stage::FixedRateVae => unreachable!(),
        Stage::AdaptiveVae => cfg.adaptive_vae.training_precision,
        Stage::Dit => runtime_config.precision,
    };
    let gpu = device_for(&runtime_config)?;
    gpu.apply_vram_limit(&runtime_config)?;
    let device = gpu.device.clone().autodiff();
    seed(&device, training.seed, 0);
    let weights = Parameters::new(previous.as_ref().or(base.as_ref()), "model", &device);
    Net::load(
        &ModelWeights::new(&weights, false, false),
        &manifest,
        &gpu.device,
    )?;
    let mut optimizer = Optimizer::new(
        &weights,
        manifest.optimizer.clone(),
        manifest.dit_adamw,
        previous.as_ref(),
    )?;
    let mut frozen = frozen_archive
        .map(|archive| FrozenVae::load(archive, &manifest, &device))
        .transpose()?;
    log.line(format_args!(
        "{}  {}  {} expressions  batch {} × {}  step {}  {}",
        stage.name(),
        gpu.description(),
        source.len(),
        batch_size,
        accumulation_steps,
        manifest.step,
        if manifest.optimizer.full_adamw {
            "AdamW"
        } else if manifest.dit_adamw {
            "Muon + AdamW"
        } else {
            "Muon + RMSprop"
        }
    ))?;
    catch_interrupts()?;
    if vae_archive.is_some() && !dit.standardize_latents {
        log.line(format_args!("DiT normalization: disabled (raw VAE latents)"))?;
    }
    if vae_archive.is_some() && dit.standardize_latents
        && let Some(frozen) = &mut frozen
    {
        // Fit statistics independently of the DiT microbatch size.
        let mut calibration = BatchSource::new(
            &data.database,
            &manifest.selection.splits,
            128,
            manifest.selection.seed,
            &manifest.tokens,
            manifest.selection.fraction,
            manifest.selection.max_examples,
        )?;
        frozen.fit_stats(&mut calibration, &device, log)?;
    }
    let mut train_cache = None;
    let mut valid_cache = None;
    if dit.cache_latents
        && let (Some(frozen), Some(archive)) = (&frozen, frozen_archive)
    {
        let keys = cache_keys(&manifest, archive, cfg, frozen)?;
        let channels = manifest.model.latent as usize;
        let mut prepare = |source: &mut BatchSource| -> Result<LatentCache> {
            let key = keys
                .iter()
                .find(|key| LatentCache::path(run, key, source).exists())
                .unwrap_or(&keys[0]);
            // Cache records are keyed by example ID, not by training batch.
            // Only the frozen, small VAE runs here; avoid thousands of tiny GPU calls.
            let path = source.with_batch_size(batch_size.max(128), |source| {
                LatentCache::prepare(
                    run,
                    key,
                    source,
                    &device,
                    channels,
                    |ink| frozen.encode(ink),
                    || STOP.load(Ordering::Relaxed),
                    log,
                )
            })?;
            LatentCache::open(&path, channels)
        };
        train_cache = Some(prepare(&mut source)?);
        if let Some(valid) = &mut valid {
            valid_cache = Some(prepare(valid)?);
        }
    }
    let prefetch = if depth > 0 {
        let first = manifest
            .step
            .checked_mul(accumulation_steps)
            .context("prefetch index overflow")?;
        let mut source = make_source()?;
        let device = gpu.device.clone();
        let pin = stage == Stage::Dit && dit.pin_prefetched_batches;
        let cache = train_cache.take();
        let mut ordered = Vec::new().into_iter();
        Some(Prefetch::new(first, depth, move |slot| {
            let index = if pack == 1 {
                slot
            } else {
                if ordered.len() == 0 {
                    let end = slot
                        .checked_add(accumulation_steps)
                        .context("prefetch index overflow")?;
                    ordered = packed_batch_order(&mut source, cache.as_ref(), slot..end, pack)?
                        .into_iter();
                }
                ordered.next().expect("planned batch")
            };
            let batch = if let Some(cache) = &cache {
                cache
                    .batch(&source.batch_ids(index, true), &device, pin)
                    .map(Batch::Latent)
            } else {
                load_ink_batch(&mut source, index, &device, true, pin, stage == Stage::AdaptiveVae)
            }?;
            Ok((index, batch))
        }))
    } else {
        None
    };
    let mut saved_step = manifest.step;
    let mut tables = TableCache::default();
    let mut graph = PackedReplay::default();
    log.line(format_args!("Training execution: microbatch pack {pack}, HIP graph enabled {hip_graph}"))?;
    if stage == Stage::AdaptiveVae && cfg.adaptive_vae.device_packing {
        log.line(format_args!("VAE routing: device packing"))?;
    }
    log.line(format_args!("=== TRAINING | periodic metrics only ==="))?;
    let mut start = Instant::now();
    let mut examples = 0;
    while !STOP.load(Ordering::Relaxed) && limit.is_none_or(|limit| manifest.step < limit) {
        let step = manifest.step;
        let update = step
            .checked_add(1)
            .context("training update index overflow")?;
        let end = update
            .checked_mul(accumulation_steps)
            .context("training batch index overflow")?;
        let batches = end - accumulation_steps..end;
        let rows = if source.len().is_multiple_of(batch_size) {
            batch_size * accumulation_steps
        } else {
            batches.clone().map(|i| source.batch_len(i, true)).sum()
        };
        let report = update == 1 || update.is_multiple_of(training.log_every);
        let detail = training.profile_detail_every != 0
            && update.is_multiple_of(training.profile_detail_every);
        let profile = detail || (training.profile_every != 0 && update.is_multiple_of(training.profile_every));
        let profile_wall = Instant::now();
        let mut metrics = Metrics::default();
        let mut elapsed = [0.; 4];
        if profile {
            graph.discard();
            device.sync()?;
        }
        let profile_start = Instant::now();
        if detail {
            timing::begin(&device);
        }
        let mut profile_shapes = Vec::new();
        let compute = ModelWeights::new(&weights, true, gpu.bf16);
        let mut net = None;
        let mut gradients = BTreeMap::new();
        let ordered = (pack > 1 && prefetch.is_none())
            .then(|| packed_batch_order(&mut source, train_cache.as_ref(), batches.clone(), pack))
            .transpose()?;
        let mut load_batch = |slot| -> Result<(usize, Batch)> {
            if let Some(prefetch) = &prefetch {
                return prefetch.next(slot);
            }
            let index = ordered
                .as_ref()
                .map_or(slot, |order| order[slot - batches.start]);
            let batch = if let Some(cache) = &train_cache {
                Batch::Latent(cache.batch(&source.batch_ids(index, true), &device, false)?)
            } else {
                load_ink_batch(&mut source, index, &device, true, false, stage == Stage::AdaptiveVae)?
            };
            Ok((index, batch))
        };
        let replay = hip_graph && !profile;
        for start in batches.clone().step_by(pack) {
            let pack_size = pack.min(batches.end - start);
            let more_packs = start + pack_size < batches.end;
            let mut at = Instant::now();
            let (loss, weight) = if pack_size == 1 {
                if replay {
                    graph.discard();
                }
                let (index, batch) = load_batch(start)?;
                at = profile_boundary(profile, &device, at, &mut elapsed[0])?;
                seed(&device, training.seed, index + 1);
                let (loss, count, _) = Net::for_update(&mut net, &compute, &manifest, &device)?.loss(
                    batch,
                    frozen.as_ref(),
                    step,
                    true,
                    cfg.adaptive_vae.device_packing,
                    &device,
                    &mut tables,
                )?;
                (loss, count as f64 / rows as f64)
            } else {
                let batches = (start..start + pack_size)
                    .map(&mut load_batch)
                    .collect::<Result<Vec<_>>>()?;
                at = profile_boundary(profile, &device, at, &mut elapsed[0])?;
                let mut groups = Vec::with_capacity(pack_size);
                let inputs = timing::measure("input_pack", || Inputs::pack(
                    batches
                        .into_iter()
                        .map(|(index, batch)| {
                            let Batch::Latent(batch) = batch else {
                                unreachable!("packed training requires cached latents");
                            };
                            groups.push(batch.clean.dims()[0]);
                            seed(&device, training.seed, index + 1);
                            dit_inputs(
                                batch,
                                true,
                                &device,
                                manifest.model.diffusion_timesteps as usize,
                                manifest.model.condition_dropout,
                                frozen.as_ref().is_some_and(FrozenVae::adaptive),
                            )
                        })
                        .collect(),
                ));
                if profile {
                    let [batch, latent, _] = inputs.clean.dims();
                    profile_shapes.push(format!("{batch}x{latent}x{}", inputs.tree.dims()[1]));
                }
                let inputs = if replay {
                    graph.prepare_inputs(inputs, &groups, rows, log)?
                } else {
                    inputs
                };
                if detail && net.is_none() {
                    timing::measure("model_load", || Net::for_update(&mut net, &compute, &manifest, &device).map(|_| ()))?;
                }
                let table = tables.get(&inputs, || {
                    let Net::Dit(dit) = Net::for_update(&mut net, &compute, &manifest, &device)?
                    else {
                        unreachable!("packed training requires a DiT model");
                    };
                    Ok(dit)
                })?;
                if replay {
                    let model = hip_graph::Model {
                        weights: &weights,
                        config: &manifest.model,
                        vocabulary: manifest.tokens.len(),
                        device: &device,
                        bf16: gpu.bf16,
                    };
                    if let Some((loss, next)) = graph.run(
                        &model,
                        &inputs,
                        &table,
                        &groups,
                        rows,
                        report,
                        more_packs,
                        prefetch.as_ref(),
                        log,
                    )? {
                        if let Some(loss) = loss {
                            metrics.add(&loss, 1.);
                        }
                        merge_gradients(&mut gradients, compute.finish());
                        merge_gradients(&mut gradients, next);
                        continue;
                    }
                }
                let Net::Dit(dit_model) = Net::for_update(&mut net, &compute, &manifest, &device)?
                else {
                    unreachable!("packed training requires a DiT model");
                };
                (passes::forward_packed(dit_model, &inputs, &table, &groups, rows), 1.)
            };
            at = profile_boundary(profile, &device, at, &mut elapsed[1])?;
            if report {
                timing::measure("metrics", || metrics.add(&loss, weight));
            }
            passes::backward(&compute, loss, weight);
            if !gradients.is_empty() {
                merge_gradients(&mut gradients, compute.finish());
            }
            profile_boundary(profile, &device, at, &mut elapsed[2])?;
        }
        let at = Instant::now();
        let grads = timing::measure("gradient_unpack", || if gradients.is_empty() {
            compute.finish()
        } else {
            gradients
        });
        drop(net);
        drop(compute);
        let (norm, metric_data) = update::apply(
            &mut optimizer, &weights, grads, &mut metrics, step, update, graph.fixed_weights(),
        )?;
        profile_boundary(profile, &device, at, &mut elapsed[3])?;
        let profile_ms = profile_start.elapsed().as_secs_f64() * 1000.;
        let profile_wall_ms = profile_wall.elapsed().as_secs_f64() * 1000.;
        let detail_line = if detail { Some(timing::finish()?) } else { None };
        manifest.step = update;
        examples += rows;
        if let Some(values) = metric_data {
            let report = metrics.format(values, 1.)?;
            log.line(format_args!(
                "step {:>8}  {:>7.1} expr/s  {report}  grad {norm:.5}",
                manifest.step,
                examples as f64 / start.elapsed().as_secs_f64().max(0.001)
            ))?;
            start = Instant::now();
            examples = 0;
        }
        if profile {
            let [batch, forward, backward, optimizer] = elapsed;
            let total: f64 = elapsed.into_iter().sum();
            log.line(format_args!("profile step {update} (ms, synchronized)  total {total:.2}  rows {rows}  microbatches {accumulation_steps}  pack {pack}  batch_wait {batch:.2}  forward {forward:.2}  backward {backward:.2}  optimizer {optimizer:.2}  wall {profile_ms:.2}  pre_sync {:.2}  unaccounted {:.2}  shapes {}", profile_wall_ms - profile_ms, profile_ms - total, profile_shapes.join(",")))?;
        }
        if let Some(detail_line) = detail_line {
            log.line(format_args!("profile detail {update} (synchronized, nested spans; ms/count)  {detail_line}"))?;
        }
        if hip_graph && (update.is_multiple_of(100) || update == 1) {
            graph.report(log)?;
        }
        let sample_due = stage == Stage::Dit
            && dit.sampling.every != 0
            && update.is_multiple_of(dit.sampling.every)
            && !STOP.load(Ordering::Relaxed);
        if update.is_multiple_of(training.save_every) || sample_due {
            save(
                &latest,
                &manifest,
                &weights,
                &optimizer,
                frozen.as_ref(),
                log,
            )?;
            saved_step = update;
        }
        if let Some(valid) = &mut valid
            && update.is_multiple_of(training.validate_every)
            && !STOP.load(Ordering::Relaxed)
        {
            graph.discard();
            let at = Instant::now();
            let compute = ModelWeights::new(&weights, false, gpu.bf16);
            let net = Net::load(&compute, &manifest, &gpu.device)?;
            let frozen = if let Some(vae) = &frozen {
                Some(vae.inference(&manifest, &gpu.device)?)
            } else {
                None
            };
            let metrics = validation(
                &net,
                frozen.as_ref(),
                valid,
                if stage == Stage::Dit && manifest.model.width >= 768 {
                    // Gradient accumulation should not shrink validation to a few dozen examples.
                    training.validation_batches.max(1024_usize.div_ceil(batch_size))
                } else {
                    training.validation_batches
                },
                update,
                cfg.evaluation.seed,
                valid_cache.as_ref(),
                &gpu.device,
            )?;
            log.line(format_args!(
                "valid {update:>7}  {metrics}  validation_ms {:.1}",
                at.elapsed().as_secs_f64() * 1000.
            ))?;
        }
        if sample_due
            && !STOP.load(Ordering::Relaxed)
            && let Some(frozen) = &frozen
        {
            graph.discard();
            let result = (|| {
                let compute = ModelWeights::new(&weights, false, gpu.bf16);
                let Net::Dit(model) = Net::load(&compute, &manifest, &gpu.device)? else {
                    unreachable!()
                };
                let frozen = frozen.inference(&manifest, &gpu.device)?;
                sample_progress(
                    run,
                    &dit.sampling,
                    &manifest,
                    &model,
                    &frozen,
                    &gpu.device,
                    log,
                )
            })();
            if let Err(error) = result {
                log.line(format_args!("samples {update:>7}  failed: {error:#}"))?;
            }
        }
    }
    if manifest.step != saved_step {
        save(
            &latest,
            &manifest,
            &weights,
            &optimizer,
            frozen.as_ref(),
            log,
        )?;
    }
    Ok(())
}

fn merge_gradients(total: &mut hip_graph::Gradients, next: hip_graph::Gradients) {
    if total.is_empty() {
        *total = next;
        return;
    }
    for (name, gradient) in next {
        let gradient = match total.remove(&name) {
            Some(previous) => previous + gradient,
            None => gradient,
        };
        total.insert(name, gradient);
    }
}

fn profile_boundary(
    enabled: bool,
    device: &Device,
    at: Instant,
    elapsed: &mut f64,
) -> Result<Instant> {
    if enabled {
        device.sync()?;
        *elapsed += at.elapsed().as_secs_f64() * 1000.;
        Ok(Instant::now())
    } else {
        Ok(at)
    }
}

pub fn evaluate_adaptive(cfg: &Config, cpu: bool) -> Result<()> {
    let eval = &cfg.evaluation;
    ensure!(
        ["valid", "test"].contains(&eval.split.as_str()),
        "evaluation.split must be valid or test"
    );
    ensure!(
        eval.batch_size > 0 && eval.max_batches != Some(0),
        "evaluation batch limits must be positive"
    );
    let checkpoint = eval.checkpoint.as_deref().context("expected an adaptive VAE checkpoint path")?;
    let archive = Archive::open(checkpoint)?;
    let archive = archive.tensors()?;
    let manifest = decode(&archive)?;
    ensure!(manifest.stage == Stage::AdaptiveVae, "expected an adaptive VAE checkpoint; legacy VAE execution is retired");
    let corpus = corpus::metadata(&cfg.data.database)?;
    ensure!(
        corpus.fingerprint == manifest.corpus,
        "evaluation corpus differs from the checkpoint"
    );
    let mut runtime = cfg.runtime.clone();
    runtime.precision = cfg.adaptive_vae.training_precision;
    let gpu = adaptive_device(cpu, &runtime)?;
    gpu.apply_vram_limit(&runtime)?;
    let weights = Parameters::new(Some(&archive), "model", &gpu.device);
    let compute = ModelWeights::new(&weights, false, gpu.bf16);
    let Net::Adaptive(net) = Net::load(&compute, &manifest, &gpu.device)? else {
        unreachable!("adaptive checkpoint already checked");
    };
    let mut source = BatchSource::new(
        &cfg.data.database,
        std::slice::from_ref(&eval.split),
        eval.batch_size,
        eval.seed,
        &manifest.tokens,
        1.,
        None,
    )?;
    let available = source.batches();
    let batches = eval.max_batches.unwrap_or(available).min(available);
    let mut metrics = Metrics::default();
    let mut long_metrics = Metrics::default();
    let mut allocation = BTreeMap::<usize, Vec<Allocation>>::new();
    let mut examples = 0;
    let mut long_examples = 0;
    for i in 0..batches {
        let index = (2 * i + 1) * available / (2 * batches);
        let ink = source.stroke_batch(index, &gpu.device, false)?;
        let [rows, width, _] = ink.dims();
        let (loss, counts) = net.evaluate(ink.clone(), manifest.step)?;
        metrics.add(&loss, rows as f64);
        if index >= available * 3 / 4 {
            long_metrics.add(&loss, rows as f64);
            long_examples += rows;
        }
        examples += rows;
        let input = ink.try_into_data_as::<f32>()?;
        for (row, tokens) in input.as_slice::<f32>()?.chunks_exact(width * 4).zip(counts) {
            let (points, _) = row.as_chunks::<4>();
            let length = points.partition_point(|point| point[3] != 0.);
            let sample = Allocation::new(&points[..length], tokens);
            allocation.entry(length).or_default().push(sample);
        }
    }
    let metrics = metrics.text(examples as f64)?;
    crate::term_out!("{}  step {}  {metrics}", eval.split, manifest.step);
    if long_examples > 0 {
        let metrics = long_metrics.text(long_examples as f64)?;
        crate::term_out!("{}  longest point-count batches ({long_examples} examples)  {metrics}", eval.split);
    }
    report_allocation(&mut allocation, "pen lifts", |row| row.pen_lifts as f32);
    report_allocation(&mut allocation, "within-stroke turning", |row| row.turning);
    Ok(())
}

struct Allocation {
    tokens: usize,
    pen_lifts: usize,
    turning: f32,
}

impl Allocation {
    fn new(points: &[[f32; 4]], tokens: usize) -> Self {
        let pen_lifts = points.iter().skip(1).filter(|point| point[2] != 0.).count();
        let turning = points
            .windows(3)
            .filter(|triple| triple[1][2] == 0. && triple[2][2] == 0.)
            .map(|triple| {
                let [a, b, c] = triple else { unreachable!() };
                let (ux, uy) = (b[0] - a[0], b[1] - a[1]);
                let (vx, vy) = (c[0] - b[0], c[1] - b[1]);
                (ux * vy - uy * vx).abs().atan2(ux * vx + uy * vy)
            })
            .sum();
        Self { tokens, pen_lifts, turning }
    }
}

fn report_allocation(
    by_points: &mut BTreeMap<usize, Vec<Allocation>>,
    label: &str,
    score: impl Fn(&Allocation) -> f32,
) {
    let (mut pairs, mut low_tokens, mut high_tokens) = (0, 0, 0);
    for rows in by_points.values_mut().filter(|rows| rows.len() >= 6) {
        rows.sort_by(|a, b| score(a).total_cmp(&score(b)));
        let size = rows.len() / 3;
        let (low, high) = (&rows[..size], &rows[rows.len() - size..]);
        if score(&low[size - 1]) >= score(&high[0]) {
            continue;
        }
        pairs += size;
        low_tokens += low.iter().map(|row| row.tokens).sum::<usize>();
        high_tokens += high.iter().map(|row| row.tokens).sum::<usize>();
    }
    if pairs > 0 {
        crate::term_out!(
            "Matched point counts, {label}: {pairs} examples per group | low {:.2} tokens | high {:.2} tokens",
            low_tokens as f64 / pairs as f64, high_tokens as f64 / pairs as f64,
        );
    }
}

pub fn export_inference(source: &Path, output: &Path) -> Result<()> {
    let archive = Archive::open(source)?;
    let tensors = archive.tensors()?;
    let manifest = decode(&tensors)?;
    ensure!(
        manifest.stage == Stage::Dit && manifest.step > 0 && manifest.vae.is_some(),
        "export requires a trained DiT with an embedded VAE"
    );
    tensors.tensor("latent.mean")?;
    tensors.tensor("latent.std")?;
    let inference = sampling::InferenceManifest::read(&tensors)?;
    checkpoint::export_inference(output, &tensors, &serde_json::to_vec(&inference)?)
}

fn sample_progress(
    run: &Path,
    config: &DitSampling,
    manifest: &Manifest,
    dit: &MathDit,
    frozen: &FrozenVae<'_>,
    device: &Device,
    log: &mut RunLog,
) -> Result<()> {
    let step = manifest.step;
    let directory = run.join("samples").join(format!("step-{step:07}"));
    let vocab = relast::encoding_vocabulary(&manifest.tokens);
    let start = Instant::now();
    let mut saved = 0;
    for (index, latex) in config.expressions.iter().enumerate() {
        let prompt = relast::parse(latex)
            .and_then(|rows| sample_prompt(latex, &rows, &vocab, manifest.max_tokens));
        let prompt = match prompt {
            Ok(prompt) => prompt,
            Err(error) => {
                log.line(format_args!("samples {step:>7}  {latex:?}: {error:#}"))?;
                continue;
            }
        };
        for &guidance in &config.guidance {
            if STOP.load(Ordering::Relaxed) {
                return Ok(());
            }
            let svg = directory.join(format!("{:02}-guidance-{guidance}.svg", index + 1));
            if svg.exists() {
                continue;
            }
            let request = SampleRequest {
                seed: Some(config.seed),
                steps: config.steps,
                guidance,
                length_variation: 0.,
                ..SampleRequest::default()
            };
            match render_sample(
                &prompt, &request, &svg, manifest.max_points, dit,
                frozen.decoder(), device,
            ) {
                Ok(_) => saved += 1,
                Err(error) => log.line(format_args!(
                    "samples {step:>7}  {}: {error:#}",
                    svg.display()
                ))?,
            }
        }
    }
    log.line(format_args!(
        "samples {step:>7}  saved {saved} to {}  sample_ms {:.1}",
        directory.display(),
        start.elapsed().as_secs_f64() * 1000.
    ))
}
