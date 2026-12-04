use std::{
    collections::{BTreeMap, HashMap},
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
    tensor::{Distribution, Transaction, activation},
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
        dit::{Inputs, MathDit, SampleOptions, TableCache},
        vae::MathVae,
    },
    optim::{Optimizer, OptimizerConfig},
    relast, render,
    run_log::RunLog,
    runtime::{self, Gpu},
};

const VERSION: usize = 1;

mod passes;
pub(crate) mod timing;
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
    Ok(manifest)
}

struct FrozenVae<'a> {
    model: MathVae,
    weights: Parameters<'a>,
    mean: Tensor<1>,
    std: Tensor<1>,
}

impl<'a> FrozenVae<'a> {
    fn load(
        archive: &'a SafeTensors<'a>,
        manifest: &Manifest,
        device: &Device,
        statistics: Option<(&mut BatchSource, usize, f64)>,
    ) -> Result<Self> {
        let metadata = manifest
            .vae
            .as_ref()
            .context("DiT checkpoint is missing VAE metadata")?;
        metadata.model.validate()?;
        ensure!(
            metadata.model.latent == manifest.model.latent,
            "VAE and DiT latent dimensions differ"
        );
        let prefix = if statistics.is_some() { "model" } else { "vae" };
        let weights = Parameters::new(Some(archive), prefix, device);
        let model = MathVae::load(
            &ModelWeights::new(&weights, false, false),
            &metadata.model,
            metadata.tokens.len(),
            device,
        )?;
        let channels = metadata.model.latent as usize;
        let (mean, std) = if let Some((source, limit, floor)) = statistics {
            latent_stats(&model, source, channels, device, limit, floor)?
        } else {
            (
                checkpoint::float(archive, "latent.mean", [channels], device)?,
                checkpoint::float(archive, "latent.std", [channels], device)?,
            )
        };
        Ok(Self {
            model,
            weights,
            mean,
            std,
        })
    }

    fn encode(&self, ink: Tensor<3>) -> (Tensor<3>, Tensor<2, Bool>) {
        let (mean, _, valid) = self.model.encode(ink);
        let clean = (mean - self.mean.clone().unsqueeze::<3>()) / self.std.clone().unsqueeze::<3>();
        (clean * valid.clone().float().unsqueeze_dim::<3>(2), valid)
    }

    fn inference(&self, manifest: &Manifest, device: &Device) -> Result<FrozenVae<'static>> {
        let weights = self.weights.inference();
        let metadata = manifest.vae.as_ref().context("missing VAE metadata")?;
        let model = MathVae::load(
            &ModelWeights::new(&weights, false, false),
            &metadata.model,
            metadata.tokens.len(),
            device,
        )?;
        Ok(FrozenVae {
            model,
            weights,
            mean: self.mean.clone().without_autodiff(),
            std: self.std.clone().without_autodiff(),
        })
    }
}

fn latent_stats(
    model: &MathVae,
    source: &mut BatchSource,
    channels: usize,
    device: &Device,
    limit: usize,
    floor: f64,
) -> Result<(Tensor<1>, Tensor<1>)> {
    let batches = source.batches().min(limit);
    ensure!(batches > 0, "no batches available for latent statistics");
    let mut total = Tensor::zeros([channels], device);
    let mut square = Tensor::zeros([channels], device);
    let mut count = Tensor::zeros([1], device);
    for i in 0..batches {
        let (ink, _, _) = source.batch(i * source.batches() / batches, device, false)?;
        let (mean, _, valid) = model.encode(ink);
        total = total + mean.clone().sum_dim(0).sum_dim(1).reshape([channels]);
        square = square + mean.square().sum_dim(0).sum_dim(1).reshape([channels]);
        count = count + valid.float().sum();
    }
    let mean = total / count.clone();
    let std = (square / count - mean.clone().square())
        .clamp_min(floor * floor)
        .sqrt();
    Ok((mean, std))
}

enum Net {
    Vae(Box<MathVae>),
    Dit(Box<MathDit>),
}

enum Batch {
    Ink(InkBatch),
    Latent(LatentBatch),
}

impl Net {
    fn load(weights: &ModelWeights<'_, '_>, manifest: &Manifest, device: &Device) -> Result<Self> {
        let (cfg, vocab) = (&manifest.model, manifest.tokens.len());
        Ok(match manifest.stage {
            Stage::Vae => Self::Vae(Box::new(MathVae::load(weights, cfg, vocab, device)?)),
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
        device: &Device,
        tables: &mut TableCache,
    ) -> (Loss, usize) {
        let Self::Dit(net) = self else {
            let (Self::Vae(net), Batch::Ink((ink, tree, _))) = (self, batch) else {
                unreachable!()
            };
            let rows = ink.dims()[0];
            return (net.loss(ink, tree, train, step), rows);
        };
        let vae = frozen.expect("DiT requires the frozen VAE");
        let (clean, valid, tree, counts, point_counts) = match batch {
            Batch::Ink((ink, tree, counts)) => {
                let points = ink.clone().select_dim::<2>(2, 3).sum_dim(1).squeeze_dim(1);
                let (clean, valid) = vae.encode(ink);
                (clean, valid, tree, counts, points)
            }
            Batch::Latent(batch) => (
                batch.clean,
                batch.valid,
                batch.tree,
                batch.count,
                batch.points,
            ),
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
        );
        let inputs = if train { inputs.bucketed() } else { inputs };
        let table = tables.get(&inputs, || Ok(net)).expect("loaded DiT model");
        let out = net.forward(&inputs, &table);
        let loss = Loss {
            total: out.total,
            metrics: vec![("diffusion", out.diffusion), ("length_nll", out.length_nll)],
        };
        (loss, rows)
    }
}

fn dit_inputs(
    batch: LatentBatch,
    train: bool,
    device: &Device,
    diffusion_steps: usize,
    condition_dropout: f64,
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
    Inputs {
        clean: batch.clean,
        valid: batch.valid,
        tree: batch.tree,
        counts: batch.count,
        point_counts: batch.points,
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
    gpu: &Gpu,
    cfg: &Config,
    resume: bool,
    frozen: &FrozenVae<'_>,
) -> Result<Vec<String>> {
    let mut digest = Sha256::new();
    digest.update(serde_json::to_vec(&(
        &manifest.corpus,
        &manifest.tokens,
        &manifest.vae,
        &manifest.model,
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
    if resume {
        digest.update(gpu.legacy_cache_description(cfg.runtime.fast_fp32_matmul));
        keys.push(hash_cache_tensors(digest, archive, true, read_stats)?);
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
    let mut tables = TableCache::default();
    let batches = max_batches.min(source.batches());
    for i in 0..batches {
        let index = i * source.batches() / batches;
        seed(device, base_seed, index + 1);
        let batch = if let Some(cache) = cache {
            Batch::Latent(cache.batch(&source.batch_ids(index, false), device, false)?)
        } else {
            Batch::Ink(source.batch(index, device, false)?)
        };
        let (loss, _) = net.loss(
            batch,
            frozen,
            step,
            false,
            device,
            &mut tables,
        );
        metrics.add(&loss, 1.);
    }
    metrics.text(batches as f64)
}

pub fn train(cfg: &Config, stage: Stage, resume: bool) -> Result<()> {
    train_run(cfg, stage, resume, None)
}

pub fn finetune(mut cfg: Config, resume: bool) -> Result<()> {
    let settings = cfg
        .finetune
        .take()
        .context("add a [finetune] table to your config")?;
    cfg.dit.training = settings.training()?;
    train_run(&cfg, Stage::Dit, resume, Some(&settings))
}

/// Explicit checkpoint branching for either stage; preserve the configured GPU execution settings.
pub fn finetune_stage(mut cfg: Config, stage: Stage, settings: Finetune, resume: bool) -> Result<()> {
    settings.training()?;
    let training = match stage {
        Stage::Vae => &mut cfg.vae.training,
        Stage::Dit => &mut cfg.dit.training,
    };
    training.run = Some(settings.run.clone());
    training.steps = Some(settings.steps);
    training.batch_size = settings.batch_size;
    training.seed = settings.seed;
    training.save_every = settings.save_every;
    training.validate_every = settings.validate_every;
    train_run(&cfg, stage, resume, Some(&settings))
}

/// Recover the exact immutable union used by a run, without asking the caller
/// to repeat the original --sets. Legacy checkpoints use the configured database.
pub fn resume_corpus(cfg: &Config, run: &Path) -> Result<Option<PathBuf>> {
    let archive = Archive::open(run)?;
    let saved = decode(&archive.tensors()?)?;
    if corpus::metadata(&cfg.data.database).is_ok_and(|meta| meta.fingerprint == saved.corpus) {
        return Ok(None);
    }
    ensure!(saved.corpus.len() == 64 && saved.corpus.bytes().all(|b| b.is_ascii_hexdigit()), "invalid checkpoint corpus fingerprint");
    // Existing checkpoints can still reference the old MathWriting database
    // even after the raw archives and converted datasets have been reorganized.
    for candidate in [
        cfg.data.dataset_dir.join("mathwriting.sqlite"),
        cfg.data.dataset_dir.join("mathwriting").join("mathwriting.sqlite"),
        PathBuf::from("data/mathwriting.sqlite"),
    ] {
        if candidate != cfg.data.database
            && corpus::metadata(&candidate).is_ok_and(|meta| meta.fingerprint == saved.corpus)
        {
            return Ok(Some(candidate));
        }
    }
    let filename = format!("union-{}.sqlite", saved.corpus);
    let path = [
        cfg.data.dataset_dir.join(".cache").join(&filename),
        cfg.data.dataset_dir.join("datasets").join(".cache").join(&filename),
        PathBuf::from("data/datasets/.cache").join(&filename),
    ].into_iter().find(|path| path.is_file())
        .context("checkpoint corpus is not cached; provide its original --sets or restore the legacy database")?;
    let meta = corpus::metadata(&path)?;
    ensure!(meta.fingerprint == saved.corpus, "checkpoint corpus cache is invalid");
    ensure!(!meta.datasets.is_empty() || !meta.archive.split(',').any(|name| name == "mathwriting"), "old MathWriting union may contain synthetic ink; use model <vae|dit> migrate RUN --sets mathwriting,... to use human-only data");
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
    log.line(format_args!("Next: model {} resume {}", stage.name(), run.display()))?;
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
pub fn resume_finetune(cfg: &Config, stage: Stage, run: &Path) -> Result<Option<Finetune>> {
    let archive = Archive::open(run)?;
    let saved = decode(&archive.tensors()?)?;
    ensure!(saved.stage == stage, "checkpoint stage does not match train command");
    Ok(saved.finetune.map(|origin| Finetune {
        base_checkpoint: Some(origin.checkpoint),
        run: run.to_owned(),
        steps: saved.optimizer.decay_steps,
        batch_size: saved.batch_size,
        seed: saved.selection.seed,
        learning_rate_scale: origin.learning_rate_scale,
        save_every: cfg.stage(stage).save_every,
        validate_every: cfg.stage(stage).validate_every,
    }))
}

fn train_run(cfg: &Config, stage: Stage, resume: bool, finetune: Option<&Finetune>) -> Result<()> {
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
    let result = train_on(cfg, stage, resume, finetune, &mut log, runtime::rocm);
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
    let limit = training.step_limit(stage);
    let accumulation_steps = if stage == Stage::Dit {
        dit.accumulation_steps
    } else {
        cfg.vae.accumulation_steps
    };
    ensure!(
        accumulation_steps > 0 && training.batch_size.checked_mul(accumulation_steps).is_some(),
        "invalid effective training batch size"
    );
    data.validate_training()?;
    training.validate()?;
    if stage == Stage::Dit {
        dit.validate()?;
    } else {
        ensure!(
            cfg.vae.prefetch_batches <= 32,
            "vae.prefetch_batches must be at most 32"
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
    if let Some(saved) = &saved {
        ensure!(
            saved.finetune.is_some() == finetune.is_some(),
            "use finetune_dit --resume for a personal run and train_dit --resume for a base DiT run"
        );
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
        if stage == Stage::Dit && (finetune.is_some() || data.migrate_data) {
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
        inherited.map_or_else(|| cfg.model(stage).clone(), |source| source.model.clone());
    model.dit_rope &= stage == Stage::Dit;
    model.validate()?;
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
        vae: inherited.and_then(|source| source.vae.clone()),
        finetune: origin,
        selection,
        batch_size: training.batch_size,
        accumulation_steps,
        migrations: Vec::new(),
    };
    let mut migration_pending = false;
    if let Some(saved) = saved {
        let changed = saved.corpus != manifest.corpus;
        ensure!(!changed || data.migrate_data, "corpus changed; use model <vae|dit> migrate RUN --sets NAME[,NAME...] (legacy --migrate-data is also supported)");
        ensure!(!data.migrate_data || changed || saved.selection == manifest.selection, "data selection changed without a new corpus");
        ensure!(saved.max_points == manifest.max_points && saved.max_tokens == manifest.max_tokens, "checkpoint point/token limits changed");
        let same_selection = saved.selection == manifest.selection;
        let compatible_selection = saved.selection.seed == manifest.selection.seed
            && saved.selection.fraction == manifest.selection.fraction
            && saved.selection.max_examples == manifest.selection.max_examples;
        manifest.migrations = saved.migrations.clone();
        if changed {
            ensure!(saved.finetune.is_none(), "dataset migration is only allowed for base runs; create a new fine-tune branch instead");
            ensure!(compatible_selection, "migration requires the original seed, fraction, and example limit");
            manifest.migrations.push(CorpusMigration {
                step: saved.step, previous: saved.corpus.clone(), next: manifest.corpus.clone(), datasets: corpus.archive.clone(),
            });
            migration_pending = true;
            log.line(format_args!("DATA MIGRATION at step {}: {} -> {} ({})", saved.step, saved.corpus, manifest.corpus, corpus.archive))?;
            log.line(format_args!("Preserving model weights, optimizer tensors, token IDs, step counter and LR schedule; batches will be drawn from the new corpus."))?;
        }
        if let Some(vae) = saved.vae {
            manifest.model.latent = vae.model.latent;
            manifest.vae = Some(vae);
        }
        ensure!(
            saved.stage == stage
                && (!changed || data.migrate_data)
                && saved.tokens == manifest.tokens
                && (same_selection || (changed && compatible_selection))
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
        if let Some(extension) = &manifest.optimizer.decay_extension
            && let Some(anchor) = &extension.anchor
        {
            log.line(format_args!("DiT LR extension: anchor update {} factor {:.8}, Muon {:.9}, AdamW {:.9}; end update {} factor {:.8}",
                anchor.step, anchor.factor, manifest.optimizer.muon_lr * anchor.factor,
                manifest.optimizer.adamw_lr * anchor.factor, extension.end_step, extension.min_lr_factor))?;
        }
    } else {
        manifest.optimizer = manifest.optimizer.fresh_config(manifest.dit_adamw)?;
    }
    log.line(format_args!("Progress: saved step {} | target {} | remaining {}", manifest.step,
        limit.map_or_else(|| "unlimited".into(), |n| n.to_string()),
        limit.map_or_else(|| "unlimited".into(), |n| n.saturating_sub(manifest.step).to_string())))?;
    if limit.is_some_and(|limit| manifest.step >= limit) {
        ensure!(!migration_pending, "migration requires a target above the saved step");
        return log.line(format_args!("Run already reached step {}.", manifest.step));
    }
    if migration_pending {
        // latest is replaced atomically when training saves. Keep the previous checkpoint
        // reachable, even if the new dataset causes a regression.
        let backup = run.join(format!("before-data-migration-{}-{}.safetensors", manifest.step, manifest.migrations.len()));
        match fs::hard_link(&latest, &backup) {
            Ok(()) => (),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                // Repeated attempt after an interrupted migration: verify identical data.
                ensure!(fs::read(&latest)? == fs::read(&backup)?, "migration backup exists with different contents");
            }
            Err(error) => return Err(error).context("preserve pre-migration checkpoint"),
        }
        log.line(format_args!("Original checkpoint preserved: {}", backup.display()))?;
    }
    let pretrained = if stage == Stage::Dit && previous.is_none() && base.is_none() {
        let path = dit
            .vae_checkpoint
            .as_deref()
            .unwrap_or_else(|| cfg.vae.training.run(Stage::Vae));
        let archive = Archive::open(path)?;
        let vae = decode(&archive.tensors()?)?;
        ensure!(
            vae.stage == Stage::Vae && vae.step > 0,
            "dit.vae_checkpoint must be a trained VAE"
        );
        manifest.model.latent = vae.model.latent;
        log.line(format_args!(
            "Using VAE {} ({} latent channels)",
            path.display(),
            vae.model.latent
        ))?;
        manifest.vae = Some(VaeMetadata {
            model: vae.model,
            tokens: vae.tokens,
        });
        Some(archive)
    } else {
        None
    };
    let pretrained = pretrained.as_ref().map(Archive::tensors).transpose()?;
    let make_source = || {
        BatchSource::new(
            &data.database,
            &manifest.selection.splits,
            training.batch_size,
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
            training.batch_size,
            training.seed,
            &manifest.tokens,
            1.,
            None,
        )?)
    } else {
        None
    };
    // All additional reporting is CPU-only and happens before GPU setup.
    let effective_batch = training.batch_size * accumulation_steps;
    let batches_per_epoch = source.batches();
    let updates_per_epoch = batches_per_epoch as f64 / accumulation_steps as f64;
    let remaining = limit.map(|target| target.saturating_sub(manifest.step));
    log.line(format_args!("=== TRAINING PLAN | {} ===", stage.name()))?;
    log.line(format_args!("Selected samples: {} train ({} batches/epoch) | {} validation | {} checkpoint token IDs",
        source.len(), batches_per_epoch, valid.as_ref().map_or(0, BatchSource::len), manifest.tokens.len()))?;
    log.line(format_args!("Batch: {} microbatch × {} accumulation = {} maximum samples/update | {:.2} updates/epoch",
        training.batch_size, accumulation_steps, effective_batch, updates_per_epoch))?;
    log.line(format_args!("Model: width {} | latent {} | layers {} | heads {} | limits {} points / {} nodes",
        manifest.model.width, manifest.model.latent, manifest.model.layers, manifest.model.heads, manifest.max_points, manifest.max_tokens))?;
    if let Some(remaining) = remaining {
        log.line(format_args!("Remaining: {remaining} updates | approximately {:.2} epochs | at most {} sample presentations",
            remaining as f64 / updates_per_epoch, (remaining as u128) * (effective_batch as u128)))?;
    }
    log.line(format_args!("Intervals: metrics every {} | checkpoint every {} | validation every {} (0 disables) | profiling every {} / detail {}",
        training.log_every, training.save_every, training.validate_every, training.profile_every, training.profile_detail_every))?;
    let mut runtime_config = cfg.runtime.clone();
    if stage == Stage::Vae
        && let Some(precision) = cfg.vae.training_precision
    {
        runtime_config.precision = precision;
    }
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
    let frozen_archive = if stage == Stage::Dit {
        previous.as_ref().or(base.as_ref()).or(pretrained.as_ref())
    } else {
        None
    };
    let frozen = if let Some(archive) = frozen_archive {
        let stats = pretrained
            .as_ref()
            .map(|_| (&mut source, dit.latent_stats_batches, dit.latent_std_floor));
        if stats.is_some() {
            log.line(format_args!(
                "Measuring latent normalization on selected training data."
            ))?;
        }
        Some(FrozenVae::load(archive, &manifest, &device, stats)?)
    } else {
        None
    };
    log.line(format_args!(
        "{}  {}  {} expressions  batch {} × {}  step {}  {}",
        stage.name(),
        gpu.description(),
        source.len(),
        training.batch_size,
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
    let mut train_cache = None;
    let mut valid_cache = None;
    if dit.cache_latents
        && let (Some(frozen), Some(archive)) = (&frozen, frozen_archive)
    {
        let keys = cache_keys(&manifest, archive, &gpu, cfg, resume, frozen)?;
        let channels = manifest.model.latent as usize;
        let mut prepare = |source: &mut BatchSource| -> Result<LatentCache> {
            let key = keys
                .iter()
                .find(|key| LatentCache::path(run, key, source).exists())
                .unwrap_or(&keys[0]);
            let path = LatentCache::prepare(
                run,
                key,
                source,
                &device,
                channels,
                |ink| frozen.encode(ink),
                || STOP.load(Ordering::Relaxed),
                log,
            )?;
            LatentCache::open(&path, channels)
        };
        train_cache = Some(prepare(&mut source)?);
        if let Some(valid) = &mut valid {
            valid_cache = Some(prepare(valid)?);
        }
    }
    let depth = if stage == Stage::Dit {
        dit.prefetch_batches
    } else {
        cfg.vae.prefetch_batches
    };
    let prefetch = if depth > 0 {
        let first = manifest
            .step
            .checked_mul(accumulation_steps)
            .context("prefetch index overflow")?;
        let mut source = make_source()?;
        let device = gpu.device.clone();
        let pin = stage == Stage::Vae || dit.pin_prefetched_batches;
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
                source
                    .batch_with_staging(index, &device, true, pin)
                    .map(Batch::Ink)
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
        let rows = if source.len().is_multiple_of(training.batch_size) {
            training.batch_size * accumulation_steps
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
                Batch::Ink(source.batch(index, &device, true)?)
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
                let (loss, count) = Net::for_update(&mut net, &compute, &manifest, &device)?.loss(
                    batch,
                    frozen.as_ref(),
                    step,
                    true,
                    &device,
                    &mut tables,
                );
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
                training.validation_batches,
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

pub fn evaluate(cfg: &Config) -> Result<()> {
    let eval = &cfg.evaluation;
    ensure!(
        ["valid", "test"].contains(&eval.split.as_str()),
        "evaluation.split must be valid or test"
    );
    ensure!(
        eval.batch_size > 0 && eval.max_batches != Some(0),
        "evaluation batch limits must be positive"
    );
    let checkpoint = eval
        .checkpoint
        .as_deref()
        .or_else(|| cfg.finetune.as_ref().map(|settings| settings.run.as_path()))
        .unwrap_or_else(|| Path::new("runs/dit-default"));
    let archive = Archive::open(checkpoint)?;
    let archive = archive.tensors()?;
    let manifest = decode(&archive)?;
    let corpus = corpus::metadata(&cfg.data.database)?;
    ensure!(
        corpus.fingerprint == manifest.corpus,
        "evaluation corpus differs from the checkpoint"
    );
    let gpu = runtime::rocm(&cfg.runtime)?;
    let weights = Parameters::new(Some(&archive), "model", &gpu.device);
    let compute = ModelWeights::new(&weights, false, gpu.bf16);
    let net = Net::load(&compute, &manifest, &gpu.device)?;
    let frozen = (manifest.stage == Stage::Dit)
        .then(|| FrozenVae::load(&archive, &manifest, &gpu.device, None))
        .transpose()?;
    let mut source = BatchSource::new(
        &cfg.data.database,
        std::slice::from_ref(&eval.split),
        eval.batch_size,
        eval.seed,
        &manifest.tokens,
        1.,
        None,
    )?;
    let batches = eval.max_batches.unwrap_or_else(|| source.batches());
    let metrics = validation(
        &net,
        frozen.as_ref(),
        &mut source,
        batches,
        manifest.step,
        eval.seed,
        None,
        &gpu.device,
    )?;
    crate::term_out!("{}  step {}  {metrics}", eval.split, manifest.step);
    Ok(())
}
pub struct SampleRequest {
    pub checkpoint: Option<PathBuf>,
    pub svg: Option<PathBuf>,
    pub json: Option<PathBuf>,
    pub seed: Option<u64>,
    pub steps: i64,
    pub points: Option<i64>,
    pub guidance: f64,
    pub length_variation: f64,
    pub pen_threshold: f64,
    pub padding: f64,
    pub pen_width: f64,
}

impl Default for SampleRequest {
    fn default() -> Self {
        Self {
            checkpoint: None,
            svg: None,
            json: None,
            seed: None,
            steps: 64,
            points: None,
            guidance: 2.0,
            length_variation: 0.6,
            pen_threshold: 0.5,
            padding: 0.055,
            pen_width: 0.012,
        }
    }
}

pub fn sample(cfg: &Config, latex: &str, request: &SampleRequest) -> Result<()> {
    let checkpoint = request
        .checkpoint
        .as_deref()
        .or_else(|| cfg.finetune.as_ref().map(|settings| settings.run.as_path()))
        .unwrap_or_else(|| cfg.dit.training.run(Stage::Dit));
    let default_svg = last(checkpoint).with_file_name("sample.svg");
    let svg = request.svg.as_deref().unwrap_or(&default_svg);
    ensure!(request.steps > 0, "--steps must be positive");
    ensure!(
        request.points.is_none_or(|count| count > 0),
        "--points must be positive"
    );
    ensure!(
        request.guidance.is_finite() && request.guidance > 0.0,
        "--guidance must be finite and positive"
    );
    ensure!(
        request.length_variation.is_finite() && request.length_variation >= 0.0,
        "--length-variation must be finite and nonnegative"
    );
    ensure!(
        request.pen_threshold > 0.0 && request.pen_threshold < 1.0,
        "--pen-threshold must be in (0, 1)"
    );
    ensure!(
        request.padding.is_finite() && request.padding > 0.,
        "--padding must be positive and finite"
    );
    ensure!(
        request.pen_width.is_finite() && request.pen_width > 0.,
        "--pen-width must be positive and finite"
    );
    ensure!(
        svg.extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("svg")),
        "--svg must name an SVG file"
    );
    ensure!(
        request.json.as_deref() != Some(svg),
        "--svg and --json must use different paths"
    );
    if let Some(path) = &request.json {
        ensure!(
            !path.exists(),
            "output already exists at {}",
            path.display()
        );
    }
    let rows = relast::parse(latex)?;
    let archive = Archive::open(checkpoint)?;
    let archive = archive.tensors()?;
    let saved = decode(&archive)?;
    ensure!(
        saved.stage == Stage::Dit && saved.step > 0,
        "sampling requires a trained DiT checkpoint"
    );
    ensure!(
        request
            .points
            .is_none_or(|count| count as usize <= saved.max_points),
        "--points must be between 1 and {}",
        saved.max_points
    );
    if saved.relast_version != relast::VERSION {
        crate::term_err!("WARNING: checkpoint used an older ReLaST representation; current sampling uses v{}", relast::VERSION);
    }
    let vocab = relast::encoding_vocabulary(&saved.tokens);
    let prompt = sample_prompt(latex, &rows, &vocab, saved.max_tokens)?;
    let gpu = runtime::rocm(&cfg.runtime)?;
    let device = &gpu.device;
    let weights = Parameters::new(Some(&archive), "model", device);
    let Net::Dit(dit) = Net::load(&ModelWeights::new(&weights, false, false), &saved, device)?
    else {
        unreachable!()
    };
    let frozen = FrozenVae::load(&archive, &saved, device, None)?;
    let (strokes, seed) =
        render_sample(&prompt, request, svg, saved.max_points, &dit, &frozen, device)?;
    crate::term_out!("Saved {strokes} strokes to {}  seed {seed}", svg.display());
    Ok(())
}

struct SamplePrompt<'a> {
    latex: &'a str,
    tree: Vec<i64>,
    count: f32,
}

fn sample_prompt<'a>(
    latex: &'a str,
    rows: &[relast::Row],
    vocab: &HashMap<String, i64>,
    max_tokens: usize,
) -> Result<SamplePrompt<'a>> {
    ensure!(
        rows.len() <= max_tokens,
        "expression exceeds the {max_tokens} node limit"
    );
    let mut unknown: Vec<_> = rows
        .iter()
        .map(|row| row.0.as_str())
        .filter(|&name| relast::resolve_symbol(name, vocab).is_none())
        .collect();
    unknown.sort_unstable();
    unknown.dedup();
    ensure!(
        unknown.is_empty(),
        "symbols outside the training vocabulary: {}",
        unknown.join(", ")
    );
    Ok(SamplePrompt {
        latex,
        tree: relast::encode(rows, vocab),
        count: relast::symbol_count(rows) as f32,
    })
}

fn render_sample(
    prompt: &SamplePrompt<'_>,
    request: &SampleRequest,
    svg: &Path,
    max_points: usize,
    dit: &MathDit,
    frozen: &FrozenVae<'_>,
    device: &Device,
) -> Result<(usize, u64)> {
    let tree = Tensor::from_data(
        TensorData::new(prompt.tree.clone(), [1, prompt.tree.len() / 4, 4]),
        device,
    );
    let count = Tensor::from_data(TensorData::new(vec![prompt.count], [1]), device);
    let seed = request.seed.unwrap_or_else(rand::random);
    device.seed(seed);
    let options = SampleOptions {
        max_points,
        steps: request.steps as usize,
        points: request.points.map(|points| points as usize),
        guidance: request.guidance,
        length_variation: request.length_variation,
    };
    let (latent, valid, points) = dit.generate(tree, count, &options)?;
    let latent =
        latent * frozen.std.clone().unsqueeze::<3>() + frozen.mean.clone().unsqueeze::<3>();
    let ink = frozen
        .model
        .decode(latent, valid)
        .slice([0..1, 0..points, 0..3]);
    let coords = ink.clone().slice([0..1, 0..points, 0..2]);
    let pen = activation::sigmoid(ink.slice([0..1, 0..points, 2..3]));
    let data = Tensor::cat(vec![coords, pen], 2)
        .try_into_data_as::<f32>()?
        .try_to_vec::<f32>()?;
    let points: Vec<_> = data
        .chunks_exact(3)
        .map(|row| [row[0], row[1], row[2]])
        .collect();
    let strokes = render::save_sample(
        &points,
        render::Sample {
            svg,
            raw: request.json.as_deref(),
            threshold: request.pen_threshold,
            seed,
            latex: prompt.latex,
            padding: request.padding,
            pen_width: request.pen_width,
        },
    )?;
    Ok((strokes, seed))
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
            match render_sample(&prompt, &request, &svg, manifest.max_points, dit, frozen, device) {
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
