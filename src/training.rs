use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tch::{Device, Kind, Tensor, nn, no_grad};

use crate::{
    cache::{LatentBatch, LatentCache, Prefetch},
    config::{Config, Dit, Stage},
    corpus::{self, BatchSource},
    model::{Loss, MathDit, MathVae, ModelConfig, SampleOptions, is_auxiliary},
    optim::{Optimizer, OptimizerConfig, OptimizerPhase},
    relast, render, run_log::RunLog, runtime,
};

const VERSION: usize = 1;
const LATEST: &str = "latest.ot";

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

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: usize,
    stage: Stage,
    step: usize,
    corpus: String,
    max_points: usize,
    max_tokens: usize,
    tokens: Vec<String>,
    model: ModelConfig,
    optimizer: OptimizerConfig,
    #[serde(default)]
    dit_adamw: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vae: Option<VaeMetadata>,
    selection: DataSelection,
    batch_size: usize,
    #[serde(default = "single_batch")]
    accumulation_steps: usize,
}

fn single_batch() -> usize {
    1
}

struct Checkpoint {
    manifest: Manifest,
    tensors: HashMap<String, Tensor>,
}

fn last(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join(LATEST)
    } else {
        path.to_owned()
    }
}

fn load(path: &Path, device: Device) -> Result<Checkpoint> {
    let path = last(path);
    let mut tensors: HashMap<_, _> = Tensor::load_multi_with_device(&path, device)
        .with_context(|| format!("read Rust checkpoint {}", path.display()))?
        .into_iter()
        .collect();
    let encoded = tensors
        .remove("manifest")
        .context("checkpoint has no manifest")?;
    let manifest = decode_manifest(&encoded)?;
    Ok(Checkpoint { manifest, tensors })
}

fn decode_manifest(encoded: &Tensor) -> Result<Manifest> {
    let bytes = Vec::<u8>::try_from(&encoded.to_device(Device::Cpu))?;
    let manifest: Manifest = serde_json::from_slice(&bytes).context("read checkpoint manifest")?;
    ensure!(
        manifest.version == VERSION,
        "unsupported Rust checkpoint version"
    );
    manifest.model.validate()?;
    Ok(manifest)
}

pub fn convert_checkpoint(source: &Path, destination: &Path) -> Result<()> {
    let source = last(source);
    let tensors = Tensor::load_multi_with_device(&source, Device::Cpu)
        .with_context(|| format!("read checkpoint {}", source.display()))?;
    let names: HashSet<_> = tensors.iter().map(|(name, _)| name).collect();
    ensure!(names.len() == tensors.len(), "checkpoint contains duplicate names");
    let (_, encoded) = tensors
        .iter()
        .find(|(name, _)| name == "manifest")
        .context("checkpoint has no manifest")?;
    let manifest = decode_manifest(encoded)?;
    let tensors: Vec<_> = tensors
        .into_iter()
        .map(|(name, tensor)| Ok((name, tensor.f_contiguous()?)))
        .collect::<Result<_>>()?;

    let directory = destination
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(directory)?;
    Tensor::write_safetensors(&tensors, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary
        .persist_noclobber(destination)
        .with_context(|| format!("publish {}", destination.display()))?;
    File::open(directory)?.sync_all()?;
    println!(
        "Converted step {} ({} tensors) to {}",
        manifest.step,
        tensors.len(),
        destination.display()
    );
    Ok(())
}

fn restore(vs: &nn::VarStore, tensors: &mut HashMap<String, Tensor>, prefix: &str) -> Result<()> {
    no_grad(|| {
        for (name, mut dst) in vs.variables() {
            let key = format!("{prefix}.{name}");
            let src = tensors
                .remove(&key)
                .with_context(|| format!("missing tensor {key}"))?;
            ensure!(
                src.size() == dst.size() && src.kind() == dst.kind(),
                "tensor {key} has a different shape or dtype than the model"
            );
            dst.f_copy_(&src)?;
        }
        Ok(())
    })
}

fn save(
    path: &Path,
    manifest: &Manifest,
    vs: &nn::VarStore,
    optimizer: &Optimizer,
    frozen: Option<&FrozenVae>,
    log: &mut RunLog,
) -> Result<()> {
    let started = Instant::now();
    let mut tensors = vec![(
        "manifest".into(),
        Tensor::from_slice(&serde_json::to_vec(manifest)?),
    )];
    tensors.extend(
        vs.variables()
            .into_iter()
            .map(|(name, tensor)| (format!("model.{name}"), tensor)),
    );
    tensors.extend(optimizer.state());
    if let Some(frozen) = frozen {
        tensors.extend(
            frozen
                .weights
                .variables()
                .into_iter()
                .map(|(name, tensor)| (format!("vae.{name}"), tensor)),
        );
        tensors.push(("latent.mean".into(), frozen.mean.shallow_clone()));
        tensors.push(("latent.std".into(), frozen.std.shallow_clone()));
    }
    let directory = path
        .parent()
        .context("checkpoint has no parent directory")?;
    let temporary = tempfile::Builder::new()
        .prefix("checkpoint-")
        .suffix(".ot")
        .tempfile_in(directory)?;
    Tensor::save_multi(&tensors, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary
        .persist(path)
        .with_context(|| format!("publish {}", path.display()))?;
    File::open(directory)?.sync_all()?;
    log.line(format_args!(
        "Saved step {} to {}  save_ms {:.1}",
        manifest.step, path.display(), started.elapsed().as_secs_f64() * 1000.
    ))
}

struct FrozenVae {
    weights: nn::VarStore,
    model: MathVae,
    mean: Tensor,
    std: Tensor,
    symbol_ids: Option<Tensor>,
}

enum Net {
    Vae(MathVae),
    Dit(MathDit),
}

impl Net {
    fn new(stage: Stage, vs: &nn::VarStore, config: &ModelConfig, tokens: usize) -> Self {
        let root = vs.root();
        match stage {
            Stage::Vae => Self::Vae(MathVae::new(&root, config, tokens as i64)),
            Stage::Dit => Self::Dit(MathDit::new(&root, config, tokens as i64)),
        }
    }

    fn loss(
        &self,
        batch: &(Tensor, Tensor, Tensor),
        step: usize,
        train: bool,
        frozen: Option<&FrozenVae>,
        dit_symbol_weight: f64,
    ) -> Loss {
        let (ink, tree, count) = batch;
        match self {
            Self::Vae(net) => net.loss(ink, tree, train, step as u64),
            Self::Dit(net) => {
                let vae = frozen.expect("DiT requires a frozen VAE");
                let (clean, valid) = encode_clean(vae, ink);
                let point_counts = ink.select(-1, 3)
                    .sum_dim_intlist([1].as_slice(), false, Kind::Float);
                dit_loss(net, vae, &clean, &valid, tree, count, &point_counts, train, dit_symbol_weight)
            }
        }
    }

    fn cached_loss(&self, batch: &LatentBatch, train: bool, frozen: &FrozenVae, weight: f64) -> Loss {
        let Self::Dit(net) = self else { unreachable!("cache is only for DiT") };
        dit_loss(net, frozen, &batch.clean, &batch.valid, &batch.tree, &batch.count, &batch.points, train, weight)
    }
}

fn encode_clean(vae: &FrozenVae, ink: &Tensor) -> (Tensor, Tensor) {
    no_grad(|| {
        runtime::autocast(false, || {
            let (mean, _, valid) = vae.model.encode(ink);
            let clean = (&mean - &vae.mean) / &vae.std;
            (clean * valid.unsqueeze(-1).to_kind(Kind::Float), valid)
        })
    })
}

fn dit_loss(
    net: &MathDit, vae: &FrozenVae, clean: &Tensor, valid: &Tensor, tree: &Tensor,
    count: &Tensor, point_counts: &Tensor, train: bool, dit_symbol_weight: f64,
) -> Loss {
    let symbol_loss = (dit_symbol_weight > 0.).then_some(
        |prediction: &Tensor, conditioned: &Tensor| {
            let latent = prediction * &vae.std + &vae.mean;
            let targets = tree.select(-1, 0);
            let targets = match &vae.symbol_ids {
                Some(ids) => ids.index_select(0, &targets.flatten(0, -1)).view_as(&targets),
                None => targets,
            };
            let loss = vae.model.symbol_loss(&latent, valid, &targets, conditioned);
            (dit_symbol_weight, loss)
        },
    );
    net.loss(clean, valid, tree, count, point_counts, train, symbol_loss)
}

fn cache_key(manifest: &Manifest, vae: &FrozenVae, cfg: &Config, compute: &Compute) -> Result<String> {
    let mut digest = Sha256::new();
    digest.update(serde_json::to_vec(&(&manifest.corpus, &manifest.tokens, &manifest.vae, &manifest.model))?);
    digest.update(format!("{}:{:?}:{}", compute.description, compute.device, cfg.runtime.fast_fp32_matmul));
    let mut tensors: Vec<_> = vae.weights.variables().into_iter().collect();
    tensors.push(("latent.mean".into(), vae.mean.shallow_clone()));
    tensors.push(("latent.std".into(), vae.std.shallow_clone()));
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, tensor) in tensors {
        digest.update(name.as_bytes());
        digest.update(serde_json::to_vec(&tensor.size())?);
        for x in Vec::<f32>::try_from(&tensor.to_device(Device::Cpu).to_kind(Kind::Float).flatten(0, -1))? {
            digest.update(x.to_le_bytes());
        }
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn verify_cache(source: &mut BatchSource, cache: &LatentCache, vae: &FrozenVae, device: Device) -> Result<()> {
    // Compare both unshuffled and differently padded shuffled batches.
    for shuffled in [false, true] {
        let size = source.batches().min(8);
        for i in 0..size {
            let index = i * source.batches() / size;
            let ids = source.batch_ids(index, shuffled);
            let cached = cache.batch(&ids)?.to_device(device);
            let (ink, tree, count) = source.batch(index, device, shuffled)?;
            let (clean, valid) = encode_clean(vae, &ink);
            let points = ink.select(-1, 3).sum_dim_intlist([1].as_slice(), false, Kind::Float);
            ensure!(cached.valid.equal(&valid) && cached.tree.equal(&tree) &&
                cached.count.equal(&count) && cached.points.equal(&points),
                "latent cache batch layout differs from original");
            ensure!(cached.clean.allclose(&clean, 1e-4, 1e-4, false),
                "cached VAE latents differ from live encoding; disable dit.cache_latents");
        }
    }
    Ok(())
}

fn frozen_from(
    checkpoint: &mut Checkpoint,
    device: Device,
    training_data: Option<(&mut BatchSource, &Dit, &[String])>,
) -> Result<FrozenVae> {
    let mut weights = nn::VarStore::new(device);
    let manifest = &checkpoint.manifest;
    let (vae_config, vae_tokens) = match &manifest.vae {
        Some(vae) => (&vae.model, vae.tokens.as_slice()),
        None => (&manifest.model, manifest.tokens.as_slice()),
    };
    let dit_tokens = match &training_data {
        Some((_, _, tokens)) => *tokens,
        None => &manifest.tokens,
    };
    vae_config.validate()?;
    ensure!(
        vae_config.latent == manifest.model.latent,
        "checkpoint VAE and DiT latent dimensions differ"
    );
    let model = MathVae::new(&weights.root(), vae_config, vae_tokens.len() as i64);
    let prefix = if manifest.stage == Stage::Vae {
        "model"
    } else {
        "vae"
    };
    restore(&weights, &mut checkpoint.tensors, prefix)?;
    weights.freeze();
    let (mean, std) = match training_data {
        Some((source, training, _)) => latent_stats(
            &model,
            source,
            device,
            training.latent_stats_batches,
            training.latent_std_floor,
        )?,
        None => {
            let mean = checkpoint
                .tensors
                .remove("latent.mean")
                .context("missing latent mean")?;
            let std = checkpoint
                .tensors
                .remove("latent.std")
                .context("missing latent deviation")?;
            ensure!(
                mean.size() == [manifest.model.latent] && std.size() == mean.size(),
                "checkpoint latent statistics have invalid shapes"
            );
            (mean, std)
        }
    };
    let symbol_ids = (dit_tokens != vae_tokens).then(|| {
        let vocab: HashMap<_, _> = vae_tokens.iter().map(String::as_str).zip(0_i64..).collect();
        let ids: Vec<_> = dit_tokens
            .iter()
            .map(|token| vocab.get(token.as_str()).copied().unwrap_or(1))
            .collect();
        Tensor::from_slice(&ids).to_device(device)
    });
    Ok(FrozenVae {
        weights,
        model,
        mean,
        std,
        symbol_ids,
    })
}

fn latent_stats(
    model: &MathVae,
    source: &mut BatchSource,
    device: Device,
    limit: usize,
    std_floor: f64,
) -> Result<(Tensor, Tensor)> {
    let size = source.batches().min(limit);
    let mut total = None;
    let mut square = None;
    let mut count = Tensor::zeros([], (Kind::Float, device));
    let dims = [0, 1];
    no_grad(|| {
        for i in 0..size {
            let (ink, _, _) = source.batch(i * source.batches() / size, device, false)?;
            let (mean, _, valid) = model.encode(&ink);
            let sums = mean.sum_dim_intlist(dims.as_slice(), false, Kind::Float);
            let squares = mean
                .square()
                .sum_dim_intlist(dims.as_slice(), false, Kind::Float);
            total = Some(
                total
                    .take()
                    .map_or_else(|| sums.shallow_clone(), |acc: Tensor| acc + &sums),
            );
            square = Some(
                square
                    .take()
                    .map_or_else(|| squares.shallow_clone(), |acc: Tensor| acc + &squares),
            );
            count += valid.sum(Kind::Float);
        }
        let mean = total.context("no batches available for latent statistics")? / &count;
        let std = (square.expect("statistics include squared sums") / count - mean.square())
            .clamp_min(std_floor * std_floor)
            .sqrt();
        Ok((mean, std))
    })
}

// Training seeds each microbatch independently so the random stream can resume at any update.
fn seed(base: u64, step: usize) {
    let mut value = base.wrapping_add((step as u64).wrapping_mul(0x9e3779b97f4a7c15));
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    tch::manual_seed((value ^ (value >> 31)) as i64);
}

fn values(loss: &Loss) -> impl Iterator<Item = (&'static str, &Tensor)> {
    std::iter::once(("loss", &loss.total))
        .chain(loss.metrics.iter().map(|(key, value)| (*key, value)))
}

// Synchronize only on explicitly profiled updates. Ordinary training remains asynchronous.
fn profile_boundary(enabled: bool, device: Device, start: &mut Instant, total: &mut f64) {
    if enabled {
        if let Device::Cuda(index) = device {
            tch::Cuda::synchronize(index as i64);
        }
        *total += start.elapsed().as_secs_f64() * 1000.;
        *start = Instant::now();
    }
}

#[derive(Default)]
struct UpdateTimings {
    zero_grad: f64,
    batch_wait: f64,
    transfer: f64,
    vae: f64,
    forward: f64,
    backward: f64,
    metrics: f64,
    grad_norm: f64,
    muon: f64,
    aux: f64,
}

fn metrics_text(metrics: impl IntoIterator<Item = (&'static str, f64)>) -> String {
    metrics
        .into_iter()
        .map(|(name, value)| format!("{name} {value:.4}"))
        .collect::<Vec<_>>()
        .join("  ")
}

struct Compute {
    device: Device,
    bf16: bool,
    description: String,
    dit_symbol_weight: f64,
}

impl Compute {
    fn new(cfg: &Config) -> Result<Self> {
        let gpu = runtime::rocm(&cfg.runtime)?;
        Ok(Self {
            device: gpu.device(),
            bf16: gpu.bf16,
            description: gpu.description(),
            dit_symbol_weight: cfg.dit.symbol_weight,
        })
    }

    fn validate(
        &self,
        net: &Net,
        frozen: Option<&FrozenVae>,
        source: &mut BatchSource,
        limit: usize,
        step: usize,
        eval_seed: u64,
        cache: Option<&LatentCache>,
    ) -> Result<String> {
        let size = source.batches().min(limit);
        let mut totals = BTreeMap::<_, Tensor>::new();
        seed(eval_seed, 0);
        no_grad(|| {
            for i in 0..size {
                let index = i * source.batches() / size;
                let out = if let Some(cache) = cache {
                    let batch = cache.batch(&source.batch_ids(index, false))?.to_device(self.device);
                    runtime::autocast(self.bf16, || net.cached_loss(&batch, false, frozen.expect("cached VAE"), self.dit_symbol_weight))
                } else {
                    let batch = source.batch(index, self.device, false)?;
                    runtime::autocast(self.bf16, || net.loss(&batch, step, false, frozen, self.dit_symbol_weight))
                };
                for (name, value) in values(&out) {
                    totals
                        .entry(name)
                        .and_modify(|sum| *sum += value)
                        .or_insert_with(|| value.shallow_clone());
                }
            }
            Ok(metrics_text(totals.into_iter().map(|(name, value)| {
                (name, value.double_value(&[]) / size as f64)
            })))
        })
    }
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

pub fn train(cfg: &Config, stage: Stage, resume: bool) -> Result<()> {
    let training = cfg.stage(stage);
    training.validate_run(stage)?;
    train_with(cfg, stage, resume, || {
        cfg.data.validate_training()?;
        training.validate()?;
        if stage == Stage::Dit {
            cfg.dit.validate()?;
        }
        cfg.model(stage).validate()?;
        let compute = Compute::new(cfg)?;
        runtime::configure_training(&cfg.runtime);
        Ok(compute)
    })
}

fn train_with(
    cfg: &Config,
    stage: Stage,
    resume: bool,
    compute: impl FnOnce() -> Result<Compute>,
) -> Result<()> {
    let training = cfg.stage(stage);
    let run = training.run(stage);
    let _lock = run_lock(run)?;
    let mut log = RunLog::open(run, training.quiet)?;
    let mode = if resume { "resume" } else { "start" };
    log.line(format_args!("=== {} | {mode} ===", run.display()))?;
    let result = compute().and_then(|compute| train_on(cfg, stage, resume, compute, &mut log));
    if let Err(error) = &result
        && let Err(write_error) = log.write(format_args!("diffmath: {error:#}"))
    {
        eprintln!("diffmath: {write_error:#}");
    }
    result
}

fn train_on(cfg: &Config, stage: Stage, resume: bool, compute: Compute, log: &mut RunLog) -> Result<()> {
    let training = cfg.stage(stage);
    let dit = &cfg.dit;
    let step_limit = training.step_limit(stage);
    let accumulation_steps = match stage {
        Stage::Vae => 1,
        Stage::Dit => dit.accumulation_steps,
    };
    let data = &cfg.data;
    let run = training.run(stage);
    let latest = run.join(LATEST);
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
    let selection = DataSelection {
        splits: data.train_splits.clone(),
        fraction: data.train_fraction,
        max_examples: data.train_max_examples,
        seed: training.seed,
    };
    let tokens = corpus::fit_vocabulary(&corpus, &selection.splits)?;
    let mut model = cfg.model(stage).clone();
    model.dit_rope &= stage == Stage::Dit;
    let mut manifest = Manifest {
        version: VERSION,
        stage,
        step: 0,
        corpus: corpus.fingerprint,
        max_points: corpus.max_points,
        max_tokens: corpus.max_tokens,
        tokens,
        model,
        optimizer: cfg.optimizer(stage).clone(),
        dit_adamw: stage == Stage::Dit,
        vae: None,
        selection,
        batch_size: training.batch_size,
        accumulation_steps,
    };
    let mut previous = if resume {
        let cp = load(&latest, compute.device)?;
        let saved = &cp.manifest;
        if let Some(vae) = &saved.vae {
            manifest.model.latent = vae.model.latent;
            manifest.vae = Some(vae.clone());
        }
        ensure!(
            saved.stage == stage
                && saved.corpus == manifest.corpus
                && saved.tokens == manifest.tokens
                && saved.selection == manifest.selection
                && saved.model == manifest.model
                && saved.batch_size == manifest.batch_size
                && saved.accumulation_steps == manifest.accumulation_steps
                && saved.dit_adamw == manifest.dit_adamw,
            "resume requires the original corpus, data selection, model, batch size, accumulation, seed, and optimizer settings"
        );
        manifest.step = saved.step;
        manifest.optimizer = saved.optimizer.resume_config(
            &manifest.optimizer, manifest.dit_adamw, saved.step,
        )?;
        if let Some(extension) = &manifest.optimizer.decay_extension {
            if let Some(anchor) = &extension.anchor {
                log.line(format_args!(
                    "DiT LR extension: anchor update {} factor {:.8}, Muon {:.9}, AdamW {:.9}; end update {} factor {:.8}",
                    anchor.step, anchor.factor,
                    manifest.optimizer.muon_lr * anchor.factor,
                    manifest.optimizer.adamw_lr * anchor.factor,
                    extension.end_step, extension.min_lr_factor
                ))?;
            }
        }
        Some(cp)
    } else {
        manifest.optimizer = manifest.optimizer.fresh_config(manifest.dit_adamw)?;
        None
    };

    if step_limit.is_some_and(|limit| manifest.step >= limit) {
        log.line(format_args!("Run already reached step {}.", manifest.step))?;
        return Ok(());
    }

    let mut pretrained = if stage == Stage::Dit && previous.is_none() {
        let path = dit
            .vae_checkpoint
            .as_deref()
            .unwrap_or_else(|| cfg.vae.training.run(Stage::Vae));
        let cp = load(path, compute.device)?;
        let vae = &cp.manifest;
        ensure!(
            vae.stage == Stage::Vae && vae.step > 0,
            "dit.vae_checkpoint must be a trained VAE"
        );
        manifest.model.latent = vae.model.latent;
        manifest.vae = Some(VaeMetadata {
            model: vae.model.clone(),
            tokens: vae.tokens.clone(),
        });
        log.line(format_args!(
            "Using VAE {} ({} latent channels)",
            path.display(),
            vae.model.latent
        ))?;
        Some(cp)
    } else {
        None
    };

    let mut source = BatchSource::new(
        &data.database,
        &manifest.selection.splits,
        training.batch_size,
        training.seed,
        &manifest.tokens,
        data.train_fraction,
        data.train_max_examples,
    )?;
    let mut validation = if training.validate_every != 0 && corpus.accepted.contains_key("valid") {
        Some(BatchSource::new(
            &data.database,
            &["valid".into()],
            training.batch_size,
            training.seed,
            &manifest.tokens,
            1.0,
            None,
        )?)
    } else {
        None
    };

    seed(training.seed, 0);
    let vs = nn::VarStore::new(compute.device);
    let net = Net::new(stage, &vs, &manifest.model, manifest.tokens.len());
    let mut optimizer = Optimizer::new(&vs, manifest.optimizer.clone(), manifest.dit_adamw, |name| {
        is_auxiliary(name) || (manifest.dit_adamw && name == "input.weight")
    })?;
    if let Some(cp) = &mut previous {
        restore(&vs, &mut cp.tensors, "model")?;
        optimizer.restore(&mut cp.tensors)?;
    }

    let frozen = match (stage, previous.as_mut()) {
        (Stage::Vae, _) => None,
        (Stage::Dit, Some(cp)) => Some(frozen_from(cp, compute.device, None)?),
        (Stage::Dit, None) => {
            log.line(format_args!("Measuring latent normalization on selected training data."))?;
            Some(frozen_from(
                pretrained.as_mut().context("missing pretrained VAE")?,
                compute.device,
                Some((&mut source, dit, &manifest.tokens)),
            )?)
        }
    };
    drop(previous);
    drop(pretrained);

    log.line(format_args!(
        "{}  {}  {} expressions  batch {} × {}  step {}  Muon + {}",
        stage.name(),
        compute.description,
        source.len(),
        training.batch_size,
        accumulation_steps,
        manifest.step,
        if manifest.dit_adamw { "AdamW" } else { "RMSprop" }
    ))?;
    catch_interrupts()?;
    let mut train_cache = None;
    let mut valid_cache = None;
    let mut prefetch = None;
    let pin_memory = dit.pin_prefetched_batches && matches!(compute.device, Device::Cuda(_));
    if dit.cache_latents && stage == Stage::Dit {
        let vae = frozen.as_ref().expect("DiT frozen VAE");
        let key = cache_key(&manifest, vae, cfg, &compute)?;
        let channels = manifest.model.latent as usize;
        let mut prepare = |source: &mut BatchSource| LatentCache::prepare(
            run, &key, source, compute.device, channels,
            |ink| encode_clean(vae, ink), || STOP.load(Ordering::Relaxed), log,
        );
        let path = prepare(&mut source)?;
        let cache = LatentCache::open(&path, channels)?;
        verify_cache(&mut source, &cache, vae, compute.device)?;
        if let Some(valid) = &mut validation {
            let path = prepare(valid)?;
            let cache = LatentCache::open(&path, channels)?;
            verify_cache(valid, &cache, vae, compute.device)?;
            valid_cache = Some(cache);
        }
        if dit.prefetch_batches > 0 {
            let worker_source = BatchSource::new(
                &data.database, &manifest.selection.splits, training.batch_size,
                training.seed, &manifest.tokens, data.train_fraction, data.train_max_examples,
            )?;
            let first = manifest.step.checked_mul(accumulation_steps).context("prefetch index overflow")?;
            prefetch = Some(Prefetch::new(worker_source, cache, first, dit.prefetch_batches, pin_memory));
        } else {
            train_cache = Some(cache);
        }
        log.line(format_args!("FP32 latent cache verified; using original batch plan."))?;
    }
    let mut saved_step = manifest.step;
    let mut start = Instant::now();
    let mut examples = 0;
    while !STOP.load(Ordering::Relaxed) && step_limit.is_none_or(|limit| manifest.step < limit) {
        let step = manifest.step;
        let update = step
            .checked_add(1)
            .context("training update index overflow")?;
        let end = update
            .checked_mul(accumulation_steps)
            .context("training batch index overflow")?;
        let microbatches = end - accumulation_steps..end;
        let total_rows = if source.len().is_multiple_of(training.batch_size) {
            training.batch_size * accumulation_steps
        } else {
            microbatches
                .clone()
                .map(|i| source.batch_len(i, true))
                .sum()
        };
        let report = update == 1 || update.is_multiple_of(training.log_every);
        let profiling = training.profile_every != 0 && update.is_multiple_of(training.profile_every);
        let mut profile = UpdateTimings::default();
        let mut phase = Instant::now();
        if profiling {
            if let Device::Cuda(index) = compute.device {
                tch::Cuda::synchronize(index as i64);
            }
            phase = Instant::now();
        }
        let update_start = phase;
        let mut metric_names = Vec::new();
        let mut metrics = Vec::new();
        optimizer.zero_grad()?;
        profile_boundary(profiling, compute.device, &mut phase, &mut profile.zero_grad);
        // Keep cached BF16 parameter copies until the optimizer changes the weights.
        runtime::autocast(compute.bf16, || -> Result<()> {
            for index in microbatches {
                let (out, rows) = if prefetch.is_some() || train_cache.is_some() {
                    let batch = if let Some(prefetch) = &prefetch {
                        prefetch.next(index)?
                    } else {
                        train_cache.as_ref().expect("cache")
                            .batch(&source.batch_ids(index, true))?
                    };
                    profile_boundary(profiling, Device::Cpu, &mut phase, &mut profile.batch_wait);
                    let batch = if pin_memory {
                        batch.to_device_async(compute.device)?
                    } else {
                        batch.to_device(compute.device)
                    };
                    profile_boundary(profiling, compute.device, &mut phase, &mut profile.transfer);
                    seed(training.seed, index + 1);
                    let out = net.cached_loss(&batch, true, frozen.as_ref().expect("cached VAE"), compute.dit_symbol_weight);
                    (out, batch.clean.size()[0])
                } else {
                    let (ink, tree, count) = source.batch_cpu(index, true)?;
                    profile_boundary(profiling, Device::Cpu, &mut phase, &mut profile.batch_wait);
                    let batch = (
                        ink.to_device(compute.device),
                        tree.to_device(compute.device),
                        count.to_device(compute.device),
                    );
                    profile_boundary(profiling, compute.device, &mut phase, &mut profile.transfer);
                    seed(training.seed, index + 1);
                    let out = if profiling {
                        if let Net::Dit(dit) = &net {
                            let vae = frozen.as_ref().expect("DiT frozen VAE");
                            let (ink, tree, count) = &batch;
                            let (clean, valid) = encode_clean(vae, ink);
                            let points = ink.select(-1, 3).sum_dim_intlist([1].as_slice(), false, Kind::Float);
                            profile_boundary(true, compute.device, &mut phase, &mut profile.vae);
                            dit_loss(dit, vae, &clean, &valid, tree, count, &points, true, compute.dit_symbol_weight)
                        } else {
                            net.loss(&batch, step, true, frozen.as_ref(), compute.dit_symbol_weight)
                        }
                    } else {
                        net.loss(&batch, step, true, frozen.as_ref(), compute.dit_symbol_weight)
                    };
                    (out, batch.0.size()[0])
                };
                profile_boundary(profiling, compute.device, &mut phase, &mut profile.forward);
                let weight = rows as f64 / total_rows as f64;
                runtime::autocast(false, || {
                    if accumulation_steps == 1 {
                        out.total.f_backward()
                    } else {
                        (&out.total * weight).f_backward()
                    }
                })
                .context("backpropagate training loss")?;
                profile_boundary(profiling, compute.device, &mut phase, &mut profile.backward);
                if report {
                    if metrics.is_empty() {
                        metric_names.extend(values(&out).map(|(name, _)| name));
                    }
                    let scalars: Vec<_> = values(&out).map(|(_, value)| value.detach()).collect();
                    metrics.push((weight, Tensor::stack(&scalars, 0)));
                    profile_boundary(profiling, compute.device, &mut phase, &mut profile.metrics);
                }
            }
            Ok(())
        })?;
        let norm = optimizer.step(step, |part| {
            let elapsed = match part {
                OptimizerPhase::GradNorm => &mut profile.grad_norm,
                OptimizerPhase::Muon => &mut profile.muon,
                OptimizerPhase::Auxiliary => &mut profile.aux,
            };
            profile_boundary(profiling, compute.device, &mut phase, elapsed);
        })?;
        manifest.step = update;
        examples += total_rows;
        if report {
            let (weights, samples): (Vec<_>, Vec<_>) = metrics.into_iter().unzip();
            let batch_values =
                Vec::<Vec<f64>>::try_from(Tensor::stack(&samples, 0).f_to_device(Device::Cpu)?)?;
            let mut averages = vec![0.; metric_names.len()];
            for (weight, row) in weights.into_iter().zip(batch_values) {
                for (average, value) in averages.iter_mut().zip(row) {
                    *average += weight * value;
                }
            }
            let report = metrics_text(
                metric_names
                    .into_iter()
                    .zip(averages)
                    .chain(std::iter::once(("grad", norm))),
            );
            profile_boundary(profiling, compute.device, &mut phase, &mut profile.metrics);
            log.line(format_args!(
                "step {:>8}  {:>7.1} expr/s  {report}",
                manifest.step,
                examples as f64 / start.elapsed().as_secs_f64().max(0.001)
            ))?;
            start = Instant::now();
            examples = 0;
        }
        if profiling {
            let total = phase.duration_since(update_start).as_secs_f64() * 1000.;
            log.line(format_args!(
                "profile step {update} (ms, synchronized)  total {total:.2}  rows {total_rows}  microbatches {accumulation_steps}  zero_grad {:.2}  batch_wait {:.2}  transfer {:.2}  vae {:.2}  forward {:.2}  backward {:.2}  metrics {:.2}  grad_norm {:.2}  muon {:.2}  aux {:.2}",
                profile.zero_grad, profile.batch_wait, profile.transfer, profile.vae,
                profile.forward, profile.backward, profile.metrics, profile.grad_norm,
                profile.muon, profile.aux,
            ))?;
        }
        if manifest.step.is_multiple_of(training.save_every) {
            save(
                &latest,
                &manifest,
                &vs,
                &optimizer,
                frozen.as_ref(),
                log,
            )?;
            saved_step = manifest.step;
        }
        if let Some(valid) = &mut validation
            && manifest.step.is_multiple_of(training.validate_every)
            && !STOP.load(Ordering::Relaxed)
        {
            let started = Instant::now();
            let metrics = compute.validate(
                &net,
                frozen.as_ref(),
                valid,
                training.validation_batches,
                manifest.step,
                cfg.evaluation.seed,
                valid_cache.as_ref(),
            )?;
            log.line(format_args!(
                "valid {:>7}  {metrics}  validation_ms {:.1}",
                manifest.step, started.elapsed().as_secs_f64() * 1000.
            ))?;
        }
    }
    if manifest.step != saved_step {
        save(
            &latest,
            &manifest,
            &vs,
            &optimizer,
            frozen.as_ref(),
            log,
        )?;
    }
    Ok(())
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
    let compute = Compute::new(cfg)?;
    let mut cp = load(&eval.checkpoint, compute.device)?;
    let corpus = corpus::metadata(&cfg.data.database)?;
    ensure!(
        corpus.fingerprint == cp.manifest.corpus,
        "evaluation corpus differs from the checkpoint"
    );
    let vs = nn::VarStore::new(compute.device);
    let net = Net::new(
        cp.manifest.stage,
        &vs,
        &cp.manifest.model,
        cp.manifest.tokens.len(),
    );
    restore(&vs, &mut cp.tensors, "model")?;
    let frozen = if cp.manifest.stage == Stage::Dit {
        Some(frozen_from(&mut cp, compute.device, None)?)
    } else {
        None
    };
    let mut source = BatchSource::new(
        &cfg.data.database,
        std::slice::from_ref(&eval.split),
        eval.batch_size,
        eval.seed,
        &cp.manifest.tokens,
        1.0,
        None,
    )?;
    let limit = eval.max_batches.unwrap_or_else(|| source.batches());
    let step = cp.manifest.step;
    let metrics = compute.validate(&net, frozen.as_ref(), &mut source, limit, step, eval.seed, None)?;
    println!("{}  step {}  {metrics}", eval.split, step);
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
        svg.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("svg")),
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
    let compute = Compute::new(cfg)?;
    let mut cp = load(checkpoint, compute.device)?;
    let saved = &cp.manifest;
    ensure!(
        saved.stage == Stage::Dit && saved.step > 0,
        "sampling requires a trained DiT checkpoint"
    );
    ensure!(
        rows.len() <= saved.max_tokens,
        "expression exceeds the {} node limit",
        saved.max_tokens
    );
    ensure!(
        request
            .points
            .is_none_or(|count| count as usize <= saved.max_points),
        "--points must be between 1 and {}",
        saved.max_points
    );
    let vocab: HashMap<_, _> = saved.tokens.iter().cloned().zip(0_i64..).collect();
    let mut unknown: Vec<_> = rows
        .iter()
        .map(|row| row.0.as_str())
        .filter(|&name| !vocab.contains_key(name))
        .collect();
    unknown.sort_unstable();
    unknown.dedup();
    ensure!(
        unknown.is_empty(),
        "symbols outside the training vocabulary: {}",
        unknown.join(", ")
    );
    let tree = Tensor::from_slice(&relast::encode(&rows, &vocab))
        .view([1, rows.len() as i64, 4])
        .to_device(compute.device);
    let count = Tensor::from_slice(&[relast::symbol_count(&rows)]).to_device(compute.device);
    let vs = nn::VarStore::new(compute.device);
    let dit = MathDit::new(&vs.root(), &saved.model, saved.tokens.len() as i64);
    let options = SampleOptions {
        max_points: saved.max_points as i64,
        steps: request.steps,
        seed: request.seed.unwrap_or_else(rand::random) as i64,
        points: request.points,
        guidance: request.guidance,
        length_variation: request.length_variation,
    };
    restore(&vs, &mut cp.tensors, "model")?;
    let frozen = frozen_from(&mut cp, compute.device, None)?;
    let generated = no_grad(|| {
        dit.generate(
            &frozen.model,
            &tree,
            &count,
            (&frozen.mean, &frozen.std),
            &options,
        )
    });
    let data = Vec::<f32>::try_from(&generated.to_device(Device::Cpu).flatten(0, -1))?;
    let points: Vec<_> = data
        .chunks_exact(3)
        .map(|item| [item[0], item[1], item[2]])
        .collect();
    let strokes = render::save_sample(
        &points,
        render::Sample {
            svg,
            raw: request.json.as_deref(),
            threshold: request.pen_threshold,
            seed: options.seed as u64,
            latex,
            padding: request.padding,
            pen_width: request.pen_width,
        },
    )?;
    println!(
        "Saved {strokes} strokes to {}  seed {}",
        svg.display(),
        options.seed as u64
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dit_trains_and_resumes_with_an_independent_vae() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let archive = root.join("ink.tgz");
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
            File::create(&archive)?,
            flate2::Compression::fast(),
        ));
        for (split, count, latex) in [("synthetic", 2, "x"), ("train", 33, "y+x")] {
            for i in 0..count {
                let xml = format!(
                    r#"<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">{latex}</annotation><trace>0 0, 2 1, 3 3</trace></ink>"#
                );
                let mut header = tar::Header::new_gnu();
                header.set_size(xml.len() as u64);
                tar.append_data(&mut header, format!("{split}/{i}.inkml"), xml.as_bytes())?;
            }
        }
        tar.into_inner()?.finish()?;

        let mut cfg: Config = toml_edit::de::from_str("")?;
        cfg.vae.model.width = 16;
        cfg.vae.model.heads = 2;
        cfg.vae.model.latent = 4;
        cfg.vae.model.layers = 1;
        cfg.vae.optimizer.muon_bf16 = false;
        cfg.dit.optimizer.muon_bf16 = false;
        cfg.vae.training.run = Some(root.join("vae-fixture"));
        cfg.dit.training.run = Some(root.join("dit-fixture"));
        cfg.vae.training.steps = Some(1);
        cfg.dit.training.steps = Some(1);
        cfg.vae.training.quiet = true;
        cfg.dit.training.quiet = true;
        cfg.vae.training.validate_every = 0;
        cfg.dit.training.validate_every = 0;
        let compute = || Ok(Compute {
            device: Device::Cpu,
            bf16: false,
            description: "synthetic fixture".into(),
            dit_symbol_weight: 0.05,
        });

        cfg.data.database = root.join("vae.sqlite");
        cfg.data.train_splits = vec!["synthetic".into()];
        let vae_data = corpus::prepare(
            &archive,
            &cfg.data.database,
            &cfg.data.train_splits,
            None,
            32,
            16,
            0.2,
        )?;
        train_with(&cfg, Stage::Vae, false, compute)?;
        let vae_log = fs::read_to_string(cfg.vae.training.run(Stage::Vae).join("train.log"))?;
        assert!(vae_log.contains("Saved step 1"));

        cfg.data.database = root.join("dit.sqlite");
        cfg.data.train_splits = vec!["train".into()];
        cfg.data.train_max_examples = Some(32);
        cfg.dit.training.seed += 1;
        cfg.dit.training.batch_size = 12;
        cfg.dit.accumulation_steps = 2;
        cfg.dit.model.width = 32;
        cfg.dit.model.heads = 4;
        cfg.dit.model.latent = 8;
        cfg.dit.model.dit_rope = true;
        let dit_data = corpus::prepare(
            &archive,
            &cfg.data.database,
            &cfg.data.train_splits,
            None,
            32,
            16,
            0.2,
        )?;
        assert_eq!(dit_data.accepted["train"], 33);
        assert_ne!(vae_data.fingerprint, dit_data.fingerprint);
        train_with(&cfg, Stage::Dit, false, compute)?;
        let start_log = fs::read_to_string(cfg.dit.training.run(Stage::Dit).join("train.log"))?;
        assert!(start_log.contains("Saved step 1"));

        let cached_run = root.join("dit-cached");
        fs::create_dir_all(&cached_run)?;
        fs::copy(cfg.dit.training.run(Stage::Dit).join(LATEST), cached_run.join(LATEST))?;

        cfg.dit.training.steps = Some(2);
        cfg.dit.vae_checkpoint = Some(root.join("missing.ot"));
        cfg.dit.accumulation_steps = 1;
        let error = train_with(&cfg, Stage::Dit, true, compute).unwrap_err();
        assert!(error.to_string().contains("accumulation"));
        cfg.dit.accumulation_steps = 2;
        train_with(&cfg, Stage::Dit, true, compute)?;
        let resumed_log = fs::read_to_string(cfg.dit.training.run(Stage::Dit).join("train.log"))?;
        assert!(resumed_log.starts_with(&start_log));
        assert!(resumed_log.contains("| resume ==="));
        assert!(resumed_log.contains("diffmath: resume requires"));
        assert!(resumed_log.contains("Saved step 2"));
        let mut saved = load(cfg.dit.training.run(Stage::Dit), Device::Cpu)?;
        assert_eq!(saved.manifest.step, 2);
        assert_eq!(saved.manifest.accumulation_steps, 2);
        assert_eq!(saved.manifest.selection.max_examples, Some(32));
        assert_eq!(saved.manifest.model.width, 32);
        assert_eq!(saved.manifest.model.latent, 4);
        assert!(saved.manifest.model.dit_rope);
        assert!(saved.tensors.contains_key("model.position.weight"));
        assert_eq!(saved.manifest.vae.as_ref().unwrap().model.width, 16);

        let source = cfg.dit.training.run(Stage::Dit);
        let portable = root.join("dit.safetensors");
        convert_checkpoint(source, &portable)?;
        let legacy: HashMap<_, _> =
            Tensor::load_multi_with_device(last(source), Device::Cpu)?.into_iter().collect();
        let exported = Tensor::read_safetensors(&portable)?;
        assert_eq!(exported.len(), legacy.len());
        for (name, value) in exported {
            let reference = &legacy[&name];
            assert_eq!(value.kind(), reference.kind(), "{name}");
            assert_eq!(value.size(), reference.size(), "{name}");
            assert!(value.equal(reference), "{name}");
        }
        assert!(convert_checkpoint(source, &portable).is_err());

        cfg.dit.vae_checkpoint = None;
        cfg.dit.training.run = Some(root.join("dit-uninterrupted"));
        train_with(&cfg, Stage::Dit, false, compute)?;
        let uninterrupted = load(cfg.dit.training.run(Stage::Dit), Device::Cpu)?;
        for (name, tensor) in &saved.tensors {
            assert!(
                tensor.equal(&uninterrupted.tensors[name]),
                "{name} differs after resume"
            );
        }

        cfg.dit.training.run = Some(cached_run);
        cfg.dit.cache_latents = true;
        cfg.dit.prefetch_batches = 2;
        cfg.dit.training.profile_every = 1;
        train_with(&cfg, Stage::Dit, true, compute)?;
        let cache_log = fs::read_to_string(cfg.dit.training.run(Stage::Dit).join("train.log"))?;
        assert!(cache_log.contains("FP32 latent cache verified"));
        let profile_line = cache_log
            .lines()
            .find(|line| line.starts_with("profile step 2"))
            .context("missing timing for profiled update")?;
        for field in ["total", "batch_wait", "transfer", "forward", "backward", "grad_norm", "muon", "aux"] {
            let millis = profile_line.split_whitespace().skip_while(|word| *word != field)
                .nth(1).with_context(|| format!("missing {field} timing"))?.parse::<f64>()?;
            assert!(millis.is_finite() && millis >= 0., "invalid {field} timing");
        }
        assert!(cache_log.lines().any(|line| line.starts_with("Saved step 2") && line.contains("save_ms")));
        let cached = load(cfg.dit.training.run(Stage::Dit), Device::Cpu)?;
        assert_eq!(cached.manifest.step, saved.manifest.step);
        for (name, tensor) in &saved.tensors {
            let other = &cached.tensors[name];
            if tensor.kind() == Kind::Float {
                assert!(tensor.allclose(other, 1e-4, 1e-5, false), "{name} differs after cached resume");
            } else {
                assert!(tensor.equal(other), "{name} differs after cached resume");
            }
        }

        let vs = nn::VarStore::new(Device::Cpu);
        let tokens = &saved.manifest.tokens;
        let dit = MathDit::new(&vs.root(), &saved.manifest.model, tokens.len() as i64);
        let vocab = tokens.iter().cloned().zip(0_i64..).collect();
        let rows = relast::parse("y+x")?;
        let tree =
            Tensor::from_slice(&relast::encode(&rows, &vocab)).view([1, rows.len() as i64, 4]);
        let count = Tensor::from_slice(&[relast::symbol_count(&rows)]);
        restore(&vs, &mut saved.tensors, "model")?;
        let frozen = frozen_from(&mut saved, Device::Cpu, None)?;
        let generated = dit.generate(
            &frozen.model,
            &tree,
            &count,
            (&frozen.mean, &frozen.std),
            &SampleOptions {
                max_points: 32,
                steps: 3,
                seed: 42,
                points: Some(13),
                guidance: 1.,
                length_variation: 0.,
            },
        );
        assert_eq!(generated.size(), [13, 3]);
        assert!(bool::try_from(generated.isfinite().all())?);

        let token_ids = Vec::<i64>::try_from(frozen.symbol_ids.unwrap())?;
        for (token, id) in saved.manifest.tokens.iter().zip(token_ids) {
            assert_eq!(
                id,
                match token.as_str() {
                    "<pad>" => 0,
                    "x" => 2,
                    _ => 1,
                }
            );
        }
        Ok(())
    }
}
