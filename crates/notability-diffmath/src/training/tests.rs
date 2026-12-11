use super::*;
use crate::config::Precision;

#[test]
fn latent_normalization_fits_real_tokens_and_keeps_constant_channels_invertible() -> Result<()> {
    let mut stats = LatentStats::new(3);
    stats.add(&[2., -4., 8., f32::NAN, 999., 999.], &[1, 0])?;
    stats.add(&[6., 2., 8.], &[1])?;
    let (mean, std) = stats.finish()?;
    assert_eq!(stats.tokens, 2);
    assert_eq!(mean, [4., -1., 8.]);
    assert_eq!(std, [2., 3., 0.01]);
    assert!(stats.add(&[f32::NAN, 0., 0.], &[1]).is_err());
    Ok(())
}

#[test]
fn latent_cache_key_survives_embedding_frozen_vae_in_dit_checkpoint() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let standalone = temp.path().join("vae.safetensors");
    let embedded = temp.path().join("dit.safetensors");
    let weights = TensorData::new(vec![1_f32, 2.], [2]);
    let mean = TensorData::new(vec![0_f32, 1.], [2]);
    let std = TensorData::new(vec![2_f32, 3.], [2]);
    checkpoint::save(
        &standalone,
        vec![(
            "model.encoder.weight".into(),
            Entry::float_data(weights.clone(), vec![2])?,
        )],
    )?;
    checkpoint::save(
        &embedded,
        vec![
            (
                "vae.encoder.weight".into(),
                Entry::float_data(weights, vec![2])?,
            ),
            (
                "latent.mean".into(),
                Entry::float_data(mean.clone(), vec![2])?,
            ),
            (
                "latent.std".into(),
                Entry::float_data(std.clone(), vec![2])?,
            ),
        ],
    )?;
    let fresh = hash_cache_tensors(
        Sha256::new(),
        &Archive::open(&standalone)?.tensors()?,
        false,
        || Ok(vec![mean, std]),
    )?;
    let resumed = hash_cache_tensors(
        Sha256::new(),
        &Archive::open(&embedded)?.tensors()?,
        false,
        || unreachable!("normalization is already in the checkpoint"),
    )?;
    assert_eq!(fresh, resumed);
    Ok(())
}

#[test]
fn personal_run_loads_dit_and_vae_without_base_optimizer_state() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut cfg = Config::default();
    cfg.data.prepare_splits = vec!["train".into(), "valid".into()];
    cfg.runtime.precision = Precision::Fp32;
    cfg.runtime.vram_limit_gib = None;
    cfg.runtime.require_hard_vram_limit = false;
    let base_path = temp.path().join("base.safetensors");
    let run = temp.path().join("personal");
    let settings = Finetune { base_checkpoint: Some(base_path.clone()), steps: 1, learning_rate_scale: 0.1 };
    cfg.dit.training.run = Some(run.clone());
    cfg.dit.training.steps = Some(settings.steps);
    cfg.dit.training.batch_size = 1;
    cfg.dit.training.seed = 42;
    cfg.dit.training.save_every = 100;
    cfg.dit.training.validate_every = 1;
    cfg.dit.cache_latents = false;
    cfg.dit.prefetch_batches = 0;
    cfg.dit.sampling.every = 0;
    cfg.data.dataset_dir = temp.path().join("data");
    let folder = cfg.data.dataset_dir.join("mathwriting");
    fs::create_dir_all(&folder)?;
    cfg.data.max_points = 32;
    cfg.data.max_tokens = 8;
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        File::create(folder.join("mathwriting-2024.tgz"))?,
        flate2::Compression::fast(),
    ));
    for i in 1..=32 {
        let symbol = if i % 2 == 0 { "x" } else { "y" };
        let height = f64::from(i) / 32.;
        let xml = format!(
            r#"<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">{symbol}</annotation><trace>0 0, 1 {height}, 2 0</trace></ink>"#
        );
        let mut header = tar::Header::new_gnu();
        header.set_size(xml.len() as u64);
        header.set_mode(0o644);
        tar.append_data(&mut header, format!("train/{i}.inkml"), xml.as_bytes())?;
    }
    tar.into_inner()?.finish()?;
    cfg.data.database = corpus::prepare_selected(&cfg.data, &["mathwriting".into()])?;
    let corpus = corpus::metadata(&cfg.data.database)?;
    let tokens = ["<pad>", "<unk>", "y", "x"].map(str::to_owned).to_vec();
    let model = ModelConfig {
        width: 32,
        latent: 8,
        heads: 2,
        layers: 1,
        ..ModelConfig::default()
    };
    let base = Manifest {
        version: VERSION,
        stage: Stage::Dit,
        step: 500,
        corpus: "base-corpus".into(),
        relast_version: crate::relast::VERSION,
        max_points: 32,
        max_tokens: 8,
        tokens: tokens.clone(),
        model: model.clone(),
        optimizer: OptimizerConfig {
            full_adamw: true,
            ..OptimizerConfig::default()
        },
        dit_adamw: true,
        vae: Some(VaeMetadata {
            model,
            tokens: tokens.clone(),
        }),
        finetune: None,
        selection: DataSelection {
            splits: vec!["train".into()],
            fraction: 1.,
            max_examples: None,
            seed: 42,
        },
        batch_size: 128,
        accumulation_steps: 1,
        migrations: Vec::new(),
    };
    let device = &Device::flex();
    let dit_weights = Parameters::new(None, "model", device);
    Net::load(
        &ModelWeights::new(&dit_weights, false, false),
        &base,
        device,
    )?;
    let vae_weights = Parameters::new(None, "vae", device);
    let vae = base.vae.as_ref().unwrap();
    MathVae::load(
        &ModelWeights::new(&vae_weights, false, false),
        &vae.model,
        vae.tokens.len(),
        device,
    )?;
    let mut entries = vec![
        ("manifest".into(), Entry::bytes(serde_json::to_vec(&base)?)),
        (
            "latent.mean".into(),
            Entry::float(Tensor::<1>::ones([8], device))?,
        ),
        (
            "latent.std".into(),
            Entry::float(Tensor::<1>::full([8], 2., device))?,
        ),
    ];
    entries.extend(dit_weights.entries("model")?);
    entries.extend(vae_weights.entries("vae")?);
    // Omit base optimizer tensors so this fails if startup tries to resume them.
    checkpoint::save(&base_path, entries)?;

    fs::create_dir(&run)?;
    let mut log = RunLog::open(&run, true)?;
    train_on(&cfg, Stage::Dit, false, Some(&settings), &mut log, |_| {
        Ok(Gpu::test_cpu())
    })?;
    let report = fs::read_to_string(run.join("train.log"))?;
    assert!(report.contains("length_mae") && report.contains("length_bias"), "{report}");
    let personal_file = Archive::open(&run)?;
    let personal = personal_file.tensors()?;
    let saved = decode(&personal)?;
    assert_eq!(saved.step, 1);
    assert_eq!(saved.corpus, corpus.fingerprint);
    assert_eq!(saved.tokens, tokens);
    assert_eq!(saved.model, base.model);
    assert_eq!(saved.optimizer.adamw_lr, base.optimizer.adamw_lr * 0.1);
    assert_eq!(saved.finetune.unwrap().step, 500);
    let base_file = Archive::open(&base_path)?;
    let original = base_file.tensors()?;
    let mut changed = false;
    for (name, tensor) in original.tensors() {
        if name.starts_with("vae.") || name.starts_with("latent.") {
            assert_eq!(personal.tensor(&name)?.data(), tensor.data(), "{name}");
        } else if name.starts_with("model.") {
            changed |= personal.tensor(&name)?.data() != tensor.data();
        }
    }
    assert!(changed, "fine-tuning must update the DiT");
    fs::remove_file(base_path)?;
    train_on(&cfg, Stage::Dit, true, Some(&settings), &mut log, |_| {
        bail!("a completed personal run should return before requesting a device")
    })?;
    assert!(
        train_on(&cfg, Stage::Dit, true, None, &mut log, |_| {
            bail!("the base training command must reject a personal checkpoint")
        })
        .unwrap_err()
        .to_string()
        .contains("checkpoint fine-tuning provenance")
    );
    Ok(())
}

#[test]
fn progress_samples_keep_the_same_prompts_at_each_step() -> Result<()> {
    let device = &Device::flex();
    let config = DitSampling {
        every: 10,
        expressions: vec!["x-2".into()],
        steps: 2,
        guidance: vec![1.5, 2.0],
        ..DitSampling::default()
    };
    let tokens = ["<pad>", "<unk>", "x", "-", "2"].map(str::to_owned).to_vec();
    let model = ModelConfig {
        width: 32,
        latent: 8,
        heads: 2,
        layers: 1,
        dit_rope: true,
        ..ModelConfig::default()
    };
    let mut manifest = Manifest {
        version: VERSION,
        stage: Stage::Dit,
        step: config.every,
        corpus: "fixture".into(),
        relast_version: crate::relast::VERSION,
        max_points: 16,
        max_tokens: 8,
        tokens: tokens.clone(),
        model: model.clone(),
        optimizer: OptimizerConfig::default(),
        dit_adamw: true,
        vae: None,
        finetune: None,
        selection: DataSelection {
            splits: vec!["train".into()],
            fraction: 1.,
            max_examples: None,
            seed: 42,
        },
        batch_size: 1,
        accumulation_steps: 1,
        migrations: Vec::new(),
    };
    let weights = Parameters::new(None, "model", device);
    let dit = MathDit::load(&ModelWeights::new(&weights, false, false), &model, tokens.len(), device)?;
    let weights = Parameters::new(None, "vae", device);
    let frozen = FrozenVae {
        model: FrozenModel::Fixed(Box::new(MathVae::load(
            &ModelWeights::new(&weights, false, false),
            &model,
            tokens.len(),
            device,
        )?)),
        weights,
        mean: Tensor::zeros([8], device),
        std: Tensor::ones([8], device),
    };
    let run = tempfile::tempdir()?;
    let mut log = RunLog::open(run.path(), true)?;
    for step in [config.every, config.every, 2 * config.every] {
        manifest.step = step;
        sample_progress(run.path(), &config, &manifest, &dit, &frozen, device, &mut log)?;
        let directory = run.path().join(format!("samples/step-{step:07}"));
        assert_eq!(fs::read_dir(&directory)?.count(), 2);
        for name in ["01-guidance-1.5.svg", "01-guidance-2.svg"] {
            let svg = fs::read_to_string(directory.join(name))?;
            assert!(svg.contains("<title>x-2</title>"));
        }
    }
    Ok(())
}

// The independent migration operation is CPU-only even when the checkpoint
// originated on ROCm. Exercise it without constructing any Burn tensors.
#[test]
fn migration_metadata_only_preserves_checkpoint_bytes() -> Result<()> {
    use std::io::Write;
    let tmp = tempfile::tempdir()?;
    let mut cfg = Config::default();
    cfg.data.dataset_dir = tmp.path().join("data");
    cfg.data.max_points = 32;
    cfg.data.max_tokens = 8;
    for (name, label) in [("old", "x"), ("new", "y")] {
        let folder = cfg.data.dataset_dir.join(name);
        fs::create_dir_all(&folder)?;
        let mut gzip = flate2::write::GzEncoder::new(File::create(folder.join("ink.jsonl.gz"))?, flate2::Compression::fast());
        for i in 1..=32 {
            writeln!(gzip, "{}", serde_json::json!({"id": i.to_string(), "latex": label,
                "strokes": [[[0.,0.],[1.,i as f64 / 32.],[2.,0.]]]}))?;
        }
        gzip.finish()?;
    }
    let old = corpus::prepare_selected(&cfg.data, &["old".into()])?;
    let manifest = Manifest {
        version: VERSION, stage: Stage::AdaptiveVae, step: 123,
        corpus: corpus::metadata(&old)?.fingerprint, relast_version: crate::relast::VERSION,
        max_points: 32, max_tokens: 8,
        tokens: vec!["<pad>".into(), "<unk>".into(), "x".into()],
        model: ModelConfig { width: 32, latent: 8, heads: 2, layers: 1, adaptive: Some(Default::default()), ..Default::default() },
        optimizer: OptimizerConfig::default(), dit_adamw: false, vae: None, finetune: None,
        selection: DataSelection { splits: vec!["train".into()], fraction: 1., max_examples: None, seed: 42 },
        batch_size: 1, accumulation_steps: 1, migrations: Vec::new(),
    };
    let legacy = tmp.path().join("legacy.safetensors");
    let mut legacy_manifest = serde_json::to_value(&manifest)?;
    legacy_manifest["stage"] = serde_json::json!("vae");
    legacy_manifest["model"].as_object_mut().unwrap().remove("adaptive");
    checkpoint::save(&legacy, vec![("manifest".into(), Entry::bytes(serde_json::to_vec(&legacy_manifest)?))])?;
    let error = checkpoint_corpus(&cfg, &legacy, Stage::AdaptiveVae).unwrap_err();
    assert!(error.to_string().contains("legacy VAE execution is retired"));
    let run = tmp.path().join("vae-fixture");
    fs::create_dir(&run)?;
    let latest = run.join(LATEST);
    checkpoint::save(&latest, vec![
        ("manifest".into(), Entry::bytes(serde_json::to_vec(&manifest)?)),
        ("model.fixture".into(), Entry::bytes(vec![1,2,3,4])),
        ("optimizer.fixture".into(), Entry::bytes(vec![5,6,7,8])),
    ])?;
    let before = fs::read(&latest)?;
    let sets = ["old".into(), "new".into()];
    migrate(&cfg, Stage::AdaptiveVae, &run, &sets)?;
    let archive = Archive::open(&latest)?;
    let tensors = archive.tensors()?;
    let updated = decode(&tensors)?;
    assert_eq!(updated.step, 123);
    assert_eq!(updated.tokens, manifest.tokens);
    assert_eq!(updated.optimizer, manifest.optimizer);
    assert_eq!(updated.migrations.len(), 1);
    assert_ne!(updated.corpus, manifest.corpus);
    assert_eq!(tensors.tensor("model.fixture")?.data(), &[1,2,3,4]);
    assert_eq!(tensors.tensor("optimizer.fixture")?.data(), &[5,6,7,8]);
    assert_eq!(fs::read(run.join("before-data-migration-123-1.safetensors"))?, before);
    let after = fs::read(&latest)?;
    migrate(&cfg, Stage::AdaptiveVae, &run, &sets)?;
    assert_eq!(fs::read(latest)?, after);
    Ok(())
}

#[test]
fn adaptive_vae_migration_preserves_step_and_checkpoint_vocabulary() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut cfg = Config::default();
    cfg.runtime.precision = Precision::Fp32;
    cfg.adaptive_vae.optimizer.muon_bf16 = false;
    cfg.adaptive_vae.training.run = Some(temp.path().join("base"));
    cfg.adaptive_vae.training.steps = Some(1);
    cfg.adaptive_vae.training.batch_size = 1;
    cfg.adaptive_vae.training.save_every = 1;
    cfg.adaptive_vae.training.validate_every = 0;
    cfg.adaptive_vae.prefetch_batches = 0;
    cfg.data.dataset_dir = temp.path().join("datasets");
    cfg.data.max_points = 32;
    cfg.data.max_tokens = 8;
    for (name, label) in [("old", "x"), ("new", "y")] {
        use std::io::Write;
        let folder = cfg.data.dataset_dir.join(name);
        fs::create_dir_all(&folder)?;
        let mut gzip = flate2::write::GzEncoder::new(File::create(folder.join("ink.jsonl.gz"))?, flate2::Compression::fast());
        for i in 1..=32 {
            writeln!(gzip, "{}", serde_json::json!({"id":i.to_string(),"latex":label,"strokes":[[[0.,0.],[1.,i as f64 / 32.],[2.,0.]]]}))?;
        }
        gzip.finish()?;
    }
    cfg.data.database = corpus::prepare_selected(&cfg.data, &["old".into()])?;
    let run = cfg.adaptive_vae.training.run(Stage::AdaptiveVae).to_owned();
    fs::create_dir(&run)?;
    let mut log = RunLog::open(&run, true)?;
    train_on(&cfg, Stage::AdaptiveVae, false, None, &mut log, |_| Ok(Gpu::test_cpu()))?;
    let before_bytes = fs::read(run.join(LATEST))?;
    let original = Archive::open(&run)?;
    let original_tensors = original.tensors()?;
    let original_manifest = decode(&original_tensors)?;
    assert_eq!(original_manifest.step, 1);
    assert_eq!(original_manifest.batch_size, 1);
    cfg.data.database = corpus::prepare_selected(&cfg.data, &["old".into(), "new".into()])?;
    cfg.adaptive_vae.training.steps = Some(2);
    cfg.adaptive_vae.training.batch_size = 4;
    let error = train_on(&cfg, Stage::AdaptiveVae, true, None, &mut log, |_| bail!("must reject before device"));
    assert!(error.unwrap_err().to_string().contains("corpus changed"));
    // Independent migration must preserve every non-manifest tensor byte.
    migrate(&cfg, Stage::AdaptiveVae, &run, &["old".into(), "new".into()])?;
    let migrated = Archive::open(&run)?;
    let migrated_tensors = migrated.tensors()?;
    let migrated_manifest = decode(&migrated_tensors)?;
    assert_eq!(migrated_manifest.step, 1);
    assert_eq!(migrated_manifest.migrations.len(), 1);
    for (name, tensor) in original_tensors.tensors() {
        if name != "manifest" {
            let other = migrated_tensors.tensor(&name)?;
            assert_eq!(tensor.dtype(), other.dtype());
            assert_eq!(tensor.shape(), other.shape());
            assert_eq!(tensor.data(), other.data(), "{name}");
        }
    }
    // Repeating the command is idempotent.
    migrate(&cfg, Stage::AdaptiveVae, &run, &["new".into(), "old".into()])?;
    train_on(&cfg, Stage::AdaptiveVae, true, None, &mut log, |_| Ok(Gpu::test_cpu()))?;
    let after = Archive::open(&run)?;
    let after_tensors = after.tensors()?;
    assert_eq!(decode(&after_tensors)?.batch_size, 1);
    let manifest = decode(&after_tensors)?;
    assert_eq!(manifest.step, 2);
    assert_eq!(manifest.tokens, original_manifest.tokens);
    assert_eq!(manifest.optimizer, original_manifest.optimizer);
    assert_eq!(manifest.migrations.len(), 1);
    assert_eq!(manifest.migrations[0].step, 1);
    assert_eq!(manifest.migrations[0].previous, original_manifest.corpus);
    assert_eq!(manifest.migrations[0].next, manifest.corpus);
    assert_eq!(fs::read(run.join("before-data-migration-1-1.safetensors"))?, before_bytes);
    train_on(&cfg, Stage::AdaptiveVae, true, None, &mut log, |_| bail!("completed run should not request GPU"))?;
    Ok(())
}
