use super::*;
use crate::config::{Precision, Runtime};
use burn::tensor::DType;

#[test]
fn personal_run_loads_dit_and_vae_without_base_optimizer_state() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut cfg: Config = toml_edit::de::from_str(include_str!("../../diffmath-personal.toml"))?;
    let mut settings = cfg.finetune.take().unwrap();
    let base_path = temp.path().join("base.safetensors");
    settings.base_checkpoint = Some(base_path.clone());
    settings.run = temp.path().join("personal");
    settings.steps = 1;
    settings.batch_size = 1;
    cfg.dit.training = settings.training()?;
    cfg.dit.cache_latents = false;
    cfg.dit.prefetch_batches = 0;
    cfg.dit.sampling.every = 0;
    cfg.data.archive = temp.path().join("ink.tgz");
    cfg.data.database = temp.path().join("ink.sqlite");
    let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(
        File::create(&cfg.data.archive)?,
        flate2::Compression::fast(),
    ));
    for (split, symbol) in [("train", "x"), ("valid", "y")] {
        let xml = format!(
            r#"<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">{symbol}</annotation><trace>0 0, 1 1, 2 2</trace></ink>"#
        );
        let mut header = tar::Header::new_gnu();
        header.set_size(xml.len() as u64);
        header.set_mode(0o644);
        tar.append_data(&mut header, format!("{split}/ink.inkml"), xml.as_bytes())?;
    }
    tar.into_inner()?.finish()?;
    let corpus = corpus::prepare(
        &cfg.data.archive,
        &cfg.data.database,
        &cfg.data.prepare_splits,
        None,
        32,
        8,
        0.1,
    )?;
    let tokens = ["<pad>", "<unk>", "y", "x"].map(str::to_owned).to_vec();
    let model = ModelConfig {
        paper_dit: true,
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
    let device = &Device::ndarray();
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

    fs::create_dir(&settings.run)?;
    let mut log = RunLog::open(&settings.run, true)?;
    train_on(&cfg, Stage::Dit, false, Some(&settings), &mut log, |_| {
        Ok(Gpu::test_cpu())
    })?;
    let personal_file = Archive::open(&settings.run)?;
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
        .contains("finetune_dit --resume")
    );
    Ok(())
}

#[test]
fn progress_samples_keep_the_same_prompts_at_each_step() -> Result<()> {
    let cfg: Config = toml_edit::de::from_str(include_str!("../../diffmath-paper.toml"))?;
    cfg.dit.validate()?;
    let device = &Device::ndarray();
    let config = DitSampling {
        every: 10,
        expressions: vec!["x-2".into()],
        steps: 2,
        guidance: vec![1.5, 2.0],
        ..DitSampling::default()
    };
    let tokens = ["<pad>", "<unk>", "x", "-", "2"].map(str::to_owned).to_vec();
    let model = ModelConfig {
        paper_dit: true,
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
        model: MathVae::load(
            &ModelWeights::new(&weights, false, false),
            &model,
            tokens.len(),
            device,
        )?,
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

fn check_gradients(
    master: &Parameters<'_>,
    gradients: &BTreeMap<String, Tensor<1>>,
) -> Result<f32> {
    let values = master.values.borrow();
    assert_eq!(gradients.len(), values.len());
    for (name, grad) in gradients {
        let parameter = &values[name];
        assert_eq!(grad.dtype(), DType::F32, "{name}");
        assert_eq!(parameter.value.dtype(), DType::F32, "{name}");
        assert_eq!(grad.dims(), parameter.value.dims(), "{name}");
    }
    let norm = Optimizer::gradient_norm(gradients)?.try_into_scalar::<f32>()?;
    assert!(norm.is_finite() && norm > 0.);
    Ok(norm)
}

#[test]
#[ignore = "requires a BF16-capable ROCm GPU"]
fn mixed_precision_reuses_weights_and_preserves_masked_shapes() -> Result<()> {
    let gpu = runtime::rocm(&Runtime {
        precision: Precision::Bf16,
        ..Runtime::default()
    })?;
    eprintln!("{}", gpu.description());
    let transfer_device = gpu.device.clone();
    let prefetch = Prefetch::new(1, 2, move |index| {
        let mut data = TensorData::new(vec![index as f32; 16], [16]);
        transfer_device.staging(std::iter::once(&mut data));
        Ok(Tensor::<1>::from_data(data, &transfer_device))
    });
    let sums = Transaction::default()
        .register(prefetch.next(1)?.sum())
        .register(prefetch.next(2)?.sum().int())
        .try_execute()?;
    assert_eq!(sums[0].as_slice::<f32>()?, &[16.]);
    assert_eq!(sums[1].clone().convert::<i64>().as_slice::<i64>()?, &[32]);
    drop(prefetch);
    eprintln!("Pinned prefetch and the combined readback passed");
    let device = &gpu.device.clone().autodiff();
    let config = ModelConfig {
        width: 64,
        latent: 16,
        heads: 2,
        layers: 1,
        dit_rope: true,
        ..ModelConfig::default()
    };
    let tree = |tokens| {
        let rows: Vec<_> = (0..2)
            .flat_map(|row| {
                (0..tokens as i64).flat_map(move |i| {
                    if row == 0 {
                        [2 + i % 3, i % 2, i, i]
                    } else {
                        [0i64; 4]
                    }
                })
            })
            .collect();
        Tensor::from_data(TensorData::new(rows, [2, tokens, 4]), device)
    };

    let vae_master = Parameters::new(None, "model", device);
    let weights = ModelWeights::new(&vae_master, true, true);
    let vae = MathVae::load(&weights, &config, 8, device)?;
    for microbatch in 0..2 {
        seed(device, 6, microbatch);
        let points: Vec<_> = (0..64)
            .flat_map(|i| {
                [
                    i as f32 * 0.01,
                    0.2,
                    (i % 8 == 0) as u8 as f32,
                    (i < 32) as u8 as f32,
                ]
            })
            .collect();
        let ink = Tensor::from_data(TensorData::new(points, [2, 32, 4]), device);
        let loss = vae.loss(ink, tree(7), true, 1).total;
        assert!(loss.clone().try_into_scalar::<f32>()?.is_finite());
        weights.accumulate((loss * 0.5).backward());
    }
    check_gradients(&vae_master, &weights.finish())?;
    eprintln!("Repeated VAE backward passed");

    let dit_master = Parameters::new(None, "model", device);
    eprintln!("Loading synthetic DiT weights");
    MathDit::load(
        &ModelWeights::new(&dit_master, false, false),
        &config,
        8,
        device,
    )?;
    for (name, param) in dit_master.values.borrow_mut().iter_mut() {
        if name.ends_with(".modulation.weight") || name == "output.weight" {
            param.value = Tensor::full(param.value.dims(), 0.015625, device);
        }
    }
    let weights = ModelWeights::new(&dit_master, true, true);
    let dit = MathDit::load(&weights, &config, 8, device)?;
    let inputs = || Inputs {
        clean: Tensor::full([2, 15, 16], 0.125, device),
        valid: Tensor::from_data(
            TensorData::new((0..30).map(|i| i < 15).collect::<Vec<_>>(), [2, 15]),
            device,
        ),
        tree: tree(15),
        counts: Tensor::from_data([15., 0.], device),
        point_counts: Tensor::from_data([57., 16.], device),
        condition_drop: Tensor::from_data([false, false], device),
        time: Tensor::from_data([0.3, 0.75], device),
        noise: Tensor::full([2, 15, 16], 0.25, device),
    };
    let input = inputs();
    let mut tables = TableCache::default();
    let loss = dit.forward(&input, &tables.get(&input, || Ok(&dit))?).total;
    eprintln!("DiT forward submitted");
    let expected = loss.clone().try_into_scalar::<f32>()?;
    eprintln!("DiT forward readback passed");
    weights.accumulate((loss * 0.5).backward());
    eprintln!("DiT backward submitted");
    let first_norm = check_gradients(&dit_master, &weights.finish())?;
    for _ in 0..2 {
        let input = inputs().bucketed();
        assert_eq!(input.clean.dims(), [2, 16, 16]);
        assert_eq!(input.tree.dims(), [2, 16, 4]);
        let loss = dit.forward(&input, &tables.get(&input, || Ok(&dit))?).total;
        let actual = loss.clone().try_into_scalar::<f32>()?;
        assert!(
            (actual - expected).abs() < 0.002,
            "unbucketed {expected}, bucketed {actual}"
        );
        weights.accumulate((loss * 0.5).backward());
    }
    let total_norm = check_gradients(&dit_master, &weights.finish())?;
    assert!(
        (total_norm / first_norm - 2.).abs() < 0.06,
        "{first_norm}, {total_norm}"
    );
    eprintln!("Repeated DiT backward and masked shape comparison passed");

    let shorter = || {
        let mut input = inputs();
        input.clean = input.clean.narrow(1, 0, 11);
        input.noise = input.noise.narrow(1, 0, 11) * 0.5;
        input.valid = input.valid.narrow(1, 0, 11);
        input.tree = input.tree.narrow(1, 0, 13);
        input
    };
    let mut expected_total = 0.;
    for input in [inputs().bucketed(), shorter().bucketed()] {
        let loss = dit.forward(&input, &tables.get(&input, || Ok(&dit))?).total * 0.5;
        expected_total += loss.clone().try_into_scalar::<f32>()?;
        weights.accumulate(loss.backward());
    }
    let expected = weights.finish();
    let packed = Inputs::pack(vec![inputs(), shorter()]);
    let (loss, _, _) = dit.grouped_loss(&packed, &tables.get(&packed, || Ok(&dit))?, &[2, 2], 4);
    assert!((loss.clone().try_into_scalar::<f32>()? - expected_total).abs() < 0.002);
    weights.accumulate(loss.backward());
    let packed = weights.finish();
    // Graph replay may pad a packed input further than ordinary bucketing.
    // Verify masking and the loss weights still produce equivalent gradients.
    let graph_input = Inputs::pack(vec![inputs(), shorter()]).pad_to(24, 20);
    let (graph_loss, _, _) =
        dit.grouped_loss(&graph_input, &tables.get(&graph_input, || Ok(&dit))?, &[2, 2], 4);
    assert!((graph_loss.clone().try_into_scalar::<f32>()? - expected_total).abs() < 0.002);
    weights.accumulate(graph_loss.backward());
    let graph_gradients = weights.finish();
    let graph_delta = expected.iter()
        .map(|(name, gradient)| (gradient.clone() - graph_gradients[name].clone()).square().sum())
        .reduce(|a, b| a + b).unwrap().sqrt().try_into_scalar::<f32>()?;
    let reference_norm = check_gradients(&dit_master, &expected)?;
    assert!(graph_delta / reference_norm < 0.05, "{graph_delta} / {reference_norm}");
    let delta = expected
        .iter()
        .map(|(name, gradient)| (gradient.clone() - packed[name].clone()).square().sum())
        .reduce(|a, b| a + b)
        .unwrap()
        .sqrt()
        .try_into_scalar::<f32>()?;
    let expected_norm = check_gradients(&dit_master, &expected)?;
    assert!(delta / expected_norm < 0.05, "{delta} / {expected_norm}");
    eprintln!("Packed DiT loss and gradients match separate microbatches");
    Ok(())
}


#[test]
#[ignore = "requires a BF16-capable ROCm GPU"]
fn vae_branch_inherits_weights_and_retains_unknown_token() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut cfg: Config = toml_edit::de::from_str("")?;
    cfg.runtime.precision = Precision::Bf16;
    cfg.vae.training_precision = Some(Precision::Bf16);
    let base_path = temp.path().join("base.safetensors");
    let settings = Finetune {
        base_checkpoint: Some(base_path.clone()),
        run: temp.path().join("branch"),
        steps: 1,
        batch_size: 1,
        validate_every: 0,
        ..Finetune::default()
    };
    cfg.vae.training = settings.training()?;
    cfg.vae.prefetch_batches = 0;
    cfg.data.dataset_dir = temp.path().join("datasets");
    cfg.data.max_points = 32;
    cfg.data.max_tokens = 8;
    let folder = cfg.data.dataset_dir.join("new");
    fs::create_dir_all(&folder)?;
    {
        use std::io::Write;
        let mut gzip = flate2::write::GzEncoder::new(File::create(folder.join("ink.jsonl.gz"))?, flate2::Compression::fast());
        for i in 1..=32 {
            writeln!(gzip, "{}", serde_json::json!({"id":i.to_string(),"latex":"y","strokes":[[[0.,0.],[1.,i as f64 / 32.],[2.,0.]]]}))?;
        }
        gzip.finish()?;
    }
    cfg.data.database = corpus::prepare_selected(&cfg.data, &["new".into()])?;
    let base = Manifest {
        version: VERSION,
        stage: Stage::Vae,
        step: 100,
        corpus: "old".into(),
        relast_version: crate::relast::VERSION,
        max_points: 32,
        max_tokens: 8,
        tokens: vec!["<pad>".into(), "<unk>".into(), "x".into()],
        model: ModelConfig {
            width: 32, latent: 8, heads: 2, layers: 1,
            ..ModelConfig::default()
        },
        optimizer: OptimizerConfig::default(),
        dit_adamw: false,
        vae: None,
        finetune: None,
        selection: DataSelection { splits: vec!["train".into()], fraction: 1., max_examples: None, seed: 42 },
        batch_size: 1,
        accumulation_steps: 1,
        migrations: Vec::new(),
    };
    let gpu = runtime::rocm(&cfg.runtime)?;
    let device = &gpu.device;
    let weights = Parameters::new(None, "model", device);
    Net::load(&ModelWeights::new(&weights, false, false), &base, device)?;
    let mut entries = vec![("manifest".into(), Entry::bytes(serde_json::to_vec(&base)?))];
    entries.extend(weights.entries("model")?);
    checkpoint::save(&base_path, entries)?;
    let original = fs::read(&base_path)?;
    fs::create_dir(&settings.run)?;
    let mut log = RunLog::open(&settings.run, true)?;
    train_on(&cfg, Stage::Vae, false, Some(&settings), &mut log, runtime::rocm)?;
    let branch = Archive::open(&settings.run)?;
    let tensors = branch.tensors()?;
    let saved = decode(&tensors)?;
    assert_eq!(saved.step, 1);
    assert_eq!(saved.tokens, base.tokens);
    assert_eq!(saved.optimizer.aux_lr, base.optimizer.aux_lr * settings.learning_rate_scale);
    assert_eq!(saved.finetune.unwrap().step, 100);
    assert_eq!(fs::read(base_path)?, original);
    Ok(())
}


// The independent migration operation is CPU-only even when the checkpoint
// originated on ROCm. Exercise it without constructing any Burn tensors.
#[test]
fn migration_metadata_only_preserves_checkpoint_bytes() -> Result<()> {
    use std::io::Write;
    let tmp = tempfile::tempdir()?;
    let mut cfg: Config = toml_edit::de::from_str("")?;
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
        version: VERSION, stage: Stage::Vae, step: 123,
        corpus: corpus::metadata(&old)?.fingerprint, relast_version: crate::relast::VERSION,
        max_points: 32, max_tokens: 8,
        tokens: vec!["<pad>".into(), "<unk>".into(), "x".into()],
        model: ModelConfig { width: 32, latent: 8, heads: 2, layers: 1, ..Default::default() },
        optimizer: OptimizerConfig::default(), dit_adamw: false, vae: None, finetune: None,
        selection: DataSelection { splits: vec!["train".into()], fraction: 1., max_examples: None, seed: 42 },
        batch_size: 1, accumulation_steps: 1, migrations: Vec::new(),
    };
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
    migrate(&cfg, Stage::Vae, &run, &sets)?;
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
    migrate(&cfg, Stage::Vae, &run, &sets)?;
    assert_eq!(fs::read(latest)?, after);
    Ok(())
}

#[test]
#[ignore = "requires a BF16-capable ROCm GPU"]
fn base_vae_migration_preserves_step_and_checkpoint_vocabulary() -> Result<()> {
    let temp = tempfile::tempdir()?;
    let mut cfg: Config = toml_edit::de::from_str("")?;
    cfg.runtime.precision = Precision::Bf16;
    cfg.vae.training_precision = Some(Precision::Bf16);
    cfg.vae.training.run = Some(temp.path().join("base"));
    cfg.vae.training.steps = Some(1);
    cfg.vae.training.batch_size = 1;
    cfg.vae.training.save_every = 1;
    cfg.vae.training.validate_every = 0;
    cfg.vae.prefetch_batches = 0;
    cfg.vae.model = ModelConfig {
        width: 32, latent: 8, heads: 2, layers: 1,
        ..ModelConfig::default()
    };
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
    let run = cfg.vae.training.run(Stage::Vae).to_owned();
    fs::create_dir(&run)?;
    let mut log = RunLog::open(&run, true)?;
    train_on(&cfg, Stage::Vae, false, None, &mut log, runtime::rocm)?;
    let before_bytes = fs::read(run.join(LATEST))?;
    let original = Archive::open(&run)?;
    let original_tensors = original.tensors()?;
    let original_manifest = decode(&original_tensors)?;
    assert_eq!(original_manifest.step, 1);
    cfg.data.database = corpus::prepare_selected(&cfg.data, &["old".into(), "new".into()])?;
    cfg.vae.training.steps = Some(2);
    // Independent migration must preserve every non-manifest tensor byte.
    migrate(&cfg, Stage::Vae, &run, &["old".into(), "new".into()])?;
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
    migrate(&cfg, Stage::Vae, &run, &["new".into(), "old".into()])?;
    // Restore the base for the existing legacy combined-migration regression.
    fs::remove_file(run.join(LATEST))?;
    fs::hard_link(run.join("before-data-migration-1-1.safetensors"), run.join(LATEST))?;
    let error = train_on(&cfg, Stage::Vae, true, None, &mut log, |_| bail!("must reject before device"));
    assert!(error.unwrap_err().to_string().contains("--migrate-data"));
    cfg.data.migrate_data = true;
    train_on(&cfg, Stage::Vae, true, None, &mut log, runtime::rocm)?;
    let after = Archive::open(&run)?;
    let after_tensors = after.tensors()?;
    let manifest = decode(&after_tensors)?;
    assert_eq!(manifest.step, 2);
    assert_eq!(manifest.tokens, original_manifest.tokens);
    assert_eq!(manifest.optimizer, original_manifest.optimizer);
    assert_eq!(manifest.migrations.len(), 1);
    assert_eq!(manifest.migrations[0].step, 1);
    assert_eq!(manifest.migrations[0].previous, original_manifest.corpus);
    assert_eq!(manifest.migrations[0].next, manifest.corpus);
    assert_eq!(fs::read(run.join("before-data-migration-1-1.safetensors"))?, before_bytes);
    cfg.data.migrate_data = false;
    train_on(&cfg, Stage::Vae, true, None, &mut log, |_| bail!("completed run should not request GPU"))?;
    Ok(())
}
