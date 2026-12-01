use super::*;
use crate::config::{Precision, Runtime};
use burn::tensor::DType;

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
    let mut gradients = BTreeMap::new();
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
        weights.accumulate((loss * 0.5).backward(), &mut gradients);
    }
    check_gradients(&vae_master, &gradients)?;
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
    let mut gradients = BTreeMap::new();
    let input = inputs();
    let loss = dit.forward(&input, &dit.tables(&input)).total;
    eprintln!("DiT forward submitted");
    let expected = loss.clone().try_into_scalar::<f32>()?;
    eprintln!("DiT forward readback passed");
    weights.accumulate((loss * 0.5).backward(), &mut gradients);
    eprintln!("DiT backward submitted");
    let first_norm = check_gradients(&dit_master, &gradients)?;
    for _ in 0..2 {
        let input = inputs().bucketed();
        assert_eq!(input.clean.dims(), [2, 16, 16]);
        assert_eq!(input.tree.dims(), [2, 16, 4]);
        let loss = dit.forward(&input, &dit.tables(&input)).total;
        let actual = loss.clone().try_into_scalar::<f32>()?;
        assert!(
            (actual - expected).abs() < 0.002,
            "unbucketed {expected}, bucketed {actual}"
        );
        weights.accumulate((loss * 0.5).backward(), &mut gradients);
    }
    let total_norm = check_gradients(&dit_master, &gradients)?;
    assert!(
        (total_norm / first_norm - 3.).abs() < 0.06,
        "{first_norm}, {total_norm}"
    );
    eprintln!("Repeated DiT backward and masked shape comparison passed");
    Ok(())
}
