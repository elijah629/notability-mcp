use super::*;

fn item(name: &str, g: [f32; 4], device: &Device) -> Item {
    Item {
        name: name.to_owned(),
        weight: Tensor::from_data([0.5, -0.25, 0.3, -0.4], device),
        gradient: Tensor::from_data(g, device),
        momentum: Tensor::zeros([4], device),
        square_avg: Some(Tensor::zeros([4], device)),
    }
}

fn close(a: &Tensor<1>, b: &Tensor<1>) {
    let a = a.to_data();
    let b = b.to_data();
    for (&a, &b) in a.as_slice::<f32>().unwrap().iter().zip(b.as_slice::<f32>().unwrap()) {
        assert!((a - b).abs() < 1e-5, "{a} != {b}");
    }
}

#[test]
fn grouped_muon_matches_independent_matrices() {
    let device = Device::ndarray();
    let cfg = OptimizerConfig { muon_bf16: false, ..Default::default() };
    let items = [
        item("a", [0.1, -0.3, 0.4, 0.2], &device),
        item("b", [0.7, 0.2, -0.5, 0.1], &device),
    ];
    let clip = Tensor::from_data([0.7], &device);
    let grouped = muon::step(&items, (2, 2), &cfg, 0.003, clip.clone());
    for (i, actual) in grouped.iter().enumerate() {
        let individual = muon::step(&items[i..i+1], (2, 2), &cfg, 0.003, clip.clone());
        close(&actual.weight, &individual[0].weight);
        close(&actual.momentum, &individual[0].momentum);
    }
}

#[test]
fn grouped_adamw_matches_independent_updates() {
    let device = Device::ndarray();
    let cfg = OptimizerConfig::default();
    let items = [
        item("a", [0.1, -0.3, 0.4, 0.2], &device),
        item("b", [0.7, 0.2, -0.5, 0.1], &device),
    ];
    let clip = Tensor::from_data([0.7], &device);
    let grouped = adamw::step(&items, &cfg, 0.001, clip.clone(), 1, true);
    for (i, actual) in grouped.iter().enumerate() {
        let individual = adamw::step(&items[i..i+1], &cfg, 0.001, clip.clone(), 1, true);
        close(&actual.weight, &individual[0].weight);
        close(&actual.momentum, &individual[0].momentum);
        close(actual.square_avg.as_ref().unwrap(), individual[0].square_avg.as_ref().unwrap());
        assert_eq!(actual.updates, 1);
    }
}

#[test]
fn grouped_norm_preserves_global_l2() {
    let device = Device::ndarray();
    let g = BTreeMap::from([
        ("a".to_owned(), Tensor::from_data([3., 4.], &device)),
        ("b".to_owned(), Tensor::from_data([12.], &device)),
    ]);
    let actual = Optimizer::gradient_norm(&g).unwrap().try_into_scalar::<f32>().unwrap();
    assert!((actual - 13.).abs() < 1e-5);
}
