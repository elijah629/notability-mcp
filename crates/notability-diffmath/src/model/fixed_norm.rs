use burn::{prelude::*, tensor::FloatDType};
#[cfg(feature = "training")]
use burn_backend::{Backend, tensor::FloatTensor};
#[cfg(feature = "training")]
use burn_dispatch::backends::{
    Autodiff, Cube,
    autodiff::{
        checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind, unary},
    },
};

const AXIS: usize = 2;
const EPSILON: f64 = 1e-5;

pub(super) fn fixed_norm(x: Tensor<3>) -> Tensor<3> {
    let x = x.cast(FloatDType::F32);
    #[cfg(feature = "training")]
    if let Ok(primitive) = x.clone().try_into_primitive::<Autodiff<Cube>>() {
        return Tensor::from_primitive::<Autodiff<Cube>>(normalize::<Cube>(primitive));
    }
    let centered = x.clone() - x.mean_dim(AXIS);
    let inv_std = (centered.clone().square().mean_dim(AXIS) + EPSILON).powf_scalar(-0.5);
    centered * inv_std
}

#[cfg(feature = "training")]
fn normalize<B: Backend>(input: FloatTensor<Autodiff<B>>) -> FloatTensor<Autodiff<B>> {
    let (input, node) = input.into_parts();
    let mean = B::float_mean_dim(input.clone(), AXIS);
    let centered = B::float_sub(input, mean);
    let variance = B::float_mean_dim(B::float_powi_scalar(centered.clone(), 2.into()), AXIS);
    let inv_std =
        B::float_powf_scalar(B::float_add_scalar(variance, EPSILON.into()), (-0.5).into());
    let normalized = B::float_mul(centered, inv_std.clone());
    match FixedNormBackward
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish((normalized.clone(), inv_std), normalized),
        OpsKind::UnTracked(prep) => prep.finish(normalized),
    }
}

#[cfg(feature = "training")]
#[derive(Debug)]
struct FixedNormBackward;

#[cfg(feature = "training")]
impl<B: Backend> Backward<B, 1> for FixedNormBackward {
    type State = (FloatTensor<B>, FloatTensor<B>);

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let (normalized, inv_std) = ops.state;
        unary::<B, _>(ops.parents, ops.node, grads, |grad| {
            let mean = B::float_mean_dim(grad.clone(), AXIS);
            let mean_projected =
                B::float_mean_dim(B::float_mul(grad.clone(), normalized.clone()), AXIS);
            let projected = B::float_mul(normalized, mean_projected);
            B::float_mul(B::float_sub(B::float_sub(grad, mean), projected), inv_std)
        });
    }
}
