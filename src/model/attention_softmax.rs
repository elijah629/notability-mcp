use burn::prelude::*;
use burn_backend::{Backend, tensor::FloatTensor};
use burn_dispatch::backends::{
    Autodiff, Cube,
    autodiff::{
        checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
        grads::Gradients,
        ops::{Backward, Ops, OpsKind, unary},
    },
};

pub(super) fn forward(scores: Tensor<4>) -> Tensor<4> {
    match scores.clone().try_into_primitive::<Autodiff<Cube>>() {
        Ok(primitive) => {
            drop(scores);
            Tensor::from_primitive::<Autodiff<Cube>>(softmax::<Cube>(primitive))
        }
        Err(_) => decomposed(scores),
    }
}

fn decomposed(scores: Tensor<4>) -> Tensor<4> {
    let max = scores.clone().detach().max_dim(3);
    let exp = (scores - max).exp();
    let inv_sum = exp.clone().sum_dim(3).recip();
    exp * inv_sum
}

fn softmax<B: Backend>(scores: FloatTensor<Autodiff<B>>) -> FloatTensor<Autodiff<B>> {
    let (scores, node) = scores.into_parts();
    let max = B::float_max_dim(scores.clone(), 3);
    let exp = B::float_exp(B::float_sub(scores, max));
    let inv_sum = B::float_recip(B::float_sum_dim(exp.clone(), 3));
    let probabilities = B::float_mul(exp, inv_sum);
    match SoftmaxBackward
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful()
    {
        OpsKind::Tracked(prep) => prep.finish(probabilities.clone(), probabilities),
        OpsKind::UnTracked(prep) => prep.finish(probabilities),
    }
}

#[derive(Debug)]
struct SoftmaxBackward;

impl<B: Backend> Backward<B, 1> for SoftmaxBackward {
    type State = FloatTensor<B>;

    fn backward(
        self,
        ops: Ops<Self::State, 1>,
        grads: &mut Gradients,
        _checkpointer: &mut Checkpointer,
    ) {
        let probabilities = ops.state;
        unary::<B, _>(ops.parents, ops.node, grads, |grad| {
            // Each row needs one dot product and one elementwise pass.
            let dot = B::float_sum_dim(B::float_mul(grad.clone(), probabilities.clone()), 3);
            B::float_mul(probabilities, B::float_sub(grad, dot))
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_dispatch::backends::NdArray;

    #[test]
    fn attention_softmax_matches_burn_forward_and_gradients() {
        check_forward_and_gradients(&Device::ndarray().autodiff(), |scores| {
            Tensor::from_primitive::<Autodiff<NdArray>>(softmax::<NdArray>(
                scores.try_into_primitive::<Autodiff<NdArray>>().unwrap(),
            ))
        });
    }

    #[test]
    #[ignore = "requires a ROCm GPU"]
    fn attention_softmax_matches_burn_on_rocm() -> anyhow::Result<()> {
        let gpu = crate::runtime::rocm(&crate::config::Runtime::default())?;
        check_forward_and_gradients(&gpu.device.autodiff(), |scores| {
            assert!(
                scores
                    .clone()
                    .try_into_primitive::<Autodiff<Cube>>()
                    .is_ok()
            );
            forward(scores)
        });
        Ok(())
    }

    fn check_forward_and_gradients(
        device: &Device,
        optimized: impl FnOnce(Tensor<4>) -> Tensor<4>,
    ) {
        let input = || {
            Tensor::<4>::from_data(
                [[[[20_f32, -100., 18., 19.], [0.25, 0., -0.125, 0.75]]]],
                device,
            )
            .require_grad()
        };
        let mask = Tensor::<4, Bool>::from_data(
            [[[[false, true, false, false], [false, false, false, false]]]],
            device,
        );
        let reference_input = input();
        let optimized_input = input();
        let reference = decomposed(
            reference_input
                .clone()
                .mask_fill(mask.clone(), f32::NEG_INFINITY),
        );
        let actual = optimized(optimized_input.clone().mask_fill(mask, f32::NEG_INFINITY));
        assert_close(&actual.to_data(), &reference.to_data());

        let weights =
            Tensor::<4>::from_data([[[[1_f32, -2., 0.75, 0.], [-0.25, 0., 2., 0.5]]]], device);
        let gradients = (reference * weights.clone()).sum().backward();
        let expected = reference_input.grad(&gradients).unwrap().into_data();
        let gradients = (actual * weights).sum().backward();
        let actual = optimized_input.grad(&gradients).unwrap().into_data();
        assert_close(&actual, &expected);
        assert_eq!(actual.as_slice::<f32>().unwrap()[1], 0.);
    }

    fn assert_close(actual: &TensorData, expected: &TensorData) {
        let actual = actual.as_slice::<f32>().unwrap();
        let expected = expected.as_slice::<f32>().unwrap();
        assert_eq!(actual.len(), expected.len());
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }
}
