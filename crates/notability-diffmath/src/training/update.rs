//! GPU gradient clipping, optimizer submission and asynchronous metric readback.
use super::*;
use crate::hip_graph::FixedWeights;

pub(super) fn apply(
    optimizer: &mut Optimizer, weights: &Parameters<'_>,
    grads: hip_graph::Gradients, metrics: &mut Metrics,
    step: usize, update: usize, fixed: Option<&FixedWeights>,
) -> Result<(f64, Option<TensorData>)> {
    let (norm, clip) = timing::measure("gradient_norm_clip", || -> Result<_> {
        let norm = Optimizer::gradient_norm(&grads)?;
        let clip = optimizer.clip_factor(norm.clone());
        Ok((norm, clip))
    })?;
    let mut read = Transaction::default().register(norm);
    if let Some(values) = metrics.values.take() {
        read = read.register(values);
    }
    // Poll once to submit the read, then queue the optimizer while the GPU
    // finishes backward and transfers the scalar. If validation fails,
    // return before advancing the step or publishing a checkpoint.
    let mut read = std::pin::pin!(read.execute_async());
    let mut data = burn_std::future::block_on(async {
        let ready = match poll_fn(|cx| Poll::Ready(read.as_mut().poll(cx))).await {
            Poll::Ready(data) => Some(data?),
            Poll::Pending => None,
        };
        optimizer.step(weights, grads, clip, step, fixed)?;
        match ready {
            Some(data) => Ok::<_, anyhow::Error>(data),
            None => Ok(read.await?),
        }
    })?
    .into_iter();
    let norm = data
        .next()
        .context("missing gradient norm")?
        .as_slice::<f32>()?[0] as f64;
    ensure!(
        norm.is_finite(),
        "non-finite gradient norm at step {update}"
    );
    Ok((norm, data.next()))
}
