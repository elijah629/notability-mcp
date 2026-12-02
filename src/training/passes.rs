//! Explicit forward and backward stages for the eager training path.
use super::*;
use crate::model::dit::Loss as DitLoss;

pub(super) fn dit_loss(
    DitLoss {
        prediction,
        diffusion,
        length_nll,
        mut total,
    }: DitLoss,
    inputs: &Inputs,
    vae: &FrozenVae<'_>,
    dit: &Dit,
    groups: &[usize],
    update_rows: usize,
) -> Loss {
    let mut metrics = vec![("diffusion", diffusion), ("length_nll", length_nll)];
    if dit.symbol_weight > 0. || dit.structure_weight > 0. {
        let latent =
            prediction * vae.std.clone().unsqueeze::<3>() + vae.mean.clone().unsqueeze::<3>();
        let tree = inputs.tree.clone();
        let ids = tree.clone().select_dim::<2>(2, 0);
        let [batch, tokens] = ids.dims();
        let conditioned = inputs
            .counts
            .clone()
            .greater_elem(0.)
            .bool_and(inputs.condition_drop.clone().bool_not())
            .unsqueeze_dim::<2>(1)
            .expand([batch, tokens]);
        let valid = ids.clone().not_equal_elem(0).bool_and(conditioned);
        let symbols = if let Some(vocab) = &vae.symbols {
            vocab.clone()
                .select(0, ids.reshape([batch * tokens]))
                .reshape([batch, tokens])
        } else {
            ids
        };
        let (symbol, relation, depth) = vae.model.recognition_losses(
            latent,
            inputs.valid.clone(),
            tree,
            symbols,
            valid,
            |loss, valid| recognition_mean(loss, valid, groups, update_rows),
        );
        if dit.symbol_weight > 0. {
            total = total + symbol.clone() * dit.symbol_weight;
            metrics.push(("dit_symbol", symbol));
        }
        if dit.structure_weight > 0. {
            total = total + (relation.clone() + depth.clone()) * (dit.structure_weight * 0.5);
            metrics.extend([("dit_relation", relation), ("dit_depth", depth)]);
        }
    }
    Loss { total, metrics }
}

fn recognition_mean(
    loss: Tensor<2>,
    valid: Tensor<2, Bool>,
    groups: &[usize],
    update_rows: usize,
) -> Tensor<1> {
    let valid = valid.float();
    let loss = loss * valid.clone();
    if let [rows] = groups {
        return loss.sum() / valid.sum().clamp_min(1.) * (*rows as f64 / update_rows as f64);
    }

    // Reduce each row before splitting by microbatch, as for packed diffusion.
    let loss = loss.sum_dim(1).squeeze_dim::<1>(1);
    let valid = valid.sum_dim(1).squeeze_dim::<1>(1);
    let rows = groups[0];
    if groups.iter().all(|&size| size == rows) {
        let shape = [groups.len(), rows];
        let loss = loss.reshape(shape).sum_dim(1);
        let valid = valid.reshape(shape).sum_dim(1);
        return (loss / valid.clamp_min(1.)).sum() * (rows as f64 / update_rows as f64);
    }
    let mut start = 0;
    groups
        .iter()
        .map(|&rows| {
            let loss = loss.clone().narrow(0, start, rows).sum();
            let valid = valid.clone().narrow(0, start, rows).sum();
            start += rows;
            loss / valid.clamp_min(1.) * (rows as f64 / update_rows as f64)
        })
        .reduce(|total, next| total + next)
        .expect("packed inputs contain at least one microbatch")
}

pub(super) fn backward(weights: &ModelWeights<'_, '_>, loss: Loss, weight: f64) {
    let total = if weight == 1. { loss.total } else { loss.total * weight };
    let gradients = timing::measure("autodiff_backward", || total.backward());
    timing::measure("gradient_accumulate", || weights.accumulate(gradients));
}
