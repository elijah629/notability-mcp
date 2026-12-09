use anyhow::Result;
use burn::{
    nn,
    prelude::*,
    tensor::{FloatDType, activation},
};

use crate::checkpoint::ModelWeights;

use super::{
    ModelConfig,
    layers::{Convolution, FeedForward, Linear, layer_norm},
};

struct Stage {
    resample: Convolution,
    mix: Convolution,
    norm: nn::LayerNorm,
    ff: FeedForward,
}
impl Stage {
    fn load(
        parameters: &ModelWeights<'_, '_>,
        path: &str,
        width: usize,
        up: bool,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            resample: Convolution::load(parameters, &format!("{path}.resample"), width, 4, 2, up)?,
            mix: Convolution::load(parameters, &format!("{path}.local.mix"), width, 3, 1, false)?,
            norm: layer_norm(parameters, &format!("{path}.local.norm"), width, device)?,
            ff: FeedForward::load(
                parameters,
                &format!("{path}.local.ff"),
                width,
                width * 2,
                device,
            )?,
        })
    }

    fn forward(&self, input: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
        let x = self.resample.forward(input);
        let normalized = self.norm.forward(x.clone().cast(FloatDType::F32));
        let mixed = self.mix.forward(mask(normalized, valid));
        mask(x + self.ff.forward(mixed, activation::silu), valid)
    }
}

pub struct MathVae {
    input: Linear,
    encoder: Vec<Stage>,
    posterior: Linear,
    decode_input: Linear,
    decoder: Vec<Stage>,
    trajectory: Linear,
}

impl MathVae {
    pub fn load(
        p: &ModelWeights<'_, '_>,
        cfg: &ModelConfig,
        _vocabulary: usize,
        device: &Device,
    ) -> Result<Self> {
        let w = cfg.width as usize;
        let z = cfg.latent as usize;
        Ok(Self {
            input: Linear::load(p, "input", 4, w, true, device)?,
            encoder: vec![
                Stage::load(p, "encoder.0", w, false, device)?,
                Stage::load(p, "encoder.1", w, false, device)?,
            ],
            posterior: Linear::load(p, "posterior", w, z * 2, true, device)?,
            decode_input: Linear::load(p, "decode_input", z, w, true, device)?,
            decoder: (0..2)
                .map(|i| Stage::load(p, &format!("decoder.{i}"), w, true, device))
                .collect::<Result<Vec<_>>>()?,
            trajectory: Linear::load(p, "trajectory", w, 3, true, device)?,
        })
    }

    pub fn encode(&self, ink: Tensor<3>) -> (Tensor<3>, Tensor<3>, Tensor<2, Bool>) {
        let mut valid = ink.clone().select_dim::<2>(2, 3).not_equal_elem(0.);
        let mut x = mask(self.input.forward(ink), &valid);
        for stage in &self.encoder {
            let [b, l] = valid.dims();
            valid = valid.reshape([b, l / 2, 2]).any_dim(2).squeeze_dim(2);
            x = stage.forward(x, &valid);
        }
        let mut z = self
            .posterior
            .forward(x)
            .cast(FloatDType::F32)
            .chunk(2, 2)
            .into_iter();
        let mean = mask(z.next().unwrap(), &valid);
        let logvar = mask(z.next().unwrap().clamp(-10., 4.), &valid);
        (mean, logvar, valid)
    }

    pub fn decode(&self, latent: Tensor<3>, mut valid: Tensor<2, Bool>) -> Tensor<3> {
        let mut x = mask(self.decode_input.forward(latent), &valid);
        for stage in &self.decoder {
            let [batch, length] = valid.dims();
            valid = valid
                .unsqueeze_dim::<3>(2)
                .expand([batch, length, 2])
                .reshape([batch, length * 2]);
            x = stage.forward(x, &valid);
        }
        self.trajectory.forward(x).cast(FloatDType::F32)
    }
}

fn mask(x: Tensor<3>, valid: &Tensor<2, Bool>) -> Tensor<3> {
    let dtype = FloatDType::from(x.dtype());
    x * valid.clone().cast(dtype).unsqueeze_dim::<3>(2)
}
