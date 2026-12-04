//! Inference for Scrawler's released ink restorer and line tracer.
use crate::{
    ink::{Point, Stroke},
    layers::{Weights, attend, floats, heads_of, split3, values},
    writer::{normal, position_embedding},
};
use anyhow::{Result, ensure};
use burn::{
    prelude::{Device, Tensor},
    tensor::activation::{gelu, relu, sigmoid, silu},
};
use image::{GrayImage, ImageReader, imageops};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{ops::Range, path::Path};

const HEIGHT: usize = 64;
const HEADS: usize = 8;
const DIM: usize = 384;

pub struct Tracer {
    clean: Weights,
    trace: Weights,
}

impl Tracer {
    pub fn open(dir: &Path, device: &Device) -> Result<Self> {
        Ok(Self {
            clean: Weights::open(dir, "restorer", device)?,
            trace: Weights::open(dir, "tracer", device)?,
        })
    }

    pub fn image(&self, path: &Path, seed: u64) -> Result<Vec<Stroke>> {
        let photo = ImageReader::open(path)?
            .with_guessed_format()?
            .decode()?
            .to_rgba8();
        let (ow, oh) = photo.dimensions();
        ensure!(ow > 0 && oh > 0, "empty image");
        let width = ((ow as f64 * HEIGHT as f64 / oh as f64).round() as usize).max(8);
        ensure!(
            width <= 4096,
            "crop the image to a shorter handwriting line"
        );
        let gray = GrayImage::from_fn(ow, oh, |x, y| {
            let [r, g, b, a] = photo.get_pixel(x, y).0;
            let luma = (54 * r as u32 + 183 * g as u32 + 19 * b as u32) / 256;
            image::Luma([((luma * a as u32 + 255 * (255 - a as u32)) / 255) as u8])
        });
        let resized = imageops::resize(
            &gray,
            width as u32,
            HEIGHT as u32,
            imageops::FilterType::Triangle,
        );
        let mut darkness: Vec<_> = resized
            .pixels()
            .map(|p| 1.0 - p.0[0] as f32 / 255.0)
            .collect();
        let mut sorted = darkness.clone();
        sorted.sort_unstable_by(f32::total_cmp);
        let baseline = sorted[sorted.len() / 2];
        let contrast = (sorted[(sorted.len() - 1) * 995 / 1000] - baseline).max(0.15);
        for pixel in &mut darkness {
            *pixel = ((*pixel - baseline) / contrast).clamp(-1.0, 1.5);
        }

        let padded = width.next_multiple_of(8);
        let frame: Vec<_> = darkness
            .chunks_exact(width)
            .flat_map(|row| {
                row.iter()
                    .copied()
                    .chain(std::iter::repeat_n(0.0, padded - width))
            })
            .collect();
        let restored = self.restore(floats(frame, [1, 1, HEIGHT, padded], &self.clean.device));
        // Bridge narrow gaps so dots and disconnected parts of one letter are
        // handled in the same decoding window.
        let mask: Vec<_> = restored
            .chunks_exact(padded)
            .flat_map(|row| {
                let rule = row[..width].iter().filter(|&&p| p > 0.5).count() * 5 > width * 4;
                row[..width].iter().map(move |&p| !rule && p > 0.5)
            })
            .collect();
        let mut rng = StdRng::seed_from_u64(seed);
        let mut strokes = Vec::new();
        for span in islands(&mask, width) {
            let origin = span.start.saturating_sub(16);
            let end = (span.end + 16).min(width);
            let window = (end - origin).next_multiple_of(8);
            let mut pixels = vec![0.0; window * HEIGHT];
            for y in 0..HEIGHT {
                for x in span.clone() {
                    pixels[y * window + x - origin] = if mask[y * width + x] { 1.0 } else { 0.0 };
                }
            }
            strokes.extend(self.decode(pixels, window, &mut rng, |[x, y]| {
                let point = [x * HEIGHT as f32 + origin as f32, y * HEIGHT as f32];
                near_ink(&mask, width, point).then_some([
                    point[0] * ow as f32 / width as f32,
                    point[1] * oh as f32 / HEIGHT as f32,
                ])
            }));
        }
        ensure!(
            strokes.iter().any(|stroke| stroke.len() > 1),
            "no handwriting traced in {}",
            path.display()
        );
        Ok(strokes)
    }

    fn restore(&self, x: Tensor<4>) -> Vec<f32> {
        let w = &self.clean;
        let mut x = w.conv2("stem", x, 1, 1, 1);
        let mut skips = Vec::new();
        for i in 0..4 {
            for j in 0..2 {
                x = restore_block(w, &format!("enc.{i}.{j}"), x);
            }
            if i < 3 {
                skips.push(x.clone());
                x = w.conv2(&format!("down.{i}"), x, 2, 1, 1);
            }
        }
        x = restore_block(w, "mid.0", x);
        x = silu(w.conv2("mid.1", x, 1, 2, 2));
        x = restore_block(w, "mid.3", x);
        for (i, skip) in skips.into_iter().enumerate().rev() {
            x = w.upsample(&format!("up.{i}"), x);
            x = w.conv2(&format!("fuse.{i}"), Tensor::cat(vec![x, skip], 1), 1, 0, 1);
            for j in 0..2 {
                x = restore_block(w, &format!("dec.{i}.{j}"), x);
            }
        }
        values(sigmoid(w.conv2(
            "head.2",
            silu(w.group_norm("head.0", x)),
            1,
            1,
            1,
        )))
    }

    fn encode(&self, pixels: Vec<f32>, width: usize) -> (Tensor<3>, Glimpse) {
        let w = &self.trace;
        let x = floats(pixels, [1, 1, HEIGHT, width], &w.device);
        let mut x = relu(w.group_norm("cnn.stem.1", w.conv2("cnn.stem.0", x, 1, 1, 1)));
        x = relu(w.group_norm("cnn.stem.4", w.conv2("cnn.stem.3", x, 2, 1, 1)));
        for stage in 1..=2 {
            for block in 0..2 {
                let stride = if stage > 1 && block == 0 { 2 } else { 1 };
                x = trace_block(w, &format!("cnn.l{stage}.{block}"), x, stride);
            }
        }
        let g = w.conv2("gproj", x.clone(), 1, 0, 1);
        let [_, channels, rows, cols] = g.dims();
        for block in 0..4 {
            let stride = if block == 0 { 2 } else { 1 };
            x = trace_block(w, &format!("cnn.l3.{block}"), x, stride);
        }
        let m = w.conv2("proj", x, 1, 0, 1);
        let [_, dim, rows8, cols8] = m.dims();
        let pos = (0..rows8 * cols8)
            .flat_map(|i| {
                fourier([
                    (i % cols8) as f32 / 8.0 + 0.0625,
                    (i / cols8) as f32 / 8.0 + 0.0625,
                ])
            })
            .collect();
        let mut m = m.reshape([1, dim, rows8 * cols8]).swap_dims(1, 2)
            + w.linear("kpos", floats(pos, [1, rows8 * cols8, 64], &w.device));
        for i in 0..2 {
            m = w.transformer(&format!("enc.layers.{i}"), m, HEADS);
        }
        (
            w.norm("enorm", m),
            Glimpse {
                values: values(g),
                channels,
                rows,
                cols,
            },
        )
    }

    fn decode(
        &self,
        pixels: Vec<f32>,
        width: usize,
        rng: &mut StdRng,
        keep: impl Fn(Point) -> Option<Point>,
    ) -> Vec<Stroke> {
        let w = &self.trace;
        let (memory, glimpse) = self.encode(pixels, width);
        let mut layers: Vec<_> = (0..6)
            .map(|i| {
                let name = format!("dec.{i}");
                let kv = w.linear(&format!("{name}.kv2"), memory.clone()).chunk(2, 2);
                Decoder {
                    name,
                    past: None,
                    cross: [
                        heads_of(kv[0].clone(), HEADS),
                        heads_of(kv[1].clone(), HEADS),
                    ],
                }
            })
            .collect();
        let mut strokes = Vec::new();
        let mut stroke = Vec::new();
        let mut point = [0.0; 2];
        let mut delta = [0.0; 2];
        let mut pen = false;
        let threshold = 5.0_f32.ln();
        for step in 0..(width * 4 + 64).min(1200) {
            let mut h = if step == 0 {
                w.vector("start").reshape([1, 1, DIM])
            } else {
                let input = vec![delta[0] * 50.0, delta[1] * 50.0, u8::from(pen) as f32];
                w.linear("inp", floats(input, [1, 1, 3], &w.device))
                    + w.linear("qpos", floats(fourier(point), [1, 1, 64], &w.device))
                    + w.linear(
                        "glin",
                        floats(glimpse.at(point), [1, 1, 9 * glimpse.channels], &w.device),
                    )
            };
            h = h + floats(
                position_embedding(step as f32, DIM / 2),
                [1, 1, DIM],
                &w.device,
            );
            for layer in &mut layers {
                h = layer.forward(w, h);
            }
            h = w.norm("dnorm", h);
            let output = values(w.linear("head", h.clone()));
            if step == 0 {
                point = draw(&values(w.linear("shead", h)), rng);
            } else {
                delta = draw(&output, rng).map(|v| v / 50.0);
                point = [point[0] + delta[0], point[1] + delta[1]];
            }
            pen = output[120] > threshold;
            let end = output[121] > threshold;
            match keep(point) {
                Some(point) => stroke.push(point),
                None if !stroke.is_empty() => strokes.push(std::mem::take(&mut stroke)),
                None => {}
            }
            if (pen || end) && !stroke.is_empty() {
                strokes.push(std::mem::take(&mut stroke));
            }
            if end || !point.iter().all(|p| p.is_finite()) {
                break;
            }
        }
        if !stroke.is_empty() {
            strokes.push(stroke);
        }
        strokes
    }
}

fn restore_block(w: &Weights, name: &str, x: Tensor<4>) -> Tensor<4> {
    let h = w.conv2(
        &format!("{name}.c1"),
        silu(w.group_norm(&format!("{name}.n1"), x.clone())),
        1,
        1,
        1,
    );
    x + w.conv2(
        &format!("{name}.c2"),
        silu(w.group_norm(&format!("{name}.n2"), h)),
        1,
        1,
        1,
    )
}

fn trace_block(w: &Weights, name: &str, x: Tensor<4>, stride: usize) -> Tensor<4> {
    let h = w.conv2(&format!("{name}.c1"), x.clone(), stride, 1, 1);
    let h = relu(w.group_norm(&format!("{name}.n1"), h));
    let h = w.group_norm(
        &format!("{name}.n2"),
        w.conv2(&format!("{name}.c2"), h, 1, 1, 1),
    );
    let shortcut = if stride == 1 {
        x
    } else {
        w.group_norm(
            &format!("{name}.sc.1"),
            w.conv2(&format!("{name}.sc.0"), x, stride, 0, 1),
        )
    };
    relu(h + shortcut)
}

fn fourier(point: Point) -> Vec<f32> {
    point
        .into_iter()
        .flat_map(|p| {
            let angles = (0..16).map(move |k| {
                p * std::f32::consts::TAU / (32.0_f32 * (0.05_f32 / 32.0).powf(k as f32 / 15.0))
            });
            angles.clone().map(f32::sin).chain(angles.map(f32::cos))
        })
        .collect()
}

struct Decoder {
    name: String,
    past: Option<[Tensor<4>; 2]>,
    cross: [Tensor<4>; 2],
}

impl Decoder {
    fn forward(&mut self, w: &Weights, x: Tensor<3>) -> Tensor<3> {
        let n = &self.name;
        let [q, k, v] =
            split3(w.linear(&format!("{n}.qkv"), w.norm(&format!("{n}.n1"), x.clone())));
        let (mut k, mut v) = (heads_of(k, HEADS), heads_of(v, HEADS));
        if let Some([old_k, old_v]) = self.past.take() {
            k = Tensor::cat(vec![old_k, k], 2);
            v = Tensor::cat(vec![old_v, v], 2);
        }
        self.past = Some([k.clone(), v.clone()]);
        let x = x + w.linear(&format!("{n}.o1"), attend(heads_of(q, HEADS), k, v));
        let q = w.linear(&format!("{n}.q2"), w.norm(&format!("{n}.n2"), x.clone()));
        let a = attend(
            heads_of(q, HEADS),
            self.cross[0].clone(),
            self.cross[1].clone(),
        );
        let x = x + w.linear(&format!("{n}.o2"), a);
        let h = gelu(w.linear(&format!("{n}.ff.0"), w.norm(&format!("{n}.n3"), x.clone())));
        x + w.linear(&format!("{n}.ff.2"), h)
    }
}

struct Glimpse {
    values: Vec<f32>,
    channels: usize,
    rows: usize,
    cols: usize,
}

impl Glimpse {
    fn at(&self, point: Point) -> Vec<f32> {
        let mut result = Vec::with_capacity(9 * self.channels);
        for dy in [-6.0, 0.0, 6.0] {
            for dx in [-6.0, 0.0, 6.0] {
                let x = (point[0] * HEIGHT as f32 + dx) / 4.0 - 0.5;
                let y = (point[1] * HEIGHT as f32 + dy) / 4.0 - 0.5;
                let (low_x, low_y) = (x.floor() as isize, y.floor() as isize);
                for c in 0..self.channels {
                    let mut sum = 0.0;
                    for yy in low_y..=low_y + 1 {
                        for xx in low_x..=low_x + 1 {
                            if xx >= 0
                                && yy >= 0
                                && xx < self.cols as isize
                                && yy < self.rows as isize
                            {
                                let weight =
                                    (1.0 - (x - xx as f32).abs()) * (1.0 - (y - yy as f32).abs());
                                sum += weight
                                    * self.values
                                        [(c * self.rows + yy as usize) * self.cols + xx as usize];
                            }
                        }
                    }
                    result.push(sum);
                }
            }
        }
        result
    }
}

fn draw(output: &[f32], rng: &mut StdRng) -> Point {
    let max = output[..20]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<_> = output[..20]
        .iter()
        .map(|p| ((p - max) * 3.0).exp())
        .collect();
    let mut pick = rng.r#gen::<f32>() * probs.iter().sum::<f32>();
    let index = probs
        .iter()
        .position(|p| {
            pick -= p;
            pick <= 0.0
        })
        .unwrap_or(19);
    let (a, b) = (normal(rng), normal(rng));
    let corr = output[100 + index].tanh();
    let scale = |i: usize| (output[60 + 2 * index + i].clamp(-7.0, 5.0) - 2.0).exp();
    [
        output[20 + 2 * index] + scale(0) * a,
        output[21 + 2 * index] + scale(1) * (corr * a + (1.0 - corr * corr).sqrt() * b),
    ]
}

fn islands(mask: &[bool], width: usize) -> Vec<Range<usize>> {
    let mut islands: Vec<Range<usize>> = Vec::new();
    for x in (0..width).filter(|&x| (0..HEIGHT).any(|y| mask[y * width + x])) {
        match islands.last_mut() {
            Some(span) if x <= span.end + 7 && x - span.start < 448 => span.end = x + 1,
            _ => islands.push(x..x + 1),
        }
    }
    islands
}

fn near_ink(mask: &[bool], width: usize, point: Point) -> bool {
    if !point.iter().all(|p| p.is_finite())
        || point[0] < -4.0
        || point[0] > width as f32 + 4.0
        || point[1] < -4.0
        || point[1] > HEIGHT as f32 + 4.0
    {
        return false;
    }
    let [x, y] = point.map(|v| v.round() as isize);
    (-4..=4).any(|dy| {
        (-4..=4).any(|dx| {
            let (xx, yy) = (x + dx, y + dy);
            xx >= 0
                && yy >= 0
                && xx < width as isize
                && yy < HEIGHT as isize
                && mask[yy as usize * width + xx as usize]
        })
    })
}
