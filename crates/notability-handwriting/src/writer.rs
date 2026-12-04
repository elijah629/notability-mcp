//! English line planning, style conditioning, and deterministic DDIM sampling.
use crate::{
    ink::{self, Line, PenLine, Stroke},
    layers::{Weights, attend, floats, heads_of, ints, unit, values},
};
use anyhow::{Context, Result, ensure};
use burn::{
    prelude::{Device, Tensor},
    tensor::activation::{gelu, relu, silu},
};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::{collections::HashMap, f32::consts::TAU, fs, path::Path, sync::OnceLock};

const MAX_POINTS: usize = 1200;
const NOISE_STEPS: usize = 100;
type Film = (Tensor<3>, Tensor<3>);

struct TimeFilm {
    pre: [Film; 6],
    global: Film,
    post: [Film; 4],
}

pub struct Writer {
    model: Weights,
    style: Weights,
    planner: Weights,
    recognizer: Weights,
    vocab: Vec<String>,
    tokens: HashMap<char, i64>,
}

pub struct Reference {
    planner_style: Tensor<3>,
    bias: Tensor<3>,
    time: Tensor<2>,
    film: Vec<OnceLock<TimeFilm>>,
    cross: [(Tensor<4>, Tensor<4>); 2],
    spread: f32,
}

impl Writer {
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let vocab: Vec<String> =
            serde_json::from_slice(&fs::read(dir.join("vocab.json")).context("read vocabulary")?)?;
        let tokens = vocab
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let mut chars = s.chars();
                let first = chars.next()?;
                chars.next().is_none().then_some((first, i as i64))
            })
            .collect();
        Ok(Self {
            model: Weights::open(dir, "writer", device)?,
            style: Weights::open(dir, "style", device)?,
            planner: Weights::open(dir, "planner", device)?,
            recognizer: Weights::open(dir, "recognizer", device)?,
            vocab,
            tokens,
        })
    }

    fn tokenize(&self, text: &str) -> Result<Vec<i64>> {
        ensure!(
            !text.trim().is_empty(),
            "provide at least one English character"
        );
        ensure!(
            text.chars().count() <= 200,
            "split text into lines of at most 200 characters"
        );
        text.chars()
            .map(|c| {
                let c = match c {
                    '‘' | '’' => '\'',
                    '“' | '”' => '"',
                    '–' | '—' => '-',
                    c => c,
                };
                ensure!(
                    c.is_ascii_graphic() || c == ' ',
                    "unsupported English text character {c:?}"
                );
                self.tokens
                    .get(&c)
                    .copied()
                    .with_context(|| format!("no checkpoint token for {c:?}"))
            })
            .collect()
    }

    pub fn reference(&self, samples: &[(Vec<Stroke>, Option<String>)]) -> Result<Reference> {
        ensure!(!samples.is_empty(), "provide at least one style sample");
        let device = &self.model.device;
        let mut embeddings = Vec::new();
        let mut keys = vec![self.model.matrix("enc.sink").reshape([1, 1, 256])];
        let mut spreads = Vec::new();
        for (strokes, text) in samples {
            let line = ink::deltas(strokes, true)?;
            let line = &line[..line.len().min(MAX_POINTS)];
            let h = self
                .style
                .reference_stem("", reference_features(line, false, device));
            let pooled =
                Tensor::cat(vec![h.clone().mean_dim(1), h.max_dim(1)], 2).reshape([1, 768]);
            let embedding = unit(
                self.style
                    .linear("head.3", gelu(self.style.linear("head.0", pooled))),
            );
            let h = self
                .model
                .reference_stem("enc.", reference_features(line, true, device));
            keys.push(
                self.model
                    .norm("enc.rkv.1", self.model.linear("enc.rkv.0", h)),
            );
            let ids = if let Some(text) = text {
                self.tokenize(text)?
            } else {
                self.read(line)
                    .into_iter()
                    .filter(|&id| {
                        self.vocab[id as usize].len() == 1 && self.vocab[id as usize].is_ascii()
                    })
                    .collect()
            };
            if !ids.is_empty() && ids.len() <= 200 {
                let planner_style = self.planner.linear("sty", embedding.clone()).unsqueeze_dim(1);
                let expected: usize = self.durations(&ids, planner_style).iter().sum();
                spreads.push((line.len() as f32 / expected.max(1) as f32).clamp(0.6, 1.4));
            }
            embeddings.push(embedding);
        }
        let embedding = unit(Tensor::cat(embeddings, 0).mean_dim(0));
        let style = self.model.linear("semb_proj", embedding.clone())
            + self.model.matrix("src_emb").slice([1..2, 0..256]);
        let spread = if spreads.is_empty() {
            1.0
        } else {
            spreads.iter().sum::<f32>() / spreads.len() as f32
        };
        let keys = Tensor::cat(keys, 1);
        let keys = keys.clone().expand([2, keys.dims()[1], 256]);
        let cross = [self.cross_keys(0, keys.clone()), self.cross_keys(1, keys)];
        let bias = self.model.linear("sin", style.clone()).unsqueeze_dim(1);
        let time = floats(
            (0..NOISE_STEPS).flat_map(time_embedding).collect(),
            [NOISE_STEPS, 128],
            device,
        );
        let time = silu(
            self.model
                .linear("tm.2", silu(self.model.linear("tm.0", time)))
                + self.model.linear("sp", style),
        );
        let planner_style = self.planner.linear("sty", embedding).unsqueeze_dim(1);
        Ok(Reference {
            planner_style,
            bias,
            time,
            film: (0..NOISE_STEPS).map(|_| OnceLock::new()).collect(),
            cross,
            spread,
        })
    }

    fn durations(&self, ids: &[i64], planner_style: Tensor<3>) -> Vec<usize> {
        let device = &self.model.device;
        let len = ids.len() + 2;
        let tokens = ints([&[1], ids, &[2]].concat(), device);
        let pos = ints((0..len as i64).collect(), device);
        let mut h = self.planner.lookup("emb", tokens)
            + self.planner.lookup("pos", pos)
            + planner_style;
        for i in 0..4 {
            h = self.planner.transformer(&format!("enc.layers.{i}"), h, 4);
        }
        let h = self.planner.linear("out.1", self.planner.norm("out.0", h));
        values(h)[1..len - 1]
            .iter()
            .map(|v| v.exp_m1().clamp(1.0, MAX_POINTS as f32).round_ties_even() as usize)
            .collect()
    }

    fn read(&self, line: &[[f32; 3]]) -> Vec<i64> {
        let mut y = 0.0;
        let features = line
            .iter()
            .flat_map(|&[dx, dy, pen]| {
                y += dy;
                [dx * 20.0, dy * 20.0, pen, y]
            })
            .collect();
        let w = &self.recognizer;
        let h = floats(features, [1, line.len(), 4], &w.device);
        let h = w.linear("inp.2", relu(w.linear("inp.0", h)));
        let h = w.linear("out", w.recurrent("rnn", h, 3, true));
        let mut ids = Vec::new();
        let mut previous = 0;
        for id in h
            .argmax(2)
            .into_data_as::<i64>()
            .try_into_vec::<i64>()
            .expect("int64 tensor")
        {
            if id != 0 && id != previous {
                ids.push(id);
            }
            previous = id;
        }
        ids
    }

    pub fn generate(
        &self,
        text: &str,
        reference: &Reference,
        seed: u64,
        steps: usize,
        attempts: usize,
    ) -> Result<Line> {
        ensure!(
            (2..=NOISE_STEPS).contains(&steps),
            "English steps must be between 2 and 100"
        );
        ensure!(
            (1..=16).contains(&attempts),
            "English attempts must be between 1 and 16"
        );
        let tokens = self.tokenize(text)?;
        let durations: Vec<usize> = crate::profile::measure("english.plan", || self
            .durations(&tokens, reference.planner_style.clone()))
            .into_iter()
            .map(|d| (d as f32 * reference.spread).round_ties_even().max(1.0) as usize)
            .collect();
        let length: usize = durations.iter().sum();
        ensure!(
            length <= MAX_POINTS,
            "this line needs {length} points, maximum {MAX_POINTS}. Split the line"
        );
        let device = &self.model.device;
        let (bias, static_features) = crate::profile::measure("english.conditioning.submit", || self.conditioning(&tokens, &durations, reference));
        let schedule: Vec<usize> = (0..steps)
            .map(|i| {
                ((NOISE_STEPS - 1) as f32 * (1.0 - i as f32 / (steps - 1) as f32)).round() as usize
            })
            .collect();
        let cache = std::env::var("NOTABILITY_DISABLE_ENGLISH_FILM_CACHE").as_deref() != Ok("1");
        let mut best = None;
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..attempts {
            let gpu = crate::profile::Span::new("english.diffusion_and_readback");
            let noise = (0..length * 3).map(|_| normal(&mut rng)).collect();
            let mut z = floats(noise, [1, length, 3], device);
            let mut x0 = Tensor::zeros([1, length, 3], device);
            for (i, &step) in schedule.iter().enumerate() {
                let feat = Tensor::cat(vec![z.clone(), x0, static_features.clone()], 2)
                    .expand([2, length, 11]);
                let build = || {
                    let g = reference.time.clone().slice([step..step + 1, 0..reference.time.dims()[1]]);
                    self.project_film(g.unsqueeze_dim(1))
                };
                let uncached;
                let film = if cache {
                    reference.film[step].get_or_init(build)
                } else {
                    uncached = build();
                    &uncached
                };
                let pred = self.denoise(feat, bias.clone(), film, &reference.cross);
                let cond = pred.clone().slice([0..1, 0..length, 0..3]);
                let uncond = pred.slice([1..2, 0..length, 0..3]);
                let out = uncond.clone() + (cond - uncond) * 1.5;
                let xy = out.clone().slice([0..1, 0..length, 0..2]);
                let pen = (out.slice([0..1, 0..length, 2..3]) * 0.5).tanh();
                x0 = Tensor::cat(vec![xy, pen], 2);
                if let Some(&next) = schedule.get(i + 1) {
                    let (a, b) = (alpha(step), alpha(next));
                    let eps = (z - x0.clone() * a.sqrt()) / (1.0 - a).sqrt();
                    z = x0.clone() * b.sqrt() + eps * (1.0 - b).sqrt();
                }
            }
            let line = decode(values(x0));
            drop(gpu);
            let candidate = ink::absolute(&line);
            ink::bounds(&candidate)?;
            if attempts == 1 {
                return Ok(Line {
                    text: text.to_owned(),
                    strokes: candidate,
                    character_error_rate: None,
                });
            }
            let error = edit_rate(&tokens, &self.read(&line));
            eprintln!(
                "Recognition error {:.0}% on generation attempt",
                error * 100.0
            );
            if best.as_ref().is_none_or(|(score, _)| error < *score) {
                best = Some((error, candidate));
            }
        }
        let (error, strokes) = best.context("no generation attempts")?;
        Ok(Line {
            text: text.to_owned(),
            strokes,
            character_error_rate: Some(error),
        })
    }

    fn conditioning(
        &self,
        tokens: &[i64],
        durations: &[usize],
        reference: &Reference,
    ) -> (Tensor<3>, Tensor<3>) {
        let length = durations.iter().sum();
        let device = &self.model.device;
        let mut char_ids = Vec::with_capacity(length);
        let mut prev = Vec::with_capacity(length);
        let mut next = Vec::with_capacity(length);
        let mut phase_ids = Vec::with_capacity(length);
        let mut static_features = Vec::with_capacity(length * 5);
        for (i, (&id, &d)) in tokens.iter().zip(durations).enumerate() {
            for j in 0..d {
                let p = j as f32 / d as f32;
                static_features.extend([
                    p,
                    (TAU * p).sin(),
                    (TAU * p).cos(),
                    (d as f32).ln_1p() / 3.0,
                    char_ids.len() as f32 / 600.0,
                ]);
                char_ids.push(id);
                prev.push(if i > 0 { tokens[i - 1] } else { 0 });
                next.push(tokens.get(i + 1).copied().unwrap_or(0));
                phase_ids.push((j * 8 / d) as i64);
            }
        }
        let null = ints(vec![self.vocab.len() as i64; length], device);
        let pair = |k: &str, ids| {
            self.model
                .lookup(k, Tensor::cat(vec![ints(ids, device), null.clone()], 0))
        };
        let bias = pair("ec", char_ids)
            + pair("ep", prev)
            + pair("en", next)
            + self.model.lookup("eph", ints(phase_ids, device))
            + reference.bias.clone();
        (bias, floats(static_features, [1, length, 5], device))
    }

    fn cross_keys(&self, i: usize, kv: Tensor<3>) -> (Tensor<4>, Tensor<4>) {
        let w = &self.model;
        let prefix = format!("xatt.{i}");
        let bias = w.vector(&format!("{prefix}.in_proj_bias"));
        let k = burn::tensor::module::linear(
            kv.clone(),
            w.matrix(&format!("{prefix}.k_proj_weight")).transpose(),
            Some(bias.clone().slice([384..768])),
        );
        let v = burn::tensor::module::linear(
            kv,
            w.matrix(&format!("{prefix}.v_proj_weight")).transpose(),
            Some(bias.slice([768..1152])),
        );
        (heads_of(k, 4), heads_of(v, 4))
    }

    fn cross(&self, i: usize, x: Tensor<3>, (k, v): &(Tensor<4>, Tensor<4>)) -> Tensor<3> {
        let w = &self.model;
        let prefix = format!("xatt.{i}");
        let q = burn::tensor::module::linear(
            w.norm(&format!("xln.{i}"), x.clone()),
            w.matrix(&format!("{prefix}.q_proj_weight")).transpose(),
            Some(w.vector(&format!("{prefix}.in_proj_bias")).slice([0..384])),
        );
        x + w.linear(
            &format!("{prefix}.out_proj"),
            attend(heads_of(q, 4), k.clone(), v.clone()),
        )
    }

    fn denoise(
        &self,
        feat: Tensor<3>,
        bias: Tensor<3>,
        film: &TimeFilm,
        cross: &[(Tensor<4>, Tensor<4>); 2],
    ) -> Tensor<3> {
        let w = &self.model;
        let mut x = w.linear("inp", feat) + bias;
        for (i, d) in [1, 2, 4, 8, 16, 1].into_iter().enumerate() {
            x = self.block(&format!("pre.{i}"), x, &film.pre[i], d);
        }
        let h = Self::film(w.norm("gln", x.clone()), &film.global);
        x = x + w.linear("gout", w.recurrent("gru", h, 2, false));
        x = self.cross(0, x, &cross[0]);
        for (i, d) in [2, 4, 8, 16].into_iter().enumerate() {
            x = self.block(&format!("post.{i}"), x, &film.post[i], d);
        }
        w.linear("head", w.norm("oln", self.cross(1, x, &cross[1])))
    }

    // These projections depend only on the loaded style and diffusion step,
    // never on the requested text, random seed, or candidate strokes.
    fn project_film(&self, g: Tensor<3>) -> TimeFilm {
        let project = |layer: &str| {
            let [a, b]: [_; 2] = self.model.linear(layer, g.clone()).chunk(2, 2).try_into().unwrap();
            (a + 1.0, b)
        };
        TimeFilm {
            pre: std::array::from_fn(|i| project(&format!("pre.{i}.film.l"))),
            global: project("gfilm.l"),
            post: std::array::from_fn(|i| project(&format!("post.{i}.film.l"))),
        }
    }

    fn film(x: Tensor<3>, (scale, shift): &Film) -> Tensor<3> {
        x * scale.clone() + shift.clone()
    }

    fn block(&self, layer: &str, x: Tensor<3>, film: &Film, d: usize) -> Tensor<3> {
        let w = &self.model;
        let h = w
            .conv1(
                &format!("{layer}.dw"),
                x.clone().swap_dims(1, 2),
                1,
                3 * d,
                d,
                384,
            )
            .swap_dims(1, 2);
        let h = Self::film(w.norm(&format!("{layer}.ln"), h), film);
        let h = w.linear(
            &format!("{layer}.f2"),
            gelu(w.linear(&format!("{layer}.f1"), h)),
        );
        x + h * w.vector(&format!("{layer}.gam")).reshape([1, 1, 384])
    }
}

fn reference_features(line: &[[f32; 3]], lower_median: bool, device: &Device) -> Tensor<3> {
    let ys: Vec<f32> = line
        .iter()
        .scan(0.0, |y, p| {
            *y += p[1];
            Some(*y)
        })
        .collect();
    let mut sorted = ys.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let m = (sorted.len() - 1) / 2;
    let middle = if lower_median {
        sorted[m]
    } else {
        (sorted[m] + sorted[sorted.len() / 2]) * 0.5
    };
    let features = line
        .iter()
        .zip(ys)
        .flat_map(|(&[dx, dy, pen], y)| [dx * 50.0, dy * 50.0, pen, y - middle])
        .collect();
    floats(features, [1, line.len(), 4], device)
}

fn alpha(step: usize) -> f32 {
    let offset = 0.008;
    let half_pi = std::f32::consts::FRAC_PI_2;
    let t = (step + 1) as f32 / NOISE_STEPS as f32;
    ((((t + offset) / (1.0 + offset)) * half_pi).cos().powi(2)
        / ((offset / (1.0 + offset)) * half_pi).cos().powi(2))
    .clamp(1e-4, 0.9999)
}

pub fn position_embedding(position: f32, half: usize) -> Vec<f32> {
    let phases: Vec<_> = (0..half)
        .map(|i| position * (-10000f32.ln() * i as f32 / half as f32).exp())
        .collect();
    phases
        .iter()
        .map(|v| v.sin())
        .chain(phases.iter().map(|v| v.cos()))
        .collect()
}

fn time_embedding(step: usize) -> Vec<f32> {
    position_embedding(step as f32 * 10.0, 64)
}

pub fn normal(rng: &mut StdRng) -> f32 {
    let u = rng.gen_range(f32::MIN_POSITIVE..1.0);
    let v = rng.gen_range(0.0..1.0);
    (-2.0 * u.ln()).sqrt() * (TAU * v).cos()
}

fn decode(pred: Vec<f32>) -> PenLine {
    let mut line: PenLine = Vec::new();
    let mut prev = [0.0; 2];
    for (i, p) in pred.chunks_exact(3).enumerate() {
        let pt = [p[0] * 0.6 + i as f32 * 0.017, p[1] * 0.25];
        let [dx, dy] = if i == 0 {
            [0.0, 0.0]
        } else {
            [pt[0] - prev[0], pt[1] - prev[1]]
        };
        line.push([dx, dy, (p[2] > 0.0) as u8 as f32]);
        prev = pt;
    }
    line.last_mut().unwrap()[2] = 1.0;
    line
}

fn edit_rate(target: &[i64], read: &[i64]) -> f32 {
    let mut row: Vec<_> = (0..=read.len()).collect();
    for (i, a) in target.iter().enumerate() {
        let mut prev = row[0];
        row[0] = i + 1;
        for (j, b) in read.iter().enumerate() {
            let above = row[j + 1];
            row[j + 1] = (above + 1).min(row[j] + 1).min(prev + usize::from(a != b));
            prev = above;
        }
    }
    row[read.len()] as f32 / target.len() as f32
}
