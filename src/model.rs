//! Graph-conditioned diffusion and a structure-preserving stroke autoencoder.

use std::{cell::RefCell, collections::HashMap};

use crate::relast::RELATIONS;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use tch::{Kind, Reduction, Tensor, nn, nn::Module};

const MAX_DEPTH: i64 = 48;
pub const STRIDE: i64 = 4;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelConfig {
    pub width: i64,
    pub latent: i64,
    pub heads: i64,
    pub layers: usize,
    pub coord_beta: f64,
    pub tangent_beta: f64,
    pub tangent_weight: f64,
    pub pen_weight: f64,
    pub pen_positive_weight: f64,
    pub pen_focal_gamma: f64,
    pub kl_weight: f64,
    pub kl_warmup: u64,
    pub symbol_weight: f64,
    pub relation_weight: f64,
    pub depth_weight: f64,
    pub diffusion_timesteps: i64,
    pub dit_rope: bool,
    pub condition_dropout: f64,
    pub length_weight: f64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            width: 192,
            latent: 32,
            heads: 6,
            layers: 8,
            coord_beta: 0.06,
            tangent_beta: 0.02,
            tangent_weight: 0.5,
            pen_weight: 0.25,
            pen_positive_weight: 3.0,
            pen_focal_gamma: 2.0,
            kl_weight: 1e-4,
            kl_warmup: 1000,
            symbol_weight: 0.05,
            relation_weight: 0.04,
            depth_weight: 0.01,
            diffusion_timesteps: 1000,
            dit_rope: false,
            condition_dropout: 0.1,
            length_weight: 0.05,
        }
    }
}

impl ModelConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.width >= 16
                && self.width % 2 == 0
                && self.heads > 0
                && self.width % self.heads == 0,
            "model.width must be even, at least 16, and divisible by model.heads"
        );
        ensure!(
            self.latent > 0 && self.layers > 0 && (1..i64::MAX).contains(&self.diffusion_timesteps),
            "model.latent, model.layers, and model.diffusion_timesteps must be positive"
        );
        ensure!(
            !self.dit_rope || (self.width / self.heads) % 2 == 0,
            "model.dit_rope requires an even attention head width"
        );
        for (name, value) in [
            ("coord_beta", self.coord_beta),
            ("tangent_beta", self.tangent_beta),
            ("tangent_weight", self.tangent_weight),
            ("pen_weight", self.pen_weight),
            ("pen_positive_weight", self.pen_positive_weight),
            ("pen_focal_gamma", self.pen_focal_gamma),
            ("kl_weight", self.kl_weight),
            ("symbol_weight", self.symbol_weight),
            ("relation_weight", self.relation_weight),
            ("depth_weight", self.depth_weight),
            ("length_weight", self.length_weight),
        ] {
            ensure!(
                value.is_finite() && value >= 0.,
                "model.{name} must be finite and nonnegative"
            );
        }
        ensure!(
            (0. ..1.).contains(&self.condition_dropout),
            "model.condition_dropout must be in [0, 1)"
        );
        Ok(())
    }
}

pub struct Loss {
    pub total: Tensor,
    pub metrics: Vec<(&'static str, Tensor)>,
}

pub struct SampleOptions {
    pub max_points: i64,
    pub steps: i64,
    pub seed: i64,
    pub points: Option<i64>,
    pub guidance: f64,
    pub length_variation: f64,
}

/// Matrix parameters belonging to embeddings and prediction heads use the auxiliary optimizer.
pub fn is_auxiliary(name: &str) -> bool {
    [
        "posterior.weight",
        "trajectory.weight",
        "symbol.weight",
        "relation.weight",
        "depth.weight",
        "output.weight",
        "length_head.last.weight",
    ]
    .iter()
    .any(|suffix| name == *suffix || name.strip_suffix(suffix).is_some_and(|p| p.ends_with('.')))
}

thread_local! {
    static POSITION_FREQUENCIES: RefCell<HashMap<(tch::Device, i64), Tensor>> = RefCell::new(HashMap::new());
    static POSITION_TABLES: RefCell<HashMap<(tch::Device, i64), Tensor>> = RefCell::new(HashMap::new());
    static NOISE_TABLES: RefCell<HashMap<(tch::Device, i64), (Tensor, Tensor)>> = RefCell::new(HashMap::new());
    static ROTARY_TABLES: RefCell<HashMap<(tch::Device, i64, Kind), (Tensor, Tensor, Tensor)>> = RefCell::new(HashMap::new());
}

fn positions(index: &Tensor, width: i64) -> Tensor {
    let frequencies = POSITION_FREQUENCIES.with(|cache| {
        let mut cache = cache.borrow_mut();
        cache.entry((index.device(), width)).or_insert_with(|| {
            (Tensor::arange(width / 2, (Kind::Float, index.device()))
                * (-10_000_f64.ln() / (width / 2 - 1) as f64)).exp()
        }).shallow_clone()
    });
    let phase = index.to_kind(Kind::Float).unsqueeze(-1) * frequencies;
    Tensor::cat(&[phase.sin(), phase.cos()], -1)
}

fn sequence_positions(length: i64, width: i64, device: tch::Device) -> Tensor {
    POSITION_TABLES.with(|cache| {
        let mut cache = cache.borrow_mut();
        let key = (device, width);
        if cache.get(&key).is_none_or(|table| table.size()[0] < length) {
            let table = positions(&Tensor::arange(length, (Kind::Float, device)), width);
            cache.insert(key, table);
        }
        cache[&key].narrow(0, 0, length)
    })
}

fn training_noise_schedule(indices: &Tensor, steps: i64) -> (Tensor, Tensor) {
    NOISE_TABLES.with(|cache| {
        let mut cache = cache.borrow_mut();
        let key = (indices.device(), steps);
        let (signal, noise) = cache.entry(key).or_insert_with(|| {
            let times = Tensor::arange(steps + 1, (Kind::Float, indices.device())) / steps as f64;
            noise_schedule(&times)
        });
        (signal.index_select(0, indices), noise.index_select(0, indices))
    })
}

pub fn mask_values(tensor: &Tensor, mask: &Tensor) -> Tensor {
    tensor * mask.unsqueeze(-1).to_kind(tensor.kind())
}

fn masked_mean(loss: &Tensor, mask: &Tensor) -> Tensor {
    let mut weight = mask.shallow_clone();
    for _ in mask.dim()..loss.dim() {
        weight = weight.unsqueeze(-1);
    }
    let weight = weight.expand_as(loss);
    (loss * &weight).sum(Kind::Float) / weight.sum(Kind::Float).clamp_min(1.)
}

fn classification(logits: &Tensor, target: &Tensor, mask: &Tensor) -> Tensor {
    let loss = logits
        .transpose(1, 2)
        .to_kind(Kind::Float)
        .cross_entropy_loss(target, None::<&Tensor>, Reduction::None, -100, 0.);
    masked_mean(&loss, mask)
}

fn uniform_init(fan_in: i64) -> nn::Init {
    let bound = 1. / (fan_in as f64).sqrt();
    nn::Init::Uniform {
        lo: -bound,
        up: bound,
    }
}

fn linear(p: nn::Path, input: i64, output: i64, bias: bool) -> nn::Linear {
    nn::linear(
        p,
        input,
        output,
        nn::LinearConfig {
            ws_init: uniform_init(input),
            bias,
            bs_init: None,
        },
    )
}

fn linear_zero(p: nn::Path, input: i64, output: i64) -> nn::Linear {
    nn::linear(
        p,
        input,
        output,
        nn::LinearConfig {
            ws_init: nn::Init::Const(0.),
            bs_init: Some(nn::Init::Const(0.)),
            bias: true,
        },
    )
}

fn norm(p: nn::Path, width: i64, affine: bool) -> nn::LayerNorm {
    nn::layer_norm(
        p,
        vec![width],
        nn::LayerNormConfig {
            elementwise_affine: affine,
            ..Default::default()
        },
    )
}

fn feed_forward(
    p: nn::Path,
    input: i64,
    hidden: i64,
    output: i64,
    activate: fn(&Tensor) -> Tensor,
) -> nn::Sequential {
    nn::seq()
        .add(linear(&p / "first", input, hidden, true))
        .add_fn(activate)
        .add(linear(&p / "last", hidden, output, true))
}

/// A two-dimensional parameter keeps each convolution kernel in Muon's matrix group.
struct Convolution {
    w: Tensor,
    b: Tensor,
    shape: [i64; 3],
    stride: i64,
    padding: i64,
    up: bool,
}

impl Convolution {
    fn new(p: nn::Path, width: i64, kernel: i64, stride: i64, padding: i64, up: bool) -> Self {
        Self {
            w: p.var(
                "weight",
                &[width, width * kernel],
                uniform_init(width * kernel),
            ),
            b: p.zeros("bias", &[width]),
            shape: [width, width, kernel],
            stride,
            padding,
            up,
        }
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        let x = x.transpose(1, 2);
        let w = self.w.view(self.shape);
        let y = if self.up {
            x.conv_transpose1d(
                &w,
                Some(&self.b),
                [self.stride],
                [self.padding],
                [0],
                1,
                [1],
            )
        } else {
            x.conv1d(&w, Some(&self.b), [self.stride], [self.padding], [1], 1)
        };
        y.transpose(1, 2)
    }
}

struct LocalBlock {
    norm: nn::LayerNorm,
    mix: Convolution,
    ff: nn::Sequential,
}

impl LocalBlock {
    fn new(p: nn::Path, width: i64) -> Self {
        Self {
            norm: norm(&p / "norm", width, true),
            mix: Convolution::new(&p / "mix", width, 3, 1, 1, false),
            ff: feed_forward(&p / "ff", width, width * 2, width, Tensor::silu),
        }
    }

    fn forward(&self, x: &Tensor, mask: &Tensor) -> Tensor {
        let feature = self.mix.forward(&mask_values(&self.norm.forward(x), mask));
        mask_values(&(x + self.ff.forward(&feature)), mask)
    }
}

struct Attention {
    heads: i64,
    q: nn::Linear,
    kv: nn::Linear,
    out: nn::Linear,
}

struct RotaryPositions {
    length: i64,
    head_width: i64,
}

impl RotaryPositions {
    fn new(length: i64, head_width: i64, _like: &Tensor) -> Self {
        Self { length, head_width }
    }

    fn rotate(&self, projected: &Tensor) -> Tensor {
        let components = projected.chunk(2, -1);
        let (cos, sin, neg_sin) = ROTARY_TABLES.with(|cache| {
            let mut cache = cache.borrow_mut();
            let key = (projected.device(), self.head_width, projected.kind());
            let replace = cache.get(&key).is_none_or(|(cos, _, _)| cos.size()[0] < self.length);
            if replace {
                let half = self.head_width / 2;
                let options = (Kind::Float, projected.device());
                let frequency = (Tensor::arange(half, options) * (-10_000_f64.ln() / half as f64)).exp();
                let phase = Tensor::arange(self.length, options).unsqueeze(-1) * frequency;
                let sin = phase.sin().to_kind(projected.kind());
                let neg_sin = -&sin;
                cache.insert(key, (phase.cos().to_kind(projected.kind()), sin, neg_sin));
            }
            let (cos, sin, neg_sin) = &cache[&key];
            (
                cos.narrow(0, 0, self.length),
                sin.narrow(0, 0, self.length),
                neg_sin.narrow(0, 0, self.length),
            )
        });
        let first = (&components[0] * &cos).addcmul(&components[1], &neg_sin);
        let second = (&components[1] * cos).addcmul(&components[0], &sin);
        Tensor::cat(&[first, second], -1)
    }
}

impl Attention {
    fn new(p: nn::Path, width: i64, heads: i64) -> Self {
        Self {
            heads,
            q: linear(&p / "q", width, width, false),
            kv: linear(&p / "kv", width, width * 2, false),
            out: linear(&p / "out", width, width, false),
        }
    }

    fn split(&self, t: &Tensor) -> Tensor {
        t.unflatten(-1, [self.heads, -1]).transpose(1, 2)
    }

    fn forward(&self, query: &Tensor, context: &Tensor, valid: &Tensor) -> Tensor {
        self.attend(query, context, valid, None)
    }

    fn attend(
        &self,
        query: &Tensor,
        context: &Tensor,
        valid: &Tensor,
        rotary: Option<&RotaryPositions>,
    ) -> Tensor {
        let q = self.split(&self.q.forward(query));
        let kv = self.kv.forward(context).chunk(2, -1);
        let (k, v) = (self.split(&kv[0]), self.split(&kv[1]));
        let (q, k) = match rotary {
            Some(positions) => (positions.rotate(&q), positions.rotate(&k)),
            None => (q, k),
        };
        let mask = valid.unsqueeze(1).unsqueeze(1);
        let attended =
            Tensor::scaled_dot_product_attention(&q, &k, &v, Some(&mask), 0., false, None, false);
        self.out.forward(&attended.transpose(1, 2).flatten(2, -1))
    }
}

pub struct MathVae {
    config: ModelConfig,
    input: nn::Linear,
    encoder: Vec<(Convolution, LocalBlock)>,
    posterior: nn::Linear,
    decode_input: nn::Linear,
    decoder: Vec<(Convolution, LocalBlock)>,
    trajectory: nn::Linear,
    ocr_input: nn::Linear,
    ocr_attn: Attention,
    ocr_norm: nn::LayerNorm,
    ocr_ff: nn::Sequential,
    symbol: nn::Linear,
    relation: nn::Linear,
    depth: nn::Linear,
}

impl MathVae {
    pub fn new(p: &nn::Path, config: &ModelConfig, vocabulary: i64) -> Self {
        let w = config.width;
        let stages = |name, up| {
            let stage = p / name;
            (0..2)
                .map(|i| {
                    let layer = &stage / i;
                    (
                        Convolution::new(&layer / "resample", w, 4, 2, 1, up),
                        LocalBlock::new(&layer / "local", w),
                    )
                })
                .collect()
        };
        Self {
            config: config.clone(),
            input: linear(p / "input", 4, w, true),
            encoder: stages("encoder", false),
            posterior: linear(p / "posterior", w, config.latent * 2, true),
            decode_input: linear(p / "decode_input", config.latent, w, true),
            decoder: stages("decoder", true),
            trajectory: linear(p / "trajectory", w, 3, true),
            ocr_input: linear(p / "ocr_input", config.latent, w, true),
            ocr_attn: Attention::new(p / "ocr_attn", w, config.heads),
            ocr_norm: norm(p / "ocr_norm", w, true),
            ocr_ff: feed_forward(p / "ocr_ff", w, w * 2, w, |t| t.gelu("none")),
            symbol: linear(p / "symbol", w, vocabulary, true),
            relation: linear(p / "relation", w, RELATIONS.len() as i64, true),
            depth: linear(p / "depth", w, MAX_DEPTH + 1, true),
        }
    }

    pub fn encode(&self, ink: &Tensor) -> (Tensor, Tensor, Tensor) {
        let mut valid = ink.select(-1, 3).to_kind(Kind::Bool);
        let mut x = mask_values(&self.input.forward(ink), &valid);
        for (down, block) in &self.encoder {
            valid = valid.unflatten(-1, [-1, 2]).any_dim(-1, false);
            x = block.forward(&down.forward(&x), &valid);
        }
        let latent = self.posterior.forward(&x).to_kind(Kind::Float).chunk(2, -1);
        let mean = mask_values(&latent[0], &valid);
        let logvar = mask_values(&latent[1].clamp(-10., 4.), &valid);
        (mean, logvar, valid)
    }

    pub fn decode(&self, latent: &Tensor, valid: &Tensor) -> Tensor {
        let mut x = mask_values(&self.decode_input.forward(latent), valid);
        let mut valid = valid.shallow_clone();
        for (up, block) in &self.decoder {
            valid = valid.repeat_interleave_self_int(2, -1, valid.size()[1] * 2);
            x = block.forward(&up.forward(&x), &valid);
        }
        self.trajectory.forward(&x).to_kind(Kind::Float)
    }

    fn recognize(&self, latent: &Tensor, valid: &Tensor, tokens: i64) -> (Tensor, Tensor, Tensor) {
        // Slot queries receive only position, keeping label information out of the decoder.
        let size = latent.size();
        let w = self.config.width;
        let device = latent.device();
        let memory = self.ocr_input.forward(latent)
            + sequence_positions(size[1], w, device);
        let query = sequence_positions(tokens, w, device)
            .unsqueeze(0)
            .expand([size[0], -1, -1], true);
        let attended = self.ocr_attn.forward(&query, &memory, valid);
        let features = query + attended;
        let local = self.ocr_ff.forward(&self.ocr_norm.forward(&features));
        let features = features + local;
        (
            self.symbol.forward(&features),
            self.relation.forward(&features),
            self.depth.forward(&features),
        )
    }

    pub fn symbol_loss(
        &self,
        latent: &Tensor,
        valid: &Tensor,
        targets: &Tensor,
        conditioned: &Tensor,
    ) -> Tensor {
        let (symbols, _, _) = self.recognize(latent, valid, targets.size()[1]);
        classification(
            &symbols,
            targets,
            &targets.gt(1).logical_and(&conditioned.unsqueeze(1)),
        )
    }

    pub fn loss(&self, ink: &Tensor, tree: &Tensor, stochastic: bool, step: u64) -> Loss {
        let cfg = &self.config;
        let valid = ink.select(-1, 3).to_kind(Kind::Bool);
        let (mean, logvar, zmask) = self.encode(ink);
        let z = if stochastic {
            &mean + mean.randn_like() * (&logvar * 0.5).exp()
        } else {
            mean.shallow_clone()
        };
        let z = mask_values(&z, &zmask);
        let xy_pen = self.decode(&z, &zmask);
        let coords = xy_pen.narrow(-1, 0, 2);
        let truth = ink.narrow(-1, 0, 2);
        let coord = masked_mean(
            &coords.smooth_l1_loss(&truth, Reduction::None, cfg.coord_beta),
            &valid,
        );

        let pen_target = ink.select(-1, 2);
        let span = ink.size()[1] - 1;
        let same_stroke = valid.narrow(1, 1, span).logical_and(
            &pen_target
                .narrow(1, 1, span)
                .to_kind(Kind::Bool)
                .logical_not(),
        );
        let delta = |x: &Tensor| x.narrow(1, 1, span) - x.narrow(1, 0, span);
        let tangent = masked_mean(
            &delta(&coords).smooth_l1_loss(&delta(&truth), Reduction::None, cfg.tangent_beta),
            &same_stroke,
        );
        let bce = xy_pen.select(-1, 2).binary_cross_entropy_with_logits(
            &pen_target,
            None::<&Tensor>,
            None::<&Tensor>,
            Reduction::None,
        );
        let p_weight = pen_target * (cfg.pen_positive_weight - 1.) + 1.;
        let focal = (-(-&bce).expm1()).pow_tensor_scalar(cfg.pen_focal_gamma);
        let pen = masked_mean(&(p_weight * focal * bce), &valid);
        let kl = masked_mean(
            &((&logvar + 1. - mean.square() - logvar.exp()) * -0.5),
            &zmask,
        );

        let (symbol, relation, depth) = self.recognize(&z, &zmask, tree.size()[1]);
        let token_id = tree.select(-1, 0);
        let known = token_id.gt(1);
        let tokens = token_id.ne(0);
        let sym = classification(&symbol, &token_id, &known);
        let rel = classification(&relation, &tree.select(-1, 1), &tokens);
        let dep = classification(&depth, &tree.select(-1, 2).clamp_max(MAX_DEPTH), &tokens);
        let kl_scale =
            step.saturating_add(1).min(cfg.kl_warmup.max(1)) as f64 / cfg.kl_warmup.max(1) as f64;
        let total = &coord
            + &tangent * cfg.tangent_weight
            + &pen * cfg.pen_weight
            + &kl * (cfg.kl_weight * kl_scale)
            + &sym * cfg.symbol_weight
            + &rel * cfg.relation_weight
            + &dep * cfg.depth_weight;
        Loss {
            total,
            metrics: vec![
                ("coord", coord),
                ("tangent", tangent),
                ("pen", pen),
                ("kl", kl),
                ("symbol", sym),
                ("relation", rel),
                ("depth", dep),
            ],
        }
    }
}

struct Graph {
    encoded: Tensor,
    valid: Tensor,
    location: Tensor,
    log_scale: Tensor,
}

struct GraphEncoder {
    symbol: nn::Embedding,
    relation: nn::Embedding,
    depth: nn::Embedding,
    parent_projection: nn::Linear,
    local: LocalBlock,
    norm: nn::LayerNorm,
    attention: Attention,
    length_head: nn::Sequential,
}

impl GraphEncoder {
    fn new(p: nn::Path, config: &ModelConfig, vocabulary: i64) -> Self {
        let w = config.width;
        let symbol = nn::embedding(
            &p / "symbol",
            vocabulary,
            w,
            nn::EmbeddingConfig {
                padding_idx: 0,
                ..Default::default()
            },
        );
        tch::no_grad(|| {
            let _ = symbol.ws.get(0).zero_();
        });
        Self {
            symbol,
            relation: nn::embedding(
                &p / "relation",
                RELATIONS.len() as i64,
                w,
                Default::default(),
            ),
            depth: nn::embedding(&p / "depth", MAX_DEPTH + 1, w, Default::default()),
            parent_projection: linear(&p / "parent_projection", w, w, true),
            local: LocalBlock::new(&p / "local", w),
            norm: norm(&p / "norm", w, true),
            attention: Attention::new(&p / "attention", w, config.heads),
            length_head: feed_forward(&p / "length_head", w + 1, w, 2, Tensor::silu),
        }
    }

    fn forward(&self, tree: &Tensor, counts: &Tensor) -> Graph {
        let symbols = tree.select(-1, 0);
        let valid = symbols.ne(0);
        let symbols = self.symbol.forward(&symbols);
        let parents = tree.select(-1, 3).unsqueeze(-1).expand_as(&symbols);
        let parents = symbols
            .constant_pad_nd([0, 0, 1, 0])
            .gather(1, &parents, false);
        // RelAST serializes relation and depth-aware symbol nodes separately.
        let relations = self.relation.forward(&tree.select(-1, 1));
        let symbols = symbols
            + self.depth.forward(&tree.select(-1, 2).clamp_max(MAX_DEPTH))
            + self.parent_projection.forward(&parents);
        let tokens = Tensor::stack(&[relations, symbols], 2).flatten(1, 2);
        let valid = valid.unsqueeze(-1).expand([-1, -1, 2], true).flatten(1, 2);
        let x = self.local.forward(&tokens, &valid);
        let pos = sequence_positions(x.size()[1], x.size()[2], x.device());
        let x = x + pos;
        let normalized = self.norm.forward(&x);
        let encoded = mask_values(
            &(x + self.attention.forward(&normalized, &normalized, &valid)),
            &valid,
        );
        let pooled = encoded.sum_dim_intlist(1, false, Kind::Float)
            / valid.sum_dim_intlist(1, true, Kind::Float).clamp_min(1.);
        let length = self
            .length_head
            .forward(&Tensor::cat(
                &[pooled.detach(), counts.to_kind(Kind::Float).log1p().unsqueeze(1)],
                1,
            ))
            .to_kind(Kind::Float);
        Graph {
            encoded,
            valid,
            location: length.select(-1, 0) + 64_f64.ln(),
            log_scale: length.select(-1, 1).clamp(-2.5, 1.),
        }
    }
}

struct DitBlock {
    norm: nn::LayerNorm,
    self_attn: Attention,
    cross_attn: Attention,
    ff: nn::Sequential,
    modulation: nn::Linear,
}

impl DitBlock {
    fn new(p: nn::Path, width: i64, heads: i64) -> Self {
        Self {
            norm: norm(&p / "norm", width, false),
            self_attn: Attention::new(&p / "self_attn", width, heads),
            cross_attn: Attention::new(&p / "cross_attn", width, heads),
            ff: feed_forward(&p / "ff", width, width * 4, width, |t| t.gelu("tanh")),
            modulation: linear_zero(&p / "modulation", width, width * 9),
        }
    }

    fn forward(
        &self,
        x: &Tensor,
        valid: &Tensor,
        graph: &Tensor,
        graph_mask: &Tensor,
        condition: &Tensor,
        rotary: Option<&RotaryPositions>,
    ) -> Tensor {
        let m = self.modulation.forward(condition).unsqueeze(1).chunk(9, -1);
        let y = m[0].addcmul(&self.norm.forward(x), &(&m[1] + 1.));
        let x = x.addcmul(&m[2], &self.self_attn.attend(&y, &y, valid, rotary));
        let y = m[3].addcmul(&self.norm.forward(&x), &(&m[4] + 1.));
        let x = x.addcmul(&m[5], &self.cross_attn.forward(&y, graph, graph_mask));
        let y = m[6].addcmul(&self.norm.forward(&x), &(&m[7] + 1.));
        x.addcmul(&m[8], &self.ff.forward(&y))
    }
}

pub struct MathDit {
    config: ModelConfig,
    graph: GraphEncoder,
    null_graph: Tensor,
    input: nn::Linear,
    position: Option<Convolution>,
    condition: nn::Sequential,
    count_scale: Tensor,
    blocks: Vec<DitBlock>,
    norm: nn::LayerNorm,
    output: nn::Linear,
}

impl MathDit {
    pub fn new(p: &nn::Path, config: &ModelConfig, vocabulary: i64) -> Self {
        let w = config.width;
        let block = p / "blocks";
        Self {
            config: config.clone(),
            graph: GraphEncoder::new(p / "graph", config, vocabulary),
            null_graph: p.zeros("null_graph", &[w]),
            input: linear(p / "input", config.latent + w, w, true),
            position: config
                .dit_rope
                .then(|| Convolution::new(p / "position", w, 3, 1, 1, false)),
            condition: feed_forward(p / "condition", w, w, w, Tensor::silu),
            count_scale: p.zeros("count_scale", &[1]),
            blocks: (0..config.layers)
                .map(|i| DitBlock::new(&block / i, w, config.heads))
                .collect(),
            norm: norm(p / "norm", w, false),
            output: linear_zero(p / "output", w, config.latent),
        }
    }

    fn denoise(
        &self,
        noisy: &Tensor,
        valid: &Tensor,
        time: &Tensor,
        counts: &Tensor,
        graph: &Tensor,
        graph_mask: &Tensor,
    ) -> Tensor {
        let w = self.config.width;
        let time_embedding = self.condition.forward(&positions(
            &(time * self.config.diffusion_timesteps as f64),
            w,
        ));
        // DiffMath Eq. 6: progressively incorporate the global symbol count.
        let scale = self.count_scale.tanh()
            * (Tensor::ones_like(time) - time)
            * counts.to_kind(Kind::Float).log1p()
            + 1.;
        let condition = time_embedding * scale.unsqueeze(1);
        // The RelAST and ink sequences have different lengths. Align content
        // by normalized position before channel fusion, retaining cross-attention
        // in the blocks to learn nonuniform symbol durations and stroke order.
        let aligned = align_content(graph, graph_mask, valid);
        let input = self.input.forward(&Tensor::cat(&[noisy, &aligned], -1));
        let length = noisy.size()[1];
        let (pos, rotary) = if let Some(conv) = &self.position {
            (
                conv.forward(&mask_values(&input, valid)),
                Some(RotaryPositions::new(length, w / self.config.heads, noisy)),
            )
        } else {
            (
                sequence_positions(length, w, noisy.device()),
                None,
            )
        };
        let mut x = mask_values(&(input + pos), valid);
        // Attention excludes padded keys in every block. Padded queries cannot
        // affect valid tokens, so their outputs only need masking at the end.
        for block in &self.blocks {
            x = block.forward(&x, valid, graph, graph_mask, &condition, rotary.as_ref());
        }
        mask_values(
            &self
                .output
                .forward(&self.norm.forward(&x))
                .to_kind(Kind::Float),
            valid,
        )
    }

    fn drop_condition(
        &self,
        graph: &Graph,
        counts: &Tensor,
        drop: &Tensor,
    ) -> (Tensor, Tensor, Tensor) {
        let null = self
            .null_graph
            .to_kind(graph.encoded.kind())
            .view([1, 1, -1]);
        let first = Tensor::arange(graph.encoded.size()[1], (Kind::Int64, counts.device())).eq(0);
        (
            null.where_self(&drop.unsqueeze(1).unsqueeze(1), &graph.encoded),
            first.where_self(&drop.unsqueeze(1), &graph.valid),
            counts.masked_fill(drop, 0),
        )
    }

    pub fn loss(
        &self,
        clean: &Tensor,
        valid: &Tensor,
        tree: &Tensor,
        counts: &Tensor,
        point_counts: &Tensor,
        training: bool,
        symbol_loss: Option<impl FnOnce(&Tensor, &Tensor) -> (f64, Tensor)>,
    ) -> Loss {
        let graph = self.graph.forward(tree, counts);
        let (encoding, mask, counts) = if training && self.config.condition_dropout > 0. {
            let drop = Tensor::rand(counts.size(), (Kind::Float, counts.device()))
                .lt(self.config.condition_dropout);
            self.drop_condition(&graph, counts, &drop)
        } else {
            (graph.encoded, graph.valid, counts.shallow_clone())
        };
        let steps = self.config.diffusion_timesteps;
        let indices = Tensor::randint_low(
            1,
            steps + 1,
            [clean.size()[0]],
            (Kind::Int64, clean.device()),
        );
        let time = indices.to_kind(Kind::Float) / steps as f64;
        let (signal, noise_weight) = training_noise_schedule(&indices, steps);
        let xt = signal * clean + noise_weight * clean.randn_like();
        let predicted = self.denoise(&xt, valid, &time, &counts, &encoding, &mask);
        let diffusion = masked_mean(&(&predicted - clean).square(), valid);
        let distance =
            (point_counts.to_kind(Kind::Float).log() - graph.location) * (-&graph.log_scale).exp();
        let length = (distance.square() * 0.5 + graph.log_scale).mean(Kind::Float);
        let mut total = &diffusion + &length * self.config.length_weight;
        let mut metrics = vec![("diffusion", diffusion), ("length_nll", length)];
        if let Some(symbol_loss) = symbol_loss {
            let (weight, loss) = symbol_loss(&predicted, &counts.gt(0));
            total += &loss * weight;
            metrics.push(("dit_symbol", loss));
        }
        Loss { total, metrics }
    }

    pub fn generate(
        &self,
        vae: &MathVae,
        tree: &Tensor,
        count: &Tensor,
        stats: (&Tensor, &Tensor),
        opts: &SampleOptions,
    ) -> Tensor {
        tch::no_grad(|| {
            tch::manual_seed(opts.seed);
            let device = tree.device();
            let graph = self.graph.forward(tree, count);
            let point_count = opts.points.unwrap_or_else(|| {
                let noise = Tensor::randn([], (Kind::Float, device));
                let length =
                    &graph.location + noise * graph.log_scale.exp() * opts.length_variation;
                let length = length.clamp(0., (opts.max_points as f64).ln()).exp();
                (length.double_value(&[0]).round() as i64).clamp(1, opts.max_points)
            });
            let length = (point_count + STRIDE - 1) / STRIDE;
            let mut latent = Tensor::randn([1, length, self.config.latent], (Kind::Float, device));
            let valid = Tensor::ones([1, length], (Kind::Bool, device));

            // Evaluate both guidance branches in one tensor batch.
            let guidance = if opts.guidance == 1. {
                None
            } else {
                let drop = Tensor::ones_like(count).to_kind(Kind::Bool);
                let (encoded, mask, empty_count) = self.drop_condition(&graph, count, &drop);
                Some((
                    Tensor::cat(&[&graph.encoded, &encoded], 0),
                    Tensor::cat(&[&graph.valid, &mask], 0),
                    Tensor::cat(&[count, &empty_count], 0),
                    valid.expand([2, length], true),
                ))
            };

            let schedule = Tensor::linspace(1., 0., opts.steps + 1, (Kind::Float, device));
            let (signal, noise) = noise_schedule(&schedule);
            for step in 0..opts.steps {
                let time = schedule.narrow(0, step, 1);
                let estimate = if let Some((encoded, mask, counts, valid)) = &guidance {
                    let prediction = self.denoise(
                        &latent.expand([2, -1, -1], true),
                        valid,
                        &time.expand([2], true),
                        counts,
                        encoded,
                        mask,
                    );
                    let parts = prediction.chunk(2, 0);
                    &parts[1] + (&parts[0] - &parts[1]) * opts.guidance
                } else {
                    self.denoise(&latent, &valid, &time, count, &graph.encoded, &graph.valid)
                };
                let epsilon =
                    (latent - signal.get(step) * &estimate) / noise.get(step).clamp_min(1e-5);
                latent = signal.get(step + 1) * estimate + noise.get(step + 1) * epsilon;
            }
            let (mean, std) = stats;
            let result = vae
                .decode(
                    &(latent * std.to_device(device) + mean.to_device(device)),
                    &valid,
                )
                .get(0)
                .narrow(0, 0, point_count);
            Tensor::cat(
                &[result.narrow(1, 0, 2), result.narrow(1, 2, 1).sigmoid()],
                1,
            )
        })
    }
}

/// Resample a contiguous, prefix-masked content sequence to the valid ink
/// length. This uses per-example lengths, so padding and batch composition do
/// not affect alignment. A one-token CFG null condition broadcasts naturally.
fn align_content(graph: &Tensor, graph_mask: &Tensor, valid: &Tensor) -> Tensor {
    let size = graph.size();
    let length = valid.size()[1];
    let source = graph_mask
        .sum_dim_intlist([1].as_slice(), true, Kind::Float)
        .clamp_min(1.);
    let target = valid
        .sum_dim_intlist([1].as_slice(), true, Kind::Float)
        .clamp_min(1.);
    let positions = Tensor::arange(length, (Kind::Float, graph.device())).unsqueeze(0);
    let index = ((positions + 0.5) * &source / target - 0.5)
        .clamp_min(0.)
        .minimum(&(&source - 1.));
    let left = index.floor().to_kind(Kind::Int64);
    let right = (&left + 1).clamp_max(size[1] - 1);
    let fraction = (index - left.to_kind(Kind::Float)).unsqueeze(-1);
    let gather = |idx: &Tensor| {
        graph.gather(
            1,
            &idx.unsqueeze(-1).expand([-1, -1, size[2]], true),
            false,
        )
    };
    let fraction = fraction.to_kind(graph.kind());
    let low = gather(&left);
    let high = gather(&right);
    let aligned = &low + (high - &low) * fraction;
    mask_values(&aligned, valid)
}

fn noise_schedule(time: &Tensor) -> (Tensor, Tensor) {
    let angle = time.unsqueeze(1).unsqueeze(1) * std::f64::consts::FRAC_PI_2;
    (angle.cos().clamp_min(0.), angle.sin())
}

#[cfg(test)]
mod dit_tests {
    use super::*;
    use tch::Device;

    #[test]
    fn content_alignment_respects_padding_and_null_condition() {
        let graph = Tensor::from_slice(&[1_f32, 3., 99., 7., 99., 99.]).view([2, 3, 1]);
        let graph_mask = Tensor::from_slice(&[1_i64, 1, 0, 1, 0, 0])
            .view([2, 3])
            .to_kind(Kind::Bool);
        let valid = Tensor::from_slice(&[1_i64, 1, 1, 1, 1, 1, 0, 0])
            .view([2, 4])
            .to_kind(Kind::Bool);
        let aligned = align_content(&graph, &graph_mask, &valid);
        let actual = Vec::<f32>::try_from(&aligned.to_device(Device::Cpu).flatten(0, -1)).unwrap();
        assert_eq!(actual, vec![1., 1.5, 2.5, 3., 7., 7., 0., 0.]);
    }

    #[test]
    fn cached_positions_and_noise_match_direct_calculation() {
        let device = Device::Cpu;
        let ids = Tensor::from_slice(&[1_i64, 17, 500, 1000]);
        let time = ids.to_kind(Kind::Float) / 1000.;
        let (signal, noise) = noise_schedule(&time);
        let (cached_signal, cached_noise) = training_noise_schedule(&ids, 1000);
        assert!(cached_signal.allclose(&signal, 1e-6, 1e-6, false));
        assert!(cached_noise.allclose(&noise, 1e-6, 1e-6, false));
        let _ = sequence_positions(64, 32, device);
        let cached = sequence_positions(13, 32, device);
        let direct = positions(&Tensor::arange(13, (Kind::Float, device)), 32);
        assert!(cached.allclose(&direct, 1e-6, 1e-6, false));
    }

    #[test]
    fn dit_block_padding_does_not_change_valid_tokens() {
        let vs = nn::VarStore::new(Device::Cpu);
        let mut block = DitBlock::new(vs.root(), 16, 2);
        // Enable residual branches, whose gates start at zero.
        tch::no_grad(|| {
            let _ = block.modulation.bs.as_mut().unwrap().fill_(0.25);
        });
        let options = (Kind::Float, Device::Cpu);
        let input = Tensor::randn([1, 4, 16], options);
        let graph = Tensor::randn([1, 4, 16], options);
        let condition = Tensor::zeros([1, 16], options);
        let valid = Tensor::from_slice(&[true, true, false, false]).view([1, 4]);
        let rotary = RotaryPositions::new(4, 8, &input);
        let run = |x: &Tensor| block.forward(x, &valid, &graph, &valid, &condition, Some(&rotary));
        let hidden = run(&mask_values(&input, &valid));
        let masked = run(&mask_values(&hidden, &valid));
        let deferred = run(&hidden);
        assert!(deferred.narrow(1, 0, 2).allclose(&masked.narrow(1, 0, 2), 1e-6, 1e-6, false));
    }

    #[test]
    fn rotary_attention_uses_relative_positions() {
        let q = Tensor::from_slice(&[1_f32, 2., 3., 4.]);
        let k = Tensor::from_slice(&[4_f32, 3., 2., 1.]);
        let rotary = RotaryPositions::new(5, 4, &q);
        let q = rotary.rotate(&q);
        let k = rotary.rotate(&k);
        let score = |i, j| q.get(i).dot(&k.get(j)).double_value(&[]);

        assert!((score(0, 0) - 20.).abs() < 1e-5);
        assert!((score(0, 1) - score(2, 3)).abs() < 1e-5);
        assert!((score(0, 1) - score(0, 3)).abs() > 1e-2);
    }
}
