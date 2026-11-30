use crate::{archive::Stroke, view};
use anyhow::{Context, Result, ensure};
use ink_corpus::{Sample, Stroke as InkStroke};
use ink_layout::{Drawing, Glyph};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufRead, BufReader, BufWriter, Write},
    path::Path,
};

type Point = [f32; 2];
const HIDDEN: usize = 12;
const INPUTS: usize = 4;
const SCHEMA: &str = "constrained-cubic-v1";

#[derive(Deserialize)]
struct Inventory {
    entries: Vec<Source>,
    labeled_source_splits: BTreeMap<String, String>,
}
#[derive(Deserialize)]
struct Source {
    status: String,
    sha256: Option<String>,
    sampling_manifest: Option<bool>,
}
#[derive(Deserialize)]
struct Extracted {
    layers: Vec<Layer>,
    pages: Vec<view::Page>,
    root_spatial_index: Option<usize>,
    prompt_manifest: Option<Value>,
}
#[derive(Deserialize)]
struct Layer {
    object: usize,
    strokes: Vec<Stroke>,
}

fn read<T: DeserializeOwned>(path: &Path) -> Result<T> {
    serde_json::from_reader(BufReader::new(File::open(path)?))
        .with_context(|| format!("read {}", path.display()))
}

fn lines<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    BufReader::new(File::open(path)?)
        .lines()
        .enumerate()
        .map(|(i, line)| {
            serde_json::from_str(&line?)
                .with_context(|| format!("{} line {}", path.display(), i + 1))
        })
        .collect()
}

fn source_path(corpus: &Path, sha: &str) -> std::path::PathBuf {
    corpus.join("sources").join(format!("{sha}.json"))
}

fn load_inventory(corpus: &Path) -> Result<Inventory> {
    let inventory: Inventory = read(&corpus.join("manifest.json"))?;
    ensure!(
        inventory
            .entries
            .iter()
            .all(|e| matches!(e.status.as_str(), "parsed" | "duplicate")),
        "corpus has unresolved archives"
    );
    Ok(inventory)
}

#[derive(Serialize, Deserialize)]
struct Candidate {
    id: String,
    source: String,
    page: usize,
    prompt: String,
    strokes: Vec<Stroke>,
    boundary_strokes: Vec<String>,
}

fn stroke_id(stroke: &Stroke) -> String {
    format!("{}:{}", stroke.layer, stroke.index)
}

fn prompt_rect(prompt: &Value, width: f32) -> Option<[f32; 4]> {
    let scale = width / 612.0;
    let [x, y, a, b]: [f32; 4] =
        serde_json::from_value(prompt.get("cell").or_else(|| prompt.get("rect"))?.clone()).ok()?;
    let [right, bottom] = if prompt.get("cell").is_some() {
        [a, b]
    } else {
        [x + a, y + b]
    };
    (right > x && bottom > y).then_some([x * scale, y * scale, right * scale, bottom * scale])
}

fn bbox(points: &[Point]) -> Option<[f32; 4]> {
    let mut b = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for p in points {
        for i in 0..2 {
            b[i] = b[i].min(p[i]);
            b[i + 2] = b[i + 2].max(p[i]);
        }
    }
    (!points.is_empty()).then_some(b)
}

pub fn review(corpus: &Path, out: &Path) -> Result<Value> {
    let inventory = load_inventory(corpus)?;
    fs::create_dir(out)
        .with_context(|| format!("create new review directory {}", out.display()))?;
    let mut records = BufWriter::new(File::create(out.join("candidates.jsonl"))?);
    let mut html = BufWriter::new(File::create(out.join("index.html"))?);
    writeln!(
        html,
        r#"<!doctype html><html lang="en"><meta charset="utf-8"><title>Handwriting candidates</title><style>body{{font:16px system-ui;margin:1em}}section{{display:flex;flex-wrap:wrap;gap:10px}}article{{border:1px solid #ddd;padding:8px;max-width:540px}}svg{{display:block;max-width:100%;min-height:40px}}code{{font-size:.8rem}}small{{display:block}}</style><h1>Handwriting candidates</h1><section>"#
    )?;
    let mut totals = BTreeMap::new();
    for sha in inventory
        .entries
        .iter()
        .filter(|s| s.status == "parsed" && s.sampling_manifest == Some(true))
        .filter_map(|e| e.sha256.as_deref())
    {
        let data: Extracted = read(&source_path(corpus, sha))?;
        let Some(layer) = data
            .layers
            .into_iter()
            .find(|l| Some(l.object) == data.root_spatial_index)
        else {
            continue;
        };
        let Some(prompts) = data
            .prompt_manifest
            .as_ref()
            .and_then(|m| m["prompts"].as_array())
        else {
            continue;
        };
        let ink = layer
            .strokes
            .iter()
            .filter_map(|s| Some((s, bbox(&s.points)?)))
            .collect::<Vec<_>>();
        for (index, prompt) in prompts.iter().enumerate() {
            let Some(page_index) = prompt["page"]
                .as_u64()
                .and_then(|p| p.checked_sub(1))
                .and_then(|p| usize::try_from(p).ok())
            else {
                continue;
            };
            let Some(page) = data.pages.get(page_index) else {
                continue;
            };
            let Some([x, y, right, bottom]) = prompt_rect(prompt, page.width) else {
                continue;
            };
            let y = y + page.top;
            let bottom = bottom + page.top;
            let Some(label) = prompt
                .get("expected")
                .or_else(|| prompt.get("label"))
                .and_then(Value::as_str)
            else {
                continue;
            };
            let mut candidate = Candidate {
                id: format!("{}-{}", &sha[..12], index + 1),
                source: sha.into(),
                page: page_index + 1,
                prompt: label.into(),
                strokes: Vec::new(),
                boundary_strokes: Vec::new(),
            };
            let mut svg = String::new();
            for (stroke, [x1, y1, x2, y2]) in ink.iter().copied() {
                if x1 > right || x2 < x || y1 > bottom || y2 < y {
                    continue;
                }
                if x1 >= x && x2 <= right && y1 >= y && y2 <= bottom {
                    candidate.strokes.push(stroke.clone());
                } else {
                    candidate.boundary_strokes.push(stroke_id(stroke));
                }
                svg.push_str(&view::stroke_svg(stroke));
            }
            if candidate.strokes.is_empty() {
                *totals.entry("empty").or_insert(0) += 1;
                continue;
            }
            let w = right - x;
            let h = bottom - y;
            let identities = candidate
                .strokes
                .iter()
                .map(stroke_id)
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                html,
                r#"<article><b>{}</b><small>Page {} · <code>{}</code></small><svg width="{w}" height="{h}" viewBox="{x} {y} {w} {h}">{svg}</svg><small>Inside in native order · {}</small><small>Crosses boundary · {}</small></article>"#,
                view::xml(label),
                page_index + 1,
                candidate.id,
                identities,
                candidate.boundary_strokes.join(", ")
            )?;
            serde_json::to_writer(&mut records, &candidate)?;
            writeln!(records)?;
            *totals.entry("with_ink").or_insert(0) += 1;
            if !candidate.boundary_strokes.is_empty() {
                *totals.entry("boundary_ink").or_insert(0) += 1;
            }
        }
    }
    writeln!(html, "</section></html>")?;
    records.flush()?;
    html.flush()?;
    Ok(json!({"review":out.join("index.html"),"candidates":totals}))
}

#[derive(Deserialize)]
struct Review {
    id: String,
    reviewer: String,
    label: String,
    stroke_ids: Vec<String>,
    personal_authorship: bool,
}

struct Verified {
    anchors: BTreeMap<String, Vec<Vec<Stroke>>>,
    reviewed_cells: usize,
}

fn verified(
    candidates: &Path,
    reviews: &[std::path::PathBuf],
    excluded_sources: &BTreeSet<String>,
    held_out: &BTreeSet<String>,
) -> Result<Verified> {
    let mut decisions = BTreeMap::<String, Vec<Review>>::new();
    for path in reviews {
        for review in lines::<Review>(path)? {
            ensure!(
                !review.reviewer.trim().is_empty(),
                "reviewer identity is empty"
            );
            decisions.entry(review.id.clone()).or_default().push(review);
        }
    }
    let mut anchors: BTreeMap<String, Vec<Vec<Stroke>>> = BTreeMap::new();
    let mut observed = BTreeSet::new();
    let mut selected_ink = BTreeSet::new();
    let mut reviewed_cells = 0;
    for candidate in lines::<Candidate>(candidates)? {
        let Some(votes) = decisions.remove(&candidate.id) else {
            continue;
        };
        ensure!(
            observed.insert(candidate.id.clone()),
            "duplicate candidate {}",
            candidate.id
        );
        let first = &votes[0];
        if votes
            .iter()
            .map(|v| v.reviewer.trim().to_lowercase())
            .collect::<BTreeSet<_>>()
            .len()
            < 2
            || first.label.trim().is_empty()
            || !votes.iter().all(|v| {
                v.personal_authorship && v.label == first.label && v.stroke_ids == first.stroke_ids
            })
        {
            continue;
        }
        let selected = first.stroke_ids.iter().collect::<BTreeSet<_>>();
        let strokes = candidate
            .strokes
            .into_iter()
            .filter(|s| selected.contains(&stroke_id(s)))
            .collect::<Vec<_>>();
        ensure!(
            !strokes.is_empty()
                && strokes
                    .iter()
                    .map(stroke_id)
                    .eq(first.stroke_ids.iter().cloned()),
            "{} stroke subset is absent, duplicated, or out of native order",
            candidate.id
        );
        reviewed_cells += 1;
        if excluded_sources.contains(&candidate.source)
            || strokes
                .iter()
                .any(|s| s.uuid.as_ref().is_some_and(|u| held_out.contains(u)))
            || !atomic(&first.label)
        {
            continue;
        }
        for s in &strokes {
            ensure!(
                selected_ink.insert((candidate.source.clone(), s.layer, s.index)),
                "reviewed glyph {} shares a stroke with another accepted glyph",
                candidate.id
            );
        }
        anchors
            .entry(first.label.clone())
            .or_default()
            .push(strokes);
    }
    ensure!(
        decisions.is_empty(),
        "review refers to unknown candidate {}",
        decisions.keys().next().map_or("", String::as_str)
    );
    Ok(Verified {
        anchors,
        reviewed_cells,
    })
}

fn atomic(label: &str) -> bool {
    ink_corpus::glyph_label(label)
        || (label.chars().count() == 1 && !label.chars().any(char::is_whitespace))
}

fn uuid_compact(value: &str) -> String {
    value.replace('-', "").to_ascii_lowercase()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16_777_216.0
    }
    fn centered(&mut self) -> f32 {
        self.unit() + self.unit() - 1.0
    }
}

#[derive(Serialize, Deserialize)]
struct Network {
    inner: [[f32; INPUTS]; HIDDEN],
    bias: [f32; HIDDEN],
    output: [f32; HIDDEN],
    output_bias: f32,
}
impl Network {
    fn zero() -> Self {
        Self {
            inner: [[0.0; INPUTS]; HIDDEN],
            bias: [0.0; HIDDEN],
            output: [0.0; HIDDEN],
            output_bias: 0.0,
        }
    }
    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        Self {
            inner: std::array::from_fn(|_| std::array::from_fn(|_| rng.centered() * 0.8)),
            bias: [0.0; HIDDEN],
            output: std::array::from_fn(|_| rng.centered() * 0.05),
            output_bias: 0.02,
        }
    }
    fn forward(&self, input: [f32; INPUTS]) -> ([f32; HIDDEN], f32) {
        let hidden = std::array::from_fn(|i| {
            (self.inner[i]
                .iter()
                .zip(input)
                .map(|(w, x)| w * x)
                .sum::<f32>()
                + self.bias[i])
                .tanh()
        });
        let output = hidden
            .iter()
            .zip(self.output)
            .map(|(h, w)| h * w)
            .sum::<f32>()
            + self.output_bias;
        (hidden, output)
    }
    fn batch(&mut self, examples: &[Example], rate: f32) {
        let mut grad = Self::zero();
        for ex in examples {
            let (hidden, predicted) = self.forward(ex.input);
            let error = (predicted - ex.target).clamp(-0.2, 0.2);
            grad.output_bias += error;
            for (i, h) in hidden.into_iter().enumerate() {
                grad.output[i] += error * h;
                let back = error * self.output[i] * (1.0 - h * h);
                grad.bias[i] += back;
                for (j, x) in ex.input.into_iter().enumerate() {
                    grad.inner[i][j] += back * x;
                }
            }
        }
        let scale = rate / examples.len() as f32;
        self.output_bias -= scale * grad.output_bias;
        for i in 0..HIDDEN {
            self.output[i] -= scale * grad.output[i];
            self.bias[i] -= scale * grad.bias[i];
            for j in 0..INPUTS {
                self.inner[i][j] -= scale * grad.inner[i][j];
            }
        }
    }
}

struct Example {
    input: [f32; INPUTS],
    target: f32,
}

fn segment([a, b, c, d]: [Point; 4], phase: f32) -> Option<Example> {
    let x = d[0] - a[0];
    let y = d[1] - a[1];
    let distance = x.hypot(y);
    if distance < 0.05 {
        return None;
    }
    let normal = |p: Point| ((p[1] - a[1]) * x - (p[0] - a[0]) * y) / (distance * distance);
    let deviations = [normal(b), normal(c)];
    // RMS displacement at t=1/4, 1/2, 3/4, relative to chord length.
    // Predict curvature scale from chord orientation, length, and pen phase.
    let energy = [0.25_f32, 0.5, 0.75]
        .into_iter()
        .map(|t| {
            let nt = 1.0 - t;
            (3.0 * nt * t * (nt * deviations[0] + t * deviations[1])).powi(2)
        })
        .sum::<f32>();
    let input = [
        x / distance,
        y / distance,
        (distance.ln() / 4.0).clamp(-1.0, 1.0),
        phase,
    ];
    let target = (energy / 3.0).sqrt().clamp(0.0, 0.35);
    (input.iter().all(|v| v.is_finite()) && target.is_finite()).then_some(Example { input, target })
}

fn examples(points: &[Point]) -> impl Iterator<Item = Example> + '_ {
    let count = points.len().saturating_sub(1) / 3;
    let stride = count.div_ceil(24).max(1);
    (0..count).step_by(stride).filter_map(move |i| {
        let points = points[3 * i..3 * i + 4].try_into().unwrap();
        segment(points, (2 * i) as f32 / count as f32 - 1.0)
    })
}

#[derive(Serialize, Deserialize)]
pub struct Model {
    schema: String,
    network: Network,
    anchors: BTreeMap<String, Vec<Vec<Stroke>>>,
}

pub fn train(
    corpus: &Path,
    candidates: Option<&Path>,
    reviews: &[std::path::PathBuf],
    out: &Path,
) -> Result<Value> {
    let inventory = load_inventory(corpus)?;
    let labeled = corpus.join("labeled.jsonl");
    let samples: Vec<Sample> = if labeled.exists() {
        ink_corpus::load(&labeled)?
    } else {
        vec![]
    };
    let held_out = samples
        .iter()
        .filter(|s| s.split != "train")
        .flat_map(|s| s.strokes.iter())
        .filter(|s| !s.uuid.is_empty())
        .map(|s| uuid_compact(&s.uuid))
        .collect::<BTreeSet<_>>();
    let held_out_sources = inventory
        .labeled_source_splits
        .iter()
        .filter(|(_, split)| *split != "train")
        .map(|(source, _)| source.clone())
        .collect::<BTreeSet<_>>();
    let mut all_examples = Vec::new();
    let mut held_out_examples = Vec::new();
    let mut native = 0;
    let mut held_out_native = 0;
    let mut duplicate_native = 0;
    let mut non_pen_native = 0;
    let mut visited_uuids = BTreeSet::new();
    let mut excluded_sources = held_out_sources.clone();
    for sha in inventory
        .entries
        .iter()
        .filter(|s| s.status == "parsed")
        .filter_map(|s| s.sha256.as_deref())
    {
        let data: Extracted = read(&source_path(corpus, sha))?;
        if data
            .layers
            .iter()
            .flat_map(|l| &l.strokes)
            .any(|s| s.uuid.as_ref().is_some_and(|u| held_out.contains(u)))
        {
            excluded_sources.insert(sha.into());
        }
        for stroke in data.layers.into_iter().flat_map(|l| l.strokes) {
            if excluded_sources.contains(sha) {
                held_out_native += 1;
                continue;
            }
            if !matches!(stroke.style, Some(3) | None) {
                non_pen_native += 1;
                continue;
            }
            if stroke
                .uuid
                .as_ref()
                .is_some_and(|id| !visited_uuids.insert(id.clone()))
            {
                duplicate_native += 1;
                continue;
            }
            native += 1;
            all_examples.extend(examples(&stroke.points));
        }
    }
    let mut supplied = 0;
    for sample in &samples {
        for stroke in &sample.strokes {
            if sample.split == "train" {
                if visited_uuids.insert(uuid_compact(&stroke.uuid)) || stroke.uuid.is_empty() {
                    supplied += 1;
                    all_examples.extend(examples(&stroke.points));
                }
            } else if sample.split == "validation" {
                held_out_examples.extend(examples(&stroke.points));
            }
        }
    }
    ensure!(!all_examples.is_empty(), "no eligible training geometry");
    let Verified {
        anchors,
        reviewed_cells,
    } = match candidates {
        Some(path) => verified(path, reviews, &excluded_sources, &held_out)?,
        None => Verified {
            anchors: BTreeMap::new(),
            reviewed_cells: 0,
        },
    };
    ensure!(
        !anchors.is_empty(),
        "no independently verified train glyphs; run review and supply matching --review records"
    );
    let digest_before;
    let mut net = Network::new(419);
    {
        digest_before = ink_corpus::hash(&serde_json::to_vec(&net)?);
    }
    let initial_validation = mean_error(&net, &held_out_examples);
    let mut rng = Rng(419);
    for epoch in 0..5 {
        for i in (1..all_examples.len()).rev() {
            let j = (rng.next() as usize) % (i + 1);
            all_examples.swap(i, j);
        }
        let rate = 0.03 / (1.0 + epoch as f32 * 0.35);
        for batch in all_examples.chunks(256) {
            net.batch(batch, rate);
        }
    }
    let digest_after = ink_corpus::hash(&serde_json::to_vec(&net)?);
    ensure!(
        digest_before != digest_after,
        "training produced no weight update"
    );
    let missing_ascii = (('a'..='z')
        .chain('A'..='Z')
        .chain('0'..='9')
        .chain(".,?!+-=()[]:;'".chars()))
    .map(|c| c.to_string())
    .filter(|c| !anchors.contains_key(c))
    .collect::<Vec<_>>();
    let report = json!({
        "schema":SCHEMA,"native_pen_strokes":native,"native_holdout_related":held_out_native,
        "native_non_pen":non_pen_native,"native_shared_uuid":duplicate_native,"supplied_train_strokes_used":supplied,
        "reviewed_cells":reviewed_cells,"glyph_coverage":anchors.iter().map(|(l,v)|(l,v.len())).collect::<BTreeMap<_,_>>(),
        "missing_ascii":missing_ascii,"training_examples":all_examples.len(),"validation_examples":held_out_examples.len(),
        "validation_geometry_mae_before":initial_validation,"validation_geometry_mae_after":mean_error(&net,&held_out_examples),
        "initial_weights_sha256":digest_before,"trained_weights_sha256":digest_after,
        "content_quality":"requires visual review","style_quality":"requires visual review"
    });
    fs::create_dir(out).with_context(|| format!("create new model directory {}", out.display()))?;
    let mut file = BufWriter::new(File::create(out.join("model.json"))?);
    serde_json::to_writer(
        &mut file,
        &Model {
            schema: SCHEMA.into(),
            network: net,
            anchors,
        },
    )?;
    file.flush()?;
    ink_corpus::save(&out.join("training.json"), &report)?;
    Ok(report)
}

fn mean_error(net: &Network, examples: &[Example]) -> Option<f32> {
    (!examples.is_empty()).then(|| {
        (examples
            .iter()
            .map(|e| (net.forward(e.input).1 - e.target).abs() as f64)
            .sum::<f64>()
            / examples.len() as f64) as f32
    })
}

impl Model {
    pub fn load(path: &Path) -> Result<Self> {
        let path = if path.is_dir() {
            path.join("model.json")
        } else {
            path.into()
        };
        let model: Self = read(&path)?;
        ensure!(
            model.schema == SCHEMA,
            "unsupported handwriting model schema {}",
            model.schema
        );
        Ok(model)
    }
    fn glyph(&self, label: &str, seed: u64) -> Result<Glyph> {
        let choices = self
            .anchors
            .get(label)
            .filter(|v| !v.is_empty())
            .with_context(|| format!("model lacks a verified glyph for {label:?}"))?;
        let mut rng = Rng(seed);
        let source = &choices[(rng.next() as usize) % choices.len()];
        let all_points = source
            .iter()
            .flat_map(|s| s.points.iter().copied())
            .collect::<Vec<_>>();
        let b = bbox(&all_points).context("empty glyph")?;
        let span = (b[2] - b[0]).max(b[3] - b[1]).max(0.2);
        let stretch = 1.0 + rng.centered() * 0.09;
        let shear = rng.centered() * 0.055;
        let normalize = |[x, y]: Point| {
            let v = (y - b[1]) / span;
            [(x - b[0]) / span * stretch + shear * v, v]
        };
        let strokes = source
            .iter()
            .map(|stroke| {
                let mut points = stroke
                    .points
                    .iter()
                    .copied()
                    .map(normalize)
                    .collect::<Vec<_>>();
                let mut state = rng.centered();
                let count = points.len().saturating_sub(1) / 3;
                for i in 0..count {
                    let original = stroke.points[3 * i..3 * i + 4].try_into().unwrap();
                    let Some(ex) = segment(original, (2 * i) as f32 / count as f32 - 1.0) else {
                        continue;
                    };
                    state = state * 0.65 + rng.centered() * 0.35;
                    let scale = self.network.forward(ex.input).1.clamp(0.007, 0.18) * state * 0.6;
                    let [a, d] = [points[3 * i], points[3 * i + 3]];
                    for j in [1, 2] {
                        points[3 * i + j][0] -= (d[1] - a[1]) * scale;
                        points[3 * i + j][1] += (d[0] - a[0]) * scale;
                    }
                }
                InkStroke {
                    points,
                    source_index: stroke.index,
                    uuid: stroke.uuid.clone().unwrap_or_default(),
                    width: ink_layout::PEN_WIDTH,
                }
            })
            .collect();
        Ok(Glyph {
            run_labels: vec![],
            condition_label: Some(label.into()),
            label: label.into(),
            mode: "reviewed-cubic-neural-variation".into(),
            model_id: SCHEMA.into(),
            decoder_sha256: String::new(),
            latent_seed: seed,
            strokes,
            transform: [1.0, 1.0, 0.0, 0.0],
        })
    }
    pub fn draw(&self, input: &str, math: bool, seed: u64) -> Result<Drawing> {
        ensure!(!input.trim().is_empty(), "handwriting input is empty");
        if math {
            return self.line(input.trim().trim_matches('$'), seed);
        }
        let mut all = Drawing {
            schema_version: 1,
            input: input.into(),
            seed,
            width: 0.0,
            height: 0.0,
            pen_width: Some(ink_layout::PEN_WIDTH),
            glyphs: vec![],
            procedures: vec![],
        };
        let mut rng = Rng(seed);
        let mut y = 0.0;
        for line in input.lines() {
            if !line.trim().is_empty() {
                let escaped = line
                    .chars()
                    .map(|c| {
                        if "%$#&_{}\\".contains(c) {
                            format!("\\{c}")
                        } else {
                            c.to_string()
                        }
                    })
                    .collect::<String>();
                let drawing = self.line(&format!("\\text{{{escaped}}}"), rng.next())?;
                all.width = all.width.max(drawing.width);
                let line_height = drawing.height.max(1.55);
                all.glyphs.extend(drawing.glyphs.into_iter().map(|mut g| {
                    g.transform[3] += y;
                    g
                }));
                all.height = y + drawing.height;
                y += line_height;
            } else {
                y += 1.55;
            }
        }
        Ok(all)
    }
    fn line(&self, input: &str, seed: u64) -> Result<Drawing> {
        let mut drawing = ink_layout::generate(input, seed, &mut |label, local_seed| {
            self.glyph(label, local_seed)
        })?;
        let mut rng = Rng(seed);
        let drift = rng.centered() * 0.035;
        for glyph in &mut drawing.glyphs {
            let [sx, sy, tx, ty] = &mut glyph.transform;
            *tx += rng.centered() * 0.035 * sx.abs();
            *ty += sy.abs() * (rng.centered() * 0.048 + drift * (*tx * 0.3).sin());
        }
        Ok(drawing)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn actual_updates_preserve_seeded_cubics() {
        let mut network = Network::new(1);
        let example = segment([[0., 0.], [1., 2.], [3., 2.], [4., 0.]], 0.0).unwrap();
        let before = network.forward(example.input).1;
        let target = example.target;
        for _ in 0..30 {
            network.batch(std::slice::from_ref(&example), 0.08);
        }
        assert!((network.forward(example.input).1 - target).abs() < (before - target).abs());
        let anchor = Stroke {
            layer: 0,
            index: 0,
            uuid: None,
            points: vec![[0., 0.], [1., 2.], [3., 2.], [4., 0.]],
            width: Some(1.),
            color: None,
            style: Some(3),
        };
        let model = Model {
            schema: SCHEMA.into(),
            network,
            anchors: BTreeMap::from([("x".into(), vec![vec![anchor]])]),
        };
        let sample =
            |seed| serde_json::to_vec(&model.draw(r"\frac{x^x}{x}", true, seed).unwrap()).unwrap();
        assert_eq!(sample(1), sample(1));
        assert_ne!(sample(1), sample(2));
        assert!(model.draw("z", false, 1).is_err());
    }
}
