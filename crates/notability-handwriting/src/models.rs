use std::{collections::{BTreeMap, HashMap}, path::{Path, PathBuf}, sync::Mutex};

use anyhow::{Context, Result, bail, ensure};
use notability_library::{relative, resolve};
use serde::Deserialize;

use crate::{
    ENGLISH_STEPS, MATH_STEPS, Math, Sample,
    ink::Stroke,
    reference_lines, select_device,
    worksheet::{self, Update},
    writer::{Reference as EncodedReference, Writer},
};

#[derive(Deserialize)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum Style {
    Scrawler {
        #[serde(rename = "executable")]
        _legacy_executable: Option<PathBuf>,
        weights: PathBuf,
        #[serde(default = "platform_device")]
        device: String,
        references: Vec<Reference>,
        steps: Option<usize>,
        attempts: Option<usize>,
    },
    Diffmath {
        #[serde(rename = "executable")]
        _legacy_executable: Option<PathBuf>,
        checkpoint: PathBuf,
        #[serde(default = "platform_device")]
        device: String,
        steps: Option<u32>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reference {
    pub path: PathBuf,
    #[serde(default)]
    pub strokes: bool,
    pub text: Option<String>,
}

fn platform_device() -> String {
    crate::default_device().into()
}

enum Engine {
    English(Box<Writer>, EncodedReference, usize, usize),
    Math(Box<Math>, u32),
}

pub struct Models {
    root: PathBuf,
    references_root: PathBuf,
    styles: BTreeMap<String, Style>,
    engines: Mutex<HashMap<String, Engine>>,
}

impl Engine {
    fn load(root: &Path, references_root: &Path, style: &Style) -> Result<Self> {
        match style {
            Style::Scrawler {
                weights,
                device,
                references,
                steps,
                attempts,
                ..
            } => {
                let weights = root.join(weights);
                ensure!(
                    weights.is_dir() && weights.canonicalize()? == weights,
                    "Scrawler weights folder is unavailable inside ml"
                );
                let photos = references.iter().any(|reference| !reference.strokes);
                for filename in [
                    "planner",
                    "recognizer",
                    "restorer",
                    "style",
                    "tracer",
                    "writer",
                ] {
                    if photos || !matches!(filename, "restorer" | "tracer") {
                        resolve(
                            &weights,
                            Path::new(&format!("{filename}.safetensors")),
                        ).with_context(|| format!("missing Scrawler component {filename}.safetensors"))?;
                    }
                }
                resolve(&weights, Path::new("vocab.json")).context("missing Scrawler vocab.json")?;
                let samples = references
                    .iter()
                    .map(|reference| {
                        let relative = reference.path.strip_prefix("styles").unwrap_or(&reference.path);
                        let path = resolve(references_root, relative)?;
                        let sample = if reference.strokes {
                            Sample::Strokes(path)
                        } else {
                            Sample::Photo(path)
                        };
                        Ok((sample, reference.text.clone()))
                    })
                    .collect::<Result<_>>()?;
                let device = select_device(device)?;
                let references = crate::profile::measure("english.reference.read", || reference_lines(samples, &weights, &device, 0))?;
                let writer = crate::profile::measure("english.weights.load", || Writer::load(&weights, &device))?;
                let reference = crate::profile::measure("english.reference.encode", || writer.reference(&references))?;
                Ok(Self::English(
                    Box::new(writer),
                    reference,
                    steps.unwrap_or(ENGLISH_STEPS),
                    attempts.unwrap_or(1),
                ))
            }
            Style::Diffmath {
                checkpoint,
                device,
                steps,
                ..
            } => {
                let checkpoint = resolve(root, checkpoint)
                    .with_context(|| format!("missing DiffMath checkpoint {}", checkpoint.display()))?;
                let runner = Math::load(&checkpoint, &select_device(device)?)?;
                Ok(Self::Math(Box::new(runner), steps.unwrap_or(MATH_STEPS)))
            }
        }
    }
}

impl Models {
    pub fn new(root: PathBuf, references_root: PathBuf, styles: BTreeMap<String, Style>) -> Result<Self> {
        for style in styles.values() {
            match style {
                Style::Scrawler {
                    weights,
                    references,
                    steps,
                    attempts,
                    ..
                } => {
                    ensure!(
                        steps.is_none_or(|n| (2..=100).contains(&n)),
                        "English steps must be between 2 and 100"
                    );
                    ensure!(
                        attempts.is_none_or(|n| (1..=16).contains(&n)),
                        "English attempts must be between 1 and 16"
                    );
                    relative(weights)?;
                    for reference in references {
                        relative(&reference.path)?;
                    }
                    ensure!(
                        (1..=16).contains(&references.len()),
                        "Provide 1 to 16 style references"
                    );
                }
                Style::Diffmath {
                    checkpoint, steps, ..
                } => {
                    ensure!(
                        steps.is_none_or(|n| (1..=1024).contains(&n)),
                        "Math steps must be between 1 and 1024"
                    );
                    relative(checkpoint)?;
                }
            }
        }
        Ok(Self { root, references_root, styles, engines: Mutex::default() })
    }

    fn segment(&self, text: &str, math: bool, name: &str, seed: u64) -> Result<Vec<Stroke>> {
        let style = self
            .styles
            .get(name)
            .with_context(|| format!("Unknown handwriting style {name:?}"))?;
        ensure!(
            math == matches!(style, Style::Diffmath { .. }),
            "Handwriting style {name:?} does not handle this kind of content"
        );
        let waiting = crate::profile::Span::new("engine.lock.wait");
        let mut engines = self
            .engines
            .lock()
            .map_err(|_| anyhow::anyhow!("Handwriting runner failed"))?;
        drop(waiting);
        if !engines.contains_key(name) {
            let _profile = crate::profile::Span::new(if math { "math.engine.load" } else { "english.engine.load" });
            let engine = Engine::load(&self.root, &self.references_root, style)
                .map_err(|error| anyhow::anyhow!("Load handwriting style {name:?}: {error:#}"))?;
            engines.insert(name.to_owned(), engine);
        }
        match &engines[name] {
            Engine::English(writer, reference, steps, attempts) => crate::profile::measure("english.segment.total", || {
                Ok(writer.generate(text, reference, seed, *steps, *attempts)?.strokes)
            }),
            Engine::Math(runner, steps) => crate::math_scale::in_em(text, runner.strokes(text, *steps, seed)?),
        }
    }

    /// Exercise the normal generation path with synthetic ink, then keep the
    /// engine and its compiled kernels in the same process for real requests.
    pub fn warm_default(&self, math: bool) -> Result<bool> {
        let (name, sample) = if math {
            ("math", "x=2x+4")
        } else {
            ("english", "The graph crosses the axis.")
        };
        if !self.styles.contains_key(name) { return Ok(false); }
        self.segment(sample, math, name, 42)?;
        Ok(true)
    }

    fn mixed_segment(
        &self,
        text: &str,
        math: bool,
        style: Option<&str>,
        math_style: Option<&str>,
        seed: u64,
    ) -> Result<Vec<Stroke>> {
        let name = if math {
            math_style.unwrap_or("math")
        } else {
            style.unwrap_or("english")
        };
        self.segment( text, math, name, seed)
    }

    pub fn generate(
        &self,
        text: &str,
        math: bool,
        style: Option<&str>,
        seeds: notability_note::handwriting_seed::Seeds,
    ) -> Result<Vec<Stroke>> {
        if math {
            return self.generate_ink( text, true, None, style, seeds);
        }
        // A handwriting object has one style field. Its model type determines which
        // part of mixed input it applies to.
        let math_style = style
            .is_some_and(|name| matches!(self.styles.get(name), Some(Style::Diffmath { .. })));
        let (english, math) = if math_style {
            (None, style)
        } else {
            (style, None)
        };
        self.generate_ink( text, false, english, math, seeds)
    }

    pub fn generate_ink(
        &self,
        text: &str,
        raw_math: bool,
        style: Option<&str>,
        math_style: Option<&str>,
        seeds: notability_note::handwriting_seed::Seeds,
    ) -> Result<Vec<Stroke>> {
        ensure!(
            !text.trim().is_empty() && text.chars().count() <= 512,
            "Provide 1 to 512 characters"
        );
        if raw_math {
            let mut strokes = self.mixed_segment( text, true, style, math_style, seeds.item(0))?;
            let scale = crate::math_scale::MATH_EM_POINTS / crate::math_scale::ENGLISH_LINE_POINTS;
            for [x, y] in strokes.iter_mut().flatten() {
                *x *= scale;
                *y *= scale;
            }
            return Ok(strokes);
        }
        let parts = worksheet::parse(text)?;
        worksheet::flow(&parts, |text, math, i| {
            self.mixed_segment(
                text,
                math,
                style,
                math_style,
                seeds.item(i - 1),
            )
        })
    }

    pub fn worksheet(
        &self,
        output: &Path,
        title: &str,
        text: &str,
        style: Option<&str>,
        math_style: Option<&str>,
        seed: u64,
    ) -> Result<()> {
        self.worksheet_with_progress(output, title, text, style, math_style, seed, |_| {})
    }

    pub fn worksheet_with_progress(
        &self,
        output: &Path,
        title: &str,
        text: &str,
        style: Option<&str>,
        math_style: Option<&str>,
        seed: u64,
        update: impl Fn(Update),
    ) -> Result<()> {
        ensure!(
            text.chars().count() <= 4096,
            "Worksheet text exceeds 4096 characters"
        );
        ensure!(
            !title.trim().is_empty() && title.chars().count() <= 160,
            "Provide a title of 1 to 160 characters"
        );
        let parts = worksheet::parse(text)?;
        let seeds = notability_note::handwriting_seed::Seeds::new(seed);
        if worksheet::unit_count(&parts) > 128 {
            bail!("Worksheet exceeds 128 handwriting segments");
        }
        worksheet::write(output, title, &parts, |text, math, i| {
            let strokes = self.mixed_segment(text, math, style, math_style, seeds.item(i - 1))?;
            update(Update::Rendered);
            Ok(strokes)
        }, &update)
    }
}
