//! Export normalized pen trajectories as vector ink.

use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde::Serialize;

#[derive(Serialize)]
struct Ink<'a> {
    latex: &'a str,
    seed: u64,
    strokes: &'a [Vec<[f32; 2]>],
}

fn escaped_xml(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn open_output(path: &Path) -> Result<BufWriter<fs::File>> {
    if let Some(parent) = path.parent().filter(|path| !path.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    Ok(BufWriter::new(file))
}

pub struct Sample<'a> {
    pub svg: &'a Path,
    pub raw: Option<&'a Path>,
    pub threshold: f64,
    pub seed: u64,
    pub latex: &'a str,
    pub padding: f64,
    pub pen_width: f64,
}

pub fn save_sample(points: &[[f32; 3]], sample: Sample<'_>) -> Result<usize> {
    ensure!(!points.is_empty(), "the model produced no ink");
    let Sample {
        svg,
        raw,
        threshold,
        seed,
        latex,
        padding,
        pen_width,
    } = sample;
    ensure!(
        threshold > 0. && threshold < 1.,
        "pen threshold must be in (0, 1)"
    );
    ensure!(
        padding.is_finite() && padding > 0.,
        "padding must be positive and finite"
    );
    ensure!(
        pen_width.is_finite() && pen_width > 0.,
        "pen width must be positive and finite"
    );
    if let Some(raw) = raw {
        ensure!(svg != raw, "SVG and JSON must use different paths");
        ensure!(!raw.exists(), "output already exists: {}", raw.display());
    }

    let strokes = pen_strokes(points, threshold)?;
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for &[x, y, _] in points {
        min = [min[0].min(f64::from(x)), min[1].min(f64::from(y))];
        max = [max[0].max(f64::from(x)), max[1].max(f64::from(y))];
    }
    let [x, y] = [min[0] - padding, min[1] - padding];
    let [width, height] = [
        max[0] - min[0] + 2. * padding,
        max[1] - min[1] + 2. * padding,
    ];

    let directory = svg
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(directory)?;
    let temporary = tempfile::NamedTempFile::new_in(directory)
        .with_context(|| format!("stage SVG for {}", svg.display()))?;
    let mut output = BufWriter::new(temporary);
    writeln!(
        output,
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:.6} {y:.6} {width:.6} {height:.6}">"#
    )?;
    writeln!(output, "  <title>{}</title>", escaped_xml(latex))?;
    writeln!(
        output,
        r#"  <g stroke-width="{pen_width}" stroke-linecap="round" stroke-linejoin="round" fill="currentColor">"#
    )?;
    for stroke in &strokes {
        if let &[[x, y]] = stroke.as_slice() {
            writeln!(
                output,
                r#"    <circle cx="{x:.6}" cy="{y:.6}" r="{}"/>"#,
                pen_width / 2.
            )?;
        } else {
            write!(output, r#"    <polyline points=""#)?;
            for (index, [x, y]) in stroke.iter().enumerate() {
                if index != 0 {
                    write!(output, " ")?;
                }
                write!(output, "{x:.6},{y:.6}")?;
            }
            writeln!(output, r#"" fill="none" stroke="currentColor"/>"#)?;
        }
    }
    writeln!(output, "  </g>\n</svg>")?;
    output
        .into_inner()
        .with_context(|| format!("flush SVG for {}", svg.display()))?
        .persist(svg)
        .with_context(|| format!("publish SVG to {}", svg.display()))?;
    if let Some(raw) = raw {
        let mut json = open_output(raw)?;
        serde_json::to_writer(
            &mut json,
            &Ink {
                latex,
                seed,
                strokes: &strokes,
            },
        )?;
        writeln!(json)?;
        json.flush()?;
    }
    Ok(strokes.len())
}

pub(crate) fn pen_strokes(points: &[[f32; 3]], threshold: f64) -> Result<Vec<Vec<[f32; 2]>>> {
    ensure!(!points.is_empty(), "the model produced no ink");
    let mut strokes: Vec<Vec<[f32; 2]>> = vec![vec![]];
    for (index, &[x, y, pen]) in points.iter().enumerate() {
        ensure!(
            x.is_finite() && y.is_finite() && pen.is_finite(),
            "the model produced non-finite ink"
        );
        if index != 0 && f64::from(pen) >= threshold {
            strokes.push(Vec::new());
        }
        strokes
            .last_mut()
            .expect("the first stroke exists")
            .push([x, y]);
    }
    Ok(strokes)
}
