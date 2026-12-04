use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::{fmt::Write, fs, path::Path};

pub type Point = [f32; 2];
pub type Stroke = Vec<Point>;
pub type PenLine = Vec<[f32; 3]>;

#[derive(Deserialize, Serialize)]
pub struct Line {
    pub text: String,
    pub strokes: Vec<Stroke>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub character_error_rate: Option<f32>,
}

pub fn deltas(strokes: &[Stroke], normalize: bool) -> Result<PenLine> {
    let [left, top, _, bottom] = bounds(strokes)?;
    let height = bottom - top;
    ensure!(height > 0.0, "reference needs vertical variation");
    let mut result = Vec::new();
    let mut prev = [0.0; 2];
    for stroke in strokes.iter().filter(|stroke| !stroke.is_empty()) {
        let mut points = stroke.clone();
        if normalize {
            for p in &mut points {
                *p = [(p[0] - left) / height, (p[1] - top) / height];
            }
            points = resample(&points);
        }
        let last = points.len() - 1;
        for (i, p) in points.into_iter().enumerate() {
            let delta = if result.is_empty() {
                [0.0; 2]
            } else {
                [p[0] - prev[0], p[1] - prev[1]]
            };
            result.push([delta[0], delta[1], (i == last) as u8 as f32]);
            prev = p;
        }
    }
    Ok(result)
}

fn resample(points: &[Point]) -> Stroke {
    let mut result = vec![points[0]];
    let mut next = 0.05;
    let mut traveled = 0.0;
    for pair in points.windows(2) {
        let [a, b] = [pair[0], pair[1]];
        let length = (b[0] - a[0]).hypot(b[1] - a[1]);
        while length > 0.0 && next < traveled + length {
            let t = (next - traveled) / length;
            result.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            next += 0.05;
        }
        traveled += length;
    }
    let last = *points.last().unwrap();
    if result.last() != Some(&last) {
        result.push(last);
    }
    result
}

pub fn absolute(line: &[[f32; 3]]) -> Vec<Stroke> {
    let mut strokes = Vec::new();
    let mut stroke = Vec::new();
    let [mut x, mut y] = [0.0, 0.0];
    for &[dx, dy, lift] in line {
        x += dx;
        y += dy;
        stroke.push([x, y]);
        if lift > 0.5 {
            strokes.push(std::mem::take(&mut stroke));
        }
    }
    if !stroke.is_empty() {
        strokes.push(stroke);
    }
    strokes
}

pub fn bounds(strokes: &[Stroke]) -> Result<[f32; 4]> {
    let mut box_ = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &[x, y] in strokes.iter().flatten() {
        ensure!(x.is_finite() && y.is_finite(), "non-finite pen coordinate");
        box_ = [
            box_[0].min(x),
            box_[1].min(y),
            box_[2].max(x),
            box_[3].max(y),
        ];
    }
    ensure!(box_[0].is_finite(), "no pen strokes");
    Ok(box_)
}

pub fn write(output: &Path, lines: &[Line]) -> Result<()> {
    let mut drawing = String::new();
    let mut top = 0.4;
    let mut width: f32 = 1.0;
    for line in lines {
        let [l, t, r, b] = bounds(&line.strokes)?;
        for stroke in &line.strokes {
            let mut path = String::new();
            for (i, &[x, y]) in stroke.iter().enumerate() {
                let command = if i == 0 { 'M' } else { 'L' };
                write!(path, "{command}{:.4} {:.4} ", x - l + 0.4, y - t + top)?;
            }
            if let [[x, y]] = stroke.as_slice() {
                write!(path, "L{:.4} {:.4}", x - l + 0.4, y - t + top)?;
            }
            writeln!(drawing, "<path d=\"{path}\"/>")?;
        }
        top += b - t + 0.55;
        width = width.max(r - l + 0.8);
    }
    let svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {top}\" width=\"{}\" height=\"{}\">\n<g fill=\"none\" stroke=\"#141414\" stroke-width=\"0.025\" stroke-linecap=\"round\" stroke-linejoin=\"round\">\n{drawing}</g>\n</svg>\n",
        (width * 90.0).ceil(),
        (top * 90.0).ceil(),
    );
    fs::create_dir_all(output)?;
    fs::write(
        output.join("strokes.json"),
        serde_json::to_vec_pretty(lines)?,
    )?;
    fs::write(output.join("line.svg"), svg)?;
    Ok(())
}
