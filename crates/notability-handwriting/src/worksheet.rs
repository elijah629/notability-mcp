use std::{fmt::Write as _, fs, path::Path};

use anyhow::{Context, Result, bail, ensure};
use serde_json::json;

use crate::{ink::{self, Stroke}, math_scale::{ENGLISH_LINE_POINTS, MATH_EM_POINTS}};

pub enum Part<'a> {
    Text(&'a str),
    Math(&'a str),
    Break,
    Space,
    DisplayBreak,
}

pub fn parse(input: &str) -> Result<Vec<Part<'_>>> {
    const DELIMITERS: [(&str, &str, bool); 4] = [
        ("$$", "$$", true),
        ("$", "$", false),
        ("\\[", "\\]", true),
        ("\\(", "\\)", false),
    ];
    let mut parts = Vec::new();
    let mut rest = input;
    while !rest.is_empty() {
        let next = DELIMITERS
            .iter()
            .filter_map(|&(open, close, display)| Some((rest.find(open)?, open, close, display)))
            .min_by_key(|&(index, _, _, _)| index);
        let Some((index, open, close, display)) = next else {
            prose(rest, &mut parts);
            break;
        };
        prose(&rest[..index], &mut parts);
        let body = &rest[index + open.len()..];
        let end = body
            .find(close)
            .with_context(|| format!("Unclosed math delimiter {open}"))?;
        let formula = body[..end].trim();
        ensure!(!formula.is_empty(), "An empty math expression was found");
        if display {
            parts.push(Part::DisplayBreak);
        }
        parts.push(Part::Math(formula));
        if display {
            parts.push(Part::DisplayBreak);
        }
        rest = &body[end + close.len()..];
    }
    Ok(parts)
}

fn prose<'a>(text: &'a str, parts: &mut Vec<Part<'a>>) {
    for (line_index, line) in text.split('\n').enumerate() {
        if line_index > 0 {
            parts.push(Part::Break);
        }
        let mut start = 0;
        let mut end = 0;
        for (position, word) in line.split_whitespace().scan(0, |offset, word| {
            let index = *offset
                + line[*offset..]
                    .find(word)
                    .expect("word comes from this line");
            *offset = index + word.len();
            Some((index, word))
        }) {
            if end == 0 && position > 0 {
                parts.push(Part::Space);
                start = position;
            }
            if end > start && position + word.len() - start > 46 {
                parts.push(Part::Text(&line[start..end]));
                parts.push(Part::Space);
                start = position;
            }
            end = position + word.len();
        }
        if end > start {
            parts.push(Part::Text(&line[start..end]));
        }
        if line.len() > end {
            parts.push(Part::Space);
        }
    }
}

const WIDTH: f32 = 610.0;
const HEIGHT: f32 = WIDTH * 792.0 / 612.0;
const MARGIN: f32 = 42.0;
const PEN: f32 = 0.92;

struct LineLayout {
    strokes: Vec<Stroke>,
    height: f32,
}

fn lines(
    parts: &[Part<'_>],
    available: f32,
    mut generate: impl FnMut(&str, bool, usize) -> Result<Vec<Stroke>>,
) -> Result<Vec<LineLayout>> {
    let mut lines = Vec::new();
    let mut row: Vec<(Vec<Stroke>, f32)> = Vec::new();
    let mut x = 0.0;
    let mut height = 0.0_f32;
    let mut index = 0;
    let flush = |lines: &mut Vec<LineLayout>, row: &mut Vec<(Vec<Stroke>, f32)>, height: f32| {
        let strokes = row
            .drain(..)
            .flat_map(|(mut strokes, segment_height)| {
                let offset = (height - segment_height) * 0.75;
                for [_, y] in strokes.iter_mut().flatten() {
                    *y += offset;
                }
                strokes
            })
            .collect();
        lines.push(LineLayout { strokes, height });
    };
    for part in parts {
        let (text, math) = match part {
            Part::Break | Part::DisplayBreak => {
                if !row.is_empty() || matches!(part, Part::Break) {
                    flush(&mut lines, &mut row, height);
                }
                x = 0.0;
                height = 0.0;
                continue;
            }
            Part::Space => {
                if x > 0.0 {
                    x += 4.5;
                }
                continue;
            }
            Part::Text(text) => (*text, false),
            Part::Math(text) => (*text, true),
        };
        index += 1;
        let strokes = if math {
            generate(text, true, index)?
        } else {
            // Convert runs of spaces and tabs to the writer's single space token.
            let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
            generate(&text, false, index)?
        };
        let [l, t, r, b] = ink::bounds(&strokes)?;
        let scale = if math {
            // Math already arrives in calibrated ems. Never re-fit each formula.
            MATH_EM_POINTS
        } else {
            (ENGLISH_LINE_POINTS / (b - t).max(0.0001)).min(available / (r - l).max(0.0001))
        };
        let width = (r - l) * scale;
        ensure!(!math || width <= available, "Equation is too wide at the shared scale; split it into an aligned display or use a smaller explicit object size");
        if x + width > available && !row.is_empty() {
            flush(&mut lines, &mut row, height);
            x = 0.0;
            height = 0.0;
        }
        let segment_height = (b - t) * scale;
        height = height.max(segment_height);
        let strokes = strokes
            .into_iter()
            .filter(|line| !line.is_empty())
            .map(|stroke| {
                stroke
                    .into_iter()
                    .map(|[px, py]| [x + (px - l) * scale, (py - t) * scale])
                    .collect()
            })
            .collect();
        row.push((strokes, segment_height));
        x += width;
    }
    if !row.is_empty() {
        flush(&mut lines, &mut row, height);
    }
    ensure!(index > 0, "Provide English text or LaTeX");
    Ok(lines)
}

/// Compose a handwriting object in units of its nominal English line height.
pub fn flow(
    parts: &[Part<'_>],
    generate: impl FnMut(&str, bool, usize) -> Result<Vec<Stroke>>,
) -> Result<Vec<Stroke>> {
    let mut y = 0.0;
    let mut combined = Vec::new();
    for LineLayout { strokes, height } in lines(parts, 480.0, generate)? {
        for mut stroke in strokes {
            for [x, py] in &mut stroke {
                *x /= ENGLISH_LINE_POINTS;
                *py = (*py + y) / ENGLISH_LINE_POINTS;
            }
            combined.push(stroke);
        }
        y += if height == 0.0 {
            10.0
        } else {
            height.max(15.0) + 10.0
        };
    }
    let [left, top, _, _] = ink::bounds(&combined)?;
    for [x, y] in combined.iter_mut().flatten() {
        *x -= left;
        *y -= top;
    }
    Ok(combined)
}

pub enum Update {
    Phase(&'static str),
    Rendered,
}

pub fn unit_count(parts: &[Part<'_>]) -> usize {
    parts.iter().filter(|part| matches!(part, Part::Text(_) | Part::Math(_))).count()
}

pub fn write(
    output: &Path,
    title: &str,
    parts: &[Part<'_>],
    generate: impl FnMut(&str, bool, usize) -> Result<Vec<Stroke>>,
    update: impl Fn(Update),
) -> Result<()> {
    let mut pages = vec![Vec::new()];
    let mut y = MARGIN;
    update(Update::Phase("handwriting"));
    let layout = crate::profile::measure("worksheet.ink_layout", || lines(parts, WIDTH - 2.0 * MARGIN, generate))?;
    let paginate = crate::profile::Span::new("worksheet.paginate");
    for LineLayout { strokes, height } in layout {
        if y + height > HEIGHT - MARGIN && !strokes.is_empty() {
            pages.push(Vec::new());
            y = MARGIN;
        }
        let page = pages.last_mut().expect("the worksheet has a page");
        for mut stroke in strokes {
            for [x, py] in &mut stroke {
                *x += MARGIN;
                *py += y;
            }
            page.push(stroke);
        }
        y += if height == 0.0 {
            10.0
        } else {
            height.max(15.0) + 10.0
        };
    }
    drop(paginate);
    update(Update::Phase("writing_note"));
    let native = crate::profile::Span::new("worksheet.native_export");
    let note_pages: Vec<_> = pages
        .iter()
        .map(|page| {
            let objects: Vec<_> = page
                .iter()
                .map(|points| json!({"type": "stroke", "points": points, "width": PEN}))
                .collect();
            json!({"objects": objects})
        })
        .collect();
    let spec = json!({"title": title, "paper": "letter", "pages": note_pages});
    let note = serde_json::from_value(spec)?;
    fs::create_dir_all(output)?;
    notability_note::make(
        &note,
        &output.join("worksheet.note"),
        |_| bail!("Unexpected worksheet asset"),
        |_, _, _, _| bail!("Expected rendered worksheet strokes"),
    )?;
    drop(native);
    update(Update::Phase("exporting_pdf"));
    crate::profile::measure("worksheet.pdf_export", || pdf(&output.join("worksheet.pdf"), &pages))?;
    Ok(())
}

fn pdf(path: &Path, pages: &[Vec<Stroke>]) -> Result<()> {
    let mut data = String::from("%PDF-1.4\n");
    let mut offsets = vec![0];
    let mut object = |body: &str| -> Result<()> {
        let id = offsets.len();
        offsets.push(data.len());
        writeln!(data, "{id} 0 obj\n{body}\nendobj")?;
        Ok(())
    };
    object("<< /Type /Catalog /Pages 2 0 R >>")?;
    let kids = (0..pages.len())
        .map(|i| format!("{} 0 R", 3 + i * 2))
        .collect::<Vec<_>>()
        .join(" ");
    object(&format!(
        "<< /Type /Pages /Count {} /Kids [{kids}] >>",
        pages.len()
    ))?;
    for (page, strokes) in pages.iter().enumerate() {
        let stream_id = 4 + page * 2;
        object(&format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << >> /Contents {stream_id} 0 R >>"
        ))?;
        let scale = 612.0 / WIDTH;
        let mut stream = format!("{scale} 0 0 -{scale} 0 792 cm\n{PEN} w 1 J 1 j\n");
        for stroke in strokes {
            let [[x, y], rest @ ..] = stroke.as_slice() else {
                continue;
            };
            writeln!(stream, "{x:.3} {y:.3} m")?;
            if rest.is_empty() {
                writeln!(stream, "{:.3} {y:.3} l", x + 0.01)?;
            }
            for [x, y] in rest {
                writeln!(stream, "{x:.3} {y:.3} l")?;
            }
            stream.push_str("S\n");
        }
        object(&format!(
            "<< /Length {} >>\nstream\n{stream}endstream",
            stream.len()
        ))?;
    }
    let xref = data.len();
    writeln!(data, "xref\n0 {}\n0000000000 65535 f ", offsets.len())?;
    for offset in offsets.iter().skip(1) {
        writeln!(data, "{offset:010} 00000 n ")?;
    }
    writeln!(
        data,
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF",
        offsets.len()
    )?;
    fs::write(path, data)?;
    Ok(())
}
