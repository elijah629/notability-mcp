//! DiffMath was trained with an independent bounding-box normalization for every
//! expression. Restore an em-based scale from the *formula's* proportions,
//! not a fixed height for every bounding box. Do not redraw individual glyphs.
use anyhow::{Result, ensure};
use ratex_layout::layout_box::{BoxContent, LayoutBox, VBoxChildKind};

use crate::ink::{self, Stroke};

// One font em in units of the shared nominal handwriting size. Retain the
// existing DiffMath scale, and calibrate Scrawler to those same glyph metrics.
const EM: f32 = 1.9;

pub(crate) struct Segment {
    pub strokes: Vec<Stroke>,
    // Baseline relative to the top of this segment's ink.
    pub baseline: f32,
}

fn body_height(layout: &LayoutBox) -> f64 {
    let tallest = |boxes: &[LayoutBox]| boxes.iter().map(body_height).fold(0.0, f64::max);
    match &layout.content {
        BoxContent::HBox(children) => tallest(children),
        BoxContent::VBox(children) => children.iter().filter_map(|child| match &child.kind {
            VBoxChildKind::Box(inner) => Some(body_height(inner)),
            VBoxChildKind::Kern(_) => None,
        }).fold(0.0, f64::max),
        BoxContent::SupSub { base, .. } | BoxContent::OpLimits { base, .. } |
        BoxContent::Accent { base, .. } => body_height(base),
        BoxContent::Fraction { numer, denom, numer_scale, denom_scale, .. } => {
            (body_height(numer) * numer_scale).max(body_height(denom) * denom_scale)
        }
        BoxContent::Radical { body, .. } | BoxContent::Framed { body, .. } |
        BoxContent::RaiseBox { body, .. } | BoxContent::Overline { body, .. } |
        BoxContent::Underline { body, .. } => body_height(body),
        BoxContent::Scaled { body, child_scale } => body_height(body) * child_scale,
        BoxContent::LeftRight { inner, .. } => body_height(inner),
        BoxContent::Array { cells, .. } => cells.iter().map(|row| tallest(row)).fold(0.0, f64::max),
        _ => (layout.height + layout.depth).max(0.0),
    }
}

fn metrics(latex: &str) -> Option<(f32, f32, f32)> {
    let nodes = ratex_parser::parse(latex).ok()?;
    let layout = ratex_layout::layout(&nodes, &ratex_layout::LayoutOptions::default());
    ratex_layout::validate_layout(&layout).ok()?;
    let width = layout.width as f32;
    let full = (layout.height + layout.depth).max(0.0);
    let body = body_height(&layout).clamp(0.0, full);
    let extra = full - body;
    // Printed TeX has more baseline clearance than the model's handwriting.
    // Discount a small allowance for that clearance, then retain most of the
    // added height of scripts, radical roofs, fractions and multi-row layouts.
    // This only selects the uniform size; it never moves strokes relative to one another.
    let height = (body + extra.min(0.12) * 0.25 + (extra - 0.12).max(0.0) * 0.72) as f32;
    (width.is_finite() && height.is_finite() && width >= 0.0 && height >= 0.0)
        .then_some((width, height, if full > 0.0 { (layout.height / full).clamp(0.0, 1.0) as f32 } else { 1.0 }))
}

fn raw_to_em(metrics: Option<(f32, f32, f32)>, strokes: &[Stroke], width: f32, height: f32) -> f32 {
    // Near-horizontal operators/single dots are too sensitive to pen jitter for
    // vertical fitting. Width is the stable dimension for a minus or equality.
    if let Some((tex_width, tex_height, _)) = metrics {
        if tex_height >= 0.2 && height >= 0.025 * width && height >= 1e-4 {
            return tex_height / height;
        }
        if tex_width > 0.02 && width >= 1e-4 {
            return tex_width / width;
        }
    }
    // Some ReLaST input has no font-layout equivalent. Use the median nontrivial
    // stroke height as a conservative estimate instead of shrinking long rows
    // or inflating punctuation into an entire line height.
    let span = width.max(height).max(1e-4);
    let mut heights: Vec<f32> = strokes.iter().filter_map(|stroke| {
        let [_, top, _, bottom] = ink::bounds(std::slice::from_ref(stroke)).ok()?;
        let h = bottom - top;
        (h >= 0.015 * span).then_some(h)
    }).collect();
    heights.sort_unstable_by(f32::total_cmp);
    if let Some(&typical) = heights.get(heights.len() / 2) {
        (0.5 / typical).min(24.0 / span)
    } else {
        0.65 / span
    }
}

fn normalize(mut strokes: Vec<Stroke>, [left, top, _, bottom]: [f32; 4], scale: f32, baseline: f32) -> Result<Segment> {
    ensure!(scale.is_finite() && scale > 0.0, "Invalid handwriting scale");
    strokes.retain(|stroke| !stroke.is_empty());
    for [x, y] in strokes.iter_mut().flatten() {
        *x = (*x - left) * scale;
        *y = (*y - top) * scale;
    }
    Ok(Segment { strokes, baseline: (bottom - top) * scale * baseline })
}

/// Keep DiffMath structure intact while recovering its formula-relative size.
pub(crate) fn math(latex: &str, strokes: Vec<Stroke>) -> Result<Segment> {
    let bounds @ [left, top, right, bottom] = ink::bounds(&strokes)?;
    let metric = metrics(latex);
    let scale = raw_to_em(metric, &strokes, right - left, bottom - top);
    let baseline = metric.map_or(0.85, |(_, _, baseline)| baseline);
    normalize(strokes, bounds, scale * EM, baseline)
}

/// Restore written text's case and descender proportions, rather than using
/// an entire line height for every independently generated word or fragment.
pub(crate) fn english(text: &str, strokes: Vec<Stroke>) -> Result<Segment> {
    static BODY: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    let &(x_height, cap_height) = BODY.get_or_init(|| {
        (metrics("x").map_or(0.43, |m| m.1), metrics("X").map_or(0.68, |m| m.1))
    });
    let (mut ascent, mut descent) = (0.0_f32, 0.0_f32);
    for c in text.chars().filter(|c| !c.is_whitespace()) {
        let (up, down) = match c {
            'g' | 'p' | 'q' | 'y' => (x_height, 0.19),
            'j' => (cap_height, 0.19),
            'b' | 'd' | 'f' | 'h' | 'i' | 'k' | 'l' | 't' => (cap_height, 0.0),
            '.' => (0.06, 0.0),
            ',' | ';' => (0.10, 0.11),
            '-' | '+' | '=' => (x_height * 0.8, 0.0),
            ':' => (x_height * 0.85, 0.0),
            c if c.is_ascii_lowercase() => (x_height, 0.0),
            '(' | ')' | '[' | ']' => (cap_height, 0.15),
            _ => (cap_height, 0.0),
        };
        ascent = ascent.max(up);
        descent = descent.max(down);
    }
    let bounds @ [left, top, right, bottom] = ink::bounds(&strokes)?;
    let expected = (ascent + descent).max(0.06);
    let h = bottom - top;
    let w = right - left;
    // Horizontal strokes and one-point punctuation must not be enlarged
    // because their bounding box has negligible height.
    let scale = if h > 1e-4 && h > w * 0.015 {
        expected / h
    } else {
        expected / w.max(0.10)
    };
    normalize(strokes, bounds, scale * EM, ascent / expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_em_preserves_body_height_and_structural_proportions() -> Result<()> {
        let (_, x_height, _) = metrics("x").unwrap();
        let (_, line_height, _) = metrics("x=2x+4").unwrap();
        assert!(line_height > x_height);
        let x = math("x", vec![vec![[10., 20.], [12., 22.]]])?.strokes;
        let line = math("x=2x+4", vec![
            vec![[0., 0.], [1., x_height * 3.]],
            vec![[5., 0.], [6., line_height * 3.]],
        ])?.strokes;
        assert!((x[0][1][1] - line[0][1][1]).abs() < 1e-5);
        for latex in ["x^2", r"\frac{x}{2}", r"\sqrt{x}", r"\begin{aligned}x&=2\\y&=3\end{aligned}"] {
            assert!(metrics(latex).unwrap().1 > x_height, "{latex}");
        }
        Ok(())
    }

    #[test]
    fn prose_and_math_share_x_height_without_inflating_short_text() -> Result<()> {
        let diagonal = || vec![vec![[0., 0.], [0.8, 1.]]];
        let x = math("x", diagonal())?;
        let short = english("x", diagonal())?;
        let long = english("were some more", diagonal())?;
        let caps = english("Text", diagonal())?;
        let descenders = english("y", diagonal())?;
        assert!((x.baseline - short.baseline).abs() < 0.03);
        assert_eq!(short.baseline, long.baseline);
        assert!(caps.baseline > short.baseline);
        assert!((descenders.baseline - short.baseline).abs() < 1e-5);
        assert!(descenders.strokes[0][1][1] > short.strokes[0][1][1]);
        Ok(())
    }

    #[test]
    fn horizontal_sign_is_finite_without_height() -> Result<()> {
        let strokes = math("-", vec![vec![[5., 7.], [15., 7.]]])?;
        let [left, top, right, bottom] = ink::bounds(&strokes.strokes)?;
        assert!(right.is_finite() && right > left);
        assert_eq!(top, bottom);
        Ok(())
    }
}
