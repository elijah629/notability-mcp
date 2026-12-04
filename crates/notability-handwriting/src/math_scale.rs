//! DiffMath was trained with an independent bounding-box normalization for every
//! expression. Restore an em-based scale from the *formula's* proportions,
//! not a fixed height for every bounding box. Do not redraw individual glyphs.
use anyhow::{Result, ensure};
use ratex_layout::layout_box::{BoxContent, LayoutBox, VBoxChildKind};

use crate::ink::{self, Stroke};

pub const ENGLISH_LINE_POINTS: f32 = 15.0;
// Keeps ordinary digit-height algebra close to the previous worksheet size,
// while giving a lowercase variable and multi-level notation their own heights.
pub const MATH_EM_POINTS: f32 = 28.5;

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

fn metrics(latex: &str) -> Option<(f32, f32)> {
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
        .then_some((width, height))
}

fn raw_to_em(latex: &str, strokes: &[Stroke], width: f32, height: f32) -> f32 {
    // Near-horizontal operators/single dots are too sensitive to pen jitter for
    // vertical fitting. Width is the stable dimension for a minus or equality.
    if let Some((tex_width, tex_height)) = metrics(latex) {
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

/// Translate to the top-left ink bound and scale uniformly into math ems.
pub fn in_em(latex: &str, mut strokes: Vec<Stroke>) -> Result<Vec<Stroke>> {
    let [left, top, right, bottom] = ink::bounds(&strokes)?;
    let scale = raw_to_em(latex, &strokes, right - left, bottom - top);
    ensure!(scale.is_finite() && scale > 0.0, "Invalid math ink scale");
    strokes.retain(|stroke| !stroke.is_empty());
    for [x, y] in strokes.iter_mut().flatten() {
        *x = (*x - left) * scale;
        *y = (*y - top) * scale;
    }
    Ok(strokes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_em_preserves_body_height_and_structural_proportions() -> Result<()> {
        let (_, x_height) = metrics("x").unwrap();
        let (_, line_height) = metrics("x=2x+4").unwrap();
        assert!(line_height > x_height);
        let x = in_em("x", vec![vec![[10., 20.], [12., 22.]]])?;
        let line = in_em("x=2x+4", vec![
            vec![[0., 0.], [1., x_height * 3.]],
            vec![[5., 0.], [6., line_height * 3.]],
        ])?;
        assert!((x[0][1][1] - line[0][1][1]).abs() < 1e-5);
        for latex in ["x^2", r"\frac{x}{2}", r"\sqrt{x}", r"\begin{aligned}x&=2\\y&=3\end{aligned}"] {
            assert!(metrics(latex).unwrap().1 > x_height, "{latex}");
        }
        Ok(())
    }

    #[test]
    fn horizontal_sign_is_finite_without_height() -> Result<()> {
        let strokes = in_em("-", vec![vec![[5., 7.], [15., 7.]]])?;
        let [left, top, right, bottom] = ink::bounds(&strokes)?;
        assert!(right.is_finite() && right > left);
        assert_eq!(top, bottom);
        Ok(())
    }
}
