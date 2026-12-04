//! Deterministic page-local placement checks for ink that has already been generated.
use anyhow::{Result, ensure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

type Stroke = Vec<[f32; 2]>;

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct InkBounds(pub [f32; 4]); // min_x, min_y, max_x, max_y

impl InkBounds {
    fn valid(self) -> bool {
        let [l, t, r, b] = self.0;
        self.0.iter().all(|v| v.is_finite()) && l <= r && t <= b
    }
}

pub fn measure(strokes: &[Stroke]) -> Result<InkBounds> {
    let mut bounds = [
        f32::INFINITY,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    for &[x, y] in strokes.iter().flatten() {
        ensure!(x.is_finite() && y.is_finite(), "Non-finite ink coordinate");
        bounds[0] = bounds[0].min(x);
        bounds[1] = bounds[1].min(y);
        bounds[2] = bounds[2].max(x);
        bounds[3] = bounds[3].max(y);
    }
    let bounds = InkBounds(bounds);
    ensure!(bounds.valid(), "No ink points to measure");
    Ok(bounds)
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum HorizontalAlign {
    Left,
    #[default]
    Center,
    Right,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerticalAlign {
    Top,
    #[default]
    Center,
    Bottom,
    Baseline,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
pub struct FitOptions {
    /// Inset in native points on all four sides, including any desired pen margin.
    pub padding: f32,
    pub horizontal: HorizontalAlign,
    pub vertical: VerticalAlign,
    /// Page-local target baseline, required if vertical is baseline.
    pub baseline_y: Option<f32>,
    /// Original ink baseline in the input coordinate system; defaults to ink bottom.
    pub source_baseline_y: Option<f32>,
    /// Permit enlargement as well as shrinking. Off by default to retain ink scale.
    pub allow_upscale: bool,
    /// Keep nominal glyph size exactly. Return an error if the padded cell is too small.
    pub preserve_scale: bool,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Placement {
    /// Bounds of the repositioned centerlines, excluding pen width.
    pub bounds: InkBounds,
    /// Uniform scale applied about the input geometry.
    pub scale: f64,
}

/// Fit existing stroke centerlines into [x,y,width,height] using one uniform scale.
/// Any points representing Bézier controls are transformed identically to anchors.
pub fn fit_to_cell(
    strokes: &mut [Stroke],
    cell: [f32; 4],
    options: FitOptions,
) -> Result<Placement> {
    let [x, y, w, h] = cell.map(f64::from);
    let pad = f64::from(options.padding);
    ensure!(
        cell.iter().all(|v| v.is_finite()) && pad.is_finite() && pad >= 0.0,
        "Cell and nonnegative padding must be finite"
    );
    ensure!(
        w > 2.0 * pad
            && h > 2.0 * pad
            && (x + w) <= f64::from(f32::MAX)
            && (y + h) <= f64::from(f32::MAX),
        "Cell must have positive space after padding and finite bounds"
    );
    let inner_left = x + pad;
    let inner_top = y + pad;
    let inner_right = x + w - pad;
    let inner_bottom = y + h - pad;
    let [l, t, r, b] = measure(strokes)?.0.map(f64::from);
    let ink_w = r - l;
    let ink_h = b - t;
    let capacity = |available: f64, extent: f64| {
        if extent > 0.0 {
            available / extent
        } else {
            f64::INFINITY
        }
    };
    let mut scale = capacity(inner_right - inner_left, ink_w);
    let baseline = if matches!(options.vertical, VerticalAlign::Baseline) {
        let dest = f64::from(
            options
                .baseline_y
                .ok_or_else(|| anyhow::anyhow!("Baseline alignment requires baseline_y"))?,
        );
        let source = options.source_baseline_y.map(f64::from).unwrap_or(b);
        ensure!(
            source.is_finite() && (inner_top..=inner_bottom).contains(&dest),
            "Baseline must be finite and the target baseline inside the padded cell"
        );
        scale = scale
            .min(capacity(dest - inner_top, (source - t).max(0.0)))
            .min(capacity(inner_bottom - dest, (b - source).max(0.0)));
        Some((source, dest))
    } else {
        ensure!(
            options.baseline_y.is_none() && options.source_baseline_y.is_none(),
            "Baseline coordinates require baseline alignment"
        );
        scale = scale.min(capacity(inner_bottom - inner_top, ink_h));
        None
    };
    if options.preserve_scale {
        ensure!(!options.allow_upscale, "preserve_scale and allow_upscale are mutually exclusive");
        ensure!(scale >= 1.0, "Ink does not fit at the requested size; enlarge the cell or lower the shared size");
        scale = 1.0;
    } else if !options.allow_upscale || scale == f64::INFINITY {
        scale = scale.min(1.0);
    }
    ensure!(
        scale.is_finite() && scale > 0.0,
        "Ink cannot fit at that baseline"
    );
    let spare_x = inner_right - inner_left - ink_w * scale;
    let left = inner_left
        + match options.horizontal {
            HorizontalAlign::Left => 0.0,
            HorizontalAlign::Center => spare_x * 0.5,
            HorizontalAlign::Right => spare_x,
        };
    let spare_y = inner_bottom - inner_top - ink_h * scale;
    let top = match options.vertical {
        VerticalAlign::Top => inner_top,
        VerticalAlign::Center => inner_top + spare_y * 0.5,
        VerticalAlign::Bottom => inner_bottom - ink_h * scale,
        VerticalAlign::Baseline => {
            let (source, dest) = baseline.expect("validated baseline alignment");
            dest + (t - source) * scale
        }
    };
    for [px, py] in strokes.iter_mut().flatten() {
        *px = (left + (f64::from(*px) - l) * scale) as f32;
        *py = (top + (f64::from(*py) - t) * scale) as f32;
    }
    Ok(Placement {
        bounds: measure(strokes)?,
        scale,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct LabeledBounds {
    pub page: usize,
    pub object_index: usize,
    pub bounds: InkBounds,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Overlap {
    pub page: usize,
    pub first_object_index: usize,
    pub second_object_index: usize,
    pub intersection: InkBounds,
}

#[derive(Debug, Serialize)]
pub struct OverlapReport {
    pub findings: Vec<Overlap>,
    pub omitted: usize,
}

/// Report positive-area intersections among generated groups on the same page.
/// Bounding boxes indicate possible collisions, not exact stroke intersections.
pub fn overlaps(groups: &[LabeledBounds], max_findings: usize) -> Result<OverlapReport> {
    const MAX_GROUPS: usize = 512;
    const MAX_FINDINGS: usize = 64;
    ensure!(
        groups.len() <= MAX_GROUPS && max_findings <= MAX_FINDINGS,
        "Overlap inspection allows up to {MAX_GROUPS} groups and {MAX_FINDINGS} findings"
    );
    let mut labels = BTreeSet::new();
    for group in groups {
        ensure!(
            group.page > 0
                && group.bounds.valid()
                && labels.insert((group.page, group.object_index)),
            "Invalid bounds or duplicate object index on the same page"
        );
    }
    let mut report = OverlapReport {
        findings: Vec::new(),
        omitted: 0,
    };
    for (i, a) in groups.iter().enumerate() {
        for b in &groups[i + 1..] {
            if a.page != b.page {
                continue;
            }
            let [l, t, r, bottom] = a.bounds.0;
            let [bl, bt, br, bb] = b.bounds.0;
            let [l, t, r, bottom] = [l.max(bl), t.max(bt), r.min(br), bottom.min(bb)];
            if l >= r || t >= bottom {
                continue;
            }
            if report.findings.len() < max_findings {
                report.findings.push(Overlap {
                    page: a.page,
                    first_object_index: a.object_index.min(b.object_index),
                    second_object_index: a.object_index.max(b.object_index),
                    intersection: InkBounds([l, t, r, bottom]),
                });
            } else {
                report.omitted += 1;
            }
        }
    }
    Ok(report)
}

/// Drop isolated, sub-point artifacts from a plain integer after placement.
/// Decimal points, punctuation, commands and general expressions are left untouched.
pub fn remove_math_specks(latex: &str, strokes: &mut Vec<Stroke>) -> usize {
    const MAX_LENGTH: f64 = 0.45;
    const MAX_EXTENT: f64 = 0.4;
    const MIN_GAP: f64 = 0.8;
    let mut text = latex
        .bytes()
        .filter(|c| !c.is_ascii_whitespace())
        .peekable();
    let signed = matches!(text.peek(), Some(b'+' | b'-'));
    if signed {
        text.next();
    }
    let Some(first) = text.next() else { return 0 };
    if !first.is_ascii_digit()
        || !text.all(|c| c.is_ascii_digit())
        || !(2..=512).contains(&strokes.len())
    {
        return 0;
    }
    let mut paths = Vec::with_capacity(strokes.len());
    for stroke in strokes.iter() {
        let Ok(bounds) = measure(std::slice::from_ref(stroke)) else {
            return 0;
        };
        let [l, t, r, b] = bounds.0.map(f64::from);
        let width = r - l;
        let height = b - t;
        let length = stroke.windows(2).fold(0.0, |sum, pair| {
            let [x, y] = pair[0].map(f64::from);
            let [nx, ny] = pair[1].map(f64::from);
            sum + (nx - x).hypot(ny - y)
        });
        paths.push((
            [l, t, r, b],
            length <= MAX_LENGTH && width <= MAX_EXTENT && height <= MAX_EXTENT,
        ));
    }

    // Preserve a complete glyph even if it was generated unusually small.
    let Some(leftmost_meaningful) = paths
        .iter()
        .filter(|(_, tiny)| !tiny)
        .map(|(bounds, _)| bounds[0])
        .reduce(f64::min)
    else {
        return 0;
    };
    let box_gap = |a: &[f64; 4], b: &[f64; 4]| {
        let dx = (a[0] - b[2]).max(b[0] - a[2]).max(0.0);
        let dy = (a[1] - b[3]).max(b[1] - a[3]).max(0.0);
        dx.hypot(dy)
    };
    let mut index = 0;
    let old_len = strokes.len();
    strokes.retain(|_| {
        let i = index;
        index += 1;
        let (bounds, tiny) = &paths[i];
        let [l, t, r, b] = *bounds;
        // A leading sign may be short and isolated. Preserve the leading region
        // and every potential short sign line, even if the model slanted it.
        let could_be_sign =
            signed && (l <= leftmost_meaningful || (r > l && r - l >= (b - t) * 0.5));
        !tiny
            || could_be_sign
            || paths
                .iter()
                .enumerate()
                .any(|(j, (other, _))| j != i && box_gap(bounds, other) < MIN_GAP)
    });
    old_len - strokes.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_shrinks_uniformly_and_centers_inside_padding() {
        let mut ink = [vec![[0., 0.], [40., 20.]]];
        let result = fit_to_cell(
            &mut ink,
            [10., 20., 26., 26.],
            FitOptions {
                padding: 3.,
                ..FitOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.scale, 0.5);
        assert_eq!(result.bounds, InkBounds([13., 28., 33., 38.]));
    }

    #[test]
    fn known_baseline_preserves_descenders_and_default_disables_enlargement() {
        let mut ink = [vec![[0., 8.], [4., 16.]]];
        let result = fit_to_cell(
            &mut ink,
            [10., 20., 30., 30.],
            FitOptions {
                vertical: VerticalAlign::Baseline,
                source_baseline_y: Some(14.),
                baseline_y: Some(32.),
                ..FitOptions::default()
            },
        )
        .unwrap();
        assert_eq!(result.scale, 1.);
        assert_eq!(result.bounds, InkBounds([23., 26., 27., 34.]));
    }

    #[test]
    fn impossible_baseline_does_not_modify_input() {
        let mut ink = [vec![[0., 4.], [4., 8.]]];
        assert!(
            fit_to_cell(
                &mut ink,
                [10., 20., 30., 30.],
                FitOptions {
                    vertical: VerticalAlign::Baseline,
                    baseline_y: Some(20.),
                    ..FitOptions::default()
                },
            )
            .is_err()
        );
        assert_eq!(ink, [vec![[0., 4.], [4., 8.]]]);
    }

    #[test]
    fn overlap_is_page_local_and_labeled_and_bounded() {
        let groups = [
            LabeledBounds {
                page: 1,
                object_index: 1,
                bounds: InkBounds([0., 0., 2., 2.]),
            },
            LabeledBounds {
                page: 1,
                object_index: 3,
                bounds: InkBounds([1., 1., 3., 3.]),
            },
            LabeledBounds {
                page: 2,
                object_index: 2,
                bounds: InkBounds([0., 0., 2., 2.]),
            },
            LabeledBounds {
                page: 1,
                object_index: 5,
                bounds: InkBounds([2., 2., 4., 4.]),
            },
        ];
        let report = overlaps(&groups, 1).unwrap();
        assert_eq!(report.findings.len(), 1);
        assert_eq!(report.omitted, 1);
        assert_eq!(report.findings[0].first_object_index, 1);
        assert_eq!(report.findings[0].second_object_index, 3);
        assert_eq!(report.findings[0].intersection, InkBounds([1., 1., 2., 2.]));
    }

    #[test]
    fn plain_integer_drops_only_small_isolated_dots() {
        let major = vec![[0.0, 0.0], [0.0, 3.0]];
        let nearby = vec![[0.35, 1.0], [0.4, 1.0]];
        let isolated = vec![[3.0, 1.0], [3.1, 1.1]];
        let winding = vec![[5.0, 1.0], [5.3, 1.0], [5.0, 1.0]];
        let mut ink = vec![major.clone(), nearby.clone(), isolated, winding.clone()];
        assert_eq!(remove_math_specks(" 1 ", &mut ink), 1);
        assert_eq!(ink, vec![major, nearby, winding]);
    }

    #[test]
    fn punctuation_commands_and_unusual_tiny_glyphs_are_preserved() {
        let original = vec![vec![[0.0, 0.0], [0.0, 3.0]], vec![[3.0, 1.0]]];
        for expression in ["1.2", "i", "j", "1,2", "2+3", r"\cdot", r"\frac{1}{2}"] {
            let mut ink = original.clone();
            assert_eq!(remove_math_specks(expression, &mut ink), 0);
            assert_eq!(ink, original);
        }
        let mut tiny = vec![vec![[0.0, 0.0]], vec![[3.0, 1.0]]];
        assert_eq!(remove_math_specks("11", &mut tiny), 0);
        assert_eq!(tiny.len(), 2);
    }

    #[test]
    fn keeps_a_short_minus_and_removes_only_a_clear_far_right_dot() {
        let minus = vec![[-1.0, 1.5], [-0.7, 1.5]];
        let number = vec![[0.5, 0.0], [0.5, 3.0]];
        let mut ink = vec![minus.clone(), number.clone(), vec![[4.0, 0.0]]];
        assert_eq!(remove_math_specks("- 1", &mut ink), 1);
        assert_eq!(ink, vec![minus, number]);
    }
}
