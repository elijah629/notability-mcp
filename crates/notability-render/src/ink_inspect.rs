use std::path::Path;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::{
    Bundle, decode_scene,
    scene::{Mark, Point, Segment},
};

const MAX_PATHS: usize = 64;
const POINT_BUDGET: usize = 600;

/// Bounding rectangle stored as [min x, min y, max x, max y].
#[derive(Clone, Copy)]
struct Bounds([f64; 4]);

impl Bounds {
    fn rectangle([x, y, w, h]: [f64; 4]) -> Result<Self> {
        ensure!(
            [x, y, w, h, x + w, y + h].iter().all(|v| v.is_finite()) && w > 0.0 && h > 0.0,
            "Region must be [x, y, width, height] with finite coordinates and positive size"
        );
        Ok(Self([x, y, x + w, y + h]))
    }

    fn around(start: Point, segments: &[Segment], width: f64) -> Self {
        // The control polygon conservatively bounds the cubic curve.
        let [x, y] = start;
        let mut bounds = [x, y, x, y];
        let mut max_weight: f64 = 1.0;
        for segment in segments {
            max_weight = max_weight.max(segment.weight);
            for [x, y] in std::iter::once(segment.end).chain(segment.controls.into_iter().flatten())
            {
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].min(y);
                bounds[2] = bounds[2].max(x);
                bounds[3] = bounds[3].max(y);
            }
        }
        let radius = width * max_weight * 0.5;
        Self([
            bounds[0] - radius,
            bounds[1] - radius,
            bounds[2] + radius,
            bounds[3] + radius,
        ])
    }

    fn intersects(self, other: Self) -> bool {
        self.0[0] <= other.0[2]
            && self.0[1] <= other.0[3]
            && self.0[2] >= other.0[0]
            && self.0[3] >= other.0[1]
    }
}

fn point_cost(segments: &[Segment]) -> usize {
    segments.iter().fold(1, |cost, segment| {
        cost.saturating_add(if segment.controls.is_some() { 3 } else { 1 })
    })
}

pub(crate) fn inspect(
    input: &Path,
    scratch: &Path,
    page: usize,
    region: Option<[f64; 4]>,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    ensure!(page > 0, "Page numbers start at 1");
    ensure!(
        (1..=MAX_PATHS).contains(&limit),
        "Request 1 to {MAX_PATHS} ink paths at a time"
    );
    let region = region.map(Bounds::rectangle).transpose()?;
    let mut bundle = Bundle::open(input, scratch)?;
    let (scene, archive_format) = decode_scene(&mut bundle)?;
    let page_idx = page - 1;
    let selected = scene
        .pages
        .get(page_idx)
        .context("Page is outside the note")?;
    let mut strokes = Vec::new();
    let mut matching = 0;
    let mut points = 0;
    let mut next_offset = None;
    let mut oversized_omitted = Vec::new();
    for (index, mark) in selected.marks.iter().enumerate() {
        let Mark::Ink {
            native_curve_index,
            start,
            segments,
            width,
            color,
            dash,
            highlight,
            fill,
        } = mark
        else {
            continue;
        };
        let bounds = Bounds::around(*start, segments, *width);
        if region.is_some_and(|target| !target.intersects(bounds)) {
            continue;
        }
        let match_index = matching;
        matching += 1;
        if match_index < offset || next_offset.is_some() {
            continue;
        }
        if strokes.len() + oversized_omitted.len() == limit {
            next_offset = Some(match_index);
            continue;
        }
        let cost = point_cost(segments);
        if cost > POINT_BUDGET {
            // Report the omission explicitly, but allow later paths to be inspected.
            oversized_omitted.push(json!({
                "index": index, "native_curve_index": native_curve_index, "matching_offset": match_index, "points": cost,
                "bounds": bounds.0,
            }));
            continue;
        }
        if points + cost > POINT_BUDGET {
            next_offset = Some(match_index);
            continue;
        }
        points += cost;
        strokes.push(json!({
            "index": index,
            "native_curve_index": native_curve_index,
            "start": start,
            "segments": segments,
            "width": width,
            "rgba": color,
            "dash": dash,
            "highlighter": highlight,
            "fill_rgba": fill,
            "bounds": bounds.0,
        }));
    }
    Ok(json!({
        "archive_format": archive_format,
        "pages": scene.pages.len(),
        "page": page,
        "size": selected.size,
        "document_y_offset": scene.pages[..page_idx].iter().map(|p| p.size[1]).sum::<f64>(),
        "coordinate_system": "Native page-local points from top left. Bounds are [min_x,min_y,max_x,max_y]. A segment's weight is a relative pen-width multiplier, not calibrated pressure. native_curve_index is a zero-based top-level legacy curve index, not a page mark index; it stays the same for a path visible on multiple pages.",
        "matching_paths": matching,
        "offset": offset,
        "next_offset": next_offset,
        "strokes": strokes,
        "oversized_paths_omitted": oversized_omitted,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn region_and_hull_include_curve_controls_and_pen_width() {
        let segment = Segment {
            end: [3.0, 3.0],
            controls: Some([[1.0, 0.0], [4.0, 5.0]]),
            weight: 2.0,
            opacity: 0.4,
        };
        let bounds = Bounds::around([2.0, 2.0], &[segment], 2.0);
        assert_eq!(bounds.0, [-1.0, -2.0, 6.0, 7.0]);
        assert!(bounds.intersects(Bounds::rectangle([6.0, 6.0, 1.0, 1.0]).unwrap()));
        assert!(!bounds.intersects(Bounds::rectangle([6.1, 6.0, 1.0, 1.0]).unwrap()));
    }

    #[test]
    fn invalid_region_is_rejected() {
        for bad in [
            [0.0, 0.0, -1.0, 3.0],
            [0.0, f64::NAN, 1.0, 3.0],
            [f64::MAX, 0.0, f64::MAX, 3.0],
        ] {
            assert!(Bounds::rectangle(bad).is_err());
        }
    }
}
