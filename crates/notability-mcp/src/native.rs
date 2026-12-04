//! Page-local inspection and non-destructive native worksheet editing.
use crate::{config::Config, jobs::Progress, layout, library};
use anyhow::{Context, Result, ensure};
use notability_note::{Stroke, handwriting_seed::Seeds};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
};

type Point = [f32; 2];
type Color = [u8; 4];

#[derive(Deserialize, JsonSchema)]
pub struct CopyNote {
    /// The native note ID from search/list_notes, or an editable export ID.
    pub id: String,
    #[serde(default)]
    pub generated: bool,
    /// Name of the separate copy. Defaults to the source title followed by Copy.
    pub title: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
pub struct InspectInk {
    /// A native synced note ID or generated native file ID.
    pub id: String,
    #[serde(default)]
    pub generated: bool,
    /// One-based page index.
    pub page: usize,
    /// Optional [x, y, width, height] in native page-local points, origin top left.
    pub region: Option<[f64; 4]>,
    #[serde(default)]
    pub offset: usize,
    /// Maximum number of paths to return; also subject to a point budget.
    #[serde(default = "inspection_limit")]
    pub limit: usize,
}
fn inspection_limit() -> usize {
    24
}

#[derive(Deserialize, JsonSchema)]
pub struct NativeEdit {
    /// Original synced note ID or generated copy ID. This input is never changed.
    pub id: String,
    #[serde(default)]
    pub generated: bool,
    /// Title of the new editable copy.
    pub title: Option<String>,
    pub pages: Vec<InkPage>,
    /// For several handwriting objects, defaults to a background job with get_job progress.
    pub background: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
pub struct InkPage {
    pub page: usize,
    pub objects: Vec<Overlay>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Overlay {
    Stroke {
        /// Page-local points. Cubic mode uses a start point followed by control1, control2, end triplets.
        points: Vec<Point>,
        #[serde(default)]
        cubic: bool,
        width: Option<f32>,
        color: Option<Color>,
        #[serde(default)]
        highlighter: bool,
    },
    HandwrittenLatex {
        /// Page-local origin. Supply either at or cell.
        at: Option<Point>,
        /// Optional page-local [x,y,width,height] cell for fitting existing ink.
        cell: Option<[f32; 4]>,
        /// Cell padding and alignment, used only with cell.
        fit: Option<layout::FitOptions>,
        /// Remove isolated tiny dots from plain integer ink. Defaults to true.
        clean_specks: Option<bool>,
        latex: String,
        /// Shared math and text handwriting size in native page points. Defaults to 18.
        size: Option<f32>,
        /// Physical pen width in native page points. Defaults to 0.92 for math and text.
        width: Option<f32>,
        color: Option<Color>,
        seed: Option<u64>,
        style: Option<String>,
    },
    Handwriting {
        /// Page-local origin. Supply either at or cell.
        at: Option<Point>,
        /// Optional page-local [x,y,width,height] cell for fitting existing ink.
        cell: Option<[f32; 4]>,
        /// Cell padding and alignment, used only with cell.
        fit: Option<layout::FitOptions>,
        text: String,
        /// Shared math and text handwriting size in native page points. Defaults to 18.
        size: Option<f32>,
        /// Physical pen width in native page points. Defaults to 0.92 for math and text.
        width: Option<f32>,
        color: Option<Color>,
        seed: Option<u64>,
        style: Option<String>,
    },
    CopyStrokes {
        /// Source native note ID.
        source_id: String,
        #[serde(default)]
        source_generated: bool,
        source_page: usize,
        /// The same [x, y, width, height] rectangle used in inspect_ink.
        source_region: [f64; 4],
        /// Stable path indices returned by inspect_ink for the selected source region.
        indices: Vec<usize>,
        /// Page-local destination of the source region's top-left corner.
        at: Point,
    },
}

fn source_path(config: &Config, id: &str, generated: bool) -> Result<PathBuf> {
    let (path, _) = library::file(config, id, if generated { "generated" } else { "note" })?;
    Ok(path)
}

fn title(
    config: &Config,
    id: &str,
    generated: bool,
    explicit: Option<String>,
    suffix: &str,
) -> Result<String> {
    let name = if let Some(title) = explicit {
        title
    } else {
        let files = library::files(config, id)?;
        let format = if generated { "generated" } else { "note" };
        let listed = files["files"]
            .as_array()
            .and_then(|files| files.iter().find(|f| f["format"] == format))
            .and_then(|f| f["name"].as_str())
            .unwrap_or("Notability");
        let stem = Path::new(listed)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Notability");
        format!("{} {suffix}", stem.chars().take(140).collect::<String>())
    };
    ensure!(
        !name.trim().is_empty()
            && name.chars().count() <= 160
            && !name
                .chars()
                .any(|ch| ch.is_control() || matches!(ch, '/' | '\\')),
        "Provide a safe title of 1 to 160 characters"
    );
    Ok(name)
}

pub fn copy(config: &Config, input: CopyNote) -> Result<Value> {
    let path = source_path(config, &input.id, input.generated)?;
    let title = title(config, &input.id, input.generated, input.title, "(Copy)")?;
    let mut preview_available = true;
    let id = library::artifact(config, |stage| {
        notability_note::copy_native(&path, &stage.join("document.note"), &title)?;
        if let Err(error) = library::preview(stage) {
            eprintln!("Native copy PDF preview unavailable: {error:#}");
            // Keep the verified native copy, never advertise a partial preview.
            let _ = fs::remove_file(stage.join("worksheet.pdf"));
            preview_available = false;
        }
        fs::write(stage.join("title.txt"), &title)?;
        Ok(())
    })?;
    Ok(
        json!({"id":id,"title":title,"source":input.id,"source_mode":"native_copy",
        "preview_available":preview_available,"files":library::available(config,&id)}),
    )
}

pub fn inspect(config: &Config, input: InspectInk) -> Result<Value> {
    let path = source_path(config, &input.id, input.generated)?;
    let scratch = tempfile::tempdir()?;
    let mut result = notability_render::inspect_ink(
        &path,
        scratch.path(),
        input.page,
        input.region,
        input.offset,
        input.limit,
    )?;
    result["id"] = json!(input.id);
    Ok(result)
}

impl NativeEdit {
    pub fn handwriting_units(&self) -> usize {
        self.pages
            .iter()
            .flat_map(|p| &p.objects)
            .filter(|o| {
                matches!(
                    o,
                    Overlay::HandwrittenLatex { .. } | Overlay::Handwriting { .. }
                )
            })
            .count()
    }
}

fn new_stroke(
    strokes: &mut Vec<Stroke>,
    points_used: &mut usize,
    points: Vec<Point>,
    page: [f64; 2],
    y_offset: f64,
    width: f32,
    color: Option<Color>,
    highlighter: bool,
    cubic: bool,
) -> Result<()> {
    ensure!(
        width.is_finite() && (0.05..=100.0).contains(&width),
        "Stroke width must be 0.05 to 100 points"
    );
    ensure!(!points.is_empty(), "Expected at least one stroke point");
    let cost = if cubic {
        points.len()
    } else {
        points
            .len()
            .saturating_sub(1)
            .saturating_mul(3)
            .saturating_add(1)
    };
    *points_used = points_used.saturating_add(cost);
    ensure!(
        *points_used <= 150_000,
        "This native edit exceeds 150,000 stored stroke points"
    );
    ensure!(strokes.len() < 4096, "Too many strokes in the native edit");
    let mut absolute = Vec::with_capacity(points.len());
    for [x, y] in points {
        ensure!(
            x.is_finite()
                && y.is_finite()
                && x >= -0.001
                && y >= -0.001
                && f64::from(x) <= page[0] + 0.001
                && f64::from(y) <= page[1] + 0.001,
            "Stroke lies outside the target page; check coordinate origin, size, or placement"
        );
        absolute.push([x.max(0.0), (f64::from(y.max(0.0)) + y_offset) as f32]);
    }
    strokes.push(Stroke::new(absolute, width, color, highlighter, cubic));
    Ok(())
}

#[derive(Deserialize)]
struct SourceSegment {
    end: Point,
    controls: Option<[Point; 2]>,
}
#[derive(Deserialize)]
struct SourceStroke {
    index: usize,
    start: Point,
    segments: Vec<SourceSegment>,
    width: f32,
    rgba: [f32; 4],
    highlighter: bool,
    dash: Vec<f32>,
    fill_rgba: Option<[f32; 4]>,
}

fn copied(
    config: &Config,
    id: &str,
    generated: bool,
    page: usize,
    region: [f64; 4],
    indices: Vec<usize>,
) -> Result<Vec<SourceStroke>> {
    ensure!(
        (1..=48).contains(&indices.len()),
        "Select 1 to 48 source stroke indices"
    );
    let mut remaining: BTreeSet<_> = indices.iter().copied().collect();
    ensure!(
        remaining.len() == indices.len(),
        "Duplicate source stroke indices"
    );
    let native = source_path(config, id, generated)?;
    let scratch = tempfile::tempdir()?;
    let mut offset = 0;
    let mut result = BTreeMap::new();
    for _ in 0..12 {
        let frame = tempfile::tempdir_in(scratch.path())?;
        let response =
            notability_render::inspect_ink(&native, frame.path(), page, Some(region), offset, 64)?;
        for value in response["strokes"]
            .as_array()
            .context("Native inspector did not return ink")?
        {
            if let Some(index) = value["index"]
                .as_u64()
                .and_then(|i| usize::try_from(i).ok())
            {
                if remaining.remove(&index) {
                    let stroke: SourceStroke = serde_json::from_value(value.clone())?;
                    ensure!(
                        stroke.dash.is_empty() && stroke.fill_rgba.is_none(),
                        "Only unfilled, solid ink paths can be copied as editable pen strokes"
                    );
                    result.insert(stroke.index, stroke);
                }
            }
        }
        if remaining.is_empty() {
            return Ok(result.into_values().collect());
        }
        let Some(next) = response["next_offset"]
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
        else {
            break;
        };
        ensure!(next > offset, "Invalid native ink offset");
        offset = next;
    }
    anyhow::bail!("Some selected ink paths were not available; re-inspect a smaller source region")
}

fn copy_points(stroke: &SourceStroke, origin: Point, at: Point) -> Vec<Point> {
    let shift = |[x, y]: Point| [x - origin[0] + at[0], y - origin[1] + at[1]];
    let mut points = vec![shift(stroke.start)];
    let mut previous = stroke.start;
    for s in &stroke.segments {
        let control = s.controls.unwrap_or_else(|| {
            let p = |t: f32| {
                [
                    previous[0] + (s.end[0] - previous[0]) * t,
                    previous[1] + (s.end[1] - previous[1]) * t,
                ]
            };
            [p(1.0 / 3.0), p(2.0 / 3.0)]
        });
        points.extend([shift(control[0]), shift(control[1]), shift(s.end)]);
        previous = s.end;
    }
    points
}

pub fn write(config: &Config, input: NativeEdit, progress: Option<&Progress>) -> Result<Value> {
    let total = input.handwriting_units();
    ensure!(
        total <= 128,
        "At most 128 handwriting objects per native edit"
    );
    ensure!(
        !input.pages.is_empty() && input.pages.len() <= 200,
        "Provide 1 to 200 target pages"
    );
    let objects: usize = input.pages.iter().map(|page| page.objects.len()).sum();
    ensure!(
        (1..=500).contains(&objects),
        "Provide 1 to 500 target objects"
    );
    let path = source_path(config, &input.id, input.generated)?;
    let title = title(
        config,
        &input.id,
        input.generated,
        input.title,
        "(Edited Copy)",
    )?;
    let first_new_curve = notability_note::validate_native_ink(&path)?;
    let scratch = tempfile::tempdir()?;
    let sizes = notability_render::note_page_sizes(&path, scratch.path())?;
    let mut strokes = Vec::new();
    let mut points_used = 0;
    let mut sequence = 0;
    let mut random = None;
    let mut copied_paths = 0;
    let mut specks_removed = 0;
    let mut labeled_bounds = Vec::with_capacity(total);
    let mut object_layout = Vec::with_capacity(total);
    let mut page_indices = BTreeMap::<usize, usize>::new();
    if let Some(p) = progress {
        p.phase(if total > 0 {
            "handwriting"
        } else {
            "preparing_ink"
        });
    }
    for p in input.pages {
        let i = p.page.checked_sub(1).context("Page numbers start at 1")?;
        let &size = sizes.get(i).context("Target page is outside the note")?;
        let y_offset = sizes[..i].iter().map(|s| s[1]).sum::<f64>();
        for object in p.objects {
            let object_index = page_indices.entry(p.page).or_default();
            *object_index += 1;
            let object_index = *object_index;
            match object {
                Overlay::Stroke {
                    points,
                    cubic,
                    width,
                    color,
                    highlighter,
                } => {
                    new_stroke(
                        &mut strokes,
                        &mut points_used,
                        points,
                        size,
                        y_offset,
                        width.unwrap_or(1.0),
                        color,
                        highlighter,
                        cubic,
                    )?;
                }
                Overlay::CopyStrokes {
                    source_id,
                    source_generated,
                    source_page,
                    source_region,
                    indices,
                    at,
                } => {
                    let origin = [source_region[0] as f32, source_region[1] as f32];
                    for stroke in copied(
                        config,
                        &source_id,
                        source_generated,
                        source_page,
                        source_region,
                        indices,
                    )? {
                        let color = stroke
                            .rgba
                            .map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
                        new_stroke(
                            &mut strokes,
                            &mut points_used,
                            copy_points(&stroke, origin, at),
                            size,
                            y_offset,
                            stroke.width,
                            Some(color),
                            stroke.highlighter,
                            true,
                        )?;
                        copied_paths += 1;
                    }
                }
                mark => {
                    let (raw, at, cell, fit, clean_specks, text, scale, width, color, seed, style) =
                        match mark {
                            Overlay::HandwrittenLatex {
                                at,
                                cell,
                                fit,
                                clean_specks,
                                latex,
                                size,
                                width,
                                color,
                                seed,
                                style,
                            } => (
                                true,
                                at,
                                cell,
                                fit,
                                clean_specks.unwrap_or(true),
                                latex,
                                size,
                                width,
                                color,
                                seed,
                                style,
                            ),
                            Overlay::Handwriting {
                                at,
                                cell,
                                fit,
                                text,
                                size,
                                width,
                                color,
                                seed,
                                style,
                            } => (
                                false, at, cell, fit, false, text, size, width, color, seed, style,
                            ),
                            _ => unreachable!(),
                        };
                    let scale = scale.unwrap_or(notability_note::HANDWRITING_SIZE);
                    ensure!(
                        scale.is_finite() && (0.1..=300.0).contains(&scale),
                        "Handwriting size must be 0.1 to 300 points"
                    );
                    ensure!(
                        at.is_some() != cell.is_some(),
                        "Provide exactly one of at or cell"
                    );
                    ensure!(
                        cell.is_some() || fit.is_none(),
                        "Fit options require a cell"
                    );
                    let width = width.unwrap_or(notability_note::HANDWRITING_PEN);
                    ensure!(
                        width.is_finite() && (0.05..=100.0).contains(&width),
                        "Stroke width must be 0.05 to 100 points"
                    );
                    if let Some([x, y, w, h]) = cell {
                        ensure!(
                            [x, y, w, h].iter().all(|v| v.is_finite())
                                && x >= 0.0
                                && y >= 0.0
                                && w > 0.0
                                && h > 0.0
                                && f64::from(x) + f64::from(w) <= size[0] + 0.001
                                && f64::from(y) + f64::from(h) <= size[1] + 0.001,
                            "Handwriting cell must be within the target page"
                        );
                    }
                    let base = match (seed, random) {
                        (Some(seed), _) | (None, Some(seed)) => seed,
                        (None, None) => {
                            let seed = Seeds::random_base()?;
                            random = Some(seed);
                            seed
                        }
                    };
                    let mut generated = config.handwriting.generate(
                        &text,
                        raw,
                        style.as_deref(),
                        Seeds::new(base).for_object(sequence),
                    )?;
                    sequence += 1;
                    for [x, y] in generated.iter_mut().flatten() {
                        *x *= scale;
                        *y *= scale;
                    }
                    let fit_scale = if let Some(cell) = cell {
                        let mut options = fit.unwrap_or_default();
                        ensure!(
                            options.padding.is_finite() && options.padding >= 0.0,
                            "Padding must be finite and nonnegative"
                        );
                        options.padding = options.padding.max(width * 0.5);
                        layout::fit_to_cell(&mut generated, cell, options)?.scale
                    } else {
                        let [ax, ay] = at.context("Handwriting origin is required")?;
                        for [x, y] in generated.iter_mut().flatten() {
                            *x += ax;
                            *y += ay;
                        }
                        1.0
                    };
                    let removed = if raw && clean_specks {
                        layout::remove_math_specks(&text, &mut generated)
                    } else {
                        0
                    };
                    specks_removed += removed;
                    let bounds = layout::measure(&generated)?;
                    labeled_bounds.push(layout::LabeledBounds {
                        page: p.page,
                        object_index,
                        bounds,
                    });
                    let first_curve = first_new_curve + strokes.len();
                    for points in generated {
                        new_stroke(
                            &mut strokes,
                            &mut points_used,
                            points,
                            size,
                            y_offset,
                            width,
                            color,
                            false,
                            false,
                        )?;
                    }
                    object_layout.push(json!({
                        "page":p.page, "object_index":object_index, "bounds":bounds,
                        "size_points":scale, "pen_width_points":width,
                        "fit_scale":fit_scale, "specks_removed":removed,
                        "first_curve":first_curve, "end_curve_exclusive":first_new_curve + strokes.len(),
                    }));
                    if let Some(p) = progress {
                        p.tick();
                    }
                }
            }
        }
    }
    let overlap_report = layout::overlaps(&labeled_bounds, 12)?;
    let layout_report = json!({
        "bounds_coordinates":"page-local [min_x,min_y,max_x,max_y], excluding pen width",
        "object_index_base":1,
        "curve_index_base":0,
        "objects":object_layout,
        "overlaps":overlap_report,
        "specks_removed":specks_removed,
    });
    if let Some(p) = progress {
        p.phase("writing_note");
    }
    let id = library::artifact(config, |stage| {
        notability_note::append_ink_copy(&path, &stage.join("document.note"), &strokes, &title)?;
        if let Some(p) = progress {
            p.phase("exporting_pdf");
        }
        library::preview(stage)?;
        fs::write(
            stage.join("layout.json"),
            serde_json::to_vec(&layout_report)?,
        )?;
        fs::write(stage.join("title.txt"), &title)?;
        Ok(())
    })?;
    Ok(
        json!({"id":id,"title":title,"source":input.id,"source_mode":"native_ink_copy",
        "appended_strokes":strokes.len(),"copied_strokes":copied_paths,
        "specks_removed":specks_removed,"layout_recorded":true,"overlaps":overlap_report,
        "copied_stroke_fidelity":"Geometry, curve controls, color, width and highlighter; pressure/opacity variation is not copied.",
        "files":library::available(config,&id)}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copied_cubic_starts_at_relative_destination() {
        let stroke = SourceStroke {
            index: 1,
            start: [12.0, 24.0],
            width: 1.5,
            rgba: [0.0; 4],
            highlighter: false,
            dash: vec![],
            fill_rgba: None,
            segments: vec![
                SourceSegment {
                    end: [15.0, 27.0],
                    controls: None,
                },
                SourceSegment {
                    end: [20.0, 30.0],
                    controls: Some([[16.0, 28.0], [18.0, 29.0]]),
                },
            ],
        };
        assert_eq!(
            copy_points(&stroke, [10.0, 20.0], [100.0, 150.0]),
            vec![
                [102.0, 154.0],
                [103.0, 155.0],
                [104.0, 156.0],
                [105.0, 157.0],
                [106.0, 158.0],
                [108.0, 159.0],
                [110.0, 160.0]
            ]
        );
    }
}
