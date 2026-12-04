use crate::{config::Config, library};
use anyhow::{Context, Result, ensure};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

#[derive(Deserialize, JsonSchema)]
pub struct MoveInk {
    /// Existing generated native export ID. This input remains unchanged.
    pub id: String,
    /// Optional title for the new revised copy.
    pub title: Option<String>,
    pub moves: Vec<MoveGroup>,
}

#[derive(Deserialize, JsonSchema)]
pub struct MoveGroup {
    /// One-based native page index.
    pub page: usize,
    /// Use native_curve_index from inspect_ink, not the visible path index.
    pub native_curve_indices: Vec<usize>,
    /// Translation [dx,dy], in page-local points. All selected ink moves together.
    pub delta: [f32; 2],
    /// Optional source rectangle [x,y,w,h] from inspect_ink to narrow the search.
    pub region: Option<[f64; 4]>,
}

pub fn translate(config: &Config, input: MoveInk) -> Result<Value> {
    ensure!(
        (1..=48).contains(&input.moves.len()),
        "Provide 1 to 48 movement groups"
    );
    let count: usize = input
        .moves
        .iter()
        .map(|m| m.native_curve_indices.len())
        .sum();
    ensure!(
        (1..=500).contains(&count),
        "Move at most 500 selected strokes at a time"
    );
    let (source, _) = library::file(config, &input.id, "generated")?;
    let boxes = tempfile::tempdir()?;
    let pages = notability_render::note_page_sizes(&source, boxes.path())?;
    let mut plan = BTreeMap::new();
    for group in input.moves {
        let page_index = group
            .page
            .checked_sub(1)
            .context("Page numbers start at 1")?;
        let &[w, h] = pages.get(page_index).context("Page is outside the note")?;
        let [dx, dy] = group.delta;
        ensure!(
            dx.is_finite() && dy.is_finite(),
            "Translation must be finite"
        );
        let mut wanted: BTreeSet<_> = group.native_curve_indices.iter().copied().collect();
        ensure!(
            !wanted.is_empty() && wanted.len() == group.native_curve_indices.len(),
            "Select distinct native curve indices in every group"
        );
        let mut offset = 0;
        for _ in 0..32 {
            let frame = tempfile::tempdir_in(boxes.path())?;
            let inspect = notability_render::inspect_ink(
                &source,
                frame.path(),
                group.page,
                group.region,
                offset,
                64,
            )?;
            for item in inspect["strokes"].as_array().into_iter().flatten().chain(
                inspect["oversized_paths_omitted"]
                    .as_array()
                    .into_iter()
                    .flatten(),
            ) {
                let Some(index) = item["native_curve_index"]
                    .as_u64()
                    .and_then(|i| usize::try_from(i).ok())
                else {
                    continue;
                };
                if !wanted.remove(&index) {
                    continue;
                }
                let [l, t, r, b]: [f64; 4] = serde_json::from_value(item["bounds"].clone())?;
                let dx0 = f64::from(dx);
                let dy0 = f64::from(dy);
                ensure!(
                    l >= 0.0 && t >= 0.0 && r <= w && b <= h,
                    "Selected stroke already spans beyond page bounds; choose a self-contained stroke"
                );
                ensure!(
                    l + dx0 >= 0.0 && t + dy0 >= 0.0 && r + dx0 <= w && b + dy0 <= h,
                    "Move would place ink outside page {}",
                    group.page
                );
                ensure!(
                    plan.insert(index, (dx, dy)).is_none(),
                    "A native curve can only be moved once per edit"
                );
            }
            if wanted.is_empty() {
                break;
            }
            let Some(next) = inspect["next_offset"]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
            else {
                break;
            };
            ensure!(next > offset, "Invalid native ink offset");
            offset = next;
        }
        ensure!(
            wanted.is_empty(),
            "Some native curves were not on the selected page. Re-inspect a smaller region."
        );
    }
    let title = input.title.unwrap_or_else(|| {
        config
            .output
            .join(&input.id)
            .join("title.txt")
            .as_path()
            .try_exists()
            .ok()
            .filter(|v| *v)
            .and_then(|_| fs::read_to_string(config.output.join(&input.id).join("title.txt")).ok())
            .map(|s| {
                format!(
                    "{} (Revised)",
                    s.trim().chars().take(140).collect::<String>()
                )
            })
            .unwrap_or_else(|| "Notability (Revised)".into())
    });
    ensure!(
        !title.trim().is_empty()
            && title.chars().count() <= 160
            && !title
                .chars()
                .any(|c| c.is_control() || matches!(c, '/' | '\\')),
        "Provide a safe title"
    );
    let moves: Vec<_> = plan.into_iter().map(|(i, (x, y))| (i, x, y)).collect();
    let id = library::artifact(config, |dir| {
        notability_note::move_ink_copy(&source, &dir.join("document.note"), &moves, &title)?;
        library::preview(dir)?;
        fs::write(dir.join("title.txt"), &title)?;
        Ok(())
    })?;
    Ok(
        json!({"id":id,"title":title,"source":input.id,"source_mode":"native_stroke_move",
        "moved_strokes":moves.len(),"files":library::available(config,&id)}),
    )
}

#[derive(Deserialize, JsonSchema)]
pub struct InspectLayout {
    /// Export ID returned by write_on_note.
    pub id: String,
    /// Optional one-based page index.
    pub page: Option<usize>,
}

pub fn inspect_layout(config: &Config, input: InspectLayout) -> Result<Value> {
    library::file(config, &input.id, "generated")?;
    let path = library::resolve(&config.output, &Path::new(&input.id).join("layout.json"))
        .context("No layout report on this older export. Use inspect_ink to identify its paths.")?;
    ensure!(
        path.metadata()?.len() <= 128 * 1024,
        "Layout report exceeds limit"
    );
    let mut report: Value = serde_json::from_slice(&fs::read(path)?)?;
    if let Some(page) = input.page {
        ensure!(page >= 1, "Page numbers start at 1");
        if let Some(groups) = report["objects"].as_array_mut() {
            groups.retain(|group| group["page"].as_u64() == Some(page as u64));
        }
        if let Some(findings) = report["overlaps"]["findings"].as_array_mut() {
            findings.retain(|finding| finding["page"].as_u64() == Some(page as u64));
        }
    }
    Ok(report)
}
