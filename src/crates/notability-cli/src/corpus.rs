use crate::archive::{Keyed, Note, strokes};
use crate::{
    plist::{Node, Tree},
    view,
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
};

fn find_notes(path: &Path, notes: &mut BTreeSet<PathBuf>) -> Result<()> {
    if path.is_dir() {
        for child in fs::read_dir(path)? {
            let child = child?;
            if !child.file_type()?.is_symlink() {
                find_notes(&child.path(), notes)?;
            }
        }
    } else if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("note"))
    {
        notes.insert(path.canonicalize()?);
    }
    Ok(())
}

pub fn prepare(roots: &[PathBuf], labeled: &[PathBuf], out: &Path) -> Result<Value> {
    ensure!(roots.iter().all(|r| r.exists()), "an input root is missing");
    let mut paths = BTreeSet::new();
    for root in roots {
        find_notes(root, &mut paths).with_context(|| format!("scan {}", root.display()))?;
    }
    ensure!(!paths.is_empty(), "no .note archives found");
    fs::create_dir(out)
        .with_context(|| format!("create new corpus directory {}", out.display()))?;
    fs::create_dir(out.join("sources"))?;
    let mut entries = Vec::new();
    let mut hashes = BTreeSet::new();
    let mut total_strokes = 0;
    let mut failures = 0;
    for path in paths {
        let sampling = path.components().any(|part| part.as_os_str() == "Sampling");
        let mut entry = json!({"path":path, "sampling":sampling});
        let result: Result<()> = (|| {
            let hash = ink_corpus::file_hash(&path)?;
            entry["sha256"] = json!(hash);
            if hashes.contains(&hash) {
                entry["status"] = json!("duplicate");
                return Ok(());
            }
            let mut note = Note::open(&path)?;
            let keyed = Keyed::open(&note.session)?;
            let mut layers = Vec::new();
            let mut count = 0;
            let mut points = 0;
            let mut shapes = 0;
            let mut shape_count = 0;
            let mut unplaced = 0;
            let pages = view::pages(&keyed);
            let stack_height = pages.last().map_or(0.0, |p| p.top + p.height);
            let root_spatial_index = keyed
                .rich_text()
                .and_then(|r| keyed.get(r, "Handwriting Overlay"))
                .and_then(|o| o.get("SpatialHash"))
                .and_then(Node::uid);
            for (layer, spatial) in keyed
                .objects
                .items()
                .enumerate()
                .filter(|(_, object)| keyed.class(*object) == Some("InkedSpatialHash"))
            {
                let ink = strokes(&keyed, spatial, layer)
                    .with_context(|| format!("spatial object {layer}"))?;
                let packed = keyed
                    .get(spatial, "shapes")
                    .and_then(Node::data)
                    .unwrap_or_default();
                let shape_bytes = packed.len();
                if !packed.is_empty() {
                    shape_count += Tree::parse(packed)?
                        .root()
                        .get("shapes")
                        .map_or(0, |s| s.items().count());
                }
                unplaced += ink
                    .iter()
                    .filter(|s| !s.points.iter().any(|p| p[1] >= 0.0 && p[1] <= stack_height))
                    .count();
                count += ink.len();
                points += ink.iter().map(|s| s.points.len()).sum::<usize>();
                shapes += shape_bytes;
                if !ink.is_empty() || shape_bytes > 0 {
                    layers.push(
                        json!({"object":layer,"strokes":ink,"shape_archive_bytes":shape_bytes}),
                    );
                }
            }
            let page_count = pages.len();
            let members = note.member_names();
            let mut extracted = json!({"sha256":hash,"declared_pages":page_count,"pages":pages,
                "root_spatial_index":root_spatial_index,"layers":layers});
            let manifests = members
                .iter()
                .filter(|p| p.rsplit('/').next() == Some("HandwritingSamplingManifest.json"))
                .collect::<Vec<_>>();
            ensure!(manifests.len() <= 1, "ambiguous Sampling manifest");
            if let Some(member) = manifests.first() {
                let prompts: Value = serde_json::from_slice(&note.member(member)?)?;
                extracted["prompt_manifest"] = prompts;
                entry["sampling_manifest"] = json!(true);
            }
            let mut file = BufWriter::new(File::create(
                out.join("sources").join(format!("{hash}.json")),
            )?);
            serde_json::to_writer(&mut file, &extracted)?;
            file.flush()?;
            hashes.insert(hash);
            entry["status"] = json!("parsed");
            entry["declared_pages"] = json!(page_count);
            entry["strokes"] = json!(count);
            entry["control_points"] = json!(points);
            entry["shape_archive_bytes"] = json!(shapes);
            entry["native_shapes"] = json!(shape_count);
            entry["strokes_outside_approximate_page_stack"] = json!(unplaced);
            total_strokes += count;
            Ok(())
        })();
        if let Err(error) = result {
            entry["status"] = json!("unresolved");
            entry["error"] = json!(format!("{error:#}"));
            failures += 1;
        }
        entries.push(entry);
    }
    let mut label_splits = BTreeMap::<String, usize>::new();
    let mut source_splits = BTreeMap::new();
    let mut unique_samples = BTreeSet::new();
    let mut all_samples = Vec::new();
    for input in labeled {
        for sample in ink_corpus::load(input)? {
            ensure!(
                matches!(sample.split.as_str(), "train" | "validation" | "test"),
                "invalid split for {}",
                sample.sample_id
            );
            if let Some(split) =
                source_splits.insert(sample.source_sha256.clone(), sample.split.clone())
            {
                ensure!(
                    split == sample.split,
                    "source {} crosses splits",
                    sample.source_sha256
                );
            }
            if unique_samples.insert(sample.sample_id.clone()) {
                *label_splits.entry(sample.split.clone()).or_default() += 1;
                all_samples.push(sample);
            }
        }
    }
    if !labeled.is_empty() {
        ink_corpus::audit(&all_samples)?;
        let mut file = BufWriter::new(File::create(out.join("labeled.jsonl"))?);
        for sample in all_samples {
            serde_json::to_writer(&mut file, &sample)?;
            writeln!(file)?;
        }
        file.flush()?;
    }
    let summary = json!({
        "format":2, "notes":entries.len(), "parsed":hashes.len(),
        "duplicates":entries.len()-hashes.len()-failures, "unresolved":failures,
        "strokes":total_strokes, "labeled":label_splits,
        "labeled_sources_also_in_backups":source_splits.keys().filter(|s| hashes.contains(*s)).count()
    });
    let report =
        json!({"summary":summary, "entries":entries, "labeled_source_splits":source_splits});
    ink_corpus::save(&out.join("manifest.json"), &report)?;
    ensure!(
        failures == 0,
        "{failures} unresolved archives. See {}",
        out.join("manifest.json").display()
    );
    Ok(summary)
}
