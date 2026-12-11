#[cfg(target_os = "macos")]
mod archive;
#[cfg(target_os = "macos")]
mod ink_inspect;
#[cfg(target_os = "macos")]
mod legacy;
#[cfg(target_os = "macos")]
mod math;
#[cfg(target_os = "macos")]
mod modern;
#[cfg(target_os = "macos")]
mod scene;

use std::path::{Path, PathBuf};

#[cfg(target_os = "macos")]
use anyhow::{Result, bail};

#[cfg(target_os = "macos")]
use archive::Bundle;

#[derive(Debug)]
pub struct Recording {
    pub name: String,
    pub path: PathBuf,
}

/// Extract only the requested one-based recording, without rendering the note.
#[cfg(target_os = "macos")]
pub fn extract_recording(input: &Path, scratch: &Path, number: usize) -> Result<(Recording, usize)> {
    Bundle::open(input, scratch)?.recording(number)
}

#[cfg(not(target_os = "macos"))]
pub fn extract_recording(_: &Path, _: &Path, _: usize) -> anyhow::Result<(Recording, usize)> {
    anyhow::bail!("Native Notability recording extraction requires macOS")
}

/// Read a native bundle, reconstruct visible pages and extract its recordings.
/// The caller owns the private scratch directory and the destination PDF.
#[cfg(target_os = "macos")]
pub fn convert(input: &Path, scratch: &Path, output: &Path) -> Result<Vec<Recording>> {
    let mut bundle = Bundle::open(input, scratch)?;
    let (scene, _) = decode_scene(&mut bundle)?;
    let recordings = bundle.recordings()?;
    scene.write(output)?;
    Ok(recordings)
}

#[cfg(not(target_os = "macos"))]
pub fn convert(_: &Path, _: &Path, _: &Path) -> anyhow::Result<Vec<Recording>> {
    anyhow::bail!("Native PDF rendering requires macOS Quartz")
}

#[cfg(target_os = "macos")]
fn decode_scene(bundle: &mut Bundle) -> Result<(scene::Scene, &'static str)> {
    match (bundle.session()?, bundle.has("noteBundle")) {
        (Some(session), false) => Ok((legacy::decode(bundle, &session)?, "legacy")),
        (None, true) => Ok((modern::decode(bundle)?, "modern")),
        _ => bail!("Expected one native Notability document in the archive"),
    }
}

/// Inspect bounded, visible ink geometry in the bundle's native page coordinate space.
/// The one-based page and optional [x, y, width, height] region use points from the top left.
/// The offset and limit count whole paths after region filtering; curves are never flattened.
/// Pressure information is exposed as the decoded relative width multiplier, when present.
#[cfg(target_os = "macos")]
pub fn inspect_ink(
    input: &Path,
    scratch: &Path,
    page: usize,
    region: Option<[f64; 4]>,
    offset: usize,
    limit: usize,
) -> Result<serde_json::Value> {
    ink_inspect::inspect(input, scratch, page, region, offset, limit)
}

#[cfg(not(target_os = "macos"))]
pub fn inspect_ink(
    _: &Path,
    _: &Path,
    _: usize,
    _: Option<[f64; 4]>,
    _: usize,
    _: usize,
) -> anyhow::Result<serde_json::Value> {
    anyhow::bail!("Native ink inspection requires macOS Quartz")
}

/// Return native page dimensions in points in document order.
#[cfg(target_os = "macos")]
pub fn note_page_sizes(input: &Path, scratch: &Path) -> Result<Vec<[f64; 2]>> {
    let mut bundle = Bundle::open(input, scratch)?;
    let (scene, _) = decode_scene(&mut bundle)?;
    Ok(scene.pages.into_iter().map(|p| p.size).collect())
}

#[cfg(not(target_os = "macos"))]
pub fn note_page_sizes(_: &Path, _: &Path) -> anyhow::Result<Vec<[f64; 2]>> {
    anyhow::bail!("Native page geometry requires macOS Quartz")
}
