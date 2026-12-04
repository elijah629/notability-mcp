#[cfg(target_os = "macos")]
mod archive;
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

/// Read a native bundle, reconstruct visible pages and extract its recordings.
/// The caller owns the private scratch directory and the destination PDF.
#[cfg(target_os = "macos")]
pub fn convert(input: &Path, scratch: &Path, output: &Path) -> Result<Vec<Recording>> {
    let mut bundle = Bundle::open(input, scratch)?;
    let scene = match (bundle.session()?, bundle.has("noteBundle")) {
        (Some(session), false) => legacy::decode(&mut bundle, &session)?,
        (None, true) => modern::decode(&mut bundle)?,
        _ => bail!("Expected one native Notability document in the archive"),
    };
    let recordings = bundle.recordings()?;
    scene.write(output)?;
    Ok(recordings)
}

#[cfg(not(target_os = "macos"))]
pub fn convert(_: &Path, _: &Path, _: &Path) -> anyhow::Result<Vec<Recording>> {
    anyhow::bail!("Native PDF rendering requires macOS Quartz")
}
