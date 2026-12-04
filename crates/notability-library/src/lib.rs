use std::{
    fs,
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    pub root: PathBuf,
    pub legacy_note_root: Option<PathBuf>,
}

impl Default for Settings {
    fn default() -> Self {
        Self { root: ".".into(), legacy_note_root: None }
    }
}

pub struct Library {
    pub root: PathBuf,
    pub raw: PathBuf,
    pub processed: PathBuf,
    pub models: PathBuf,
    pub styles: PathBuf,
    pub assets: PathBuf,
    pub generated: PathBuf,
    pub state: PathBuf,
}

impl Library {
    pub fn open(root: &Path) -> Result<Self> {
        Self::with_legacy_notes(root, None)
    }

    pub fn with_legacy_notes(root: &Path, legacy: Option<&Path>) -> Result<Self> {
        private_dir(root, true)?;
        let root = root.canonicalize()?;
        let folder = |name| -> Result<PathBuf> {
            let path = root.join(name);
            private_dir(&path, true)?;
            ensure!(path.canonicalize()? == path, "Managed folder must not traverse a symlink: {}", path.display());
            Ok(path)
        };
        for (old, new) in [("Raw","notability"),("Models","ml"),("Training","ml/diffmath")] {
            if root.join(old).exists() && !root.join(new).exists() {
                anyhow::bail!("Legacy library detected; stop services and run tools/migrate-library.sh");
            }
        }
        let exports = folder("authoring/exports")?;
        folder("ml/scrawler")?;
        folder("ml/diffmath")?;
        folder("ml/parakeet")?;
        ensure!(!root.join("ml/models").exists() && !root.join("ml/downloads").exists(), "Run tools/migrate-library.sh to consolidate the ML directories");
        let (raw, processed) = match legacy {
            Some(legacy) => {
                ensure!(
                    legacy.is_absolute() && legacy.canonicalize()? == legacy
                        && !legacy.starts_with(&root) && !root.starts_with(legacy),
                    "Legacy note folder must be canonical and separate from the managed library"
                );
                let legacy_dir = |name: &str| -> Result<PathBuf> {
                    let path = legacy.join(name);
                    ensure!(
                        fs::symlink_metadata(&path)?.is_dir() && path.canonicalize()? == path,
                        "Legacy note folder is unavailable: {}", path.display()
                    );
                    Ok(path)
                };
                (legacy_dir("Raw")?, legacy_dir("Processed")?)
            }
            None => (folder("notability")?, folder("processed")?),
        };
        Ok(Self {
            raw,
            processed,
            models: folder("ml")?,
            styles: folder("ml/scrawler/styles")?,
            assets: folder("assets")?,
            generated: exports,
            state: folder("state")?,
            root,
        })
    }
}

fn private_dir(path: &Path, recursive: bool) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(recursive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error).with_context(|| format!("Create {}", path.display())),
    }
    ensure!(fs::symlink_metadata(path)?.is_dir(), "Expected a directory at {}", path.display());
    Ok(())
}

pub fn relative(path: &Path) -> Result<&Path> {
    ensure!(
        !path.as_os_str().is_empty() && path.components().all(|part| matches!(part, Component::Normal(_))),
        "Expected a relative library path"
    );
    Ok(path)
}

pub fn resolve(root: &Path, relative: &Path) -> Result<PathBuf> {
    ensure!(!relative.as_os_str().is_empty() && relative.components().all(|part| {
        matches!(part, Component::Normal(name) if !name.as_encoded_bytes().starts_with(b"."))
    }), "Invalid relative path");
    let path = root.join(relative);
    ensure!(path.canonicalize()? == path && path.is_file(), "File is unavailable");
    Ok(path)
}
