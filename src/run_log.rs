use std::{
    fmt,
    fs::{File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};

pub struct RunLog {
    file: File,
    path: PathBuf,
    quiet: bool,
}

impl RunLog {
    pub fn open(run: &Path, quiet: bool) -> Result<Self> {
        let path = run.join("train.log");
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("open {}", path.display()))?;
        Ok(Self { file, path, quiet })
    }

    pub fn line(&mut self, message: fmt::Arguments<'_>) -> Result<()> {
        self.write(message)?;
        if !self.quiet {
            // Disk logging should continue even if a terminal or pipe disconnects.
            let _ = writeln!(io::stderr().lock(), "{message}");
        }
        Ok(())
    }

    pub fn write(&mut self, message: fmt::Arguments<'_>) -> Result<()> {
        writeln!(self.file, "{message}").with_context(|| format!("write {}", self.path.display()))
    }
}
