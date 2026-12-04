use std::{
    env, fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub root_dir: PathBuf,
    pub credential_root: Option<PathBuf>,
    #[serde(skip)]
    legacy_note_root: Option<PathBuf>,
    #[serde(default = "listen")]
    pub listen: SocketAddr,
    #[serde(default = "backup_user")]
    pub backup_user: String,
    #[serde(rename = "library_user", default, skip_serializing)]
    _retired_library_user: Option<String>,
    pub state_dir: PathBuf,
    #[serde(default = "parakeet")]
    pub parakeet_cli: PathBuf,
    #[serde(default = "ffmpeg")]
    pub ffmpeg: PathBuf,
    pub pdftotext: Option<PathBuf>,
    pub ocr_cli: Option<PathBuf>,
    // Read legacy configurations without using any Whisper settings.
    #[serde(rename = "whisper_model", default, skip_serializing)]
    _retired_whisper_model: Option<PathBuf>,
    #[serde(rename = "whisper_cli", default, skip_serializing)]
    _retired_whisper_cli: Option<PathBuf>,
    #[serde(rename = "language", default, skip_serializing)]
    _retired_language: Option<String>,
    #[serde(rename = "vad_model", default, skip_serializing)]
    _retired_vad_model: Option<PathBuf>,
    #[serde(default = "interval")]
    pub reconcile_seconds: u64,
    #[serde(default = "settle")]
    pub settle_seconds: u64,
    #[serde(default = "max_note")]
    pub max_note_mib: u64,
}

fn ffmpeg() -> PathBuf {
    "/opt/homebrew/bin/ffmpeg".into()
}
fn parakeet() -> PathBuf {
    env::var_os("HOME").map(PathBuf::from).unwrap_or_default()
        .join(".local/bin/notability-parakeet")
}
fn interval() -> u64 {
    300
}
fn settle() -> u64 {
    3
}
fn max_note() -> u64 {
    2048
}

pub fn default_path() -> PathBuf {
    PathBuf::from("library/notability-mcp.toml")
}

impl Config {
    pub fn read(path: &Path) -> Result<Self> {
        let path = path
            .canonicalize()
            .with_context(|| format!("Open config {}", path.display()))?;
        let input = fs::read_to_string(&path)?;
        let table: toml::Table = toml::from_str(&input)
            .map_err(|error| anyhow::anyhow!("Invalid config: {}", error.message()))?;
        let base = path.parent().context("Config must have a parent directory")?;
        let mut result: Self = match table.get("library") {
            Some(settings) => {
                let settings: notability_library::Settings = settings.clone().try_into()?;
                let mut ingest = match table.get("ingest") {
                    Some(value) => value.clone().try_into::<toml::Table>()?,
                    None => toml::Table::new(),
                };
                ensure!(
                    !ingest.contains_key("root_dir") && !ingest.contains_key("state_dir"),
                    "Set the managed directory with library.root"
                );
                let library = notability_library::Library::with_legacy_notes(
                    &base.join(settings.root),
                    settings.legacy_note_root.as_deref(),
                )?;
                if !ingest.contains_key("parakeet_cli") {
                    ingest.insert(
                        "parakeet_cli".into(),
                        toml::Value::try_from(library.state.join("bin/notability-parakeet"))?,
                    );
                }
                ingest.insert("root_dir".into(), toml::Value::try_from(library.root)?);
                ingest.insert("state_dir".into(), toml::Value::try_from(library.state)?);
                let mut config: Self = toml::Value::Table(ingest).try_into()?;
                config.legacy_note_root = settings.legacy_note_root;
                config
            }
            None => match table.get("ingest") {
                Some(ingest) => ingest.clone().try_into()?,
                None => toml::Value::Table(table).try_into()?,
            },
        };
        for item in [
            &mut result.root_dir,
            &mut result.state_dir,
        ]
        {
            if item.is_relative() {
                *item = base.join(&item);
            }
        }
        for tool in [&mut result.ffmpeg, &mut result.parakeet_cli]
            .into_iter().chain([&mut result.pdftotext, &mut result.ocr_cli].into_iter().flatten())
        {
            if tool.components().count() > 1 {
                *tool = base.join(&tool);
            }
        }
        ensure!(
            (15..=86_400).contains(&result.reconcile_seconds),
            "reconcile_seconds must be 15 through 86400"
        );
        ensure!(
            (1..=result.reconcile_seconds).contains(&result.settle_seconds),
            "settle_seconds must be positive and no larger than reconcile_seconds"
        );
        ensure!(
            (1..=8192).contains(&result.max_note_mib),
            "max_note_mib must be 1 through 8192"
        );
        if let Some(path) = &result.credential_root {
            ensure!(path.is_absolute() && path.canonicalize()? == *path,
                "WebDAV credential root must be an existing canonical path");
        }
        result.validate_user()?;
        ensure!(
            result.listen.ip().is_loopback(),
            "Use a loopback listen address behind an HTTPS proxy"
        );
        Ok(result)
    }

    pub fn validate_user(&self) -> Result<()> {
        let username = &self.backup_user;
        ensure!(
            (1..=64).contains(&username.len())
                && username
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.')),
            "Invalid WebDAV username"
        );
        Ok(())
    }

    pub fn new(
        root_dir: PathBuf,
        state_dir: PathBuf,
        listen: SocketAddr,
        backup_user: String,
    ) -> Self {
        Self {
            root_dir,
            credential_root: None,
            legacy_note_root: None,
            state_dir,
            listen,
            backup_user,
            _retired_library_user: None,
            ffmpeg: ffmpeg(),
            pdftotext: None,
            ocr_cli: None,
            parakeet_cli: parakeet(),
            _retired_whisper_model: None,
            _retired_whisper_cli: None,
            _retired_language: None,
            _retired_vad_model: None,
            reconcile_seconds: interval(),
            settle_seconds: settle(),
            max_note_mib: max_note(),
        }
    }

    pub fn source_dir(&self) -> PathBuf {
        match &self.legacy_note_root {
            Some(root) => root.join("Raw"),
            None => self.root_dir.join("notability"),
        }
    }
    pub fn processed_dir(&self) -> PathBuf {
        match &self.legacy_note_root {
            Some(root) => root.join("Processed"),
            None => self.root_dir.join("processed"),
        }
    }

    pub fn uses_legacy_note_layout(&self) -> bool {
        self.legacy_note_root.is_some()
    }

    pub fn keychain_root(&self) -> &Path {
        self.credential_root.as_deref()
            .or(self.legacy_note_root.as_deref())
            .unwrap_or(&self.root_dir)
    }

    pub fn reconcile(&self) -> Duration {
        Duration::from_secs(self.reconcile_seconds)
    }
    pub fn settle(&self) -> Duration {
        Duration::from_secs(self.settle_seconds)
    }
    pub fn size_limit(&self) -> u64 {
        self.max_note_mib * 1024 * 1024
    }

    pub fn identity(&self) -> String {
        format!(
            "folders-v1\n{}\n{}",
            self.source_dir().display(),
            self.processed_dir().display()
        )
    }
}

pub fn listen() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], 18765))
}
pub fn backup_user() -> String {
    "notability".to_owned()
}
