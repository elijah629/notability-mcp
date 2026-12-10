use std::{
    collections::BTreeMap,
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use notability_handwriting::{Models, Style};
use notability_library::{Library, Settings};
use serde::Deserialize;

#[derive(Deserialize)]
struct FileConfig {
    #[serde(default)]
    library: Settings,
    #[serde(default)]
    mcp: ServerConfig,
    #[serde(default)]
    handwriting: BTreeMap<String, Style>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AudioPaths {
    ffmpeg: Option<PathBuf>,
    whisper_cli: Option<PathBuf>,
    model: PathBuf,
    #[serde(default)]
    use_gpu: bool,
    #[serde(default)]
    default_backend: crate::audio::Backend,
    parakeet_cli: Option<PathBuf>,
    parakeet_models_dir: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ServerConfig {
    listen: Option<SocketAddr>,
    public_url: Option<String>,
    oauth: Option<OAuth>,
    #[serde(default)]
    browser_downloads: bool,
    #[serde(default)]
    warm_models: bool,
    transcription: Option<AudioPaths>,
    #[serde(default = "default_retention")]
    export_retention_seconds: u64,
    #[serde(default)]
    upload_hosts: Vec<String>,
}

fn default_retention() -> u64 { 86_400 }
impl Default for ServerConfig {
    fn default() -> Self { Self { listen: None, public_url: None, oauth: None, browser_downloads: false, warm_models: false, transcription: None, export_retention_seconds: default_retention(), upload_hosts: Vec::new() } }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OAuth {
    pub issuer: String,
    pub introspection_url: String,
    pub client_id: String,
    pub secret_env: String,
    pub subjects: Vec<String>,
}

pub struct Config {
    pub root: PathBuf,
    pub raw: PathBuf,
    pub processed: PathBuf,
    pub output: PathBuf,
    pub index: PathBuf,
    pub export_retention_seconds: u64,
    pub upload_hosts: Vec<String>,
    pub assets: PathBuf,
    pub listen: Option<SocketAddr>,
    pub public_url: Option<String>,
    pub oauth: Option<OAuth>,
    pub browser_downloads: bool,
    pub warm_models: bool,
    pub handwriting: Models,
    pub audio: Option<crate::audio::Engine>,
}

impl Config {
    pub fn read(path: &Path) -> Result<Self> {
        let path = path.canonicalize().context("Open notability-mcp config")?;
        let base = path
            .parent()
            .context("Configuration needs a parent directory")?;
        let file: FileConfig = toml::from_str(&fs::read_to_string(&path)?)
            .map_err(|error| anyhow::anyhow!("Invalid config: {}", error.message()))?;
        let library = Library::with_legacy_notes(
            &base.join(file.library.root),
            file.library.legacy_note_root.as_deref(),
        )?;
        anyhow::ensure!((3600..=604800).contains(&file.mcp.export_retention_seconds), "Export retention must be 1 hour to 7 days");
        let audio = file.mcp.transcription.map(|paths| {
            let resolve = |path: PathBuf| {
                if path.components().count() == 1 { path } else { base.join(path) }
            };
            crate::audio::Engine {
                ffmpeg: resolve(paths.ffmpeg.unwrap_or_else(|| "ffmpeg".into())),
                whisper: resolve(paths.whisper_cli.unwrap_or_else(|| "whisper-cli".into())),
                model: base.join(paths.model),
                use_gpu: paths.use_gpu,
                default_backend: paths.default_backend,
                parakeet: paths.parakeet_cli.map(resolve),
                parakeet_models: paths.parakeet_models_dir.map(|path| base.join(path))
                    .unwrap_or_else(|| library.models.clone()),
            }
        });
        let handwriting = Models::new(library.models, library.styles, file.handwriting)?;
        Ok(Self {
            root: library.root,
            raw: library.raw,
            processed: library.processed,
            output: library.generated,
            index: library.state.join("search.sqlite3"),
            export_retention_seconds: file.mcp.export_retention_seconds,
            upload_hosts: file.mcp.upload_hosts,
            assets: library.assets,
            public_url: file.mcp.public_url,
            listen: file.mcp.listen,
            oauth: file.mcp.oauth,
            browser_downloads: file.mcp.browser_downloads,
            warm_models: file.mcp.warm_models,
            handwriting,
            audio,
        })
    }
}
