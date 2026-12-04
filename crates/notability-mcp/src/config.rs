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

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ServerConfig {
    listen: Option<SocketAddr>,
    public_url: Option<String>,
    oauth: Option<OAuth>,
    #[serde(default)]
    browser_downloads: bool,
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
    pub assets: PathBuf,
    pub listen: Option<SocketAddr>,
    pub public_url: Option<String>,
    pub oauth: Option<OAuth>,
    pub browser_downloads: bool,
    pub handwriting: Models,
}

impl Config {
    pub fn read(path: &Path) -> Result<Self> {
        let path = path.canonicalize().context("Open notability-mcp config")?;
        let base = path
            .parent()
            .context("Configuration needs a parent directory")?;
        let file: FileConfig = toml::from_str(&fs::read_to_string(&path)?)
            .map_err(|error| anyhow::anyhow!("Invalid config: {}", error.message()))?;
        let library = Library::open(&base.join(file.library.root))?;
        let handwriting = Models::new(library.models, file.handwriting)?;
        Ok(Self {
            root: library.root,
            raw: library.raw,
            processed: library.processed,
            output: library.generated,
            assets: library.assets,
            public_url: file.mcp.public_url,
            listen: file.mcp.listen,
            oauth: file.mcp.oauth,
            browser_downloads: file.mcp.browser_downloads,
            handwriting,
        })
    }
}
