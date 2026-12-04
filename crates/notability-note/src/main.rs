use std::{fs, path::PathBuf};

use anyhow::{Context, Result, bail};
use clap::Parser;

#[derive(Parser)]
#[command(about = "Build an editable native .note from a local JSON document")]
struct Cli {
    document: PathBuf,
    output: PathBuf,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let document = cli.document.canonicalize().context("Open document spec")?;
    let assets = document.parent().context("Document must have a parent")?;
    let spec = serde_json::from_reader(fs::File::open(&document)?)?;
    notability_note::make(
        &spec,
        &cli.output,
        |path| Ok(assets.join(path)),
        |_, _, _, _| bail!("Use stroke objects or configure model-driven ink in notability-mcp"),
    )
}
