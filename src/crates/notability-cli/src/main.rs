mod archive;
mod corpus;
mod handwriting;
mod plist;
mod view;
mod writer;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use std::{
    fs,
    io::Write,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Parser)]
#[command(
    about = "Create and view native Notability notes and train local handwriting",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Construct an editable .note from a JSON document specification.
    Make {
        #[arg(long)]
        spec: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        model: Option<PathBuf>,
    },
    /// Render every page into a local HTML index and standalone SVGs.
    View {
        note: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Extract vector ink and audit every supplied native backup.
    Prepare {
        #[arg(long, required = true)]
        source: Vec<PathBuf>,
        #[arg(long)]
        labeled: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Show writing captured in Sampling cells for independent visual review.
    Review {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Train the CPU cubic-variation network and publish a local model.
    Train {
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, requires = "review")]
        candidates: PathBuf,
        #[arg(long, required = true)]
        review: Vec<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Write a standalone SVG proof using a trained decoder.
    Draw {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, conflicts_with = "latex", required_unless_present = "latex")]
        text: Option<String>,
        #[arg(long, conflicts_with = "text", required_unless_present = "text")]
        latex: Option<String>,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        out: PathBuf,
    },
}

fn main() -> Result<()> {
    let output = match Cli::parse().command {
        Command::Make { spec, out, model } => {
            writer::make(&spec, &out, model.as_deref())?;
            serde_json::json!({"note":out})
        }
        Command::View { note, out } => view::view(&note, &out)?,
        Command::Prepare {
            source,
            labeled,
            out,
        } => corpus::prepare(&source, &labeled, &out)?,
        Command::Review { corpus, out } => handwriting::review(&corpus, &out)?,
        Command::Train {
            corpus,
            candidates,
            review,
            out,
        } => handwriting::train(&corpus, Some(&candidates), &review, &out)?,
        Command::Draw {
            model,
            text,
            latex,
            seed,
            out,
        } => {
            ensure!(
                out.extension().is_some_and(|v| v == "svg"),
                "drawing output must end in .svg"
            );
            let seed = match seed {
                Some(seed) => seed,
                None => SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos() as u64,
            };
            let math = latex.is_some();
            let drawing =
                handwriting::Model::load(&model)?.draw(&text.or(latex).unwrap(), math, seed)?;
            let svg = ink_layout::svg(&drawing)?;
            fs::File::options()
                .write(true)
                .create_new(true)
                .open(&out)?
                .write_all(svg.as_bytes())?;
            serde_json::json!({"drawing":out,"seed":seed})
        }
    };
    println!("{}", serde_json::to_string_pretty(&output)?);
    Ok(())
}
