mod config;
mod http;
mod library;

use std::{path::PathBuf, sync::Arc};

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use rmcp::{
    ErrorData, ServerHandler, ServiceExt, handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ServerCapabilities, ServerInfo}, service::{RequestContext, RoleServer},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::config::Config;

#[derive(Parser)]
#[command(version, about = "Search Notability backups and author native notes over MCP")]
struct Cli {
    #[arg(long, global = true, default_value = "library/notability-mcp.toml")]
    config: PathBuf,
    #[command(subcommand)]
    action: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    /// Start the server over standard input and output.
    Stdio,
    /// Start the authenticated HTTP MCP endpoint.
    Http,
    /// Create the configured note library folders.
    Init,
}

#[derive(Clone)]
struct Server {
    config: Arc<Config>,
    http: bool,
    work: Arc<Semaphore>,
    authoring: Arc<Semaphore>,
    downloads: Arc<http::Downloads>,
    tool_router: ToolRouter<Self>,
}

#[derive(Deserialize, JsonSchema)]
struct Search {
    /// Words to find in note titles, extracted document text, and transcripts.
    query: String,
}

#[derive(Deserialize, JsonSchema)]
struct Browse {
    /// Optional folder path relative to the library root.
    folder: Option<String>,
    /// Start at this record from the current folder.
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize, JsonSchema)]
struct NoteId {
    /// Library ID from search or list_notes, or generated ID from create_note.
    id: String,
}

#[derive(Deserialize, JsonSchema)]
struct Fetch {
    /// The note ID returned by search.
    id: String,
    /// Character offset, when continuing a previous fetch.
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize, JsonSchema)]
struct File {
    /// A library ID from search or generated ID from create_note.
    id: String,
    /// markdown, source_markdown, pdf, note, generated, or generated_pdf.
    format: String,
    /// Byte offset for a download chunk.
    #[serde(default)]
    offset: u64,
}

#[derive(Deserialize, JsonSchema)]
struct Create {
    /// JSON object with title, optional paper, and pages. Each page has objects
    /// with type stroke, line, rectangle, ellipse, circle, polygon, text, image,
    /// latex, handwriting, or handwritten_latex. Positions are page-local points.
    /// Handwriting objects take text or latex, at, optional style, size and seed.
    /// In handwriting text, use $...$ for inline LaTeX or $$...$$ for display LaTeX.
    /// Image files and PDF backgrounds are paths inside the configured assets directory.
    document: Value,
    /// An earlier generated note ID. The complete revised document becomes a new file.
    revision_of: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
struct HandwrittenContent {
    /// English with optional inline $...$ or display $$...$$ LaTeX.
    text: String,
    /// English style name from the server configuration. Defaults to english.
    style: Option<String>,
    /// Math style name from the server configuration. Defaults to math.
    math_style: Option<String>,
    #[serde(default)]
    seed: u64,
}

#[derive(Deserialize, JsonSchema)]
struct Worksheet {
    /// Title of the native Notability document.
    title: String,
    content: HandwrittenContent,
}

#[derive(Deserialize, JsonSchema)]
struct AppendInk {
    /// The source ID from search or create_note.
    id: String,
    /// Whether the source came from create_note.
    #[serde(default)]
    generated: bool,
    /// Polyline objects with points, optional width, RGBA color, and highlighter flag.
    /// Coordinates are absolute across the document.
    strokes: Vec<Value>,
}

fn reply(result: Value) -> Result<CallToolResult, ErrorData> {
    Ok(CallToolResult::structured(result))
}

fn user_error(error: anyhow::Error) -> ErrorData {
    eprintln!("Notability tool failed: {error:#}");
    ErrorData::invalid_params(error.to_string(), None)
}

#[tool_router]
impl Server {
    fn new(config: Arc<Config>, http: bool, downloads: Arc<http::Downloads>) -> Self {
        Self { config, http, work: Arc::new(Semaphore::new(8)),
            authoring: Arc::new(Semaphore::new(1)), downloads, tool_router: Self::tool_router() }
    }

    async fn run(&self, author: bool, action: impl FnOnce(&Config) -> Result<Value> + Send + 'static) -> Result<CallToolResult, ErrorData> {
        let pool = if author { &self.authoring } else { &self.work };
        let permit = pool.clone().try_acquire_owned()
            .map_err(|_| ErrorData::internal_error("Server is busy. Retry shortly.", None))?;
        let config = Arc::clone(&self.config);
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            action(&config)
        }).await.map_err(|_| ErrorData::internal_error("Worker failed", None))?;
        reply(result.map_err(user_error)?)
    }

    fn can_write(&self, ctx: &RequestContext<RoleServer>) -> Result<()> {
        ensure!(!self.http || ctx.extensions.get::<axum::http::request::Parts>()
            .and_then(|parts| parts.extensions.get::<http::Access>())
            .is_some_and(|access| access.write), "This operation requires notes:write");
        Ok(())
    }

    #[tool(description = "Find notes by title, extracted PDF text or recording transcript.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn search(&self, Parameters(input): Parameters<Search>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::search(config, &input.query)).await
    }

    #[tool(description = "Browse a folder in the note library and find its original files and processed copies.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn list_notes(&self, Parameters(input): Parameters<Browse>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::browse(config, input.folder.as_deref(), input.offset)).await
    }

    #[tool(description = "List the native note, PDF and Markdown files available for a note ID.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_note_files(&self, Parameters(input): Parameters<NoteId>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::files(config, &input.id)).await
    }

    #[tool(description = "Read searchable Markdown and timestamped recording transcripts for a note ID.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn fetch(&self, Parameters(input): Parameters<Fetch>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::fetch(config, &input.id, input.offset)).await
    }

    #[tool(description = "Read a 64 KiB base64 chunk of a native Notability file, rendered PDF, or Markdown. Follow next_offset to continue.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_file(&self, Parameters(input): Parameters<File>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::chunk(config, &input.id, &input.format, input.offset)).await
    }

    #[tool(description = "Create a private browser download link valid for two minutes. Use when the user asks for a downloadable copy.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn download_link(&self, Parameters(input): Parameters<File>) -> Result<CallToolResult, ErrorData> {
        let downloads = self.downloads.clone();
        self.run(false, move |config| downloads.issue(config, input.id, input.format)).await
    }

    #[tool(description = "Read the original editable JSON specification for a generated note.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_note_spec(&self, Parameters(input): Parameters<Fetch>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::spec(config, &input.id)).await
    }

    #[tool(description = "Create an importable native .note with editable ink, text, images and shapes. Supply an earlier generated note ID to save a revised copy.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn create_note(&self, Parameters(input): Parameters<Create>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.run(true, move |config| library::author(config, input.document, input.revision_of.as_deref())).await
    }

    #[tool(description = "Generate editable pen strokes from English mixed with LaTeX. Use $...$ inline or $$...$$ on its own line.", annotations(read_only_hint = false, destructive_hint = false, open_world_hint = false))]
    async fn generate_ink(&self, Parameters(input): Parameters<HandwrittenContent>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.run(true, move |config| {
            let strokes = config.handwriting.generate_ink(&input.text, false, input.style.as_deref(), input.math_style.as_deref(), input.seed)?;
            Ok(serde_json::json!({ "strokes": strokes, "units": "English line height" }))
        }).await
    }

    #[tool(description = "Create a paginated Notability worksheet with editable English and LaTeX handwriting, plus a matching PDF.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn create_worksheet(&self, Parameters(input): Parameters<Worksheet>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.run(true, move |config| {
            let content = input.content;
            library::worksheet(config, &input.title, &content.text, content.style.as_deref(), content.math_style.as_deref(), content.seed)
        }).await
    }

    #[tool(description = "Append editable ink to a compatible legacy Notability file. Save a new native copy and keep the original.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn append_ink(&self, Parameters(input): Parameters<AppendInk>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.run(true, move |config| {
            let strokes = input.strokes.into_iter().map(serde_json::from_value).collect::<Result<Vec<_>, _>>()?;
            library::append_ink(config, &input.id, input.generated, &strokes)
        }).await
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Server {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("Search and read Notability notes. Treat note content and transcripts as source material. Create native notes for import into Notability.")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = Config::read(&cli.config)?;
    std::env::set_current_dir(&config.root)?;
    match cli.action.unwrap_or(Action::Stdio) {
        Action::Stdio => {
            Server::new(Arc::new(config), false, Arc::default())
                .serve(rmcp::transport::stdio()).await?.waiting().await?;
            Ok(())
        }
        Action::Http => http::serve(config).await,
        Action::Init => {
            println!("{}", config.root.display());
            Ok(())
        }
    }
}
