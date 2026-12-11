mod config;
mod http;
mod library;
mod index;
mod upload;
mod jobs;
mod warmup;
mod native;
mod layout;
mod ink_move;

use std::{path::PathBuf, sync::Arc};

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use notability_transcription as audio;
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
    transcription: Arc<Semaphore>,
    downloads: Arc<http::Downloads>,
    boot: String,
    warmup: warmup::Warmup,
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
struct TranscribeAudio {
    #[serde(flatten)]
    options: audio::Options,
    /// One uploaded audio or video file; only the first audio track is transcribed.
    file: upload::Attachment,
}

#[derive(Deserialize, JsonSchema)]
struct TranscribeNoteRecording {
    /// Synced native note ID returned by search or list_notes.
    id: String,
    /// One-based recording number in the note. Defaults to the first.
    recording: Option<usize>,
    #[serde(flatten)]
    options: audio::Options,
}

enum TranscriptionSource {
    Upload(upload::Attachment),
    Note { id: String, number: usize },
}

#[derive(Deserialize, JsonSchema)]
struct TranscriptionPage {
    /// Job ID returned by transcribe_audio or transcribe_note_recording.
    id: String,
    /// Segment offset from next_offset. Omit on the first request.
    #[serde(default)]
    offset: usize,
}

#[derive(Deserialize, JsonSchema)]
struct Create {
    /// JSON object with title, optional paper, and pages. Each page has objects
    /// with type stroke, line, rectangle, ellipse, circle, polygon, text, image,
    /// latex, handwriting, or handwritten_latex. Positions are page-local points.
    /// Handwriting objects take text or latex, at, and optional style, size, width and seed.
    /// Text and math default to the same 18-point nominal size and 0.92-point pen.
    /// In handwriting text, use $...$ for inline LaTeX or $$...$$ for display LaTeX.
    /// Image files and PDF backgrounds are paths inside the configured assets directory.
    document: notability_note::Document,
    /// Optional library note ID whose rendered PDF becomes the background. This creates a PDF-based copy, not an editable copy of original objects. Supply one page entry per desired original page.
    source_pdf: Option<String>,
    /// Optional client-uploaded PDF. Mutually exclusive with source_pdf.
    file: Option<upload::Attachment>,
    /// Return a job ID and report progress via get_job. Defaults to background for four or more handwriting objects.
    background: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
struct HandwrittenContent {
    /// English with optional inline $...$ or display $$...$$ LaTeX.
    text: String,
    /// English style name from the server configuration. Defaults to english.
    style: Option<String>,
    /// Math style name from the server configuration. Defaults to math.
    math_style: Option<String>,
    /// Optional base seed. Omit for a random request; each equation and text segment uses a distinct derived seed.
    seed: Option<u64>,
}

#[derive(Deserialize, JsonSchema)]
struct Worksheet {
    /// Title of the native Notability document.
    title: String,
    content: HandwrittenContent,
    /// Return a job ID and report progress via get_job. Defaults to background for four or more handwriting segments.
    background: Option<bool>,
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

#[derive(Deserialize, JsonSchema)]
struct Inspect {
    /// A synced note, generated export, or temporary import ID.
    id: Option<String>,
    /// Optional client-uploaded PDF.
    file: Option<upload::Attachment>,
    /// One-based page number.
    #[serde(default = "first_page")]
    page: usize,
}
fn advance_transcription(progress: &mut jobs::Progress) { progress.phase("transcribing_audio"); }

fn first_page() -> usize { 1 }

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
        let maintenance = Arc::downgrade(&config);
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(std::time::Duration::from_secs(30)).await;
                let Some(config) = maintenance.upgrade() else { break };
                let result = tokio::task::spawn_blocking(move || -> Result<()> { index::refresh(&config)?; library::cleanup(&config) }).await;
                if let Ok(Err(error)) = result { eprintln!("Library maintenance failed: {error:#}"); }
            }
        });
        let mut tool_router = Self::tool_router();
        for name in ["compose_document", "inspect_document", "transcribe_audio"] {
            if let Some(route) = tool_router.map.get_mut(name) {
                let mut meta = rmcp::model::Meta::new();
                meta.insert("openai/fileParams".into(), serde_json::json!(["file"]));
                route.attr.meta = Some(meta);
            }
        }
        if config.audio.is_none() {
            for name in ["transcribe_audio", "transcribe_note_recording", "get_transcription"] {
                tool_router.map.remove(name);
            }
        } else if !cfg!(target_os = "macos") {
            tool_router.map.remove("transcribe_note_recording");
        }
        let boot = format!("{}-{:?}", std::process::id(), std::time::SystemTime::now());
        let authoring = Arc::new(Semaphore::new(1));
        let warmup = warmup::Warmup::start(config.clone(), authoring.clone());
        Self { config, http, boot, work: Arc::new(Semaphore::new(8)),
            authoring, transcription: Arc::new(Semaphore::new(1)), downloads, warmup, tool_router }
    }

    fn authoring_busy(&self) -> ErrorData {
        let message = if self.warmup.is_warming() {
            "Handwriting models are warming up after startup. Check model_status before retrying."
        } else {
            "Authoring is busy; retry shortly."
        };
        ErrorData::internal_error(message, None)
    }

    #[tool(description = "Check whether the default Scrawler and DiffMath handwriting models have finished prewarming, with measured startup times. A warm model stays loaded until the MCP process stops.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn model_status(&self) -> Result<CallToolResult, ErrorData> {
        reply(self.warmup.snapshot())
    }

    async fn run(&self, author: bool, action: impl FnOnce(&Config) -> Result<Value> + Send + 'static) -> Result<CallToolResult, ErrorData> {
        let pool = if author { &self.authoring } else { &self.work };
        let permit = pool.clone().try_acquire_owned()
            .map_err(|_| if author { self.authoring_busy() } else { ErrorData::internal_error("Server is busy. Retry shortly.", None) })?;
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

    #[tool(description = "Start local transcription of an uploaded audio/video file. Streams long recordings without a duration cap; upload limit is 64 MiB. Poll get_transcription with the returned ID, then follow next_offset for the complete transcript.", annotations(read_only_hint = false, destructive_hint = false, open_world_hint = false))]
    async fn transcribe_audio(&self, Parameters(input): Parameters<TranscribeAudio>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.start_transcription(TranscriptionSource::Upload(input.file), input.options)
    }

    #[tool(description = "Transcribe a recording embedded in a synced Notability note using the same local engine as uploaded audio. Read the note ID from search/list_notes. Does not modify the note or its indexed transcript. Poll get_transcription with the returned job ID.", annotations(read_only_hint = false, destructive_hint = false, open_world_hint = false))]
    async fn transcribe_note_recording(&self, Parameters(input): Parameters<TranscribeNoteRecording>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let number = input.recording.unwrap_or(1);
        if number == 0 { return Err(ErrorData::invalid_params("Recording numbers start at one", None)); }
        self.start_transcription(TranscriptionSource::Note { id: input.id, number }, input.options)
    }

    fn start_transcription(&self, source: TranscriptionSource, options: audio::Options) -> Result<CallToolResult, ErrorData> {
        let config = self.config.clone();
        let permit = self.transcription.clone().try_acquire_owned()
            .map_err(|_| ErrorData::internal_error("Transcription is busy; retry shortly.", None))?;
        if config.audio.is_none() { return Err(ErrorData::internal_error("Transcription is disabled", None)); }
        let mut progress = jobs::Progress::start_tagged(&config, &self.boot, 0, "transcription").map_err(user_error)?;
        let accepted = progress.accepted();
        tokio::spawn(async move {
            let _permit = permit;
            let result = async {
                let engine = config.audio.as_ref().context("Transcription is disabled")?;
                match source {
                    TranscriptionSource::Upload(attachment) => {
                        progress.phase("downloading_audio");
                        let file = upload::fetch(&config, attachment).await?;
                        advance_transcription(&mut progress);
                        Ok(serde_json::to_value(engine.transcribe(file.path(), options).await?)?)
                    }
                    TranscriptionSource::Note { id, number } => {
                        progress.phase("extracting_recording");
                        let note = library::file(&config, &id, "note")?.0;
                        let (directory, recording, count) = tokio::task::spawn_blocking(move || -> Result<_> {
                            let directory = tempfile::tempdir()?;
                            let (recording, count) = notability_render::extract_recording(&note, directory.path(), number)?;
                            Ok((directory, recording, count))
                        }).await??;
                        advance_transcription(&mut progress);
                        let mut value = serde_json::to_value(engine.transcribe(&recording.path, options).await?)?;
                        value["recording"] = serde_json::json!({"note_id": id, "number": number, "count": count, "file_name": recording.name});
                        drop(directory);
                        Ok(value)
                    }
                }
            }.await;
            if let Err(error) = progress.finish(result) { eprintln!("Could not record transcription result: {error:#}"); }
        });
        reply(accepted)
    }

    #[tool(description = "Read status and timestamped pages for an upload or note recording transcription job. Wait poll_after_seconds while pending; when completed follow next_offset to read all text. Speaker values are optional channel labels, not identities.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_transcription(&self, Parameters(input): Parameters<TranscriptionPage>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let boot = self.boot.clone();
        self.run(false, move |config| {
            let mut job = jobs::get(config, &input.id, &boot)?;
            ensure!(job["kind"] == "transcription", "Not a transcription job");
            if job["status"] == "completed" {
                let result = &mut job["result"];
                let all = result["segments"].take();
                let all = all.as_array().context("Missing transcript segments")?;
                let start = input.offset.min(all.len());
                let mut end = start;
                let mut chars = 0;
                while end < all.len() {
                    chars += all[end]["text"].as_str().unwrap_or("").len();
                    if chars > 10_000 && end > start { break; }
                    end += 1;
                }
                let page = &all[start..end];
                result["text"] = serde_json::json!(page.iter().filter_map(|s| s["text"].as_str()).collect::<Vec<_>>().join(" "));
                result["segments"] = serde_json::json!(page);
                result["next_offset"] = serde_json::json!((end < all.len()).then_some(end));
                result["total_segments"] = serde_json::json!(all.len());
            }
            Ok(job)
        }).await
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
    async fn get_files(&self, Parameters(input): Parameters<NoteId>) -> Result<CallToolResult, ErrorData> {
        let downloads = self.downloads.clone();
        self.run(false, move |config| downloads.with_links(config, library::files(config, &input.id)?)).await
    }

    #[tool(description = "Read searchable Markdown and timestamped recording transcripts for a note ID.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn fetch(&self, Parameters(input): Parameters<Fetch>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::fetch(config, &input.id, input.offset)).await
    }

    #[tool(description = "Read a 64 KiB base64 chunk of a native Notability file, rendered PDF, or Markdown. Follow next_offset to continue.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_file(&self, Parameters(input): Parameters<File>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| library::chunk(config, &input.id, &input.format, input.offset)).await
    }

    #[tool(description = "Create an expiring private browser download link. Use when the user asks for a downloadable copy.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn download_link(&self, Parameters(input): Parameters<File>) -> Result<CallToolResult, ErrorData> {
        let downloads = self.downloads.clone();
        self.run(false, move |config| downloads.issue(config, input.id, input.format)).await
    }

    #[tool(description = "Compose and export a native .note and PDF in one call. Batch all handwriting, shapes and text in the document. Optionally use a library PDF as the background; original backups are never changed.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn compose_document(&self, Parameters(input): Parameters<Create>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        if input.file.is_some() && input.source_pdf.is_some() { return Err(ErrorData::invalid_params("Choose one source",None)); }
        // Reserve capacity before fetching any input so large concurrent uploads cannot flood the service.
        let permit = self.authoring.clone().try_acquire_owned().map_err(|_| self.authoring_busy())?;
        let uploaded = match input.file { Some(file) => Some(upload::pdf(&self.config,file).await.map_err(user_error)?), None => None };
        let config = self.config.clone();
        let downloads = self.downloads.clone();
        let total = library::handwriting_objects(&input.document);
        let background = input.background.unwrap_or(total >= 4);
        let work = move |config: &Config, progress: Option<&jobs::Progress>| -> Result<Value> {
            if let Some(file) = uploaded { library::compose_pdf(config, input.document, file.path(), None, progress) }
            else { library::compose(config, input.document, input.source_pdf.as_deref(), progress) }
        };
        if background {
            let progress = jobs::Progress::start(&config, &self.boot, total).map_err(user_error)?;
            let accepted = progress.accepted();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let result = work(&config, Some(&progress));
                if let Err(error) = progress.finish(result) { eprintln!("Could not record job result: {error:#}"); }
            });
            return reply(accepted);
        }
        let result = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            downloads.with_links(&config,work(&config, None)?)
        }).await.map_err(|_| ErrorData::internal_error("Worker failed",None))?.map_err(user_error)?;
        reply(result)
    }

    #[tool(description = "Get a composition job’s current stage, elapsed time, completed and total handwriting units, and a rough remaining render estimate when available. Poll after the indicated delay; use the same job ID and do not start over. Once completed, retrieve the original note and PDF.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn get_job(&self, Parameters(input): Parameters<NoteId>) -> Result<CallToolResult, ErrorData> {
        let boot = self.boot.clone();
        let downloads = self.downloads.clone();
        self.run(false, move |config| {
            let mut job = jobs::get(config,&input.id,&boot)?;
            ensure!(job["kind"] != "transcription", "Use get_transcription for transcription jobs");
            if job["status"] == "completed" {
                let result = job["result"].take();
                job["result"] = downloads.with_links(config,result)?;
            }
            Ok(job)
        }).await
    }

    #[tool(description = "Inspect a synced note, temporary import, generated PDF or attached PDF. Returns page geometry and an image. Use the returned ID as source_pdf for composition.", annotations(read_only_hint = false, destructive_hint = false, open_world_hint = false))]
    async fn inspect_document(&self, Parameters(input): Parameters<Inspect>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        if input.id.is_some() == input.file.is_some() { return Err(ErrorData::invalid_params("Provide exactly one document source",None)); }
        if input.file.is_some() { self.can_write(&context).map_err(user_error)?; }
        let permit = self.work.clone().try_acquire_owned().map_err(|_| ErrorData::internal_error("Server is busy",None))?;
        let uploaded = match input.file { Some(file) => Some(upload::pdf(&self.config,file).await.map_err(user_error)?), None => None };
        let config = self.config.clone();
        let (result,image) = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            library::inspect(&config,input.id.as_deref(),uploaded.as_ref().map(|f| f.path()),input.page)
        }).await.map_err(|_| ErrorData::internal_error("Worker failed",None))?.map_err(user_error)?;
        use base64::Engine;
        let mut result = CallToolResult::structured(result);
        result.content.push(rmcp::model::ContentBlock::image(base64::engine::general_purpose::STANDARD.encode(image),"image/png"));
        Ok(result)
    }

    #[tool(description = "Generate editable pen strokes from English mixed with LaTeX. Use $...$ inline or $$...$$ on its own line.", annotations(read_only_hint = false, destructive_hint = false, open_world_hint = false))]
    async fn generate_ink(&self, Parameters(input): Parameters<HandwrittenContent>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        self.run(true, move |config| {
            use notability_note::handwriting_seed::Seeds;
            let seed = input.seed.map_or_else(Seeds::random_base, Ok)?;
            let strokes = config.handwriting.generate_ink(&input.text, false, input.style.as_deref(), input.math_style.as_deref(), Seeds::new(seed))?;
            Ok(serde_json::json!({ "strokes": strokes, "units": "nominal handwriting size", "seed": seed }))
        }).await
    }

    #[tool(description = "Create a paginated editable Notability worksheet and PDF. Use background=true for long requests, then get_job for progress; four or more handwriting segments launch in the background by default.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn create_worksheet(&self, Parameters(input): Parameters<Worksheet>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let parts = notability_handwriting::worksheet::parse(&input.content.text).map_err(user_error)?;
        let total = notability_handwriting::worksheet::unit_count(&parts);
        let background = input.background.unwrap_or(total >= 4);
        let generate = move |config: &Config, progress: Option<&jobs::Progress>| {
            let content = input.content;
            let seed = content.seed.map_or_else(notability_note::handwriting_seed::Seeds::random_base, Ok)?;
            library::worksheet(config, &input.title, &content.text, content.style.as_deref(), content.math_style.as_deref(), seed, progress)
        };
        if background {
            let permit = self.authoring.clone().try_acquire_owned()
                .map_err(|_| self.authoring_busy())?;
            let config = self.config.clone();
            let progress = jobs::Progress::start(&config, &self.boot, total).map_err(user_error)?;
            let accepted = progress.accepted();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let result = generate(&config, Some(&progress));
                if let Err(error) = progress.finish(result) {
                    eprintln!("Could not record worksheet job result: {error:#}");
                }
            });
            return reply(accepted);
        }
        let downloads = self.downloads.clone();
        self.run(true, move |config| downloads.with_links(config, generate(config, None)?)).await
    }

    #[tool(description = "Copy a native Notability worksheet without flattening. Keeps the original unchanged and returns a native editable copy and a PDF preview when supported.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn copy_native_note(&self, Parameters(input): Parameters<native::CopyNote>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let downloads = self.downloads.clone();
        self.run(true, move |config| downloads.with_links(config, native::copy(config, input)?)).await
    }

    #[tool(description = "Inspect original native strokes on one worksheet page, optionally in a bounded rectangle. Returns page-local starts, curve controls, endpoints, width, color, and pressure multipliers. Follow next_offset for more paths and use indices to copy the exact paths you want.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn inspect_ink(&self, Parameters(input): Parameters<native::InspectInk>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| native::inspect(config, input)).await
    }

    #[tool(description = "Write directly on a new copy of a compatible legacy .note, preserving source PDF, old strokes and other assets. Use one-based native page coordinates from inspect_ink. Supports exact curve geometry from copied strokes and neural handwriting; for math-only use handwritten_latex. Math and text share the same nominal size and pen width. Use fit.preserve_scale for cells that must never resize glyphs. Never modifies the source. Long jobs report progress through get_job.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn write_on_note(&self, Parameters(input): Parameters<native::NativeEdit>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let count = input.handwriting_units();
        let background = input.background.unwrap_or(count >= 4);
        if background {
            let permit = self.authoring.clone().try_acquire_owned().map_err(|_| self.authoring_busy())?;
            let config = self.config.clone();
            let progress = jobs::Progress::start(&config, &self.boot, count).map_err(user_error)?;
            let accepted = progress.accepted();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let result = native::write(&config, input, Some(&progress));
                if let Err(error) = progress.finish(result) {
                    eprintln!("Could not record native edit job result: {error:#}");
                }
            });
            return reply(accepted);
        }
        let downloads = self.downloads.clone();
        self.run(true, move |config| downloads.with_links(config, native::write(config, input, None)?)).await
    }

    #[tool(description = "Move selected native pen strokes to fix spacing or alignment without regenerating ink. Pick native_curve_index from inspect_ink, group strokes together, and give a page-local delta. Returns a new editable copy and PDF; the input export is unchanged.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn move_strokes(&self, Parameters(input): Parameters<ink_move::MoveInk>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let downloads = self.downloads.clone();
        self.run(true, move |config| downloads.with_links(config, ink_move::translate(config, input)?)).await
    }

    #[tool(description = "Read the measured ink bounds, native curve ranges, and possible overlaps on a generated worksheet. Use inspect_ink for the exact strokes and move_strokes to fix a group without rerendering.", annotations(read_only_hint = true, open_world_hint = false))]
    async fn inspect_layout(&self, Parameters(input): Parameters<ink_move::InspectLayout>) -> Result<CallToolResult, ErrorData> {
        self.run(false, move |config| ink_move::inspect_layout(config, input)).await
    }

    #[tool(description = "Append editable ink to a compatible legacy Notability file. Save a new native copy and keep the original.", annotations(read_only_hint = false, destructive_hint = false, idempotent_hint = false, open_world_hint = false))]
    async fn append_ink(&self, Parameters(input): Parameters<AppendInk>, context: RequestContext<RoleServer>) -> Result<CallToolResult, ErrorData> {
        self.can_write(&context).map_err(user_error)?;
        let downloads = self.downloads.clone();
        self.run(true, move |config| {
            let strokes = input.strokes.into_iter().map(serde_json::from_value).collect::<Result<Vec<_>, _>>()?;
            let result = library::append_ink(config, &input.id, input.generated, &strokes)?;
            downloads.with_links(config, result)
        }).await
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Server {
    fn get_info(&self) -> ServerInfo {
        ServerInfo::new(ServerCapabilities::builder().enable_tools().build())
            .with_instructions("The synchronized library is read-only. Search and fetch related notes for context. For native worksheets use inspect_ink for page coordinates and write_on_note for a separate editable copy. Group a signed coefficient or short expression in one handwriting object rather than generating each character separately. Give each group a nonoverlapping cell. Check inspect_layout before delivering, and use move_strokes for positioning-only fixes without regeneration. Use inspect_document to see page geometry and images, then compose_document to batch all content and generate native Notability files and a PDF; never build the archive yourself. Exports are temporary. For long compositions set background=true and check get_job with the returned job ID. If startup warmup blocks authoring, check model_status instead of submitting a duplicate. Report measured progress and elapsed time; any remaining-time estimate is approximate. Keep the original job ID, and never claim that pending jobs have produced their files. A PDF-based copy flattens original objects; use legacy append_ink only for supported native notes.")
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = Config::read(&cli.config)?;
    if !matches!(&cli.action, Some(Action::Init)) {
        index::refresh(&config)?;
        library::cleanup(&config)?;
    }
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
