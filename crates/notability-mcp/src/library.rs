use std::{fs::{self, File}, io::Read, path::{Path, PathBuf}};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Value, json};

use crate::config::Config;

pub use notability_library::resolve;

pub(crate) const MAX_TEXT: u64 = 2 * 1024 * 1024;

pub(crate) fn list(root: &Path, folder: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut pending = vec![folder.to_path_buf()];
    let mut visited = 0;
    while let Some(dir) = pending.pop() {
        ensure!(dir.components().count() <= 40, "Library exceeds 40 directory levels");
        for item in fs::read_dir(root.join(&dir))? {
            let item = item?;
            visited += 1;
            ensure!(visited <= 100_000, "Library exceeds 100,000 entries");
            let kind = item.file_type()?;
            let name = item.file_name();
            if name.as_encoded_bytes().starts_with(b".") || name.to_str().is_none() {
                continue;
            }
            let path = dir.join(name);
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() && source_format(&path).is_some() {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn source_format(path: &Path) -> Option<&'static str> {
    match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
        "note" | "ntb" => Some("note"),
        "pdf" => Some("pdf"),
        "md" | "markdown" => Some("source_markdown"),
        _ => None,
    }
}

pub(crate) fn available(config: &Config, id: &str) -> Vec<Value> {
    ["note", "pdf", "markdown", "source_markdown", "generated", "generated_pdf"]
        .into_iter()
        .filter_map(|format| {
            let (path, mime) = file(config, id, format).ok()?;
            let bytes = path.metadata().ok()?.len();
            Some(json!({
                "format": format, "mime_type": mime, "bytes": bytes, "name": download_name(config,id,format),
                "url": file_url(config, id, format),
            }))
        })
        .collect()
}

pub fn files(config: &Config, id: &str) -> Result<Value> {
    let files = available(config, id);
    ensure!(!files.is_empty(), "Note has no available files");
    Ok(json!({"id": id, "files": files}))
}

pub fn browse(config: &Config, folder: Option<&str>, offset: usize) -> Result<Value> {
    let folder = Path::new(folder.unwrap_or_default());
    if !folder.as_os_str().is_empty() {
        notability_library::relative(folder)?;
        let path = config.raw.join(folder);
        ensure!(path.canonicalize()? == path && path.is_dir(), "Library folder is unavailable");
        ensure!(folder.components().all(|part| !part.as_os_str().as_encoded_bytes().starts_with(b".")), "Invalid folder");
    }
    let entries = list(&config.raw, folder)?;
    let results: Vec<_> = entries.iter().skip(offset).take(50).map(|relative| {
        let id = relative.to_string_lossy();
        json!({"id": id, "title": relative.file_stem().and_then(|s| s.to_str()), "files": available(config, &id)})
    }).collect();
    let end = offset.saturating_add(results.len());
    Ok(json!({"notes": results, "next_offset": (end < entries.len()).then_some(end)}))
}

pub(crate) fn title(text: &str, id: &str) -> String {
    text.lines().next().and_then(|line| line.strip_prefix("# "))
        .unwrap_or(id).to_owned()
}

pub(crate) fn url(config: &Config, id: &str) -> String {
    let id = URL_SAFE_NO_PAD.encode(id);
    match &config.public_url {
        Some(base) => format!("{}/files/{id}/markdown", base.trim_end_matches('/')),
        None => format!("notability://library/{id}/markdown"),
    }
}

pub fn search(config: &Config, query: &str) -> Result<Value> {
    crate::index::search(config, query)
}

pub fn read_text(path: &Path, limit: u64) -> Result<String> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit).read_to_end(&mut bytes)?;
    Ok(String::from_utf8(bytes).unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

pub(crate) fn readable_markdown(config: &Config, relative: &Path) -> Result<PathBuf> {
    let raw = resolve(&config.raw, relative)?;
    markdown_for(config, relative, &raw)
}

pub(crate) fn markdown_for(config: &Config, relative: &Path, raw: &Path) -> Result<PathBuf> {
    match resolve(&config.processed, &relative.join("note.md")) {
        Err(_) if source_format(relative) == Some("source_markdown") => Ok(raw.to_owned()),
        other => other,
    }
}

pub fn fetch(config: &Config, id: &str, offset: usize) -> Result<Value> {
    let path = readable_markdown(config, Path::new(id))?;
    let text = read_text(&path, MAX_TEXT)?;
    let page: String = text.chars().skip(offset).take(24_000).collect();
    let end = offset.saturating_add(page.chars().count());
    let next_offset = (end < text.chars().count()).then_some(end);
    Ok(json!({"id": id, "title": title(&text, id), "text": page, "url": url(config, id), "metadata": {"next_offset": next_offset, "indexed_byte_limit": MAX_TEXT}}))
}

pub fn file(config: &Config, id: &str, format: &str) -> Result<(PathBuf, &'static str)> {
    if matches!(format, "generated" | "generated_pdf") {
        ensure!(id.len() == 32 && id.bytes().all(|c| c.is_ascii_hexdigit()), "Invalid generated note ID");
        ensure!(!expired(&config.output.join(id), config.export_retention_seconds)?, "Export expired");
        let (name, mime) = if format == "generated_pdf" { ("worksheet.pdf", "application/pdf") }
            else { ("document.note", "application/zip") };
        return Ok((resolve(&config.output, &Path::new(id).join(name))?, mime));
    }
    let relative = Path::new(id);
    let source = resolve(&config.raw, relative)?;
    match format {
        "markdown" => Ok((markdown_for(config, relative, &source)?, "text/markdown; charset=utf-8")),
        "source_markdown" if source_format(relative) == Some("source_markdown") =>
            Ok((source, "text/markdown; charset=utf-8")),
        "note" if source_format(relative) == Some("note") => Ok((source, "application/zip")),
        "pdf" => {
            if source_format(relative) == Some("pdf") {
                return Ok((source, "application/pdf"));
            }
            let markdown = resolve(&config.processed, &relative.join("note.md"))?;
            let header = read_text(&markdown, 4096)?;
            let pdf = header.lines().find_map(|line| {
                let tail = line.strip_prefix("[Rendered PDF](")?;
                Some(tail.split_once(')')?.0)
            }).context("Rendered PDF unavailable")?;
            let digest = pdf.strip_prefix("note-").and_then(|name| name.strip_suffix(".pdf"));
            ensure!(digest.is_some_and(|part| part.len() == 64 && part.bytes().all(|c| c.is_ascii_hexdigit())), "Invalid rendered PDF name");
            Ok((resolve(&config.processed, &relative.join(pdf))?, "application/pdf"))
        }
        _ => bail!("Requested format is unavailable for this note"),
    }
}

pub fn file_url(config: &Config, id: &str, format: &str) -> Option<String> {
    config.public_url.as_ref().map(|base| format!("{}/files/{}/{format}", base.trim_end_matches('/'), URL_SAFE_NO_PAD.encode(id)))
}

pub fn chunk(config: &Config, id: &str, format: &str, offset: u64) -> Result<Value> {
    use std::io::{Seek, SeekFrom};
    let (path, mime) = file(config, id, format)?;
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    ensure!(offset <= len, "Offset is past the end of the file");
    let mut bytes = Vec::new();
    file.seek(SeekFrom::Start(offset))?;
    file.take(64 * 1024).read_to_end(&mut bytes)?;
    let end = offset + bytes.len() as u64;
    Ok(json!({
        "id": id, "format": format, "mime_type": mime, "total_bytes": len,
        "offset": offset, "next_offset": (end < len).then_some(end),
        "base64": base64::engine::general_purpose::STANDARD.encode(bytes)
    }))
}

pub(crate) fn artifact(config: &Config, write: impl FnOnce(&Path) -> Result<()>) -> Result<String> {
    notability_handwriting::profile::measure("export.cleanup", || cleanup(config))?;
    let mut random = [0; 16];
    getrandom::fill(&mut random).map_err(|error| anyhow::anyhow!("Generate note ID: {error}"))?;
    let id: String = random.iter().map(|byte| format!("{byte:02x}")).collect();
    let staged = tempfile::tempdir_in(&config.output)?;
    write(staged.path())?;
    fs::rename(staged.path(), config.output.join(&id))?;
    #[cfg(unix)]
    File::open(&config.output)?.sync_all()?;
    Ok(id)
}

type Progress<'a> = Option<&'a crate::jobs::Progress>;

pub fn handwriting_objects(doc: &notability_note::Document) -> usize {
    doc.pages.iter().flat_map(|page| &page.objects).filter(|object| {
        matches!(object, notability_note::Object::Handwriting { .. } | notability_note::Object::HandwrittenLatex { .. })
    }).count()
}

fn with_handwriting(
    config: &Config, progress: Progress<'_>, count: usize,
    run: impl FnOnce(&dyn Fn(&str, bool, Option<&str>, notability_note::handwriting_seed::Seeds) -> Result<Vec<Vec<[f32; 2]>>>) -> Result<()>,
) -> Result<()> {
    let completed = std::cell::Cell::new(0);
    if let Some(p) = progress { p.phase(if count == 0 { "writing_note" } else { "handwriting" }); }
    run(&|text, math, style, seed| {
        let strokes = config.handwriting.generate(text, math, style, seed)?;
        completed.set(completed.get()+1);
        if let Some(p) = progress {
            p.tick();
            if completed.get() == count { p.phase("writing_note"); }
        }
        Ok(strokes)
    })
}

fn author(config: &Config, doc: notability_note::Document, revision_of: Option<&str>, progress: Progress<'_>) -> Result<Value> {
    ensure!(doc.pages.len() <= 200 && doc.pages.iter().map(|page| page.objects.len()).sum::<usize>() <= 500,
        "Provide at most 200 pages and 500 objects");
    let model_objects = handwriting_objects(&doc);
    ensure!(model_objects <= 128, "Provide at most 128 generated handwriting objects per note");
    if let Some(previous) = revision_of {
        file(config, previous, "generated")?;
    }
    let asset_bytes = std::cell::Cell::new(0);
    let id = artifact(config, |stage| {
        with_handwriting(config, progress, model_objects, |generate| notability_note::make(&doc, &stage.join("document.note"), |file| {
            let path = resolve(&config.assets, file)?;
            ensure!(path.metadata()?.len() <= 32 * 1024 * 1024, "Asset exceeds 32 MiB");
            asset_bytes.set(asset_bytes.get() + path.metadata()?.len());
            ensure!(asset_bytes.get() <= 64 * 1024 * 1024, "Document assets exceed 64 MiB");
            Ok(path)
        }, generate))?;
        if let Some(p) = progress { p.phase("exporting_pdf"); }
        preview(stage)?;
        fs::write(stage.join("title.txt"), &doc.title)?;
        Ok(())
    })?;
    Ok(json!({"id": id, "title": doc.title, "revision_of": revision_of, "files": available(config, &id)}))
}

pub fn worksheet(
    config: &Config, title: &str, text: &str, style: Option<&str>, math_style: Option<&str>, seed: u64, progress: Progress<'_>,
) -> Result<Value> {
    let _profile = notability_handwriting::profile::Span::new("worksheet.total");
    let id = artifact(config, |stage| {
        config.handwriting.worksheet_with_progress(stage, title, text, style, math_style, seed, |phase| {
            if let Some(p) = progress {
                match phase {
                    notability_handwriting::worksheet::Update::Phase(name) => p.phase(name),
                    notability_handwriting::worksheet::Update::Rendered => p.tick(),
                }
            }
        })?;
        fs::rename(stage.join("worksheet.note"), stage.join("document.note"))?;
        fs::write(stage.join("title.txt"),title)?;
        Ok(())
    })?;
    Ok(json!({ "id": id, "title": title, "files": available(config, &id), "seed": seed }))
}

pub fn append_ink(config: &Config, source: &str, generated: bool, strokes: &[notability_note::Stroke]) -> Result<Value> {
    let (path, _) = file(config, source, if generated { "generated" } else { "note" })?;
    let id = artifact(config, |stage| { notability_note::append_ink(&path, &stage.join("document.note"), strokes)?; preview(stage) })?;
    Ok(json!({"id": id, "revision_of": source, "files": available(config, &id)}))
}

pub(crate) fn preview(stage: &Path) -> Result<()> {
    let _profile = notability_handwriting::profile::Span::new("compose.pdf_render");
    let scratch = tempfile::tempdir_in(stage)?;
    notability_render::convert(&stage.join("document.note"), scratch.path(), &stage.join("worksheet.pdf"))?;
    Ok(())
}

pub(crate) fn expired(path: &Path, ttl: u64) -> Result<bool> {
    let metadata = fs::symlink_metadata(path)?;
    ensure!(metadata.is_dir(), "Invalid export directory");
    Ok(metadata.modified()?.elapsed().unwrap_or_default().as_secs() >= ttl)
}

pub fn cleanup(config: &Config) -> Result<()> {
    for entry in fs::read_dir(&config.output)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.len() != 32 || !name.bytes().all(|b| b.is_ascii_hexdigit()) || !entry.file_type()?.is_dir() { continue; }
        if expired(&entry.path(), config.export_retention_seconds)? {
            match fs::remove_dir_all(entry.path()) {
                Ok(()) => {},
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(())
}

/// Copy the rendered PDF as a background, never editing the library source.
/// Explicitly a PDF-based copy, not lossless native editing.
pub fn compose(config: &Config, doc: notability_note::Document, source_pdf: Option<&str>, progress: Progress<'_>) -> Result<Value> {
    let _profile = notability_handwriting::profile::Span::new("compose.total");
    let Some(source) = source_pdf else { return author(config, doc, None, progress); };
    let pdf = source_pdf_path(config, source)?;
    compose_pdf(config, doc, &pdf, Some(source), progress)
}

fn source_pdf_path(config: &Config, source: &str) -> Result<PathBuf> {
    if let Ok((path,_)) = file(config, source, "pdf") { return Ok(path); }
    if let Ok((path,_)) = file(config, source, "generated_pdf") { return Ok(path); }
    ensure!(source.len() == 32 && source.bytes().all(|b| b.is_ascii_hexdigit()), "Invalid import ID");
    ensure!(!expired(&config.output.join(source), config.export_retention_seconds)?, "Import expired");
    resolve(&config.output, &Path::new(source).join("import.pdf"))
}

pub fn compose_pdf(config: &Config, mut doc: notability_note::Document, pdf: &Path, source: Option<&str>, progress: Progress<'_>) -> Result<Value> {
    ensure!(doc.pages.len() == pdf_pages(pdf)?, "Provide one page entry per source page to preserve every page");
    for (i, page) in doc.pages.iter_mut().enumerate() {
        page.set_pdf_background("source.pdf".into(), (i + 1).try_into()?)?;
    }
    ensure!((1..=200).contains(&doc.pages.len()), "Provide 1 to 200 pages");
    ensure!(doc.pages.iter().map(|p| p.objects.len()).sum::<usize>() <= 500, "Provide at most 500 objects");
    let count = handwriting_objects(&doc);
    ensure!(count <= 128, "Provide at most 128 handwriting objects");
    ensure!(pdf.metadata()?.len() <= 64 * 1024 * 1024, "Source PDF exceeds 64 MiB");
    let id = artifact(config, |stage| {
        let source = stage.join("source.pdf");
        fs::copy(&pdf, &source)?;
        with_handwriting(config, progress, count, |generate| notability_note::make(&doc, &stage.join("document.note"), |path| {
            if path == Path::new("source.pdf") { Ok(source.clone()) }
            else { anyhow::bail!("External image assets are not supported in PDF-copy mode") }
        }, generate))?;
        if let Some(p) = progress { p.phase("exporting_pdf"); }
        preview(stage)?;
        fs::remove_file(source)?;
        fs::write(stage.join("title.txt"), &doc.title)?;
        Ok(())
    })?;
    if let Some(source) = source {
        if source.len() == 32 && source.bytes().all(|b| b.is_ascii_hexdigit()) {
            let dir = config.output.join(source);
            if resolve(&dir, Path::new("import.pdf")).is_ok() { let _ = fs::remove_dir_all(dir); }
        }
    }
    Ok(json!({"id":id,"title":doc.title,"source":source,"source_mode":"pdf_background","files":available(config,&id)}))
}

fn pdf_info(pdf: &Path, args: &[&str]) -> Result<String> {
    let out = std::process::Command::new("pdfinfo").env("LC_ALL","C").args(args).arg(pdf).output()?;
    ensure!(out.status.success(), "Unable to inspect PDF");
    Ok(String::from_utf8(out.stdout)?)
}

fn pdf_pages(pdf: &Path) -> Result<usize> {
    pdf_info(pdf, &[])?.lines().find_map(|line| line.strip_prefix("Pages:"))
        .context("PDF has no page count")?.trim().parse().context("Invalid page count")
}

/// Inspect a library PDF or an imported PDF and return a bounded raster preview.
pub fn inspect(config: &Config, id: Option<&str>, uploaded: Option<&Path>, page: usize) -> Result<(Value, Vec<u8>)> {
    let scratch = tempfile::tempdir_in(&config.output)?;
    let (id,pdf) = if let Some(uploaded) = uploaded {
        let id = artifact(config, |stage| {
            ensure!((1..=200).contains(&pdf_pages(uploaded)?), "PDF must have 1 to 200 pages");
            fs::copy(uploaded, stage.join("import.pdf"))?;
            Ok(())
        })?;
        let pdf = source_pdf_path(config,&id)?;
        (id,pdf)
    } else {
        let id = id.context("Provide a document ID or PDF attachment")?;
        let pdf = match source_pdf_path(config, id) {
            Ok(pdf) => pdf,
            Err(primary_error) => {
                let source = file(config, id, "note").or_else(|_| file(config,id,"generated"));
                let Ok((native,_)) = source else { return Err(primary_error); };
                let assets = tempfile::tempdir_in(scratch.path())?;
                let pdf = scratch.path().join("native-preview.pdf");
                notability_render::convert(&native,assets.path(),&pdf)?;
                pdf
            }
        };
        (id.to_owned(),pdf)
    };
    let pages = pdf_pages(&pdf)?;
    ensure!((1..=pages).contains(&page), "Page out of bounds; pages are 1-indexed");
    let p = page.to_string();
    let info = pdf_info(&pdf,&["-f",&p,"-l",&p])?;
    let prefix = scratch.path().join("page");
    let status = std::process::Command::new("pdftoppm")
        .args(["-f",&p,"-l",&p,"-singlefile","-scale-to","1200","-png"])
        .arg(&pdf).arg(&prefix).status()?;
    ensure!(status.success(), "Unable to render PDF page");
    let image = fs::read(prefix.with_extension("png"))?;
    ensure!(image.len() <= 8*1024*1024, "Preview exceeds 8 MiB");
    Ok((json!({"id":id,"pages":pages,"page":page,"geometry":info.lines().filter(|l| l.starts_with("Page") && (l.contains("size:") || l.contains("rot:"))).collect::<Vec<_>>(),"coordinate_system":"page-local, origin top left; note width is 610 points on letter paper or 593.33 on A4; scale PDF height proportionally"}),image))
}

pub fn download_name(config: &Config,id: &str,format: &str) -> String {
    let extension = match format {
        "markdown" | "source_markdown" => "md",
        "pdf" | "generated_pdf" => "pdf",
        "note" if id.to_ascii_lowercase().ends_with(".ntb") => "ntb",
        _ => "note",
    };
    let generated_title = if format.starts_with("generated") && id.len()==32 && id.bytes().all(|b| b.is_ascii_hexdigit()) {
        resolve(&config.output,&Path::new(id).join("title.txt")).and_then(|p| read_text(&p,1024)).ok()
    } else { None };
    let title = generated_title.as_deref().unwrap_or_else(|| Path::new(id).file_stem().and_then(|s| s.to_str()).unwrap_or("Notability"));
    let safe: String = title.chars().take(120).map(|c| if c.is_ascii_alphanumeric() || matches!(c,' ' | '-' | '_' | '.') { c } else { '_' }).collect();
    let safe = safe.trim_matches(|c: char| c == '.' || c.is_whitespace());
    format!("{}.{extension}",if safe.is_empty() { "Notability" } else { safe })
}
