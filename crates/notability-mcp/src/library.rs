use std::{fs::{self, File}, io::{Read, Write}, path::{Path, PathBuf}};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use serde_json::{Value, json};

use crate::config::Config;

pub use notability_library::resolve;

const MAX_TEXT: u64 = 2 * 1024 * 1024;

fn list(root: &Path, folder: &Path) -> Result<Vec<PathBuf>> {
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

fn available(config: &Config, id: &str) -> Vec<Value> {
    ["note", "pdf", "markdown", "source_markdown", "generated", "generated_pdf"]
        .into_iter()
        .filter_map(|format| {
            let (path, mime) = file(config, id, format).ok()?;
            let bytes = path.metadata().ok()?.len();
            Some(json!({
                "format": format, "mime_type": mime, "bytes": bytes,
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

fn title(text: &str, id: &str) -> String {
    text.lines().next().and_then(|line| line.strip_prefix("# "))
        .unwrap_or(id).to_owned()
}

fn url(config: &Config, id: &str) -> String {
    let id = URL_SAFE_NO_PAD.encode(id);
    match &config.public_url {
        Some(base) => format!("{}/files/{id}/markdown", base.trim_end_matches('/')),
        None => format!("notability://library/{id}/markdown"),
    }
}

pub fn search(config: &Config, query: &str) -> Result<Value> {
    let terms: Vec<_> = query.split_whitespace().map(str::to_lowercase).collect();
    ensure!(!terms.is_empty() && query.len() <= 512, "Provide a search query of up to 512 bytes");
    let mut results = Vec::new();
    for relative in list(&config.raw, Path::new(""))? {
        let id = relative.to_string_lossy();
        let text = readable_markdown(config, &relative)
            .and_then(|path| read_text(&path, MAX_TEXT)).unwrap_or_default();
        let lower = text.to_lowercase();
        let id_lower = id.to_lowercase();
        if terms.iter().all(|term| lower.contains(term) || id_lower.contains(term)) {
            let title = title(&text, &id);
            let score = terms.iter().filter(|term| title.to_lowercase().contains(*term)).count();
            results.push((score, json!({"id": id, "title": title, "url": url(config, &id)})));
        }
    }
    results.sort_by_key(|(score, _)| std::cmp::Reverse(*score));
    Ok(json!({"results": results.into_iter().take(25).map(|(_, result)| result).collect::<Vec<_>>() }))
}

pub fn read_text(path: &Path, limit: u64) -> Result<String> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit).read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn readable_markdown(config: &Config, relative: &Path) -> Result<PathBuf> {
    resolve(&config.raw, relative)?;
    resolve(&config.processed, &relative.join("note.md")).or_else(|error| {
        if source_format(relative) == Some("source_markdown") {
            resolve(&config.raw, relative)
        } else {
            Err(error)
        }
    })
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
        let (name, mime) = if format == "generated_pdf" { ("worksheet.pdf", "application/pdf") }
            else { ("document.note", "application/zip") };
        return Ok((resolve(&config.output, &Path::new(id).join(name))?, mime));
    }
    let relative = Path::new(id);
    let source = resolve(&config.raw, relative)?;
    match format {
        "markdown" => Ok((readable_markdown(config, relative)?, "text/markdown; charset=utf-8")),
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

fn artifact(config: &Config, write: impl FnOnce(&Path) -> Result<()>) -> Result<String> {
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

pub fn author(config: &Config, spec: Value, revision_of: Option<&str>) -> Result<Value> {
    let doc: notability_note::Document = serde_json::from_value(spec.clone())
        .context("Invalid document specification")?;
    ensure!(doc.pages.len() <= 200 && doc.pages.iter().map(|page| page.objects.len()).sum::<usize>() <= 500,
        "Provide at most 200 pages and 500 objects");
    let model_objects = doc.pages.iter().flat_map(|page| &page.objects).filter(|object| {
        matches!(object, notability_note::Object::Handwriting { .. } | notability_note::Object::HandwrittenLatex { .. })
    }).count();
    ensure!(model_objects <= 8, "Provide at most eight generated handwriting objects per note");
    if let Some(previous) = revision_of {
        file(config, previous, "generated")?;
    }
    let asset_bytes = std::cell::Cell::new(0);
    let id = artifact(config, |stage| {
        notability_note::make(&doc, &stage.join("document.note"), |file| {
            let path = resolve(&config.assets, file)?;
            ensure!(path.metadata()?.len() <= 32 * 1024 * 1024, "Asset exceeds 32 MiB");
            asset_bytes.set(asset_bytes.get() + path.metadata()?.len());
            ensure!(asset_bytes.get() <= 64 * 1024 * 1024, "Document assets exceed 64 MiB");
            Ok(path)
        }, |text, math, style, seed| config.handwriting.generate(text, math, style, seed))?;
        let mut plan = File::create(stage.join("document.json"))?;
        serde_json::to_writer(&mut plan, &spec)?;
        plan.flush()?;
        plan.sync_all()?;
        Ok(())
    })?;
    Ok(json!({"id": id, "title": doc.title, "revision_of": revision_of, "url": file_url(config, &id, "generated")}))
}

pub fn worksheet(
    config: &Config, title: &str, text: &str, style: Option<&str>, math_style: Option<&str>, seed: u64,
) -> Result<Value> {
    let id = artifact(config, |stage| {
        config.handwriting.worksheet(stage, title, text, style, math_style, seed)?;
        fs::rename(stage.join("worksheet.note"), stage.join("document.note"))?;
        fs::rename(stage.join("worksheet.json"), stage.join("document.json"))?;
        Ok(())
    })?;
    Ok(json!({ "id": id, "title": title, "files": available(config, &id) }))
}

pub fn append_ink(config: &Config, source: &str, generated: bool, strokes: &[notability_note::Stroke]) -> Result<Value> {
    let (path, _) = file(config, source, if generated { "generated" } else { "note" })?;
    let id = artifact(config, |stage| notability_note::append_ink(&path, &stage.join("document.note"), strokes))?;
    Ok(json!({"id": id, "revision_of": source, "url": file_url(config, &id, "generated")}))
}

pub fn spec(config: &Config, id: &str) -> Result<Value> {
    file(config, id, "generated")?;
    let path = resolve(&config.output, &Path::new(id).join("document.json"))?;
    Ok(serde_json::from_reader(File::open(path)?)?)
}
