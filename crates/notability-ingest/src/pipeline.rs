use std::{
    fs::{self, File},
    io::{Read, Write},
    process::Command,
    path::{Path, PathBuf},
    sync::mpsc::{Receiver, RecvTimeoutError, SyncSender},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use notify::{Event, EventKind, RecursiveMode, Watcher};
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};

use crate::{
    audio::{self, ModelIdentity, hash_bytes, hash_file},
    config::Config,
    folders::{Folders, Resource},
    state::{State, now},
};

pub const PIPELINE_REVISION: &str = "5";

pub struct Worker<'a> {
    config: &'a Config,
    folders: Folders,
    state: State,
    model: Option<ModelIdentity>,
}

pub struct Scan {
    pub errors: usize,
    pub next: Option<i64>,
}

impl<'a> Worker<'a> {
    pub fn new(config: &'a Config, folders: Folders, state: State) -> Self {
        Self {
            config,
            folders,
            state,
            model: None,
        }
    }

    pub fn scan(&mut self) -> Result<Scan> {
        let files = self.folders.discover()?;
        let observations: Vec<_> = files
            .iter()
            .map(|entry| (entry.relative.to_string_lossy().into_owned(), stamp(entry)))
            .collect();
        let scan_at = now();
        self.state.observe(&observations, scan_at)?;
        let mut updated = 0;
        let mut result = Scan {
            errors: 0,
            next: None,
        };
        for entry in &files {
            let path = entry.relative.to_str().context("Unsupported note path")?;
            let stamp = stamp(entry);
            let note = self.state.note(path)?;
            let (directory, _) = library_note(&entry.relative);
            let destination = self.folders.processed.join(directory);
            let published = note.published.as_deref().is_some_and(|pdf| {
                (pdf.is_empty() || destination.join(pdf).is_file()) && destination.join("note.md").is_file()
            });
            if published && note.observed.as_deref() == Some(&stamp) {
                continue;
            }
            let ready =
                (note.observed_since + self.config.settle_seconds as i64).max(note.retry_at);
            if scan_at < ready {
                result.add_deadline(ready);
                continue;
            }
            if let Err(error) =
                self.process(entry, note.source.as_deref().filter(|_| published), &stamp)
            {
                let report = format!("{error:#}");
                result.add_deadline(self.state.failure(
                    path,
                    note.failures.saturating_add(1),
                    &report,
                )?);
                eprintln!("A note job failed. See status for details.");
                result.errors += 1;
            } else {
                updated += 1;
                if updated == 1 || updated % 20 == 0 {
                    self.publish_index()?;
                }
            }
        }
        self.publish_index()?;
        Ok(result)
    }

    pub fn watch(&mut self, tx: SyncSender<()>, rx: Receiver<()>) -> Result<()> {
        let mut watcher = notify::recommended_watcher(move |event| notify_change(event, &tx))?;
        let mut watched = false;
        let mut watch_warning = false;
        loop {
            // Retry the watch after an outage. The scheduled scan also covers dropped mount events.
            if !watched && self.folders.source.is_dir() {
                match watcher.watch(&self.folders.source, RecursiveMode::Recursive) {
                    Ok(()) => {
                        watched = true;
                        watch_warning = false;
                    }
                    Err(error) if !watch_warning => {
                        eprintln!(
                            "Filesystem notifications unavailable. Using periodic reconciliation: {error}"
                        );
                        watch_warning = true;
                    }
                    Err(_) => {}
                }
            }
            let next = match self.scan() {
                Ok(scan) => scan.next,
                Err(error) => {
                    eprintln!("Folder scan failed: {error:#}");
                    if watched {
                        let _ = watcher.unwatch(&self.folders.source);
                        watched = false;
                    }
                    None
                }
            };
            let wait = next
                .map(|time| Duration::from_secs(time.saturating_sub(now()).max(1) as u64))
                .unwrap_or(self.config.reconcile())
                .min(self.config.reconcile());
            match rx.recv_timeout(wait) {
                Ok(()) => {
                    let debounce_until = Instant::now() + Duration::from_millis(350);
                    while let Some(remaining) =
                        debounce_until.checked_duration_since(Instant::now())
                    {
                        if rx.recv_timeout(remaining).is_err() {
                            break;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => anyhow::bail!("Filesystem watcher stopped"),
            }
        }
    }

    fn process(&mut self, entry: &Resource, previous: Option<&str>, stamp: &str) -> Result<()> {
        let scratch = tempfile::Builder::new()
            .prefix("note-")
            .tempdir_in(&self.config.state_dir)?;
        let input = scratch.path().join("bundle");
        let mut file = File::create_new(&input)?;
        self.folders
            .snapshot(entry, self.config.size_limit(), &mut file)?;
        file.flush()?;
        drop(file);
        let source_version = format!("{PIPELINE_REVISION}:{}", hash_file(&input)?);
        let path = entry.relative.to_str().context("Unsupported note path")?;
        if Some(source_version.as_str()) == previous {
            return self.state.unchanged(path, Some(stamp));
        }

        let pdf = scratch.path().join("note.pdf");
        let extension = entry.relative.extension().and_then(|ext| ext.to_str()).unwrap_or("").to_ascii_lowercase();
        let extension = if extension == "markdown" { "md".to_owned() } else { extension };
        let records = match extension.as_str() {
            "md" => Vec::new(),
            "pdf" => {
                fs::copy(&input, &pdf)?;
                Vec::new()
            }
            _ => notability_render::convert(&input, scratch.path(), &pdf)
                .context("Reconstruct native note")?,
        };
        let recordings = records;
        let (directory, title) = library_note(&entry.relative);
        let note_md = directory.join("note.md");
        let pdf_name = if extension == "md" { String::new() } else { format!("note-{}.pdf", hash_file(&pdf)?) };
        let native = relative_link(
            &self.folders.processed.join(&directory),
            &self.folders.source.join(&entry.relative),
        )?;
        let mut markdown = if extension == "md" {
            format!("# {}\n\n[Original Markdown]({native})\n\n{}", markdown_text(&title), read_text(&input)?)
        } else {
            let native_label = if crate::folders::is_note(&entry.relative) {
                "Native backup"
            } else {
                "Original file"
            };
            format!("# {}\n\n[Rendered PDF]({pdf_name}) · [{native_label}]({native})\n\n",
                markdown_text(&title))
        };
        if extension != "md" {
            let extracted = scratch.path().join("content.txt");
            let tool = self.config.pdftotext.as_deref().unwrap_or_else(|| Path::new("pdftotext"));
            let status = Command::new(tool)
                .args(["-f", "1", "-l", "1000", "-layout", "-enc", "UTF-8"])
                .arg(&pdf).arg(&extracted).status().context("Start Poppler pdftotext")?;
            ensure!(status.success(), "Extract PDF text");
            let text = read_text(&extracted)?;
            if !text.trim().is_empty() {
                markdown.push_str("## Document text\n\n");
                markdown.push_str(&text);
                markdown.push_str("\n\n");
            }
            if let Some(ocr) = &self.config.ocr_cli {
                let recognized = scratch.path().join("ocr.txt");
                let status = Command::new(ocr).arg(&pdf).arg(&recognized)
                    .status().context("Start configured OCR program")?;
                ensure!(status.success(), "Recognize PDF handwriting and scanned text");
                let text = read_text(&recognized)?;
                if !text.trim().is_empty() {
                    markdown.push_str("## Recognized handwriting and scanned text\n\n");
                    markdown.push_str(&text);
                    markdown.push_str("\n\n");
                }
            }
        }
        for (index, recording) in recordings.iter().enumerate() {
            use std::fmt::Write as _;
            writeln!(
                markdown,
                "## Recording {} · {}\n",
                index + 1,
                markdown_text(&recording.name)
            )?;
            markdown.push_str(
                &audio::transcribe(
                    self.config,
                    &self.state,
                    &mut self.model,
                    recording,
                    scratch.path(),
                    path,
                )
                .with_context(|| format!("Transcribe recording {}", index + 1))?
                .markdown(),
            );
            markdown.push('\n');
        }
        self.folders.check(entry)?;
        let directory = self.folders.output_dir(&directory)?;
        if !pdf_name.is_empty() {
            self.folders.publish(&directory, &pdf_name, File::open(pdf)?)?;
        }
        self.folders.check(entry)?;
        self.folders
            .publish(&directory, "note.md", markdown.as_bytes())?;
        self.state.complete(
            path,
            &source_version,
            &pdf_name,
            Some(stamp),
            &path_link(&note_md)?,
            &title,
        )?;
        println!("Published one note with {} recording(s).", recordings.len());
        Ok(())
    }

    fn publish_index(&self) -> Result<()> {
        let mut markdown = String::from(
            "# Notability library\n\nEach note links to its rendered PDF, native backup, and any timestamped recordings.\n\n",
        );
        for row in self.state.index_rows()? {
            // The existing Drive publisher only understands native backup entries.
            if self.config.uses_legacy_note_layout()
                && !crate::folders::is_note(Path::new(&row.source))
            {
                continue;
            }
            use std::fmt::Write as _;
            let subject = Path::new(&row.source)
                .parent()
                .and_then(Path::to_str)
                .unwrap_or_default();
            let location = if subject.is_empty() {
                String::new()
            } else {
                format!(" · {}", markdown_text(subject))
            };
            writeln!(
                markdown,
                "- [{}]({}){location}",
                markdown_text(&row.title),
                row.entry
            )?;
        }
        let digest = hash_bytes(markdown.as_bytes());
        if self.state.index_digest()?.as_deref() != Some(digest.as_str())
            || !self.folders.processed.join("index.md").is_file()
        {
            self.folders
                .publish(&self.folders.processed, "index.md", markdown.as_bytes())?;
            self.state.set_index_digest(&digest)?;
        }
        Ok(())
    }
}

impl Scan {
    fn add_deadline(&mut self, time: i64) {
        self.next = Some(self.next.map_or(time, |current| current.min(time)));
    }
}

fn notify_change(result: notify::Result<Event>, tx: &SyncSender<()>) {
    if result.is_err() || result.is_ok_and(|event| !matches!(event.kind, EventKind::Access(_))) {
        let _ = tx.try_send(());
    }
}

fn stamp(entry: &Resource) -> String {
    format!("{PIPELINE_REVISION}:{:?}", entry.revision)
}

fn library_note(resource: &Path) -> (PathBuf, String) {
    let title = resource
        .file_stem()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    // The full filename disambiguates .note and .ntb, and can never collide with a sibling source folder.
    (resource.to_owned(), title)
}

fn encode(part: &str) -> String {
    const SAFE: &percent_encoding::AsciiSet = &NON_ALPHANUMERIC
        .remove(b'-')
        .remove(b'_')
        .remove(b'.')
        .remove(b'~');
    utf8_percent_encode(part, SAFE).to_string()
}

fn path_link(path: &Path) -> Result<String> {
    path.components()
        .map(|part| {
            let string = part
                .as_os_str()
                .to_str()
                .context("Links require UTF-8 paths")?;
            Ok(encode(string))
        })
        .collect::<Result<Vec<_>>>()
        .map(|parts| parts.join("/"))
}

fn relative_link(directory: &Path, target: &Path) -> Result<String> {
    let common = directory
        .components()
        .zip(target.components())
        .take_while(|(left, right)| left == right)
        .count();
    let parents = "../".repeat(directory.components().count() - common);
    let rest = target
        .components()
        .skip(common)
        .map(|part| part.as_os_str())
        .collect::<PathBuf>();
    Ok(format!("{parents}{}", path_link(&rest)?))
}

pub fn markdown_text(input: &str) -> String {
    let mut text = String::new();
    for character in input.chars() {
        match character {
            '\n' | '\r' | '\t' => text.push(' '),
            ch if ch.is_control() => {}
            ch if "\\`*_{}[]<>()!|#&~".contains(ch) => {
                text.push('\\');
                text.push(ch);
            }
            ch => text.push(ch),
        }
    }
    text
}

fn read_text(path: &Path) -> Result<String> {
    let mut bytes = Vec::new();
    File::open(path)?.take(2 * 1024 * 1024).read_to_end(&mut bytes)?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

pub fn render(input: &Path, output: &Path) -> Result<usize> {
    ensure!(!output.exists(), "Render output already exists");
    let directory = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let work = tempfile::tempdir_in(directory)?;
    let pdf = work.path().join("render.pdf");
    let count = notability_render::convert(input, work.path(), &pdf)?.len();
    fs::hard_link(&pdf, output).context("Install finished PDF")?;
    Ok(count)
}
