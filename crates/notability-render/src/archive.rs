use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, copy},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use zip::ZipArchive;

use crate::Recording;

pub(crate) struct Bundle {
    zip: ZipArchive<File>,
    entries: BTreeMap<String, usize>,
    extracted: BTreeMap<String, PathBuf>,
    scratch: PathBuf,
}

impl Bundle {
    pub fn open(input: &Path, scratch: &Path) -> Result<Self> {
        let mut zip = ZipArchive::new(File::open(input)?).context("Open Notability ZIP")?;
        ensure!(zip.len() <= 20_000, "Too many bundle entries");
        let mut entries = BTreeMap::new();
        let mut total = 0_u64;
        for index in 0..zip.len() {
            let item = zip.by_index(index)?;
            if item.is_dir() {
                continue;
            }
            let name = item.name().context("Decode ZIP entry name")?;
            ensure!(
                !item.is_symlink()
                    && !name.contains(['\\', '\0'])
                    && name.split('/').all(|part| !matches!(part, "" | "." | ".."))
                    && item.enclosed_name().is_some(),
                "Unsafe bundle entry"
            );
            if name.starts_with("__MACOSX/") || name.ends_with("/.DS_Store") {
                continue;
            }
            ensure!(
                entries.insert(name.into_owned(), index).is_none(),
                "Duplicate bundle entry"
            );
            total = total
                .checked_add(item.size())
                .context("Invalid bundle size")?;
            ensure!(
                total <= 8 * 1024 * 1024 * 1024,
                "Expanded bundle exceeds 8 GiB"
            );
        }
        Ok(Self {
            zip,
            entries,
            extracted: BTreeMap::new(),
            scratch: scratch.to_owned(),
        })
    }

    pub fn scratch(&self) -> &Path {
        &self.scratch
    }

    pub fn has(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn session(&self) -> Result<Option<String>> {
        let mut sessions = self
            .names()
            .filter(|name| name.rsplit('/').next() == Some("Session.plist"));
        let session = sessions.next().map(str::to_owned);
        ensure!(
            sessions.next().is_none(),
            "Multiple sessions in one archive"
        );
        Ok(session)
    }

    pub fn read(&mut self, name: &str) -> Result<Vec<u8>> {
        let mut data = Vec::new();
        let mut entry = self.entry(name)?;
        ensure!(
            entry.size() <= 128 * 1024 * 1024,
            "Note metadata exceeds 128 MiB"
        );
        let declared = entry.size();
        (&mut entry)
            .take(declared.saturating_add(1))
            .read_to_end(&mut data)?;
        ensure!(data.len() as u64 == entry.size(), "Truncated note metadata");
        Ok(data)
    }

    fn entry(&mut self, name: &str) -> Result<zip::read::ZipFile<'_, File>> {
        let index = *self
            .entries
            .get(name)
            .with_context(|| format!("Missing bundle asset {name}"))?;
        Ok(self.zip.by_index(index)?)
    }

    pub fn extract(&mut self, name: &str) -> Result<PathBuf> {
        if let Some(path) = self.extracted.get(name) {
            return Ok(path.clone());
        }
        let extension = Path::new(name)
            .extension()
            .and_then(|value| value.to_str())
            .filter(|value| {
                value.len() <= 12 && value.bytes().all(|byte| byte.is_ascii_alphanumeric())
            })
            .unwrap_or("dat");
        let path = self
            .scratch
            .join(format!("asset-{}.{extension}", self.extracted.len()));
        let mut entry = self.entry(name)?;
        let declared = entry.size();
        let mut output = File::options().create_new(true).write(true).open(&path)?;
        let size = copy(
            &mut (&mut entry).take(declared.saturating_add(1)),
            &mut output,
        )?;
        ensure!(size == declared, "Invalid size for bundle asset {name}");
        drop(entry);
        self.extracted.insert(name.to_owned(), path.clone());
        Ok(path)
    }

    fn recording_names(&mut self) -> Result<Vec<String>> {
        let session = self.session()?;
        let base = session
            .as_deref()
            .and_then(|path| path.strip_suffix("Session.plist"))
            .unwrap_or("");
        let prefix = format!("{base}Recordings/");
        let modern = session.is_none();
        let mut files = Vec::new();
        for name in self.names() {
            let recording_folder = name.starts_with(&prefix);
            if !recording_folder && !(modern && name.starts_with("assets/")) {
                continue;
            }
            let extension = name
                .rsplit_once('.')
                .map(|(_, ext)| ext.to_ascii_lowercase());
            match extension.as_deref() {
                Some(
                    "m4a" | "aac" | "wav" | "mp3" | "caf" | "aif" | "aiff" | "flac" | "opus"
                    | "ogg" | "mp4",
                ) => files.push(name.to_owned()),
                Some("plist" | "json" | "ds_store") => {}
                _ if recording_folder => bail!("Unsupported recording asset format: {name}"),
                _ => {}
            }
        }
        if !modern {
            let metadata = format!("{base}metadata.plist");
            if self.has(&metadata) && files.is_empty() {
                let metadata = crate::legacy::Keyed::parse(&self.read(&metadata)?)?;
                let root = metadata.root()?;
                ensure!(
                    !metadata
                        .get(root, "noteHasRecordingKey")
                        .and_then(plist::Value::as_boolean)
                        .unwrap_or(false),
                    "Note declares recordings but the archive contains no readable audio"
                );
            }
        }
        let library = format!("{prefix}library.plist");
        if self.has(&library) && files.len() > 1 {
            let metadata = self.read(&library)?;
            let hints = crate::legacy::ordered_recording_names(&metadata)?;
            files.sort_by_key(|name| {
                let leaf = name.rsplit('/').next().unwrap_or(name);
                let stem = leaf.rsplit_once('.').map_or(leaf, |(stem, _)| stem);
                hints
                    .iter()
                    .position(|hint| hint == leaf || hint == stem)
                    .unwrap_or(usize::MAX)
            });
        }
        Ok(files)
    }

    fn extract_recording(&mut self, name: &str) -> Result<Recording> {
        let path = self.extract(name)?;
        let name = name.rsplit('/').next().unwrap_or(name).to_owned();
        Ok(Recording { name, path })
    }

    pub fn recordings(&mut self) -> Result<Vec<Recording>> {
        self.recording_names()?
            .iter()
            .map(|name| self.extract_recording(name))
            .collect()
    }

    pub fn recording(&mut self, number: usize) -> Result<(Recording, usize)> {
        let names = self.recording_names()?;
        let name = number
            .checked_sub(1)
            .and_then(|i| names.get(i))
            .with_context(|| {
                format!(
                    "Recording {number} is unavailable; note has {} recording(s)",
                    names.len()
                )
            })?;
        Ok((self.extract_recording(name)?, names.len()))
    }
}
