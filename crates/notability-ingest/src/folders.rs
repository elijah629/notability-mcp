use std::{
    fs::{self, File, Metadata},
    io::{Read, Write},
    os::unix::fs::{MetadataExt, OpenOptionsExt},
    path::{Component, Path, PathBuf},
};

use anyhow::{Context, Result, ensure};

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Revision {
    inode: u64,
    device: u64,
    size: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

impl Revision {
    fn from(metadata: &Metadata) -> Self {
        Self {
            inode: metadata.ino(),
            device: metadata.dev(),
            size: metadata.len(),
            modified: (metadata.mtime(), metadata.mtime_nsec()),
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }
}

pub struct Resource {
    pub relative: PathBuf,
    pub revision: Revision,
}

pub struct Folders {
    pub source: PathBuf,
    pub processed: PathBuf,
}

fn existing_ancestor(path: &Path) -> Result<PathBuf> {
    match path.canonicalize() {
        Ok(path) => return Ok(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let leaf = path.file_name().context("Missing folder name")?;
    let parent = path.parent().context("Missing folder parent")?;
    Ok(existing_ancestor(parent)?.join(leaf))
}

impl Folders {
    pub fn open(source: &Path, processed: &Path, state: &Path) -> Result<Self> {
        let source = source.canonicalize().context("Open source folder")?;
        ensure!(source.is_dir(), "Source path must be a directory");
        let output = existing_ancestor(processed).context("Resolve processed folder")?;
        let state = existing_ancestor(state).context("Resolve state directory")?;
        for (a, b) in [(&source, &output), (&source, &state), (&output, &state)] {
            ensure!(
                !a.starts_with(b) && !b.starts_with(a),
                "Source, processed, and private state folders must be disjoint"
            );
        }
        fs::create_dir_all(&output).context("Create processed folder")?;
        ensure!(output.is_dir(), "Processed path must be a directory");
        Ok(Self {
            source,
            processed: output,
        })
    }

    pub fn discover(&self) -> Result<Vec<Resource>> {
        let mut folders = vec![PathBuf::new()];
        let mut notes = Vec::new();
        let mut count = 0;
        while let Some(relative) = folders.pop() {
            ensure!(
                relative.components().count() <= 40,
                "Source is nested more than 40 levels"
            );
            let directory = self.source.join(&relative);
            ensure!(
                fs::symlink_metadata(&directory)?.is_dir(),
                "Source collection changed during discovery"
            );
            for entry in fs::read_dir(directory)? {
                let entry = entry?;
                count += 1;
                ensure!(
                    count <= 100_000,
                    "Source contains more than 100,000 entries"
                );
                let name = entry.file_name();
                if name.as_encoded_bytes().starts_with(b".") {
                    continue;
                }
                let kind = entry.file_type()?;
                let relative = relative.join(name);
                if kind.is_dir() {
                    folders.push(relative);
                } else if kind.is_file() && is_document(&relative) {
                    ensure!(
                        relative.to_str().is_some(),
                        "A note path is not valid UTF-8"
                    );
                    let metadata = fs::symlink_metadata(entry.path())?;
                    if metadata.is_file() {
                        notes.push(Resource {
                            relative,
                            revision: Revision::from(&metadata),
                        });
                    }
                }
            }
        }
        notes.sort_by(|a, b| (a.revision.size, &a.relative).cmp(&(b.revision.size, &b.relative)));
        Ok(notes)
    }

    fn input(&self, relative: &Path) -> Result<PathBuf> {
        let path = self.source.join(relative);
        ensure!(
            path.canonicalize()? == path,
            "Source path changed or resolves through a symlink"
        );
        Ok(path)
    }

    pub fn check(&self, entry: &Resource) -> Result<()> {
        let metadata = fs::symlink_metadata(self.input(&entry.relative)?)?;
        ensure!(
            metadata.is_file() && Revision::from(&metadata) == entry.revision,
            "Backup changed while processing"
        );
        Ok(())
    }

    pub fn snapshot(&self, entry: &Resource, size_limit: u64, out: &mut impl Write) -> Result<()> {
        ensure!(
            entry.revision.size <= size_limit,
            "Backup exceeds configured size limit"
        );
        let path = self.input(&entry.relative)?;
        let file = File::options()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.is_file() && Revision::from(&metadata) == entry.revision,
            "Backup changed before being read"
        );
        let size = std::io::copy(&mut (&file).take(size_limit + 1), out)?;
        ensure!(
            Revision::from(&file.metadata()?) == entry.revision && size == entry.revision.size,
            "Backup changed while being read"
        );
        self.check(entry)
    }

    pub fn output_dir(&self, path: &Path) -> Result<PathBuf> {
        let mut dir = self.processed.clone();
        for part in path.components() {
            let Component::Normal(name) = part else {
                anyhow::bail!("Invalid processed path")
            };
            dir.push(name);
            match fs::create_dir(&dir) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
            ensure!(
                fs::symlink_metadata(&dir)?.is_dir(),
                "Processed subfolder is not a regular directory"
            );
        }
        Ok(dir)
    }

    pub fn publish(&self, directory: &Path, name: &str, mut input: impl Read) -> Result<()> {
        ensure!(
            directory.starts_with(&self.processed) && directory.canonicalize()? == directory,
            "Processed directory changed or resolves through a symlink"
        );
        ensure!(
            Path::new(name).components().count() == 1,
            "Invalid output filename"
        );
        let mut temp = tempfile::Builder::new()
            .prefix(".notability-")
            .tempfile_in(directory)?;
        std::io::copy(&mut input, &mut temp)?;
        temp.as_file().sync_all()?;
        // Match ordinary files created under the account umask while allowing NAS readers to use ACLs.
        use std::os::unix::fs::PermissionsExt;
        temp.as_file()
            .set_permissions(fs::Permissions::from_mode(0o644))?;
        temp.persist(directory.join(name))?;
        Ok(())
    }

    pub fn check_writable(&self) -> Result<()> {
        let mut probe = tempfile::tempfile_in(&self.processed)?;
        probe.write_all(b"notability-mcp")?;
        probe.sync_all()?;
        Ok(())
    }
}

pub fn is_note(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("note") || ext.eq_ignore_ascii_case("ntb"))
}

fn is_document(path: &Path) -> bool {
    is_note(path) || path.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| matches!(ext.to_ascii_lowercase().as_str(), "pdf" | "md" | "markdown"))
}
