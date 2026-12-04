use std::{
    fs::{self, File},
    os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt},
    path::Path,
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use rusqlite::{Connection, OptionalExtension, params};

pub struct State {
    db: Connection,
}

pub struct Note {
    pub source: Option<String>,
    pub published: Option<String>,
    pub observed: Option<String>,
    pub observed_since: i64,
    pub retry_at: i64,
    pub failures: u32,
}

pub struct IndexRow {
    pub source: String,
    pub title: String,
    pub entry: String,
}

pub fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64
}

pub fn private_directory(path: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)?;
    let metadata = fs::symlink_metadata(path)?;
    ensure!(
        metadata.is_dir() && metadata.permissions().mode() & 0o077 == 0,
        "State directory must be private (mode 0700): {}",
        path.display()
    );
    Ok(())
}

impl State {
    pub fn open(path: &Path, identity: &str) -> Result<Self> {
        private_directory(path)?;
        let db = Connection::open(path.join("state.sqlite3"))?;
        db.busy_timeout(std::time::Duration::from_secs(5))?;
        db.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA temp_store = MEMORY;
            CREATE TABLE IF NOT EXISTS notes (
                path TEXT PRIMARY KEY,
                observed TEXT,
                observed_since INTEGER NOT NULL DEFAULT 0,
                source TEXT,
                published TEXT,
                completed_validator TEXT,
                entry TEXT,
                title TEXT,
                present INTEGER NOT NULL DEFAULT 0,
                failures INTEGER NOT NULL DEFAULT 0,
                retry_at INTEGER NOT NULL DEFAULT 0,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS transcripts (key TEXT PRIMARY KEY, json TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        ",
        )?;
        db.execute(
            "INSERT OR IGNORE INTO metadata VALUES ('identity', ?1)",
            [identity],
        )?;
        let current: String = db.query_row(
            "SELECT value FROM metadata WHERE key = 'identity'",
            [],
            |row| row.get(0),
        )?;
        ensure!(
            current == identity,
            "This state directory belongs to a different source and processed folders"
        );
        Ok(Self { db })
    }

    pub fn lock(path: &Path) -> Result<File> {
        private_directory(path)?;
        let file = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .open(path.join("worker.lock"))?;
        FileExt::try_lock_exclusive(&file)
            .context("Another worker is already using this state directory")?;
        Ok(file)
    }

    pub fn observe(&mut self, items: &[(String, String)], seen: i64) -> Result<()> {
        let tx = self.db.transaction()?;
        tx.execute_batch(
            "CREATE TEMP TABLE IF NOT EXISTS scan_paths (path TEXT PRIMARY KEY);
            DELETE FROM scan_paths;",
        )?;
        {
            let mut query = tx.prepare_cached("
                INSERT INTO notes(path, observed, observed_since, present) VALUES (?1, ?2, ?3, 1)
                ON CONFLICT(path) DO UPDATE SET
                  observed_since = CASE WHEN notes.observed IS excluded.observed THEN notes.observed_since ELSE excluded.observed_since END,
                  failures = CASE WHEN notes.observed IS excluded.observed THEN notes.failures ELSE 0 END,
                  retry_at = CASE WHEN notes.observed IS excluded.observed THEN notes.retry_at ELSE 0 END,
                  error = CASE WHEN notes.observed IS excluded.observed THEN notes.error ELSE NULL END,
                  observed = excluded.observed, present = 1
                WHERE notes.present = 0 OR notes.observed IS NOT excluded.observed
            ")?;
            for (path, stamp) in items {
                query.execute(params![path, stamp, seen])?;
                tx.execute("INSERT INTO scan_paths VALUES (?1)", [path])?;
            }
        }
        tx.execute("UPDATE notes SET present=0 WHERE present=1 AND path NOT IN (SELECT path FROM scan_paths)", [])?;
        tx.commit()?;
        Ok(())
    }

    pub fn note(&self, path: &str) -> Result<Note> {
        Ok(self.db.query_row(
            "
            SELECT source, published, completed_validator, observed_since, retry_at, failures
            FROM notes WHERE path = ?1
        ",
            [path],
            |row| {
                Ok(Note {
                    source: row.get(0)?,
                    published: row.get(1)?,
                    observed: row.get(2)?,
                    observed_since: row.get(3)?,
                    retry_at: row.get(4)?,
                    failures: row.get(5)?,
                })
            },
        )?)
    }

    pub fn complete(
        &self,
        path: &str,
        source: &str,
        published: &str,
        stamp: Option<&str>,
        entry: &str,
        title: &str,
    ) -> Result<()> {
        self.db.execute(
            "UPDATE notes SET source=?2, published=?3, completed_validator=?4, entry=?5, title=?6,
          retry_at=0, failures=0, error=NULL WHERE path=?1",
            params![path, source, published, stamp, entry, title],
        )?;
        Ok(())
    }

    pub fn unchanged(&self, path: &str, stamp: Option<&str>) -> Result<()> {
        self.db.execute("UPDATE notes SET completed_validator=?2, retry_at=0, failures=0, error=NULL WHERE path=?1", params![path, stamp])?;
        Ok(())
    }

    pub fn failure(&self, path: &str, failures: u32, error: &str) -> Result<i64> {
        let retry = now() + i64::from((15_u32 << failures.min(8)).min(3600));
        self.db.execute(
            "UPDATE notes SET failures=?2, retry_at=?3, error=?4 WHERE path=?1",
            params![path, failures, retry, error],
        )?;
        Ok(retry)
    }

    pub fn retry(&self, path: Option<&str>) -> Result<usize> {
        Ok(self.db.execute("UPDATE notes SET failures=0, retry_at=0, error=NULL, completed_validator=NULL, source=NULL
            WHERE (?1 IS NULL AND error IS NOT NULL) OR path=?1", [path])?)
    }

    pub fn lookup_transcript(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row("SELECT json FROM transcripts WHERE key=?1", [key], |row| {
                row.get(0)
            })
            .optional()?)
    }

    pub fn save_transcript(&self, key: &str, json: &str) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO transcripts VALUES (?1,?2)",
            params![key, json],
        )?;
        Ok(())
    }

    pub fn index_digest(&self) -> Result<Option<String>> {
        Ok(self
            .db
            .query_row("SELECT value FROM metadata WHERE key='index'", [], |row| {
                row.get(0)
            })
            .optional()?)
    }

    pub fn set_index_digest(&self, digest: &str) -> Result<()> {
        self.db.execute(
            "INSERT OR REPLACE INTO metadata VALUES ('index', ?1)",
            [digest],
        )?;
        Ok(())
    }

    pub fn index_rows(&self) -> Result<Vec<IndexRow>> {
        let mut query = self.db.prepare("SELECT path,title,entry FROM notes WHERE present=1 AND entry IS NOT NULL ORDER BY path")?;
        let rows = query.query_map([], |row| {
            Ok(IndexRow {
                source: row.get(0)?,
                title: row.get(1)?,
                entry: row.get(2)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }

    pub fn print_status(&self) -> Result<()> {
        let mut query = self.db.prepare("
            SELECT count(*), count(published), count(error),
            coalesce(sum(CASE WHEN error IS NULL AND (published IS NULL OR completed_validator IS NOT observed OR coalesce(completed_validator, '') NOT LIKE ?1) THEN 1 ELSE 0 END), 0)
            FROM notes WHERE present = 1
        ")?;
        let (present, published, errors, pending): (i64, i64, i64, i64) = query
            .query_row([format!("{}:%", crate::pipeline::PIPELINE_REVISION)], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?))
            })?;
        println!(
            "{present} in source, {published} published, {errors} with errors, {pending} pending"
        );
        let mut query = self.db.prepare(
            "SELECT path,error FROM notes WHERE present=1 AND error IS NOT NULL ORDER BY path",
        )?;
        for row in query.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })? {
            let (path, error) = row?;
            println!("{path}\n  {error}");
        }
        Ok(())
    }
}
