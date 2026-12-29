//! Derived, rebuildable index of the immutable backup library.
use std::{path::Path, time::Duration};
use anyhow::{Result, ensure};
use rusqlite::{Connection, params, OptionalExtension};
use serde_json::{Value, json};
use crate::{config::Config, library};

fn open(config: &Config) -> Result<Connection> {
    let db = Connection::open(&config.index)?;
    db.busy_timeout(Duration::from_secs(5))?;
    db.execute_batch("PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS notes(id TEXT PRIMARY KEY, stamp TEXT NOT NULL);
        CREATE VIRTUAL TABLE IF NOT EXISTS content USING fts5(id UNINDEXED, title, path, body, tokenize='unicode61 remove_diacritics 2');")?;
    Ok(db)
}

fn stamp(path: &Path) -> Result<String> {
    let m = path.metadata()?;
    Ok(format!("{}:{:?}", m.len(), m.modified()?))
}

pub fn refresh(config: &Config) -> Result<()> {
    let paths = library::list(&config.raw, Path::new(""))?;
    let mut db = open(config)?;
    let tx = db.transaction()?;
    // FTS5 stores id as UNINDEXED. Remove all stale rows in one pass, then
    // stream the replacement bodies into the same transaction.
    tx.execute_batch("CREATE TEMP TABLE unchanged(id TEXT PRIMARY KEY);")?;
    let mut changed = Vec::new();
    for relative in paths {
        let id = relative.to_str().expect("library paths are UTF-8");
        let raw = match library::resolve(&config.raw, &relative) { Ok(p) => p, Err(_) => continue };
        let markdown = library::markdown_for(config, &relative, &raw).ok();
        let raw_stamp = stamp(&raw)?;
        let revision = match markdown.as_deref() {
            Some(p) if p == raw => format!("{raw_stamp}:{raw_stamp}"),
            Some(p) => format!("{raw_stamp}:{}", stamp(p)?),
            None => format!("{raw_stamp}:"),
        };
        let previous: Option<String> = tx.prepare_cached("SELECT stamp FROM notes WHERE id=?1")?
            .query_row([id], |r| r.get(0)).optional()?;
        if previous.as_deref() == Some(&revision) {
            tx.prepare_cached("INSERT INTO unchanged VALUES (?1)")?.execute([id])?;
        } else {
            changed.push((relative, revision));
        }
    }
    if tx.execute("DELETE FROM notes WHERE id NOT IN (SELECT id FROM unchanged)", [])? > 0 {
        tx.execute("DELETE FROM content WHERE id NOT IN (SELECT id FROM unchanged)", [])?;
    }
    for (relative, revision) in changed {
        let id = relative.to_str().expect("library paths are UTF-8");
        let markdown = library::readable_markdown(config, &relative).ok();
        let body = markdown.as_deref().map(|p| library::read_text(p, library::MAX_TEXT)).transpose()?.unwrap_or_default();
        let title = relative.file_stem().and_then(|x| x.to_str()).unwrap_or(id);
        tx.prepare_cached("INSERT INTO content(id,title,path,body) VALUES (?1,?2,?1,?3)")?
            .execute(params![id,title,body])?;
        tx.prepare_cached("INSERT INTO notes VALUES (?1,?2)")?.execute(params![id,revision])?;
    }
    tx.commit()?;
    Ok(())
}

fn query_tokens(query: &str) -> String {
    query.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| format!("\"{s}\"*"))
        .collect::<Vec<_>>().join(" AND ")
}

pub fn search(config: &Config, query: &str) -> Result<Value> {
    ensure!(!query.trim().is_empty() && query.len() <= 512, "Provide a search query of up to 512 bytes");
    let terms = query_tokens(query);
    ensure!(!terms.is_empty(), "Provide searchable words or numbers");
    let db = open(config)?;
    let mut stmt = db.prepare("SELECT id,title,snippet(content,3,'[',']',' … ',32)
        FROM content WHERE content MATCH ?1
        ORDER BY CASE WHEN lower(title)=lower(?2) THEN 0 WHEN instr(lower(title),lower(?2))>0 THEN 1 ELSE 2 END,
        bm25(content,0,12,4,1),id LIMIT 25")?;
    let rows = stmt.query_map(params![terms,query], |r| Ok((r.get::<_,String>(0)?,r.get::<_,String>(1)?,r.get::<_,String>(2)?)))?;
    let mut results = Vec::new();
    for row in rows {
        let (id,title,snippet) = row?;
        if library::resolve(&config.raw, Path::new(&id)).is_err() { continue; }
        results.push(json!({"id":id,"title":title,"url":library::url(config,&id),"snippet":snippet,"files":library::available(config,&id)}));
    }
    Ok(json!({"results":results}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn refresh_replaces_changed_rows_and_drops_deleted_notes() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("test.toml");
        std::fs::write(&path, "")?;
        let cfg = Config::read(&path)?;
        let write = |name: &str, text: &str| std::fs::write(cfg.raw.join(name), text);
        write("a.md", "unchanged")?;
        write("b.md", "before")?;
        write("c.md", "removed")?;
        refresh(&cfg)?;
        write("b.md", "replacement")?;
        std::fs::rename(cfg.raw.join("c.md"), cfg.raw.join("d.md"))?;
        refresh(&cfg)?;
        refresh(&cfg)?;
        let db = open(&cfg)?;
        let mut stmt = db.prepare("SELECT id,body FROM content ORDER BY id")?;
        let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        assert_eq!(rows, vec![
            ("a.md".to_owned(), "unchanged".to_owned()),
            ("b.md".to_owned(), "replacement".to_owned()),
            ("d.md".to_owned(), "removed".to_owned()),
        ]);
        Ok(())
    }

    #[test]
    fn escapes_search_syntax() {
        assert_eq!(query_tokens("Algebra 5.6 OR \"foo\""), "\"Algebra\"* AND \"5\"* AND \"6\"* AND \"OR\"* AND \"foo\"*");
    }
}
