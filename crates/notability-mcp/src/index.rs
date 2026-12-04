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
    tx.execute_batch("CREATE TEMP TABLE seen(id TEXT PRIMARY KEY);")?;
    for relative in paths {
        let id = relative.to_str().expect("library paths are UTF-8");
        let raw = match library::resolve(&config.raw, &relative) { Ok(p) => p, Err(_) => continue };
        let markdown = library::readable_markdown(config, &relative).ok();
        let revision = format!("{}:{}", stamp(&raw)?, markdown.as_deref().map(stamp).transpose()?.unwrap_or_default());
        tx.execute("INSERT INTO seen VALUES (?1)", [id])?;
        let previous: Option<String> = tx.query_row("SELECT stamp FROM notes WHERE id=?1", [id], |r| r.get(0)).optional()?;
        if previous.as_deref() == Some(&revision) { continue; }
        let body = markdown.as_deref().map(|p| library::read_text(p, library::MAX_TEXT)).transpose()?.unwrap_or_default();
        let title = relative.file_stem().and_then(|x| x.to_str()).unwrap_or(id);
        tx.execute("DELETE FROM content WHERE id=?1", [id])?;
        tx.execute("INSERT INTO content(id,title,path,body) VALUES (?1,?2,?1,?3)", params![id,title,body])?;
        tx.execute("INSERT INTO notes VALUES (?1,?2) ON CONFLICT(id) DO UPDATE SET stamp=excluded.stamp", params![id,revision])?;
    }
    tx.execute("DELETE FROM content WHERE id NOT IN (SELECT id FROM seen)", [])?;
    tx.execute("DELETE FROM notes WHERE id NOT IN (SELECT id FROM seen)", [])?;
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
    fn escapes_search_syntax() {
        assert_eq!(query_tokens("Algebra 5.6 OR \"foo\""), "\"Algebra\"* AND \"5\"* AND \"6\"* AND \"OR\"* AND \"foo\"*");
    }
}
