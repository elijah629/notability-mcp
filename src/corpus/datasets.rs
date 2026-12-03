//! Dataset-independent ingestion. The GPU batch reader continues to use schema 2.
use super::*;
use std::{io::BufRead, path::PathBuf};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    id: String,
    latex: String,
    strokes: Vec<Vec<Point>>,
    #[serde(default)]
    split: Option<String>,
}

fn split_for(record: &Record, hash: &[u8]) -> Result<&'static str> {
    let bucket = u16::from_be_bytes([hash[0], hash[1]]) as u32 * 100 / 65536;
    Ok(match record.split.as_deref() {
        Some("train" | "synthetic" | "symbols") => "train",
        Some("valid" | "val" | "validation") => "valid",
        Some("test") => "test",
        Some("train_valid") => if bucket < 5 { "valid" } else { "train" },
        None => if bucket < 5 { "test" } else if bucket < 10 { "valid" } else { "train" },
        Some(other) => bail!("unknown source split {other:?}"),
    })
}

/// Select immutable converted datasets, then materialize a content-keyed union.
pub fn prepare_selected(data: &crate::config::Data, names: &[String]) -> Result<PathBuf> {
    data.validate_prepare()?;
    let mut names = names.to_vec();
    names.sort();
    ensure!(!names.is_empty(), "select at least one dataset");
    ensure!(names.windows(2).all(|w| w[0] != w[1]), "duplicate dataset");
    let mut inputs = Vec::new();
    let mut key = Sha256::new();
    key.update(serde_json::to_vec(&("union-v2-human", data.max_points, data.max_tokens, data.point_spacing, data.prepare_limit_per_split))?);
    for name in &names {
        ensure!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'), "invalid dataset name {name:?}");
        ensure!(!name.to_ascii_lowercase().contains("casia"), "CASIA is not supported");
        let path = data.dataset_dir.join(name).join("ink.jsonl.gz");
        let mut file = File::open(&path).with_context(|| format!("convert dataset {name} first: {}", path.display()))?;
        key.update(serde_json::to_vec(name)?);
        let mut buf = vec![0; 1024 * 1024];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 { break; }
            key.update(&buf[..n]);
        }
        inputs.push((name, path));
    }
    let fingerprint = format!("{:x}", key.finalize());
    let cache = data.dataset_dir.join(".cache");
    fs::create_dir_all(&cache)?;
    let output = cache.join(format!("union-{fingerprint}.sqlite"));
    if output.exists() {
        ensure!(metadata(&output)?.fingerprint == fingerprint, "invalid union cache");
        eprintln!("Using cached corpus {}", output.display());
        return Ok(output);
    }
    let temp = tempfile::Builder::new().prefix(".union-").tempdir_in(&cache)?;
    let path = temp.path().join("union.sqlite");
    let mut db = Connection::open(&path)?;
    db.execute_batch(
        "PRAGMA journal_mode = OFF;
         PRAGMA synchronous = OFF;
         CREATE TABLE ink (
            id INTEGER PRIMARY KEY, sample TEXT NOT NULL UNIQUE, split TEXT NOT NULL,
            latex TEXT NOT NULL, points INTEGER NOT NULL, xy BLOB NOT NULL,
            graph TEXT NOT NULL, symbols INTEGER NOT NULL
         );
         CREATE TABLE metadata (document TEXT NOT NULL);"
    )?;
    let mut summary = Metadata {
        schema: SCHEMA, fingerprint: fingerprint.clone(), archive: names.join(","),
        max_points: data.max_points, max_tokens: data.max_tokens, limit: data.prepare_limit_per_split,
        frequencies: BTreeMap::new(), seen: BTreeMap::new(), accepted: BTreeMap::new(),
        rejected: BTreeMap::new(), rejection_examples: BTreeMap::new(), datasets: BTreeMap::new(),
    };
    let transaction = db.transaction()?;
    {
        // Hash the packed trajectory, not the dataset name: exact normalized duplicate
        // ink cannot land in both train and held-out data. Held-out always wins.
        let mut insert = transaction.prepare(
            "INSERT INTO ink VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)
             ON CONFLICT(sample) DO UPDATE SET split=excluded.split
             WHERE CASE excluded.split WHEN 'test' THEN 2 WHEN 'valid' THEN 1 ELSE 0 END
                 > CASE ink.split WHEN 'test' THEN 2 WHEN 'valid' THEN 1 ELSE 0 END"
        )?;
        for (name, source) in inputs {
            let reader = BufReader::new(MultiGzDecoder::new(BufReader::new(File::open(&source)?)));
            let mut stats = DatasetStats::default();
            let mut accepted = 0usize;
            eprintln!("Reading {name}: {}", source.display());
            for (index, line) in reader.lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                stats.read += 1;
                if stats.read.is_multiple_of(10000) { eprintln!("{name}: {} read | {accepted} usable | {} skipped | {} rejected", stats.read, stats.skipped.values().sum::<usize>(), stats.rejected.values().sum::<usize>()); }
                let record: Record = match serde_json::from_str(&line) {
                    Ok(record) => record,
                    Err(error) => {
                        *stats.rejected.entry("invalid JSON record".into()).or_default() += 1;
                        *summary.rejected.entry(name.to_string()).or_default() += 1;
                        summary.rejection_examples.entry(format!("{name}: invalid JSON")).or_insert_with(|| format!("line {}: {error}", index + 1));
                        continue;
                    }
                };
                // Exclude synthetic samples even when using a previously converted archive.
                // MathWriting is expression-only by default; HWRT provides isolated symbols.
                if record.split.as_deref() == Some("synthetic") {
                    *stats.skipped.entry("synthetic ink disabled".into()).or_default() += 1;
                    continue;
                }
                if name == "mathwriting" && record.split.as_deref() == Some("symbols") {
                    *stats.skipped.entry("isolated MathWriting symbols (expression set only)".into()).or_default() += 1;
                    continue;
                }
                let processed = (|| {
                    ensure!(!record.id.is_empty() && !record.strokes.is_empty(), "empty ink or id");
                    ensure!(record.strokes.iter().all(|s| !s.is_empty() && s.iter().flatten().all(|v| v.is_finite())), "invalid stroke");
                    let graph = parse(&record.latex).context("unsupported or malformed LaTeX")?;
                    ensure!(!graph.is_empty() && graph.len() <= data.max_tokens, "invalid graph length");
                    let (points, xy) = pack_ink(&record.strokes, data.max_points, data.point_spacing).context("trajectory normalization failed")?;
                    let graph_json = serde_json::to_string(&graph)?;
                    let mut hash = Sha256::new();
                    hash.update(&xy);
                    hash.update(graph_json.as_bytes());
                    let hash = hash.finalize();
                    let split = split_for(&record, &hash)?;
                    Ok::<_, anyhow::Error>((format!("{hash:x}"), split, points, xy, graph_json, symbol_count(&graph)))
                })();
                match processed {
                    Ok((id, split, points, xy, graph, symbols)) => {
                        *summary.seen.entry(split.into()).or_default() += 1;
                        let count = stats.accepted.entry(split.into()).or_default();
                        if data.prepare_limit_per_split.is_some_and(|limit| *count >= limit) {
                            *stats.skipped.entry("configured split limit".into()).or_default() += 1;
                            continue;
                        }
                        insert.execute(params![id, split, record.latex, points, xy, graph, symbols])?;
                        *count += 1;
                        accepted += 1;
                    }
                    Err(error) => {
                        *summary.rejected.entry(name.to_string()).or_default() += 1;
                        *stats.rejected.entry(error.to_string()).or_default() += 1;
                        if summary.rejection_examples.len() < 32 {
                            summary.rejection_examples.entry(format!("{name}: {error}"))
                                .or_insert_with(|| format!("{} | label {:?} | {error:#}", record.id, record.latex));
                        }
                    }
                }
            }
            ensure!(accepted > 0, "no usable examples from {name}: {:?}", stats.rejected);
            eprintln!("{name}: {accepted}/{} usable records (before union deduplication); {} skipped, {} rejected", stats.read, stats.skipped.values().sum::<usize>(), stats.rejected.values().sum::<usize>());
            summary.datasets.insert(name.to_string(), stats);
        }
    }
    {
        let mut stmt = transaction.prepare("SELECT split, graph FROM ink ORDER BY id")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let split: String = row.get(0)?;
            *summary.accepted.entry(split.clone()).or_default() += 1;
            {
                let graph: Vec<Row> = serde_json::from_str(row.get_ref(1)?.as_str()?)?;
                let counts = summary.frequencies.entry(split).or_default();
                for Row(symbol, ..) in graph { *counts.entry(symbol).or_default() += 1; }
            }
        }
    }
    ensure!(summary.accepted.contains_key("train"), "union contains no training examples");
    transaction.execute("CREATE INDEX ink_split ON ink(split, points, id)", [])?;
    transaction.execute("INSERT INTO metadata VALUES (?)", [serde_json::to_string(&summary)?])?;
    transaction.commit()?;
    db.close().map_err(|(_, error)| error)?;
    File::open(&path)?.sync_all()?;
    match fs::hard_link(&path, &output) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(metadata(&output)?.fingerprint == fingerprint, "invalid concurrent union cache");
        }
        Err(error) => return Err(error.into()),
    }
    for line in summary.report_lines() { eprintln!("{line}"); }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn union_is_order_independent_and_held_out_duplicates_win() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let data = crate::config::Data { dataset_dir: tmp.path().into(), ..Default::default() };
        for (name, rows) in [
            ("a", vec![("1", "x", "train"), ("2", "y", "train"), ("3", "w", "synthetic")]),
            ("b", vec![("1", "x", "test"), ("2", "z", "valid")]),
        ] {
            let directory = tmp.path().join(name);
            fs::create_dir_all(&directory)?;
            let mut writer = flate2::write::GzEncoder::new(File::create(directory.join("ink.jsonl.gz"))?, flate2::Compression::fast());
            for (id, latex, split) in rows {
                writeln!(writer, "{}", serde_json::json!({"id": id, "latex": latex, "split": split, "strokes": [[[0.,0.],[1.,1.]]]}))?;
            }
            writer.finish()?;
        }
        let first = prepare_selected(&data, &["a".into(), "b".into()])?;
        let second = prepare_selected(&data, &["b".into(), "a".into()])?;
        assert_eq!(first, second);
        let meta = metadata(&first)?;
        assert_eq!(meta.accepted.get("train"), Some(&1));
        assert_eq!(meta.accepted.get("valid"), Some(&1));
        assert_eq!(meta.accepted.get("test"), Some(&1));
        assert_eq!(meta.datasets["a"].skipped["synthetic ink disabled"], 1);
        assert_eq!(fit_vocabulary(&meta, &["train".into()])?, vec!["<pad>", "<unk>", "y"]);
        Ok(())
    }
}
