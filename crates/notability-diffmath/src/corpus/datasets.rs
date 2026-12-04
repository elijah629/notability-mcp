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

/// Assign every real record independently of its original dataset and split.
fn split_for(hash: &[u8]) -> &'static str {
    let bucket = u16::from_be_bytes([hash[0], hash[1]]) as u32 * 100 / 65536;
    if bucket < 90 { "train" } else if bucket < 95 { "valid" } else { "test" }
}

/// Select immutable converted datasets, then materialize a content-keyed union.
pub(super) fn prepare_selected(data: &crate::config::Data, names: &[String]) -> Result<PathBuf> {
    data.validate_prepare()?;
    // Canonical folder names are also dataset identifiers. Keep the old CROHME
    // spelling accepted as an alias, but never ingest it twice.
    let mut names: Vec<String> = names.iter().map(|name| {
        if name == "crohme" { "crohme23".into() } else { name.clone() }
    }).collect();
    names.sort();
    ensure!(!names.is_empty(), "select at least one dataset");
    ensure!(names.windows(2).all(|w| w[0] != w[1]), "duplicate dataset");
    let mut inputs = Vec::new();
    let mut key = Sha256::new();
    key.update(serde_json::to_vec(&("union-v7-relast", data.max_points, data.max_tokens, data.point_spacing, data.prepare_limit_per_split))?);
    let allowed = load_allowlist(data)?;
    if let Some(allowed) = &allowed { key.update(b"vocab-allowlist-v1"); key.update(serde_json::to_vec(allowed)?); }
    for name in &names {
        ensure!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'), "invalid dataset name {name:?}");
        ensure!(!name.to_ascii_lowercase().contains("casia"), "CASIA is not supported");
        let path = data.dataset_dir.join(name).join("ink.jsonl.gz");
        let mut file = File::open(&path).with_context(|| format!("custom dataset {name} requires an existing ink.jsonl.gz: {}", path.display()))?;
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
        crate::term_err!("Using cached corpus {}", output.display());
        return Ok(output);
    }
    crate::term_err!("Pooling human ink; deterministic content-based splits: 90% train / 5% valid / 5% test (approximate)");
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
        relast_version: crate::relast::VERSION, vocabulary_filter: None, shapes: BTreeMap::new(),
    };
    let transaction = db.transaction()?;
    {
        // Identical packed trajectories always share one split, even when labels differ.
        // Exact trajectory+graph duplicates are stored only once.
        let mut insert = transaction.prepare(
            "INSERT INTO ink VALUES (NULL, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(sample) DO NOTHING"
        )?;
        for (name, source) in inputs {
            let reader = BufReader::new(MultiGzDecoder::new(BufReader::new(File::open(&source)?)));
            let mut stats = DatasetStats::default();
            let mut accepted = 0usize;
            crate::term_err!("Reading {name}: {}", source.display());
            for (index, line) in reader.lines().enumerate() {
                let line = line?;
                if line.trim().is_empty() { continue; }
                stats.read += 1;
                if stats.read.is_multiple_of(10000) { crate::term_err!("{name}: {} read | {accepted} usable | {} skipped | {} rejected", stats.read, stats.skipped.values().sum::<usize>(), stats.rejected.values().sum::<usize>()); }
                let record: Record = match serde_json::from_str(&line) {
                    Ok(record) => record,
                    Err(error) => {
                        *stats.rejected.entry("invalid JSON record".into()).or_default() += 1;
                        *summary.rejected.entry(name.to_string()).or_default() += 1;
                        summary.rejection_examples.entry(format!("{name}: invalid JSON")).or_insert_with(|| format!("line {}: {error}", index + 1));
                        continue;
                    }
                };
                // Old converter files may retain a source split; only synthetic
                // provenance matters. All other hints are ignored for partitioning.
                if record.split.as_deref() == Some("synthetic")
                    || super::native::synthetic(&record.id)
                {
                    *stats.skipped.entry("synthetic ink disabled".into()).or_default() += 1;
                    continue;
                }
                let processed = (|| {
                    ensure!(!record.id.is_empty() && !record.strokes.is_empty(), "empty ink or id");
                    ensure!(record.strokes.iter().all(|s| !s.is_empty() && s.iter().flatten().all(|v| v.is_finite())), "invalid stroke");
                    let graph = parse(&record.latex).context("unsupported or malformed LaTeX")?;
                    ensure!(!graph.is_empty() && graph.len() <= data.max_tokens, "invalid graph length");
                    let (points, xy) = pack_ink(&record.strokes, data.max_points, data.point_spacing).context("trajectory normalization failed")?;
                    let graph_json = serde_json::to_string(&graph)?;
                    let split = split_for(&Sha256::digest(&xy));
                    let mut hash = Sha256::new();
                    hash.update(&xy);
                    hash.update(graph_json.as_bytes());
                    let hash = hash.finalize();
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
            crate::term_err!("{name}: {accepted}/{} usable records (before union deduplication); {} skipped, {} rejected", stats.read, stats.skipped.values().sum::<usize>(), stats.rejected.values().sum::<usize>());
            summary.datasets.insert(name.to_string(), stats);
        }
    }
    filter_union(&transaction, &mut summary, allowed.as_ref())?;
    {
        let mut stmt = transaction.prepare("SELECT split, graph, points, symbols FROM ink ORDER BY id")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let split: String = row.get(0)?;
            *summary.accepted.entry(split.clone()).or_default() += 1;
            {
                let graph: Vec<Row> = serde_json::from_str(row.get_ref(1)?.as_str()?)?;
                summary.shapes.entry(split.clone()).or_default().record(row.get(2)?, graph.len(), row.get(3)?);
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
    crate::term_err!("Prepared combined corpus: {} retained samples | {}", summary.accepted.values().sum::<usize>(), output.display());
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn allowlist_filters_whole_samples_and_cache_key() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut data = crate::config::Data { dataset_dir: tmp.path().into(), ..Default::default() };
        let directory = tmp.path().join("custom");
        fs::create_dir_all(&directory)?;
        let mut writer = flate2::write::GzEncoder::new(File::create(directory.join("ink.jsonl.gz"))?, flate2::Compression::fast());
        for i in 1..=64 {
            for latex in ["x", "x+y"] {
                writeln!(writer, "{}", serde_json::json!({"id": format!("{i}-{latex}"), "latex": latex,
                    "strokes": [[[0.,0.],[1.,i as f64 / 64.],[2.,0.]]]}))?;
            }
        }
        writer.finish()?;
        let sets = ["custom".to_owned()];
        let unfiltered = super::super::prepare_selected(&data, &sets)?;
        let allowlist = tmp.path().join("vocab.json");
        fs::write(&allowlist, r#"["x"]"#)?;
        data.vocab_file = Some(allowlist.clone());
        let filtered = super::super::prepare_selected(&data, &sets)?;
        assert_ne!(unfiltered, filtered);
        let meta = metadata(&filtered)?;
        assert_eq!(meta.accepted.values().sum::<usize>(), 64);
        assert_eq!(meta.vocabulary_filter.as_ref().unwrap().removed.values().sum::<usize>(), 64);
        assert_eq!(fit_vocabulary(&meta, &["train".into()])?, vec!["<pad>", "<unk>", "x"]);
        for (split, count) in &meta.accepted {
            let shape = &meta.shapes[split];
            assert_eq!(shape.points.values().sum::<usize>(), *count);
            assert_eq!(shape.nodes.get(&1), Some(count));
            assert_eq!(shape.symbols.get(&1), Some(count));
            assert_eq!(meta.vocabulary_filter.as_ref().unwrap().removed.get(split), Some(count));
            assert_eq!(meta.frequencies[split]["x"], *count);
        }
        let report = meta.detailed_report_lines().join("\n");
        assert!(report.contains("64 retained | 50.00% of 128 pre-filter unique"));
        assert!(report.contains("64 excluded samples (50.00%)"));
        assert!(report.contains("Deduplicated: 0 records"));
        assert!(report.contains("single-symbol samples (100.00%)"));
        let cached = super::super::inspection_metadata(&filtered)?;
        assert_eq!(serde_json::to_value(&meta.shapes)?, serde_json::to_value(&cached.shapes)?);
        fs::write(&allowlist, r#"["<unk>"]"#)?;
        assert!(super::super::prepare_selected(&data, &sets).is_err());
        fs::write(&allowlist, r#"["z"]"#)?;
        assert!(super::super::prepare_selected(&data, &sets).is_err());
        fs::write(allowlist, r#"["y","+","x"]"#)?;
        let full = super::super::prepare_selected(&data, &sets)?;
        assert_ne!(filtered, full);
        assert_eq!(metadata(&full)?.accepted.values().sum::<usize>(), 128);
        Ok(())
    }

    #[test]
    fn split_thresholds() {
        assert_eq!(split_for(&[0, 0]), "train");
        assert_eq!(split_for(&[233, 0]), "valid");
        assert_eq!(split_for(&[255, 255]), "test");
    }

    #[test]
    fn pooled_union_ignores_source_splits_and_excludes_synthetic() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let data = crate::config::Data { dataset_dir: tmp.path().into(), ..Default::default() };
        for (name, source_split) in [("a", "train"), ("b", "test")] {
            let directory = tmp.path().join(name);
            fs::create_dir_all(&directory)?;
            let mut writer = flate2::write::GzEncoder::new(File::create(directory.join("ink.jsonl.gz"))?, flate2::Compression::fast());
            for i in 1..=64 {
                writeln!(writer, "{}", serde_json::json!({"id": i.to_string(), "latex": "x", "split": source_split,
                    "strokes": [[[0.,0.],[1.,i as f64 / 64.],[2.,0.]]]}))?;
            }
            writeln!(writer, "{}", serde_json::json!({"id": "fake", "latex": "w", "split": "synthetic", "strokes": [[[0.,0.],[2.,1.]]]}))?;
            writer.finish()?;
        }
        let first = prepare_selected(&data, &["a".into(), "b".into()])?;
        let second = prepare_selected(&data, &["b".into(), "a".into()])?;
        assert_eq!(first, second);
        let meta = metadata(&first)?;
        assert_eq!(meta.accepted.values().sum::<usize>(), 64);
        assert_eq!(meta.datasets["a"].accepted, meta.datasets["b"].accepted);
        assert_eq!(meta.datasets["a"].skipped["synthetic ink disabled"], 1);
        assert_eq!(fit_vocabulary(&meta, &["train".into()])?, vec!["<pad>", "<unk>", "x"]);
        Ok(())
    }
}
