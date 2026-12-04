//! Streaming MathWriting preparation and deterministic length-bucketed batching.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use burn::prelude::*;
use flate2::bufread::MultiGzDecoder;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rusqlite::{Connection, OpenFlags, params, params_from_iter};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub type InkBatch = (Tensor<3>, Tensor<3, Int>, Tensor<1>);

use crate::relast::{Row, encode, parse, symbol_count};

const SCHEMA: u32 = 2;
const LENGTH_BUCKET_BATCHES: usize = 32;
const INKML: &str = "http://www.w3.org/2003/InkML";
pub const SPLITS: &[&str] = &["train", "valid", "test", "synthetic", "symbols"];
pub const TRAIN_SPLITS: &[&str] = &["train", "synthetic", "symbols"];

type Point = [f64; 2];

mod datasets;
mod native;
pub use native::{prepare_selected, import_selected, dataset_available};

/// Versioned compact graph storage: symbol length + UTF-8 + three little-endian i32s.
/// The existing legacy JSON graph representation remains readable for old runs.
fn pack_graph(rows: &[Row]) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(rows.len() * 16 + 4);
    bytes.extend(u32::try_from(rows.len())?.to_le_bytes());
    for Row(symbol, relation, depth, parent) in rows {
        bytes.extend(u16::try_from(symbol.len())?.to_le_bytes());
        bytes.extend(symbol.as_bytes());
        for value in [relation, depth, parent] {
            bytes.extend(i32::try_from(*value)?.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn unpack_graph(value: rusqlite::types::ValueRef<'_>) -> Result<Vec<Row>> {
    use rusqlite::types::ValueRef;
    if let ValueRef::Text(text) = value {
        return Ok(serde_json::from_slice(text)?);
    }
    let mut input = value.as_blob()?;
    fn take<'a>(input: &mut &'a [u8], size: usize) -> Result<&'a [u8]> {
        ensure!(input.len() >= size, "truncated binary graph");
        let (head, tail) = input.split_at(size);
        *input = tail;
        Ok(head)
    }
    let n = u32::from_le_bytes(take(&mut input, 4)?.try_into()?) as usize;
    ensure!(n <= input.len() / 14, "invalid binary graph row count");
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let size = u16::from_le_bytes(take(&mut input, 2)?.try_into()?) as usize;
        let symbol = std::str::from_utf8(take(&mut input, size)?)?.to_owned();
        let mut number = || -> Result<i64> { Ok(i32::from_le_bytes(take(&mut input, 4)?.try_into()?) as i64) };
        rows.push(Row(symbol, number()?, number()?, number()?));
    }
    ensure!(input.is_empty(), "trailing bytes in binary graph");
    Ok(rows)
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct DatasetStats {
    pub read: usize,
    pub accepted: BTreeMap<String, usize>,
    pub skipped: BTreeMap<String, usize>,
    pub rejected: BTreeMap<String, usize>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Metadata {
    pub schema: u32,
    pub fingerprint: String,
    pub archive: String,
    pub max_points: usize,
    pub max_tokens: usize,
    pub limit: Option<usize>,
    pub frequencies: BTreeMap<String, BTreeMap<String, usize>>,
    pub seen: BTreeMap<String, usize>,
    pub accepted: BTreeMap<String, usize>,
    pub rejected: BTreeMap<String, usize>,
    pub rejection_examples: BTreeMap<String, String>,
    #[serde(default)]
    pub datasets: BTreeMap<String, DatasetStats>,
    #[serde(default)]
    pub relast_version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocabulary_filter: Option<VocabularyFilter>,
    #[serde(default)]
    pub shapes: BTreeMap<String, ShapeStats>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct ShapeStats {
    pub points: BTreeMap<usize, usize>,
    pub nodes: BTreeMap<usize, usize>,
    pub symbols: BTreeMap<usize, usize>,
}

impl ShapeStats {
    fn record(&mut self, points: usize, nodes: usize, symbols: usize) {
        *self.points.entry(points).or_default() += 1;
        *self.nodes.entry(nodes).or_default() += 1;
        *self.symbols.entry(symbols).or_default() += 1;
    }
}

fn distribution(counts: &BTreeMap<usize, usize>) -> String {
    let n: usize = counts.values().sum();
    if n == 0 { return "unavailable".into(); }
    let sum: u64 = counts.iter().map(|(&value, &count)| value as u64 * count as u64).sum();
    let percentile = |percent: usize| {
        let rank = n.saturating_mul(percent).div_ceil(100);
        let mut cumulative = 0usize;
        counts.iter().find_map(|(&value, &count)| {
            cumulative += count;
            (cumulative >= rank).then_some(value)
        }).unwrap_or(0)
    };
    format!("mean {:.1} | p50 {} | p95 {} | max {}",
        sum as f64 / n as f64, percentile(50), percentile(95),
        counts.last_key_value().map_or(0, |(&value, _)| value))
}

fn percent(n: usize, d: usize) -> f64 {
    if d == 0 { 0. } else { 100. * n as f64 / d as f64 }
}

#[derive(Debug, Serialize, Deserialize)]
pub struct VocabularyFilter {
    pub allowed: Vec<String>,
    pub removed: BTreeMap<String, usize>,
    pub excluded_symbols: BTreeMap<String, usize>,
}

/// A JSON array of selected ReLaST tokens. Aliases are canonicalized and
/// structural bookkeeping tokens are automatically retained.
pub(super) fn load_allowlist(data: &crate::config::Data) -> Result<Option<BTreeSet<String>>> {
    let Some(path) = &data.vocab_file else { return Ok(None); };
    let text = fs::read_to_string(path).with_context(|| format!("read vocabulary {}", path.display()))?;
    let selected: Vec<String> = serde_json::from_str(&text)
        .with_context(|| format!("{} must contain a JSON array of token strings", path.display()))?;
    ensure!(selected.iter().all(|s| !s.trim().is_empty()), "empty vocabulary token");
    let mut allowed: BTreeSet<String> = selected.into_iter()
        .filter(|s| !matches!(s.as_str(), "<pad>" | "<unk>"))
        .map(|s| crate::relast::canonical_symbol(&s).to_owned()).collect();
    ensure!(allowed.iter().any(|s| !crate::relast::structural_token(s)), "vocabulary contains no selected symbols");
    allowed.extend(["<empty>", "<table>", "<row>", "<cell>"].map(str::to_owned));
    Ok(Some(allowed))
}

/// Filter complete samples once, before publishing the immutable union. No
/// token filtering, reparsing, or additional work happens on the GPU hot path.
pub(super) fn filter_union(db: &Connection, meta: &mut Metadata, allowed: Option<&BTreeSet<String>>) -> Result<()> {
    let Some(allowed) = allowed else { return Ok(()); };
    let mut filter = VocabularyFilter {
        allowed: allowed.iter().cloned().collect(),
        removed: BTreeMap::new(), excluded_symbols: BTreeMap::new(),
    };
    let mut remove = Vec::new();
    {
        let mut stmt = db.prepare("SELECT id, split, graph FROM ink ORDER BY id")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let graph = unpack_graph(row.get_ref(2)?)?;
            let mut excluded = false;
            for Row(symbol, ..) in graph {
                if !allowed.contains(&symbol) {
                    *filter.excluded_symbols.entry(symbol).or_default() += 1;
                    excluded = true;
                }
            }
            if excluded {
                remove.push(row.get::<_, i64>(0)?);
                *filter.removed.entry(row.get::<_, String>(1)?).or_default() += 1;
            }
        }
    }
    {
        let mut delete = db.prepare("DELETE FROM ink WHERE id = ?")?;
        for id in remove { delete.execute([id])?; }
    }
    let remaining: usize = db.query_row("SELECT count(*) FROM ink WHERE split = 'train'", [], |row| row.get(0))?;
    ensure!(remaining > 0, "vocabulary allowlist excludes every training sample; add more tokens");
    meta.vocabulary_filter = Some(filter);
    Ok(())
}

fn read_ink(xml: &str, label_kind: &str) -> Result<(String, Vec<Vec<Point>>)> {
    let ink = roxmltree::Document::parse(xml)?;
    let label = ink
        .descendants()
        .find_map(|element| {
            (element.has_tag_name((INKML, "annotation"))
                && element.attribute("type") == Some(label_kind))
            .then(|| element.text())
            .flatten()
            .filter(|label| !label.is_empty())
        })
        .with_context(|| format!("missing {label_kind}"))?;
    let mut strokes = Vec::new();
    for trace in ink
        .descendants()
        .filter(|element| element.has_tag_name((INKML, "trace")))
    {
        let mut stroke = Vec::new();
        for sample in trace.text().unwrap_or_default().split(',') {
            let mut fields = sample.split_whitespace();
            let Some(x) = fields.next() else { continue };
            let y = fields
                .next()
                .context("trace point is missing a coordinate")?;
            let point = [x.parse::<f64>()?, y.parse::<f64>()?];
            ensure!(
                point.iter().all(|value| value.is_finite()),
                "nonfinite coordinate"
            );
            if stroke.last() != Some(&point) {
                stroke.push(point);
            }
        }
        if !stroke.is_empty() {
            strokes.push(stroke);
        }
    }
    ensure!(!strokes.is_empty(), "empty ink");
    Ok((label.to_owned(), strokes))
}

fn pack_ink(strokes: &[Vec<Point>], budget: usize, spacing: f64) -> Result<(usize, Vec<u8>)> {
    let mut min = [f64::INFINITY; 2];
    let mut max = [f64::NEG_INFINITY; 2];
    for &[x, y] in strokes.iter().flatten() {
        min = [min[0].min(x), min[1].min(y)];
        max = [max[0].max(x), max[1].max(y)];
    }
    let center = [(min[0] + max[0]) / 2., (min[1] + max[1]) / 2.];
    let scale = (max[0] - min[0]).max(max[1] - min[1]).max(1e-6) / 2.;
    let arcs: Vec<_> = strokes
        .iter()
        .map(|stroke| {
            let mut path = Vec::with_capacity(stroke.len());
            path.push(0.0);
            let mut distance = 0.0;
            for pair in stroke.windows(2) {
                distance += (pair[1][0] - pair[0][0]).hypot(pair[1][1] - pair[0][1]);
                path.push(distance);
            }
            (path, distance)
        })
        .collect();
    let minimum = arcs
        .iter()
        .map(|(_, length)| 1 + usize::from(*length > 0.))
        .sum::<usize>();
    ensure!(
        minimum <= budget,
        "point budget cannot preserve all stroke endpoints"
    );
    let desired: Vec<_> = arcs
        .iter()
        .map(|(_, length)| ((length / scale / spacing).ceil() - 1.).clamp(0., 63.) as usize)
        .collect();
    let density = ((budget - minimum) as f64 / desired.iter().sum::<usize>().max(1) as f64).min(1.);
    let mut packed = Vec::with_capacity((minimum + desired.iter().sum::<usize>()).min(budget) * 12);
    for ((stroke, (path, length)), extra) in strokes.iter().zip(arcs).zip(desired) {
        let intervals = if length == 0. {
            0
        } else {
            1 + (extra as f64 * density) as usize
        };
        let mut segment = 0;
        for index in 0..=intervals {
            let [x, y] = if intervals == 0 {
                stroke[0]
            } else {
                let distance = length * index as f64 / intervals as f64;
                while segment + 2 < path.len() && path[segment + 1] < distance {
                    segment += 1;
                }
                let width = path[segment + 1] - path[segment];
                let fraction = if width > 0. {
                    (distance - path[segment]) / width
                } else {
                    0.
                };
                let a = stroke[segment];
                let b = stroke[segment + 1];
                [
                    a[0] + fraction * (b[0] - a[0]),
                    a[1] + fraction * (b[1] - a[1]),
                ]
            };
            let x = ((x - center[0]) / scale) as f32;
            let y = ((y - center[1]) / scale) as f32;
            ensure!(
                x.is_finite() && y.is_finite(),
                "nonfinite normalized coordinate"
            );
            for value in [x, y, if index == 0 { 1.0 } else { 0.0 }] {
                packed.extend(value.to_le_bytes());
            }
        }
    }
    Ok((packed.len() / 12, packed))
}

pub fn prepare(
    archive: &Path,
    output: &Path,
    splits: &[String],
    limit: Option<usize>,
    max_points: usize,
    max_tokens: usize,
    spacing: f64,
) -> Result<Metadata> {
    ensure!(
        !output.exists(),
        "output already exists: {}",
        output.display()
    );
    ensure!(
        max_points >= 4 && max_points.is_multiple_of(4),
        "max_points must be divisible by four"
    );
    ensure!(
        max_tokens > 0 && limit != Some(0),
        "invalid corpus size limit"
    );
    ensure!(
        spacing.is_finite() && spacing > 0.,
        "stroke spacing must be positive and finite"
    );
    ensure!(
        splits
            .iter()
            .any(|split| TRAIN_SPLITS.contains(&split.as_str())),
        "prepare at least one training split"
    );
    let parent = output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = tempfile::Builder::new()
        .prefix(".mathwriting-")
        .tempdir_in(parent)?;
    let db_path = temporary.path().join("corpus.sqlite");
    let mut db = Connection::open(&db_path)?;
    db.execute_batch(
        "PRAGMA journal_mode = OFF;
         PRAGMA synchronous = OFF;
         CREATE TABLE ink (
            id INTEGER PRIMARY KEY, sample TEXT NOT NULL, split TEXT NOT NULL,
            latex TEXT NOT NULL, points INTEGER NOT NULL, xy BLOB NOT NULL,
            graph TEXT NOT NULL, symbols INTEGER NOT NULL, UNIQUE(split, sample)
         );
         CREATE TABLE metadata (document TEXT NOT NULL);",
    )?;
    let mut summary = Metadata {
        schema: SCHEMA,
        fingerprint: String::new(),
        archive: archive
            .file_name()
            .context("archive must have a file name")?
            .to_string_lossy()
            .into_owned(),
        max_points,
        max_tokens,
        limit,
        frequencies: BTreeMap::new(),
        seen: BTreeMap::new(),
        accepted: BTreeMap::new(),
        rejected: BTreeMap::new(),
        rejection_examples: BTreeMap::new(),
        datasets: BTreeMap::new(),
        relast_version: crate::relast::VERSION,
        vocabulary_filter: None,
        shapes: BTreeMap::new(),
    };
    let transaction = db.transaction()?;
    let file = File::open(archive)
        .with_context(|| format!("open MathWriting archive {}", archive.display()))?;
    let compressed = MultiGzDecoder::new(BufReader::with_capacity(1024 * 1024, file));
    let mut tar = tar::Archive::new(compressed);
    let mut digest = Sha256::new();
    let mut total = 0;
    let mut xml = String::new();
    {
        let mut insert =
            transaction.prepare("INSERT INTO ink VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)")?;
        for entry in tar.entries()? {
            let mut entry = entry?;
            if !entry.header().entry_type().is_file() {
                continue;
            }
            let path = entry.path()?.into_owned();
            let Some(split) = path
                .parent()
                .and_then(Path::file_name)
                .and_then(|name| name.to_str())
            else {
                continue;
            };
            if path.extension().and_then(|name| name.to_str()) != Some("inkml")
                || !splits.iter().any(|name| name == split)
                || limit
                    .is_some_and(|limit| summary.accepted.get(split).copied().unwrap_or(0) >= limit)
            {
                continue;
            }
            *summary.seen.entry(split.to_owned()).or_default() += 1;
            let sample = path
                .file_stem()
                .and_then(|name| name.to_str())
                .context("invalid sample path")?;
            xml.clear();
            entry.read_to_string(&mut xml)?;
            let record = (|| {
                let label_kind = if split == "symbols" {
                    "label"
                } else {
                    "normalizedLabel"
                };
                let (latex, strokes) = read_ink(&xml, label_kind)?;
                let graph = parse(&latex)?;
                ensure!(graph.len() <= max_tokens, "graph exceeds token budget");
                let (points, xy) = pack_ink(&strokes, max_points, spacing)?;
                Ok::<_, anyhow::Error>((latex, graph, points, xy))
            })();
            let (latex, graph, points, xy) = match record {
                Ok(record) => record,
                Err(error) => {
                    *summary.rejected.entry(split.to_owned()).or_default() += 1;
                    if summary.rejection_examples.len() < 16 {
                        summary
                            .rejection_examples
                            .entry(error.to_string())
                            .or_insert_with(|| path.display().to_string());
                    }
                    continue;
                }
            };
            let count = symbol_count(&graph);
            summary.shapes.entry(split.to_owned()).or_default().record(points, graph.len(), count as usize);
            let graph_json = serde_json::to_string(&graph)?;
            insert.execute(params![sample, split, latex, points, xy, graph_json, count])?;
            let header = serde_json::to_vec(&(sample, split, &latex, points, &graph_json))?;
            digest.update(header);
            digest.update(xy);
            *summary.accepted.entry(split.to_owned()).or_default() += 1;
            if TRAIN_SPLITS.contains(&split) {
                let vocabulary = summary.frequencies.entry(split.to_owned()).or_default();
                for Row(symbol, ..) in graph {
                    *vocabulary.entry(symbol).or_default() += 1;
                }
            }
            total += 1usize;
            if total.is_multiple_of(10_000) {
                crate::term_err!(
                    "Prepared {:?}  skipped {:?}",
                    summary.accepted, summary.rejected
                );
            }
            if limit.is_some_and(|limit| {
                splits.iter().all(|split| {
                    summary
                        .accepted
                        .get(split)
                        .is_some_and(|count| *count >= limit)
                })
            }) {
                break;
            }
        }
    }
    ensure!(
        !summary.frequencies.is_empty()
            && splits
                .iter()
                .all(|split| summary.accepted.contains_key(split)),
        "missing requested MathWriting rows or training vocabulary: {:?}",
        summary.accepted
    );
    summary.fingerprint = format!("{:x}", digest.finalize());
    transaction.execute("CREATE INDEX ink_split ON ink(split, points, id)", [])?;
    transaction.execute(
        "INSERT INTO metadata VALUES (?)",
        [serde_json::to_string(&summary)?],
    )?;
    transaction.commit()?;
    db.close().map_err(|(_, error)| error)?;
    File::open(&db_path)?.sync_all()?;
    fs::hard_link(&db_path, output)
        .with_context(|| format!("publish corpus to {}", output.display()))?;
    Ok(summary)
}

fn connect(path: &Path) -> Result<Connection> {
    let connection = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("open prepared MathWriting corpus {}", path.display()))?;
    connection.pragma_update(None, "mmap_size", 256 * 1024 * 1024)?;
    Ok(connection)
}

pub fn metadata(path: &Path) -> Result<Metadata> {
    let db = connect(path)?;
    let document: String = db.query_row("SELECT document FROM metadata", [], |row| row.get(0))?;
    let result: Metadata = serde_json::from_str(&document)?;
    ensure!(
        result.schema == SCHEMA,
        "corpus schema differs; prepare a new database"
    );
    Ok(result)
}

/// Old immutable caches lack shape histograms. Inspect can recover them
/// explicitly; normal training startup only reads cached metadata.
pub fn inspection_metadata(path: &Path) -> Result<Metadata> {
    let mut meta = metadata(path)?;
    if meta.shapes.is_empty() {
        let db = connect(path)?;
        let mut stmt = db.prepare("SELECT split, points, graph, symbols FROM ink")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let split: String = row.get(0)?;
            let points: usize = row.get(1)?;
            let graph = unpack_graph(row.get_ref(2)?)?;
            let symbols: usize = row.get(3)?;
            meta.shapes.entry(split).or_default().record(points, graph.len(), symbols);
        }
    }
    Ok(meta)
}

impl Metadata {
    pub fn report_lines(&self) -> Vec<String> {
        self.report(false)
    }

    pub fn detailed_report_lines(&self) -> Vec<String> {
        self.report(true)
    }

    fn report(&self, detailed: bool) -> Vec<String> {
        let retained: usize = self.accepted.values().sum();
        let filtered = self.vocabulary_filter.as_ref().map_or(0, |f| f.removed.values().sum::<usize>());
        let unique = retained + filtered;
        let mut lines = vec![
            format!("=== DATASET | {} ===", self.archive),
            format!("Corpus fingerprint: {}", self.fingerprint),
            format!("Limits: {} points | {} graph nodes | ReLaST v{}", self.max_points, self.max_tokens, self.relast_version),
        ];
        if !self.datasets.is_empty() {
            let read: usize = self.datasets.values().map(|s| s.read).sum();
            let usable: usize = self.datasets.values().map(|s| s.accepted.values().sum::<usize>()).sum();
            let skipped: usize = self.datasets.values().map(|s| s.skipped.values().sum::<usize>()).sum();
            let synthetic: usize = self.datasets.values().map(|s| s.skipped.get("synthetic ink disabled").copied().unwrap_or(0)).sum();
            let rejected: usize = self.datasets.values().map(|s| s.rejected.values().sum::<usize>()).sum();
            lines.push(format!("Source records: {read} read | {usable} usable | {skipped} skipped ({synthetic} synthetic) | {rejected} rejected"));
            for (name, stats) in &self.datasets {
                let accepted: usize = stats.accepted.values().sum();
                let skipped: usize = stats.skipped.values().sum();
                let rejected: usize = stats.rejected.values().sum();
                lines.push(format!("  {name}: {} read | {accepted} usable | {skipped} skipped | {rejected} rejected | {:.2}% accepted among usable + rejected",
                    stats.read, percent(accepted, accepted + rejected)));
                if detailed {
                    lines.push(format!("    Before dedup/filter: train {} | valid {} | test {}",
                        stats.accepted.get("train").copied().unwrap_or(0),
                        stats.accepted.get("valid").copied().unwrap_or(0),
                        stats.accepted.get("test").copied().unwrap_or(0)));
                    for (reason, count) in &stats.skipped { lines.push(format!("    skipped {count}: {reason}")); }
                    for (reason, count) in &stats.rejected { lines.push(format!("    rejected {count}: {reason}")); }
                }
            }
            lines.push(format!("Deduplicated: {} records | {unique} unique before vocabulary filtering", usable.saturating_sub(unique)));
        }
        lines.push(format!("Combined unique samples: {retained} retained | {:.2}% of {unique} pre-filter unique", percent(retained, unique)));
        if let Some(filter) = &self.vocabulary_filter {
            lines.push(format!("Vocabulary filter: {} canonical allowlist entries (including structural syntax) | {filtered} excluded samples ({:.2}%) | {} excluded token types",
                filter.allowed.len(), percent(filtered, unique), filter.excluded_symbols.len()));
            let mut symbols: Vec<_> = filter.excluded_symbols.iter().collect();
            symbols.sort_by(|a,b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            let count = if detailed { symbols.len() } else { symbols.len().min(8) };
            for (symbol, occurrences) in symbols.iter().take(count) {
                lines.push(format!("  excluded symbol {symbol:?}: {occurrences} occurrences"));
            }
            if count < symbols.len() {
                lines.push(format!("  ... {} more excluded types; use inspect for the complete report", symbols.len() - count));
            }
        } else {
            lines.push("Vocabulary filter: disabled (all parsed symbols retained)".into());
        }
        lines.push("=== FINAL SPLITS ===".into());
        for (split, &count) in &self.accepted {
            let removed = self.vocabulary_filter.as_ref().and_then(|f| f.removed.get(split)).copied().unwrap_or(0);
            let frequencies = self.frequencies.get(split);
            let token_types = frequencies.map_or(0, |f| f.len());
            let occurrences = frequencies.map_or(0, |f| f.values().sum::<usize>());
            lines.push(format!("  {split:<7} {count:>8} samples | {:>6.2}% of final corpus | {removed} excluded | {:.2}% retained | {token_types} token types | {occurrences} graph nodes",
                percent(count, retained), percent(count, count + removed)));
            if let Some(shape) = self.shapes.get(split) {
                lines.push(format!("    Points: {}", distribution(&shape.points)));
                lines.push(format!("    Graph nodes: {}", distribution(&shape.nodes)));
                let singles = shape.symbols.get(&1).copied().unwrap_or(0);
                lines.push(format!("    Visible symbols: {} | {singles} single-symbol samples ({:.2}%)",
                    distribution(&shape.symbols), percent(singles, count)));
            }
        }
        // A filtered-out split is absent from accepted but still needs to be shown.
        if let Some(filter) = &self.vocabulary_filter {
            for (split, count) in &filter.removed {
                if !self.accepted.contains_key(split) {
                    lines.push(format!("WARNING: {split} has 0 retained samples | {count} excluded"));
                }
            }
        }
        if self.shapes.is_empty() {
            lines.push("Length statistics: not stored in this older cache; use inspect to calculate them".into());
        }
        if let Some(train) = self.frequencies.get("train") {
            let total: usize = train.values().sum();
            let mut frequent: Vec<_> = train.iter().collect();
            frequent.sort_by(|a,b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
            lines.push(format!("Vocabulary: {} observed train graph tokens | {} model IDs including pad/unk | {total} occurrences", train.len(), train.len() + 2));
            let rare = train.values().filter(|&&n| n < 100).count();
            lines.push(format!("Rare training tokens: {rare} types with fewer than 100 occurrences"));
            for split in ["valid", "test"] {
                if let Some(held_out) = self.frequencies.get(split) {
                    let unseen: Vec<_> = held_out.iter().filter(|(symbol, _)| !train.contains_key(*symbol)).collect();
                    let count = unseen.iter().map(|(_, n)| **n).sum::<usize>();
                    let all = held_out.values().sum::<usize>();
                    lines.push(format!("  {split} unseen in train: {} types | {count}/{all} occurrences ({:.4}%)",
                        unseen.len(), percent(count, all)));
                }
            }
            let n = if detailed { frequent.len() } else { frequent.len().min(8) };
            for (symbol, count) in frequent.iter().take(n) {
                lines.push(format!("  training token {symbol:?}: {count} occurrences"));
            }
        }
        if detailed {
            for (reason, example) in &self.rejection_examples {
                lines.push(format!("  rejection example [{reason}]: {example}"));
            }
        }
        lines
    }

    /// Show aliases that will reuse existing token IDs, without modifying either the
    /// checkpoint vocabulary or the cached source graph.
    pub fn alias_matches(&self, splits: &[String], tokens: &[String]) -> Vec<(String, String, usize)> {
        let known: HashMap<String, i64> = tokens.iter().cloned().zip(0_i64..).collect();
        let mut matched = BTreeMap::<(String, String), usize>::new();
        for split in splits {
            if let Some(counts) = self.frequencies.get(split) {
                for (symbol, count) in counts {
                    if let Some((target, _)) = crate::relast::resolve_symbol(symbol, &known)
                        && target != symbol.as_str()
                    {
                        *matched.entry((symbol.clone(), target.to_owned())).or_default() += count;
                    }
                }
            }
        }
        let mut matched: Vec<_> = matched.into_iter().map(|((from, to), count)| (from, to, count)).collect();
        matched.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        matched
    }

    pub fn unknown_symbols(&self, splits: &[String], tokens: &[String]) -> (usize, Vec<(String, usize)>) {
        let known: HashMap<String, i64> = tokens.iter().cloned().zip(0_i64..).collect();
        let mut total = 0usize;
        let mut unknown = BTreeMap::<String, usize>::new();
        for split in splits {
            if let Some(counts) = self.frequencies.get(split) {
                for (symbol, count) in counts {
                    total += count;
                    if crate::relast::resolve_symbol(symbol, &known).is_none() { *unknown.entry(symbol.clone()).or_default() += count; }
                }
            }
        }
        let mut unknown: Vec<_> = unknown.into_iter().collect();
        unknown.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        (total, unknown)
    }
}

pub fn fit_vocabulary(data: &Metadata, splits: &[String]) -> Result<Vec<String>> {
    let mut frequencies = HashMap::new();
    for split in splits {
        let counts = data
            .frequencies
            .get(split)
            .with_context(|| format!("prepare training split {split} first"))?;
        for (symbol, count) in counts {
            *frequencies.entry(symbol.as_str()).or_insert(0usize) += count;
        }
    }
    ensure!(!frequencies.is_empty(), "no training vocabulary found");
    let mut symbols: Vec<_> = frequencies.into_iter().collect();
    symbols.sort_unstable_by(|(left, left_count), (right, right_count)| {
        right_count.cmp(left_count).then_with(|| left.cmp(right))
    });
    let mut tokens = vec!["<pad>".to_owned(), "<unk>".to_owned()];
    tokens.extend(symbols.into_iter().map(|(symbol, _)| symbol.to_owned()));
    Ok(tokens)
}

pub struct BatchSource {
    db: Connection,
    ids: Vec<i64>,
    plan: Vec<i64>,
    batch_order: Vec<usize>,
    vocabulary: HashMap<String, i64>,
    batch_size: usize,
    seed: u64,
    epoch: Option<(usize, bool)>,
}

type EncodedRow = (usize, Vec<u8>, Vec<i64>, i64);

impl BatchSource {
    pub fn new(
        path: &Path,
        splits: &[String],
        batch_size: usize,
        seed: u64,
        vocabulary: &[String],
        fraction: f64,
        max_examples: Option<usize>,
    ) -> Result<Self> {
        ensure!(!splits.is_empty(), "select at least one split");
        ensure!(
            (1..=32766).contains(&batch_size),
            "batch size must be in 1..=32766"
        );
        ensure!(
            fraction > 0. && fraction <= 1.,
            "dataset fraction must be in (0, 1]"
        );
        ensure!(max_examples != Some(0), "max_examples must be positive");

        let db = connect(path)?;
        let mut sorted = {
            let sql = format!(
                "SELECT id, points FROM ink WHERE split IN ({}) ORDER BY points, id",
                placeholders(splits.len()),
            );
            let mut stmt = db.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(splits))?;
            let mut sorted = Vec::new();
            while let Some(row) = rows.next()? {
                sorted.push((row.get::<_, i64>(0)?, row.get::<_, usize>(1)?));
            }
            sorted
        };
        ensure!(
            !sorted.is_empty(),
            "no prepared rows for {}",
            splits.join(", ")
        );
        let size = (((sorted.len() as f64 * fraction).ceil() as usize).max(1))
            .min(max_examples.unwrap_or(usize::MAX));
        if size < sorted.len() {
            // Subset before bucketing so size controls retain a mix of expression lengths.
            let (selected, _) = sorted.partial_shuffle(&mut StdRng::seed_from_u64(seed), size);
            selected.sort_unstable_by_key(|&(id, points)| (points, id));
        }
        let ids = sorted
            .iter()
            .rev()
            .take(size)
            .rev()
            .map(|&(id, _)| id)
            .collect();
        let vocabulary = crate::relast::encoding_vocabulary(vocabulary);
        Ok(Self {
            db,
            ids,
            vocabulary,
            batch_size,
            seed,
            epoch: None,
            plan: Vec::new(),
            batch_order: Vec::new(),
        })
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn batches(&self) -> usize {
        self.ids.len().div_ceil(self.batch_size)
    }

    fn plan(&mut self, epoch: usize, shuffle: bool) {
        if self.epoch == Some((epoch, shuffle)) {
            return;
        }
        self.plan.clone_from(&self.ids);
        self.batch_order.clear();
        let batches = self.batches();
        self.batch_order.extend(0..batches);
        if shuffle {
            let mut rng = StdRng::seed_from_u64(self.seed.wrapping_add(epoch as u64));
            for bucket in self
                .plan
                .chunks_mut(self.batch_size * LENGTH_BUCKET_BATCHES)
            {
                bucket.shuffle(&mut rng);
            }
            self.batch_order.shuffle(&mut rng);
        }
        self.epoch = Some((epoch, shuffle));
    }

    fn batch_range(&mut self, step: usize, shuffled: bool) -> std::ops::Range<usize> {
        let batches = self.batches();
        self.plan(step / batches, shuffled);
        let offset = self.batch_order[step % batches] * self.batch_size;
        offset..(offset + self.batch_size).min(self.plan.len())
    }

    pub fn batch_ids(&mut self, step: usize, shuffled: bool) -> Vec<i64> {
        let range = self.batch_range(step, shuffled);
        self.plan[range].to_vec()
    }

    pub fn selection_ids(&self) -> &[i64] {
        &self.ids
    }

    pub fn batch_len(&mut self, step: usize, shuffled: bool) -> usize {
        self.batch_range(step, shuffled).len()
    }

    pub fn packed_batch_order(
        &mut self,
        update: std::ops::Range<usize>,
        pack: usize,
    ) -> Vec<usize> {
        let mut order: Vec<_> = update.collect();
        let full = order.len() / pack * pack;
        if pack > 1 && full > pack {
            // Batches in the same source bucket draw from a similar range of
            // ink lengths. Group them before uploading any batch tensors.
            let bucket_size = self.batch_size * LENGTH_BUCKET_BATCHES;
            order[..full]
                .sort_by_cached_key(|&index| self.batch_range(index, true).start / bucket_size);
        }
        order
    }

    pub fn batch(&mut self, step: usize, device: &Device, shuffled: bool) -> Result<InkBatch> {
        self.batch_with_staging(step, device, shuffled, false)
    }

    pub fn batch_with_staging(
        &mut self,
        step: usize,
        device: &Device,
        shuffled: bool,
        pin: bool,
    ) -> Result<InkBatch> {
        let range = self.batch_range(step, shuffled);
        let group = &self.plan[range];
        let query = format!(
            "SELECT id, points, xy, graph, symbols FROM ink WHERE id IN ({})",
            placeholders(group.len())
        );
        let mut stmt = self.db.prepare_cached(&query)?;
        let mut rows = stmt.query(params_from_iter(group))?;
        let mut records: HashMap<i64, EncodedRow> = HashMap::with_capacity(group.len());
        let mut max_points = 0;
        let mut max_tokens = 0;
        while let Some(row) = rows.next()? {
            let points: usize = row.get(1)?;
            let xy: Vec<u8> = row.get(2)?;
            let graph = unpack_graph(row.get_ref(3)?)?;
            ensure!(
                xy.len() == points * 12 && points > 0 && !graph.is_empty(),
                "invalid cached ink row"
            );
            max_points = max_points.max(points);
            max_tokens = max_tokens.max(graph.len());
            records.insert(
                row.get(0)?,
                (points, xy, encode(&graph, &self.vocabulary), row.get(4)?),
            );
        }
        let points = max_points.next_multiple_of(4);
        let batch = group.len();
        let mut ink = vec![0.; batch * points * 4];
        let mut tree = vec![0; batch * max_tokens * 4];
        let mut counts = Vec::with_capacity(batch);
        for (index, id) in group.iter().enumerate() {
            let Some((n, xy, graph, count)) = records.remove(id) else {
                bail!("cached ink row {id} is missing");
            };
            let entries = &mut ink[index * points * 4..][..n * 4];
            for (record, ink) in xy.chunks_exact(12).zip(entries.chunks_exact_mut(4)) {
                for (column, bytes) in ink[..3].iter_mut().zip(record.chunks_exact(4)) {
                    *column = f32::from_le_bytes(bytes.try_into()?);
                }
                ink[3] = 1.;
            }
            let start = index * max_tokens * 4;
            tree[start..start + graph.len()].copy_from_slice(&graph);
            counts.push(count as f32);
        }
        let mut data = [
            TensorData::new(ink, [batch, points, 4]),
            TensorData::new(tree, [batch, max_tokens, 4]),
            TensorData::new(counts, [batch]),
        ];
        if pin {
            device.staging(data.iter_mut());
        }
        let [ink, tree, counts] = data;
        Ok((
            Tensor::from_data(ink, device),
            Tensor::from_data(tree, device),
            Tensor::from_data(counts, device),
        ))
    }
}

fn placeholders(size: usize) -> String {
    vec!["?"; size].join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_batch_order_keeps_update_members_and_tail() {
        let ids: Vec<_> = (0..128).collect();
        let mut source = BatchSource {
            db: Connection::open_in_memory().unwrap(),
            plan: ids.clone(),
            ids,
            batch_order: vec![96, 1, 64, 32, 97, 2, 65, 33, 0],
            vocabulary: HashMap::new(),
            batch_size: 1,
            seed: 0,
            epoch: Some((0, true)),
        };

        assert_eq!(
            source.packed_batch_order(0..9, 2),
            [1, 5, 3, 7, 2, 6, 0, 4, 8]
        );
        assert_eq!(source.packed_batch_order(0..3, 2), [0, 1, 2]);
        assert_eq!(
            source.packed_batch_order(0..9, 1),
            (0..9).collect::<Vec<_>>()
        );
    }
}
