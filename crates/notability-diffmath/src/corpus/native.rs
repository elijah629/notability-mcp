//! Native archive -> model-ready binary SQLite. No extracted archives or JSONL.
use super::*;
use crate::config::Data;
use rayon::prelude::*;
use std::{io::BufRead, path::PathBuf, time::Instant};

const FORMAT: &str = "native-human-v5-relast";
const CHUNK: usize = 256;
const CREATE: &str = "PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF;
    CREATE TABLE ink(id INTEGER PRIMARY KEY, sample TEXT NOT NULL UNIQUE,
    split TEXT NOT NULL, latex TEXT NOT NULL, points INTEGER NOT NULL,
    xy BLOB NOT NULL, graph BLOB NOT NULL, symbols INTEGER NOT NULL);
    CREATE TABLE metadata(document TEXT NOT NULL);";

fn canonical(name: &str) -> &str { if name == "crohme" { "crohme23" } else { name } }

fn archive_name(name: &str) -> Option<&'static str> {
    match canonical(name) {
        "mathwriting" => Some("mathwriting-2024.tgz"),
        "crohme23" => Some("CROHME23.zip"),
        "hwrt" => Some("HWRT-2015-01-28.tar"),
        _ => None,
    }
}

pub fn dataset_available(root: &Path, name: &str) -> bool {
    let folder = root.join(canonical(name));
    archive_name(name).is_some_and(|file| folder.join(file).is_file())
        || folder.join("ink.jsonl.gz").is_file()
}

fn selected_names(names: &[String]) -> Result<Vec<String>> {
    let mut names: Vec<_> = names.iter().map(|name| canonical(name).to_owned()).collect();
    names.sort();
    ensure!(!names.is_empty(), "select at least one dataset");
    ensure!(names.windows(2).all(|pair| pair[0] != pair[1]), "duplicate dataset");
    for name in &names {
        ensure!(!name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'), "invalid dataset name {name:?}");
        ensure!(!name.to_ascii_lowercase().contains("casia"), "CASIA is not supported");
    }
    Ok(names)
}

pub(super) fn synthetic(path: &str) -> bool {
    path.split(['/', '\\']).any(|part| {
        let p = part.to_ascii_lowercase();
        p.contains("synthetic") || p.contains("artificial") || p.starts_with("gen_latex") || p.starts_with("gen_syntactic")
    })
}

fn hash_file(path: &Path) -> Result<[u8; 32]> {
    let mut reader = File::open(path).with_context(|| format!("open archive {}", path.display()))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 { break; }
        digest.update(&buffer[..n]);
    }
    Ok(digest.finalize().into())
}

fn split_for(xy: &[u8]) -> &'static str {
    let hash = Sha256::digest(xy);
    let bucket = u16::from_be_bytes([hash[0], hash[1]]) as u32 * 100 / 65536;
    if bucket < 90 { "train" } else if bucket < 95 { "valid" } else { "test" }
}

fn summary(data: &Data, archive: String, fingerprint: String) -> Metadata {
    Metadata {
        schema: SCHEMA, archive, fingerprint, max_points: data.max_points,
        max_tokens: data.max_tokens, limit: data.prepare_limit_per_split,
        frequencies: BTreeMap::new(), seen: BTreeMap::new(), accepted: BTreeMap::new(),
        rejected: BTreeMap::new(), rejection_examples: BTreeMap::new(), datasets: BTreeMap::new(),
        relast_version: crate::relast::VERSION, vocabulary_filter: None, shapes: BTreeMap::new(),
    }
}

fn finish(db: &Connection, meta: &mut Metadata) -> Result<()> {
    {
        let mut query = db.prepare("SELECT split, graph, points, symbols FROM ink ORDER BY id")?;
        let mut rows = query.query([])?;
        while let Some(row) = rows.next()? {
            let split: String = row.get(0)?;
            *meta.accepted.entry(split.clone()).or_default() += 1;
            let graph = unpack_graph(row.get_ref(1)?)?;
            meta.shapes.entry(split.clone()).or_default().record(row.get(2)?, graph.len(), row.get(3)?);
            let counts = meta.frequencies.entry(split).or_default();
            for Row(symbol, ..) in graph {
                *counts.entry(symbol).or_default() += 1;
            }
        }
    }
    ensure!(!meta.accepted.is_empty(), "no usable records");
    db.execute("CREATE INDEX ink_split ON ink(split, points, id)", [])?;
    db.execute("INSERT INTO metadata VALUES (?)", [serde_json::to_string(meta)?])?;
    Ok(())
}

fn publish(db: Connection, temp: &Path, output: &Path, fingerprint: &str) -> Result<()> {
    db.close().map_err(|(_, error)| error)?;
    File::open(temp)?.sync_all()?;
    match fs::hard_link(temp, output) {
        Ok(()) => (),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            ensure!(metadata(output)?.fingerprint == fingerprint, "invalid concurrent corpus");
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}

enum Raw {
    Xml { id: String, text: Vec<u8>, label: &'static str },
    Hwrt { id: String, line: String, symbol: usize, ink: usize },
}
impl Raw {
    fn id(&self) -> &str {
        match self { Self::Xml { id, .. } | Self::Hwrt { id, .. } => id }
    }
}

#[derive(Deserialize)]
struct HwPoint { x: f64, y: f64 }

/// The documented HWRT CSV uses a semicolon delimiter and apostrophe quoting.
/// Doubled quotes are escapes. The archive's data field is flow-style JSON/YAML.
fn csv_fields(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut field = String::new();
    let mut chars = line.trim_end_matches(['\r', '\n']).chars().peekable();
    let mut quoted = false;
    while let Some(c) = chars.next() {
        if quoted {
            if c == '\'' {
                if chars.peek() == Some(&'\'') { chars.next(); field.push('\''); }
                else { quoted = false; }
            } else { field.push(c); }
        } else if c == ';' {
            fields.push(std::mem::take(&mut field));
        } else if c == '\'' && field.is_empty() {
            quoted = true;
        } else {
            field.push(c);
        }
    }
    ensure!(!quoted, "unterminated CSV field");
    fields.push(field);
    Ok(fields)
}

fn column(header: &[String], name: &str) -> Result<usize> {
    header.iter().position(|field| field.trim_start_matches('\u{feff}').trim() == name)
        .with_context(|| format!("HWRT CSV missing {name} column"))
}

fn inkml(text: &[u8], label: &str) -> Result<(String, Vec<Vec<Point>>)> {
    let xml = std::str::from_utf8(text)?;
    let doc = roxmltree::Document::parse(xml)?;
    let root = doc.root_element();
    let label = [label, "normalizedLabel", "truth", "label", "latex"].into_iter()
        .find_map(|kind| root.children().find(|n| n.is_element() && n.tag_name().name() == "annotation"
            && n.attribute("type") == Some(kind)).and_then(|n| n.text()).map(str::trim).filter(|s| !s.is_empty()))
        .context("missing expression label")?;
    let mut strokes = Vec::new();
    for node in doc.descendants().filter(|n| n.is_element() && n.tag_name().name() == "trace") {
        let mut stroke = Vec::new();
        for sample in node.text().unwrap_or_default().split(',') {
            let mut fields = sample.split_whitespace();
            let Some(x) = fields.next() else { continue; };
            let y = fields.next().context("missing y coordinate")?;
            let point = [x.parse::<f64>()?, y.parse::<f64>()?];
            ensure!(point.iter().all(|v| v.is_finite()), "nonfinite coordinate");
            if stroke.last() != Some(&point) { stroke.push(point); }
        }
        if !stroke.is_empty() { strokes.push(stroke); }
    }
    ensure!(!strokes.is_empty(), "empty ink");
    Ok((label.to_owned(), strokes))
}

struct Packed {
    id: String,
    split: &'static str,
    latex: String,
    points: usize,
    xy: Vec<u8>,
    graph: Vec<u8>,
    symbols: i64,
}

fn pack(raw: &Raw, labels: &HashMap<String, String>, data: &Data) -> Result<Packed> {
    let (latex, strokes): (String, Vec<Vec<Point>>) = match raw {
        Raw::Xml { text, label, .. } => inkml(text, label).context("invalid InkML")?,
        Raw::Hwrt { line, symbol, ink, .. } => {
            let fields = csv_fields(line)?;
            let key = fields.get(*symbol).context("missing symbol ID")?;
            let label = labels.get(key.trim()).context("unknown HWRT symbol ID")?;
            let ink = fields.get(*ink).context("missing HWRT trajectory")?;
            let strokes: Vec<Vec<HwPoint>> = serde_json::from_str(ink).context("invalid HWRT JSON trajectory")?;
            let strokes = strokes.into_iter().filter(|s| !s.is_empty()).map(|s| {
                let mut points: Vec<Point> = s.into_iter().map(|p| [p.x, p.y]).collect();
                points.dedup();
                points
            }).collect();
            (label.clone(), strokes)
        }
    };
    ensure!(!strokes.is_empty() && strokes.iter().flatten().flatten().all(|x| x.is_finite()), "invalid or empty trajectory");
    // ReLaST normalizes equivalent notation before serialization, hashing,
    // deduplication, vocabulary statistics, or allowlist filtering.
    let graph = parse(&latex).context("unsupported or malformed LaTeX")?;
    ensure!(!graph.is_empty() && graph.len() <= data.max_tokens, "graph exceeds token budget or is empty");
    let (points, xy) = pack_ink(&strokes, data.max_points, data.point_spacing).context("trajectory normalization failed")?;
    let split = split_for(&xy);
    let symbols = symbol_count(&graph);
    let graph = pack_graph(&graph)?;
    let mut hash = Sha256::new();
    hash.update(&xy);
    hash.update(&graph);
    let id = format!("{:x}", hash.finalize());
    Ok(Packed { id, split, latex, points, xy, graph, symbols })
}

struct Importer<'a> {
    data: &'a Data,
    statement: rusqlite::Statement<'a>,
    stats: DatasetStats,
    examples: BTreeMap<String, String>,
    pending: Vec<Raw>,
    labels: HashMap<String, String>,
    name: &'a str,
    start: Instant,
}

impl Importer<'_> {
    fn push(&mut self, raw: Raw) -> Result<()> {
        self.pending.push(raw);
        if self.pending.len() >= CHUNK { self.flush()?; }
        Ok(())
    }

    fn skip_synthetic(&mut self) {
        self.stats.read += 1;
        *self.stats.skipped.entry("synthetic ink disabled".into()).or_default() += 1;
    }

    fn flush(&mut self) -> Result<()> {
        if self.pending.is_empty() { return Ok(()); }
        // Indexed parallel iterator preserves source order and stable row IDs.
        let (labels, data) = (&self.labels, self.data);
        let rows: Vec<_> = self.pending.par_iter().map(|raw| pack(raw, labels, data)).collect();
        for (raw, result) in self.pending.drain(..).zip(rows) {
            self.stats.read += 1;
            match result {
                Ok(row) => {
                    let count = self.stats.accepted.entry(row.split.into()).or_default();
                    if self.data.prepare_limit_per_split.is_some_and(|limit| *count >= limit) {
                        *self.stats.skipped.entry("configured split limit".into()).or_default() += 1;
                        continue;
                    }
                    self.statement.execute(params![row.id, row.split, row.latex, row.points, row.xy, row.graph, row.symbols])?;
                    *count += 1;
                }
                Err(error) => {
                    *self.stats.rejected.entry(error.to_string()).or_default() += 1;
                    if self.examples.len() < 32 {
                        self.examples.entry(error.to_string()).or_insert_with(|| format!("{}: {} | {error:#}", self.name, raw.id()));
                    }
                }
            }
        }
        let processed = self.stats.accepted.values().sum::<usize>() + self.stats.rejected.values().sum::<usize>();
        if processed % 10000 < CHUNK {
            crate::term_err!("{}: {} read | {} usable | {} skipped | {} rejected | {:.0} samples/s",
                self.name, self.stats.read, self.stats.accepted.values().sum::<usize>(),
                self.stats.skipped.values().sum::<usize>(), self.stats.rejected.values().sum::<usize>(),
                processed as f64 / self.start.elapsed().as_secs_f64().max(0.001));
        }
        Ok(())
    }
}

/// HWRT's official .tar is actually bzip2-compressed. Detect the stream
/// signature without consuming input or relying on the filename extension.
fn open_tar(path: &Path) -> Result<tar::Archive<Box<dyn Read>>> {
    let mut reader = BufReader::with_capacity(1024 * 1024, File::open(path)
        .with_context(|| format!("open TAR {}", path.display()))?);
    let header = reader.fill_buf()?;
    let stream: Box<dyn Read> = if header.starts_with(b"BZh") {
        Box::new(bzip2::read::MultiBzDecoder::new(reader))
    } else if header.starts_with(&[0x1f, 0x8b]) {
        Box::new(MultiGzDecoder::new(reader))
    } else {
        Box::new(reader)
    };
    Ok(tar::Archive::new(stream))
}

fn mathwriting(path: &Path, importer: &mut Importer<'_>) -> Result<()> {
    let mut archive = open_tar(path)?;
    for entry in archive.entries()? {
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() { continue; }
        let path = entry.path()?.into_owned();
        if path.extension().and_then(|x| x.to_str()) != Some("inkml") { continue; }
        let id = path.to_string_lossy().into_owned();
        if synthetic(&id) { importer.skip_synthetic(); continue; }
        let split = path.parent().and_then(Path::file_name).and_then(|s| s.to_str()).unwrap_or("");
        if !matches!(split, "train" | "valid" | "test" | "symbols") { continue; }
        let mut text = Vec::new();
        entry.read_to_end(&mut text)?;
        importer.push(Raw::Xml { id, text, label: if split == "symbols" { "label" } else { "normalizedLabel" } })?;
    }
    Ok(())
}

fn crohme(path: &Path, importer: &mut Importer<'_>) -> Result<()> {
    let mut archive = zip::ZipArchive::new(BufReader::new(File::open(path)?))?;
    for index in 0..archive.len() {
        let id = {
            let entry = archive.by_index_raw(index)?;
            if !entry.is_file() || !entry.name()?.to_ascii_lowercase().ends_with(".inkml") { continue; }
            entry.name()?.into_owned()
        };
        if synthetic(&id) { importer.skip_synthetic(); continue; }
        let mut entry = archive.by_index(index)?;
        let mut text = Vec::new();
        entry.read_to_end(&mut text)?;
        importer.push(Raw::Xml { id, text, label: "truth" })?;
    }
    Ok(())
}

fn hwrt(path: &Path, importer: &mut Importer<'_>) -> Result<()> {
    // First pass finds the label dictionary regardless of TAR member order.
    let mut archive = open_tar(path)?;
    for entry in archive.entries()? {
        let entry = entry?;
        if entry.path()?.file_name().and_then(|s| s.to_str()) != Some("symbols.csv") { continue; }
        let mut lines = BufReader::new(entry).lines();
        let header = csv_fields(&lines.next().context("empty HWRT symbols.csv")??)?;
        let id = column(&header, "symbol_id")?;
        let latex = column(&header, "latex")?;
        for line in lines {
            let fields = csv_fields(&line?)?;
            if let (Some(id), Some(latex)) = (fields.get(id), fields.get(latex)) {
                importer.labels.insert(id.trim().to_owned(), latex.trim().to_owned());
            }
        }
        break;
    }
    ensure!(!importer.labels.is_empty(), "HWRT symbols.csv is missing or empty");
    let mut archive = open_tar(path)?;
    for entry in archive.entries()? {
        let entry = entry?;
        if !entry.header().entry_type().is_file() { continue; }
        let filename = entry.path()?.file_name().and_then(|s| s.to_str()).unwrap_or("").to_owned();
        if !filename.ends_with("-data.csv") || synthetic(&filename) { continue; }
        let mut lines = BufReader::new(entry).lines();
        let header = csv_fields(&lines.next().context("empty HWRT CSV")??)?;
        let symbol = column(&header, "symbol_id")?;
        let ink = column(&header, "data")?;
        for (index, line) in lines.enumerate() {
            let line = line?;
            if !line.trim().is_empty() {
                importer.push(Raw::Hwrt { id: format!("{filename}:{}", index + 2), line, symbol, ink })?;
            }
        }
    }
    Ok(())
}

fn import_one(data: &Data, name: &str) -> Result<PathBuf> {
    let started = Instant::now();
    let folder = data.dataset_dir.join(name);
    let archive = folder.join(archive_name(name).context("unsupported native dataset")?);
    let mut digest = Sha256::new();
    digest.update(serde_json::to_vec(&(FORMAT, name, data.max_points, data.max_tokens, data.point_spacing, data.prepare_limit_per_split))?);
    digest.update(hash_file(&archive)?);
    let fingerprint = format!("{:x}", digest.finalize());
    let prepared = data.prepared_dataset(name);
    fs::create_dir_all(&prepared)?;
    let output = prepared.join(format!("prepared-{fingerprint}.sqlite"));
    if output.is_file() {
        ensure!(metadata(&output)?.fingerprint == fingerprint, "invalid prepared dataset");
        crate::term_err!("{name}: using {}", output.display());
        return Ok(output);
    }
    crate::term_err!("Importing {name} directly from {} ({} CPU workers)", archive.display(), rayon::current_num_threads());
    let temp = tempfile::Builder::new().prefix(".import-").tempdir_in(&prepared)?;
    let path = temp.path().join("prepared.sqlite");
    let mut db = Connection::open(&path)?;
    db.execute_batch(CREATE)?;
    let mut meta = summary(data, name.into(), fingerprint.clone());
    let transaction = db.transaction()?;
    {
        let mut importer = Importer {
            data, statement: transaction.prepare("INSERT OR IGNORE INTO ink VALUES(NULL,?,?,?,?,?,?,?)")?,
            stats: DatasetStats::default(), examples: BTreeMap::new(), pending: Vec::with_capacity(CHUNK),
            labels: HashMap::new(), name, start: Instant::now(),
        };
        match name {
            "mathwriting" => mathwriting(&archive, &mut importer)?,
            "crohme23" => crohme(&archive, &mut importer)?,
            "hwrt" => hwrt(&archive, &mut importer)?,
            _ => bail!("unsupported dataset {name}"),
        }
        importer.flush()?;
        ensure!(importer.stats.accepted.values().sum::<usize>() > 0, "{name}: no usable examples; rejected {:?}", importer.stats.rejected);
        meta.seen = importer.stats.accepted.clone();
        meta.rejected.insert(name.into(), importer.stats.rejected.values().sum());
        meta.rejection_examples = importer.examples;
        meta.datasets.insert(name.into(), importer.stats);
    }
    finish(&transaction, &mut meta)?;
    transaction.commit()?;
    publish(db, &path, &output, &fingerprint)?;
    crate::term_err!("{name}: imported {} unique samples | {:.2}s | {}",
        meta.accepted.values().sum::<usize>(), started.elapsed().as_secs_f64(), output.display());
    Ok(output)
}

/// Import sources only. This never starts ROCm or copies data into a union.
pub fn import_selected(data: &Data, names: &[String]) -> Result<Vec<PathBuf>> {
    data.validate_prepare()?;
    selected_names(names)?.iter().map(|name| import_one(data, name)).collect()
}

/// Native built-in sources are automatically imported, then combined with SQLite
/// INSERT SELECT. Legacy/custom JSONL is kept only for backward compatibility.
pub fn prepare_selected(data: &Data, names: &[String]) -> Result<PathBuf> {
    let names = selected_names(names)?;
    if names.iter().all(|name| archive_name(name).is_none()) {
        return datasets::prepare_selected(data, &names);
    }
    ensure!(names.iter().all(|name| archive_name(name).is_some()), "native and legacy custom datasets cannot yet be mixed; use built-in archives together");
    let allowed = load_allowlist(data)?;
    let paths = import_selected(data, &names)?;
    let mut digest = Sha256::new();
    digest.update(FORMAT.as_bytes());
    if let Some(allowed) = &allowed { digest.update(b"vocab-allowlist-v1"); digest.update(serde_json::to_vec(allowed)?); }
    for path in &paths { digest.update(metadata(path)?.fingerprint.as_bytes()); }
    let fingerprint = format!("{:x}", digest.finalize());
    let cache = data.union_cache();
    fs::create_dir_all(&cache)?;
    let output = cache.join(format!("union-{fingerprint}.sqlite"));
    if output.exists() {
        ensure!(metadata(&output)?.fingerprint == fingerprint, "invalid union cache");
        crate::term_err!("Using cached corpus {}", output.display());
        return Ok(output);
    }
    let temp = tempfile::Builder::new().prefix(".union-").tempdir_in(&cache)?;
    let path = temp.path().join("union.sqlite");
    let mut db = Connection::open(&path)?;
    db.execute_batch(CREATE)?;
    let mut meta = summary(data, names.join(","), fingerprint.clone());
    for (name, source) in names.iter().zip(paths) {
        let source_meta = metadata(&source)?;
        for (split, count) in source_meta.seen { *meta.seen.entry(split).or_default() += count; }
        meta.rejected.extend(source_meta.rejected);
        meta.rejection_examples.extend(source_meta.rejection_examples);
        meta.datasets.extend(source_meta.datasets);
        db.execute("ATTACH DATABASE ? AS source", [source.to_str().context("non-UTF8 dataset path")?])?;
        let transaction = db.transaction()?;
        transaction.execute("INSERT OR IGNORE INTO ink SELECT NULL,sample,split,latex,points,xy,graph,symbols FROM source.ink ORDER BY id", [])?;
        transaction.commit()?;
        db.execute("DETACH DATABASE source", [])?;
        crate::term_err!("Merged {name} without re-parsing or re-normalizing ink");
    }
    let transaction = db.transaction()?;
    filter_union(&transaction, &mut meta, allowed.as_ref())?;
    finish(&transaction, &mut meta)?;
    ensure!(meta.accepted.contains_key("train"), "union contains no training examples; widen your vocabulary allowlist");
    transaction.commit()?;
    publish(db, &path, &output, &fingerprint)?;
    crate::term_err!("Prepared combined corpus: {} retained samples | {}", meta.accepted.values().sum::<usize>(), output.display());
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binary_graph_and_source_filters() -> Result<()> {
        let graph = parse(r"\frac{x}{2}")?;
        let packed = pack_graph(&graph)?;
        let decoded = unpack_graph(rusqlite::types::ValueRef::Blob(&packed))?;
        assert_eq!(serde_json::to_string(&graph)?, serde_json::to_string(&decoded)?);
        assert!(synthetic("TC11/INKML/train/Artificial_data/a.inkml"));
        assert!(synthetic("mathwriting/synthetic/a.inkml"));
        assert!(!synthetic("TC11/INKML/train/CROHME2019/a.inkml"));
        assert_eq!(csv_fields("1;'a;b';'[{\"x\":1}]'")?, vec!["1", "a;b", "[{\"x\":1}]"]);
        Ok(())
    }

    #[test]
    fn equivalent_import_labels_share_graph_and_content_identity() -> Result<()> {
        let data = Data::default();
        let make = |id: &str, label: &str| Raw::Xml {
            id: id.to_owned(), label: "truth",
            text: format!("<ink><annotation type=\"truth\">{label}</annotation><trace>0 0,1 1,2 0</trace></ink>").into_bytes(),
        };
        for (a, b) in [
            (r"x\neq y", r"x\ne y"),
            (r"\binom{n}{r}", r"\begin{pmatrix}n\\r\end{pmatrix}"),
            (r"\bar{x}", r"\overline{x}"),
            (r"a\ldots b", "a...b"),
        ] {
            let a = pack(&make("a", a), &HashMap::new(), &data)?;
            let b = pack(&make("b", b), &HashMap::new(), &data)?;
            assert_eq!(a.id, b.id);
            assert_eq!(a.graph, b.graph);
            assert_eq!(a.split, b.split);
        }
        Ok(())
    }

    #[test]
    fn project_allowlist_accepts_real_notation_and_rejects_other_glyphs() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("vocab.json");
        fs::write(&path, include_str!("../../vocab.json"))?;
        let data = Data { vocab_file: Some(path), ..Default::default() };
        let allowed = load_allowlist(&data)?.unwrap();
        for expression in [
            r"\frac{-b\pm\sqrt{b^2-4ac}}{2a}",
            r"\lim_{x\to0}\frac{\sin{x}}{x}=1",
            r"\arctan{x}=\tan^{-1}x",
            r"\begin{pmatrix}1&2\\3&4\end{pmatrix}",
            r"\binom{n}{r}", r"\pmatrix{n\cr r}", r"{n\choose r}",
            r"\sum_{\substack{i=1\\j=2}} x", r"\bar{x}", r"\overrightarrow{AB}",
            r"a\ldots b", r"a\cdots b", r"\bigcup_{i=1}^n", r"a\iff b",
            r"x\leq y", "x≤y", r"\boxed{x}", r"\$", r"\%",
        ] {
            let graph = parse(expression)?;
            assert!(graph.iter().all(|row| allowed.contains(&row.0)), "{expression}: {:?}", graph.iter().filter(|row| !allowed.contains(&row.0)).collect::<Vec<_>>());
        }
        for expression in [r"\square", r"\heartsuit", r"\mathscr{A}"] {
            assert!(parse(expression)?.iter().any(|row| !allowed.contains(&row.0)), "{expression}");
        }
        Ok(())
    }

    #[test]
    fn tar_compression_detected_by_magic_bytes() -> Result<()> {
        use std::io::Write;
        let tmp = tempfile::tempdir()?;
        let mut tar = tar::Builder::new(Vec::new());
        let text = b"test";
        let mut header = tar::Header::new_gnu();
        header.set_mode(0o644);
        header.set_size(text.len() as u64);
        tar.append_data(&mut header, "test.txt", &text[..])?;
        let raw = tar.into_inner()?;
        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        gzip.write_all(&raw)?;
        let mut bzip = bzip2::write::BzEncoder::new(Vec::new(), bzip2::Compression::fast());
        bzip.write_all(&raw)?;
        for (i, bytes) in [raw, gzip.finish()?, bzip.finish()?].into_iter().enumerate() {
            let path = tmp.path().join(format!("archive-{i}.tar"));
            fs::write(&path, bytes)?;
            let mut archive = open_tar(&path)?;
            let mut entries = archive.entries()?;
            let mut entry = entries.next().context("missing test entry")??;
            let mut decoded = Vec::new();
            entry.read_to_end(&mut decoded)?;
            assert_eq!(decoded, text);
            assert_eq!(entry.path()?.as_ref(), Path::new("test.txt"));
        }
        Ok(())
    }

    #[test]
    fn native_crohme_and_hwrt_import() -> Result<()> {
        use std::io::Write;
        let tmp = tempfile::tempdir()?;
        let data = Data { dataset_dir: tmp.path().into(), ..Default::default() };
        let cr = tmp.path().join("crohme23");
        let hw = tmp.path().join("hwrt");
        fs::create_dir_all(&cr)?;
        fs::create_dir_all(&hw)?;
        let mut zip = zip::ZipWriter::new(File::create(cr.join("CROHME23.zip"))?);
        let options = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        let xml = b"<ink><annotation type=\"truth\">x</annotation><trace>0 0,1 1,2 0</trace></ink>";
        for path in ["INKML/train/CROHME2019/a.inkml", "INKML/train/Artificial_data/b.inkml"] {
            zip.start_file(path, options)?;
            zip.write_all(xml)?;
        }
        zip.finish()?;
        // Match the official HWRT download: bzip2 stream with a plain .tar name.
        let encoder = bzip2::write::BzEncoder::new(
            File::create(hw.join("HWRT-2015-01-28.tar"))?,
            bzip2::Compression::fast(),
        );
        let mut tar = tar::Builder::new(encoder);
        for (path, text) in [
            ("symbols.csv", "symbol_id;latex\n1;x\n"),
            ("train-data.csv", "symbol_id;user_id;user_agent;data\n1;1;test;'[[{\"x\":0,\"y\":0},{\"x\":1,\"y\":1},{\"x\":2,\"y\":0}]]'\n"),
            ("test-data.csv", "symbol_id;user_id;user_agent;data\n1;2;test;'[[{\"x\":0,\"y\":0},{\"x\":1,\"y\":2},{\"x\":2,\"y\":0}]]'\n"),
        ] {
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            header.set_size(text.len() as u64);
            tar.append_data(&mut header, path, text.as_bytes())?;
        }
        tar.into_inner()?.finish()?;
        let paths = import_selected(&data, &["hwrt".into(), "crohme23".into()])?;
        assert_eq!(metadata(&paths[0])?.datasets["crohme23"].skipped["synthetic ink disabled"], 1);
        assert_eq!(metadata(&paths[1])?.accepted.values().sum::<usize>(), 2);
        let union = prepare_selected(&data, &["hwrt".into(), "crohme".into()])?;
        let meta = metadata(&union)?;
        assert_eq!(meta.accepted.values().sum::<usize>(), 2);
        let mut data = data;
        let file = tmp.path().join("allow.json");
        fs::write(&file, r#"["x"]"#)?;
        data.vocab_file = Some(file);
        let filtered = prepare_selected(&data, &["hwrt".into(), "crohme".into()])?;
        assert_ne!(union, filtered);
        assert_eq!(metadata(&filtered)?.accepted.values().sum::<usize>(), 2);
        assert_eq!(paths, import_selected(&data, &["hwrt".into(), "crohme23".into()])?);
        Ok(())
    }

    #[test]
    fn native_mathwriting_import_is_cached_and_binary() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let data = Data { dataset_dir: tmp.path().into(), ..Default::default() };
        let folder = tmp.path().join("mathwriting");
        fs::create_dir_all(&folder)?;
        let archive = folder.join("mathwriting-2024.tgz");
        let mut tar = tar::Builder::new(flate2::write::GzEncoder::new(File::create(archive)?, flate2::Compression::fast()));
        for (split, i) in [("train", 1), ("valid", 2), ("test", 3), ("symbols", 4), ("synthetic", 5)] {
            let xml = format!("<ink xmlns=\"http://www.w3.org/2003/InkML\"><annotation type=\"normalizedLabel\">x</annotation><annotation type=\"label\">x</annotation><trace>0 0,1 {i},2 0</trace></ink>");
            let mut header = tar::Header::new_gnu();
            header.set_mode(0o644);
            header.set_size(xml.len() as u64);
            tar.append_data(&mut header, format!("{split}/{i}.inkml"), xml.as_bytes())?;
        }
        tar.into_inner()?.finish()?;
        let paths = import_selected(&data, &["mathwriting".into()])?;
        assert_eq!(paths, import_selected(&data, &["mathwriting".into()])?);
        let meta = metadata(&paths[0])?;
        assert_eq!(meta.datasets["mathwriting"].skipped["synthetic ink disabled"], 1);
        assert_eq!(meta.accepted.values().sum::<usize>(), 4);
        let db = connect(&paths[0])?;
        let binary: String = db.query_row("SELECT typeof(graph) FROM ink LIMIT 1", [], |row| row.get(0))?;
        assert_eq!(binary, "blob");
        Ok(())
    }
}
