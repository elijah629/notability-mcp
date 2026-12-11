//! Persistent FP32 latent and encoded graph cache, independent of checkpoint format.
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex, MutexGuard,
        mpsc::{self, Receiver},
    },
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result, ensure};
use burn::{prelude::*, tensor::Transaction};
use rusqlite::{Connection, OpenFlags, params, params_from_iter};
use sha2::{Digest, Sha256};

use crate::{corpus::BatchSource, run_log::RunLog};

pub struct LatentBatch {
    pub clean: Tensor<3>,
    pub valid: Tensor<2, Bool>,
    pub tree: Tensor<3, Int>,
    pub count: Tensor<1>,
    pub points: Tensor<1>,
}

pub struct LatentCache {
    db: Connection,
    channels: usize,
}

type Record = (usize, usize, usize, i64, Vec<u8>, Vec<u8>);

impl LatentCache {
    pub fn path(directory: &Path, key: &str, source: &BatchSource) -> PathBuf {
        let mut digest = Sha256::new();
        digest.update(b"diffmath-latent-cache-v2");
        digest.update(key.as_bytes());
        for id in source.selection_ids() {
            digest.update(id.to_le_bytes());
        }
        directory.join(format!("latents-{:x}.sqlite", digest.finalize()))
    }
    pub fn open(path: &Path, channels: usize) -> Result<Self> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.pragma_update(None, "mmap_size", 1024_i64 * 1024 * 1024)?;
        Ok(Self { db, channels })
    }

    pub fn prepare(
        directory: &Path,
        key: &str,
        source: &mut BatchSource,
        device: &Device,
        channels: usize,
        mut encode: impl FnMut(Tensor<3>) -> Result<(Tensor<3>, Tensor<2, Bool>)>,
        stopped: impl Fn() -> bool,
        log: &mut RunLog,
    ) -> Result<PathBuf> {
        let path = Self::path(directory, key, source);
        if path.exists() {
            let cache = Self::open(&path, channels)?;
            let count: usize = cache
                .db
                .query_row("SELECT count(*) FROM latents", [], |r| r.get(0))?;
            ensure!(
                count == source.len(),
                "incomplete latent cache {}",
                path.display()
            );
            log.line(format_args!("Using latent cache {}", path.display()))?;
            return Ok(path);
        }

        log.line(format_args!(
            "Building FP32 latent cache for {} expressions: {}",
            source.len(),
            path.display()
        ))?;
        let tmp = tempfile::Builder::new()
            .prefix("latents-")
            .suffix(".tmp")
            .tempfile_in(directory)?;
        let mut db = Connection::open(tmp.path())?;
        db.execute_batch("PRAGMA journal_mode=DELETE; PRAGMA synchronous=OFF;
            CREATE TABLE latents (id INTEGER PRIMARY KEY, points INTEGER NOT NULL, length INTEGER NOT NULL,
            tokens INTEGER NOT NULL, symbols INTEGER NOT NULL, z BLOB NOT NULL, graph BLOB NOT NULL);")?;
        let transaction = db.transaction()?;
        {
            let mut insert =
                transaction.prepare("INSERT INTO latents VALUES (?, ?, ?, ?, ?, ?, ?)")?;
            for index in 0..source.batches() {
                ensure!(
                    !stopped(),
                    "latent cache preparation interrupted; checkpoint unchanged"
                );
                let ids = source.batch_ids(index, false);
                let (ink, tree, count) = source.batch(index, device, false)?;
                let points = ink.clone().select_dim::<2>(2, 3).int().sum_dim(1);
                let (clean, valid) = encode(ink)?;
                let lengths = valid.int().sum_dim(1);
                let tokens = tree
                    .clone()
                    .select_dim::<2>(2, 0)
                    .not_equal_elem(0)
                    .int()
                    .sum_dim(1);
                let z_stride = clean.dims()[1] * channels;
                let g_stride = tree.dims()[1] * 4;
                let [points, counts, lengths, tokens, z, g]: [TensorData; 6] =
                    Transaction::default()
                        .register(points)
                        .register(count.int())
                        .register(lengths)
                        .register(tokens)
                        .register(clean)
                        .register(tree)
                        .try_execute()?
                        .try_into()
                        .ok()
                        .context("incomplete latent cache readback")?;
                let points = points.convert::<i64>();
                let points = points.as_slice::<i64>()?;
                let counts = counts.convert::<i64>();
                let counts = counts.as_slice::<i64>()?;
                let lengths = lengths.convert::<i64>();
                let lengths = lengths.as_slice::<i64>()?;
                let tokens = tokens.convert::<i64>();
                let tokens = tokens.as_slice::<i64>()?;
                let g = g.convert::<i64>();
                let g = g.as_slice::<i64>()?;
                let z = z.as_slice::<f32>()?;
                for (row, id) in ids.iter().enumerate() {
                    let n = lengths[row] as usize * channels;
                    ensure!(
                        (1..=points[row]).contains(&lengths[row]) && n <= z_stride,
                        "latent length differs from point count"
                    );
                    let z_bytes: Vec<u8> = z[row * z_stride..row * z_stride + n]
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect();
                    let g_bytes: Vec<u8> = g
                        [row * g_stride..row * g_stride + tokens[row] as usize * 4]
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect();
                    insert.execute(params![
                        id,
                        points[row],
                        lengths[row],
                        tokens[row],
                        counts[row],
                        z_bytes,
                        g_bytes
                    ])?;
                }
                if (index + 1).is_multiple_of(1000) || index + 1 == source.batches() {
                    log.line(format_args!(
                        "Latent cache: {}/{} batches",
                        index + 1,
                        source.batches()
                    ))?;
                }
            }
        }
        transaction.commit()?;
        drop(db);
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(&path)
            .with_context(|| format!("publish {}", path.display()))?;
        File::open(directory)?.sync_all()?;
        Ok(path)
    }

    pub fn batch_shape(&self, ids: &[i64]) -> Result<(usize, usize)> {
        let placeholders = vec!["?"; ids.len()].join(",");
        let sql =
            format!("SELECT max(length), max(tokens) FROM latents WHERE id IN ({placeholders})");
        let (length, tokens): (usize, usize) = self
            .db
            .prepare_cached(&sql)?
            .query_row(params_from_iter(ids), |row| Ok((row.get(0)?, row.get(1)?)))?;
        Ok((length, tokens))
    }

    pub fn batch(&self, ids: &[i64], device: &Device, pin: bool) -> Result<LatentBatch> {
        ensure!(!ids.is_empty(), "empty latent batch");
        let placeholders = vec!["?"; ids.len()].join(",");
        let sql = format!(
            "SELECT id, points, length, tokens, symbols, z, graph FROM latents WHERE id IN ({placeholders})"
        );
        let mut stmt = self.db.prepare_cached(&sql)?;
        let mut rows = stmt.query(params_from_iter(ids))?;
        let mut records: HashMap<i64, Record> = HashMap::with_capacity(ids.len());
        let mut max_length = 0;
        let mut max_tokens = 0;
        while let Some(row) = rows.next()? {
            let points: usize = row.get(1)?;
            let length: usize = row.get(2)?;
            let tokens: usize = row.get(3)?;
            let z: Vec<u8> = row.get(5)?;
            let graph: Vec<u8> = row.get(6)?;
            ensure!(
                (1..=points).contains(&length)
                    && tokens > 0
                    && z.len() == length * self.channels * 4
                    && graph.len() == tokens * 32,
                "invalid cached latent record"
            );
            max_length = max_length.max(length);
            max_tokens = max_tokens.max(tokens);
            records.insert(row.get(0)?, (points, length, tokens, row.get(4)?, z, graph));
        }
        let batch = ids.len();
        let mut clean = vec![0_f32; batch * max_length * self.channels];
        let mut valid = vec![false; batch * max_length];
        let mut tree = vec![0_i64; batch * max_tokens * 4];
        let mut counts = Vec::with_capacity(batch);
        let mut points = Vec::with_capacity(batch);
        for (i, id) in ids.iter().enumerate() {
            let (n, length, tokens, count, z, g) = records.remove(id).context("missing cached latent")?;
            let start = i * max_length * self.channels;
            for (dst, bytes) in clean[start..start + length * self.channels]
                .iter_mut()
                .zip(z.chunks_exact(4))
            {
                *dst = f32::from_le_bytes(bytes.try_into()?);
            }
            valid[i * max_length..i * max_length + length].fill(true);
            let start = i * max_tokens * 4;
            for (dst, bytes) in tree[start..start + tokens * 4]
                .iter_mut()
                .zip(g.chunks_exact(8))
            {
                *dst = i64::from_le_bytes(bytes.try_into()?);
            }
            counts.push(count as f32);
            points.push(n as f32);
        }
        let mut data = [
            TensorData::new(clean, [batch, max_length, self.channels]),
            TensorData::new(valid, [batch, max_length]),
            TensorData::new(tree, [batch, max_tokens, 4]),
            TensorData::new(counts, [batch]),
            TensorData::new(points, [batch]),
        ];
        if pin {
            device.staging(data.iter_mut());
        }
        let [clean, valid, tree, count, points] = data;
        Ok(LatentBatch {
            clean: Tensor::from_data(clean, device),
            valid: Tensor::from_data(valid, device),
            tree: Tensor::from_data(tree, device),
            count: Tensor::from_data(count, device),
            points: Tensor::from_data(points, device),
        })
    }
}

/// The worker owns a separate read-only connection and deterministic batch planner.
/// Burn tracks the dependency from the worker's upload stream to the training stream.
pub struct Prefetch<T> {
    receiver: Option<Receiver<(usize, Result<T>)>>,
    worker: Option<JoinHandle<()>>,
    upload: Arc<Mutex<()>>,
}

impl<T: Send + 'static> Prefetch<T> {
    pub fn new(
        first: usize,
        depth: usize,
        mut produce: impl FnMut(usize) -> Result<T> + Send + 'static,
    ) -> Self {
        let (sender, receiver) = mpsc::sync_channel(depth);
        let upload = Arc::new(Mutex::new(()));
        let upload_worker = upload.clone();
        let worker = thread::spawn(move || {
            for index in first.. {
                let result = {
                    let _upload = upload_worker.lock().unwrap();
                    produce(index)
                };
                let failed = result.is_err();
                if sender.send((index, result)).is_err() || failed {
                    break;
                }
            }
        });
        Self {
            receiver: Some(receiver),
            worker: Some(worker),
            upload,
        }
    }

    pub fn next(&self, index: usize) -> Result<T> {
        let (actual, result) = self
            .receiver
            .as_ref()
            .context("prefetch closed")?
            .recv()
            .context("batch prefetch worker exited")?;
        ensure!(actual == index, "prefetch batch index mismatch");
        result
    }

    pub fn pause_uploads(&self) -> MutexGuard<'_, ()> {
        self.upload.lock().unwrap()
    }
}

impl<T> Drop for Prefetch<T> {
    fn drop(&mut self) {
        drop(self.receiver.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
