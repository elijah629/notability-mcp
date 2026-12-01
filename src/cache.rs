//! Persistent FP32 latent and encoded graph cache, independent of checkpoint format.
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result, ensure};
use burn::prelude::*;
use rusqlite::{Connection, OpenFlags, params, params_from_iter};
use sha2::{Digest, Sha256};

use crate::{corpus::BatchSource, run_log::RunLog};

pub struct LatentBatch {
    pub clean: TensorData,
    pub valid: TensorData,
    pub tree: TensorData,
    pub count: TensorData,
    pub points: TensorData,
}

pub struct LatentCache {
    db: Connection,
    channels: usize,
}

type Record = (usize, usize, i64, Vec<u8>, Vec<u8>);

impl LatentCache {
    pub fn path(directory: &Path, key: &str, source: &BatchSource) -> PathBuf {
        let mut digest = Sha256::new();
        digest.update(b"diffmath-latent-cache-v1");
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
        mut encode: impl FnMut(Tensor<3>) -> (Tensor<3>, Tensor<2, Bool>),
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
            CREATE TABLE latents (id INTEGER PRIMARY KEY, points INTEGER NOT NULL,
            tokens INTEGER NOT NULL, symbols INTEGER NOT NULL, z BLOB NOT NULL, graph BLOB NOT NULL);")?;
        let transaction = db.transaction()?;
        {
            let mut insert =
                transaction.prepare("INSERT INTO latents VALUES (?, ?, ?, ?, ?, ?)")?;
            for index in 0..source.batches() {
                ensure!(
                    !stopped(),
                    "latent cache preparation interrupted; checkpoint unchanged"
                );
                let ids = source.batch_ids(index, false);
                let (ink, tree, count) = source.batch(index, device, false)?;
                let points = ink
                    .clone()
                    .select_dim::<2>(2, 3)
                    .int()
                    .sum_dim(1)
                    .try_into_data_as::<i64>()?
                    .try_to_vec::<i64>()?;
                let (clean, valid) = encode(ink);
                let counts = count.int().try_into_data_as::<i64>()?.try_to_vec::<i64>()?;
                let lengths = valid
                    .int()
                    .sum_dim(1)
                    .try_into_data_as::<i64>()?
                    .try_to_vec::<i64>()?;
                let tokens = tree
                    .clone()
                    .select_dim::<2>(2, 0)
                    .not_equal_elem(0)
                    .int()
                    .sum_dim(1)
                    .try_into_data_as::<i64>()?
                    .try_to_vec::<i64>()?;
                let z_stride = clean.dims()[1] * channels;
                let g_stride = tree.dims()[1] * 4;
                let z = clean.try_into_data_as::<f32>()?.try_to_vec::<f32>()?;
                let g = tree.try_into_data_as::<i64>()?.try_to_vec::<i64>()?;
                for (row, id) in ids.iter().enumerate() {
                    let n = lengths[row] as usize * channels;
                    ensure!(
                        lengths[row] == (points[row] + 3) / 4,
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

    pub fn batch(&self, ids: &[i64]) -> Result<LatentBatch> {
        ensure!(!ids.is_empty(), "empty latent batch");
        let placeholders = vec!["?"; ids.len()].join(",");
        let sql = format!(
            "SELECT id, points, tokens, symbols, z, graph FROM latents WHERE id IN ({placeholders})"
        );
        let mut stmt = self.db.prepare_cached(&sql)?;
        let mut rows = stmt.query(params_from_iter(ids))?;
        let mut records: HashMap<i64, Record> = HashMap::with_capacity(ids.len());
        let mut max_length = 0;
        let mut max_tokens = 0;
        while let Some(row) = rows.next()? {
            let points: usize = row.get(1)?;
            let tokens: usize = row.get(2)?;
            let length = points.div_ceil(4);
            let z: Vec<u8> = row.get(4)?;
            let graph: Vec<u8> = row.get(5)?;
            ensure!(
                points > 0
                    && tokens > 0
                    && z.len() == length * self.channels * 4
                    && graph.len() == tokens * 32,
                "invalid cached latent record"
            );
            max_length = max_length.max(length);
            max_tokens = max_tokens.max(tokens);
            records.insert(row.get(0)?, (points, tokens, row.get(3)?, z, graph));
        }
        let batch = ids.len();
        let mut clean = vec![0_f32; batch * max_length * self.channels];
        let mut valid = vec![false; batch * max_length];
        let mut tree = vec![0_i64; batch * max_tokens * 4];
        let mut counts = Vec::with_capacity(batch);
        let mut points = Vec::with_capacity(batch);
        for (i, id) in ids.iter().enumerate() {
            let (n, tokens, count, z, g) = records.remove(id).context("missing cached latent")?;
            let length = n.div_ceil(4);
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
        Ok(LatentBatch {
            clean: TensorData::new(clean, [batch, max_length, self.channels]),
            valid: TensorData::new(valid, [batch, max_length]),
            tree: TensorData::new(tree, [batch, max_tokens, 4]),
            count: TensorData::new(counts, [batch]),
            points: TensorData::new(points, [batch]),
        })
    }
}

/// The worker owns a separate read-only connection and deterministic batch planner.
/// Optional page locking happens on the worker. Copies and compute stay on the training stream.
pub struct Prefetch {
    receiver: Option<Receiver<(usize, Result<LatentBatch>)>>,
    worker: Option<JoinHandle<()>>,
}

impl Prefetch {
    pub fn new(
        mut source: BatchSource,
        cache: LatentCache,
        first: usize,
        depth: usize,
        staging: Option<Device>,
    ) -> Self {
        let (sender, receiver) = mpsc::sync_channel(depth);
        let worker = thread::spawn(move || {
            for index in first.. {
                let ids = source.batch_ids(index, true);
                let result = cache.batch(&ids).map(|mut batch| {
                    if let Some(device) = &staging {
                        device.staging(
                            [
                                &mut batch.clean,
                                &mut batch.valid,
                                &mut batch.tree,
                                &mut batch.count,
                                &mut batch.points,
                            ]
                            .into_iter(),
                        );
                    }
                    batch
                });
                let failed = result.is_err();
                if sender.send((index, result)).is_err() || failed {
                    break;
                }
            }
        });
        Self {
            receiver: Some(receiver),
            worker: Some(worker),
        }
    }

    pub fn next(&self, index: usize) -> Result<LatentBatch> {
        let (actual, result) = self
            .receiver
            .as_ref()
            .context("prefetch closed")?
            .recv()
            .context("latent prefetch worker exited")?;
        ensure!(actual == index, "prefetch batch index mismatch");
        result
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        drop(self.receiver.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
