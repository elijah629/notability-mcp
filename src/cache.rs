//! Persistent FP32 latent and encoded graph cache, independent of checkpoint format.
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver},
    thread::{self, JoinHandle},
};

use anyhow::{Context, Result, ensure};
use rusqlite::{Connection, OpenFlags, params, params_from_iter};
use sha2::{Digest, Sha256};
use tch::{Device, Kind, Tensor};

use crate::{corpus::BatchSource, run_log::RunLog, runtime};

pub struct LatentBatch {
    pub clean: Tensor,
    pub valid: Tensor,
    pub tree: Tensor,
    pub count: Tensor,
    pub points: Tensor,
}

impl LatentBatch {
    fn try_map(self, mut map: impl FnMut(Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            clean: map(self.clean)?,
            valid: map(self.valid)?,
            tree: map(self.tree)?,
            count: map(self.count)?,
            points: map(self.points)?,
        })
    }

    pub fn to_device(self, device: Device) -> Self {
        Self {
            clean: self.clean.to_device(device),
            valid: self.valid.to_device(device),
            tree: self.tree.to_device(device),
            count: self.count.to_device(device),
            points: self.points.to_device(device),
        }
    }

    pub fn to_device_async(self, device: Device) -> Result<Self> {
        self.try_map(|tensor| Ok(tensor.f_to_device_(device, tensor.kind(), true, false)?))
    }
}

pub struct LatentCache {
    db: Connection,
    channels: usize,
}

type Record = (usize, usize, i64, Vec<u8>, Vec<u8>);

impl LatentCache {
    pub fn open(path: &Path, channels: usize) -> Result<Self> {
        let db = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        db.pragma_update(None, "mmap_size", 1024_i64 * 1024 * 1024)?;
        Ok(Self { db, channels })
    }

    pub fn prepare(
        directory: &Path,
        key: &str,
        source: &mut BatchSource,
        device: Device,
        channels: usize,
        mut encode: impl FnMut(&Tensor) -> (Tensor, Tensor),
        stopped: impl Fn() -> bool,
        log: &mut RunLog,
    ) -> Result<PathBuf> {
        let mut digest = Sha256::new();
        digest.update(b"diffmath-latent-cache-v1");
        digest.update(key.as_bytes());
        for id in source.selection_ids() {
            digest.update(id.to_le_bytes());
        }
        let path = directory.join(format!("latents-{:x}.sqlite", digest.finalize()));
        if path.exists() {
            let cache = Self::open(&path, channels)?;
            let count: usize = cache.db.query_row("SELECT count(*) FROM latents", [], |r| r.get(0))?;
            ensure!(count == source.len(), "incomplete latent cache {}", path.display());
            return Ok(path);
        }

        log.line(format_args!("Building FP32 latent cache for {} expressions: {}", source.len(), path.display()))?;
        let tmp = tempfile::Builder::new().prefix("latents-").suffix(".tmp").tempfile_in(directory)?;
        let mut db = Connection::open(tmp.path())?;
        db.execute_batch("PRAGMA journal_mode=DELETE; PRAGMA synchronous=OFF;
            CREATE TABLE latents (id INTEGER PRIMARY KEY, points INTEGER NOT NULL,
            tokens INTEGER NOT NULL, symbols INTEGER NOT NULL, z BLOB NOT NULL, graph BLOB NOT NULL);")?;
        let transaction = db.transaction()?;
        {
            let mut insert = transaction.prepare("INSERT INTO latents VALUES (?, ?, ?, ?, ?, ?)")?;
            for index in 0..source.batches() {
                ensure!(!stopped(), "latent cache preparation interrupted; checkpoint unchanged");
                let ids = source.batch_ids(index, false);
                let (ink, tree, count) = source.batch(index, device, false)?;
                let (clean, valid) = encode(&ink);
                let points = ink.select(-1, 3).sum_dim_intlist([1].as_slice(), false, Kind::Int64);
                let points = Vec::<i64>::try_from(&points.to_device(Device::Cpu))?;
                let counts = Vec::<i64>::try_from(&count.to_device(Device::Cpu))?;
                let lengths = Vec::<i64>::try_from(&valid.sum_dim_intlist([1].as_slice(), false, Kind::Int64).to_device(Device::Cpu))?;
                let tokens = Vec::<i64>::try_from(&tree.select(-1, 0).ne(0).sum_dim_intlist([1].as_slice(), false, Kind::Int64).to_device(Device::Cpu))?;
                let z = Vec::<f32>::try_from(&clean.to_device(Device::Cpu).flatten(0, -1))?;
                let g = Vec::<i64>::try_from(&tree.to_device(Device::Cpu).flatten(0, -1))?;
                let z_stride = clean.size()[1] as usize * channels;
                let g_stride = tree.size()[1] as usize * 4;
                for (row, id) in ids.iter().enumerate() {
                    let n = lengths[row] as usize * channels;
                    ensure!(lengths[row] == (points[row] + 3) / 4, "latent length differs from point count");
                    let z_bytes: Vec<u8> = z[row * z_stride..row * z_stride + n].iter().flat_map(|x| x.to_le_bytes()).collect();
                    let g_bytes: Vec<u8> = g[row * g_stride..row * g_stride + tokens[row] as usize * 4].iter().flat_map(|x| x.to_le_bytes()).collect();
                    insert.execute(params![id, points[row], tokens[row], counts[row], z_bytes, g_bytes])?;
                }
                if (index + 1).is_multiple_of(1000) || index + 1 == source.batches() {
                    log.line(format_args!("Latent cache: {}/{} batches", index + 1, source.batches()))?;
                }
            }
        }
        transaction.commit()?;
        drop(db);
        tmp.as_file().sync_all()?;
        tmp.persist_noclobber(&path).with_context(|| format!("publish {}", path.display()))?;
        File::open(directory)?.sync_all()?;
        Ok(path)
    }

    pub fn batch(&self, ids: &[i64]) -> Result<LatentBatch> {
        ensure!(!ids.is_empty(), "empty latent batch");
        let placeholders = vec!["?"; ids.len()].join(",");
        let sql = format!("SELECT id, points, tokens, symbols, z, graph FROM latents WHERE id IN ({placeholders})");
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
            ensure!(points > 0 && tokens > 0 && z.len() == length * self.channels * 4 && graph.len() == tokens * 32, "invalid cached latent record");
            max_length = max_length.max(length);
            max_tokens = max_tokens.max(tokens);
            records.insert(row.get(0)?, (points, tokens, row.get(3)?, z, graph));
        }
        let batch = ids.len();
        let mut clean = vec![0_f32; batch * max_length * self.channels];
        let mut valid = vec![0_u8; batch * max_length];
        let mut tree = vec![0_i64; batch * max_tokens * 4];
        let mut counts = Vec::with_capacity(batch);
        let mut points = Vec::with_capacity(batch);
        for (i, id) in ids.iter().enumerate() {
            let (n, tokens, count, z, g) = records.remove(id).context("missing cached latent")?;
            let length = n.div_ceil(4);
            let start = i * max_length * self.channels;
            for (dst, bytes) in clean[start..start + length * self.channels].iter_mut().zip(z.chunks_exact(4)) {
                *dst = f32::from_le_bytes(bytes.try_into()?);
            }
            valid[i * max_length..i * max_length + length].fill(1);
            let start = i * max_tokens * 4;
            for (dst, bytes) in tree[start..start + tokens * 4].iter_mut().zip(g.chunks_exact(8)) {
                *dst = i64::from_le_bytes(bytes.try_into()?);
            }
            counts.push(count);
            points.push(n as f32);
        }
        Ok(LatentBatch {
            clean: Tensor::from_slice(&clean).view([batch as i64, max_length as i64, self.channels as i64]),
            valid: Tensor::from_slice(&valid).view([batch as i64, max_length as i64]).to_kind(Kind::Bool),
            tree: Tensor::from_slice(&tree).view([batch as i64, max_tokens as i64, 4]),
            count: Tensor::from_slice(&counts),
            points: Tensor::from_slice(&points),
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
        mut source: BatchSource, cache: LatentCache, first: usize, depth: usize,
        pin_memory: bool,
    ) -> Self {
        let (sender, receiver) = mpsc::sync_channel(depth);
        let worker = thread::spawn(move || {
            for index in first.. {
                let ids = source.batch_ids(index, true);
                let result = cache.batch(&ids).and_then(|batch| {
                    if pin_memory {
                        batch.try_map(runtime::pin_memory).context("pin prefetched latent batch")
                    } else {
                        Ok(batch)
                    }
                });
                let failed = result.is_err();
                if sender.send((index, result)).is_err() || failed {
                    break;
                }
            }
        });
        Self { receiver: Some(receiver), worker: Some(worker) }
    }

    pub fn next(&self, index: usize) -> Result<LatentBatch> {
        let (actual, result) = self.receiver.as_ref().context("prefetch closed")?.recv().context("latent prefetch worker exited")?;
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
