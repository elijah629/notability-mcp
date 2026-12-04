//! Durable authoring job handles, with cheap atomic progress snapshots.
use crate::{config::Config, library};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

const POLL_SECONDS: u64 = 5;

fn directory(config: &Config, id: &str) -> Result<PathBuf> {
    ensure!(
        id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()),
        "Invalid job ID"
    );
    let dir = config.output.join(id);
    ensure!(
        !library::expired(&dir, config.export_retention_seconds)?,
        "Job expired"
    );
    library::resolve(&dir, Path::new("job.json"))?;
    Ok(dir)
}

fn publish(dir: &Path, value: &Value, durable: bool) -> Result<()> {
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer(&mut tmp, value)?;
    tmp.flush()?;
    if durable {
        tmp.as_file().sync_all()?;
    }
    tmp.persist(dir.join("job.json"))?;
    Ok(())
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

struct Timing {
    phase: &'static str,
    phase_start: Instant,
    phase_ms: BTreeMap<&'static str, u64>,
    completed: usize,
    first_completed: Option<Instant>,
    remaining_seconds: Option<u64>,
}

pub struct Progress {
    id: String,
    boot: String,
    dir: PathBuf,
    start_ms: u64,
    total: usize,
    timing: RefCell<Timing>,
}

impl Progress {
    pub fn start(config: &Config, boot: &str, total: usize) -> Result<Self> {
        let start_ms = unix_ms();
        let initial = json!({"status":"pending","boot":boot,"started_at_ms":start_ms,
            "progress":{"phase":"preparing","completed_units":0,"total_units":total}});
        let id = library::artifact(config, |stage| publish(stage, &initial, true))?;
        Ok(Self {
            dir: config.output.join(&id),
            id,
            boot: boot.to_owned(),
            start_ms,
            total,
            timing: RefCell::new(Timing {
                phase: "preparing",
                phase_start: Instant::now(),
                phase_ms: BTreeMap::new(),
                completed: 0,
                first_completed: None,
                remaining_seconds: None,
            }),
        })
    }
    pub fn accepted(&self) -> Value {
        external(self.state(), &self.id, &self.boot)
    }
    pub fn phase(&self, phase: &'static str) {
        let mut t = self.timing.borrow_mut();
        if t.phase == phase {
            return;
        }
        let previous = t.phase;
        let elapsed = t.phase_start.elapsed().as_millis() as u64;
        *t.phase_ms.entry(previous).or_default() += elapsed;
        t.phase = phase;
        t.phase_start = Instant::now();
        t.remaining_seconds = None;
        drop(t);
        self.snapshot();
    }
    pub fn tick(&self) {
        let mut t = self.timing.borrow_mut();
        t.completed = (t.completed + 1).min(self.total);
        let n = t.completed;
        if n == 1 {
            t.first_completed = Some(Instant::now());
        }
        // Wait for two warm units; omit the cold-start unit from the average.
        t.remaining_seconds = t
            .first_completed
            .filter(|_| n >= 3 && n < self.total)
            .map(|first| {
                (first.elapsed().as_secs_f64() * (self.total - n) as f64 / (n - 1) as f64).ceil()
                    as u64
            });
        drop(t);
        self.snapshot();
    }
    fn state(&self) -> Value {
        let t = self.timing.borrow();
        json!({"status":"pending","boot":self.boot,"started_at_ms":self.start_ms,
            "progress":{"phase":t.phase,"completed_units":t.completed,"total_units":self.total,
            "estimated_render_seconds_remaining":t.remaining_seconds,
            "completed_phase_ms":t.phase_ms}})
    }
    fn snapshot(&self) {
        // A progress update shouldn't fail the actual render. Publish atomically,
        // but don't force a disk sync for every completed handwriting object.
        if let Err(error) = publish(&self.dir, &self.state(), false) {
            eprintln!("Could not update Notability progress: {error}");
        }
    }
    pub fn finish(&self, result: Result<Value>) -> Result<()> {
        let terminal = if result.is_ok() {
            "completed"
        } else {
            "failed"
        };
        self.phase(terminal);
        let mut value = self.state();
        value["status"] = json!(terminal);
        value["finished_at_ms"] = json!(unix_ms());
        match result {
            Ok(result) => value["result"] = result,
            Err(error) => {
                eprintln!("Composition failed: {error:#}");
                value["error"] = json!(error.to_string());
            }
        }
        publish(&self.dir, &value, true)
    }
}

fn external(mut value: Value, id: &str, boot: &str) -> Value {
    let pending = value["status"] == "pending";
    if pending {
        if value["boot"].as_str() != Some(boot) {
            value["status"] = json!("interrupted");
            value["progress"]["phase"] = json!("interrupted");
            value["progress"]["estimated_render_seconds_remaining"] = Value::Null;
        } else {
            value["poll_after_seconds"] = json!(POLL_SECONDS);
        }
    }
    if let Some(start) = value["started_at_ms"].as_u64() {
        if value["status"] != "interrupted" {
            value["elapsed_ms"] = json!(
                value["finished_at_ms"]
                    .as_u64()
                    .unwrap_or_else(unix_ms)
                    .saturating_sub(start)
            );
        }
    }
    if let Some(obj) = value.as_object_mut() {
        obj.remove("boot");
    }
    value["job_id"] = json!(id);
    value
}

pub fn get(config: &Config, id: &str, boot: &str) -> Result<Value> {
    let dir = directory(config, id)?;
    let value = serde_json::from_slice(&fs::read(dir.join("job.json"))?)?;
    Ok(external(value, id, boot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_is_live_and_boot_is_private() {
        let result = external(
            json!({"status":"pending","boot":"now","started_at_ms":unix_ms()-200}),
            "one",
            "now",
        );
        assert!(result["elapsed_ms"].as_u64().unwrap() >= 200);
        assert_eq!(result["poll_after_seconds"], POLL_SECONDS);
        assert!(result.get("boot").is_none());
    }
    #[test]
    fn finished_elapsed_is_fixed_and_stale_jobs_interrupt() {
        let result = external(
            json!({"status":"completed","boot":"then","started_at_ms":10,"finished_at_ms":42}),
            "one",
            "now",
        );
        assert_eq!(result["elapsed_ms"], 32);
        let stale = external(json!({"status":"pending","boot":"then"}), "one", "now");
        assert_eq!(stale["status"], "interrupted");
        assert!(stale.get("poll_after_seconds").is_none());
    }
}
