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
    sync::OnceLock,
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

fn monotonic_ms() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed().as_millis() as u64
}

struct Timing {
    phase: &'static str,
    phase_start: Instant,
    phase_ms: BTreeMap<&'static str, u64>,
    completed: usize,
    first_completed: Option<Instant>,
    remaining_seconds: Option<u64>,
    render_units_per_second: Option<f64>,
    estimate_at_ms: Option<u64>,
}

pub struct Progress {
    id: String,
    boot: String,
    dir: PathBuf,
    start_ms: u64,
    start_monotonic_ms: u64,
    total: usize,
    kind: &'static str,
    timing: RefCell<Timing>,
}

impl Progress {
    pub fn start(config: &Config, boot: &str, total: usize) -> Result<Self> {
        Self::start_tagged(config, boot, total, "composition")
    }

    pub fn start_tagged(config: &Config, boot: &str, total: usize, kind: &'static str) -> Result<Self> {
        let start_ms = unix_ms();
        let start_monotonic_ms = monotonic_ms();
        let initial = json!({"status":"pending","kind":kind,"boot":boot,"started_at_ms":start_ms,
            "start_monotonic_ms":start_monotonic_ms,
            "progress":{"phase":"preparing","completed_units":0,"total_units":total}});
        let id = library::artifact(config, |stage| publish(stage, &initial, true))?;
        Ok(Self {
            dir: config.output.join(&id),
            id,
            boot: boot.to_owned(),
            start_ms,
            start_monotonic_ms,
            total,
            kind,
            timing: RefCell::new(Timing {
                phase: "preparing",
                phase_start: Instant::now(),
                phase_ms: BTreeMap::new(),
                completed: 0,
                first_completed: None,
                remaining_seconds: None,
                render_units_per_second: None,
                estimate_at_ms: None,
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
        t.estimate_at_ms = None;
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
        t.render_units_per_second = t
            .first_completed
            .filter(|_| n >= 3)
            .map(|first| first.elapsed().as_secs_f64())
            .filter(|elapsed| *elapsed > 0.0)
            .map(|elapsed| (n - 1) as f64 / elapsed);
        t.remaining_seconds = t
            .render_units_per_second
            .filter(|_| n < self.total)
            .map(|rate| ((self.total - n) as f64 / rate).ceil() as u64);
        t.estimate_at_ms = t.remaining_seconds.map(|_| monotonic_ms());
        drop(t);
        self.snapshot();
    }
    fn state(&self) -> Value {
        let t = self.timing.borrow();
        json!({"status":"pending","kind":self.kind,"boot":self.boot,"started_at_ms":self.start_ms,
            "start_monotonic_ms":self.start_monotonic_ms,"estimate_at_ms":t.estimate_at_ms,
            "progress":{"phase":t.phase,"completed_units":t.completed,"total_units":self.total,
            "estimated_render_seconds_remaining":t.remaining_seconds,
            "render_units_per_second":t.render_units_per_second,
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
        // Publish the terminal phase and its result together, never as a pending job.
        {
            let mut t = self.timing.borrow_mut();
            let previous = t.phase;
            let elapsed = t.phase_start.elapsed().as_millis() as u64;
            *t.phase_ms.entry(previous).or_default() += elapsed;
            t.phase = terminal;
            t.remaining_seconds = None;
            t.estimate_at_ms = None;
        }
        let mut value = self.state();
        value["status"] = json!(terminal);
        value["finished_at_ms"] = json!(unix_ms());
        value["elapsed_ms"] = json!(monotonic_ms().saturating_sub(self.start_monotonic_ms));
        match result {
            Ok(result) => value["result"] = result,
            Err(error) => {
                eprintln!("Notability job failed: {error:#}");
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
    if value["status"] == "pending" {
        if let Some(start) = value["start_monotonic_ms"].as_u64() {
            value["elapsed_ms"] = json!(monotonic_ms().saturating_sub(start));
        }
        if let (Some(remaining), Some(at)) = (
            value["progress"]["estimated_render_seconds_remaining"].as_u64(),
            value["estimate_at_ms"].as_u64(),
        ) {
            let remaining = remaining.saturating_sub(monotonic_ms().saturating_sub(at) / 1000);
            // If a slow item overruns the estimate, stop showing it rather than showing 0s.
            value["progress"]["estimated_render_seconds_remaining"] =
                json!((remaining > 0).then_some(remaining));
        }
    }
    if value["status"] != "interrupted"
        && value["elapsed_ms"].is_null()
        && let Some(start) = value["started_at_ms"].as_u64()
    {
        // Legacy job records have wall-clock stamps only.
        value["elapsed_ms"] = json!(
            value["finished_at_ms"]
                .as_u64()
                .unwrap_or_else(unix_ms)
                .saturating_sub(start)
        );
    }
    if let Some(obj) = value.as_object_mut() {
        for private in ["boot", "start_monotonic_ms", "estimate_at_ms"] {
            obj.remove(private);
        }
    }
    summarize(&mut value);
    value["job_id"] = json!(id);
    value
}

fn duration(seconds: u64) -> String {
    if seconds >= 60 {
        format!("{}m {:02}s", seconds / 60, seconds % 60)
    } else {
        format!("{seconds}s")
    }
}

fn summarize(value: &mut Value) {
    let status = value["status"].as_str().unwrap_or_default();
    let phase = value["progress"]["phase"].as_str().unwrap_or_default();
    let completed = value["progress"]["completed_units"].as_u64().unwrap_or(0);
    let total = value["progress"]["total_units"].as_u64().unwrap_or(0);
    let terminal = matches!(status, "completed" | "failed" | "interrupted");
    let finishing = !terminal
        && (matches!(phase, "writing_note" | "exporting_pdf") || (total > 0 && completed >= total));
    // Percent measures the rendered handwriting units, not end-to-end job time.
    // When finalizing, show the actual stage instead of implying a near-zero ETA.
    let percent = if status == "completed" {
        Some(100)
    } else if !terminal && !finishing && phase == "handwriting" && total > 0 {
        Some(completed.saturating_mul(100) / total)
    } else {
        None
    };
    let label = match (status, phase) {
        ("completed", _) => "Done",
        ("failed", _) => "Failed",
        ("interrupted", _) => "Interrupted",
        (_, "writing_note") => "Writing the Notability file",
        (_, "exporting_pdf") => "Exporting the PDF",
        (_, "handwriting") if finishing => "Finishing handwriting",
        (_, "handwriting") => "Rendering handwriting",
        _ => "Preparing",
    };
    let bar = percent.map(|p| {
        let filled = (p / 10) as usize;
        format!("[{}{}]", "█".repeat(filled), "░".repeat(10 - filled))
    });
    let mut parts = vec![label.to_owned()];
    if let (Some(p), Some(bar)) = (percent, &bar) {
        let units = if !terminal && total > 0 {
            format!(" ({completed}/{total} handwriting units)")
        } else {
            String::new()
        };
        parts.push(format!("{bar} {p}%{units}"));
    }
    if let Some(elapsed) = value["elapsed_ms"].as_u64() {
        parts.push(format!("{} elapsed", duration(elapsed / 1000)));
    }
    if !terminal
        && !finishing
        && let Some(eta) = value["progress"]["estimated_render_seconds_remaining"].as_u64()
    {
        parts.push(format!("about {} of handwriting left", duration(eta)));
    }
    let display = json!({
        "label": label,
        "mode": if terminal { "terminal" } else if percent.is_some() { "determinate" } else { "indeterminate" },
        "finishing": finishing,
        "percent": percent,
        "bar": bar,
    });
    value["progress"]["display"] = display;
    value["status_summary"] = json!(parts.join(" · "));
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
    fn displays_actual_rendering_and_does_not_claim_done_while_exporting() {
        let progress = json!({
            "status": "pending",
            "boot": "now",
            "elapsed_ms": 67_000,
            "progress": {
                "phase": "handwriting",
                "completed_units": 3,
                "total_units": 7,
                "estimated_render_seconds_remaining": 20,
            }
        });
        let rendering = external(progress.clone(), "one", "now");
        assert_eq!(rendering["progress"]["display"]["percent"], 42);
        assert_eq!(rendering["progress"]["display"]["mode"], "determinate");
        assert_eq!(rendering["progress"]["display"]["bar"], "[████░░░░░░]");
        let summary = rendering["status_summary"].as_str().unwrap();
        assert!(summary.contains("1m 07s elapsed"));
        assert!(summary.contains("about 20s of handwriting left"));

        let mut finishing = progress;
        finishing["progress"]["phase"] = json!("exporting_pdf");
        finishing["progress"]["completed_units"] = json!(7);
        let finishing = external(finishing, "one", "now");
        assert_eq!(finishing["status"], "pending");
        assert_eq!(finishing["progress"]["display"]["mode"], "indeterminate");
        assert_eq!(finishing["progress"]["display"]["finishing"], true);
        assert!(finishing["progress"]["display"]["percent"].is_null());
        assert_eq!(
            finishing["status_summary"],
            "Exporting the PDF · 1m 07s elapsed"
        );
    }

    #[test]
    fn shows_progress_only_when_supported_by_actual_units() {
        let pending = external(
            json!({
                "status":"pending", "boot":"now", "start_monotonic_ms":monotonic_ms(),
                "started_at_ms":1, "progress":{"phase":"preparing","total_units":0}
            }),
            "one",
            "now",
        );
        assert!(pending["elapsed_ms"].as_u64().unwrap() < unix_ms().saturating_sub(1));
        assert!(pending.get("start_monotonic_ms").is_none());
        assert_eq!(pending["progress"]["display"]["mode"], "indeterminate");
        assert!(pending["progress"]["display"]["percent"].is_null());
        let closed = external(
            json!({"status":"completed","elapsed_ms":5_000}),
            "one",
            "now",
        );
        assert_eq!(closed["progress"]["display"]["percent"], 100);
        assert_eq!(closed["progress"]["display"]["mode"], "terminal");
        assert_eq!(closed["elapsed_ms"], 5_000);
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
