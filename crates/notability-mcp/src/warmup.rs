//! Optional process-lifetime prewarm for the default handwriting models.
use crate::config::Config;
use serde_json::{Value, json};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
    time::Instant,
};
use tokio::sync::Semaphore;

#[derive(Clone)]
pub struct Warmup {
    state: Arc<Mutex<Value>>,
    start: Instant,
}

impl Warmup {
    pub fn start(config: Arc<Config>, authoring: Arc<Semaphore>) -> Self {
        let enabled = config.warm_models;
        let warmup = Self {
            state: Arc::new(Mutex::new(json!({
                "status": if enabled { "warming" } else { "disabled" },
                "models": if enabled {
                    json!({"scrawler":{"status":"pending"},"diffmath":{"status":"pending"}})
                } else { json!({}) }
            }))),
            start: Instant::now(),
        };
        if enabled {
            // Reserve before the service starts accepting authoring requests.
            let permit = authoring
                .try_acquire_owned()
                .expect("new authoring semaphore");
            let out = warmup.clone();
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                let mut failures = 0;
                let mut ready = 0;
                for (name, math) in [("diffmath", true), ("scrawler", false)] {
                    let start = Instant::now();
                    out.state.lock().unwrap()["models"][name]["status"] = json!("warming");
                    let result =
                        catch_unwind(AssertUnwindSafe(|| config.handwriting.warm_default(math)));
                    let status = match result {
                        Ok(Ok(true)) => {
                            ready += 1;
                            "ready"
                        }
                        Ok(Ok(false)) => "not_configured",
                        Ok(Err(error)) => {
                            failures += 1;
                            eprintln!("Notability warmup {name} failed: {error:#}");
                            "failed"
                        }
                        Err(_) => {
                            failures += 1;
                            eprintln!("Notability warmup {name} panicked");
                            "failed"
                        }
                    };
                    let elapsed_ms = start.elapsed().as_millis() as u64;
                    out.state.lock().unwrap()["models"][name] =
                        json!({"status":status,"elapsed_ms":elapsed_ms});
                    eprintln!(
                        "Notability warmup model={name} status={status} elapsed_ms={elapsed_ms}"
                    );
                }
                let elapsed_ms = out.start.elapsed().as_millis() as u64;
                let mut state = out.state.lock().unwrap();
                state["status"] = json!(if failures > 0 {
                    "degraded"
                } else if ready == 0 {
                    "not_configured"
                } else {
                    "ready"
                });
                state["elapsed_ms"] = json!(elapsed_ms);
            });
        }
        warmup
    }

    pub fn snapshot(&self) -> Value {
        let mut state = self.state.lock().unwrap().clone();
        if state["status"] == "warming" {
            state["elapsed_ms"] = json!(self.start.elapsed().as_millis() as u64);
            state["poll_after_seconds"] = json!(5);
        }
        state
    }

    pub fn is_warming(&self) -> bool {
        self.state.lock().unwrap()["status"] == "warming"
    }
}
