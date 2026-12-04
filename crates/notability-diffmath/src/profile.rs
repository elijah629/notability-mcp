//! Opt-in wall timings for serving inference. No notebook text, seeds or paths are logged.
use std::{sync::OnceLock, time::Instant};

static ENABLED: OnceLock<bool> = OnceLock::new();

pub fn enabled() -> bool {
    *ENABLED.get_or_init(|| std::env::var("NOTABILITY_PROFILE").as_deref() == Ok("1"))
}

pub struct Span {
    name: &'static str,
    start: Option<Instant>,
}

impl Span {
    pub fn new(name: &'static str) -> Self {
        Self { name, start: enabled().then(Instant::now) }
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            eprintln!("notability_profile phase={} wall_ms={:.3}", self.name, start.elapsed().as_secs_f64() * 1000.);
        }
    }
}

pub fn measure<T>(name: &'static str, run: impl FnOnce() -> T) -> T {
    let _span = Span::new(name);
    run()
}
