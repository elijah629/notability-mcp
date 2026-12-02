//! Opt-in synchronized detail timings. No device synchronization on normal updates.
use std::{cell::RefCell, collections::BTreeMap, time::Instant};
use anyhow::Result;
use burn::prelude::*;

struct Trace {
    device: Device,
    totals: BTreeMap<&'static str, (f64, usize)>,
    error: Option<anyhow::Error>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn begin(device: &Device) {
    TRACE.with(|trace| {
        *trace.borrow_mut() = Some(Trace {
            device: device.clone(), totals: BTreeMap::new(), error: None,
        });
    });
}

// Avoid holding the RefCell borrow while running a nested measured operation.
fn sync() -> bool {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(trace) = slot.as_mut() else { return false; };
        if trace.error.is_some() { return false; }
        if let Err(error) = trace.device.sync() {
            trace.error = Some(error.into());
            return false;
        }
        true
    })
}

pub(crate) fn measure<T>(name: &'static str, work: impl FnOnce() -> T) -> T {
    if !sync() {
        return work();
    }
    let at = Instant::now();
    let value = work();
    if sync() {
        let ms = at.elapsed().as_secs_f64() * 1000.;
        TRACE.with(|slot| {
            if let Some(trace) = slot.borrow_mut().as_mut() {
                let entry = trace.totals.entry(name).or_default();
                entry.0 += ms;
                entry.1 += 1;
            }
        });
    }
    value
}

pub(crate) fn finish() -> Result<String> {
    TRACE.with(|slot| {
        let Some(trace) = slot.borrow_mut().take() else { return Ok(String::new()); };
        if let Some(error) = trace.error { return Err(error); }
        Ok(trace.totals.into_iter().map(|(name, (ms, count))| {
            format!("{name}={ms:.2}ms/{count}")
        }).collect::<Vec<_>>().join("  "))
    })
}
