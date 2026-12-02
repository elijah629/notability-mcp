use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::{DeviceType, FloatDType},
};

use crate::config::{Precision, Runtime};

pub struct Gpu {
    pub device: Device,
    pub bf16: bool,
    pub visible: usize,
    index: usize,
    memory: u64,
    target: Option<String>,
    memory_used: Option<PathBuf>,
}

impl Gpu {
    pub fn legacy_cache_description(&self, fast: bool) -> String {
        let precision = if self.bf16 { "BF16 autocast" } else { "FP32" };
        format!("{}:Cuda({}):{fast}", self.describe(precision), self.index)
    }

    pub fn description(&self) -> String {
        let precision = if self.bf16 {
            "BF16 mixed precision"
        } else {
            "FP32"
        };
        let mut description = self.describe(precision);
        if let Some(target) = &self.target {
            description.push_str(&format!("  {target}"));
        }
        description
    }

    fn describe(&self, precision: &str) -> String {
        let mut description = format!("ROCm device {}  {precision}", self.index);
        if self.memory > 0 {
            description.push_str(&format!(
                "  {:.1} GiB VRAM",
                self.memory as f64 / (1_u64 << 30) as f64
            ));
        }
        description
    }

    pub fn watch_vram(&self, config: &Runtime) -> Result<Option<VramWatch>> {
        ensure!(
            !config.require_hard_vram_limit || config.vram_limit_gib.is_some(),
            "runtime.require_hard_vram_limit requires runtime.vram_limit_gib"
        );
        config.vram_limit_gib
            .map(|limit| {
                ensure!(limit > 0, "runtime.vram_limit_gib must be positive");
                let path = self
                    .memory_used
                    .clone()
                    .context("VRAM monitoring requires AMDGPU sysfs counters")?;
                let cutoff = (u64::from(limit) << 30) - (1 << 29);
                if config.require_hard_vram_limit {
                    enforce_dmem_limit(&path, cutoff).context(
                        "Hard VRAM limit unavailable. Run training in a dedicated cgroup v2 with the dmem controller delegated or a sufficiently low dmem.max already set",
                    )?;
                }
                VramWatch::start(path, cutoff)
            })
            .transpose()
    }
}

fn enforce_dmem_limit(vram_path: &Path, cutoff: u64) -> Result<()> {
    let device = vram_path
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .context("missing GPU PCI address")?;
    let region = format!("drm/{device}/vram");
    let cgroups = fs::read_to_string("/proc/self/cgroup")?;
    let member = cgroups
        .lines()
        .find_map(|line| line.strip_prefix("0::/"))
        .context("missing unified cgroup v2 membership")?;
    ensure!(
        Path::new(member)
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_))),
        "invalid cgroup v2 membership"
    );
    let root = Path::new("/sys/fs/cgroup");
    let leaf = root.join(member);
    let available = cutoff
        .checked_sub(vram_used(vram_path)?)
        .filter(|bytes| *bytes > 0)
        .context("GPU already exceeds the VRAM stop threshold")?;
    for group in leaf.ancestors().take_while(|group| *group != root) {
        if let Ok(maximum) = fs::read_to_string(group.join("dmem.max"))
            && let Some(cap) = dmem_cap(&maximum, &region)
            && cap <= available
        {
            return Ok(());
        }
    }

    // Only modify a scope dedicated to this process. Never lower a shared limit.
    let pids = fs::read_to_string(leaf.join("cgroup.procs"))?;
    let stats = fs::read_to_string(leaf.join("cgroup.stat"))?;
    ensure!(
        pids.trim().parse::<u32>().ok() == Some(std::process::id())
            && stats.lines().any(|line| line == "nr_descendants 0"),
        "this process needs a dedicated leaf cgroup to set dmem.max"
    );
    let maximum = leaf.join("dmem.max");
    fs::write(&maximum, format!("{region} {available}\n"))
        .with_context(|| format!("write {}", maximum.display()))?;
    ensure!(
        dmem_cap(&fs::read_to_string(maximum)?, &region).is_some_and(|cap| cap <= available),
        "kernel did not install the requested VRAM cap for {region}"
    );
    Ok(())
}

fn dmem_cap(contents: &str, region: &str) -> Option<u64> {
    contents.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        if fields.next()? == region {
            fields.next()?.parse().ok()
        } else {
            None
        }
    })
}

pub struct VramWatch {
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl VramWatch {
    fn start(path: PathBuf, cutoff: u64) -> Result<Self> {
        let used = vram_used(&path)?;
        ensure!(used < cutoff, "GPU already exceeds the VRAM stop threshold");
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let worker = thread::Builder::new()
            .name("diffmath-vram".into())
            .spawn(move || {
                while !flag.load(Ordering::Relaxed) {
                    match vram_used(&path) {
                        Ok(used) if used < cutoff => {}
                        Ok(used) => {
                            eprintln!("diffmath: stopping at {used} bytes of total GPU VRAM use");
                            std::process::exit(1);
                        }
                        Err(error) => {
                            eprintln!(
                                "diffmath: stopping because VRAM monitoring failed: {error:#}"
                            );
                            std::process::exit(1);
                        }
                    }
                    thread::park_timeout(Duration::from_millis(25));
                }
            })?;
        Ok(Self {
            stop,
            worker: Some(worker),
        })
    }
}

impl Drop for VramWatch {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            self.stop.store(true, Ordering::Relaxed);
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn vram_used(path: &Path) -> Result<u64> {
    let value = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    value.trim().parse().context("parse AMDGPU VRAM usage")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vram_watch_refuses_to_start_at_cutoff() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let usage = dir.path().join("mem_info_vram_used");
        fs::write(&usage, "1024\n")?;
        assert!(VramWatch::start(usage.clone(), 1024).is_err());
        drop(VramWatch::start(usage, 1025)?);
        Ok(())
    }
}

pub fn rocm(config: &Runtime) -> Result<Gpu> {
    let devices = Device::enumerate(DeviceType::Rocm).into_vec();
    let visible = devices.len();
    ensure!(
        visible > 0,
        "ROCm cannot see a GPU. Check the AMDGPU driver and permissions on /dev/kfd and /dev/dri/renderD*."
    );
    let properties = |device: &Device| {
        let identity = device.identity();
        let target = identity.as_ref().and_then(|identity| {
            identity
                .fingerprint
                .strip_prefix("hip-kernel_")
                .map(str::to_owned)
        });
        let memory_dir = identity
            .and_then(|identity| identity.physical)
            .and_then(|physical| physical.pci_address)
            .map(|address| Path::new("/sys/bus/pci/devices").join(address.to_string()));
        let memory = memory_dir
            .as_ref()
            .and_then(|dir| fs::read_to_string(dir.join("mem_info_vram_total")).ok())
            .and_then(|bytes| bytes.trim().parse::<u64>().ok())
            .unwrap_or_default();
        let memory_used = memory_dir.map(|dir| dir.join("mem_info_vram_used"));
        (target, memory, memory_used)
    };
    let (index, (target, memory, memory_used)) = if let Some(index) = config.gpu_index {
        ensure!(
            index < visible,
            "runtime.gpu_index is outside the visible GPU range"
        );
        (index, properties(&devices[index]))
    } else {
        devices
            .iter()
            .enumerate()
            .map(|(index, device)| (index, properties(device)))
            .max_by_key(|(index, (target, bytes, _))| {
                (
                    target.as_deref() == Some("gfx1201"),
                    *bytes,
                    std::cmp::Reverse(*index),
                )
            })
            .expect("ROCm reported at least one device")
    };
    let device = devices[index].clone();
    let supports_bf16 = device.supports_dtype(FloatDType::BF16);
    ensure!(
        !matches!(config.precision, Precision::Bf16) || supports_bf16,
        "selected ROCm device does not support BF16"
    );
    device.sync().context("initialize ROCm")?;
    Ok(Gpu {
        device,
        visible,
        index,
        memory,
        target,
        memory_used,
        bf16: supports_bf16 && !matches!(config.precision, Precision::Fp32),
    })
}
