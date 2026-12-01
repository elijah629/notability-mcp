use std::fs;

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
        let memory = identity
            .and_then(|identity| identity.physical)
            .and_then(|physical| physical.pci_address)
            .and_then(|address| {
                fs::read_to_string(format!(
                    "/sys/bus/pci/devices/{address}/mem_info_vram_total"
                ))
                .ok()
            })
            .and_then(|bytes| bytes.trim().parse::<u64>().ok())
            .unwrap_or_default();
        (target, memory)
    };
    let (index, (target, memory)) = if let Some(index) = config.gpu_index {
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
            .max_by_key(|(index, (target, bytes))| {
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
        bf16: supports_bf16 && !matches!(config.precision, Precision::Fp32),
    })
}
