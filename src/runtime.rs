use std::{cell::Cell, fs};

use anyhow::{Context, Result, ensure};
use burn::{
    prelude::*,
    tensor::{DeviceType, FloatDType},
};

use crate::config::{Precision, Runtime};

thread_local! { static BF16: Cell<bool> = const { Cell::new(false) }; }

pub fn with_precision<T>(bf16: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BF16.set(self.0);
        }
    }
    let _restore = Restore(BF16.replace(bf16));
    f()
}

pub fn compute_float<const D: usize>(value: Tensor<D>) -> Tensor<D> {
    if BF16.get() {
        value.cast(FloatDType::BF16)
    } else {
        value
    }
}

pub struct Gpu {
    pub device: Device,
    pub bf16: bool,
    pub visible: usize,
    index: usize,
    memory: u64,
}

impl Gpu {
    pub fn legacy_cache_description(&self, fast: bool) -> String {
        self.description()
            .replace("BF16 mixed precision", "BF16 autocast")
            + &format!(":Cuda({}):{fast}", self.index)
    }

    pub fn description(&self) -> String {
        let precision = if self.bf16 {
            "BF16 mixed precision"
        } else {
            "FP32"
        };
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
    let memory = |device: &Device| {
        device
            .identity()
            .and_then(|identity| identity.physical)
            .and_then(|physical| physical.pci_address)
            .and_then(|address| {
                fs::read_to_string(format!(
                    "/sys/bus/pci/devices/{address}/mem_info_vram_total"
                ))
                .ok()
            })
            .and_then(|bytes| bytes.trim().parse::<u64>().ok())
            .unwrap_or_default()
    };
    let (index, memory) = if let Some(index) = config.gpu_index {
        ensure!(
            index < visible,
            "runtime.gpu_index is outside the visible GPU range"
        );
        (index, memory(&devices[index]))
    } else {
        devices
            .iter()
            .enumerate()
            .map(|(index, device)| (index, memory(device)))
            .max_by_key(|&(index, bytes)| (bytes, std::cmp::Reverse(index)))
            .expect("ROCm reported at least one device")
    };
    let device = devices[index].clone();
    device.sync().context("initialize ROCm")?;
    Ok(Gpu {
        device,
        visible,
        index,
        memory,
        bf16: !matches!(config.precision, Precision::Fp32),
    })
}
