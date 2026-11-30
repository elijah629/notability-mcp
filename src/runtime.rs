use anyhow::{Result, ensure};
use tch::{Cuda, Device};

use crate::config::{Precision, Runtime};

unsafe extern "C" {
    fn diffmath_has_rocm() -> bool;
    fn diffmath_set_bf16_autocast();
    fn diffmath_set_fast_fp32_matmul();
}

pub fn rocm(config: &Runtime) -> Result<(Device, bool)> {
    // Both functions operate on LibTorch state and receive no Rust pointers.
    ensure!(
        unsafe { diffmath_has_rocm() },
        "this executable requires ROCm LibTorch"
    );
    ensure!(
        Cuda::is_available(),
        "ROCm cannot see a GPU. Check the AMDGPU driver and permissions on /dev/kfd and /dev/dri/renderD*."
    );
    ensure!(
        config.gpu_index < Cuda::device_count() as usize,
        "runtime.gpu_index is outside the visible GPU range"
    );
    let bf16 = !matches!(config.precision, Precision::Fp32);
    if bf16 {
        unsafe { diffmath_set_bf16_autocast() };
    }
    Ok((Device::Cuda(config.gpu_index), bf16))
}

pub fn configure_training(config: &Runtime) {
    if config.fast_fp32_matmul {
        // This updates LibTorch's global matmul precision before model construction.
        unsafe { diffmath_set_fast_fp32_matmul() };
    }
}
