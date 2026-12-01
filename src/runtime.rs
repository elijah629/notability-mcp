use std::ffi::{CStr, c_char, c_void};

use anyhow::{Context, Result, ensure};
use tch::{Cuda, Device, Tensor};

use crate::config::{Precision, Runtime};

unsafe extern "C" {
    fn diffmath_has_rocm() -> bool;
    fn diffmath_device_memory(device: libc::c_int) -> usize;
    fn diffmath_set_bf16_autocast();
    fn diffmath_enter_autocast(enabled: bool) -> bool;
    fn diffmath_exit_autocast(previous: bool);
    fn diffmath_set_memory_efficient_attention(enabled: bool);
    fn diffmath_set_fast_fp32_matmul();
    fn diffmath_pin_memory(source: *const c_void, pinned: *mut *mut c_void) -> *const c_char;
}

/// The pointer must be null or the calling thread's current native error string.
pub unsafe fn torch_result(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        anyhow::bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    }
    Ok(())
}

pub fn pin_memory(tensor: Tensor) -> Result<Tensor> {
    let mut pinned = std::ptr::null_mut();
    // The source handle lives through the call. LibTorch returns a newly owned handle.
    unsafe {
        torch_result(diffmath_pin_memory(tensor.as_ptr().cast(), &mut pinned))?;
        Ok(Tensor::from_ptr(pinned.cast()))
    }
}

// LibTorch keeps autocast state on the calling thread.
pub fn autocast<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    struct RestoreAutocast(bool);

    impl Drop for RestoreAutocast {
        fn drop(&mut self) {
            unsafe { diffmath_exit_autocast(self.0) };
        }
    }

    let _restore = RestoreAutocast(unsafe { diffmath_enter_autocast(enabled) });
    f()
}

pub struct Gpu {
    index: usize,
    memory: usize,
    pub bf16: bool,
}

impl Gpu {
    pub fn device(&self) -> Device {
        Device::Cuda(self.index)
    }

    pub fn description(&self) -> String {
        let precision = if self.bf16 { "BF16 autocast" } else { "FP32" };
        let mut description = format!("ROCm device {}  {precision}", self.index);
        if self.memory != 0 {
            let gib = self.memory as f64 / (1_u64 << 30) as f64;
            description.push_str(&format!("  {gib:.1} GiB VRAM"));
        }
        description
    }
}

fn memory(index: usize) -> usize {
    // The index comes from HIP's device count and the wrapper owns its output.
    unsafe { diffmath_device_memory(index as libc::c_int) }
}

pub fn rocm(config: &Runtime) -> Result<Gpu> {
    // Both functions operate on LibTorch state and receive no Rust pointers.
    ensure!(
        unsafe { diffmath_has_rocm() },
        "this executable requires ROCm LibTorch"
    );
    ensure!(
        Cuda::is_available(),
        "ROCm cannot see a GPU. Check the AMDGPU driver and permissions on /dev/kfd and /dev/dri/renderD*."
    );
    let count = Cuda::device_count() as usize;
    let (index, memory) = match config.gpu_index {
        Some(index) => {
            ensure!(
                index < count,
                "runtime.gpu_index is outside the visible GPU range"
            );
            (index, memory(index))
        }
        None if count == 1 => (0, memory(0)),
        None => (0..count)
            .map(|index| (index, memory(index)))
            .filter(|&(_, bytes)| bytes > 0)
            .max_by_key(|&(index, bytes)| (bytes, std::cmp::Reverse(index)))
            .context("could not read visible GPU memory; set runtime.gpu_index in diffmath.toml")?,
    };
    // ROCm 7.2 can leave an invalid HIP launch status after efficient SDPA on gfx1201.
    unsafe { diffmath_set_memory_efficient_attention(config.memory_efficient_attention) };
    let bf16 = !matches!(config.precision, Precision::Fp32);
    if bf16 {
        unsafe { diffmath_set_bf16_autocast() };
    }
    Ok(Gpu {
        index,
        memory,
        bf16,
    })
}

pub fn configure_training(config: &Runtime) {
    if config.fast_fp32_matmul {
        // This updates LibTorch's global matmul precision before model construction.
        unsafe { diffmath_set_fast_fp32_matmul() };
    }
}
