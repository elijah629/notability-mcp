#include <ATen/Context.h>
#include <ATen/autocast_mode.h>

// tch exposes the autocast guard but leaves the device dtype at FP16.
extern "C" void diffmath_set_bf16_autocast() noexcept {
    at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
}

extern "C" bool diffmath_has_rocm() noexcept {
    return at::globalContext().hasROCM();
}

extern "C" void diffmath_set_fast_fp32_matmul() noexcept {
    at::globalContext().setFloat32MatmulPrecision("high");
}
