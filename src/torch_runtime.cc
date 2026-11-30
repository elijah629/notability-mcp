#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <cstddef>
#include <dlfcn.h>

extern "C" void diffmath_set_bf16_autocast() noexcept {
    at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
}

extern "C" bool diffmath_enter_autocast(bool enabled) noexcept {
    const bool previous = at::autocast::is_autocast_enabled(at::kCUDA);
    at::autocast::set_autocast_enabled(at::kCUDA, enabled);
    at::autocast::increment_nesting();
    return previous;
}

extern "C" void diffmath_exit_autocast(bool previous) noexcept {
    if (at::autocast::decrement_nesting() == 0) {
        at::autocast::clear_cache();
    }
    at::autocast::set_autocast_enabled(at::kCUDA, previous);
}

extern "C" bool diffmath_has_rocm() noexcept {
    return at::globalContext().hasROCM();
}

extern "C" std::size_t diffmath_device_memory(int device) noexcept {
    // LibTorch loads HIP. Resolve the runtime API without requiring a separate SDK.
    using TotalMemory = int (*)(std::size_t*, int);
    static const auto total_memory =
        reinterpret_cast<TotalMemory>(dlsym(RTLD_DEFAULT, "hipDeviceTotalMem"));
    std::size_t bytes = 0;
    return total_memory && total_memory(&bytes, device) == 0 ? bytes : 0;
}

extern "C" void diffmath_set_memory_efficient_attention(bool enabled) noexcept {
    at::globalContext().setSDPUseMemEfficient(enabled);
}

extern "C" void diffmath_set_fast_fp32_matmul() noexcept {
    at::globalContext().setFloat32MatmulPrecision("high");
}
