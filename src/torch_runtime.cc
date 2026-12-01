#include <ATen/Context.h>
#include <ATen/autocast_mode.h>
#include <ATen/ops/_foreach_copy.h>
#include <ATen/ops/_foreach_mul.h>
#include <ATen/ops/_foreach_norm.h>
#include <ATen/ops/_foreach_sub.h>
#include <ATen/ops/linalg_vector_norm.h>
#include <ATen/ops/stack.h>
#include <cstddef>
#include <dlfcn.h>
#include <string>
#include <vector>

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

namespace {
std::vector<at::Tensor> tensor_list(const at::Tensor* const* tensors, std::size_t size) {
    std::vector<at::Tensor> list;
    list.reserve(size);
    for (std::size_t i = 0; i < size; ++i) {
        list.push_back(*tensors[i]);
    }
    return list;
}

thread_local std::string torch_error;
}

extern "C" const char* diffmath_pin_memory(const at::Tensor* source, at::Tensor** pinned) {
    try {
        *pinned = new at::Tensor(source->pin_memory());
        return nullptr;
    } catch (const std::exception& error) {
        torch_error = error.what();
        return torch_error.c_str();
    }
}

extern "C" const char* diffmath_gradient_norm(
    const at::Tensor* const* gradients, std::size_t size, double* norm) {
    try {
        auto norms = at::_foreach_norm(tensor_list(gradients, size));
        *norm = at::linalg_vector_norm(at::stack(norms)).item<double>();
        return nullptr;
    } catch (const std::exception& error) {
        torch_error = error.what();
        return torch_error.c_str();
    }
}

struct OptimizerUpdate {
    const at::Tensor* value;
    const at::Tensor* momentum;
    const at::Tensor* next_momentum;
    const at::Tensor* delta;
    const at::Tensor* square_avg;
    const at::Tensor* next_square_avg;
};

extern "C" const char* diffmath_optimizer_writeback(
    const OptimizerUpdate* updates, std::size_t size, double decay) {
    try {
        std::vector<at::Tensor> values, delta, momentum, next_momentum, squares, next_squares;
        for (std::size_t i = 0; i < size; ++i) {
            const auto& row = updates[i];
            values.push_back(*row.value);
            delta.push_back(*row.delta);
            momentum.push_back(*row.momentum);
            next_momentum.push_back(*row.next_momentum);
            if (row.square_avg) {
                squares.push_back(*row.square_avg);
                next_squares.push_back(*row.next_square_avg);
            }
        }
        if (!squares.empty()) {
            at::_foreach_copy_(squares, next_squares);
        }
        at::_foreach_copy_(momentum, next_momentum);
        if (decay != 1.) {
            at::_foreach_mul_(values, decay);
        }
        at::_foreach_sub_(values, delta);
        return nullptr;
    } catch (const std::exception& error) {
        torch_error = error.what();
        return torch_error.c_str();
    }
}
