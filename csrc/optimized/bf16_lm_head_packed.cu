#include <algorithm>
#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {
constexpr int K = 5120;
constexpr int PackGroup = 128;
constexpr int Groups = K / PackGroup;
constexpr int BaseExponent = 109;
constexpr int Warps = 4;

__device__ __forceinline__ uint2 unpack_four(
    int index, const uint32_t* significand, const uint16_t* codes,
    const int32_t* escape_groups, const uint8_t* escape_exponents
) {
    const uint32_t low = significand[index];
    const uint16_t code = codes[index];
    uint16_t weights[4];
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        const unsigned field = (code >> (4 * part)) & 15;
        const unsigned low_byte = (low >> (8 * part)) & 255;
        unsigned exponent = BaseExponent + field;
        if (field == 15) {
            const int group = escape_groups[index / (PackGroup / 4)];
            exponent = escape_exponents[group * PackGroup + index % (PackGroup / 4) * 4 + part];
        }
        weights[part] = ((low_byte & 128) << 8) | (exponent << 7) | (low_byte & 127);
    }
    return make_uint2(uint32_t(weights[0]) | (uint32_t(weights[1]) << 16),
                      uint32_t(weights[2]) | (uint32_t(weights[3]) << 16));
}

__global__ void packed_gemv_kernel(
    const uint32_t* __restrict__ significand, const uint16_t* __restrict__ codes,
    const int32_t* __restrict__ escape_groups, const uint8_t* __restrict__ escape_exponents,
    const uint2* __restrict__ x, __nv_bfloat16* __restrict__ y
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int base = row * (K / 4);
    float accumulators[4] = {};
    #pragma unroll 4
    for (int group = 0; group < Groups; ++group) {
        const int logical = group * 32 + lane;
        const uint2 values = unpack_four(base + logical, significand, codes, escape_groups, escape_exponents);
        const uint2 x_bits = x[logical];
        const uint16_t w[4] = {
            uint16_t(values.x), uint16_t(values.x >> 16),
            uint16_t(values.y), uint16_t(values.y >> 16)
        };
        const uint16_t a[4] = {
            uint16_t(x_bits.x), uint16_t(x_bits.x >> 16),
            uint16_t(x_bits.y), uint16_t(x_bits.y >> 16)
        };
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            accumulators[part] = fmaf(__bfloat162float(__ushort_as_bfloat16(w[part])),
                __bfloat162float(__ushort_as_bfloat16(a[part])), accumulators[part]);
        }
    }
    float sum = (accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]);
    #pragma unroll
    for (int offset = 16; offset; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) y[row] = __float2bfloat16(sum);
}

__global__ void unpack_kernel(
    int count, const uint32_t* __restrict__ significand,
    const uint16_t* __restrict__ codes, const int32_t* __restrict__ escape_groups,
    const uint8_t* __restrict__ escape_exponents, uint2* __restrict__ output
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
        output[i] = unpack_four(i, significand, codes, escape_groups, escape_exponents);
    }
}

void check(const torch::Tensor& x, const torch::Tensor& reference, c10::ScalarType type, int64_t size) {
    TORCH_CHECK(x.device() == reference.device() && x.is_contiguous()
                && x.scalar_type() == type && x.numel() == size, "Unexpected packed LM Head tensor");
}

struct Weights {
    const uint32_t* significand;
    const uint16_t* codes;
    const int32_t* escape_groups;
    const uint8_t* escape_exponents;
};

Weights packed_weights(
    int64_t rows, const torch::Tensor& significand, const torch::Tensor& codes,
    const torch::Tensor& escape_groups, const torch::Tensor& escape_exponents
) {
    TORCH_CHECK(rows > 0 && rows <= 248320 && rows % Warps == 0 && significand.is_cuda(),
                "Expected complete CUDA LM Head row tiles");
    check(significand, significand, torch::kUInt8, rows * K);
    check(codes, significand, torch::kInt16, rows * K / 4);
    check(escape_groups, significand, torch::kInt32, rows * Groups);
    check(escape_exponents, significand, torch::kUInt8, escape_exponents.numel());
    TORCH_CHECK(escape_exponents.numel() % PackGroup == 0, "Expected complete escape groups");
    return {reinterpret_cast<const uint32_t*>(significand.data_ptr()),
            reinterpret_cast<const uint16_t*>(codes.data_ptr()),
            escape_groups.data_ptr<int32_t>(), escape_exponents.data_ptr<uint8_t>()};
}

torch::Tensor gemv(
    torch::Tensor x, int64_t rows, torch::Tensor significand, torch::Tensor codes,
    torch::Tensor escape_groups, torch::Tensor escape_exponents
) {
    const auto w = packed_weights(rows, significand, codes, escape_groups, escape_exponents);
    check(x, significand, torch::kBFloat16, K);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(uint2) == 0, "Unaligned LM Head activation");
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty({1, rows}, x.options());
    packed_gemv_kernel<<<rows / Warps, Warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        w.significand, w.codes, w.escape_groups, w.escape_exponents,
        reinterpret_cast<const uint2*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor unpack(
    int64_t rows, torch::Tensor significand, torch::Tensor codes,
    torch::Tensor escape_groups, torch::Tensor escape_exponents
) {
    const auto w = packed_weights(rows, significand, codes, escape_groups, escape_exponents);
    const c10::cuda::CUDAGuard guard(significand.device());
    auto dense = torch::empty({rows, K}, significand.options().dtype(torch::kBFloat16));
    const int count = rows * K / 4;
    constexpr int Threads = 256;
    const int grid = std::min((count + Threads - 1) / Threads, 4096);
    unpack_kernel<<<grid, Threads, 0, at::cuda::getCurrentCUDAStream()>>>(count,
        w.significand, w.codes, w.escape_groups, w.escape_exponents,
        reinterpret_cast<uint2*>(dense.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dense;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv", &gemv);
    m.def("unpack", &unpack);
}
