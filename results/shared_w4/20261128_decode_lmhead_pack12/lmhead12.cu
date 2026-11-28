#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {
constexpr int K = 5120;
constexpr int tile = 128;
constexpr int exponent_base = 109;

template <int Warps, bool Packed>
__global__ void lm_head_kernel(
    const uint16_t* __restrict__ original,
    const uint32_t* __restrict__ significand,
    const uint16_t* __restrict__ index,
    const int32_t* __restrict__ escape_tiles,
    const uint8_t* __restrict__ escape_exponents,
    const uint2* __restrict__ x,
    __nv_bfloat16* __restrict__ y
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * Warps + (threadIdx.x >> 5);
    const int base = row * (K / 4);
    float accumulators[4] = {};
    #pragma unroll 4
    for (int group = 0; group < K / tile; ++group) {
        const int logical = group * 32 + lane;
        const uint2 x_bits = x[logical];
        uint16_t weights[4];
        if constexpr (Packed) {
            const uint32_t low = significand[base + logical];
            const uint16_t code = index[base + logical];
            #pragma unroll
            for (int part = 0; part < 4; ++part) {
                const unsigned field = (code >> (4 * part)) & 15;
                const unsigned low_byte = (low >> (8 * part)) & 255;
                unsigned exponent = exponent_base + field;
                if (field == 15) {
                    const int escape_group = escape_tiles[row * (K / tile) + group];
                    exponent = escape_exponents[escape_group * tile + lane * 4 + part];
                }
                weights[part] = ((low_byte & 128) << 8) | (exponent << 7) | (low_byte & 127);
            }
        } else {
            const uint2 raw = reinterpret_cast<const uint2*>(original)[base + logical];
            weights[0] = raw.x;
            weights[1] = raw.x >> 16;
            weights[2] = raw.y;
            weights[3] = raw.y >> 16;
        }
        const uint16_t activation[4] = {
            uint16_t(x_bits.x), uint16_t(x_bits.x >> 16),
            uint16_t(x_bits.y), uint16_t(x_bits.y >> 16)
        };
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            accumulators[part] = fmaf(
                __bfloat162float(__ushort_as_bfloat16(weights[part])),
                __bfloat162float(__ushort_as_bfloat16(activation[part])),
                accumulators[part]);
        }
    }
    float sum = (accumulators[0] + accumulators[1]) + (accumulators[2] + accumulators[3]);
    #pragma unroll
    for (int offset = 16; offset; offset /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }
    if (lane == 0) y[row] = __float2bfloat16(sum);
}

void check(const torch::Tensor& t, const torch::Tensor& x, c10::ScalarType type, int64_t size) {
    TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.scalar_type() == type
                && t.numel() == size, "Unexpected CUDA tensor storage");
}

template <int Warps, bool Packed>
torch::Tensor run(
    torch::Tensor x,
    int64_t rows,
    torch::Tensor primary,
    torch::Tensor index,
    torch::Tensor escape_tiles,
    torch::Tensor escape_exponents
) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16
                && x.numel() == K && rows > 0 && rows <= 248320 && rows % Warps == 0,
                "Expected one BF16 CUDA activation and complete row tiles");
    const c10::cuda::CUDAGuard guard(x.device());
    if constexpr (Packed) {
        check(primary, x, torch::kUInt8, rows * K);
        check(index, x, torch::kInt16, rows * K / 4);
        check(escape_tiles, x, torch::kInt32, rows * K / tile);
        check(escape_exponents, x, torch::kUInt8, escape_exponents.numel());
    } else {
        check(primary, x, torch::kBFloat16, rows * K);
    }
    auto y = torch::empty({rows}, x.options());
    lm_head_kernel<Warps, Packed><<<rows / Warps, Warps * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        Packed ? nullptr : reinterpret_cast<const uint16_t*>(primary.data_ptr()),
        Packed ? reinterpret_cast<const uint32_t*>(primary.data_ptr()) : nullptr,
        Packed ? reinterpret_cast<const uint16_t*>(index.data_ptr()) : nullptr,
        Packed ? escape_tiles.data_ptr<int32_t>() : nullptr,
        Packed ? escape_exponents.data_ptr<uint8_t>() : nullptr,
        reinterpret_cast<const uint2*>(x.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("raw4", &run<4, false>);
    m.def("packed4", &run<4, true>);
    m.def("raw8", &run<8, false>);
    m.def("packed8", &run<8, true>);
}
