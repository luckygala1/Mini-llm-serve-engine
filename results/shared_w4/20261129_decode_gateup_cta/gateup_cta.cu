#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace {

constexpr int kRows = 34816;
constexpr int kColumns = 5120;
constexpr int kGroups = kColumns / 128;
constexpr int kWarps = 4;

template <bool BypassL1>
__device__ __forceinline__ uint32_t load_weight(const uint32_t* address) {
    if constexpr (BypassL1) {
        uint32_t word;
        asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(word) : "l"(address));
        return word;
    }
    return *address;
}

// Keep each row's lane, group-accumulation order, and reduction tree.
template <int Pairs, bool BypassL1>
__global__ void gateup_adjacent_rows(
    const uint32_t* __restrict__ weights,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ input,
    float* __restrict__ output
) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int first_pair = blockIdx.x * Pairs;
    float accum[2 * Pairs] = {};
    __shared__ float warp_sums[2 * Pairs][kWarps];

    #pragma unroll 1
    for (int group = warp; group < kGroups; group += kWarps) {
        const ushort4 bits = *reinterpret_cast<const ushort4*>(input + 128 * group + 4 * lane);
        const float a = __bfloat162float(__ushort_as_bfloat16(bits.x));
        const float b = __bfloat162float(__ushort_as_bfloat16(bits.y));
        const float c = __bfloat162float(__ushort_as_bfloat16(bits.z));
        const float d = __bfloat162float(__ushort_as_bfloat16(bits.w));
        const float sum_x = (a + b) + (c + d);
        #pragma unroll
        for (int p = 0; p < Pairs; ++p) {
            const int pair = first_pair + p;
            const uint32_t both = load_weight<BypassL1>(
                weights + pair * (kColumns / 4) + group * 32 + lane);
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = 2 * pair + r;
                const uint16_t packed = static_cast<uint16_t>(both >> (16 * r));
                const float sum_qx = ((packed & 15) * a + ((packed >> 4) & 15) * b)
                                   + (((packed >> 8) & 15) * c + (packed >> 12) * d);
                const float scale = __bfloat162float(scales[row * kGroups + group]);
                const float min_val = -8.0f * scale;
                accum[2 * p + r] += sum_qx * scale + min_val * sum_x;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2 * Pairs; ++r) {
        for (int offset = 16; offset > 0; offset /= 2) {
            accum[r] += __shfl_down_sync(0xffffffffu, accum[r], offset);
        }
        if (lane == 0) {
            warp_sums[r][warp] = accum[r];
        }
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int r = 0; r < 2 * Pairs; ++r) {
            float sum = lane < kWarps ? warp_sums[r][lane] : 0.0f;
            for (int offset = 16; offset > 0; offset /= 2) {
                sum += __shfl_down_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) {
                output[2 * first_pair + r] = sum;
            }
        }
    }
}

template <int Pairs, bool BypassL1>
torch::Tensor launch(torch::Tensor weights, torch::Tensor scales, torch::Tensor mins,
                     torch::Tensor input, int64_t group_size) {
    TORCH_CHECK(weights.is_cuda() && weights.device() == scales.device()
                && weights.device() == mins.device() && weights.device() == input.device(),
                "Gate/up probe requires one CUDA device");
    TORCH_CHECK(weights.scalar_type() == torch::kUInt8 && scales.scalar_type() == torch::kBFloat16
                && mins.scalar_type() == torch::kBFloat16 && input.scalar_type() == torch::kBFloat16,
                "Gate/up probe requires UINT8 packed weights and BF16 scales, mins, and input");
    TORCH_CHECK(weights.sizes() == at::IntArrayRef({kRows, kColumns / 2})
                && scales.sizes() == at::IntArrayRef({kRows, kGroups})
                && mins.sizes() == scales.sizes() && input.numel() == kColumns && group_size == 128,
                "Gate/up probe requires fixed 34816x5120 adjacent-row symmetric g128");
    TORCH_CHECK(weights.is_contiguous() && scales.is_contiguous() && mins.is_contiguous()
                && input.is_contiguous() && reinterpret_cast<uintptr_t>(weights.data_ptr()) % 4 == 0
                && reinterpret_cast<uintptr_t>(input.data_ptr()) % 8 == 0,
                "Gate/up probe requires contiguous aligned buffers");

    static_assert(kRows % (2 * Pairs) == 0);
    c10::cuda::CUDAGuard guard(weights.device());
    auto out = torch::empty({kRows}, input.options().dtype(torch::kFloat32));
    gateup_adjacent_rows<Pairs, BypassL1><<<kRows / (2 * Pairs), kWarps * 32, 0,
                                           at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint32_t*>(weights.data_ptr<uint8_t>()),
        reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(input.data_ptr<at::BFloat16>()),
        out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rows2", &launch<1, false>);
    m.def("rows4", &launch<2, false>);
    m.def("rows8", &launch<4, false>);
    m.def("rows2_cg", &launch<1, true>);
    m.def("rows4_cg", &launch<2, true>);
}
