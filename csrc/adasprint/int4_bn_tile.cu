#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#include <cstdint>
#include <cstddef>
#include <limits>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// V2-E isolates BN tile width.
// Both variants use the V2-D preferred W shared-memory layout:
//     wdata[BN][BK + 2]
//
// Only BN changes:
//     BN=64: 4 outputs per thread, 160 CTAs at T<=16
//     BN=32: 2 outputs per thread, 320 CTAs at T<=16
//
// BM, BK, THREADS, arithmetic order, dequantization, and output
// precision are identical between the two variants.

constexpr int BM = 16;
constexpr int BK = 128;
constexpr int THREADS = 256;
constexpr int WDATA_K_STRIDE = BK + 2;

template <int BN>
__global__ void int4_gemm_bn_kernel(
    const uint8_t* __restrict__ Wq,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int T,
    int M,
    int K,
    int group_size
) {
    static_assert(BN == 32 || BN == 64, "This experiment supports BN=32 or BN=64");
    static_assert((BM * BN) % THREADS == 0, "Tile output count must divide THREADS");

    constexpr int OUTPUTS_PER_THREAD = BM * BN / THREADS;

    __shared__ __nv_bfloat16 xdata[BM][BK];

    // Layout B from V2-D: output-channel-major, K-contiguous.
    // The +2 padding is held constant for both BN variants.
    __shared__ __nv_bfloat16 wdata[BN][WDATA_K_STRIDE];

    const int tid = threadIdx.x;
    const int tile_m = blockIdx.x;
    const int tile_t = blockIdx.y;

    const int m0 = tile_m * BN;
    const int t0 = tile_t * BM;

    const int packed_stride = K / 2 + K % 2;
    const int num_groups = (K - 1) / group_size + 1;

    float accum[OUTPUTS_PER_THREAD];
    #pragma unroll
    for (int r = 0; r < OUTPUTS_PER_THREAD; ++r) {
        accum[r] = 0.0f;
    }

    for (int k0 = 0; k0 < K; k0 += BK) {

        // ----------------------------------------------------
        // 1. Load X tile [BM, BK]
        // ----------------------------------------------------
        for (int i = tid; i < BM * BK; i += THREADS) {
            const int local_t = i / BK;
            const int local_k = i % BK;

            const int t = t0 + local_t;
            const int k = k0 + local_k;

            __nv_bfloat16 value = __float2bfloat16(0.0f);
            if (t < T && k < K) {
                value = X[t * K + k];
            }

            xdata[local_t][local_k] = value;
        }

        // ----------------------------------------------------
        // 2. Load and dequantize W tile [BN, BK]
        //
        // Each row in shared memory is one output channel m.
        // K is contiguous within each row.
        // ----------------------------------------------------
        for (int i = tid; i < BN * BK; i += THREADS) {
            const int local_m = i / BK;
            const int local_k = i % BK;

            const int m = m0 + local_m;
            const int k = k0 + local_k;

            __nv_bfloat16 value = __float2bfloat16(0.0f);

            if (m < M && k < K) {
                const uint8_t packed =
                    Wq[m * packed_stride + (k >> 1)];

                const int q = (k & 1)
                    ? ((packed >> 4) & 0x0F)
                    : (packed & 0x0F);

                const int group = k / group_size;

                const float scale = __bfloat162float(
                    scales[m * num_groups + group]
                );

                const float minimum = __bfloat162float(
                    mins[m * num_groups + group]
                );

                const float w_fp32 = fmaf(
                    static_cast<float>(q),
                    scale,
                    minimum
                );

                value = __float2bfloat16(w_fp32);
            }

            wdata[local_m][local_k] = value;
        }

        __syncthreads();

        // ----------------------------------------------------
        // 3. SIMT matrix multiplication
        // ----------------------------------------------------
        #pragma unroll
        for (int r = 0; r < OUTPUTS_PER_THREAD; ++r) {
            const int out_idx = tid + r * THREADS;

            const int local_t = out_idx / BN;
            const int local_m = out_idx % BN;

            float sum = accum[r];

            #pragma unroll 1
            for (int kk = 0; kk < BK; ++kk) {
                const float x = __bfloat162float(
                    xdata[local_t][kk]
                );

                const float w = __bfloat162float(
                    wdata[local_m][kk]
                );

                sum = fmaf(x, w, sum);
            }

            accum[r] = sum;
        }

        // All threads must finish reading this tile before it is overwritten.
        __syncthreads();
    }

    // --------------------------------------------------------
    // 4. Store output tile [BM, BN]
    // --------------------------------------------------------
    #pragma unroll
    for (int r = 0; r < OUTPUTS_PER_THREAD; ++r) {
        const int out_idx = tid + r * THREADS;

        const int local_t = out_idx / BN;
        const int local_m = out_idx % BN;

        const int t = t0 + local_t;
        const int m = m0 + local_m;

        if (t < T && m < M) {
            Y[t * M + m] = __float2bfloat16(accum[r]);
        }
    }
}

template <int BN>
torch::Tensor int4_gemm_impl(
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor mins,
    torch::Tensor x,
    int64_t group_size
) {
    TORCH_CHECK(qweight.is_cuda(), "qweight must be CUDA");
    TORCH_CHECK(scales.is_cuda(), "scales must be CUDA");
    TORCH_CHECK(mins.is_cuda(), "mins must be CUDA");
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");

    TORCH_CHECK(qweight.dim() == 2, "qweight must be 2D");
    TORCH_CHECK(scales.dim() == 2, "scales must be 2D");
    TORCH_CHECK(mins.dim() == 2, "mins must be 2D");
    TORCH_CHECK(x.dim() == 2, "x must be 2D");

    TORCH_CHECK(qweight.scalar_type() == torch::kUInt8, "qweight must be uint8");
    TORCH_CHECK(scales.scalar_type() == torch::kBFloat16, "scales must be BF16");
    TORCH_CHECK(mins.scalar_type() == torch::kBFloat16, "mins must be BF16");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be BF16");

    TORCH_CHECK(group_size > 0, "group_size must be positive");
    TORCH_CHECK(
        group_size <= std::numeric_limits<int>::max(),
        "group_size exceeds int range"
    );

    TORCH_CHECK(
        x.get_device() == qweight.get_device() &&
        x.get_device() == scales.get_device() &&
        x.get_device() == mins.get_device(),
        "All tensors must be on the same GPU"
    );

    const int64_t T64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t M64 = qweight.size(0);

    TORCH_CHECK(T64 > 0 && K64 > 0 && M64 > 0, "All dimensions must be positive");
    TORCH_CHECK(
        T64 <= std::numeric_limits<int>::max() &&
        K64 <= std::numeric_limits<int>::max() &&
        M64 <= std::numeric_limits<int>::max(),
        "Tensor dimensions exceed int range"
    );

    const int T = static_cast<int>(T64);
    const int K = static_cast<int>(K64);
    const int M = static_cast<int>(M64);
    const int gs = static_cast<int>(group_size);

    const int groups = (K - 1) / gs + 1;
    const int packed_stride = K / 2 + K % 2;

    TORCH_CHECK(
        qweight.size(1) == packed_stride,
        "Unexpected qweight shape: expected [M, ceil(K/2)]"
    );
    TORCH_CHECK(
        scales.size(0) == M && scales.size(1) == groups,
        "Unexpected scales shape"
    );
    TORCH_CHECK(
        mins.sizes() == scales.sizes(),
        "mins and scales must have identical shapes"
    );

    auto q = qweight.contiguous();
    auto s = scales.contiguous();
    auto mn = mins.contiguous();
    auto input = x.contiguous();

    auto output = torch::empty({T, M}, x.options());

    c10::cuda::CUDAGuard device_guard(x.device());

    const dim3 grid(
        (M + BN - 1) / BN,
        (T + BM - 1) / BM
    );
    const dim3 block(THREADS);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const uint8_t* q_ptr = q.data_ptr<uint8_t>();

    const __nv_bfloat16* s_ptr =
        reinterpret_cast<const __nv_bfloat16*>(
            s.data_ptr<at::BFloat16>()
        );

    const __nv_bfloat16* mn_ptr =
        reinterpret_cast<const __nv_bfloat16*>(
            mn.data_ptr<at::BFloat16>()
        );

    const __nv_bfloat16* x_ptr =
        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()
        );

    __nv_bfloat16* y_ptr =
        reinterpret_cast<__nv_bfloat16*>(
            output.data_ptr<at::BFloat16>()
        );

    int4_gemm_bn_kernel<BN><<<grid, block, 0, stream>>>(
        q_ptr,
        s_ptr,
        mn_ptr,
        x_ptr,
        y_ptr,
        T,
        M,
        K,
        gs
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor int4_gemm_bn64(
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor mins,
    torch::Tensor x,
    int64_t group_size
) {
    return int4_gemm_impl<64>(
        qweight, scales, mins, x, group_size
    );
}

torch::Tensor int4_gemm_bn32(
    torch::Tensor qweight,
    torch::Tensor scales,
    torch::Tensor mins,
    torch::Tensor x,
    int64_t group_size
) {
    return int4_gemm_impl<32>(
        qweight, scales, mins, x, group_size
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "int4_gemm_bn64",
        &int4_gemm_bn64,
        "INT4 x BF16 GEMM, V2-E BN=64 (V2-D Layout B)"
    );
    m.def(
        "int4_gemm_bn32",
        &int4_gemm_bn32,
        "INT4 x BF16 GEMM, V2-E BN=32 (V2-D Layout B)"
    );
}
