
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

// ============================================================
// 1. Tile configuration
// ============================================================

constexpr int BM = 16;
constexpr int BN = 64;
constexpr int BK = 128;


// Shared Memory Padding
constexpr int WDATA_STRIDE = BN;
constexpr int THREADS = 256;

constexpr int OUTPUTS_PER_THREAD =
    BM * BN / THREADS;

static_assert(OUTPUTS_PER_THREAD == 4);

// ============================================================
// 2. INT4 GEMM SIMT Kernel
//
// Wq:     [M, ceil(K/2)]   packed INT4
// scales: [M, ceil(K/group_size)] BF16
// mins:   [M, ceil(K/group_size)] BF16
// X:      [T, K]           BF16
// Y:      [T, M]           BF16
//
// Y = X * dequant(W)^T
// ============================================================

__global__ void int4_gemm_simt_kernel(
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

    // ========================================================
    // 1. Shared memory
    // ========================================================

    __shared__ __nv_bfloat16 xdata[BM][BK];

    __shared__ __nv_bfloat16 wdata[BK][WDATA_STRIDE];

    int tid = threadIdx.x;

    int tile_m = blockIdx.x;
    int tile_t = blockIdx.y;

    int m0 = tile_m * BN;
    int t0 = tile_t * BM;

    int packed_stride = K / 2 + K % 2;

    int num_groups =
        (K - 1) / group_size + 1;

    // 每个线程维护 4 个 FP32 累加器
    float accum[OUTPUTS_PER_THREAD] = {
        0.0f, 0.0f, 0.0f, 0.0f
    };

    // ========================================================
    // 2. Iterate over K dimension
    // ========================================================

    for (int k0 = 0; k0 < K; k0 += BK) {

        // ----------------------------------------------------
        // 2.1 Load X tile: [BM, BK]
        // ----------------------------------------------------

        for (
            int i = tid;
            i < BM * BK;
            i += THREADS
        ) {

            int local_t = i / BK;
            int local_k = i % BK;

            int t = t0 + local_t;
            int k = k0 + local_k;

            __nv_bfloat16 value =
                __float2bfloat16(0.0f);

            if (t < T && k < K) {
                value = X[t * K + k];
            }

            xdata[local_t][local_k] = value;
        }

        // ----------------------------------------------------
        // 2.2 Load and dequantize W tile: [BK, BN]
        // ----------------------------------------------------

        for (
            int i = tid;
            i < BK * BN;
            i += THREADS
        ) {

            int local_k = i % BK;
            int local_m = i /BK;

            int k = k0 + local_k;
            int m = m0 + local_m;

            __nv_bfloat16 value =
                __float2bfloat16(0.0f);

            if (m < M && k < K) {

                // Read packed INT4
                uint8_t packed =
                    Wq[m * packed_stride + (k >> 1)];

                // Extract 4-bit value
                int q = (k & 1)
                    ? ((packed >> 4) & 0x0F)
                    : (packed & 0x0F);

                // Group-wise dequantization
                int group = k / group_size;

                float scale = __bfloat162float(
                    scales[m * num_groups + group]
                );

                float minimum = __bfloat162float(
                    mins[m * num_groups + group]
                );

                // w = q * scale + minimum
                float w_fp32 = fmaf(
                    static_cast<float>(q),
                    scale,
                    minimum
                );

                value = __float2bfloat16(w_fp32);
            }

            wdata[local_k][local_m] = value;
        }

        // 等待 X 和 W 两个 Tile 全部加载完成
        __syncthreads();

        // ----------------------------------------------------
        // 2.3 SIMT matrix multiplication
        // ----------------------------------------------------

        #pragma unroll
        for (int r = 0; r < OUTPUTS_PER_THREAD; ++r) {

            int out_idx = tid + r * THREADS;

            int local_t = out_idx / BN;
            int local_m = out_idx % BN;

            float sum = accum[r];

            #pragma unroll 1
            for (int kk = 0; kk < BK; ++kk) {

                float x = __bfloat162float(
                    xdata[local_t][kk]
                );

                float w = __bfloat162float(
                    wdata[kk][local_m]
                );

                sum = fmaf(x, w, sum);
            }

            accum[r] = sum;
        }

        // 确保所有线程完成读取，再进入下一轮 K tile
        __syncthreads();
    }

    // ========================================================
    // 3. Store output
    // ========================================================

    #pragma unroll
    for (int r = 0; r < OUTPUTS_PER_THREAD; ++r) {

        int out_idx = tid + r * THREADS;

        int local_t = out_idx / BN;
        int local_m = out_idx % BN;

        int t = t0 + local_t;
        int m = m0 + local_m;

        if (t < T && m < M) {

            Y[t * M + m] = __float2bfloat16(
                accum[r]
            );
        }
    }
}

// ============================================================
// 3. PyTorch interface
// ============================================================

torch::Tensor int4_gemm(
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

    TORCH_CHECK(x.dim() == 2);
    TORCH_CHECK(qweight.dim() == 2);

    TORCH_CHECK(
        x.scalar_type() == torch::kBFloat16
    );

    TORCH_CHECK(
        qweight.scalar_type() == torch::kUInt8
    );

    TORCH_CHECK(
        scales.scalar_type() == torch::kBFloat16
    );

    TORCH_CHECK(
        mins.scalar_type() == torch::kBFloat16
    );

    TORCH_CHECK(group_size > 0);

    TORCH_CHECK(
        group_size <= std::numeric_limits<int>::max()
    );

    TORCH_CHECK(
        x.get_device() == qweight.get_device() &&
        x.get_device() == scales.get_device() &&
        x.get_device() == mins.get_device(),
        "All tensors must be on the same GPU"
    );

    int64_t T64 = x.size(0);
    int64_t K64 = x.size(1);
    int64_t M64 = qweight.size(0);

    TORCH_CHECK(T64 > 0 && K64 > 0 && M64 > 0);

    TORCH_CHECK(
        T64 <= std::numeric_limits<int>::max() &&
        K64 <= std::numeric_limits<int>::max() &&
        M64 <= std::numeric_limits<int>::max()
    );

    int T = static_cast<int>(T64);
    int K = static_cast<int>(K64);
    int M = static_cast<int>(M64);

    int gs = static_cast<int>(group_size);

    int groups = (K - 1) / gs + 1;

    TORCH_CHECK(
        qweight.size(1) == K / 2 + K % 2
    );

    TORCH_CHECK(scales.size(0) == M);
    TORCH_CHECK(scales.size(1) == groups);

    TORCH_CHECK(
        mins.sizes() == scales.sizes()
    );

    // Ensure contiguous memory
    auto q = qweight.contiguous();
    auto s = scales.contiguous();
    auto mn = mins.contiguous();
    auto input = x.contiguous();

    auto output = torch::empty(
        {T, M},
        x.options()
    );

    c10::cuda::CUDAGuard device_guard(x.device());

    dim3 grid(
        (M + BN - 1) / BN,
        (T + BM - 1) / BM
    );

    dim3 block(THREADS);

    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream().stream();

    // Launch kernel
    int4_gemm_simt_kernel<<<grid, block, 0, stream>>>(
        q.data_ptr<uint8_t>(),

        reinterpret_cast<const __nv_bfloat16*>(
            s.data_ptr<at::BFloat16>()
        ),

        reinterpret_cast<const __nv_bfloat16*>(
            mn.data_ptr<at::BFloat16>()
        ),

        reinterpret_cast<const __nv_bfloat16*>(
            input.data_ptr<at::BFloat16>()
        ),

        reinterpret_cast<__nv_bfloat16*>(
            output.data_ptr<at::BFloat16>()
        ),

        T,
        M,
        K,
        gs
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}

// ============================================================
// 4. Python binding
// ============================================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

    m.def(
        "int4_gemm",
        &int4_gemm,
        "INT4 x BF16 GEMM SIMT Kernel"
    );
}
