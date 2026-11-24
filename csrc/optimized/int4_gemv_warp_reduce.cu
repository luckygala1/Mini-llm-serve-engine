// Derived from luckygala1/ada-sprint, experiments/kernel/qwen-38-int4-gemv.cu.
// Source commit: e791c610cdc0fabde85b6f29abd0613c468dfc95
// Source blob: 86187c977551913519fcea469f50075f1df52114
// The imported baseline stays unchanged in csrc/adasprint/int4_gemv.cu.
// This candidate changes only the reduction (and its shared-memory allocation);
// input decoding, FP32 accumulation, validation and current-stream launch remain.
// The different FP32 reduction order is not expected to be bitwise identical.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Wq: INT4 packed weights, [M, ceil(K / 2)]
// scales: BF16 scales, [M, ceil(K / group_size)]
// mins: BF16 minimum values, same shape as scales
// x: BF16 input vector, [K]
// y: FP32 output vector, [M]

__global__ void int4_gemv_warp_reduce_kernel(
    const uint8_t* __restrict__ Wq,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    int group_size
) {
    // TODO 1: 一个 Block 负责一个输出行
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    if (row >= M) return;

    const int row_bytes = (K + 1) / 2;
    const int groups = (K + group_size - 1) / group_size;

    float acc = 0.0f;

    for (int byte_idx = tid; byte_idx < row_bytes; byte_idx += blockDim.x) {

         // TODO 3: 定位打包权重中的字节
        // 每个 uint8 存储两个 INT4 权重
        const int j =byte_idx*2 ;
        const uint8_t packed = Wq[row*row_bytes +byte_idx];

        const int q0 = packed&0X0F;
        const int q1 = (packed >> 4) & 0x0F;

        // TODO 5: 定位当前权重所属的量化分组
        const int group_idx = j / group_size;
        const int param_idx = row * groups + group_idx;

        const float scale =
            __bfloat162float(scales[param_idx]);
        const float min_val =
            __bfloat162float(mins[param_idx]);
        acc += (q0 * scale + min_val) * __bfloat162float(x[j]);
        if(j+1 < K){
             // Odd group sizes can place the second nibble in the next group.
             float scale1 = scale;
             float min1 = min_val;
             if ((group_size & 1) && (j + 1) / group_size != group_idx) {
                 const int next = row * groups + (j + 1) / group_size;
                 scale1 = __bfloat162float(scales[next]);
                 min1 = __bfloat162float(mins[next]);
             }
             acc += (q1 * scale1 + min1) * __bfloat162float(x[j + 1]);

        }

    }

    // The launcher fixes 256 threads: eight complete 32-lane warps.
    constexpr int WARP_THREADS = 32;
    constexpr int WARPS = 8;
    const int lane = tid % WARP_THREADS;       // thread index within its warp
    const int warp_id = tid / WARP_THREADS;   // warp index within this block

    // First reduce each warp's private FP32 accumulators in registers.
    float warp_value = acc;
    for (int offset = WARP_THREADS / 2; offset > 0; offset /= 2) {
        warp_value += __shfl_down_sync(0xffffffff, warp_value, offset);
    }

    // One value per warp crosses warp boundaries through shared memory.
    extern __shared__ float warp_sums[];
    if (lane == 0) {
        warp_sums[warp_id] = warp_value;
    }
    __syncthreads();

    if (warp_id == 0) {
        // All 32 lanes participate in the full-mask shuffle, including zeros.
        warp_value = lane < WARPS ? warp_sums[lane] : 0.0f;
        for (int offset = WARP_THREADS / 2; offset > 0; offset /= 2) {
            warp_value += __shfl_down_sync(0xffffffff, warp_value, offset);
        }
        if (lane == 0) {
            y[row] = warp_value;
        }
    }

}

torch::Tensor int4_gemv_warp_reduce(
    torch::Tensor Wq,
    torch::Tensor scales,
    torch::Tensor mins,
    torch::Tensor x,
    int64_t group_size
) {
    // 1. 检查设备和数据类型
    TORCH_CHECK(Wq.is_cuda(), "Wq must be on CUDA");
    TORCH_CHECK(scales.is_cuda(), "scales must be on CUDA");
    TORCH_CHECK(mins.is_cuda(), "mins must be on CUDA");
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");

    TORCH_CHECK(Wq.scalar_type() == at::kByte,
                "Wq must be uint8");
    TORCH_CHECK(scales.scalar_type() == at::kBFloat16,
                "scales must be BF16");
    TORCH_CHECK(mins.scalar_type() == at::kBFloat16,
                "mins must be BF16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16,
                "x must be BF16");

    // 2. 检查张量维度
    TORCH_CHECK(Wq.dim() == 2, "Wq must be 2D");
    TORCH_CHECK(scales.dim() == 2, "scales must be 2D");
    TORCH_CHECK(mins.dim() == 2, "mins must be 2D");
    TORCH_CHECK(x.dim() == 1, "x must be 1D");
    TORCH_CHECK(group_size > 0, "group_size must be positive");

    // 3. 检查内存布局和设备一致性
    TORCH_CHECK(Wq.is_contiguous(), "Wq must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(mins.is_contiguous(), "mins must be contiguous");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");

    TORCH_CHECK(Wq.device() == scales.device() &&
                Wq.device() == mins.device() &&
                Wq.device() == x.device(),
                "All tensors must be on the same device");

    c10::cuda::CUDAGuard device_guard(Wq.device());

    // 4. 取得矩阵维度
    const int M = static_cast<int>(Wq.size(0));
    const int K = static_cast<int>(x.numel());
    const int group = static_cast<int>(group_size);
    const int row_bytes = (K + 1) / 2;
    const int groups = (K + group - 1) / group;

    TORCH_CHECK(M > 0 && K > 0, "M and K must be positive");
    TORCH_CHECK(Wq.size(1) == row_bytes,
                "Unexpected packed-weight shape");
    TORCH_CHECK(scales.size(0) == M &&
                scales.size(1) == groups,
                "Unexpected scales shape");
    TORCH_CHECK(mins.size(0) == M &&
                mins.size(1) == groups,
                "Unexpected mins shape");

    // 5. 分配输出
    auto y = torch::empty(
        {M},
        x.options().dtype(torch::kFloat32)
    );

    // 6. 配置 Kernel
    constexpr int THREADS = 256;
    const size_t shared_bytes = (THREADS / 32) * sizeof(float);
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();

    // 7. 启动 Kernel
    int4_gemv_warp_reduce_kernel<<<M, THREADS, shared_bytes, stream>>>(
        Wq.data_ptr<uint8_t>(),
        reinterpret_cast<const __nv_bfloat16*>(
            scales.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            mins.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(
            x.data_ptr<at::BFloat16>()),
        y.data_ptr<float>(),
        M, K, group
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return y;
}

// 暴露给 Python
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int4_gemv_warp_reduce", &int4_gemv_warp_reduce,
          "INT4 GEMV with warp-first FP32 reduction");
}
