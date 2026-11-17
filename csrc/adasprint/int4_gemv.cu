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

__global__ void int4_gemv_kernel(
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

    // Block 内归约的共享内存
    extern __shared__ float partial[];
    partial[tid] = acc;
    __syncthreads();

    // TODO 8: 将所有线程的部分和归约为一个结果
    // 提示：
    // 1. blockDim.x 使用 2 的幂次
    // 2. 每轮 stride 减半
    // 3. tid < stride 的线程执行加法
    // 4. 每轮结束后进行同步
    for(int stride = blockDim.x/2 ;stride >=32 ; stride /=2){
        if(threadIdx.x < stride){
           partial[threadIdx.x]+=partial[threadIdx.x +stride];
        }
        __syncthreads();
    }
    float warp_value = 0.0f;
    if(threadIdx.x <warpSize){
        warp_value = partial[threadIdx.x];
        for(int offset = warpSize/2 ; offset >0 ; offset/=2){
            warp_value  += __shfl_down_sync(0xffffffff, warp_value , offset );
    }
    }

    // 最终由一个线程写出结果
    if (tid == 0) {
        y[row] = warp_value;
    }
}

torch::Tensor int4_gemv(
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
    const size_t shared_bytes = THREADS * sizeof(float);
    const cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();

    // 7. 启动 Kernel
    int4_gemv_kernel<<<M, THREADS, shared_bytes, stream>>>(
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
    m.def("int4_gemv", &int4_gemv,
          "INT4 GEMV CUDA kernel");
}