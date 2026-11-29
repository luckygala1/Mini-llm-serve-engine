#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <limits>

namespace {
constexpr int kDim = 256;
constexpr int kKvHeads = 4;
constexpr int kQueries = 6;
constexpr int kTile = 128;

__device__ __forceinline__ void bf16_mma_k8(
    float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ int physical_row(
    const int* table, int pages, int pool_pages, int length, int token, int head) {
    if (token >= length || token / 16 >= pages) return -1;
    const int block = table[token / 16];
    return block < 0 || block >= pool_pages ? -1 : (block * 16 + token % 16) * kKvHeads + head;
}

__global__ void qk_k8(
    const uint32_t* query, const uint32_t* keys, const int* table,
    const int* length, int pages, int pool_pages, int tiles, float* scores, float* maxima) {
    const int head = blockIdx.x;
    const int tile = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = lane / 4;
    const int pair = lane % 4;
    const int seq_len = *length;
    int keys_at[4];
    float accum[4][4] = {};
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int token = tile * kTile + warp * 32 + n * 8 + row;
        keys_at[n] = physical_row(table, pages, pool_pages, seq_len, token, head);
    }
    // Each lane supplies one packed BF16 pair for an eight-element MMA step.
    for (int k = 0; k < kDim / 2; k += 4) {
        const uint32_t a = row < kQueries ? query[(head * kQueries + row) * 128 + k + pair] : 0;
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint32_t b = keys_at[n] < 0 ? 0 : keys[keys_at[n] * 128 + k + pair];
            bf16_mma_k8(accum[n], a, 0, b);
        }
    }
    __shared__ float warp_max[4][8];
    float max_score = -CUDART_INF_F;
    if (row < kQueries) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int token = warp * 32 + n * 8 + pair * 2 + j;
                const int physical = physical_row(table, pages, pool_pages, seq_len, tile * kTile + token, head);
                const float score = physical < 0 ? -CUDART_INF_F :
                    accum[n][j] * (1.4426950408889634f / 16.0f);
                scores[((head * kQueries + row) * tiles + tile) * kTile + token] = score;
                max_score = fmaxf(max_score, score);
            }
        }
    }
    max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, 1));
    max_score = fmaxf(max_score, __shfl_xor_sync(0xffffffff, max_score, 2));
    if (pair == 0) warp_max[warp][row] = max_score;
    __syncthreads();
    if (threadIdx.x < kQueries) {
        const int qrow = threadIdx.x;
        const float first = fmaxf(warp_max[0][qrow], warp_max[1][qrow]);
        const float second = fmaxf(warp_max[2][qrow], warp_max[3][qrow]);
        maxima[(head * kQueries + qrow) * tiles + tile] = fmaxf(first, second);
    }
}

__global__ void pv_k8(
    const uint32_t* probs, const uint16_t* values, const int* table,
    const int* length, int pages, int pool_pages, int tiles, float* partial) {
    const int head = blockIdx.x;
    const int tile = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = lane / 4;
    const int pair = lane % 4;
    const int first_col = blockIdx.z * 64 + warp * 16;
    const int seq_len = *length;
    const int prob_row = ((head * kQueries + row) * tiles + tile) * (kTile / 2);
    float accum[2][4] = {};
    for (int k = 0; k < kTile / 2; k += 4) {
        const int token = tile * kTile + (k + pair) * 2;
        const int row0 = physical_row(table, pages, pool_pages, seq_len, token, head);
        const int row1 = physical_row(table, pages, pool_pages, seq_len, token + 1, head);
        const uint32_t a = row < kQueries ? probs[prob_row + k + pair] : 0;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int col = first_col + row + n * 8;
            const uint32_t b0 = row0 < 0 ? 0 : values[row0 * kDim + col];
            const uint32_t b1 = row1 < 0 ? 0 : values[row1 * kDim + col];
            bf16_mma_k8(accum[n], a, 0, b0 | (b1 << 16));
        }
    }
    if (row < kQueries) {
        const int base = ((head * kQueries + row) * tiles + tile) * kDim;
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int dst = base + first_col + n * 8 + pair * 2;
            partial[dst] = accum[n][0];
            partial[dst + 1] = accum[n][1];
        }
    }
}

void require_tensor(const at::Tensor& tensor, const at::Device& device,
                    at::ScalarType dtype, const char* name) {
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype
                && tensor.is_contiguous(), name, " has an incompatible layout or device");
}

void validate_pages(const at::Tensor& pool, const at::Tensor& table,
                    const at::Tensor& length) {
    TORCH_CHECK(pool.is_cuda() && pool.dim() == 4 && pool.size(1) == 16
                && pool.size(2) == kKvHeads && pool.size(3) == kDim,
                "paged K8 expects a BF16 CUDA KV pool with 16-token pages");
    require_tensor(pool, pool.device(), at::kBFloat16, "KV pool");
    require_tensor(table, pool.device(), at::kInt, "Block table");
    require_tensor(length, pool.device(), at::kInt, "Sequence length");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == 1 && table.size(1) > 0
                && table.size(1) <= 8 * 65535 && length.numel() == 1,
                "paged K8 expects a fixed single-request bucket");
    TORCH_CHECK(pool.size(0) <= std::numeric_limits<int>::max() / (16 * kKvHeads * kDim),
                "paged K8 physical pool exceeds the supported index range");
}

void require_sm120() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props->major == 12 && props->minor == 0, "paged K8 requires SM120");
}

void launch_qk(const at::Tensor& q, const at::Tensor& keys, const at::Tensor& table,
               const at::Tensor& length, const at::Tensor& scores, const at::Tensor& maxima) {
    validate_pages(keys, table, length);
    const auto device = keys.device();
    const c10::cuda::CUDAGuard guard(device);
    require_sm120();
    require_tensor(q, device, at::kBFloat16, "Query");
    require_tensor(scores, device, at::kFloat, "QK scores");
    require_tensor(maxima, device, at::kFloat, "Tile maxima");
    const int pages = table.size(1);
    const int tiles = (pages + 7) / 8;
    TORCH_CHECK(q.sizes() == at::IntArrayRef({1, 24, kDim}) && scores.numel() == 24 * tiles * kTile
                && maxima.numel() == 24 * tiles, "paged K8 QK shapes do not match");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0
                && reinterpret_cast<uintptr_t>(keys.data_ptr()) % 4 == 0,
                "paged K8 QK inputs require 4-byte alignment");
    qk_k8<<<dim3(4, tiles), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const uint32_t*>(q.data_ptr()), static_cast<const uint32_t*>(keys.data_ptr()),
        table.data_ptr<int>(), length.data_ptr<int>(), pages, keys.size(0), tiles,
        scores.data_ptr<float>(), maxima.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_pv(const at::Tensor& probs, const at::Tensor& values, const at::Tensor& table,
               const at::Tensor& length, const at::Tensor& partial) {
    validate_pages(values, table, length);
    const auto device = values.device();
    const c10::cuda::CUDAGuard guard(device);
    require_sm120();
    require_tensor(probs, device, at::kBFloat16, "Softmax tile probabilities");
    require_tensor(partial, device, at::kFloat, "PV tile values");
    const int pages = table.size(1);
    const int tiles = (pages + 7) / 8;
    TORCH_CHECK(probs.numel() == 24 * tiles * kTile && partial.numel() == 24 * tiles * kDim,
                "paged K8 PV shapes do not match");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(probs.data_ptr()) % 4 == 0,
                "paged K8 PV probabilities require 4-byte alignment");
    pv_k8<<<dim3(4, tiles, 4), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const uint32_t*>(probs.data_ptr()), static_cast<const uint16_t*>(values.data_ptr()),
        table.data_ptr<int>(), length.data_ptr<int>(), pages, values.size(0), tiles, partial.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_qk", &launch_qk);
    m.def("launch_pv", &launch_pv);
}
