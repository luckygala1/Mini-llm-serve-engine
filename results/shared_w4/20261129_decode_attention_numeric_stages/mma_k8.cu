#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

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
    const int* table, int pages, int length, int token, int head) {
    if (token >= length || token / 16 >= pages) return -1;
    const int block = table[token / 16];
    return block < 0 ? -1 : (block * 16 + token % 16) * kKvHeads + head;
}

__global__ void qk_k8(
    const uint32_t* query, const uint32_t* keys, const int* table,
    const int* length, int pages, int tiles, float* scores, float* maxima) {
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
        keys_at[n] = physical_row(table, pages, seq_len, token, head);
    }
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
                const int physical = physical_row(table, pages, seq_len, tile * kTile + token, head);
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
    const int* length, int pages, int tiles, float* partial) {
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
        const int row0 = physical_row(table, pages, seq_len, token, head);
        const int row1 = physical_row(table, pages, seq_len, token + 1, head);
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
}

extern "C" void launch_qk_k8(
    const uint32_t* q, const uint32_t* k, const int* table, const int* length,
    int pages, int tiles, float* scores, float* maxima, cudaStream_t stream) {
    qk_k8<<<dim3(4, tiles), 128, 0, stream>>>(q, k, table, length, pages, tiles, scores, maxima);
}

extern "C" void launch_pv_k8(
    const uint32_t* probs, const uint16_t* v, const int* table, const int* length,
    int pages, int tiles, float* partial, cudaStream_t stream) {
    pv_k8<<<dim3(4, tiles, 4), 128, 0, stream>>>(probs, v, table, length, pages, tiles, partial);
}
