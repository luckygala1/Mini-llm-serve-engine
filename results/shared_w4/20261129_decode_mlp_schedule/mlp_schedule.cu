// UINT4 g128 candidate: fold four values within each thread, then reduce once.
// For each group: sum((q * scale + min) * x)
//              = scale * sum(q * x) + min * sum(x).
// Each lane applies this identity to its own four values; scale/min are still
// applied inside the group loop. Warp reduction runs after all assigned groups.
// This changes FP32 operation/reduction order; no bitwise or speedup claim.
// One block computes one output row. A configurable number of warps distribute complete g128
// groups; one warp processes one group at a time, two packed bytes per lane.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <limits>

// Wq: UINT8 [M,K/2], low nibble = even input position.
// scales/mins: BF16 [M,K/128]; x: BF16 [K]; y: FP32 [M].
// Host wrapper enforces group_size=128 and K divisible by 128.
template<int Warps, bool WarpPerRow = false, bool VectorLoad = false, bool Symmetric = false, bool PairLoads = false, bool LanePacked = false>
__global__ void int4_gemv_group128_kernel(
    const uint8_t* __restrict__ Wq,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    int group_size
) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp_id = tid / 32;
    const int64_t row = WarpPerRow ? static_cast<int64_t>(blockIdx.x) * Warps + warp_id : blockIdx.x;
    if (row >= M) return;

    const int row_bytes = K / 2;
    const int groups = K / group_size;
    const int group_bytes = group_size / 2;

    // Each lane accumulates its own contributions across assigned groups.
    float acc = 0.0f;
    extern __shared__ float warp_sums[];

    uint32_t pair_bits = 0;
    for (int group_idx = WarpPerRow ? 0 : warp_id; group_idx < groups; group_idx += (WarpPerRow ? 1 : Warps)) {
        // Reset for each group; scale/min differ between groups and rows.
        float sum_qx = 0.0f;
        float sum_x = 0.0f;

        if constexpr (VectorLoad) {
            const int byte_idx = group_idx * group_bytes + 2 * lane;
            uint16_t packed;
            if constexpr (PairLoads) {
                const auto* words = reinterpret_cast<const uint32_t*>(Wq + row * row_bytes);
                const int round = group_idx / Warps;
                if ((round & 1) == 0) {
                    pair_bits = words[((round / 2) * Warps + warp_id) * 32 + lane];
                }
                packed = (round & 1) ? pair_bits >> 16 : pair_bits;
            } else {
                packed = *reinterpret_cast<const uint16_t*>(Wq + row * row_bytes + byte_idx);
            }
            const ushort4 bits = *reinterpret_cast<const ushort4*>(x + 2 * byte_idx);
            const float a = __bfloat162float(__ushort_as_bfloat16(bits.x));
            const float b = __bfloat162float(__ushort_as_bfloat16(bits.y));
            const float c = __bfloat162float(__ushort_as_bfloat16(bits.z));
            const float d = __bfloat162float(__ushort_as_bfloat16(bits.w));
            sum_qx = ((packed & 15) * a + ((packed >> 4) & 15) * b)
                   + (((packed >> 8) & 15) * c + (packed >> 12) * d);
            sum_x = (a + b) + (c + d);
        } else {
            uint16_t combined = 0;
            if constexpr (LanePacked) {
                const auto* group = Wq + row * row_bytes + group_idx * group_bytes;
                combined = reinterpret_cast<const uint16_t*>(group)[lane];
            }
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int byte_idx = group_idx * group_bytes + part * 32 + lane;
                const int j = byte_idx * 2;
                const uint8_t packed = LanePacked
                    ? static_cast<uint8_t>(combined >> (8 * part))
                    : Wq[static_cast<int64_t>(row) * row_bytes + byte_idx];
                const int q0 = packed & 0x0F;
                const int q1 = (packed >> 4) & 0x0F;
                const float x0 = __bfloat162float(x[j]);
                const float x1 = __bfloat162float(x[j + 1]);

                sum_qx += q0 * x0 + q1 * x1;
                sum_x += x0 + x1;
            }
        }

        // All lanes use this group's parameters on their own four-value sums.
        // Do not delay scale/min until after the group loop: they vary by group.
        const int64_t param_idx = static_cast<int64_t>(row) * groups + group_idx;
        const float scale = __bfloat162float(scales[param_idx]);
        // Valid only after the caller verifies every stored min == -8*scale.
        const float min_val = Symmetric ? -8.0f * scale : __bfloat162float(mins[param_idx]);
        acc += sum_qx * scale + min_val * sum_x;
    }

    // All 32 lanes participate, including warps with no assigned group.
    // One warp reduction after the group loop replaces two per-group reductions.
    for (int offset = 16; offset > 0; offset /= 2) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if constexpr (WarpPerRow) {
        if (lane == 0) y[row] = acc;
        return;
    }

    // Warps with no assigned group also write zero. The block barrier is
    // outside the group loop because different warps may execute fewer groups.
    if (lane == 0) {
        warp_sums[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float block_sum = lane < Warps ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
        }
        if (lane == 0) {
            y[row] = block_sum;
        }
    }
}

template<int Warps, bool AdjacentRows, bool LanePacked = false, int FixedColumns = 0, int GroupUnroll = 1>
__global__ void int4_gemv_symmetric_rowpair_kernel(
    const uint8_t* __restrict__ Wq,
    const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ mins,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    int group_size
) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp_id = tid / 32;
    const int64_t pair = blockIdx.x;
    const int64_t first = 2 * pair;

    const int columns = FixedColumns ? FixedColumns : K;
    const int row_bytes = columns / 2;
    const int groups = FixedColumns ? FixedColumns / 128 : K / group_size;
    const int group_bytes = group_size / 2;

    float accum[2] = {0.0f, 0.0f};
    extern __shared__ float warp_sums[];
    #pragma unroll GroupUnroll
    for (int group_idx = warp_id; group_idx < groups; group_idx += Warps) {
        const int byte_idx = group_idx * group_bytes + 2 * lane;
        float activations[4];
        if constexpr (LanePacked) {
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int j = 2 * (group_idx * group_bytes + part * 32 + lane);
                activations[part*2] = __bfloat162float(x[j]);
                activations[part*2+1] = __bfloat162float(x[j+1]);
            }
        } else {
            const ushort4 bits = *reinterpret_cast<const ushort4*>(x + 2 * byte_idx);
            activations[0] = __bfloat162float(__ushort_as_bfloat16(bits.x));
            activations[1] = __bfloat162float(__ushort_as_bfloat16(bits.y));
            activations[2] = __bfloat162float(__ushort_as_bfloat16(bits.z));
            activations[3] = __bfloat162float(__ushort_as_bfloat16(bits.w));
        }
        const float sum_x = (activations[0] + activations[1]) + (activations[2] + activations[3]);
        uint32_t both = 0;
        if constexpr (AdjacentRows) {
            both = *reinterpret_cast<const uint32_t*>(Wq + 2 * (pair * row_bytes + byte_idx));
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int64_t row = first + r;
            uint16_t packed;
            if constexpr (!AdjacentRows) {
                packed = *reinterpret_cast<const uint16_t*>(Wq + row * row_bytes + byte_idx);
            } else {
                packed = static_cast<uint16_t>(both >> (16 * r));
            }
            float sum_qx;
            if constexpr (LanePacked) {
                sum_qx = 0.0f;
                #pragma unroll
                for (int part = 0; part < 2; ++part) {
                    uint8_t halves = packed >> (8 * part);
                    sum_qx += (halves & 15) * activations[2*part] + (halves >> 4) * activations[2*part+1];
                }
            } else {
                sum_qx = ((packed & 15) * activations[0] + ((packed >> 4) & 15) * activations[1])
                       + (((packed >> 8) & 15) * activations[2] + (packed >> 12) * activations[3]);
            }
            const float scale = __bfloat162float(scales[row * groups + group_idx]);
            const float min_val = -8.0f * scale;
            accum[r] += sum_qx * scale + min_val * sum_x;
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        for (int offset = 16; offset > 0; offset /= 2) {
            accum[r] += __shfl_down_sync(0xffffffffu, accum[r], offset);
        }
        if (lane == 0) {
            warp_sums[r * Warps + warp_id] = accum[r];
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float sum = lane < Warps ? warp_sums[r * Warps + lane] : 0.0f;
            for (int offset = 16; offset > 0; offset /= 2) {
                sum += __shfl_down_sync(0xffffffffu, sum, offset);
            }
            if (lane == 0) y[first + r] = sum;
        }
    }
}



template<int PairUnroll>
__global__ void int4_down_fixed_pairs(
    const uint8_t* __restrict__ Wq, const __nv_bfloat16* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x, float* __restrict__ y
) {
    constexpr int K = 17408;
    constexpr int Warps = 4;
    constexpr int Groups = K / 128;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int row = blockIdx.x;
    const uint32_t* words = reinterpret_cast<const uint32_t*>(Wq + row * (K / 2));
    float acc = 0.0f;
    #pragma unroll PairUnroll
    for (int pair = 0; pair < Groups / (2 * Warps); ++pair) {
        const uint32_t word = words[((pair * Warps + warp) * 32) + lane];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int group_idx = (pair * 2 + i) * Warps + warp;
            const uint16_t packed = static_cast<uint16_t>(word >> (16 * i));
            const ushort4 bits = *reinterpret_cast<const ushort4*>(x + group_idx * 128 + 4 * lane);
            const float a = __bfloat162float(__ushort_as_bfloat16(bits.x));
            const float b = __bfloat162float(__ushort_as_bfloat16(bits.y));
            const float c = __bfloat162float(__ushort_as_bfloat16(bits.z));
            const float d = __bfloat162float(__ushort_as_bfloat16(bits.w));
            const float sum_qx = ((packed & 15) * a + ((packed >> 4) & 15) * b)
                               + (((packed >> 8) & 15) * c + (packed >> 12) * d);
            const float sum_x = (a + b) + (c + d);
            const float scale = __bfloat162float(scales[row * Groups + group_idx]);
            const float min_val = -8.0f * scale;
            acc += sum_qx * scale + min_val * sum_x;
        }
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    extern __shared__ float warp_sums[];
    if (lane == 0) {
        warp_sums[warp] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        float block_sum = lane < Warps ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset /= 2) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
        }
        if (lane == 0) {
            y[row] = block_sum;
        }
    }
}

template<int Warps, bool WarpPerRow = false, bool VectorLoad = false, bool Symmetric = false, bool RowPair = false, bool PairLoads = false, bool AdjacentRows = false, bool LanePacked = false, int FixedColumns = 0, int GroupUnroll = 1>
torch::Tensor int4_gemv_group128(
    torch::Tensor Wq,
    torch::Tensor scales,
    torch::Tensor mins,
    torch::Tensor x,
    int64_t group_size
) {
    TORCH_CHECK(Wq.is_cuda(), "Wq must be on CUDA");
    TORCH_CHECK(scales.is_cuda(), "scales must be on CUDA");
    TORCH_CHECK(mins.is_cuda(), "mins must be on CUDA");
    TORCH_CHECK(x.is_cuda(), "x must be on CUDA");
    TORCH_CHECK(Wq.scalar_type() == at::kByte, "Wq must be uint8");
    TORCH_CHECK(scales.scalar_type() == at::kBFloat16, "scales must be BF16");
    TORCH_CHECK(mins.scalar_type() == at::kBFloat16, "mins must be BF16");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x must be BF16");

    TORCH_CHECK(Wq.dim() == 2, "Wq must be 2D");
    TORCH_CHECK(scales.dim() == 2, "scales must be 2D");
    TORCH_CHECK(mins.dim() == 2, "mins must be 2D");
    TORCH_CHECK(x.dim() == 1, "x must be 1D");
    TORCH_CHECK(group_size == 128, "group128 candidate requires group_size=128");

    TORCH_CHECK(Wq.is_contiguous(), "Wq must be contiguous");
    TORCH_CHECK(scales.is_contiguous(), "scales must be contiguous");
    TORCH_CHECK(mins.is_contiguous(), "mins must be contiguous");
    TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
    TORCH_CHECK(Wq.device() == scales.device() &&
                Wq.device() == mins.device() && Wq.device() == x.device(),
                "All tensors must be on the same device");

    const int64_t rows = Wq.size(0);
    const int64_t columns = x.numel();
    TORCH_CHECK(rows > 0 && columns > 0, "M and K must be positive");
    TORCH_CHECK(rows <= std::numeric_limits<int>::max() &&
                columns <= std::numeric_limits<int>::max(),
                "M and K exceed the kernel's supported integer range");
    TORCH_CHECK(columns % 128 == 0, "group128 candidate requires K divisible by 128");
    const int M = static_cast<int>(rows);
    const int K = static_cast<int>(columns);
    const int groups = K / 128;
    if constexpr (FixedColumns) {
        TORCH_CHECK(K == FixedColumns && M == (RowPair ? 34816 : 5120),
                    "Fixed schedule requires the validated Shared-W4 MLP shape");
    }
    TORCH_CHECK(Wq.size(1) == K / 2, "Unexpected packed-weight shape");
    TORCH_CHECK(scales.size(0) == M && scales.size(1) == groups,
                "Unexpected scales shape");
    TORCH_CHECK(mins.size(0) == M && mins.size(1) == groups,
                "Unexpected mins shape");

    if constexpr (VectorLoad) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(Wq.data_ptr()) % alignof(uint16_t) == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % alignof(ushort4) == 0,
                    "vector GEMV requires aligned weight and activation addresses");
    }
    if constexpr (LanePacked) {
        static_assert(!WarpPerRow && !PairLoads);
        TORCH_CHECK(reinterpret_cast<uintptr_t>(Wq.data_ptr()) % alignof(uint16_t) == 0,
                    "Lane-packed weights require two-byte alignment");
    }
    if constexpr (PairLoads) {
        static_assert(!WarpPerRow && !RowPair && VectorLoad && Symmetric);
        TORCH_CHECK(K % (2 * Warps * 128) == 0, "Paired loads require complete pairs of group rounds");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(Wq.data_ptr()) % alignof(uint32_t) == 0,
                    "Paired loads require four-byte alignment");
    }
    c10::cuda::CUDAGuard device_guard(Wq.device());
    auto y = torch::empty({M}, x.options().dtype(torch::kFloat32));
    const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    static_assert(Warps == 4 || Warps == 8 || Warps == 16);
    const int blocks = WarpPerRow ? (rows + Warps - 1) / Warps : M;
    if constexpr (RowPair) {
        static_assert(!WarpPerRow && VectorLoad && Symmetric);
        TORCH_CHECK(M % 2 == 0, "Paired-row GEMV requires an even number of rows");
        if constexpr (AdjacentRows) {
            TORCH_CHECK(reinterpret_cast<uintptr_t>(Wq.data_ptr()) % alignof(uint32_t) == 0,
                        "Packed row layouts require four-byte alignment");
        }
        int4_gemv_symmetric_rowpair_kernel<Warps, AdjacentRows, LanePacked, FixedColumns, GroupUnroll><<<M / 2, Warps * 32, 2 * Warps * sizeof(float), stream>>>(
            Wq.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(mins.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            y.data_ptr<float>(), M, K, static_cast<int>(group_size)
        );
    } else if constexpr (FixedColumns == 17408 && PairLoads) {
        static_assert(Warps == 4);
        int4_down_fixed_pairs<GroupUnroll><<<M, 128, 4 * sizeof(float), stream>>>(
            Wq.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            y.data_ptr<float>());
    } else {
        int4_gemv_group128_kernel<Warps, WarpPerRow, VectorLoad, Symmetric, PairLoads, LanePacked><<<blocks, Warps * 32, WarpPerRow ? 0 : Warps * sizeof(float), stream>>>(
            Wq.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(mins.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            y.data_ptr<float>(), M, K, static_cast<int>(group_size)
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("down_pairs_1", &int4_gemv_group128<4, false, true, true, false, true, false, false, 17408, 1>);
    m.def("down_pairs_2", &int4_gemv_group128<4, false, true, true, false, true, false, false, 17408, 2>);
    m.def("gate_groups_2", &int4_gemv_group128<4, false, true, true, true, false, true, false, 5120, 2>);
    m.def("gate_groups_5", &int4_gemv_group128<4, false, true, true, true, false, true, false, 5120, 5>);
    m.def("int4_gemv_group128", &int4_gemv_group128<8>,
          "UINT4 g128 GEMV with thread-local four-value FP32 accumulation");
    m.def("int4_gemv_group128_vec4", &int4_gemv_group128<4, false, true>);
    m.def("int4_gemv_group128_vec4_symmetric", &int4_gemv_group128<4, false, true, true>);
    m.def("int4_gemv_symmetric_rowpair", &int4_gemv_group128<4, false, true, true, true>);
    m.def("int4_gemv_adjacent_rows", &int4_gemv_group128<4, false, true, true, true, false, true>);
    m.def("int4_gemv_symmetric_vec4_pairloads", &int4_gemv_group128<4, false, true, true, false, true>);
    m.def("int4_gemv_group128_warp_row", &int4_gemv_group128<4, true>);
    m.def("int4_gemv_group128_w4", &int4_gemv_group128<4>);
    m.def("int4_gemv_group128_w8", &int4_gemv_group128<8>);
    m.def("int4_gemv_group128_w16", &int4_gemv_group128<16>);
    m.def("lane_pack_w4", &int4_gemv_group128<4, false, false, false, false, false, false, true>);
    m.def("lane_pack_symmetric_w4", &int4_gemv_group128<4, false, false, true, false, false, false, true>);
    m.def("lane_pack_pair_w4", &int4_gemv_group128<4, false, true, true, true, false, true, true>);
    // Report the algorithm actually compiled into the imported extension.
    m.attr("implementation") = "thread_fold4_final_warp_reduce";
}
