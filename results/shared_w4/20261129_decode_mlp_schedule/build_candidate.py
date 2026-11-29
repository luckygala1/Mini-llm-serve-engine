"""Make experiment-only fixed-shape schedules from the published GEMV source."""
import argparse
from pathlib import Path


DOWN = r"""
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
"""


def edit(source):
    def replace(before, after):
        nonlocal source
        assert source.count(before) == 1, before
        source = source.replace(before, after)

    replace("template<int Warps, bool AdjacentRows, bool LanePacked = false>",
            "template<int Warps, bool AdjacentRows, bool LanePacked = false, int FixedColumns = 0, int GroupUnroll = 1>")
    before = "    float accum[2] = {0.0f, 0.0f};"
    at = source.index(before)
    left = source.rindex("    const int row_bytes = K / 2;", 0, at)
    source = source[:left] + source[left:at].replace(
        "    const int row_bytes = K / 2;\n    const int groups = K / group_size;",
        "    const int columns = FixedColumns ? FixedColumns : K;\n"
        "    const int row_bytes = columns / 2;\n"
        "    const int groups = FixedColumns ? FixedColumns / 128 : K / group_size;",
    ) + source[at:]
    replace("    for (int group_idx = warp_id; group_idx < groups; group_idx += Warps) {",
            "    #pragma unroll GroupUnroll\n    for (int group_idx = warp_id; group_idx < groups; group_idx += Warps) {")
    replace("template<int Warps, bool WarpPerRow = false, bool VectorLoad = false, bool Symmetric = false, bool RowPair = false, bool PairLoads = false, bool AdjacentRows = false, bool LanePacked = false>",
            DOWN + "\n"
            "template<int Warps, bool WarpPerRow = false, bool VectorLoad = false, bool Symmetric = false, bool RowPair = false, bool PairLoads = false, bool AdjacentRows = false, bool LanePacked = false, int FixedColumns = 0, int GroupUnroll = 1>")
    replace("    const int groups = K / 128;\n    TORCH_CHECK(Wq.size(1)",
            """    const int groups = K / 128;
    if constexpr (FixedColumns) {
        TORCH_CHECK(K == FixedColumns && M == (RowPair ? 34816 : 5120),
                    "Fixed schedule requires the validated Shared-W4 MLP shape");
    }
    TORCH_CHECK(Wq.size(1)""")
    replace("int4_gemv_symmetric_rowpair_kernel<Warps, AdjacentRows, LanePacked><<<",
            "int4_gemv_symmetric_rowpair_kernel<Warps, AdjacentRows, LanePacked, FixedColumns, GroupUnroll><<<")
    replace("    } else {\n        int4_gemv_group128_kernel<Warps, WarpPerRow, VectorLoad, Symmetric, PairLoads, LanePacked><<<",
            """    } else if constexpr (FixedColumns == 17408 && PairLoads) {
        static_assert(Warps == 4);
        int4_down_fixed_pairs<GroupUnroll><<<M, 128, 4 * sizeof(float), stream>>>(
            Wq.data_ptr<uint8_t>(),
            reinterpret_cast<const __nv_bfloat16*>(scales.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            y.data_ptr<float>());
    } else {
        int4_gemv_group128_kernel<Warps, WarpPerRow, VectorLoad, Symmetric, PairLoads, LanePacked><<<""")
    replace("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {", """PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("down_pairs_1", &int4_gemv_group128<4, false, true, true, false, true, false, false, 17408, 1>);
    m.def("down_pairs_2", &int4_gemv_group128<4, false, true, true, false, true, false, false, 17408, 2>);
    m.def("gate_groups_2", &int4_gemv_group128<4, false, true, true, true, false, true, false, 5120, 2>);
    m.def("gate_groups_5", &int4_gemv_group128<4, false, true, true, true, false, true, false, 5120, 5>);""")
    return source


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.output.open("x") as out:
        out.write(edit(args.source.read_text()))
