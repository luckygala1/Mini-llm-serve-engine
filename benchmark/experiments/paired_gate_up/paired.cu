#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

// Gate and up have independent packed rows and affine quantization parameters.
__device__ float row_term(uint16_t q, float a, float b, float c, float d,
                          float sum_x, __nv_bfloat16 scale, __nv_bfloat16 minimum) {
    float dot = ((q & 15) * a + ((q >> 4) & 15) * b)
              + (((q >> 8) & 15) * c + (q >> 12) * d);
    return dot * __bfloat162float(scale) + __bfloat162float(minimum) * sum_x;
}

__global__ void paired_gate_up(const uint16_t* gw, const __nv_bfloat16* gs,
        const __nv_bfloat16* gm, const uint16_t* uw, const __nv_bfloat16* us,
        const __nv_bfloat16* um, const ushort4* x, float* gate, float* up) {
    constexpr int groups = 5120 / 128;
    int row = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float g = 0, u = 0;
    for (int i = warp; i < groups; i += 4) {
        int ix = i * 32 + lane, p = row * groups + i;
        ushort4 bits = x[ix];
        float a = __bfloat162float(__ushort_as_bfloat16(bits.x));
        float b = __bfloat162float(__ushort_as_bfloat16(bits.y));
        float c = __bfloat162float(__ushort_as_bfloat16(bits.z));
        float d = __bfloat162float(__ushort_as_bfloat16(bits.w));
        float sx = (a + b) + (c + d);
        int w = row * (5120 / 4) + ix;
        g += row_term(gw[w], a,b,c,d,sx,gs[p],gm[p]);
        u += row_term(uw[w], a,b,c,d,sx,us[p],um[p]);
    }
    __shared__ float partial[2][4];
    for (int i = 16; i; i /= 2) {
        g += __shfl_down_sync(0xffffffff, g, i);
        u += __shfl_down_sync(0xffffffff, u, i);
    }
    if (lane == 0) { partial[0][warp] = g; partial[1][warp] = u; }
    __syncthreads();
    if (warp == 0) {
        g = lane < 4 ? partial[0][lane] : 0;
        u = lane < 4 ? partial[1][lane] : 0;
        for (int i = 16; i; i /= 2) {
            g += __shfl_down_sync(0xffffffff, g, i);
            u += __shfl_down_sync(0xffffffff, u, i);
        }
        if (lane == 0) { gate[row] = g; up[row] = u; }
    }
}

extern "C" int launch(const uint16_t* gw, const __nv_bfloat16* gs,
        const __nv_bfloat16* gm, const uint16_t* uw, const __nv_bfloat16* us,
        const __nv_bfloat16* um, const ushort4* x, float* gate, float* up, cudaStream_t stream) {
    paired_gate_up<<<17408,128,0,stream>>>(gw,gs,gm,uw,us,um,x,gate,up);
    return cudaGetLastError();
}
