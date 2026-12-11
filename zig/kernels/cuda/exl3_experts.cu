// EXL3 routed experts: grouping, grouped GEMMs, epilogues; port of tensorfold's experts.cu (ExLlamaV3, Turboderp).

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "exl3_decode.cuh"
#include "exl3_plan.cuh"
#include "exl3_grouped.cuh"

// ---------------------------------------------------------------------------------------------------------------

// sm_120 and sm_121 read a warp's next k tile ahead, bit-equal (contract_exl3_grouped.zig); older SMs keep main's loop.
#if __CUDA_ARCH__ >= 1200
constexpr int GROUPED_LOAD = tf_exl3::AHEAD;
#else
constexpr int GROUPED_LOAD = tf_exl3::PLAIN;
#endif

extern "C" __global__ void tf_exl3_grouped_0(tf_exl3::GroupedArgs a) {  // 3inst, any width
    tf_exl3::grouped_body<0, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_1(tf_exl3::GroupedArgs a) {  // mcg, any width
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

extern "C" __global__ void tf_exl3_grouped_2(tf_exl3::GroupedArgs a) {  // mul1, any width (RED-SNOW's experts)
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

// Specialized mcg decode kernels for uniform 2-bit (K2=4), 3-bit (K2=6), 4-bit (K2=8): no 15-way switch, shared rotated x.
// Both MR=8 and MR=16 GU use (nb, zz, u) so each expert's tiles & empty tail group together; MR=16 uses L2::evict_first (ld.global.cs) to preserve shared_gu in L2.
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k4(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 4, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k6(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 6, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 8, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k4_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 4, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k6_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 6, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k8_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 8, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}

// Fused down-projection variants (sk==1): apply fwht128 + svh_d and write directly to y_out (skips z & down_slots_strided).
// Grid (nb, u, mt) groups all 32 nblocks per expert for contiguous DRAM pages & clean empty-slot tail (-0.50 ms C=1, -3.26 ms C=4).
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k4_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 4, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k6_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 6, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 8, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k4_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 4, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k6_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 6, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_1_k8_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<1, 8, 4, GROUPED_LOAD, 8, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}

// Specialized mul1 (CB=2) 2-bit (K2=4) and 2.5-bit (K2=5) decode kernels: same 4-CTA/SM occupancy and fused down epilogue as mcg.
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k4(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 4, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k4_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 4, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k4_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 4, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k4_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 4, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k5(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 5, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k5_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 5, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k5_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 5, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k5_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 5, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
// Specialized mul1 (CB=2) 4-bit (K2=8) decode kernels: same 4-CTA/SM occupancy and fused down epilogue as k4/k5.
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 8, 16, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k8_m8(tf_exl3::GroupedKArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 8, 8, tf_exl3::GroupedKArgs, false, true>(a, blockIdx.z, blockIdx.x, blockIdx.y, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 8, 16, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}
extern "C" __global__ void __launch_bounds__(128, 4) tf_exl3_grouped_2_k8_m8_down(tf_exl3::GroupedDownArgs a) {
    tf_exl3::grouped_body<2, 8, 4, GROUPED_LOAD, 8, 8, tf_exl3::GroupedDownArgs, true, true>(a, blockIdx.y, blockIdx.x, blockIdx.z, a.xdiv);
}

namespace tf_exl3 {

// Grouping in one block: distinct experts (< E) in id order, members row * 32 + slot in row order, -1 after the last.
constexpr int GROUP_THREADS = 1024;
constexpr int GROUP_PER_THREAD = 4;

struct GroupArgs {
    const int* pick; // int32 [rows * slots]
    int* uids; // int32 [nexp_max]
    int* ucount; // int32 [1]
    int* members; // int32 [nexp_max, maxm]
    int rows, slots, experts, maxm;
};

extern "C" __global__ void __launch_bounds__(GROUP_THREADS) tf_exl3_group(const GroupArgs a) {
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = a.rows * a.slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) sh_pick[i] = a.pick[i];
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < a.experts)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    // exclusive scan of `used` over threads
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v; // exclusive per warp
        if (lane == 31) a.ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        a.uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < a.maxm; ++i)
            if (sh_pick[i] == e) a.members[place * a.maxm + j++] = (i / a.slots) * 32 + (i % a.slots);
        for (; j < a.maxm; ++j) a.members[place * a.maxm + j] = -1;
        ++place;
    }
}

// Strided grouping/epilogue/down_combine: avoids 2D compact/scatter copies when pick/y have extra shared-expert slot(s).
struct GroupStridedArgs {
    const int* pick; // int32 [rows, pick_stride]
    int* uids;
    int* ucount;
    int* members;
    int rows, slots, pick_stride, experts, maxm;
};

extern "C" __global__ void __launch_bounds__(GROUP_THREADS) tf_exl3_group_strided(const GroupStridedArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = a.rows * a.slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) {
        const int r = i / a.slots, s = i % a.slots;
        sh_pick[i] = a.pick[r * a.pick_stride + s];
    }
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < a.experts)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) a.ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        a.uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < a.maxm; ++i)
            if (sh_pick[i] == e) a.members[place * a.maxm + j++] = (i / a.slots) * 32 + (i % a.slots);
        for (; j < a.maxm; ++j) a.members[place * a.maxm + j] = -1;
        ++place;
    }
}

// O(1) bitmask grouping for E <= 320 and rows * slots <= 256 (100% bit-identical to tf_exl3_group / _strided).
template <bool Strided>
__device__ __forceinline__ void group_bm_body(
    const int* __restrict__ pick, int* __restrict__ uids, int* __restrict__ ucount,
    int* __restrict__ members, int rows, int slots, int pick_stride, int experts, int maxm) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    constexpr int MAX_E = 320;
    constexpr int WORDS = 8; // up to 256 picks
    __shared__ uint32_t sh_mask[MAX_E * WORDS];
    __shared__ int warp_tot[10];

    const int tid = threadIdx.x;
    const int n = rows * slots;
    const int nwords = (n + 31) >> 5;
    const int total_w = experts * nwords;
    for (int i = tid; i < total_w; i += 320) sh_mask[i] = 0u;
    __syncthreads();

    if (tid < n) {
        const int e = Strided ? pick[(tid / slots) * pick_stride + (tid % slots)] : pick[tid];
        if ((unsigned)e < (unsigned)experts) {
            atomicOr(&sh_mask[e * nwords + (tid >> 5)], 1u << (tid & 31));
        }
    }
    __syncthreads();

    const int lane = tid & 31, warp = tid >> 5;
    uint32_t mw[WORDS];
    uint32_t any = 0u;
    if (tid < experts) {
        const uint32_t* p = sh_mask + tid * nwords;
        for (int w = 0; w < nwords; ++w) {
            uint32_t v = p[w];
            mw[w] = v;
            any |= v;
        }
    }
    const uint32_t active_mask = __ballot_sync(0xffffffffu, any != 0u);
    const int warp_cnt = __popc(active_mask);
    if (lane == 0) warp_tot[warp] = warp_cnt;
    __syncthreads();

    if (warp == 0) {
        int v = (lane < 10) ? warp_tot[lane] : 0;
        int s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        if (lane < 10) warp_tot[lane] = s - v;
        if (lane == 9) ucount[0] = s;
    }
    __syncthreads();

    if (any != 0u) {
        const int place = warp_tot[warp] + __popc(active_mask & ((1u << lane) - 1u));
        uids[place] = tid;
        int* row = members + (size_t)place * maxm;
        int m = 0;
        for (int w = 0; w < nwords && m < maxm; ++w) {
            uint32_t bits = mw[w];
            while (bits && m < maxm) {
                int b = __ffs(bits) - 1;
                bits &= bits - 1u;
                int idx = (w << 5) + b;
                row[m++] = (idx / slots) * 32 + (idx % slots);
            }
        }
        for (; m < maxm; ++m) row[m] = -1;
    }
}

extern "C" __global__ void __launch_bounds__(320) tf_exl3_group_bm(const GroupArgs a) {
    group_bm_body<false>(a.pick, a.uids, a.ucount, a.members, a.rows, a.slots, a.slots, a.experts, a.maxm);
}

extern "C" __global__ void __launch_bounds__(320) tf_exl3_group_strided_bm(const GroupStridedArgs a) {
    group_bm_body<true>(a.pick, a.uids, a.ucount, a.members, a.rows, a.slots, a.pick_stride, a.experts, a.maxm);
}

// Program (slot, 128-block of K, matrix): Xh = fp16((x * suh) @ H) for gate and up of every routed slot (pick < E).
struct RotInArgs {
    const void* x; // bf16 or fp16 [rows, x_stride]
    int x_stride;
    int x_dtype; // 0: fp16, 1: bf16 (exl3.zig DType)
    const int* pick; // int32 [rows * slots]
    const half* suh0; // fp16 [E, K], gate
    const half* suh1; // fp16 [E, K], up
    half* out0; // fp16 [P, K]
    half* out1;
    int k, slots, experts;
};

extern "C" __global__ void tf_exl3_experts_rot_in(const RotInArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int row = p / a.slots;
    const half* suh = (mat ? a.suh1 : a.suh0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    const uint16_t* xr = reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + blk * 128 + 4 * lane;
    float v[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xv[j]) * __half2float(suh[j]);
    } else {
        const half* xv = reinterpret_cast<const half*>(xr);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __half2float(xv[j]) * __half2float(suh[j]);
    }
    fwht128(v, lane);
    half* o = (mat ? a.out1 : a.out0) + (size_t)p * a.k + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Strided variant of tf_exl3_experts_rot_in with PDL for non-shared-suh routed experts (pick has row stride pick_stride).
struct RotInStridedArgs {
    const void* x; // bf16 or fp16 [rows, x_stride]
    int x_stride;
    int x_dtype; // 0: fp16, 1: bf16
    const int* pick; // int32 [rows, pick_stride]
    const half* suh0; // fp16 [E, K], gate
    const half* suh1; // fp16 [E, K], up
    half* out0; // fp16 [P, K]
    half* out1;
    int k, slots, pick_stride, experts;
};

extern "C" __global__ void tf_exl3_experts_rot_in_strided(const RotInStridedArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int row = p / a.slots, sl = p % a.slots;
    const int e = a.pick[row * a.pick_stride + sl];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int col = blk * 128 + 4 * lane;
    const uint2 s0_2 = *reinterpret_cast<const uint2*>(a.suh0 + (size_t)e * a.k + col);
    const uint2 s1_2 = *reinterpret_cast<const uint2*>(a.suh1 + (size_t)e * a.k + col);
    const uint2 xr2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(a.x) + (size_t)row * a.x_stride + col);
    const half* hs0 = reinterpret_cast<const half*>(&s0_2);
    const half* hs1 = reinterpret_cast<const half*>(&s1_2);
    float vg[4], vu[4];
    if (a.x_dtype == 1) {
        const __nv_bfloat16* xv = reinterpret_cast<const __nv_bfloat16*>(&xr2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = __bfloat162float(xv[j]);
            vg[j] = v * __half2float(hs0[j]);
            vu[j] = v * __half2float(hs1[j]);
        }
    } else {
        const half* xv = reinterpret_cast<const half*>(&xr2);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = __half2float(xv[j]);
            vg[j] = v * __half2float(hs0[j]);
            vu[j] = v * __half2float(hs1[j]);
        }
    }
    fwht128(vg, lane);
    fwht128(vu, lane);
    uint2 pg, pu;
    __half2* h2g = reinterpret_cast<__half2*>(&pg);
    __half2* h2u = reinterpret_cast<__half2*>(&pu);
    h2g[0] = __floats2half2_rn(vg[0] * HAD_SCALE, vg[1] * HAD_SCALE);
    h2g[1] = __floats2half2_rn(vg[2] * HAD_SCALE, vg[3] * HAD_SCALE);
    h2u[0] = __floats2half2_rn(vu[0] * HAD_SCALE, vu[1] * HAD_SCALE);
    h2u[1] = __floats2half2_rn(vu[2] * HAD_SCALE, vu[3] * HAD_SCALE);
    const size_t off = (size_t)p * a.k + col;
    *reinterpret_cast<uint2*>(a.out0 + off) = pg;
    *reinterpret_cast<uint2*>(a.out1 + off) = pu;
}

// Program (slot, 128-block of the width): splits summed in order, rotated, * svh, SwiGLU (0: bf16, 1: fp32), then Xd.
struct GateUpArgs {
    const float* z; // [(mat * sk + split) * P + p] * N + col
    const int* pick; // int32 [P]
    const half* svh_g; // fp16 [E, N]
    const half* svh_u; // fp16 [E, N]
    const half* suh_d; // fp16 [E, N]
    half* xd; // fp16 [P, N]
    int p, n, sk, experts;
    float limit;
    int act_mode;
};

extern "C" __global__ void tf_exl3_gateup_epilogue(const GateUpArgs a) {
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = a.pick[p];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f}, uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < a.sk; ++s) {
        const float4 zg = *reinterpret_cast<const float4*>(a.z + ((size_t)(0 * a.sk + s) * a.p + p) * a.n + n);
        const float4 zu = *reinterpret_cast<const float4*>(a.z + ((size_t)(1 * a.sk + s) * a.p + p) * a.n + n);
        gv[0] += zg.x; gv[1] += zg.y; gv[2] += zg.z; gv[3] += zg.w;
        uv[0] += zu.x; uv[1] += zu.y; uv[2] += zu.z; uv[3] += zu.w;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    const uint2 sg2 = *reinterpret_cast<const uint2*>(a.svh_g + (size_t)e * a.n + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(a.svh_u + (size_t)e * a.n + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(a.suh_d + (size_t)e * a.n + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (a.act_mode == 0) {
            float gg = bf16r(gv[j] * HAD_SCALE * __half2float(hsg[j]));
            float uu = bf16r(uv[j] * HAD_SCALE * __half2float(hsu[j]));
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = gv[j] * HAD_SCALE * __half2float(hsg[j]);
            float uu = uv[j] * HAD_SCALE * __half2float(hsu[j]);
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(hsd[j]);
    }
    fwht128(v, lane);
    half* o = a.xd + (size_t)p * a.n + n;
    uint2 packed;
    __half2* h2 = reinterpret_cast<__half2*>(&packed);
    h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
    *reinterpret_cast<uint2*>(o) = packed;
}

struct GateUpStridedArgs {
    const float* z;
    const int* pick; // int32 [rows, pick_stride]
    const half* svh_g;
    const half* svh_u;
    const half* suh_d;
    half* xd;
    int p, n, sk, experts, slots, pick_stride;
    float limit;
    int act_mode;
};

extern "C" __global__ void tf_exl3_gateup_epilogue_strided(const GateUpStridedArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int r = p / a.slots, s_idx = p % a.slots;
    const int e = a.pick[r * a.pick_stride + s_idx];
    if (e < 0 || e >= a.experts) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f}, uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < a.sk; ++s) {
        const float4 zg = *reinterpret_cast<const float4*>(a.z + ((size_t)(0 * a.sk + s) * a.p + p) * a.n + n);
        const float4 zu = *reinterpret_cast<const float4*>(a.z + ((size_t)(1 * a.sk + s) * a.p + p) * a.n + n);
        gv[0] += zg.x; gv[1] += zg.y; gv[2] += zg.z; gv[3] += zg.w;
        uv[0] += zu.x; uv[1] += zu.y; uv[2] += zu.z; uv[3] += zu.w;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    const uint2 sg2 = *reinterpret_cast<const uint2*>(a.svh_g + (size_t)e * a.n + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(a.svh_u + (size_t)e * a.n + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(a.suh_d + (size_t)e * a.n + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (a.act_mode == 0) {
            float gg = bf16r(gv[j] * HAD_SCALE * __half2float(hsg[j]));
            float uu = bf16r(uv[j] * HAD_SCALE * __half2float(hsu[j]));
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = gv[j] * HAD_SCALE * __half2float(hsg[j]);
            float uu = uv[j] * HAD_SCALE * __half2float(hsu[j]);
            if (a.limit > 0) { gg = upTo(gg, a.limit); uu = within(uu, a.limit); }
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(hsd[j]);
    }
    fwht128(v, lane);
    half* o = a.xd + (size_t)p * a.n + n;
    uint2 packed;
    __half2* h2 = reinterpret_cast<__half2*>(&packed);
    h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
    *reinterpret_cast<uint2*>(o) = packed;
}

// Program (member row, 128-block of the width): down epilogue and combine in one launch, the same bits as the two.
struct DownArgs {
    const float* z; // [split * P + p] * D + col
    const int* pick; // int32 [P]
    const half* svh_d; // fp16 [E, D]
    float* y; // fp32 [P, D]
    const float* wts; // fp32 [rows, slots]
    float* out; // fp32 [rows, D]
    int p, d, sk, experts, slots;
};

extern "C" __global__ void tf_exl3_down_combine(const DownArgs a) {
    __shared__ float4 part[32][32]; // [slot][lane]: the slot's 4 outputs of the lane
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[p];
    float o[4];
    if (e >= 0 && e < a.experts) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            o[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
            a.y[(size_t)p * a.d + n + j] = o[j];
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = a.y[(size_t)p * a.d + n + j];
    }
    if (!a.wts) return; // runSlots reads the same post-rotation per-slot FP32 outputs without reducing them.
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < a.slots; ++q) {
        const float w = a.wts[r * a.slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) a.out[(size_t)r * a.d + n + j] = acc[j];
}

struct DownStridedArgs {
    const float* z; // [split * P + p] * D + col
    const int* pick; // int32 [rows, pick_stride]
    const half* svh_d; // fp16 [E, D]
    float* y; // fp32 [rows, y_slot_stride, D]
    int p, d, sk, experts, slots, pick_stride, y_slot_stride;
};

extern "C" __global__ void tf_exl3_down_slots_strided(const DownStridedArgs a) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * a.slots + k;
    const int e = a.pick[r * a.pick_stride + k];
    if (e < 0 || e >= a.experts) return;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int q = 0; q < a.sk; ++q) s += a.z[((size_t)q * a.p + p) * a.d + n + j];
        v[j] = s;
    }
    fwht128(v, lane);
    float* dst = a.y + ((size_t)r * a.y_slot_stride + k) * a.d + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = v[j] * HAD_SCALE * __half2float(a.svh_d[(size_t)e * a.d + n + j]);
}

}  // namespace tf_exl3

extern "C" __global__ void tf_exl3_plan_rotate(const PlanStage a) {
    const int it = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    if (it >= a.counts[0]) return;
    const int e = a.items[3 * it], first = a.items[3 * it + 1], count = a.items[3 * it + 2];
    if (e == a.skip) return;
    const int lane = threadIdx.x;
    const half* su = (mat ? a.su1 : a.su0) + (size_t)e * a.k + blk * 128 + 4 * lane;
    for (int j = 0; j < count; ++j) {
        const int p = a.members[first + j], row = a.slots ? p / a.slots : p;
        const __nv_bfloat16* x = a.x + (size_t)row * a.stride + blk * 128 + 4 * lane;
        float v[4];
        for (int q = 0; q < 4; ++q) v[q] = __bfloat162float(x[q]) * __half2float(su[q]);
        tf_exl3::fwht128(v, lane);
        half* out = (mat ? a.x1 : a.x0) + (size_t)p * a.k + blk * 128 + 4 * lane;
        for (int q = 0; q < 4; ++q) out[q] = __float2half_rn(v[q] * tf_exl3::HAD_SCALE);
    }
}

extern "C" __global__ void tf_exl3_plan_finish(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED>(a); }
extern "C" __global__ void tf_exl3_plan_finish_after(const PlanStage a) { tf_exl3::plan_finish<tf_exl3::FINISH_SERVED, true>(a); }

// Transposed fp32 prompt accumulators in the shared EXL3 module; decode kernels above stay unchanged.
#include "exl3_prompt.cuh"
using namespace tf_exl3_prompt;
extern "C" __global__ void tf_exl3_prompt_rotate(const __nv_bfloat16* __restrict__ x, int x_stride, const half* __restrict__ suh,
        half* __restrict__ out, int K) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int row = blockIdx.x, blk = blockIdx.y;
    const int lane = threadIdx.x;
    const uint2 sh2 = *reinterpret_cast<const uint2*>(suh + blk * 128 + 4 * lane);
    const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + blk * 128 + 4 * lane);
    const half* sh = reinterpret_cast<const half*>(&sh2);
    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(xr[j]) * __half2float(sh[j]);
    fwht128(v, lane);
    half* o = out + (size_t)row * K + blk * 128 + 4 * lane;
    uint2 packed;
    __half2* h2 = reinterpret_cast<__half2*>(&packed);
    h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
    *reinterpret_cast<uint2*>(o) = packed;
}

// Gate and up of one width K2 (8: 4 bits, 6: 3 bits, 4: 2 bits); smem_raw holds tsmem_bytes<K2, TBK_>() bytes.
template <int K2, int TBK_ = TBK, int TSTAGES_ = TSTAGES, int CB = CB_MCG>
__device__ __forceinline__ void prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd, int K, int N,
        int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh) {
    if (xdiv > 1) {
        if constexpr (TBK_ == 64) {
            if ((K & 63) == 0) tgateup<TPM, K2, 64, TSTAGES_, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
            else tgateup<TPM, K2, 32, TSTAGES, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
        } else {
            tgateup<TPM, K2, 32, TSTAGES, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
        }
    } else {
        tgateup<2 * TPM, K2, 32, TSTAGES, CB>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, 1, limit, act_mode, smem_raw, rows_sh);
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<8>()];   // one buffer for either instantiation
    __shared__ int rows_sh[TPM];
    prompt_gu<8>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

// The same at 2 bits: gate and up both 2-bit mcg (tile_words<4>: 64-byte tiles), TBK=64, TSTAGES=4 (49.2 KiB dyn SMEM, 2 CTAs/SM).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k4(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    prompt_gu<4, 64, 4>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

// Specialized single-instantiation 2-bit shared-X gate/up (K%64==0, act_mode=0, limit==0, optional contiguous Xd[first+i]):
// ~2,500 SASS (vs 8,952 in general gu_k4), coalesced L2::256B weight cp.async, overlapped dec_tile (-63.7 ms / 4096 tok, diff=0).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k4_shx(const half* __restrict__ X,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][TNB][4];
    tmain<2, TPM, 4, 64, 4>(X, X, Tg, Tu, rows_sh, cnt, e, K, N >> 4, cb, xdiv, reinterpret_cast<half*>(smem_raw), acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int mat = warp >> 2;
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]);
        fsu[j] = __half2float(hsu[j]);
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int idx_out = contig_xd ? (first + hf * TPH + i) : rows_sh[hf * TPH + i];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * HAD_SCALE * fsg[j]);
                float uu = bf16r(uv[j] * HAD_SCALE * fsu[j]);
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            half* o = xd + (size_t)idx_out * N + n;
            uint2 packed;
            __half2* h2 = reinterpret_cast<__half2*>(&packed);
            h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
            h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
            *reinterpret_cast<uint2*>(o) = packed;
        }
    }
}

// The same at 3 bits: gate and up both 3-bit mcg (tile_words<6>: 96-byte tiles), the arguments tf_exl3_prompt_gu's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k6(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<6>()];
    __shared__ int rows_sh[TPM];
    prompt_gu<6>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

// The kernel reads its item and fills rows_sh itself, so that its launch bound still limits the thread arithmetic.
#define TF_EXL3_PROMPT_DOWN_HEAD()                                                                                       \
    qmm_frag::grid_launch();                                                                                             \
    qmm_frag::grid_wait();                                                                                               \
    const int cb = blockIdx.x, item = blockIdx.y;                                                                        \
    if (item >= counts[0]) return;                                                                                       \
    const int e = items[3 * item];                                                                                       \
    if (e == skip) return;                                                                                               \
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];                                                    \
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;            \
    __syncthreads();                                                                                                     \
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
// Block (256 model-width columns, item): y[row][slot][:] = the down epilogue of the item's pairs (this rank's share).
template <int K2, int TBK_ = TBK, int CB = CB_MCG>
__device__ __forceinline__ void prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, unsigned char* smem_raw, const int* rows_sh, int cb, int e, int cnt, int warp, int lane) {
    float acc[TMT][TNB][4];
    if constexpr (TBK_ == 64) {
        if ((K & 63) == 0) tmain<1, TPM, K2, 64, TSTAGES, CB>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc);
        else tmain<1, TPM, K2, 32, TSTAGES, CB>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc);
    } else {
        tmain<1, TPM, K2, 32, TSTAGES, CB>(Xd, Xd, Td, Td, rows_sh, cnt, e, K, D >> 4, cb, 1, reinterpret_cast<half*>(smem_raw), acc);
    }
    float* Ed = reinterpret_cast<float*>(smem_raw);
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Ed, DN_ES, warp * TMT * 16, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int n = cb * 256 + blk * 128 + 4 * lane;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = Ed[(size_t)i * DN_ES + blk * 128 + 4 * lane + j];
                fwht128(v, lane);
                const half* sv = svh_d + (size_t)e * D + n;
                float* o = y + (size_t)p * D + n;
                *reinterpret_cast<float4*>(o) = make_float4(
                    v[0] * HAD_SCALE * __half2float(sv[0]),
                    v[1] * HAD_SCALE * __half2float(sv[1]),
                    v[2] * HAD_SCALE * __half2float(sv[2]),
                    v[3] * HAD_SCALE * __half2float(sv[3]));
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<8>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<8>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

// The same at 2 bits (2-bit mcg down), the arguments tf_exl3_prompt_down's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k4(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<4>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<4>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

// The same at 3 bits (3-bit mcg down), TBK=64 (43.0 KiB SMEM, 2 CTAs/SM), the arguments tf_exl3_prompt_down's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k6(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<6, 64>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<6, 64>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

// 3-bit mcg down with MT_W=1, ST=4 (128 cols/CTA, grid.x = D/128, 45.1 KiB SMEM -> 2 CTAs/SM on GB10).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k6_m1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<6>()) * 2;  // 45,056 B
    constexpr int M1_EP = TPH * GU_ES * 4;                                    // 16,896 B
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    float acc[TNB][4];
    tmain_m1_k64<6, 4>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            *reinterpret_cast<float4*>(y + (size_t)p * D + n) = make_float4(
                v[0] * HAD_SCALE * fsv[0],
                v[1] * HAD_SCALE * fsv[1],
                v[2] * HAD_SCALE * fsv[2],
                v[3] * HAD_SCALE * fsv[3]);
        }
    }
}

// Column-grouped bit-deterministic int32 fixed-point (2^16) atomicAdd down_k6_m1 into `sy_i32[row, D]`:
// eliminates 8x FP32 `ey` DRAM write+read while keeping 100% associative/commutative integer summation across CTA order.
// Grid: (cb_per_group, items, G) where G=4 (rows>2048) or G=2 (rows<=2048) keeps 16 MiB strip L2-hot.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k6_m1_atomic(
        const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<6>()) * 2;
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TNB][4];
    tmain_m1_k64<6, 4>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float w = wts[p];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            int* dst = sy_i32 + (size_t)r * D + n;
            const float sc = w * HAD_SCALE * 65536.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv = fminf(fmaxf(v[j] * fsv[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst + j, __float2int_rn(qv));
            }
        }
    }
}

// 2-bit mul1 (CB_MUL1) prompt kernels: gate/up, down, and column-grouped bit-deterministic int32 atomicAdd down.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k4_mul1(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    prompt_gu<4, 64, 4, CB_MUL1>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k4_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<4>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<4, 32, CB_MUL1>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k4_m1_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<4>()) * 2;  // 40,960 B
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    float acc[TNB][4];
    tmain_m1_k64<4, 4, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            *reinterpret_cast<float4*>(y + (size_t)p * D + n) = make_float4(
                v[0] * HAD_SCALE * fsv[0],
                v[1] * HAD_SCALE * fsv[1],
                v[2] * HAD_SCALE * fsv[2],
                v[3] * HAD_SCALE * fsv[3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k4_m1_atomic_mul1(
        const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<4>()) * 2;
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TNB][4];
    tmain_m1_k64<4, 4, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float w = wts[p];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            int* dst = sy_i32 + (size_t)r * D + n;
            const float sc = w * HAD_SCALE * 65536.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv = fminf(fmaxf(v[j] * fsv[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst + j, __float2int_rn(qv));
            }
        }
    }
}

extern "C" __global__ void tf_exl3_prompt_invert_members(
        const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, int* __restrict__ pos) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int it = blockIdx.x;
    if (it >= counts[0]) return;
    const int first = items[3 * it + 1], cnt = items[3 * it + 2];
    const int i = threadIdx.x;
    if (i < cnt) pos[members[first + i]] = first + i;
}

__device__ __forceinline__ void st_global_cs_u2(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(dst), "r"(v.x), "r"(v.y));
}

// Row-grouped interleaved prompt rotation for non-shared-suh routed experts (top_k <= 8):
// reads x[row] once into SMEM across all routed slots, writes interleaved Xgu[pos[p_src], 2, K] via streaming stores.
extern "C" __global__ void __launch_bounds__(256, 4) tf_exl3_prompt_rot_in_interleaved(
        const __nv_bfloat16* __restrict__ x, int x_stride,
        const int* __restrict__ pick, int pick_stride,
        const int* __restrict__ out_pos,
        const half* __restrict__ suh0, const half* __restrict__ suh1,
        half* __restrict__ xgu, int K, int top_k, int experts) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int blk = blockIdx.x, row = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col = blk * 128 + 4 * lane;
    __shared__ uint2 x_sh[32];
    if (warp == 0) x_sh[lane] = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
    __syncthreads();
    if (warp >= top_k) return;
    const int p_src = row * pick_stride + warp;
    const int e = pick[p_src];
    if (e < 0 || e >= experts) return;
    const uint2 xr2 = x_sh[lane];
    const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
    float xv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xv[j] = __bfloat162float(xr[j]);
    const uint2 s0_2 = *reinterpret_cast<const uint2*>(suh0 + (size_t)e * K + col);
    const uint2 s1_2 = *reinterpret_cast<const uint2*>(suh1 + (size_t)e * K + col);
    const half* hs0 = reinterpret_cast<const half*>(&s0_2);
    const half* hs1 = reinterpret_cast<const half*>(&s1_2);
    float vg[4], vu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        vg[j] = xv[j] * __half2float(hs0[j]);
        vu[j] = xv[j] * __half2float(hs1[j]);
    }
    fwht128(vg, lane);
    fwht128(vu, lane);
    uint2 pg, pu;
    __half2* h2g = reinterpret_cast<__half2*>(&pg);
    __half2* h2u = reinterpret_cast<__half2*>(&pu);
    h2g[0] = __floats2half2_rn(vg[0] * HAD_SCALE, vg[1] * HAD_SCALE);
    h2g[1] = __floats2half2_rn(vg[2] * HAD_SCALE, vg[3] * HAD_SCALE);
    h2u[0] = __floats2half2_rn(vu[0] * HAD_SCALE, vu[1] * HAD_SCALE);
    h2u[1] = __floats2half2_rn(vu[2] * HAD_SCALE, vu[3] * HAD_SCALE);
    const int dst_idx = out_pos[p_src];
    const size_t base = (size_t)dst_idx * 2 * K + col;
    st_global_cs_u2(xgu + base, pg);
    st_global_cs_u2(xgu + base + K, pu);
}

// Pack 4 FP32 values per lane into k16-permuted E4M3 (order [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15])
// so EXL3 decode matches QMMA.16832 A/B fragments with zero inner-loop shuffles.
__device__ __forceinline__ uint32_t pack_k16_perm_e4m3_ex(const float (&v)[4], float inv_s, int lane) {
#if __CUDA_ARCH__ >= 890
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v[1] * inv_s), "f"(v[0] * inv_s));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v[3] * inv_s), "f"(v[2] * inv_s));
    const uint32_t p = (uint32_t)lo | ((uint32_t)hi << 16);
#else
    const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(v[0] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(v[1] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(v[2] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(v[3] * inv_s, __NV_SATFINITE, __NV_E4M3);
    const uint32_t p = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
#endif
    const int q = lane & 3, base = lane & ~3;
    const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));
    const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));
    return (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
}

__device__ __forceinline__ void st_global_cs_u1(void* p, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

// Single-pass register-cached interleaved FP8 rotation for non-shared-suh routed experts (K <= 8192):
// Grid = (top_k, rows, 1), block = 256 (8 warps); writes k16-permuted uint8_t Xgu8[dst_idx, 2, K] + float Xgu_sc[dst_idx, 2].
__device__ __forceinline__ void rot_in_fp8_k4096_slot(
        const float (&xr_f)[4][4], int e, int dst_idx,
        const half* __restrict__ suh0, const half* __restrict__ suh1,
        uint8_t* __restrict__ xgu8, float* __restrict__ xgu_sc,
        int K, int warp, int lane, float (&sm_g)[8], float (&sm_u)[8]) {
    float bg[4][4], bu[4][4];
    float amax_g = 0.0f, amax_u = 0.0f;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int col = (warp + bi * 8) * 128 + 4 * lane;
        const uint2 s0_2 = __ldg(reinterpret_cast<const uint2*>(suh0 + (size_t)e * K + col));
        const uint2 s1_2 = __ldg(reinterpret_cast<const uint2*>(suh1 + (size_t)e * K + col));
        const float2 g0 = __half22float2(*reinterpret_cast<const half2*>(&s0_2.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const half2*>(&s0_2.y));
        const float2 u0 = __half22float2(*reinterpret_cast<const half2*>(&s1_2.x));
        const float2 u1 = __half22float2(*reinterpret_cast<const half2*>(&s1_2.y));
        float vg[4] = {xr_f[bi][0] * g0.x, xr_f[bi][1] * g0.y, xr_f[bi][2] * g1.x, xr_f[bi][3] * g1.y};
        float vu[4] = {xr_f[bi][0] * u0.x, xr_f[bi][1] * u0.y, xr_f[bi][2] * u1.x, xr_f[bi][3] * u1.y};
        fwht128(vg, lane);
        fwht128(vu, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            bg[bi][j] = vg[j];
            bu[bi][j] = vu[j];
            amax_g = fmaxf(amax_g, fabsf(vg[j]));
            amax_u = fmaxf(amax_u, fabsf(vu[j]));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax_g = fmaxf(amax_g, __shfl_xor_sync(0xffffffffu, amax_g, off));
        amax_u = fmaxf(amax_u, __shfl_xor_sync(0xffffffffu, amax_u, off));
    }
    if (lane == 0) { sm_g[warp] = amax_g; sm_u[warp] = amax_u; }
    __syncthreads();
    if (warp == 0) {
        float mg = (lane < 8) ? sm_g[lane] : 0.0f;
        float mu = (lane < 8) ? sm_u[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
            mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, off));
        }
        if (lane == 0) {
            const float sc_g = fmaxf(mg * HAD_SCALE, 1e-12f) / 448.0f;
            const float sc_u = fmaxf(mu * HAD_SCALE, 1e-12f) / 448.0f;
            sm_g[0] = HAD_SCALE / sc_g;
            sm_u[0] = HAD_SCALE / sc_u;
            xgu_sc[(size_t)dst_idx * 2 + 0] = sc_g;
            xgu_sc[(size_t)dst_idx * 2 + 1] = sc_u;
        }
    }
    __syncthreads();
    const float inv_g = sm_g[0], inv_u = sm_u[0];
    const size_t base = (size_t)dst_idx * 2 * K;
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int col = (warp + bi * 8) * 128 + 4 * lane;
        st_global_cs_u1(xgu8 + base + col, pack_k16_perm_e4m3_ex(bg[bi], inv_g, lane));
        st_global_cs_u1(xgu8 + base + K + col, pack_k16_perm_e4m3_ex(bu[bi], inv_u, lane));
    }
}

extern "C" __global__ void __launch_bounds__(256, 4) tf_exl3_prompt_rot_in_interleaved_fp8_1r(
        const __nv_bfloat16* __restrict__ x, int x_stride,
        const int* __restrict__ pick, int pick_stride,
        const int* __restrict__ out_pos,
        const half* __restrict__ suh0, const half* __restrict__ suh1,
        uint8_t* __restrict__ xgu8, float* __restrict__ xgu_sc,
        int K, int top_k, int experts) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float sm_g[2][8], sm_u[2][8];
    float xr_f[4][4];
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
        const int col = (warp + bi * 8) * 128 + 4 * lane;
        const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr2.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xr2.y));
        xr_f[bi][0] = f0.x; xr_f[bi][1] = f0.y; xr_f[bi][2] = f1.x; xr_f[bi][3] = f1.y;
    }
    int buf_i = 0;
    for (int slot = 0; slot < top_k; ++slot) {
        const int p_src = row * pick_stride + slot;
        const int e = pick[p_src];
        if (e < 0 || e >= experts) continue;
        rot_in_fp8_k4096_slot(xr_f, e, out_pos[p_src], suh0, suh1, xgu8, xgu_sc, K, warp, lane, sm_g[buf_i], sm_u[buf_i]);
        buf_i ^= 1;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_rot_in_interleaved_fp8(
        const __nv_bfloat16* __restrict__ x, int x_stride,
        const int* __restrict__ pick, int pick_stride,
        const int* __restrict__ out_pos,
        const half* __restrict__ suh0, const half* __restrict__ suh1,
        uint8_t* __restrict__ xgu8, float* __restrict__ xgu_sc,
        int K, int top_k, int experts) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int slot = blockIdx.x, row = blockIdx.y;
    if (slot >= top_k) return;
    const int p_src = row * pick_stride + slot;
    const int e = pick[p_src];
    if (e < 0 || e >= experts) return;
    const int dst_idx = out_pos[p_src];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblks = K >> 7;
    __shared__ float sm_g[8], sm_u[8];
    if (nblks == 32) {
        float xr_f[4][4];
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int col = (warp + bi * 8) * 128 + 4 * lane;
            const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
#pragma unroll
            for (int j = 0; j < 4; ++j) xr_f[bi][j] = __bfloat162float(xr[j]);
        }
        rot_in_fp8_k4096_slot(xr_f, e, dst_idx, suh0, suh1, xgu8, xgu_sc, K, warp, lane, sm_g, sm_u);
        return;
    }
    // Generic K <= 8192 fallback (<= 8 blocks/warp, compile-time unrolled so bg/bu stay in registers with 0 stack frame)
    float bg[8][4], bu[8][4];
    float amax_g = 0.0f, amax_u = 0.0f;
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        const int blk = warp + bi * 8;
        if (blk < nblks) {
            const int col = blk * 128 + 4 * lane;
            const uint2 xr2 = *reinterpret_cast<const uint2*>(x + (size_t)row * x_stride + col);
            const uint2 s0_2 = *reinterpret_cast<const uint2*>(suh0 + (size_t)e * K + col);
            const uint2 s1_2 = *reinterpret_cast<const uint2*>(suh1 + (size_t)e * K + col);
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(&xr2);
            const half* hs0 = reinterpret_cast<const half*>(&s0_2);
            const half* hs1 = reinterpret_cast<const half*>(&s1_2);
            float vg[4], vu[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float xv = __bfloat162float(xr[j]);
                vg[j] = xv * __half2float(hs0[j]);
                vu[j] = xv * __half2float(hs1[j]);
            }
            fwht128(vg, lane);
            fwht128(vu, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                vg[j] *= HAD_SCALE;
                vu[j] *= HAD_SCALE;
                bg[bi][j] = vg[j];
                bu[bi][j] = vu[j];
                amax_g = fmaxf(amax_g, fabsf(vg[j]));
                amax_u = fmaxf(amax_u, fabsf(vu[j]));
            }
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        amax_g = fmaxf(amax_g, __shfl_xor_sync(0xffffffffu, amax_g, off));
        amax_u = fmaxf(amax_u, __shfl_xor_sync(0xffffffffu, amax_u, off));
    }
    if (lane == 0) { sm_g[warp] = amax_g; sm_u[warp] = amax_u; }
    __syncthreads();
    if (warp == 0) {
        float mg = (lane < 8) ? sm_g[lane] : 0.0f;
        float mu = (lane < 8) ? sm_u[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            mg = fmaxf(mg, __shfl_xor_sync(0xffffffffu, mg, off));
            mu = fmaxf(mu, __shfl_xor_sync(0xffffffffu, mu, off));
        }
        if (lane == 0) {
            const float sc_g = fmaxf(mg, 1e-12f) / 448.0f;
            const float sc_u = fmaxf(mu, 1e-12f) / 448.0f;
            sm_g[0] = 1.0f / sc_g;
            sm_u[0] = 1.0f / sc_u;
            xgu_sc[(size_t)dst_idx * 2 + 0] = sc_g;
            xgu_sc[(size_t)dst_idx * 2 + 1] = sc_u;
        }
    }
    __syncthreads();
    const float inv_g = sm_g[0], inv_u = sm_u[0];
    const size_t base = (size_t)dst_idx * 2 * K;
#pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        const int blk = warp + bi * 8;
        if (blk < nblks) {
            const int col = blk * 128 + 4 * lane;
            st_global_cs_u1(xgu8 + base + col, pack_k16_perm_e4m3_ex(bg[bi], inv_g, lane));
            st_global_cs_u1(xgu8 + base + K + col, pack_k16_perm_e4m3_ex(bu[bi], inv_u, lane));
        }
    }
}

__device__ __forceinline__ uint32_t decode4_e4m3_mul1(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    uint32_t h01 = decode2<CB_MUL1>(s0, s1);
    uint32_t h23 = decode2<CB_MUL1>(s2, s3);
#if __CUDA_ARCH__ >= 890
    uint16_t f01, f23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f01) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(f23) : "r"(h23));
    return (uint32_t)f01 | ((uint32_t)f23 << 16);
#else
    (void)h01; (void)h23;
    return 0u;
#endif
}

__device__ __forceinline__ void dec_k5_e4m3_half(const uint32_t* tile, int lword, int w1_idx, int loff, uint32_t& out0, uint32_t& out1) {
    const uint32_t a0 = tile[lword], a1 = tile[w1_idx];
    const uint32_t hi = __funnelshift_l(a1, a0, loff);
    const uint32_t mid = a1 << loff;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, 0u, stream_end<5>(j) - stream_end<5>(0));
    out0 = decode4_e4m3_mul1(s[0], s[1], s[2], s[3]);
    out1 = decode4_e4m3_mul1(s[4], s[5], s[6], s[7]);
}

__device__ __forceinline__ void dec_k8_e4m3_half(const uint32_t* tile, int lword, int w1_idx, int w2_idx, int loff, uint32_t& out0, uint32_t& out1) {
    const uint32_t a0 = tile[lword], a1 = tile[w1_idx], a2 = tile[w2_idx];
    const uint32_t hi = __funnelshift_l(a1, a0, loff);
    const uint32_t mid = __funnelshift_l(a2, a1, loff);
    const uint32_t lo = a2 << loff;
    uint32_t s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, lo, stream_end<8>(j) - stream_end<8>(0));
    out0 = decode4_e4m3_mul1(s[0], s[1], s[2], s[3]);
    out1 = decode4_e4m3_mul1(s[4], s[5], s[6], s[7]);
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

template <int NB_>
__device__ __forceinline__ void gu_k5_mul1_nsx_fp8_loop(
        uint8_t* stage, const uint8_t* const (&x_src)[2], const uint32_t (&x_dst)[2],
        const bool (&x_valid)[2], const bool (&x_live)[2],
        const uint32_t* const (&w_src)[2], const uint32_t (&w_dst)[2], const bool (&w_live)[2],
        size_t w_chunk_stride, int chunks, int warp, int mat, int lword, int w1_idx, int loff,
        const uint32_t (&ld_off0)[4], const uint32_t (&ld_off1)[4],
        float (&acc)[TMT][TNB][4], bool full_x) {
    constexpr int TBK_ = 64, TKT_ = 4, ST_ = 3, TW = tile_words<5>(), XR = 2 * TPM;
    constexpr int X_BYTES = XR * TBK_;
    constexpr int W_BYTES = 16 * TKT_ * TW * 4;
    constexpr int STAGE_B = X_BYTES + W_BYTES;
    auto dec_w32 = [&](const uint32_t* ws_base, int kq, int col_tile, uint32_t (&ai)[4]) {
        dec_k5_e4m3_half(ws_base + ((size_t)(2 * kq + 0) * 16 + col_tile) * TW, lword, w1_idx, loff, ai[0], ai[1]);
        dec_k5_e4m3_half(ws_base + ((size_t)(2 * kq + 1) * 16 + col_tile) * TW, lword, w1_idx, loff, ai[2], ai[3]);
    };
    auto load = [&](int chunk, int st) {
        uint8_t* dst = stage + (size_t)st * STAGE_B;
        const int k0 = chunk * TBK_;
        if constexpr (NB_ == 4) {
            if (full_x) {
                cp_async16_l2(dst + x_dst[0], x_src[0] + k0);
                cp_async16_l2(dst + x_dst[1], x_src[1] + k0);
            } else {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if (x_live[u]) {
                        if (x_valid[u]) cp_async16_l2(dst + x_dst[u], x_src[u] + k0);
                        else cp_async16(dst + x_dst[u], x_src[u] + k0, false);
                    }
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (x_live[u]) {
                    if (x_valid[u]) cp_async16_l2(dst + x_dst[u], x_src[u] + k0);
                    else cp_async16(dst + x_dst[u], x_src[u] + k0, false);
                }
            }
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + X_BYTES);
        const size_t w_off = (size_t)chunk * w_chunk_stride;
        cp_async16_l2(wdst + w_dst[0], w_src[0] + w_off);
        if (w_live[1]) cp_async16_l2(wdst + w_dst[1], w_src[1] + w_off);
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c, c);
        cp_commit();
    }
    int st = 0, st_n = ST_ - 1;
    const int c0 = mat * 8 + (warp & 3) * 2;
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        cp_wait<ST_ - 2>();
        __syncthreads();
        if (c + ST_ - 1 < chunks) load(c + ST_ - 1, st_n);
        cp_commit();
        const uint8_t* base = stage + (size_t)st * STAGE_B;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + X_BYTES);
        const uint8_t* xm = base + (size_t)mat * TPM * TBK_;
        uint32_t ai0[4], ai1[4], rx[NB_][4];
        dec_w32(ws, 0, c0, ai0);
        constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xm + ld_off0[jb]);
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 0, c0 + 1, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 1, c0, ai0);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xm + ld_off1[jb]);
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 1, c0 + 1, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
        if (++st == ST_) st = 0;
        if (++st_n == ST_) st_n = 0;
    }
}

// Native sm_121 FP8 Tensor Core (QMMA.16832) 2.5-bit mul1 non-shared-X gate/up:
// TBK=64, ST=3, 39,936 B SMEM, 0 spills, 2 CTAs/SM, 4-way NB_ tail specialization.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k5_mul1_nsx_fp8(
        const uint8_t* __restrict__ Xgu8, const float* __restrict__ Xgu_sc,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, float limit, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];

    constexpr int TBK_ = 64, TKT_ = 4, ST_ = 3, TW = tile_words<5>(), PIECES = TW / 4, XR = 2 * TPM;
    constexpr int STAGE_B = XR * TBK_ + 16 * TKT_ * TW * 4; // 13,312 B/stage -> 3 stages = 39,936 B
    constexpr int EP_BYTES = 2 * TPH * GU_ES * 4;           // 33,792 B
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * STAGE_B) > EP_BYTES ? (ST_ * STAGE_B) : EP_BYTES];
    __shared__ int rows_sh[TPM];
    if (!contig_xd && threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mat = warp >> 2;
    const int NTILES = N >> 4, chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    const int nblocks = (cnt + 15) >> 4;
    const bool full = (cnt == TPM);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint8_t* x_src[2];
    uint32_t x_dst[2];
    bool x_valid[2], x_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx >> 8, rem = idx & 255, i = rem >> 2, j = rem & 3;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (i < cnt) ? (first + i) : -1;
            x_valid[u] = r >= 0;
            x_src[u] = Xgu8 + ((size_t)(r < 0 ? 0 : r) * 2 + m) * K + j * 16;
            x_dst[u] = (uint32_t)(((size_t)m * TPM + i) * TBK_ + (j ^ ((i >> 1) & 3)) * 16);
        } else {
            x_valid[u] = false; x_src[u] = Xgu8; x_dst[u] = 0;
        }
    }
    constexpr int W_TOTAL = 16 * TKT_ * PIECES;
    const uint32_t* w_src[2];
    uint32_t w_dst[2];
    bool w_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            const int kk = idx / (16 * PIECES), rem = idx % (16 * PIECES);
            const int q = rem / PIECES, part = rem % PIECES;
            const int wm = q >> 3, nt = cb * 8 + (q & 7);
            w_src[u] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
            w_dst[u] = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
        } else {
            w_src[u] = T0; w_dst[u] = 0;
        }
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<5>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? 0 : (lword + 1);
    uint32_t ld_off0[4], ld_off1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        const int ch1 = 2 + ch0;
        ld_off0[jb] = (uint32_t)((size_t)row * TBK_ + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld_off1[jb] = (uint32_t)((size_t)row * TBK_ + (ch1 ^ ((row >> 1) & 3)) * 16);
    }
    if (full) {
        gu_k5_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, true);
    } else if (nblocks == 1) {
        gu_k5_mul1_nsx_fp8_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 2) {
        gu_k5_mul1_nsx_fp8_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 3) {
        gu_k5_mul1_nsx_fp8_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else {
        gu_k5_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
        fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int slot_pos = first + hf * TPH + i;
            const int idx_out = contig_xd ? slot_pos : rows_sh[hf * TPH + i];
            const float sc_g = Xgu_sc[(size_t)slot_pos * 2 + 0];
            const float sc_u = Xgu_sc[(size_t)slot_pos * 2 + 1];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * fsg[j] * sc_g);
                float uu = bf16r(uv[j] * fsu[j] * sc_u);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            half* o = xd + (size_t)idx_out * N + n;
            uint2 packed;
            __half2* h2 = reinterpret_cast<__half2*>(&packed);
            h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
            h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
            *reinterpret_cast<uint2*>(o) = packed;
        }
    }
}

// Same as tf_exl3_prompt_gu_k5_mul1_nsx_fp8, emitting k16-permuted FP8 E4M3 Xd8 + per-128-block Xd_sc directly
// into existing xd scratch (0 B extra VRAM) for sm_121 QMMA.16832 down_k5_m1_atomic_mul1_fp8.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k5_mul1_nsx_fp8_xd8(
        const uint8_t* __restrict__ Xgu8, const float* __restrict__ Xgu_sc,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        uint8_t* __restrict__ xd8, float* __restrict__ xd_sc, int K, int N, float limit, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];

    constexpr int TBK_ = 64, TKT_ = 4, ST_ = 3, TW = tile_words<5>(), PIECES = TW / 4, XR = 2 * TPM;
    constexpr int STAGE_B = XR * TBK_ + 16 * TKT_ * TW * 4;
    constexpr int EP_BYTES = 2 * TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * STAGE_B) > EP_BYTES ? (ST_ * STAGE_B) : EP_BYTES];
    __shared__ int rows_sh[TPM];
    if (!contig_xd && threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mat = warp >> 2;
    const int NTILES = N >> 4, chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    const int nblocks = (cnt + 15) >> 4;
    const bool full = (cnt == TPM);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint8_t* x_src[2];
    uint32_t x_dst[2];
    bool x_valid[2], x_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx >> 8, rem = idx & 255, i = rem >> 2, j = rem & 3;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (i < cnt) ? (first + i) : -1;
            x_valid[u] = r >= 0;
            x_src[u] = Xgu8 + ((size_t)(r < 0 ? 0 : r) * 2 + m) * K + j * 16;
            x_dst[u] = (uint32_t)(((size_t)m * TPM + i) * TBK_ + (j ^ ((i >> 1) & 3)) * 16);
        } else {
            x_valid[u] = false; x_src[u] = Xgu8; x_dst[u] = 0;
        }
    }
    constexpr int W_TOTAL = 16 * TKT_ * PIECES;
    const uint32_t* w_src[2];
    uint32_t w_dst[2];
    bool w_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            const int kk = idx / (16 * PIECES), rem = idx % (16 * PIECES);
            const int q = rem / PIECES, part = rem % PIECES;
            const int wm = q >> 3, nt = cb * 8 + (q & 7);
            w_src[u] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
            w_dst[u] = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
        } else {
            w_src[u] = T0; w_dst[u] = 0;
        }
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<5>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? 0 : (lword + 1);
    uint32_t ld_off0[4], ld_off1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        const int ch1 = 2 + ch0;
        ld_off0[jb] = (uint32_t)((size_t)row * TBK_ + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld_off1[jb] = (uint32_t)((size_t)row * TBK_ + (ch1 ^ ((row >> 1) & 3)) * 16);
    }
    if (full) {
        gu_k5_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, true);
    } else if (nblocks == 1) {
        gu_k5_mul1_nsx_fp8_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 2) {
        gu_k5_mul1_nsx_fp8_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 3) {
        gu_k5_mul1_nsx_fp8_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else {
        gu_k5_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const int nblks = N >> 7;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
        fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int slot_pos = first + hf * TPH + i;
            const int idx_out = contig_xd ? slot_pos : rows_sh[hf * TPH + i];
            const float sc_g = Xgu_sc[(size_t)slot_pos * 2 + 0];
            const float sc_u = Xgu_sc[(size_t)slot_pos * 2 + 1];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * fsg[j] * sc_g);
                float uu = bf16r(uv[j] * fsu[j] * sc_u);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= HAD_SCALE;
                amax = fmaxf(amax, fabsf(v[j]));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = fmaxf(amax, 1e-12f) / 448.0f;
            const float inv_sc = 1.0f / sc;
            st_global_cs_u1(xd8 + (size_t)idx_out * N + n, pack_k16_perm_e4m3_ex(v, inv_sc, lane));
            if (lane == 0) xd_sc[(size_t)idx_out * nblks + cb] = sc;
        }
    }
}

// Native sm_121 FP8 Tensor Core (QMMA.16832) 2.5-bit mul1 down_k5_m1_atomic (128 cols/CTA, 128-K fused scale, ST=4, 0 spills).
template <int NB_>
__device__ __forceinline__ void down_k5_m1_fp8_128k_loop(
        uint8_t* stage, const uint8_t* x_src, uint32_t x_dst, bool x_valid, bool x_live,
        const uint32_t* w_src, uint32_t w_dst, bool w_live,
        const float* xd_sc_row, bool sc_valid,
        size_t w_chunk_stride, int chunks, int warp, int lane, int lword, int w1_k5, int loff,
        const uint32_t (&ld0)[4], const uint32_t (&ld1)[4],
        float (&acc)[TNB][4], bool full_x) {
    constexpr int TKT_ = 4, ST_ = 4, TW = tile_words<5>();
    constexpr int X_B = TPM * 64;             // 4,096 B
    constexpr int W_B = 8 * TKT_ * TW * 4;    // 2,560 B
    constexpr int STAGE_B = X_B + W_B;        // 6,656 B -> 4 stages = 26,624 B + 4*256 B sc_ring = 27,648 B
    float* sc_ring = reinterpret_cast<float*>(stage + (size_t)ST_ * STAGE_B);
    const int t = lane & 3;
    auto dec_w32 = [&](const uint32_t* ws_base, int kq, uint32_t (&ai)[4]) {
        dec_k5_e4m3_half(ws_base + ((size_t)(2 * kq + 0) * 8 + warp) * TW, lword, w1_k5, loff, ai[0], ai[1]);
        dec_k5_e4m3_half(ws_base + ((size_t)(2 * kq + 1) * 8 + warp) * TW, lword, w1_k5, loff, ai[2], ai[3]);
    };
    auto load = [&](int chunk, int st) {
        uint8_t* dst = stage + (size_t)st * STAGE_B;
        const int k0 = chunk * 64;
        if constexpr (NB_ == 4) {
            if (full_x) cp_async16_l2(dst + x_dst, x_src + k0);
            else if (x_live) {
                if (x_valid) cp_async16_l2(dst + x_dst, x_src + k0);
                else cp_async16(dst + x_dst, x_src + k0, false);
            }
        } else {
            if (x_live) {
                if (x_valid) cp_async16_l2(dst + x_dst, x_src + k0);
                else cp_async16(dst + x_dst, x_src + k0, false);
            }
        }
        if (w_live) {
            uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + X_B);
            cp_async16_l2(wdst + w_dst, w_src + (size_t)chunk * w_chunk_stride);
        }
        if ((chunk & 1) == 0 && threadIdx.x < TPM) {
            sc_ring[((chunk >> 1) & 3) * TPM + threadIdx.x] = sc_valid ? xd_sc_row[chunk >> 1] : 0.0f;
        }
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c, c);
        cp_commit();
    }
    int st = 0, st_n = ST_ - 1;
#pragma unroll 1
    for (int c = 0; c < chunks; c += 2) {
        float sub[2 * NB_][4];
#pragma unroll
        for (int j = 0; j < 2 * NB_; ++j) {
            sub[j][0] = 0.f; sub[j][1] = 0.f; sub[j][2] = 0.f; sub[j][3] = 0.f;
        }
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
            const int cc = c + p2;
            cp_wait<ST_ - 2>();
            __syncthreads();
            if (cc + ST_ - 1 < chunks) load(cc + ST_ - 1, st_n);
            cp_commit();
            const uint8_t* base = stage + (size_t)st * STAGE_B;
            const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + X_B);
            uint32_t rx[NB_][4], ai0[4], ai1[4];
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], base + ld0[jb]);
            dec_w32(ws, 0, ai0);
            constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
            for (int jb = 0; jb < MID; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai0, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
            dec_w32(ws, 1, ai1);
#pragma unroll
            for (int jb = MID; jb < NB_; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai0, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], base + ld1[jb]);
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai1, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
            }
            if (p2 == 1) {
                const float* sc_sh0 = sc_ring + ((c >> 1) & 3) * TPM;
#pragma unroll
                for (int j = 0; j < 2 * NB_; ++j) {
                    const float s0 = sc_sh0[j * 8 + 2 * t];
                    const float s1 = sc_sh0[j * 8 + 2 * t + 1];
                    acc[j][0] = __fmaf_rn(sub[j][0], s0, acc[j][0]);
                    acc[j][1] = __fmaf_rn(sub[j][1], s1, acc[j][1]);
                    acc[j][2] = __fmaf_rn(sub[j][2], s0, acc[j][2]);
                    acc[j][3] = __fmaf_rn(sub[j][3], s1, acc[j][3]);
                }
            }
            if (++st == ST_) st = 0;
            if (++st_n == ST_) st_n = 0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k5_m1_atomic_mul1_fp8(
        const uint8_t* __restrict__ Xd8, const float* __restrict__ Xd_sc,
        const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int TKT_ = 4, ST_ = 4, TW = tile_words<5>(), PIECES = TW / 4;
    constexpr int STAGE_B = TPM * 64 + 8 * TKT_ * TW * 4 + TPM * 4;
    constexpr int EP_B = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * STAGE_B) > EP_B ? (ST_ * STAGE_B) : EP_B];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NTILES = D >> 4, chunks = K >> 6, nblks = K >> 7;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);
    const int nblocks = (cnt + 15) >> 4;
    const int contig_first = contig_xd ? first : -1;

    float acc[TNB][4];
#pragma unroll
    for (int j = 0; j < TNB; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;

    const int xi = threadIdx.x >> 2, xj = threadIdx.x & 3;
    const bool x_live = (xi < nblocks * 16);
    const int xr = x_live ? ((contig_first >= 0) ? (xi < cnt ? contig_first + xi : -1) : rows_sh[xi]) : -1;
    const bool x_valid = xr >= 0;
    const uint8_t* x_src = Xd8 + (size_t)(x_valid ? xr : 0) * K + xj * 16;
    const uint32_t x_dst = (uint32_t)(xi * 64 + (xj ^ ((xi >> 1) & 3)) * 16);

    const int sc_r = (threadIdx.x < TPM) ? ((contig_first >= 0) ? ((int)threadIdx.x < cnt ? contig_first + (int)threadIdx.x : -1) : rows_sh[threadIdx.x]) : -1;
    const bool sc_valid = sc_r >= 0;
    const float* xd_sc_row = Xd_sc + (size_t)(sc_valid ? sc_r : 0) * nblks;

    constexpr int W_TOTAL = 8 * TKT_ * PIECES;
    const bool w_live = threadIdx.x < W_TOTAL;
    const uint32_t* w_src = T0;
    uint32_t w_dst = 0;
    if (w_live) {
        const int kk = threadIdx.x / (8 * PIECES), rem = threadIdx.x % (8 * PIECES);
        const int q = rem / PIECES, part = rem % PIECES;
        const int nt = cb * 8 + q;
        w_src = T0 + ((size_t)kk * NTILES + nt) * TW + part * 4;
        w_dst = (uint32_t)((kk * 8 + q) * TW + part * 4);
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<5>(lane, lword, loff);
    const int w1_k5 = (lword + 1 >= TW) ? 0 : (lword + 1);
    uint32_t ld0[4], ld1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        ld0[jb] = (uint32_t)((size_t)row * 64 + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld1[jb] = (uint32_t)((size_t)row * 64 + ((2 + ch0) ^ ((row >> 1) & 3)) * 16);
    }

    if (cnt == TPM) {
        down_k5_m1_fp8_128k_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, ld0, ld1, acc, true);
    } else if (nblocks == 1) {
        down_k5_m1_fp8_128k_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, ld0, ld1, acc, false);
    } else if (nblocks == 2) {
        down_k5_m1_fp8_128k_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, ld0, ld1, acc, false);
    } else if (nblocks == 3) {
        down_k5_m1_fp8_128k_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, ld0, ld1, acc, false);
    } else {
        down_k5_m1_fp8_128k_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, ld0, ld1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();

    float* Ed0 = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n0 = cb * 128 + 4 * lane;
    const uint2 sv0_2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n0);
    const half* sv0 = reinterpret_cast<const half*>(&sv0_2);
    const float fsv0[4] = {__half2float(sv0[0]), __half2float(sv0[1]), __half2float(sv0[2]), __half2float(sv0[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed0[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed0[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed0[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed0[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float sc = wts[p] * HAD_SCALE * 65536.0f;
            const float4 e0 = *reinterpret_cast<const float4*>(Ed0 + (size_t)i * GU_ES + 4 * lane);
            float v0[4] = {e0.x, e0.y, e0.z, e0.w};
            fwht128(v0, lane);
            int* dst0 = sy_i32 + (size_t)r * D + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv0 = fminf(fmaxf(v0[j] * fsv0[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst0 + j, __float2int_rn(qv0));
            }
        }
    }
}

// Native sm_121 FP8 Tensor Core (QMMA.16832) 4-bit (K2=8) mul1 non-shared-X gate/up:
// TBK=64, ST=3, 49,152 B dynamic SMEM (2 CTAs/SM), W_TOTAL=512 (exact 2 loads/thread), 4-way NB_ tail specialization.
template <int NB_>
__device__ __forceinline__ void gu_k8_mul1_nsx_fp8_loop(
        uint8_t* stage, const uint8_t* const (&x_src)[2], const uint32_t (&x_dst)[2],
        const bool (&x_valid)[2], const bool (&x_live)[2],
        const uint32_t* const (&w_src)[2], const uint32_t (&w_dst)[2],
        size_t w_chunk_stride, int chunks, int warp, int mat, int lword, int w1_idx, int w2_idx, int loff,
        const uint32_t (&ld_off0)[4], const uint32_t (&ld_off1)[4],
        float (&acc)[TMT][TNB][4], bool full_x) {
    constexpr int TBK_ = 64, TKT_ = 4, ST_ = 3, TW = tile_words<8>(), XR = 2 * TPM;
    constexpr int X_BYTES = XR * TBK_;
    constexpr int W_BYTES = 16 * TKT_ * TW * 4;
    constexpr int STAGE_B = X_BYTES + W_BYTES;
    auto dec_w32 = [&](const uint32_t* ws_base, int kq, int col_tile, uint32_t (&ai)[4]) {
        dec_k8_e4m3_half(ws_base + ((size_t)(2 * kq + 0) * 16 + col_tile) * TW, lword, w1_idx, w2_idx, loff, ai[0], ai[1]);
        dec_k8_e4m3_half(ws_base + ((size_t)(2 * kq + 1) * 16 + col_tile) * TW, lword, w1_idx, w2_idx, loff, ai[2], ai[3]);
    };
    auto load = [&](int chunk, int st) {
        uint8_t* dst = stage + (size_t)st * STAGE_B;
        const int k0 = chunk * TBK_;
        if constexpr (NB_ == 4) {
            if (full_x) {
                cp_async16_l2(dst + x_dst[0], x_src[0] + k0);
                cp_async16_l2(dst + x_dst[1], x_src[1] + k0);
            } else {
#pragma unroll
                for (int u = 0; u < 2; ++u) {
                    if (x_live[u]) {
                        if (x_valid[u]) cp_async16_l2(dst + x_dst[u], x_src[u] + k0);
                        else cp_async16(dst + x_dst[u], x_src[u] + k0, false);
                    }
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (x_live[u]) {
                    if (x_valid[u]) cp_async16_l2(dst + x_dst[u], x_src[u] + k0);
                    else cp_async16(dst + x_dst[u], x_src[u] + k0, false);
                }
            }
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + X_BYTES);
        const size_t w_off = (size_t)chunk * w_chunk_stride;
        cp_async16_l2(wdst + w_dst[0], w_src[0] + w_off);
        cp_async16_l2(wdst + w_dst[1], w_src[1] + w_off);
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c, c);
        cp_commit();
    }
    int st = 0, st_n = ST_ - 1;
    const int c0 = mat * 8 + (warp & 3) * 2;
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        cp_wait<ST_ - 2>();
        __syncthreads();
        if (c + ST_ - 1 < chunks) load(c + ST_ - 1, st_n);
        cp_commit();
        const uint8_t* base = stage + (size_t)st * STAGE_B;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + X_BYTES);
        const uint8_t* xm = base + (size_t)mat * TPM * TBK_;
        uint32_t ai0[4], ai1[4], rx[NB_][4];
        dec_w32(ws, 0, c0, ai0);
        constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xm + ld_off0[jb]);
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 0, c0 + 1, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 1, c0, ai0);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xm + ld_off1[jb]);
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_w32(ws, 1, c0 + 1, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            mma16832_e4m3(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) {
            mma16832_e4m3(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            mma16832_e4m3(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
        if (++st == ST_) st = 0;
        if (++st_n == ST_) st_n = 0;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k8_mul1_nsx_fp8(
        const uint8_t* __restrict__ Xgu8, const float* __restrict__ Xgu_sc,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, float limit, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];

    constexpr int TBK_ = 64, TKT_ = 4, TW = tile_words<8>(), PIECES = TW / 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    if (!contig_xd && threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mat = warp >> 2;
    const int NTILES = N >> 4, chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    const int nblocks = (cnt + 15) >> 4;
    const bool full = (cnt == TPM);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint8_t* x_src[2];
    uint32_t x_dst[2];
    bool x_valid[2], x_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx >> 8, rem = idx & 255, i = rem >> 2, j = rem & 3;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (i < cnt) ? (first + i) : -1;
            x_valid[u] = r >= 0;
            x_src[u] = Xgu8 + ((size_t)(r < 0 ? 0 : r) * 2 + m) * K + j * 16;
            x_dst[u] = (uint32_t)(((size_t)m * TPM + i) * TBK_ + (j ^ ((i >> 1) & 3)) * 16);
        } else {
            x_valid[u] = false; x_src[u] = Xgu8; x_dst[u] = 0;
        }
    }
    const uint32_t* w_src[2];
    uint32_t w_dst[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int kk = idx / (16 * PIECES), rem = idx % (16 * PIECES);
        const int q = rem / PIECES, part = rem % PIECES;
        const int wm = q >> 3, nt = cb * 8 + (q & 7);
        w_src[u] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
        w_dst[u] = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<8>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    uint32_t ld_off0[4], ld_off1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        const int ch1 = 2 + ch0;
        ld_off0[jb] = (uint32_t)((size_t)row * TBK_ + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld_off1[jb] = (uint32_t)((size_t)row * TBK_ + (ch1 ^ ((row >> 1) & 3)) * 16);
    }
    if (full) {
        gu_k8_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, true);
    } else if (nblocks == 1) {
        gu_k8_mul1_nsx_fp8_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 2) {
        gu_k8_mul1_nsx_fp8_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 3) {
        gu_k8_mul1_nsx_fp8_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else {
        gu_k8_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
        fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int slot_pos = first + hf * TPH + i;
            const int idx_out = contig_xd ? slot_pos : rows_sh[hf * TPH + i];
            const float sc_g = Xgu_sc[(size_t)slot_pos * 2 + 0];
            const float sc_u = Xgu_sc[(size_t)slot_pos * 2 + 1];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * fsg[j] * sc_g);
                float uu = bf16r(uv[j] * fsu[j] * sc_u);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            half* o = xd + (size_t)idx_out * N + n;
            uint2 packed;
            __half2* h2 = reinterpret_cast<__half2*>(&packed);
            h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
            h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
            *reinterpret_cast<uint2*>(o) = packed;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k8_mul1_nsx_fp8_xd8(
        const uint8_t* __restrict__ Xgu8, const float* __restrict__ Xgu_sc,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        uint8_t* __restrict__ xd8, float* __restrict__ xd_sc, int K, int N, float limit, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];

    constexpr int TBK_ = 64, TKT_ = 4, TW = tile_words<8>(), PIECES = TW / 4;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    if (!contig_xd && threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mat = warp >> 2;
    const int NTILES = N >> 4, chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    const int nblocks = (cnt + 15) >> 4;
    const bool full = (cnt == TPM);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    const uint8_t* x_src[2];
    uint32_t x_dst[2];
    bool x_valid[2], x_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx >> 8, rem = idx & 255, i = rem >> 2, j = rem & 3;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (i < cnt) ? (first + i) : -1;
            x_valid[u] = r >= 0;
            x_src[u] = Xgu8 + ((size_t)(r < 0 ? 0 : r) * 2 + m) * K + j * 16;
            x_dst[u] = (uint32_t)(((size_t)m * TPM + i) * TBK_ + (j ^ ((i >> 1) & 3)) * 16);
        } else {
            x_valid[u] = false; x_src[u] = Xgu8; x_dst[u] = 0;
        }
    }
    const uint32_t* w_src[2];
    uint32_t w_dst[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int kk = idx / (16 * PIECES), rem = idx % (16 * PIECES);
        const int q = rem / PIECES, part = rem % PIECES;
        const int wm = q >> 3, nt = cb * 8 + (q & 7);
        w_src[u] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
        w_dst[u] = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<8>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_idx = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    uint32_t ld_off0[4], ld_off1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        const int ch1 = 2 + ch0;
        ld_off0[jb] = (uint32_t)((size_t)row * TBK_ + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld_off1[jb] = (uint32_t)((size_t)row * TBK_ + (ch1 ^ ((row >> 1) & 3)) * 16);
    }
    if (full) {
        gu_k8_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, true);
    } else if (nblocks == 1) {
        gu_k8_mul1_nsx_fp8_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 2) {
        gu_k8_mul1_nsx_fp8_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 3) {
        gu_k8_mul1_nsx_fp8_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    } else {
        gu_k8_mul1_nsx_fp8_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, w2_idx, loff, ld_off0, ld_off1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const int nblks = N >> 7;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
        fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int slot_pos = first + hf * TPH + i;
            const int idx_out = contig_xd ? slot_pos : rows_sh[hf * TPH + i];
            const float sc_g = Xgu_sc[(size_t)slot_pos * 2 + 0];
            const float sc_u = Xgu_sc[(size_t)slot_pos * 2 + 1];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * fsg[j] * sc_g);
                float uu = bf16r(uv[j] * fsu[j] * sc_u);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= HAD_SCALE;
                amax = fmaxf(amax, fabsf(v[j]));
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float sc = fmaxf(amax, 1e-12f) / 448.0f;
            const float inv_sc = 1.0f / sc;
            st_global_cs_u1(xd8 + (size_t)idx_out * N + n, pack_k16_perm_e4m3_ex(v, inv_sc, lane));
            if (lane == 0) xd_sc[(size_t)idx_out * nblks + cb] = sc;
        }
    }
}

// Native sm_121 FP8 Tensor Core (QMMA.16832) 4-bit (K2=8) mul1 down_k8_m1_atomic:
// 128 cols/CTA, 128-K fused scale, ST=4, 33,792 B static SMEM (2 CTAs/SM), W_TOTAL=256 (exact 1 load/thread).
template <int NB_>
__device__ __forceinline__ void down_k8_m1_fp8_128k_loop(
        uint8_t* stage, const uint8_t* x_src, uint32_t x_dst, bool x_valid, bool x_live,
        const uint32_t* w_src, uint32_t w_dst,
        const float* xd_sc_row, bool sc_valid,
        size_t w_chunk_stride, int chunks, int warp, int lane, int lword, int w1_k8, int w2_k8, int loff,
        const uint32_t (&ld0)[4], const uint32_t (&ld1)[4],
        float (&acc)[TNB][4], bool full_x) {
    constexpr int TKT_ = 4, ST_ = 4, TW = tile_words<8>();
    constexpr int X_B = TPM * 64;             // 4,096 B
    constexpr int W_B = 8 * TKT_ * TW * 4;    // 4,096 B
    constexpr int STAGE_B = X_B + W_B;        // 8,192 B -> 4 stages = 32,768 B + 4*256 B sc_ring = 33,792 B
    float* sc_ring = reinterpret_cast<float*>(stage + (size_t)ST_ * STAGE_B);
    const int t = lane & 3;
    auto dec_w32 = [&](const uint32_t* ws_base, int kq, uint32_t (&ai)[4]) {
        dec_k8_e4m3_half(ws_base + ((size_t)(2 * kq + 0) * 8 + warp) * TW, lword, w1_k8, w2_k8, loff, ai[0], ai[1]);
        dec_k8_e4m3_half(ws_base + ((size_t)(2 * kq + 1) * 8 + warp) * TW, lword, w1_k8, w2_k8, loff, ai[2], ai[3]);
    };
    auto load = [&](int chunk, int st) {
        uint8_t* dst = stage + (size_t)st * STAGE_B;
        const int k0 = chunk * 64;
        if constexpr (NB_ == 4) {
            if (full_x) cp_async16_l2(dst + x_dst, x_src + k0);
            else if (x_live) {
                if (x_valid) cp_async16_l2(dst + x_dst, x_src + k0);
                else cp_async16(dst + x_dst, x_src + k0, false);
            }
        } else {
            if (x_live) {
                if (x_valid) cp_async16_l2(dst + x_dst, x_src + k0);
                else cp_async16(dst + x_dst, x_src + k0, false);
            }
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + X_B);
        cp_async16_l2(wdst + w_dst, w_src + (size_t)chunk * w_chunk_stride);
        if ((chunk & 1) == 0 && threadIdx.x < TPM) {
            sc_ring[((chunk >> 1) & 3) * TPM + threadIdx.x] = sc_valid ? xd_sc_row[chunk >> 1] : 0.0f;
        }
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c, c);
        cp_commit();
    }
    int st = 0, st_n = ST_ - 1;
#pragma unroll 1
    for (int c = 0; c < chunks; c += 2) {
        float sub[2 * NB_][4];
#pragma unroll
        for (int j = 0; j < 2 * NB_; ++j) {
            sub[j][0] = 0.f; sub[j][1] = 0.f; sub[j][2] = 0.f; sub[j][3] = 0.f;
        }
#pragma unroll
        for (int p2 = 0; p2 < 2; ++p2) {
            const int cc = c + p2;
            cp_wait<ST_ - 2>();
            __syncthreads();
            if (cc + ST_ - 1 < chunks) load(cc + ST_ - 1, st_n);
            cp_commit();
            const uint8_t* base = stage + (size_t)st * STAGE_B;
            const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + X_B);
            uint32_t rx[NB_][4], ai0[4], ai1[4];
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], base + ld0[jb]);
            dec_w32(ws, 0, ai0);
            constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
            for (int jb = 0; jb < MID; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai0, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
            dec_w32(ws, 1, ai1);
#pragma unroll
            for (int jb = MID; jb < NB_; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai0, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], base + ld1[jb]);
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) {
                mma16832_e4m3(sub[2 * jb], ai1, rx[jb][0], rx[jb][1]);
                mma16832_e4m3(sub[2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
            }
            if (p2 == 1) {
                const float* sc_sh0 = sc_ring + ((c >> 1) & 3) * TPM;
#pragma unroll
                for (int j = 0; j < 2 * NB_; ++j) {
                    const float s0 = sc_sh0[j * 8 + 2 * t];
                    const float s1 = sc_sh0[j * 8 + 2 * t + 1];
                    acc[j][0] = __fmaf_rn(sub[j][0], s0, acc[j][0]);
                    acc[j][1] = __fmaf_rn(sub[j][1], s1, acc[j][1]);
                    acc[j][2] = __fmaf_rn(sub[j][2], s0, acc[j][2]);
                    acc[j][3] = __fmaf_rn(sub[j][3], s1, acc[j][3]);
                }
            }
            if (++st == ST_) st = 0;
            if (++st_n == ST_) st_n = 0;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k8_m1_atomic_mul1_fp8(
        const uint8_t* __restrict__ Xd8, const float* __restrict__ Xd_sc,
        const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int TKT_ = 4, ST_ = 4, TW = tile_words<8>(), PIECES = TW / 4;
    constexpr int STAGE_B = TPM * 64 + 8 * TKT_ * TW * 4 + TPM * 4;
    constexpr int EP_B = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * STAGE_B) > EP_B ? (ST_ * STAGE_B) : EP_B];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NTILES = D >> 4, chunks = K >> 6, nblks = K >> 7;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);
    const int nblocks = (cnt + 15) >> 4;
    const int contig_first = contig_xd ? first : -1;

    float acc[TNB][4];
#pragma unroll
    for (int j = 0; j < TNB; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;

    const int xi = threadIdx.x >> 2, xj = threadIdx.x & 3;
    const bool x_live = (xi < nblocks * 16);
    const int xr = x_live ? ((contig_first >= 0) ? (xi < cnt ? contig_first + xi : -1) : rows_sh[xi]) : -1;
    const bool x_valid = xr >= 0;
    const uint8_t* x_src = Xd8 + (size_t)(x_valid ? xr : 0) * K + xj * 16;
    const uint32_t x_dst = (uint32_t)(xi * 64 + (xj ^ ((xi >> 1) & 3)) * 16);

    const int sc_r = (threadIdx.x < TPM) ? ((contig_first >= 0) ? ((int)threadIdx.x < cnt ? contig_first + (int)threadIdx.x : -1) : rows_sh[threadIdx.x]) : -1;
    const bool sc_valid = sc_r >= 0;
    const float* xd_sc_row = Xd_sc + (size_t)(sc_valid ? sc_r : 0) * nblks;

    const int kk = threadIdx.x / (8 * PIECES), rem = threadIdx.x % (8 * PIECES);
    const int q = rem / PIECES, part = rem % PIECES;
    const int nt = cb * 8 + q;
    const uint32_t* w_src = T0 + ((size_t)kk * NTILES + nt) * TW + part * 4;
    const uint32_t w_dst = (uint32_t)((kk * 8 + q) * TW + part * 4);

    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    int lword, loff;
    lane_start<8>(lane, lword, loff);
    const int w1_k8 = (lword + 1 >= TW) ? (lword + 1 - TW) : (lword + 1);
    const int w2_k8 = (lword + 2 >= TW) ? (lword + 2 - TW) : (lword + 2);
    uint32_t ld0[4], ld1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        ld0[jb] = (uint32_t)((size_t)row * 64 + (ch0 ^ ((row >> 1) & 3)) * 16);
        ld1[jb] = (uint32_t)((size_t)row * 64 + ((2 + ch0) ^ ((row >> 1) & 3)) * 16);
    }

    if (cnt == TPM) {
        down_k8_m1_fp8_128k_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k8, w2_k8, loff, ld0, ld1, acc, true);
    } else if (nblocks == 1) {
        down_k8_m1_fp8_128k_loop<1>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k8, w2_k8, loff, ld0, ld1, acc, false);
    } else if (nblocks == 2) {
        down_k8_m1_fp8_128k_loop<2>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k8, w2_k8, loff, ld0, ld1, acc, false);
    } else if (nblocks == 3) {
        down_k8_m1_fp8_128k_loop<3>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k8, w2_k8, loff, ld0, ld1, acc, false);
    } else {
        down_k8_m1_fp8_128k_loop<4>(smem_raw, x_src, x_dst, x_valid, x_live, w_src, w_dst,
            xd_sc_row, sc_valid, w_chunk_stride, chunks, warp, lane, lword, w1_k8, w2_k8, loff, ld0, ld1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();

    float* Ed0 = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n0 = cb * 128 + 4 * lane;
    const uint2 sv0_2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n0);
    const half* sv0 = reinterpret_cast<const half*>(&sv0_2);
    const float fsv0[4] = {__half2float(sv0[0]), __half2float(sv0[1]), __half2float(sv0[2]), __half2float(sv0[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed0[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed0[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed0[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed0[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float sc = wts[p] * HAD_SCALE * 65536.0f;
            const float4 e0 = *reinterpret_cast<const float4*>(Ed0 + (size_t)i * GU_ES + 4 * lane);
            float v0[4] = {e0.x, e0.y, e0.z, e0.w};
            fwht128(v0, lane);
            int* dst0 = sy_i32 + (size_t)r * D + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv0 = fminf(fmaxf(v0[j] * fsv0[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst0 + j, __float2int_rn(qv0));
            }
        }
    }
}

// Compile-time NB_ (1..4) K-loop specialization for tf_exl3_prompt_gu_k5_mul1_nsx:
// eliminates per-instruction `if (jb < nblocks)` predication and dead rx/ldmatrix/mma slots on Zipf tail tiles.
template <int NB_>
__device__ __forceinline__ void gu_k5_mul1_nsx_loop(
        half* stage, const half* const (&x_src_base)[2], const uint32_t (&x_dst_off)[2],
        const bool (&x_valid)[2], const bool (&x_live)[2],
        const uint32_t* w_src_base, uint32_t w_dst_off, bool w_live,
        size_t w_chunk_stride, int chunks, int warp, int mat, int lword, int w1_idx, int loff,
        const uint32_t (&ld_off0)[4], const uint32_t (&ld_off1)[4],
        float (&acc)[TMT][TNB][4], bool full_x) {
    constexpr int TBK_ = 32, TKT_ = 2, ST_ = 4, TW = tile_words<5>(), XR = 2 * TPM, TXS_ = 32;
    constexpr int SH = XR * TXS_ + 2 * 16 * TKT_ * TW;
    auto dec_tile = [&](const uint32_t* tile, uint32_t (&ai)[4]) {
        const uint32_t a0 = tile[lword], a1 = tile[w1_idx];
        const uint32_t hi = __funnelshift_l(a1, a0, loff);
        const uint32_t mid = a1 << loff;
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, 0u, stream_end<5>(j) - stream_end<5>(0));
        ai[0] = decode2<CB_MUL1>(s[0], s[1]);
        ai[1] = decode2<CB_MUL1>(s[4], s[5]);
        ai[2] = decode2<CB_MUL1>(s[2], s[3]);
        ai[3] = decode2<CB_MUL1>(s[6], s[7]);
    };
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk & 3) * SH;
        const int k0 = chunk * TBK_;
        if constexpr (NB_ == 4) {
            if (full_x) {
                cp_async16_l2(dst + x_dst_off[0], x_src_base[0] + k0);
                cp_async16_l2(dst + x_dst_off[1], x_src_base[1] + k0);
            } else {
                if (x_live[0]) {
                    if (x_valid[0]) cp_async16_l2(dst + x_dst_off[0], x_src_base[0] + k0);
                    else cp_async16(dst + x_dst_off[0], x_src_base[0] + k0, false);
                }
                if (x_live[1]) {
                    if (x_valid[1]) cp_async16_l2(dst + x_dst_off[1], x_src_base[1] + k0);
                    else cp_async16(dst + x_dst_off[1], x_src_base[1] + k0, false);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (x_live[u]) {
                    if (x_valid[u]) cp_async16_l2(dst + x_dst_off[u], x_src_base[u] + k0);
                    else cp_async16(dst + x_dst_off[u], x_src_base[u] + k0, false);
                }
            }
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (size_t)XR * TXS_);
        if (w_live) cp_async16_l2(wdst + w_dst_off, w_src_base + (size_t)chunk * w_chunk_stride);
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c);
        cp_commit();
    }
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        cp_wait<ST_ - 2>();
        __syncthreads();
        if (c + ST_ - 1 < chunks) load(c + ST_ - 1);
        cp_commit();
        const half* base = stage + (size_t)(c & 3) * SH;
        const half* xs = base + (size_t)mat * TPM * TXS_;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (size_t)XR * TXS_);
        uint32_t rx[NB_][4], ai0[4], ai1[4];
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xs + ld_off0[jb]);
        dec_tile(ws + (size_t)(warp * 2) * TW, ai0);
        constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_tile(ws + (size_t)(warp * 2 + 1) * TW, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
        dec_tile(ws + (size_t)(16 + warp * 2) * TW, ai0);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) ldmatrix4(rx[jb], xs + ld_off1[jb]);
#pragma unroll
        for (int jb = 0; jb < MID; ++jb) {
            qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
        dec_tile(ws + (size_t)(16 + warp * 2 + 1) * TW, ai1);
#pragma unroll
        for (int jb = MID; jb < NB_; ++jb) {
            qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
        }
#pragma unroll
        for (int jb = 0; jb < NB_; ++jb) {
            qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
            qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
        }
    }
}

// Specialized single-instantiation 2.5-bit mul1 non-shared-X gate/up:
// TBK=32, ST=4, OCC=2 (43,008 B SMEM, 0 spills), XOR-swizzled TXS=32, L2::256B on interleaved Xgu & weights,
// 4-way compile-time nblocks (1..4) tail specialization, optional contiguous Xd[first + i].
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k5_mul1_nsx(
        const half* __restrict__ Xgu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, float limit, int skip, int contig_xd) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];

    constexpr int TBK_ = 32, TKT_ = 2, ST_ = 4, TW = tile_words<5>(), PIECES = TW / 4, XR = 2 * TPM, TXS_ = 32;
    constexpr int SH = XR * TXS_ + 2 * 16 * TKT_ * TW; // 5,376 halves = 10,752 B/stage, 4 stages = 43,008 B
    constexpr int EP_BYTES = 2 * TPH * GU_ES * 4;      // 33,792 B
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * SH * 2) > EP_BYTES ? (ST_ * SH * 2) : EP_BYTES];
    __shared__ int rows_sh[TPM];
    if (!contig_xd && threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, mat = warp >> 2;
    const int NTILES = N >> 4, chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Tg[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(Tu[e]);
    const int nblocks = (cnt + 15) >> 4;
    const bool full = (cnt == TPM);

    float acc[TMT][TNB][4];
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    constexpr int X_ITERS = 2;
    const half* x_src_base[X_ITERS];
    uint32_t x_dst_off[X_ITERS];
    bool x_valid[X_ITERS], x_live[X_ITERS];
#pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx >> 8, rem = idx & 255, i = rem >> 2, j = rem & 3;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (i < cnt) ? (first + i) : -1;
            x_valid[u] = r >= 0;
            x_src_base[u] = Xgu + ((size_t)(r < 0 ? 0 : r) * 2 + m) * K + j * 8;
            x_dst_off[u] = (uint32_t)(((size_t)m * TPM + i) * TXS_ + (j ^ ((i >> 1) & 3)) * 8);
        } else {
            x_valid[u] = false;
            x_src_base[u] = Xgu;
            x_dst_off[u] = 0;
        }
    }
    constexpr int W_TOTAL = 16 * TKT_ * PIECES; // 160
    const bool w_live = threadIdx.x < W_TOTAL;
    const uint32_t* w_src_base = T0;
    uint32_t w_dst_off = 0;
    if (w_live) {
        const int kk = threadIdx.x / (16 * PIECES), rem = threadIdx.x % (16 * PIECES);
        const int q = rem / PIECES, part = rem % PIECES;
        const int wm = q >> 3, nt = cb * 8 + (q & 7);
        w_src_base = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
        w_dst_off = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    half* stage = reinterpret_cast<half*>(smem_raw);
    int lword, loff;
    lane_start<5>(lane, lword, loff);
    const int w1_idx = (lword + 1 >= TW) ? 0 : (lword + 1);
    uint32_t ld_off0[4], ld_off1[4];
#pragma unroll
    for (int jb = 0; jb < 4; ++jb) {
        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
        const int ch0 = (lane >> 3) & 1;
        const int ch1 = 2 + ch0;
        ld_off0[jb] = (uint32_t)((size_t)row * TXS_ + (ch0 ^ ((row >> 1) & 3)) * 8);
        ld_off1[jb] = (uint32_t)((size_t)row * TXS_ + (ch1 ^ ((row >> 1) & 3)) * 8);
    }
    if (full) {
        gu_k5_mul1_nsx_loop<4>(stage, x_src_base, x_dst_off, x_valid, x_live, w_src_base, w_dst_off, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, true);
    } else if (nblocks == 1) {
        gu_k5_mul1_nsx_loop<1>(stage, x_src_base, x_dst_off, x_valid, x_live, w_src_base, w_dst_off, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 2) {
        gu_k5_mul1_nsx_loop<2>(stage, x_src_base, x_dst_off, x_valid, x_live, w_src_base, w_dst_off, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else if (nblocks == 3) {
        gu_k5_mul1_nsx_loop<3>(stage, x_src_base, x_dst_off, x_valid, x_live, w_src_base, w_dst_off, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    } else {
        gu_k5_mul1_nsx_loop<4>(stage, x_src_base, x_dst_off, x_valid, x_live, w_src_base, w_dst_off, w_live,
            w_chunk_stride, chunks, warp, mat, lword, w1_idx, loff, ld_off0, ld_off1, acc, false);
    }
    cp_wait<0>();
    __syncthreads();
    float* Eg = reinterpret_cast<float*>(smem_raw);
    const int col0 = (warp & 3) * 32;
    const int n = cb * 128 + 4 * lane;
    const uint2 sg2 = *reinterpret_cast<const uint2*>(svh_g + (size_t)e * N + n);
    const uint2 su2 = *reinterpret_cast<const uint2*>(svh_u + (size_t)e * N + n);
    const uint2 sd2 = *reinterpret_cast<const uint2*>(suh_d + (size_t)e * N + n);
    const half* hsg = reinterpret_cast<const half*>(&sg2);
    const half* hsu = reinterpret_cast<const half*>(&su2);
    const half* hsd = reinterpret_cast<const half*>(&sd2);
    float fsg[4], fsu[4], fsd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        fsg[j] = __half2float(hsg[j]) * HAD_SCALE;
        fsu[j] = __half2float(hsu[j]) * HAD_SCALE;
        fsd[j] = __half2float(hsd[j]);
    }
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int idx_out = contig_xd ? (first + hf * TPH + i) : rows_sh[hf * TPH + i];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = bf16r(gv[j] * fsg[j]);
                float uu = bf16r(uv[j] * fsu[j]);
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = bf16r(gg / (1.f + expf(-gg)));
                act = bf16r(act * uu);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            half* o = xd + (size_t)idx_out * N + n;
            uint2 packed;
            __half2* h2 = reinterpret_cast<__half2*>(&packed);
            h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
            h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
            *reinterpret_cast<uint2*>(o) = packed;
        }
    }
}

// 2.5-bit mul1 (CB_MUL1, K2=5) prompt kernels: gate/up, down, and column-grouped bit-deterministic int32 atomicAdd down.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k5_mul1(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __shared__ int rows_sh[TPM];
    prompt_gu<5, 64, 3, CB_MUL1>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k5_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<5>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<5, 32, CB_MUL1>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k5_m1_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<5>()) * 2;  // 43,008 B
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    float acc[TNB][4];
    tmain_m1_k64<5, 4, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            *reinterpret_cast<float4*>(y + (size_t)p * D + n) = make_float4(
                v[0] * HAD_SCALE * fsv[0],
                v[1] * HAD_SCALE * fsv[1],
                v[2] * HAD_SCALE * fsv[2],
                v[3] * HAD_SCALE * fsv[3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k5_m1_atomic_mul1(
        const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int M1_SH = 4 * (TPM * 64 + 2 * 8 * 4 * tile_words<5>()) * 2;
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TNB][4];
    tmain_m1_k64<5, 4, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float w = wts[p];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            int* dst = sy_i32 + (size_t)r * D + n;
            const float sc = w * HAD_SCALE * 65536.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv = fminf(fmaxf(v[j] * fsv[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst + j, __float2int_rn(qv));
            }
        }
    }
}

// 4-bit mul1 (CB_MUL1, K2=8) prompt fallback kernels: gate/up, down, m1 down, and column-grouped int32 atomicAdd down.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_gu_k8_mul1(const half* __restrict__ Xg, const half* __restrict__ Xu,
        const uint64_t* __restrict__ Tg, const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts,
        const int* __restrict__ members, const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d,
        half* __restrict__ xd, int K, int N, int xdiv, float limit, int act_mode, int skip) {
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;

    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<8>()];
    __shared__ int rows_sh[TPM];
    prompt_gu<8, 32, 2, CB_MUL1>(Xg, Xu, Tg, Tu, items, counts, members, svh_g, svh_u, suh_d, xd, K, N, xdiv, limit, act_mode, smem_raw, rows_sh);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k8_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip) {
    __shared__ __align__(16) unsigned char smem_raw[tsmem_bytes<8>()];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    prompt_down<8, 32, CB_MUL1>(Xd, Td, svh_d, y, K, D, smem_raw, rows_sh, cb, e, cnt, warp, lane);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k8_m1_mul1(const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members, const half* __restrict__ svh_d,
        float* __restrict__ y, int K, int D, int skip, int contig_xd) {
    constexpr int M1_SH = 3 * (TPM * 64 + 2 * 8 * 4 * tile_words<8>()) * 2;  // 36,864 B
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    TF_EXL3_PROMPT_DOWN_HEAD()
    float acc[TNB][4];
    tmain_m1_k64<8, 3, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            *reinterpret_cast<float4*>(y + (size_t)p * D + n) = make_float4(
                v[0] * HAD_SCALE * fsv[0],
                v[1] * HAD_SCALE * fsv[1],
                v[2] * HAD_SCALE * fsv[2],
                v[3] * HAD_SCALE * fsv[3]);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k8_m1_atomic_mul1(
        const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb_per_g, int skip, int contig_xd) {
    constexpr int M1_SH = 3 * (TPM * 64 + 2 * 8 * 4 * tile_words<8>()) * 2;  // 36,864 B
    constexpr int M1_EP = TPH * GU_ES * 4;
    __shared__ __align__(16) unsigned char smem_raw[M1_SH > M1_EP ? M1_SH : M1_EP];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb = blockIdx.z * cb_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TNB][4];
    tmain_m1_k64<8, 3, CB_MUL1>(Xd, Td, rows_sh, cnt, e, K, D >> 4, cb, reinterpret_cast<half*>(smem_raw), acc, contig_xd ? first : -1);
    float* Ed = reinterpret_cast<float*>(smem_raw);
    const int g = lane >> 2, t = lane & 3;
    const int n = cb * 128 + 4 * lane;
    const uint2 sv2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n);
    const half* sv = reinterpret_cast<const half*>(&sv2);
    const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed[(size_t)tok * GU_ES + col] = acc[nb][0];
            Ed[(size_t)(tok + 1) * GU_ES + col] = acc[nb][1];
            Ed[(size_t)tok * GU_ES + col + 8] = acc[nb][2];
            Ed[(size_t)(tok + 1) * GU_ES + col + 8] = acc[nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float w = wts[p];
            const float4 e4 = *reinterpret_cast<const float4*>(Ed + (size_t)i * GU_ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
            int* dst = sy_i32 + (size_t)r * D + n;
            const float sc = w * HAD_SCALE * 65536.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv = fminf(fmaxf(v[j] * fsv[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst + j, __float2int_rn(qv));
            }
        }
    }
}

// Compile-time NB_ (1..4) K-loop specialization for tf_exl3_prompt_down_k5_m2_atomic_mul1:
// removes runtime `jb < nblocks` branches on Zipf tail tiles and keeps 0 spills at 2 CTAs/SM.
template <int NB_>
__device__ __forceinline__ void down_k5_m2_mul1_loop(
        half* stage, const half* const (&x_src)[2], const uint32_t (&x_dst)[2],
        const bool (&x_valid)[2], const bool (&x_live)[2],
        const uint32_t* const (&w_src)[2], const uint32_t (&w_dst)[2], const bool (&w_live)[2],
        size_t w_chunk_stride, int chunks, int warp, int lane, int lword, int w1_k5, int loff,
        float (&acc)[2][TNB][4], bool full_x) {
    constexpr int TKT_ = 4, ST_ = 3, TW = tile_words<5>();
    constexpr int SH_H = TPM * 64 + 2 * 16 * TKT_ * TW;
    auto dec_w = [&](const uint32_t* tile, uint32_t (&ai)[4]) {
        const uint32_t a0 = tile[lword], a1 = tile[w1_k5];
        const uint32_t hi = __funnelshift_l(a1, a0, loff);
        const uint32_t mid = a1 << loff;
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = window16(hi, mid, 0u, stream_end<5>(j) - stream_end<5>(0));
        ai[0] = decode2<CB_MUL1>(s[0], s[1]);
        ai[1] = decode2<CB_MUL1>(s[4], s[5]);
        ai[2] = decode2<CB_MUL1>(s[2], s[3]);
        ai[3] = decode2<CB_MUL1>(s[6], s[7]);
    };
    auto load = [&](int chunk, int st) {
        half* dst = stage + (size_t)st * SH_H;
        const int k0 = chunk * 64;
        if constexpr (NB_ == 4) {
            if (full_x) {
                cp_async16_l2(dst + x_dst[0], x_src[0] + k0);
                cp_async16_l2(dst + x_dst[1], x_src[1] + k0);
            } else {
                if (x_live[0]) {
                    if (x_valid[0]) cp_async16_l2(dst + x_dst[0], x_src[0] + k0);
                    else cp_async16(dst + x_dst[0], x_src[0] + k0, false);
                }
                if (x_live[1]) {
                    if (x_valid[1]) cp_async16_l2(dst + x_dst[1], x_src[1] + k0);
                    else cp_async16(dst + x_dst[1], x_src[1] + k0, false);
                }
            }
        } else {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (x_live[u]) {
                    if (x_valid[u]) cp_async16_l2(dst + x_dst[u], x_src[u] + k0);
                    else cp_async16(dst + x_dst[u], x_src[u] + k0, false);
                }
            }
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + TPM * 64);
        const size_t w_off = (size_t)chunk * w_chunk_stride;
        cp_async16_l2(wdst + w_dst[0], w_src[0] + w_off);
        if (w_live[1]) cp_async16_l2(wdst + w_dst[1], w_src[1] + w_off);
    };
#pragma unroll
    for (int c = 0; c < ST_ - 1; ++c) {
        if (c < chunks) load(c, c);
        cp_commit();
    }
    int st = 0, st_n = ST_ - 1;
#pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        cp_wait<ST_ - 2>();
        __syncthreads();
        if (c + ST_ - 1 < chunks) load(c + ST_ - 1, st_n);
        cp_commit();
        const half* base = stage + (size_t)st * SH_H;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + TPM * 64);
        uint32_t ai0[4], ai1[4], rx[NB_][4];
        dec_w(ws + (size_t)warp * TW, ai0);
#pragma unroll
        for (int kk = 0; kk < TKT_; ++kk) {
#pragma unroll
            for (int jb = 0; jb < NB_; ++jb) {
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                const int ch = kk * 2 + ((lane >> 3) & 1);
                ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
            }
            constexpr int MID = (NB_ >= 2) ? 2 : 1;
#pragma unroll
            for (int jb = 0; jb < MID; ++jb) {
                qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
                qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
            dec_w(ws + ((size_t)kk * 16 + 8 + warp) * TW, ai1);
#pragma unroll
            for (int jb = MID; jb < NB_; ++jb) {
                qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
                qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
            }
#pragma unroll
            for (int jb = 0; jb < MID; ++jb) {
                qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
                qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
            }
            if (kk + 1 < TKT_) dec_w(ws + ((size_t)(kk + 1) * 16 + warp) * TW, ai0);
#pragma unroll
            for (int jb = MID; jb < NB_; ++jb) {
                qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
                qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
            }
        }
        if (++st == ST_) st = 0;
        if (++st_n == ST_) st_n = 0;
    }
}

// 256 cols/CTA (2 x 128-col Hadamard blocks per CTA), TMT=2, TBK=64, ST=3 (39,936 B SMEM, 0 spills, 2 CTAs/SM),
// 4-way compile-time nblocks (1..4) tail specialization, fused 2-block epilogue + G=1 sy_i32 atomics (bit-exact).
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_prompt_down_k5_m2_atomic_mul1(
        const half* __restrict__ Xd, const uint64_t* __restrict__ Td,
        const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_d, const float* __restrict__ wts, int* __restrict__ sy_i32,
        int K, int D, int slots, int cb2_per_g, int skip, int contig_xd) {
    constexpr int TKT_ = 4, ST_ = 3, TW = tile_words<5>(), PIECES = TW / 4;
    constexpr int SH_H = TPM * 64 + 2 * 16 * TKT_ * TW; // 13,312 B/stage, 3 stages = 39,936 B
    constexpr int EP_B = 2 * TPH * GU_ES * 4;           // 33,792 B < 39,936 B
    __shared__ __align__(16) unsigned char smem_raw[(ST_ * SH_H * 2) > EP_B ? (ST_ * SH_H * 2) : EP_B];
    __shared__ int rows_sh[TPM];
    qmm_frag::grid_launch();
    qmm_frag::grid_wait();
    const int cb2 = blockIdx.z * cb2_per_g + blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item];
    if (e == skip) return;
    const int first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int NTILES = D >> 4, chunks = K / 64;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(Td[e]);
    const int nblocks = (cnt + 15) >> 4;
    const int contig_first = contig_xd ? first : -1;

    float acc[2][TNB][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][j][c] = 0.f;

    const half* x_src[2];
    uint32_t x_dst[2];
    bool x_valid[2], x_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int i = idx >> 3, j = idx & 7;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (contig_first >= 0) ? (i < cnt ? contig_first + i : -1) : rows_sh[i];
            x_valid[u] = r >= 0;
            x_src[u] = Xd + (size_t)(r < 0 ? 0 : r) * K + j * 8;
            x_dst[u] = (uint32_t)(i * 64 + (j ^ (i & 7)) * 8);
        } else {
            x_valid[u] = false; x_src[u] = Xd; x_dst[u] = 0;
        }
    }
    constexpr int W_TOTAL = 16 * TKT_ * PIECES;
    const uint32_t* w_src[2];
    uint32_t w_dst[2];
    bool w_live[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = threadIdx.x + u * TT;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            const int kk = idx / (16 * PIECES);
            const int rem = idx % (16 * PIECES);
            const int q = rem / PIECES, part = rem % PIECES;
            const int nt = cb2 * 16 + q;
            w_src[u] = T0 + ((size_t)kk * NTILES + nt) * TW + part * 4;
            w_dst[u] = (uint32_t)((kk * 16 + q) * TW + part * 4);
        } else {
            w_src[u] = T0; w_dst[u] = 0;
        }
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    half* stage = reinterpret_cast<half*>(smem_raw);
    int lword, loff;
    lane_start<5>(lane, lword, loff);
    const int w1_k5 = (lword + 1 >= TW) ? 0 : (lword + 1);

    if (cnt == TPM) {
        down_k5_m2_mul1_loop<4>(stage, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, acc, true);
    } else if (nblocks == 1) {
        down_k5_m2_mul1_loop<1>(stage, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, acc, false);
    } else if (nblocks == 2) {
        down_k5_m2_mul1_loop<2>(stage, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, acc, false);
    } else if (nblocks == 3) {
        down_k5_m2_mul1_loop<3>(stage, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, acc, false);
    } else {
        down_k5_m2_mul1_loop<4>(stage, x_src, x_dst, x_valid, x_live, w_src, w_dst, w_live,
            w_chunk_stride, chunks, warp, lane, lword, w1_k5, loff, acc, false);
    }
    cp_wait<0>();
    __syncthreads();

    float* Ed0 = reinterpret_cast<float*>(smem_raw);
    float* Ed1 = Ed0 + (size_t)TPH * GU_ES;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = (cb2 * 2) * 128 + 4 * lane;
    const int n1 = n0 + 128;
    const uint2 sv0_2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n0);
    const uint2 sv1_2 = *reinterpret_cast<const uint2*>(svh_d + (size_t)e * D + n1);
    const half* sv0 = reinterpret_cast<const half*>(&sv0_2);
    const half* sv1 = reinterpret_cast<const half*>(&sv1_2);
    const float fsv0[4] = {__half2float(sv0[0]), __half2float(sv0[1]), __half2float(sv0[2]), __half2float(sv0[3])};
    const float fsv1[4] = {__half2float(sv1[0]), __half2float(sv1[1]), __half2float(sv1[2]), __half2float(sv1[3])};
    for (int hf = 0; hf < 2 && hf * TPH < cnt; ++hf) {
        if (hf) __syncthreads();
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = warp * 16 + g;
            Ed0[(size_t)tok * GU_ES + col] = acc[0][nb][0];
            Ed0[(size_t)(tok + 1) * GU_ES + col] = acc[0][nb][1];
            Ed0[(size_t)tok * GU_ES + col + 8] = acc[0][nb][2];
            Ed0[(size_t)(tok + 1) * GU_ES + col + 8] = acc[0][nb][3];
            Ed1[(size_t)tok * GU_ES + col] = acc[1][nb][0];
            Ed1[(size_t)(tok + 1) * GU_ES + col] = acc[1][nb][1];
            Ed1[(size_t)tok * GU_ES + col + 8] = acc[1][nb][2];
            Ed1[(size_t)(tok + 1) * GU_ES + col + 8] = acc[1][nb][3];
        }
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const int r = p / slots;
            const float sc = wts[p] * HAD_SCALE * 65536.0f;
            const float4 e0 = *reinterpret_cast<const float4*>(Ed0 + (size_t)i * GU_ES + 4 * lane);
            const float4 e1 = *reinterpret_cast<const float4*>(Ed1 + (size_t)i * GU_ES + 4 * lane);
            float v0[4] = {e0.x, e0.y, e0.z, e0.w};
            float v1[4] = {e1.x, e1.y, e1.z, e1.w};
            fwht128(v0, lane);
            fwht128(v1, lane);
            int* dst0 = sy_i32 + (size_t)r * D + n0;
            int* dst1 = sy_i32 + (size_t)r * D + n1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float qv0 = fminf(fmaxf(v0[j] * fsv0[j] * sc, -2.0e8f), 2.0e8f);
                const float qv1 = fminf(fmaxf(v1[j] * fsv1[j] * sc, -2.0e8f), 2.0e8f);
                atomicAdd(dst0 + j, __float2int_rn(qv0));
                atomicAdd(dst1 + j, __float2int_rn(qv1));
            }
        }
    }
}

// Load-time EXL3 -> BF16 dense matrix dequantization (outputs W[row_hi - row_lo, col_hi - col_lo] where y = x @ W^T).
// Grid: (num_blk_k, num_blk_n, 1), block: 256 threads (8 warps), dyn SMEM: 128 * 129 * 4 = 66,048 B.
template <int K2, int CB>
__device__ __forceinline__ void dequant_tile_block(const uint32_t* __restrict__ T, int tiles_n, int blk_k, int blk_n, int warp, int lane, float* smem) {
    constexpr int TW = tile_words<K2>();
    for (int ti = warp; ti < 64; ti += 8) {
        const int tk = ti >> 3, tn = ti & 7;
        const uint32_t* tile = T + ((size_t)(blk_k * 8 + tk) * tiles_n + (blk_n * 8 + tn)) * TW;
        uint32_t w[lane_words<K2>()];
        load_lane_words<K2>(tile, lane, w);
        uint32_t b0[2], b1[2];
        decode_lane<K2, CB>(w, lane, b0, b1);
        const half2 h0 = *reinterpret_cast<const half2*>(&b0[0]);
        const half2 h1 = *reinterpret_cast<const half2*>(&b0[1]);
        const half2 h2 = *reinterpret_cast<const half2*>(&b1[0]);
        const half2 h3 = *reinterpret_cast<const half2*>(&b1[1]);
        const float vals[8] = {
            __low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1),
            __low2float(h2), __high2float(h2), __low2float(h3), __high2float(h3),
        };
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lk = tk * 16 + value_row(lane, j);
            const int ln = tn * 16 + value_col(lane, j);
            smem[lk * 129 + ln] = vals[j];
        }
    }
}

template <int CB>
__device__ __forceinline__ void dequant_dispatch_k2(int k2, const uint32_t* __restrict__ T, int tiles_n, int blk_k, int blk_n, int warp, int lane, float* smem) {
    switch (k2) {
        case 2:  dequant_tile_block<2, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 3:  dequant_tile_block<3, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 4:  dequant_tile_block<4, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 5:  dequant_tile_block<5, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 6:  dequant_tile_block<6, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 7:  dequant_tile_block<7, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 8:  dequant_tile_block<8, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 9:  dequant_tile_block<9, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 10: dequant_tile_block<10, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 11: dequant_tile_block<11, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 12: dequant_tile_block<12, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 13: dequant_tile_block<13, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 14: dequant_tile_block<14, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 15: dequant_tile_block<15, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        case 16: dequant_tile_block<16, CB>(T, tiles_n, blk_k, blk_n, warp, lane, smem); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(256) tf_exl3_dequant_bf16(
        const uint32_t* __restrict__ T, const half* __restrict__ suh, const half* __restrict__ svh,
        __nv_bfloat16* __restrict__ out, int K, int N, int k2, int cb,
        int row_lo, int row_hi, int col_lo, int col_hi, int out_stride) {
    extern __shared__ float smem[];  // 128 * 129 floats = 66,048 B
    const int blk_k = (col_lo >> 7) + (int)blockIdx.x;
    const int blk_n = (row_lo >> 7) + (int)blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tiles_n = N >> 4;
    if (cb == CB_MUL1) dequant_dispatch_k2<CB_MUL1>(k2, T, tiles_n, blk_k, blk_n, warp, lane, smem);
    else if (cb == CB_MCG) dequant_dispatch_k2<CB_MCG>(k2, T, tiles_n, blk_k, blk_n, warp, lane, smem);
    else dequant_dispatch_k2<CB_3INST>(k2, T, tiles_n, blk_k, blk_n, warp, lane, smem);
    __syncthreads();
    // FWHT-128 along N + svh scaling
    float fsv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) fsv[j] = __half2float(svh[blk_n * 128 + 4 * lane + j]) * HAD_SCALE;
    for (int lk = warp; lk < 128; lk += 8) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem[lk * 129 + 4 * lane + j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) smem[lk * 129 + 4 * lane + j] = v[j] * fsv[j];
    }
    __syncthreads();
    // FWHT-128 along K + suh scaling -> coalesced BF16 store into out[gn - row_lo, gk - col_lo]
    float fsu[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) fsu[j] = __half2float(suh[blk_k * 128 + 4 * lane + j]) * HAD_SCALE;
    for (int ln = warp; ln < 128; ln += 8) {
        const int gn = blk_n * 128 + ln;
        if (gn < row_lo || gn >= row_hi) continue;
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem[(4 * lane + j) * 129 + ln];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gk = blk_k * 128 + 4 * lane + j;
            if (gk >= col_lo && gk < col_hi) {
                out[(size_t)(gn - row_lo) * out_stride + (gk - col_lo)] = __float2bfloat16_rn(v[j] * fsu[j]);
            }
        }
    }
}
#undef TF_EXL3_PROMPT_DOWN_HEAD
