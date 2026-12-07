// Shared fixed-shape KDA bodies; the including translation unit owns its exported entry points.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include "reduce.cuh"
#include "act.cuh"
namespace {

constexpr int DK = 128, DV = 128, TAPS = 4;

__device__ __forceinline__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

using tf_common::warp_sum;

using tf_common::sigmoidf_;

// One delta-rule step on this thread's 4 x 4 block of the state: per-channel decay, read (k), correct toward v.
__device__ __forceinline__ void update(float (&s)[4][4], const float (&kk)[4], const float (&gg)[4],
                                       const float* vrow, int warp, float beta) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * gg[i];
            kv = kv + s[j][i] * kk[i];
        }
        kv = warp_sum(kv);
        const float delta = (vrow[warp * 4 + j] - kv) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
}

__device__ __forceinline__ void chain_kernel_body(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ cs, const float* __restrict__ cw,
        const float* __restrict__ state_in, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        const __nv_bfloat16* __restrict__ norm_w, float eps, float lower, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ state_out,
        float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save, float* __restrict__ g_save,
        float* __restrict__ b_save) {
    const int C = 3 * H * DK;                         // conv channels: q | k | v
    const int h = blockIdx.x;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float qs[DK], ks[DK], vs[DV], ys[DV], gs[DK];
    __shared__ float beta_s, rinv;
    int c = -1;
    if (t < 3 * DK) c = (t / DK) * H * DK + h * DK + (t % DK);
    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];
    const float decay_rate = expf(a_log[h]);
    for (int r = 0; r < rows; ++r) {
        if (c >= 0) {
            float acc = 0.0f;
#pragma unroll
            for (int tap = 0; tap < TAPS; ++tap) {
                const int at = r + tap;
                const float x = at < TAPS - 1 ? __bfloat162float(cs[(size_t)at * C + c])
                                              : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * p_stride + c]);
                acc = acc + cw[(size_t)c * TAPS + tap] * x;
            }
            const float act = bf(acc / (1.0f + expf(-acc)));
            if (t < DK) qs[t] = act;
            else if (t < 2 * DK) ks[t - DK] = act;
            else vs[t - 2 * DK] = act;
        } else if (t >= 512 && t < 512 + DK) {
            const int i = t - 512;
            const float a = __bfloat162float(A[(size_t)r * a_stride + h * DK + i]) + dt_bias[h * DK + i];
            gs[i] = expf(lower * sigmoidf_(decay_rate * a));
        } else if (t == 1023) {
            beta_s = bf(sigmoidf_(__bfloat162float(P[(size_t)r * p_stride + b_off + h])));
        }
        __syncthreads();
        if (warp < 2) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { v4[i] = x[lane * 4 + i]; ss = ss + v4[i] * v4[i]; }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float y = v4[i] * inv;
                if (warp == 0) y = y * (1.0f / sqrtf((float)DK));
                x[lane * 4 + i] = y;
            }
        }
        __syncthreads();
        const float beta = beta_s;
        float kk[4], qq[4], gg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { kk[i] = ks[lane * 4 + i]; qq[i] = qs[lane * 4 + i]; gg[i] = gs[lane * 4 + i]; }
        update(s, kk, gg, vs, warp, beta);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o = warp_sum(o);
            if (lane == 0) ys[warp * 4 + j] = bf(o);
        }
        if (k_save != nullptr) {
            const size_t base = ((size_t)r * H + h) * DK;
            if (t < DK) { k_save[base + t] = ks[t]; g_save[base + t] = gs[t]; }
            if (t >= DK && t < DK + DV) v_save[base + t - DK] = __float2bfloat16_rn(vs[t - DK]);
            if (t == 0) b_save[r * H + h] = beta;
        }
        __syncthreads();
        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const float y = ys[lane * 4 + i]; ss = ss + y * y; }
            ss = warp_sum(ss);
            if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();
        if (t < DV) {
            const float yn = ys[t] * rinv;
            const float yw = __bfloat162float(norm_w[t]) * yn;
            const float gate = __bfloat162float(G[(size_t)r * g_stride + h * DV + t]);
            out[(size_t)r * H * DV + h * DV + t] = __float2bfloat16_rn(yw * sigmoidf_(gate));
        }
        __syncthreads();
    }
    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
    }
}

__device__ __forceinline__ void replay_kernel_body(
        int H, const float* __restrict__ state_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save,
        const float* __restrict__ b_save, int rows, float* __restrict__ state_out) {
    const int h = blockIdx.x;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float vs[DV];
    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = state_in[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];
    for (int r = 0; r < rows; ++r) {
        const size_t base = ((size_t)r * H + h) * DK;
        if (t < DV) vs[t] = __bfloat162float(v_save[base + t]);
        __syncthreads();
        float kk[4], gg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { kk[i] = k_save[base + lane * 4 + i]; gg[i] = g_save[base + lane * 4 + i]; }
        update(s, kk, gg, vs, warp, b_save[r * H + h]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
}

// All layers at once: block (layer, head); per-layer strides of the state buffers and saved rows.
__device__ __forceinline__ void replay_layers_kernel_body(
        int H, const float* __restrict__ state_in, size_t state_stride, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        size_t kv_stride, size_t b_stride, int rows, float* __restrict__ state_out) {
    const int layer = blockIdx.x / H, h = blockIdx.x % H;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float vs[DV];
    float s[4][4];
    const float* sin = state_in + layer * state_stride;
    float* sout = state_out + layer * state_stride;
    const float* ks = k_save + layer * kv_stride;
    const __nv_bfloat16* vsv = v_save + layer * kv_stride;
    const float* gsv = g_save + layer * kv_stride;
    const float* bsv = b_save + layer * b_stride;
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = sin[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i];
    for (int r = 0; r < rows; ++r) {
        const size_t base = ((size_t)r * H + h) * DK;
        if (t < DV) vs[t] = __bfloat162float(vsv[base + t]);
        __syncthreads();
        float kk[4], gg[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { kk[i] = ks[base + lane * 4 + i]; gg[i] = gsv[base + lane * 4 + i]; }
        update(s, kk, gg, vs, warp, bsv[r * H + h]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) sout[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];
}

// Long windows: state-free work batched (prep_kernel, out_kernel), delta rule per row (step_kernel): chain_kernel bits.

// Block (row, head), 512 threads: conv + SiLU of the 3 x 128 q|k|v channels, the decay, beta, then the q/k norms.
__device__ __forceinline__ void prep_kernel_body(
        int H, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, float* __restrict__ q_out, float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save,
        float* __restrict__ g_save, float* __restrict__ b_save) {
    const int C = 3 * H * DK;
    const int r = blockIdx.x, h = blockIdx.y;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float qs[DK], ks[DK];
    const size_t base = ((size_t)r * H + h) * DK;
    if (t < 3 * DK) {
        const int c = (t / DK) * H * DK + h * DK + (t % DK);
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < TAPS; ++tap) {
            const int at = r + tap;
            const float x = at < TAPS - 1 ? __bfloat162float(cs[(size_t)at * C + c])
                                          : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * p_stride + c]);
            acc = acc + cw[(size_t)c * TAPS + tap] * x;
        }
        const float act = bf(acc / (1.0f + expf(-acc)));
        if (t < DK) qs[t] = act;
        else if (t < 2 * DK) ks[t - DK] = act;
        else v_save[base + t - 2 * DK] = __float2bfloat16_rn(act);
    } else {
        const int i = t - 3 * DK;
        const float decay_rate = expf(a_log[h]);
        const float a = __bfloat162float(A[(size_t)r * a_stride + h * DK + i]) + dt_bias[h * DK + i];
        g_save[base + i] = expf(lower * sigmoidf_(decay_rate * a));
        if (i == 0) b_save[r * H + h] = bf(sigmoidf_(__bfloat162float(P[(size_t)r * p_stride + b_off + h])));
    }
    __syncthreads();
    if (warp < 2) {
        const float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { v4[i] = x[lane * 4 + i]; ss = ss + v4[i] * v4[i]; }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        float* dst = warp == 0 ? q_out : k_save;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y = v4[i] * inv;
            if (warp == 0) y = y * (1.0f / sqrtf((float)DK));
            dst[base + lane * 4 + i] = y;
        }
    }
}

// Prefill tiled prep (BT=64 rows/block, 128 threads = 1 channel/thread): loads cw/dt_bias once per 64 rows,
// keeps 4-tap conv sliding window in registers (4x fewer P reads), coalesced float4 q/k stores. Bit-identical!
template <int BT = 64>
__device__ __forceinline__ void prep_tile_kernel_body(
        int H, int rows, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, float* __restrict__ q_out, float* __restrict__ k_save, __nv_bfloat16* __restrict__ v_save,
        float* __restrict__ g_save, float* __restrict__ b_save) {
    const int C = 3 * H * DK;
    const int r0 = blockIdx.x * BT;
    const int r1 = r0 + BT < rows ? r0 + BT : rows;
    const int h = blockIdx.y;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ __align__(16) float qs[DK], ks[DK];
    const int cq = h * DK + t;
    const int ck = H * DK + cq;
    const int cv = 2 * H * DK + cq;
    const float4 wq4 = *reinterpret_cast<const float4*>(cw + (size_t)cq * TAPS);
    const float4 wk4 = *reinterpret_cast<const float4*>(cw + (size_t)ck * TAPS);
    const float4 wv4 = *reinterpret_cast<const float4*>(cw + (size_t)cv * TAPS);
    const float decay_rate = expf(a_log[h]);
    const float dtb = dt_bias[h * DK + t];
    float pq[3], pk[3], pv[3];
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int at = r0 + tap;
        if (at < 3) {
            pq[tap] = __bfloat162float(cs[(size_t)at * C + cq]);
            pk[tap] = __bfloat162float(cs[(size_t)at * C + ck]);
            pv[tap] = __bfloat162float(cs[(size_t)at * C + cv]);
        } else {
            const size_t pr = (size_t)(at - 3) * p_stride;
            pq[tap] = __bfloat162float(P[pr + cq]);
            pk[tap] = __bfloat162float(P[pr + ck]);
            pv[tap] = __bfloat162float(P[pr + cv]);
        }
    }
    for (int r = r0; r < r1; ++r) {
        const size_t pr = (size_t)r * p_stride;
        const size_t base = ((size_t)r * H + h) * DK;
        const float nq = __bfloat162float(P[pr + cq]);
        const float nk = __bfloat162float(P[pr + ck]);
        const float nv = __bfloat162float(P[pr + cv]);
        float acc_q = 0.0f;
        acc_q = acc_q + wq4.x * pq[0];
        acc_q = acc_q + wq4.y * pq[1];
        acc_q = acc_q + wq4.z * pq[2];
        acc_q = acc_q + wq4.w * nq;
        float acc_k = 0.0f;
        acc_k = acc_k + wk4.x * pk[0];
        acc_k = acc_k + wk4.y * pk[1];
        acc_k = acc_k + wk4.z * pk[2];
        acc_k = acc_k + wk4.w * nk;
        float acc_v = 0.0f;
        acc_v = acc_v + wv4.x * pv[0];
        acc_v = acc_v + wv4.y * pv[1];
        acc_v = acc_v + wv4.z * pv[2];
        acc_v = acc_v + wv4.w * nv;
        pq[0] = pq[1]; pq[1] = pq[2]; pq[2] = nq;
        pk[0] = pk[1]; pk[1] = pk[2]; pk[2] = nk;
        pv[0] = pv[1]; pv[1] = pv[2]; pv[2] = nv;
        qs[t] = bf(acc_q / (1.0f + expf(-acc_q)));
        ks[t] = bf(acc_k / (1.0f + expf(-acc_k)));
        v_save[base + t] = __float2bfloat16_rn(bf(acc_v / (1.0f + expf(-acc_v))));
        const float a = __bfloat162float(A[(size_t)r * a_stride + h * DK + t]) + dtb;
        g_save[base + t] = expf(lower * sigmoidf_(decay_rate * a));
        if (t == 0) b_save[r * H + h] = bf(sigmoidf_(__bfloat162float(P[pr + b_off + h])));
        __syncthreads();
        if (warp < 2) {
            const float* x = warp == 0 ? qs : ks;
            const float4 v4 = *reinterpret_cast<const float4*>(x + lane * 4);
            float ss = ((v4.x * v4.x + v4.y * v4.y) + v4.z * v4.z) + v4.w * v4.w;
            ss = warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + 1e-6f);
            float4 out4;
            if (warp == 0) {
                const float sc = 1.0f / sqrtf((float)DK);
                out4 = make_float4((v4.x * inv) * sc, (v4.y * inv) * sc, (v4.z * inv) * sc, (v4.w * inv) * sc);
                *reinterpret_cast<float4*>(q_out + base + lane * 4) = out4;
            } else {
                out4 = make_float4(v4.x * inv, v4.y * inv, v4.z * inv, v4.w * inv);
                *reinterpret_cast<float4*>(k_save + base + lane * 4) = out4;
            }
        }
        __syncthreads();
    }
}

// warp_sum of x[0..3] at once: lane l gets x[l >> 3]'s sum, warp_sum's lane pairs and bits, 6 shuffles not 20.
__device__ __forceinline__ float warp_sum4(const float (&x)[4], int lane) {
    const bool hi = lane & 16, mid = lane & 8;
    float a = hi ? x[2] : x[0], b = hi ? x[3] : x[1];
    const float ra = __shfl_xor_sync(0xffffffffu, hi ? x[0] : x[2], 16);
    const float rb = __shfl_xor_sync(0xffffffffu, hi ? x[1] : x[3], 16);
    a = a + ra;
    b = b + rb;
    float c = mid ? b : a;
    c = c + __shfl_xor_sync(0xffffffffu, mid ? a : b, 8);
    for (int o = 4; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    return c;
}

// ``update`` with its four warp sums through warp_sum4 (and broadcast back): the same bits.
__device__ __forceinline__ void update4(float (&s)[4][4], const float (&kk)[4], const float (&gg)[4],
                                        const float (&vv)[4], float beta, int lane) {
    float part[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * gg[i];
            kv = kv + s[j][i] * kk[i];
        }
        part[j] = kv;
    }
    const float mine = warp_sum4(part, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float delta = (vv[j] - __shfl_sync(0xffffffffu, mine, 8 * j)) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
}

// Block (head, part) or swapped (part, head) when SWAP=true so all parts of a head share k/q/g in L2.
template <int WARPS, int TR, bool SWAP = false>
__device__ __forceinline__ void step_kernel_body(
        int H, const float* __restrict__ state_in, const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    constexpr int NT = WARPS * 32, VR = WARPS * 4;
    const int h = SWAP ? blockIdx.y : blockIdx.x;
    const int part = SWAP ? blockIdx.x : blockIdx.y;
    const int v0 = part * VR;
    const int lw = threadIdx.x >> 5, lane = threadIdx.x & 31, warp = part * WARPS + lw;
    __shared__ __align__(16) float kt[TR][DK];
    __shared__ __align__(16) float qt[TR][DK];
    __shared__ __align__(16) float gt[TR][DK];
    __shared__ __align__(16) float vt[TR][VR];
    __shared__ __align__(16) __nv_bfloat16 yt[TR][VR];
    __shared__ float bt[TR];
    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4* ptr = reinterpret_cast<const float4*>(state_in + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
        float4 sv;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w) : "l"(ptr));
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }
    for (int r0 = 0; r0 < rows; r0 += TR) {
        const int n = rows - r0 < TR ? rows - r0 : TR;
        __syncthreads();
        for (int x = threadIdx.x; x < n * (DK / 4); x += NT) {
            const int rr = x / (DK / 4), c4 = x % (DK / 4);
            const size_t base = ((size_t)(r0 + rr) * H + h) * DK + c4 * 4;
            reinterpret_cast<float4*>(kt[rr])[c4] = *reinterpret_cast<const float4*>(k_save + base);
            reinterpret_cast<float4*>(qt[rr])[c4] = *reinterpret_cast<const float4*>(q_in + base);
            reinterpret_cast<float4*>(gt[rr])[c4] = *reinterpret_cast<const float4*>(g_save + base);
        }
        for (int x = threadIdx.x; x < n * VR; x += NT) {
            const int rr = x / VR, c = x % VR;
            vt[rr][c] = __bfloat162float(v_save[((size_t)(r0 + rr) * H + h) * DV + v0 + c]);
        }
        if (threadIdx.x < n) bt[threadIdx.x] = b_save[(r0 + threadIdx.x) * H + h];
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const float4 k4 = reinterpret_cast<const float4*>(kt[rr])[lane];      // one 16-byte load a lane:
            const float4 q4 = reinterpret_cast<const float4*>(qt[rr])[lane];      // no bank conflicts
            const float4 g4 = reinterpret_cast<const float4*>(gt[rr])[lane];
            const float4 v4 = reinterpret_cast<const float4*>(vt[rr])[lw];
            float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
            float gg[4] = {g4.x, g4.y, g4.z, g4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
            update4(s, kk, gg, vv, bt[rr], lane);
            float part[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
                part[j] = o;
            }
            const float o = warp_sum4(part, lane);                                // read-out lane >> 3
            if ((lane & 7) == 0) yt[rr][lw * 4 + (lane >> 3)] = __float2bfloat16_rn(o);
        }
        __syncthreads();
        // Coalesced 8-byte (4x bf16) stores of y_out instead of scattered 2-byte stores per row
        for (int x = threadIdx.x; x < n * (VR / 4); x += NT) {
            const int rr = x / (VR / 4), c4 = x % (VR / 4);
            *reinterpret_cast<uint2*>(y_out + ((size_t)(r0 + rr) * H + h) * DV + v0 + c4 * 4) =
                reinterpret_cast<const uint2*>(yt[rr])[c4];
        }
    }
    if (state_out != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float4*>(state_out + sbase + (size_t)(warp * 4 + j) * DK + lane * 4) =
                make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
    }
}

// Lazy-commit decode step: replay previous round's kept rows from state_in, materialize the committed state to
// state_out, then advance the new verify window in registers without writing speculative end-of-window state.
template <int WARPS, int TR, bool SWAP = false>
__device__ __forceinline__ void step_lazy_kernel_body(
        int H, const float* __restrict__ state_in,
        const float* __restrict__ prev_k, const __nv_bfloat16* __restrict__ prev_v,
        const float* __restrict__ prev_g, const float* __restrict__ prev_b, int prev_rows,
        const float* __restrict__ q_in, const float* __restrict__ k_save,
        const __nv_bfloat16* __restrict__ v_save, const float* __restrict__ g_save, const float* __restrict__ b_save,
        int rows, __nv_bfloat16* __restrict__ y_out, float* __restrict__ state_out) {
    constexpr int NT = WARPS * 32, VR = WARPS * 4;
    const int h = SWAP ? blockIdx.y : blockIdx.x;
    const int part = SWAP ? blockIdx.x : blockIdx.y;
    const int v0 = part * VR;
    const int lw = threadIdx.x >> 5, lane = threadIdx.x & 31, warp = part * WARPS + lw;
    __shared__ __align__(16) float kt[TR][DK];
    __shared__ __align__(16) float qt[TR][DK];
    __shared__ __align__(16) float gt[TR][DK];
    __shared__ __align__(16) float vt[TR][VR];
    __shared__ __align__(16) __nv_bfloat16 yt[TR][VR];
    __shared__ float bt[TR];
    float s[4][4];
    const size_t sbase = (size_t)h * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4* ptr = reinterpret_cast<const float4*>(state_in + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
        float4 sv;
        asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n" : "=f"(sv.x), "=f"(sv.y), "=f"(sv.z), "=f"(sv.w) : "l"(ptr));
        s[j][0] = sv.x; s[j][1] = sv.y; s[j][2] = sv.z; s[j][3] = sv.w;
    }
    for (int r0 = 0; r0 < prev_rows; r0 += TR) {
        const int n = prev_rows - r0 < TR ? prev_rows - r0 : TR;
        __syncthreads();
        for (int x = threadIdx.x; x < n * (DK / 4); x += NT) {
            const int rr = x / (DK / 4), c4 = x % (DK / 4);
            const size_t base = ((size_t)(r0 + rr) * H + h) * DK + c4 * 4;
            reinterpret_cast<float4*>(kt[rr])[c4] = *reinterpret_cast<const float4*>(prev_k + base);
            reinterpret_cast<float4*>(gt[rr])[c4] = *reinterpret_cast<const float4*>(prev_g + base);
        }
        for (int x = threadIdx.x; x < n * VR; x += NT) {
            const int rr = x / VR, c = x % VR;
            vt[rr][c] = __bfloat162float(prev_v[((size_t)(r0 + rr) * H + h) * DV + v0 + c]);
        }
        if (threadIdx.x < n) bt[threadIdx.x] = prev_b[(r0 + threadIdx.x) * H + h];
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const float4 k4 = reinterpret_cast<const float4*>(kt[rr])[lane];
            const float4 g4 = reinterpret_cast<const float4*>(gt[rr])[lane];
            const float4 v4 = reinterpret_cast<const float4*>(vt[rr])[lw];
            float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            float gg[4] = {g4.x, g4.y, g4.z, g4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
            update4(s, kk, gg, vv, bt[rr], lane);
        }
    }
    if (state_out != nullptr && prev_rows > 0) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4* ptr = reinterpret_cast<float4*>(state_out + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"l"(ptr), "f"(s[j][0]), "f"(s[j][1]), "f"(s[j][2]), "f"(s[j][3]));
        }
    }
    for (int r0 = 0; r0 < rows; r0 += TR) {
        const int n = rows - r0 < TR ? rows - r0 : TR;
        __syncthreads();
        for (int x = threadIdx.x; x < n * (DK / 4); x += NT) {
            const int rr = x / (DK / 4), c4 = x % (DK / 4);
            const size_t base = ((size_t)(r0 + rr) * H + h) * DK + c4 * 4;
            reinterpret_cast<float4*>(kt[rr])[c4] = *reinterpret_cast<const float4*>(k_save + base);
            reinterpret_cast<float4*>(qt[rr])[c4] = *reinterpret_cast<const float4*>(q_in + base);
            reinterpret_cast<float4*>(gt[rr])[c4] = *reinterpret_cast<const float4*>(g_save + base);
        }
        for (int x = threadIdx.x; x < n * VR; x += NT) {
            const int rr = x / VR, c = x % VR;
            vt[rr][c] = __bfloat162float(v_save[((size_t)(r0 + rr) * H + h) * DV + v0 + c]);
        }
        if (threadIdx.x < n) bt[threadIdx.x] = b_save[(r0 + threadIdx.x) * H + h];
        __syncthreads();
        for (int rr = 0; rr < n; ++rr) {
            const float4 k4 = reinterpret_cast<const float4*>(kt[rr])[lane];
            const float4 q4 = reinterpret_cast<const float4*>(qt[rr])[lane];
            const float4 g4 = reinterpret_cast<const float4*>(gt[rr])[lane];
            const float4 v4 = reinterpret_cast<const float4*>(vt[rr])[lw];
            float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
            float gg[4] = {g4.x, g4.y, g4.z, g4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
            update4(s, kk, gg, vv, bt[rr], lane);
            float part_o[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
                part_o[j] = o;
            }
            const float o = warp_sum4(part_o, lane);
            if ((lane & 7) == 0) yt[rr][lw * 4 + (lane >> 3)] = __float2bfloat16_rn(o);
        }
        __syncthreads();
        for (int x = threadIdx.x; x < n * (VR / 4); x += NT) {
            const int rr = x / (VR / 4), c4 = x % (VR / 4);
            *reinterpret_cast<uint2*>(y_out + ((size_t)(r0 + rr) * H + h) * DV + v0 + c4 * 4) =
                reinterpret_cast<const uint2*>(yt[rr])[c4];
        }
    }
}

// Block (row, head), 128 threads: the gated RMSNorm of the read-out.
__device__ __forceinline__ void out_kernel_body(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out) {
    const int r = blockIdx.x, h = blockIdx.y;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float rinv;
    const size_t base = ((size_t)r * H + h) * DV;
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) { const float y = __bfloat162float(y_in[base + lane * 4 + i]); ss = ss + y * y; }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float yn = __bfloat162float(y_in[base + t]) * rinv;
    const float yw = __bfloat162float(norm_w[t]) * yn;
    const float gate = __bfloat162float(G[(size_t)r * g_stride + h * DV + t]);
    out[(size_t)r * H * DV + h * DV + t] = __float2bfloat16_rn(yw * sigmoidf_(gate));
}

// Gated RMSNorm plus L2-hot copy of the current window's saved k/v/g/b into the sequence's save slots.
__device__ __forceinline__ void out_save_kernel_body(
        int H, const __nv_bfloat16* __restrict__ y_in, const __nv_bfloat16* __restrict__ G, int g_stride,
        const __nv_bfloat16* __restrict__ norm_w, float eps, __nv_bfloat16* __restrict__ out,
        const float* __restrict__ k_src, const __nv_bfloat16* __restrict__ v_src,
        const float* __restrict__ g_src, const float* __restrict__ b_src,
        float* __restrict__ k_dst, __nv_bfloat16* __restrict__ v_dst,
        float* __restrict__ g_dst, float* __restrict__ b_dst) {
    out_kernel_body(H, y_in, G, g_stride, norm_w, eps, out);
    const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    const size_t base = ((size_t)r * H + h) * DK;
    k_dst[base + t] = k_src[base + t];
    v_dst[base + t] = v_src[base + t];
    g_dst[base + t] = g_src[base + t];
    if (t == 0) b_dst[r * H + h] = b_src[r * H + h];
}

// Tiled prefill KDA prep for Chunkwise WY: writes BF16 q, k, and raw log_g (skips expf & halves DRAM write).
template <int BT = 64>
__device__ __forceinline__ void prep_tile_wy_body(
        int H, int rows, const __nv_bfloat16* __restrict__ P, int p_stride, int b_off,
        const __nv_bfloat16* __restrict__ A, int a_stride, const __nv_bfloat16* __restrict__ cs,
        const float* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float lower, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_out,
        __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ log_g_out, float* __restrict__ b_out) {
    const int C = 3 * H * DK;
    const int r0 = blockIdx.x * BT;
    const int r1 = r0 + BT < rows ? r0 + BT : rows;
    const int h = blockIdx.y;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ __align__(16) float qs[DK], ks[DK];
    const int cq = h * DK + t;
    const int ck = H * DK + cq;
    const int cv = 2 * H * DK + cq;
    const float4 wq4 = *reinterpret_cast<const float4*>(cw + (size_t)cq * TAPS);
    const float4 wk4 = *reinterpret_cast<const float4*>(cw + (size_t)ck * TAPS);
    const float4 wv4 = *reinterpret_cast<const float4*>(cw + (size_t)cv * TAPS);
    const float decay_rate = expf(a_log[h]);
    const float dtb = dt_bias[h * DK + t];
    float pq[3], pk[3], pv[3];
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
        const int at = r0 + tap;
        if (at < 3) {
            pq[tap] = __bfloat162float(cs[(size_t)at * C + cq]);
            pk[tap] = __bfloat162float(cs[(size_t)at * C + ck]);
            pv[tap] = __bfloat162float(cs[(size_t)at * C + cv]);
        } else {
            const size_t pr = (size_t)(at - 3) * p_stride;
            pq[tap] = __bfloat162float(P[pr + cq]);
            pk[tap] = __bfloat162float(P[pr + ck]);
            pv[tap] = __bfloat162float(P[pr + cv]);
        }
    }
    for (int r = r0; r < r1; ++r) {
        const size_t pr = (size_t)r * p_stride;
        const size_t base = ((size_t)r * H + h) * DK;
        const float nq = __bfloat162float(P[pr + cq]);
        const float nk = __bfloat162float(P[pr + ck]);
        const float nv = __bfloat162float(P[pr + cv]);
        float acc_q = 0.0f;
        acc_q = acc_q + wq4.x * pq[0];
        acc_q = acc_q + wq4.y * pq[1];
        acc_q = acc_q + wq4.z * pq[2];
        acc_q = acc_q + wq4.w * nq;
        float acc_k = 0.0f;
        acc_k = acc_k + wk4.x * pk[0];
        acc_k = acc_k + wk4.y * pk[1];
        acc_k = acc_k + wk4.z * pk[2];
        acc_k = acc_k + wk4.w * nk;
        float acc_v = 0.0f;
        acc_v = acc_v + wv4.x * pv[0];
        acc_v = acc_v + wv4.y * pv[1];
        acc_v = acc_v + wv4.z * pv[2];
        acc_v = acc_v + wv4.w * nv;
        pq[0] = pq[1]; pq[1] = pq[2]; pq[2] = nq;
        pk[0] = pk[1]; pk[1] = pk[2]; pk[2] = nk;
        pv[0] = pv[1]; pv[1] = pv[2]; pv[2] = nv;
        qs[t] = bf(acc_q / (1.0f + expf(-acc_q)));
        ks[t] = bf(acc_k / (1.0f + expf(-acc_k)));
        v_out[base + t] = __float2bfloat16_rn(bf(acc_v / (1.0f + expf(-acc_v))));
        const float a = __bfloat162float(A[(size_t)r * a_stride + h * DK + t]) + dtb;
        log_g_out[base + t] = __float2bfloat16_rn(lower * sigmoidf_(decay_rate * a));
        if (t == 0) b_out[r * H + h] = bf(sigmoidf_(__bfloat162float(P[pr + b_off + h])));
        __syncthreads();
        if (warp < 2) {
            const float* x = warp == 0 ? qs : ks;
            const float4 v4 = *reinterpret_cast<const float4*>(x + lane * 4);
            float ss = ((v4.x * v4.x + v4.y * v4.y) + v4.z * v4.z) + v4.w * v4.w;
            ss = warp_sum(ss);
            const float inv = 1.0f / sqrtf(ss + 1e-6f);
            uint2 packed;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            if (warp == 0) {
                const float sc = 1.0f / sqrtf((float)DK);
                b2[0] = __floats2bfloat162_rn((v4.x * inv) * sc, (v4.y * inv) * sc);
                b2[1] = __floats2bfloat162_rn((v4.z * inv) * sc, (v4.w * inv) * sc);
                *reinterpret_cast<uint2*>(q_out + base + lane * 4) = packed;
            } else {
                b2[0] = __floats2bfloat162_rn(v4.x * inv, v4.y * inv);
                b2[1] = __floats2bfloat162_rn(v4.z * inv, v4.w * inv);
                *reinterpret_cast<uint2*>(k_out + base + lane * 4) = packed;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void kda_mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t kda_pack_bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Fused Chunkwise Parallel WY KDA (C=16, Full-BF16-MMA, 2 CTAs/SM, 0 spills) + Fused Gated RMSNorm Output!
// Eliminates y_out DRAM round-trip (-2.28 GB/chunk) and kda_out launches (-34/chunk); MAE ~1.5e-6 vs scalar FP32.
__device__ __forceinline__ void step_wy16_out_kernel_body(
        int H, const float* __restrict__ state_in, const __nv_bfloat16* __restrict__ q_in,
        const __nv_bfloat16* __restrict__ k_in, const __nv_bfloat16* __restrict__ v_in,
        const __nv_bfloat16* __restrict__ log_g_in, const float* __restrict__ b_in,
        const __nv_bfloat16* __restrict__ G, int g_stride, const __nv_bfloat16* __restrict__ norm_w,
        float eps, int rows, __nv_bfloat16* __restrict__ out, float* __restrict__ state_out) {
    constexpr int C = 16, D = 128, DP = 132;
    const int h = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int v0 = warp * 16;

    __shared__ __align__(16) float k_s[C][DP];
    __shared__ __align__(16) float q_s[C][DP];
    __shared__ __align__(16) float g_s[C][DP];
    __shared__ __align__(16) float w_s[C][DP];
    __shared__ __align__(16) float u_s[C][DP];
    __shared__ __align__(16) float mat_a[C][20];
    __shared__ __align__(16) float mat_m[C][20];
    __shared__ float b_s[C];

    // Preload norm_w[lane*4 .. +3] once into registers for fused gated RMSNorm!
    const uint2 nw2 = *reinterpret_cast<const uint2*>(norm_w + lane * 4);
    const __nv_bfloat162* nwh = reinterpret_cast<const __nv_bfloat162*>(&nw2);
    const float2 nw_f0 = __bfloat1622float2(nwh[0]), nw_f1 = __bfloat1622float2(nwh[1]);
    const float nw[4] = {nw_f0.x, nw_f0.y, nw_f1.x, nw_f1.y};

    float s[16][4];
    const size_t sbase = (size_t)h * D * D;
#pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
        const float2 r0 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)(v0 + g) * D + kt * 8 + 2 * t);
        const float2 r1 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)(v0 + g + 8) * D + kt * 8 + 2 * t);
        s[kt][0] = r0.x; s[kt][1] = r0.y;
        s[kt][2] = r1.x; s[kt][3] = r1.y;
    }

    auto load_bf4 = [](const __nv_bfloat16* ptr, size_t off) -> float4 {
        const uint2 u = *reinterpret_cast<const uint2*>(ptr + off);
        const __nv_bfloat162* vh = reinterpret_cast<const __nv_bfloat162*>(&u);
        const float2 f0 = __bfloat1622float2(vh[0]), f1 = __bfloat1622float2(vh[1]);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };

    for (int r0 = 0; r0 < rows; r0 += C) {
        const int n = rows - r0 < C ? rows - r0 : C;
        __syncthreads();
        for (int x = tid; x < n * 32; x += 256) {
            const int rr = x >> 5, c4 = x & 31;
            const size_t off = ((size_t)(r0 + rr) * H + h) * D + c4 * 4;
            reinterpret_cast<float4*>(k_s[rr])[c4] = load_bf4(k_in, off);
            reinterpret_cast<float4*>(q_s[rr])[c4] = load_bf4(q_in, off);
            reinterpret_cast<float4*>(g_s[rr])[c4] = load_bf4(log_g_in, off);
            reinterpret_cast<float4*>(u_s[rr])[c4] = load_bf4(v_in, off);
        }
        if (tid < n) b_s[tid] = b_in[(r0 + tid) * H + h];
        if (n < C) {
            for (int x = tid + n * 32; x < C * 32; x += 256) {
                const int rr = x >> 5, c4 = x & 31;
                reinterpret_cast<float4*>(k_s[rr])[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
                reinterpret_cast<float4*>(q_s[rr])[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
                reinterpret_cast<float4*>(g_s[rr])[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
                reinterpret_cast<float4*>(u_s[rr])[c4] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            if (tid >= n && tid < C) b_s[tid] = 0.0f;
        }
        __syncthreads();

        if (tid < D) {
            float acc = 0.0f;
#pragma unroll
            for (int rr = 0; rr < C; ++rr) { acc += g_s[rr][tid]; g_s[rr][tid] = acc; }
            const float g_mid = g_s[7][tid];
#pragma unroll
            for (int rr = 0; rr < C; ++rr) {
                const float kv = k_s[rr][tid], qv = q_s[rr][tid];
                const float dg = g_s[rr][tid] - g_mid;
                const float e_pos = __expf(dg), e_neg = __expf(-dg);
                w_s[rr][tid] = kv * e_pos;
                k_s[rr][tid] = kv * e_neg;
                q_s[rr][tid] = qv * e_pos;
            }
        }
        __syncthreads();

        if (warp < 4) {
            const int is_m = warp >> 1, nb = warp & 1;
            float d_acc[4] = {0.f, 0.f, 0.f, 0.f};
            const float (*A_src)[DP] = is_m ? q_s : w_s;
#pragma unroll
            for (int k2 = 0; k2 < 8; ++k2) {
                const int kb = k2 * 16;
                uint32_t a[4] = {
                    kda_pack_bf2(A_src[g][kb + 2 * t], A_src[g][kb + 2 * t + 1]),
                    kda_pack_bf2(A_src[g + 8][kb + 2 * t], A_src[g + 8][kb + 2 * t + 1]),
                    kda_pack_bf2(A_src[g][kb + 8 + 2 * t], A_src[g][kb + 8 + 2 * t + 1]),
                    kda_pack_bf2(A_src[g + 8][kb + 8 + 2 * t], A_src[g + 8][kb + 8 + 2 * t + 1])
                };
                const int brow = nb * 8 + g;
                uint32_t b[2] = {
                    kda_pack_bf2(k_s[brow][kb + 2 * t], k_s[brow][kb + 2 * t + 1]),
                    kda_pack_bf2(k_s[brow][kb + 8 + 2 * t], k_s[brow][kb + 8 + 2 * t + 1])
                };
                kda_mma_bf16(d_acc, a, b);
            }
            const int col0 = nb * 8 + 2 * t;
            if (!is_m) {
                const float b0 = b_s[g], b1 = b_s[g + 8];
                mat_a[g][col0] = (g > col0) ? (d_acc[0] * b0) : ((g == col0) ? 1.0f : 0.0f);
                mat_a[g][col0 + 1] = (g > col0 + 1) ? (d_acc[1] * b0) : ((g == col0 + 1) ? 1.0f : 0.0f);
                mat_a[g + 8][col0] = (g + 8 > col0) ? (d_acc[2] * b1) : ((g + 8 == col0) ? 1.0f : 0.0f);
                mat_a[g + 8][col0 + 1] = (g + 8 > col0 + 1) ? (d_acc[3] * b1) : ((g + 8 == col0 + 1) ? 1.0f : 0.0f);
            } else {
                mat_m[g][col0] = (g >= col0) ? d_acc[0] : 0.0f;
                mat_m[g][col0 + 1] = (g >= col0 + 1) ? d_acc[1] : 0.0f;
                mat_m[g + 8][col0] = (g + 8 >= col0) ? d_acc[2] : 0.0f;
                mat_m[g + 8][col0 + 1] = (g + 8 >= col0 + 1) ? d_acc[3] : 0.0f;
            }
        }
        __syncthreads();

        if (tid < C) {
            const int j = tid;
            for (int i = 1; i < C; ++i) {
                float val = 0.0f;
                if (j < i) {
                    float sum = 0.0f;
                    for (int k = j; k < i; ++k) sum += mat_a[i][k] * mat_a[k][j];
                    val = -sum;
                }
                __syncwarp(0x0000ffffu);
                if (j < i) mat_a[i][j] = val;
                __syncwarp(0x0000ffffu);
            }
        } else if (tid >= 128) {
            const int d = tid - 128;
            const float g_mid = g_s[7][d], g_last = g_s[C - 1][d];
            const float e_mid = __expf(g_mid), e_lm = __expf(g_last - g_mid);
            // Precompute __expf(g_last) once per channel (kills 64x redundant SFU expf in state update, bit-identical).
            g_s[C - 1][d] = __expf(g_last);
#pragma unroll
            for (int rr = 0; rr < C; ++rr) {
                const float bv = b_s[rr];
                w_s[rr][d] *= (bv * e_mid);
                q_s[rr][d] *= e_mid;
                k_s[rr][d] *= e_lm;
                u_s[rr][d] *= bv;
            }
        }
        __syncthreads();

        {
            float wr[2][4] = {}, ur[2][4] = {};
            const int c0 = warp * 16;
            uint32_t ta[4] = {
                kda_pack_bf2(mat_a[g][2 * t], mat_a[g][2 * t + 1]),
                kda_pack_bf2(mat_a[g + 8][2 * t], mat_a[g + 8][2 * t + 1]),
                kda_pack_bf2(mat_a[g][8 + 2 * t], mat_a[g][8 + 2 * t + 1]),
                kda_pack_bf2(mat_a[g + 8][8 + 2 * t], mat_a[g + 8][8 + 2 * t + 1])
            };
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = c0 + j * 8 + g;
                uint32_t bw[2] = {kda_pack_bf2(w_s[2 * t][col], w_s[2 * t + 1][col]),
                                  kda_pack_bf2(w_s[8 + 2 * t][col], w_s[8 + 2 * t + 1][col])};
                uint32_t bu[2] = {kda_pack_bf2(u_s[2 * t][col], u_s[2 * t + 1][col]),
                                  kda_pack_bf2(u_s[8 + 2 * t][col], u_s[8 + 2 * t + 1][col])};
                kda_mma_bf16(wr[j], ta, bw);
                kda_mma_bf16(ur[j], ta, bu);
            }
            __syncthreads();
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int col = c0 + j * 8 + 2 * t;
                w_s[g][col] = wr[j][0]; w_s[g][col + 1] = wr[j][1];
                w_s[g + 8][col] = wr[j][2]; w_s[g + 8][col + 1] = wr[j][3];
                u_s[g][col] = ur[j][0]; u_s[g][col + 1] = ur[j][1];
                u_s[g + 8][col] = ur[j][2]; u_s[g + 8][col + 1] = ur[j][3];
            }
        }
        __syncthreads();

        float unew_t[2][4] = {}, y_t[2][4] = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row_t = j * 8 + 2 * t;
            unew_t[j][0] = u_s[row_t][v0 + g];
            unew_t[j][1] = u_s[row_t + 1][v0 + g];
            unew_t[j][2] = u_s[row_t][v0 + g + 8];
            unew_t[j][3] = u_s[row_t + 1][v0 + g + 8];
        }
#pragma unroll
        for (int k2 = 0; k2 < 8; ++k2) {
            const int k0 = 2 * k2, k1 = 2 * k2 + 1;
            uint32_t sa[4] = {
                kda_pack_bf2(s[k0][0], s[k0][1]), kda_pack_bf2(s[k0][2], s[k0][3]),
                kda_pack_bf2(s[k1][0], s[k1][1]), kda_pack_bf2(s[k1][2], s[k1][3])
            };
            const int kb = k2 * 16;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = j * 8 + g;
                uint32_t bw[2] = {kda_pack_bf2(-w_s[row][kb + 2 * t], -w_s[row][kb + 2 * t + 1]),
                                  kda_pack_bf2(-w_s[row][kb + 8 + 2 * t], -w_s[row][kb + 8 + 2 * t + 1])};
                uint32_t bq[2] = {kda_pack_bf2(q_s[row][kb + 2 * t], q_s[row][kb + 2 * t + 1]),
                                  kda_pack_bf2(q_s[row][kb + 8 + 2 * t], q_s[row][kb + 8 + 2 * t + 1])};
                kda_mma_bf16(unew_t[j], sa, bw);
                kda_mma_bf16(y_t[j], sa, bq);
            }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row_t = j * 8 + 2 * t;
            u_s[row_t][v0 + g] = unew_t[j][0];
            u_s[row_t + 1][v0 + g] = unew_t[j][1];
            u_s[row_t][v0 + g + 8] = unew_t[j][2];
            u_s[row_t + 1][v0 + g + 8] = unew_t[j][3];
        }
        __syncwarp();

        uint32_t ua[4] = {
            kda_pack_bf2(u_s[2 * t][v0 + g], u_s[2 * t + 1][v0 + g]),
            kda_pack_bf2(u_s[2 * t][v0 + g + 8], u_s[2 * t + 1][v0 + g + 8]),
            kda_pack_bf2(u_s[8 + 2 * t][v0 + g], u_s[8 + 2 * t + 1][v0 + g]),
            kda_pack_bf2(u_s[8 + 2 * t][v0 + g + 8], u_s[8 + 2 * t + 1][v0 + g + 8])
        };
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = j * 8 + g;
            uint32_t bm[2] = {kda_pack_bf2(mat_m[row][2 * t], mat_m[row][2 * t + 1]),
                              kda_pack_bf2(mat_m[row][8 + 2 * t], mat_m[row][8 + 2 * t + 1])};
            kda_mma_bf16(y_t[j], ua, bm);
        }
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            const float g0 = g_s[C - 1][kt * 8 + 2 * t];
            const float g1 = g_s[C - 1][kt * 8 + 2 * t + 1];
            s[kt][0] *= g0; s[kt][1] *= g1;
            s[kt][2] *= g0; s[kt][3] *= g1;
            const int col = kt * 8 + g;
            uint32_t bk[2] = {kda_pack_bf2(k_s[2 * t][col], k_s[2 * t + 1][col]),
                              kda_pack_bf2(k_s[8 + 2 * t][col], k_s[8 + 2 * t + 1][col])};
            kda_mma_bf16(s[kt], ua, bk);
        }

        // Fused Gated RMSNorm output directly from w_s staging buffer (zero y_out DRAM round-trip!).
        __syncthreads();
        __nv_bfloat16 (*yb)[D] = reinterpret_cast<__nv_bfloat16 (*)[D]>(w_s);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int rr0 = j * 8 + 2 * t;
            yb[rr0][v0 + g] = __float2bfloat16_rn(y_t[j][0]);
            yb[rr0][v0 + g + 8] = __float2bfloat16_rn(y_t[j][2]);
            yb[rr0 + 1][v0 + g] = __float2bfloat16_rn(y_t[j][1]);
            yb[rr0 + 1][v0 + g + 8] = __float2bfloat16_rn(y_t[j][3]);
        }
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int rr = warp * 2 + p;
            if (rr < n) {
                const uint2 y2 = reinterpret_cast<const uint2*>(yb[rr])[lane];
                const __nv_bfloat162* yh = reinterpret_cast<const __nv_bfloat162*>(&y2);
                const float2 yf0 = __bfloat1622float2(yh[0]), yf1 = __bfloat1622float2(yh[1]);
                float yv[4] = {yf0.x, yf0.y, yf1.x, yf1.y};
                float ss = ((yv[0] * yv[0] + yv[1] * yv[1]) + yv[2] * yv[2]) + yv[3] * yv[3];
                ss = warp_sum(ss);
                const float rinv = 1.0f / sqrtf(ss / (float)DV + eps);
                const uint2 g2 = *reinterpret_cast<const uint2*>(G + (size_t)(r0 + rr) * g_stride + h * DV + lane * 4);
                const __nv_bfloat162* gh = reinterpret_cast<const __nv_bfloat162*>(&g2);
                const float2 gf0 = __bfloat1622float2(gh[0]), gf1 = __bfloat1622float2(gh[1]);
                const float gv[4] = {gf0.x, gf0.y, gf1.x, gf1.y};
                uint2 o2;
                __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&o2);
                oh[0] = __floats2bfloat162_rn((nw[0] * (yv[0] * rinv)) * sigmoidf_(gv[0]),
                                              (nw[1] * (yv[1] * rinv)) * sigmoidf_(gv[1]));
                oh[1] = __floats2bfloat162_rn((nw[2] * (yv[2] * rinv)) * sigmoidf_(gv[2]),
                                              (nw[3] * (yv[3] * rinv)) * sigmoidf_(gv[3]));
                *reinterpret_cast<uint2*>(out + ((size_t)(r0 + rr) * H + h) * DV + lane * 4) = o2;
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int kt = 0; kt < 16; ++kt) {
            *reinterpret_cast<float2*>(state_out + sbase + (size_t)(v0 + g) * D + kt * 8 + 2 * t) = make_float2(s[kt][0], s[kt][1]);
            *reinterpret_cast<float2*>(state_out + sbase + (size_t)(v0 + g + 8) * D + kt * 8 + 2 * t) = make_float2(s[kt][2], s[kt][3]);
        }
    }
}

}  // namespace
