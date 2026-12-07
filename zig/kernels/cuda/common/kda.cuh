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
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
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
        const float4 sv = *reinterpret_cast<const float4*>(state_in + sbase + (size_t)(warp * 4 + j) * DK + lane * 4);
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
        for (int j = 0; j < 4; ++j)
            *reinterpret_cast<float4*>(state_out + sbase + (size_t)(warp * 4 + j) * DK + lane * 4) =
                make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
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

}  // namespace
