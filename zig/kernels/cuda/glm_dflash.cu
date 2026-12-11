// DFlash2 drafter kernels (ours, after z-lab/dflash, MIT): taps, norms+rope, convs, SwiGLU, ring and block attention.

#include <cuda_bf16.h>
#include <stdint.h>
#include "glm_pdl.cuh"
#include "common/cp_async.cuh"

namespace {
constexpr int D = 4096;
constexpr int HD = 128;
constexpr int KVH = 8;
constexpr int QH = 32;
constexpr int KVW = KVH * HD;  // 1024
constexpr int WIN = 2048;      // the sliding window (and the ring's slots)
constexpr int BLOCK = 8;
constexpr int GROUP = 16;  // channels sharing one dynamic tap weight
constexpr int GROUPS = D / GROUP;
constexpr int CH = 16;  // key chunks of the chunked attention (df_attn_part: a block a kv head and chunk)

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

// The ring of one layer: K then V, [WIN][KVW] each, layers one after another.
__device__ __forceinline__ __nv_bfloat16* ringK(uint64_t base, int layer) {
    return reinterpret_cast<__nv_bfloat16*>(base) + (long long)layer * 2 * WIN * KVW;
}
__device__ __forceinline__ __nv_bfloat16* ringV(uint64_t base, int layer) { return ringK(base, layer) + (long long)WIN * KVW; }

// Qwen3's per-head RMSNorm then rotate-half RoPE of one head (64 threads: dims d and d + 64), in place or to out.
__device__ __forceinline__ void normRope(const __nv_bfloat16* x, const __nv_bfloat16* w, float eps, long long pos, float theta,
                                         __nv_bfloat16* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / HD + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float inv = powf(theta, -(float)(2 * d) / HD);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}
}  // namespace

// A target layer's residual, its 4 streams' mean (TF_GLM_DFLASH2_TAP=s0: stream 0), into column block ``slot``.
extern "C" __global__ void df_tap(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int slot, int mode) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* xr = x + (long long)r * 4 * D;
    __nv_bfloat16* o = out + (long long)r * 5 * D + (long long)slot * D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
        if (mode == 1) {
            o[d] = xr[d];
            continue;
        }
        const float a = ((bf(xr[d]) + bf(xr[D + d])) + bf(xr[2 * D + d])) + bf(xr[3 * D + d]);
        o[d] = tobf(a / 4.0f);
    }
}

// The block's queries (fused qkv, stride ldq) normed and rotated at pos[r] into q, keys into kb, values into vb.
extern "C" __global__ void df_block_qkv(const __nv_bfloat16* __restrict__ qkv, int ldq, const __nv_bfloat16* __restrict__ qn,
                                        const __nv_bfloat16* __restrict__ kn, const int* __restrict__ pos, float eps, float theta,
                                        __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ kb, __nv_bfloat16* __restrict__ vb) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    const __nv_bfloat16* row = qkv + (long long)r * ldq;
    if (h < QH) {
        normRope(row + h * HD, qn, eps, pos[r], theta, q + (long long)r * QH * HD + h * HD, red);
    } else {
        const int kh = h - QH;
        normRope(row + QH * HD + kh * HD, kn, eps, pos[r], theta, kb + (long long)r * KVW + kh * HD, red);
        const __nv_bfloat16* v = row + QH * HD + KVW + kh * HD;
        __nv_bfloat16* vo = vb + (long long)r * KVW + kh * HD;
        vo[threadIdx.x] = v[threadIdx.x];
        vo[threadIdx.x + 64] = v[threadIdx.x + 64];
    }
}

// Context rows' keys and values (k | v) normed, rotated at pos[r], into rings[r] at slot pos % WIN of ``layer``.
extern "C" __global__ void df_ctx_kv(const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ kn,
                                     const long long* __restrict__ pos, const uint64_t* __restrict__ rings, int layer, float eps,
                                     float theta) {
    glm_pdl::enter();
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    const long long p = pos[r];
    const int slot = (int)(p % WIN);
    const __nv_bfloat16* row = kv + (long long)r * 2 * KVW;
    normRope(row + kh * HD, kn, eps, p, theta, ringK(rings[r], layer) + (long long)slot * KVW + kh * HD, red);
    __nv_bfloat16* vo = ringV(rings[r], layer) + (long long)slot * KVW + kh * HD;
    vo[threadIdx.x] = row[KVW + kh * HD + threadIdx.x];
    vo[threadIdx.x + 64] = row[KVW + kh * HD + threadIdx.x + 64];
}

// Two-tap dynamic causal conv over a block: y[t] = sum_o (base[o] + dyn[t][o][c / 16]) * z[t - o]; add or store.
// When gs != nullptr, also emits the 64-channel group sums of the stored bf16 outputs (fusing df_gsum).
extern "C" __global__ void df_conv(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
                                   const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out, int add,
                                   float* __restrict__ gs) {
    glm_pdl::enter();
    const int r = blockIdx.x, t = r % BLOCK;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
        const int g64 = blockIdx.y * 16 + w * 2 + kg;
        const int c0 = g64 * 64 + lane;
        const int c1 = c0 + 32;
        const int grp0 = c0 / GROUP, grp1 = c1 / GROUP;
        float y0 = (bf(base[c0]) + bf(dr[grp0])) * bf(z[(long long)r * D + c0]);
        float y1 = (bf(base[c1]) + bf(dr[grp1])) * bf(z[(long long)r * D + c1]);
        if (t > 0) {
            y0 += (bf(base[D + c0]) + bf(dr[GROUPS + grp0])) * bf(z[(long long)(r - 1) * D + c0]);
            y1 += (bf(base[D + c1]) + bf(dr[GROUPS + grp1])) * bf(z[(long long)(r - 1) * D + c1]);
        }
        __nv_bfloat16* o0 = out + (long long)r * D + c0;
        __nv_bfloat16* o1 = out + (long long)r * D + c1;
        const __nv_bfloat16 v0 = add ? tobf(bf(*o0) + bf(tobf(y0))) : tobf(y0);
        const __nv_bfloat16 v1 = add ? tobf(bf(*o1) + bf(tobf(y1))) : tobf(y1);
        *o0 = v0;
        *o1 = v1;
        if (gs != nullptr) {
            float s = bf(v0) + bf(v1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) gs[(long long)r * (D / 64) + g64] = s;
        }
    }
}

// SwiGLU over [gate | up] rows (width F each): bf16(bf16(silu(g)) * u). grid (R, ceil(F / 1024)), 256 threads.
// When gs != nullptr, also emits the 64-channel group sums of the stored bf16 outputs (fusing df_gsum).
extern "C" __global__ void df_swiglu(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int F,
                                     float* __restrict__ gs) {
    glm_pdl::enter();
    const int r = blockIdx.x;
    const __nv_bfloat16* g = gu + (long long)r * 2 * F;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int kg = 0; kg < 2; ++kg) {
        const int g64 = blockIdx.y * 16 + w * 2 + kg;
        const int c0 = g64 * 64 + lane;
        if (c0 >= F) continue;
        const int c1 = c0 + 32;
        const float x0 = bf(g[c0]);
        const float s0 = bf(tobf(x0 / (1.0f + expf(-x0))));
        const __nv_bfloat16 v0 = tobf(s0 * bf(g[F + c0]));
        out[(long long)r * F + c0] = v0;
        float sum = bf(v0);
        if (c1 < F) {
            const float x1 = bf(g[c1]);
            const float s1 = bf(tobf(x1 / (1.0f + expf(-x1))));
            const __nv_bfloat16 v1 = tobf(s1 * bf(g[F + c1]));
            out[(long long)r * F + c1] = v1;
            sum += bf(v1);
        }
        if (gs != nullptr) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
            if (lane == 0) gs[(long long)r * (F / 64) + g64] = sum;
        }
    }
}

// Each block's 8 rows attend to their ring's window (max(from, p - 2047) .. start - 1) and all 8 block keys.
extern "C" __global__ void __launch_bounds__(256) df_attn(const __nv_bfloat16* q, const __nv_bfloat16* kb,
                                                          const __nv_bfloat16* vb, const uint64_t* rings,
                                                          const long long* starts, const long long* froms,
                                                          int layer, float scale, __nv_bfloat16* __restrict__ o,
                                                          float* __restrict__ gs) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    const long long n_ctx = start > lo ? start - lo : 0;
    for (long long n = 0; n < n_ctx + BLOCK; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int h = 0; h < 4; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    for (int h = 0; h < 4; ++h) {
        __nv_bfloat16* oh = o + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        const float inv = 1.0f / l[h];
        float s0 = 0.f;
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16 b = tobf(acc[h][i] * inv);
            oh[i] = b;
            s0 += bf(b);
        }
        if (gs != nullptr) {
            // Two 64-element groups per 128-dim head: lanes 0..15 (group 0) and 16..31 (group 1)
            for (int off = 8; off > 0; off >>= 1) s0 += __shfl_xor_sync(0xffffffffu, s0, off);
            if ((lane & 15) == 0) gs[(long long)r * (QH * HD / 64) + (kh * 4 + h) * 2 + (lane >> 4)] = s0;
        }
    }
}

// df_attn split over nch (1..CH) key chunks (running max, sum, fp32 output), merged by df_attn_merge.
// SMEM-tiled double-buffered cp.async K/V sharing across all BLOCK=8 warps (8 KiB SMEM, high occupancy, bit-exact).
extern "C" __global__ void __launch_bounds__(256) df_attn_part(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
        const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings, const long long* __restrict__ starts,
        const long long* __restrict__ froms, int layer, float scale, float* __restrict__ pm, float* __restrict__ pl,
        float* __restrict__ pacc, int nch) {
    glm_pdl::enter();
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], from = froms[s];
    long long lo_min = start - (WIN - 1);
    if (lo_min < from) lo_min = from;
    if (lo_min < 0) lo_min = 0;
    long long lo_j = start + j - (WIN - 1);
    if (lo_j < from) lo_j = from;
    if (lo_j < 0) lo_j = 0;
    const long long n_ctx = start > lo_min ? start - lo_min : 0;
    const long long T = n_ctx + BLOCK, L = (T + nch - 1) / nch;
    const long long n0 = (long long)c * L, n1 = n0 + L < T ? n0 + L : T;
    __shared__ __align__(16) __nv_bfloat16 ks[2][BLOCK][HD];
    __shared__ __align__(16) __nv_bfloat16 vs[2][BLOCK][HD];
    float qv[4][4], m[4], l[4], acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint2 qv2 = *reinterpret_cast<const uint2*>(q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4);
        const __nv_bfloat16* qh = reinterpret_cast<const __nv_bfloat16*>(&qv2);
#pragma unroll
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    auto stage = [&](int buf, long long nb) {
        const int cnt = (int)((n1 - nb) < BLOCK ? (n1 - nb) : BLOCK);
        if (j < cnt) {
            const long long n = nb + j;
            const bool is_v = lane >= 16;
            const int col8 = (lane & 15) * 8;
            const __nv_bfloat16* src;
            if (n < n_ctx) {
                const int slot = (int)((lo_min + n) % WIN);
                src = (is_v ? V : K) + (long long)slot * KVW + kh * HD + col8;
            } else {
                const long long rb = (long long)s * BLOCK + (n - n_ctx);
                src = (is_v ? vb : kb) + rb * KVW + kh * HD + col8;
            }
            tf_common::cp16(is_v ? &vs[buf][j][col8] : &ks[buf][j][col8], src);
        }
        tf_common::cp_commit();
    };
    const long long ntiles = (n1 > n0) ? (n1 - n0 + BLOCK - 1) / BLOCK : 0;
    if (ntiles > 0) stage(0, n0);
    for (long long ti = 0; ti < ntiles; ++ti) {
        const long long nb = n0 + ti * BLOCK;
        const int cnt = (int)((n1 - nb) < BLOCK ? (n1 - nb) : BLOCK);
        if (ti + 1 < ntiles) {
            stage((ti + 1) & 1, nb + BLOCK);
            tf_common::cp_wait<1>();
        } else {
            tf_common::cp_wait<0>();
        }
        __syncthreads();
        const int buf = ti & 1;
        for (int t = 0; t < cnt; ++t) {
            const long long kpos = lo_min + nb + t;
            if (kpos < lo_j) continue;
            const uint2 kv2 = *reinterpret_cast<const uint2*>(&ks[buf][t][lane * 4]);
            const uint2 vv2 = *reinterpret_cast<const uint2*>(&vs[buf][t][lane * 4]);
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv2);
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vv2);
            float kf[4], vf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                kf[i] = bf(kp[i]);
                vf[i] = bf(vp[i]);
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
                for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
                const float mn = fmaxf(m[h], d);
                const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
                l[h] = l[h] * corr + pe;
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
                m[h] = mn;
            }
        }
        __syncthreads();
    }
    for (int h = 0; h < 4; ++h) {
        const long long at = ((long long)r * QH + kh * 4 + h) * CH + c;
        float* pa = pacc + at * HD + lane * 4;
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];   // -inf with l = 0 for a chunk past the row's keys: the merge weighs it 0
            pl[at] = l[h];
        }
    }
}

// The chunks' partials of row r, head h into o[r][h] (bf16). grid (R, QH), 128 threads (a thread a dim).
// When gs != nullptr, also emits the two 64-channel group sums for head h (fusing df_gsum).
extern "C" __global__ void df_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                         __nv_bfloat16* __restrict__ o, float* __restrict__ gs, int nch) {
    glm_pdl::enter();
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long long base = ((long long)r * QH + h) * CH;
    float m = -INFINITY;
    for (int c = 0; c < nch; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.f, a = 0.f;
    for (int c = 0; c < nch; ++c) {
        const float w = __expf(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * HD + d] * w;
    }
    const __nv_bfloat16 ov = tobf(a / l);
    o[(long long)r * QH * HD + h * HD + d] = ov;
    if (gs != nullptr) {
        __shared__ float wsum[4];
        float s = bf(ov);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
        if ((d & 31) == 0) wsum[d >> 5] = s;
        __syncthreads();
        if (d == 0) gs[(long long)r * (QH * HD / 64) + h * 2] = wsum[0] + wsum[1];
        if (d == 64) gs[(long long)r * (QH * HD / 64) + h * 2 + 1] = wsum[2] + wsum[3];
    }
}

// x += y (bf16 rows of D). grid (R, D / 1024), 256 threads.
extern "C" __global__ void df_add(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x)
        x[r * D + c] = tobf(bf(x[r * D + c]) + bf(y[r * D + c]));
}

// The split down's fp32 partials g[world][R][D] summed in rank order into bf16 out[R][D] (grid (R, D / 1024)).
extern "C" __global__ void df_sumn(const float* __restrict__ g, __nv_bfloat16* __restrict__ out, int R, int world) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const long long i = r * D + c;
        float s = g[i];
        for (int k = 1; k < world; ++k) s += g[(long long)k * R * D + i];
        out[i] = tobf(s);
    }
}

// The Q4 split down's bf16 partials g[world][R][D] summed in fp32 in rank order into bf16 out[R][D] (grid (R, D / 1024)).
extern "C" __global__ void df_sumn_bf16(const __nv_bfloat16* __restrict__ g, __nv_bfloat16* __restrict__ out, int R, int world) {
    glm_pdl::enter();
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const long long i = r * D + c;
        float s = bf(g[i]);
        for (int k = 1; k < world; ++k) s += bf(g[(long long)k * R * D + i]);
        out[i] = tobf(s);
    }
}

// A rank's 16 largest logits a head row as global ids and fp32 values: per-chunk part, then merge; ties keep low id.
namespace {
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// The block's best (value, index) of sv/si [n] (256 threads), the winner's slot cleared to -inf.
__device__ void takeBest(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}
}  // namespace

// Register-resident top-16 over CHUNK_COLS=4096 (16 elements/thread, 96 B SMEM): bit-identical to takeBest.
extern "C" __global__ void __launch_bounds__(256) df_top16_part(const __nv_bfloat16* __restrict__ logits, int cols, int offset,
                                                                float* __restrict__ pv, int* __restrict__ pi) {
    glm_pdl::enter();
    __shared__ float rv[8];
    __shared__ int ri[8];
    __shared__ int s_win;
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const __nv_bfloat16* row = logits + (long long)r * cols + c0;
    float vals[16];
    int idxs[16];
    if (n == CHUNK_COLS && ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u)) {
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        const uint4 v0 = r4[tid];
        const uint4 v1 = r4[tid + 256];
        const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&v0);
        const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&v1);
        const int b0 = offset + c0 + tid * 8;
        const int b1 = offset + c0 + (tid + 256) * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = bf(h0[k]);
            idxs[k] = b0 + k;
            vals[8 + k] = bf(h1[k]);
            idxs[8 + k] = b1 + k;
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int j0 = tid * 8 + k;
            const int j1 = (tid + 256) * 8 + k;
            vals[k] = j0 < n ? bf(row[j0]) : -INFINITY;
            idxs[k] = offset + c0 + j0;
            vals[8 + k] = j1 < n ? bf(row[j1]) : -INFINITY;
            idxs[8 + k] = offset + c0 + j1;
        }
    }
    float bv = -INFINITY;
    int bi = 0x7fffffff, bk = -1;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (better(vals[k], idxs[k], bv, bi)) { bv = vals[k]; bi = idxs[k]; bk = k; }
    }
    const long long base = ((long long)r * gridDim.y + blockIdx.y) * TOP;
    for (int t = 0; t < TOP; ++t) {
        float wv = bv;
        int wi = bi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, wi, o);
            if (better(ov, oi, wv, wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { rv[w] = wv; ri[w] = wi; }
        __syncthreads();
        if (tid == 0) {
            int best = 0;
            for (int k = 1; k < 8; ++k)
                if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
            pv[base + t] = rv[best];
            pi[base + t] = ri[best];
            s_win = ri[best];
        }
        __syncthreads();
        if (bi == s_win && bk >= 0) {
            vals[bk] = -INFINITY;
            bv = -INFINITY;
            bi = 0x7fffffff;
            bk = -1;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (better(vals[k], idxs[k], bv, bi)) { bv = vals[k]; bi = idxs[k]; bk = k; }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) df_top16_merge(const float* __restrict__ pv, const int* __restrict__ pi, int chunks,
                                                                 int* __restrict__ out) {
    glm_pdl::enter();
    __shared__ float sv[64 * TOP];
    __shared__ int si[64 * TOP];
    __shared__ float rv[8];
    __shared__ int ri[16];
    __shared__ float ov[TOP];
    __shared__ int oi[TOP];
    const int r = blockIdx.x, n = chunks * TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(long long)r * n + j];
        si[j] = pi[(long long)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, ov + t, oi + t);
    if (threadIdx.x < TOP) {
        out[r * 2 * TOP + threadIdx.x] = oi[threadIdx.x];
        out[r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
    }
}

// Bitonic merge of existing chunks*16 (608) chunk-top candidates to top-128 for t=2..4 (zero extra logit reads).
// Grid: S * 3 (b = s * 3 + k -> row r = s * 7 + 1 + k on world==1), Block: 512 threads, 8 KiB SMEM.
extern "C" __global__ void __launch_bounds__(512) df_top128_merge(const float* __restrict__ pv, const int* __restrict__ pi,
                                                                  int chunks, int* __restrict__ out128) {
    glm_pdl::enter();
    __shared__ float sv[1024];
    __shared__ int si[1024];
    const int b = blockIdx.x;
    const int s = b / 3, k = b % 3;
    const int r = s * 7 + 1 + k;
    const int n = chunks * TOP;
    const int tid = threadIdx.x;
    const float* pvr = pv + (long long)r * n;
    const int* pir = pi + (long long)r * n;
    sv[tid] = (tid < n) ? pvr[tid] : -INFINITY;
    si[tid] = (tid < n) ? pir[tid] : 0x7fffffff;
    sv[tid + 512] = (tid + 512 < n) ? pvr[tid + 512] : -INFINITY;
    si[tid + 512] = (tid + 512 < n) ? pir[tid + 512] : 0x7fffffff;
    __syncthreads();
    for (int size = 2; size <= 1024; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos = (tid / stride) * (stride * 2) + (tid % stride);
            const int partner = pos + stride;
            const bool desc = ((pos & size) == 0);
            const float va = sv[pos], vb = sv[partner];
            const int ia = si[pos], ib = si[partner];
            const bool a_better = better(va, ia, vb, ib);
            if (desc ? !a_better : a_better) {
                sv[pos] = vb;
                si[pos] = ib;
                sv[partner] = va;
                si[partner] = ia;
            }
            __syncthreads();
        }
    }
    if (tid < 128) {
        out128[b * 256 + tid] = si[tid];
        out128[b * 256 + 128 + tid] = __float_as_int(sv[tid]);
    }
}

// A row's sums over each 64-column group (qmm's xs for a 4-bit linear's input), fp32 [rows][k / 64].
extern "C" __global__ void df_gsum(const __nv_bfloat16* __restrict__ x, int ldx, int k, float* __restrict__ xs) {
    glm_pdl::enter();
    const int r = blockIdx.x, groups = k / 64;
    const __nv_bfloat16* xr = x + (long long)r * ldx;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const uint4* p4 = reinterpret_cast<const uint4*>(xr + g * 64);
        float s = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 v4 = p4[u];
            const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v4);
#pragma unroll
            for (int j = 0; j < 8; ++j) s += bf(h[j]);
        }
        xs[(long long)r * groups + g] = s;
    }
}
