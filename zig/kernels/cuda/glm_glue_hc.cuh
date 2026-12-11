// glue._hc_partial and glue._hc_finish by hand (hyper-connections' pre side, 4 streams of 4096).
#pragma once

#include "glm_pdl.cuh"

#include "glm_triton.cuh"

using namespace glm_triton;

// glue._hc_partial, block (4 rows, K block b) of 128 threads: a row's 24 dots and squares in Triton's fma order.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_hc_partial(
            const __nv_bfloat16* x, const __nv_bfloat16* fn, float* part, int64_t wide, int nb, int64_t rows) {
  glm_pdl::enter();
  constexpr int R = 4;
  __shared__ float smem[R][4];
  const int64_t r0 = (int64_t)blockIdx.x * R, b = blockIdx.y, kb = wide / nb;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, c = t & 15, m0 = (t >> 4) & 7;
  float acc[R][3] = {}, ss[R] = {};
  for (int64_t step = 0; step < kb / 128; ++step) {
    const int64_t base = b * kb + step * 128;
    float xv[R][8];
    for (int q = 0; q < R; ++q) {  // the 8 inputs in one 16-byte load (wide and kb are multiples of 128: aligned)
      uint4 u = make_uint4(0, 0, 0, 0);
      if (r0 + q < rows) u = *reinterpret_cast<const uint4*>(x + (r0 + q) * wide + base + c * 8);
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
      for (int j = 0; j < 8; ++j) xv[q][j] = bf(h[j]);
    }
    for (int i = 0; i < 3; ++i) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)(m0 + 8 * i) * wide + base + c * 8));
      const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&u);
      float w[8];
      for (int j = 0; j < 8; ++j) w[j] = bf(hw[j]);
      for (int q = 0; q < R; ++q) {
        float d = __fmul_rn(xv[q][1], w[1]);
        d = __fmaf_rn(xv[q][0], w[0], d);
        for (int j = 2; j < 8; ++j) d = __fmaf_rn(xv[q][j], w[j], d);
        for (int o = 8; o > 0; o >>= 1) d = d + __shfl_xor_sync(0xffffffffu, d, o);
        acc[q][i] = acc[q][i] + d;
      }
    }
    for (int q = 0; q < R; ++q) {
      const float xt = r0 + q < rows ? bf(x[(r0 + q) * wide + base + t]) : 0.0f;
      ss[q] = __fmaf_rn(xt, xt, ss[q]);
    }
  }
  for (int q = 0; q < R; ++q) {
    for (int o = 16; o > 0; o >>= 1) ss[q] += __shfl_xor_sync(0xffffffffu, ss[q], o);
    if (lane == 0) smem[q][warp] = ss[q];
  }
  __syncthreads();
  for (int q = 0; q < R; ++q) {
    if (r0 + q >= rows) break;
    float* out = part + ((r0 + q) * nb + b) * 32;
    if (c == 0)
      for (int i = 0; i < 3; ++i) out[m0 + 8 * i] = acc[q][i];
    if (t == 0) out[24] = (smem[q][0] + smem[q][2]) + (smem[q][1] + smem[q][3]);
  }
}

// The same for decode windows (16 blocks a row): 8 steps of 128 at once, a 128-thread group each; same ops, same order.
extern "C" __global__ void __launch_bounds__(1024)
    tf_glm_hc_partial8(const __nv_bfloat16* x, const __nv_bfloat16* fn, float* part, int64_t wide, int nb) {
  glm_pdl::enter();
  __shared__ float dots[8][24];
  __shared__ float smem[4];
  const int64_t r = blockIdx.x, b = blockIdx.y, kb = wide / nb;
  const int grp = threadIdx.x >> 7, t = threadIdx.x & 127, c = t & 15, m0 = (t >> 4) & 7;
  const int steps = static_cast<int>(kb / 128);
  if (grp < steps) {
    const int64_t base = b * kb + grp * 128;
    float xv[8];
    {
      const uint4 u = *reinterpret_cast<const uint4*>(x + r * wide + base + c * 8);
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&u);
      for (int j = 0; j < 8; ++j) xv[j] = bf(h[j]);
    }
    for (int i = 0; i < 3; ++i) {
      const uint4 u = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)(m0 + 8 * i) * wide + base + c * 8));
      const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(&u);
      float d = __fmul_rn(xv[1], bf(w[1]));
      d = __fmaf_rn(xv[0], bf(w[0]), d);
      for (int j = 2; j < 8; ++j) d = __fmaf_rn(xv[j], bf(w[j]), d);
      for (int o = 8; o > 0; o >>= 1) d = d + __shfl_xor_sync(0xffffffffu, d, o);
      if (c == 0) dots[grp][m0 + 8 * i] = d;
    }
  }
  if (grp == 0) {
    float ss = 0.0f;
    for (int s = 0; s < steps; ++s) {
      const float xt = bf(x[r * wide + b * kb + s * 128 + t]);
      ss = __fmaf_rn(xt, xt, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((t & 31) == 0) smem[t >> 5] = ss;
  }
  __syncthreads();
  float* out = part + (r * nb + b) * 32;
  if (threadIdx.x < 24) {
    float acc = 0.0f;
    for (int s = 0; s < steps; ++s) acc = acc + dots[s][threadIdx.x];
    out[threadIdx.x] = acc;
  } else if (threadIdx.x == 32) {
    out[24] = (smem[0] + smem[2]) + (smem[1] + smem[3]);
  }
}

// Multi-row decode hc_partial (1 <= rows <= 32): grid=(16, 3) = 48 CTAs (1 wave on GB10), reads fn ONCE across all rows.
extern "C" __global__ void __launch_bounds__(1024, 1)
    tf_glm_hc_partial_dec(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ fn,
                          float* __restrict__ part, int64_t wide, int nb, int rows) {
  glm_pdl::enter();
  __shared__ float dots[32][8][8];
  __shared__ float smem_ss[32][4];
  const int64_t b = blockIdx.x, kb = wide / nb;
  const int ig = blockIdx.y;
  const int grp = threadIdx.x >> 7, t = threadIdx.x & 127, c = t & 15, m0 = (t >> 4) & 7;
  const int steps = static_cast<int>(kb / 128);
  if (grp < steps) {
    const int64_t base = b * kb + grp * 128;
    const uint4 uw = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)(m0 + 8 * ig) * wide + base + c * 8));
    const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = bf(hw[j]);
    for (int r = 0; r < rows; ++r) {
      const uint4 ux = *reinterpret_cast<const uint4*>(x + (int64_t)r * wide + base + c * 8);
      const __nv_bfloat16* hx = reinterpret_cast<const __nv_bfloat16*>(&ux);
      float xv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) xv[j] = bf(hx[j]);
      float d = __fmul_rn(xv[1], w[1]);
      d = __fmaf_rn(xv[0], w[0], d);
#pragma unroll
      for (int j = 2; j < 8; ++j) d = __fmaf_rn(xv[j], w[j], d);
      for (int o = 8; o > 0; o >>= 1) d = d + __shfl_xor_sync(0xffffffffu, d, o);
      if (c == 0) dots[r][grp][m0] = d;
    }
  }
  if (ig == 0 && grp == 0) {
    for (int r = 0; r < rows; ++r) {
      float ss = 0.0f;
      for (int s = 0; s < steps; ++s) {
        const float xt = bf(x[(int64_t)r * wide + b * kb + s * 128 + t]);
        ss = __fmaf_rn(xt, xt, ss);
      }
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      if ((t & 31) == 0) smem_ss[r][t >> 5] = ss;
    }
  }
  __syncthreads();
  if (threadIdx.x < rows * 8) {
    const int r = threadIdx.x >> 3, m = threadIdx.x & 7;
    float acc = 0.0f;
    for (int s = 0; s < steps; ++s) acc = acc + dots[r][s][m];
    part[((int64_t)r * nb + b) * 32 + (m + 8 * ig)] = acc;
  } else if (ig == 0 && threadIdx.x >= 256 && threadIdx.x < 256 + rows) {
    const int r = threadIdx.x - 256;
    part[((int64_t)r * nb + b) * 32 + 24] = (smem_ss[r][0] + smem_ss[r][2]) + (smem_ss[r][1] + smem_ss[r][3]);
  }
}

namespace glm_hc {

// The Sinkhorn sums of 4: lanes (i, j) = (lane / 4 % 4, lane % 4), rows over j (xor 2, 1), columns over i (xor 8, 4).
__device__ __forceinline__ float row4(float v) {
  v = v + __shfl_xor_sync(0xffffffffu, v, 2);
  return v + __shfl_xor_sync(0xffffffffu, v, 1);
}
__device__ __forceinline__ float col4(float v) {
  v = v + __shfl_xor_sync(0xffffffffu, v, 8);
  return v + __shfl_xor_sync(0xffffffffu, v, 4);
}
__device__ __forceinline__ float sigmoid(float v) { return div_full(1.0f, exp_approx(0.0f - v) + 1.0f); }

// A thread's 8 norm weights of each half, loaded with its inputs: bf16 in one 16-byte load, float32 in two.
template <typename W>
struct Weights;
template <>
struct Weights<__nv_bfloat16> {
  uint4 u[2];
  __device__ __forceinline__ void load(const __nv_bfloat16* nw, int rep, int t) {
    u[rep] = __ldg(reinterpret_cast<const uint4*>(nw + rep * 2048 + t * 8));
  }
  __device__ __forceinline__ float at(int rep, int j) const {
    return bf(reinterpret_cast<const __nv_bfloat16*>(&u[rep])[j]);
  }
};
template <>
struct Weights<float> {
  float4 u[2][2];
  __device__ __forceinline__ void load(const float* nw, int rep, int t) {
    u[rep][0] = __ldg(reinterpret_cast<const float4*>(nw + rep * 2048 + t * 8));
    u[rep][1] = __ldg(reinterpret_cast<const float4*>(nw + rep * 2048 + t * 8 + 4));
  }
  __device__ __forceinline__ float at(int rep, int j) const {
    return reinterpret_cast<const float*>(&u[rep][0])[j];
  }
};

// glue._hc_finish, 256 threads a row (D 4096, 4 streams): warp 0 sums K blocks and Sinkhorn, then collapse, RMS-norm.
template <typename W>
__device__ __forceinline__ void finish(const __nv_bfloat16* x, const float* part, const float* base, const float* scale,
                                       const W* nw, __nv_bfloat16* out, float* xs, float* post, float* comb, float eps,
                                       float hc_eps, int nb, int iters) {
  constexpr int D = 4096, S = 4;
  __shared__ float smem[8];
  __shared__ float pre[4];
  const int64_t r = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31;
  // A thread's 8 inputs of each half are contiguous: one 16-byte load per stream and half, issued before Sinkhorn.
  const __nv_bfloat16* row = x + r * S * D;
  uint4 xu[2][S];
  Weights<W> wu;
  for (int rep = 0; rep < 2; ++rep) {
    for (int st = 0; st < S; ++st) xu[rep][st] = *reinterpret_cast<const uint4*>(row + st * D + rep * 2048 + t * 8);
    wu.load(nw, rep, t);
  }
  if (t < 32) {
    const float* p = part + r * nb * 32;
    float mix = 0.0f, ss = 0.0f;
    for (int b = 0; b < nb; ++b) {
      mix = mix + p[b * 32 + lane];
      ss = ss + p[b * 32 + 24];
    }
    const float rinv = div_full(1.0f, sqrt_approx(eps + div_full(ss, (float)(S * D))));
    mix = __fmul_rn(mix, rinv);
    const int k = lane & 3, idx = lane & 15;
    const float bpre = base[k], bpost = base[4 + k], bcomb = base[8 + idx];
    const float mpre = __shfl_sync(0xffffffffu, mix, k), mpost = __shfl_sync(0xffffffffu, mix, 4 + k);
    const float mcomb = __shfl_sync(0xffffffffu, mix, 8 + idx);
    const float pr = hc_eps + glm_hc::sigmoid(__fmaf_rn(mpre, scale[0], bpre));
    const float sp = glm_hc::sigmoid(__fmaf_rn(mpost, scale[1], bpost));
    const float cl = __fmaf_rn(mcomb, scale[2], bcomb);
    float cmax = fmaxf(cl, __shfl_xor_sync(0xffffffffu, cl, 2));
    cmax = fmaxf(cmax, __shfl_xor_sync(0xffffffffu, cmax, 1));
    const float ce = exp_approx(cl - cmax);
    float cm = fadd(hc_eps, div_full(ce, glm_hc::row4(ce)));  // ptxas: fma(rcp(sum), ce, hc_eps), as for Triton
    cm = div_full(cm, hc_eps + glm_hc::col4(cm));
    for (int it = 1; it < iters; ++it) {
      cm = div_full(cm, hc_eps + glm_hc::row4(cm));
      cm = div_full(cm, hc_eps + glm_hc::col4(cm));
    }
    if (lane < 4) {
      post[r * S + lane] = sp + sp;
      pre[lane] = pr;
    }
    if (lane < 16) comb[r * 16 + lane] = cm;
  }
  __syncthreads();
  const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
  float c[16];
  for (int k = 0; k < 16; ++k) {
    const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&xu[k / 8][0]);
    const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&xu[k / 8][1]);
    const __nv_bfloat16* h2 = reinterpret_cast<const __nv_bfloat16*>(&xu[k / 8][2]);
    const __nv_bfloat16* h3 = reinterpret_cast<const __nv_bfloat16*>(&xu[k / 8][3]);
    const float x0 = bf(h0[k % 8]), x1 = bf(h1[k % 8]), x2 = bf(h2[k % 8]), x3 = bf(h3[k % 8]);
    float m = k % 2 == 0 ? __fmaf_rn(p1, x1, __fmul_rn(p0, x0)) : __fmaf_rn(p0, x0, __fmul_rn(p1, x1));
    m = __fmaf_rn(p2, x2, m);
    c[k] = rbf(__fmaf_rn(p3, x3, m));
  }
  float acc = __fmaf_rn(c[0], c[0], __fmul_rn(c[1], c[1]));
  for (int k = 2; k < 16; ++k) acc = k % 2 == 0 ? __fmaf_rn(c[k], c[k], acc) : fadd(fmul(c[k], c[k]), acc);
  const float total = block_sum<8>(acc, smem);
  const float rinv = div_full(1.0f, sqrt_approx(eps + div_full(total, (float)D)));
  for (int rep = 0; rep < 2; ++rep) {
    float y[8];
    uint4 ou;
    __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
    for (int j = 0; j < 8; ++j) {
      const __nv_bfloat16 o = __float2bfloat16_rn(__fmul_rn(wu.at(rep, j), rbf(__fmul_rn(rinv, c[rep * 8 + j]))));
      oh[j] = o;
      y[j] = bf(o);
    }
    *reinterpret_cast<uint4*>(out + r * D + rep * 2048 + t * 8) = ou;
    float g = y[0] + y[1];
    for (int j = 2; j < 8; ++j) g = y[j] + g;
    for (int o = 4; o > 0; o >>= 1) g = g + __shfl_xor_sync(0xffffffffu, g, o);
    if ((t & 7) == 0) xs[r * (D / 64) + rep * 32 + t / 8] = g;
  }
}

}  // namespace glm_hc

extern "C" __global__ void __launch_bounds__(256)
    tf_glm_hc_finish(const __nv_bfloat16* x, const float* part, const float* base, const float* scale,
                     const __nv_bfloat16* nw, __nv_bfloat16* out, float* xs, float* post, float* comb, float eps,
                     float hc_eps, int nb, int iters) {
  glm_pdl::enter();
  glm_hc::finish(x, part, base, scale, nw, out, xs, post, comb, eps, hc_eps, nb, iters);
}

// FP4-Local's float32 post-attention norm weight: hc_finish's arithmetic, the weight read as float32.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_hc_finish_f32w(const __nv_bfloat16* x, const float* part, const float* base, const float* scale,
                          const float* nw, __nv_bfloat16* out, float* xs, float* post, float* comb, float eps,
                          float hc_eps, int nb, int iters) {
  glm_pdl::enter();
  glm_hc::finish(x, part, base, scale, nw, out, xs, post, comb, eps, hc_eps, nb, iters);
}

// Fused hc_post + hc_partial for TP=1 prefill (world==1, S=4, D=4096, nb=16): writes xout and computes
// all 4 K-blocks b = s*4 + blockIdx.y of 24 dots + sum-of-squares from shared memory (zero extra reads of x!).
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_hc_post_partial(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                           const float* __restrict__ g, const float* __restrict__ post, const float* __restrict__ comb,
                           const __nv_bfloat16* __restrict__ fn, float* __restrict__ part, int64_t d, int64_t rows) {
  glm_pdl::enter();
  constexpr int R = 4, S = 4, NB = 16, KB = 1024;
  const int64_t r0 = (int64_t)blockIdx.y * R, by = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t c = (by * 128 + t) * 8;
  const int c_dot = t & 15, m0 = (t >> 4) & 7;
  const int64_t wide = S * d;

  __shared__ __align__(16) __nv_bfloat16 xall[R][S][KB];  // 32 KiB
  __shared__ float smem_ss[R][S][4];

  for (int q = 0; q < R; ++q) {
    const int64_t r = r0 + q;
    if (r >= rows) break;
    float branch[8];
    glm_glue::ld8(g + r * d + c, branch);
    float xv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) glm_glue::ld8(x + r * S * d + s * d + c, xv[s]);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const float* cm = comb + r * 16 + s;
      const float c0 = cm[0], c1 = cm[4], c2 = cm[8], c3 = cm[12], p = post[r * 4 + s];
      uint4 ou;
      __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
      float ss_loc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float m = __fmul_rn(xv[1][j], c1);
        m = __fmaf_rn(xv[0][j], c0, m);
        m = __fmaf_rn(xv[2][j], c2, m);
        m = __fmaf_rn(xv[3][j], c3, m);
        const __nv_bfloat16 ov = __float2bfloat16_rn(__fmaf_rn(rbf(branch[j]), p, m));
        oh[j] = ov;
        const float f = bf(ov);
        ss_loc = __fmaf_rn(f, f, ss_loc);
      }
      *reinterpret_cast<uint4*>(xout + r * S * d + s * d + c) = ou;
      *reinterpret_cast<uint4*>(xall[q][s] + t * 8) = ou;
      for (int o = 16; o > 0; o >>= 1) ss_loc += __shfl_xor_sync(0xffffffffu, ss_loc, o);
      if (lane == 0) smem_ss[q][s][warp] = ss_loc;
    }
  }
  __syncthreads();
  if (t < R * S) {
    const int q = t >> 2, s = t & 3;
    if (r0 + q < rows) {
      part[((r0 + q) * NB + s * 4 + by) * 32 + 24] =
          (smem_ss[q][s][0] + smem_ss[q][s][2]) + (smem_ss[q][s][1] + smem_ss[q][s][3]);
    }
  }
  for (int s = 0; s < S; ++s) {
    const int64_t b = s * 4 + by;
    float acc[R][3] = {};
    for (int step = 0; step < KB / 128; ++step) {
      const int64_t base = b * KB + step * 128;
      float xf[R][8];
#pragma unroll
      for (int q = 0; q < R; ++q) {
        if (r0 + q < rows) {
          const uint4 ux = *reinterpret_cast<const uint4*>(xall[q][s] + step * 128 + c_dot * 8);
          const __nv_bfloat16* hx = reinterpret_cast<const __nv_bfloat16*>(&ux);
#pragma unroll
          for (int j = 0; j < 8; ++j) xf[q][j] = bf(hx[j]);
        }
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)(m0 + 8 * i) * wide + base + c_dot * 8));
        const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = bf(hw[j]);
#pragma unroll
        for (int q = 0; q < R; ++q) {
          float d0 = __fmul_rn(xf[q][1], wf[1]);
          d0 = __fmaf_rn(xf[q][0], wf[0], d0);
#pragma unroll
          for (int j = 2; j < 8; ++j) d0 = __fmaf_rn(xf[q][j], wf[j], d0);
          for (int o = 8; o > 0; o >>= 1) d0 = d0 + __shfl_xor_sync(0xffffffffu, d0, o);
          acc[q][i] = acc[q][i] + d0;
        }
      }
    }
    for (int q = 0; q < R; ++q) {
      if (r0 + q >= rows) break;
      float* out = part + ((r0 + q) * NB + b) * 32;
      if (c_dot == 0) {
        out[m0] = acc[q][0];
        out[m0 + 8] = acc[q][1];
        out[m0 + 16] = acc[q][2];
      }
    }
  }
}

// Fused combine_shared + hc_post + hc_partial for TP=1 MoE prefill (world==1, S=4, D=4096, nb=16):
// computes branch in registers from ey + sy + wts, eliminating b.gathered write+read (-2.75 GB/chunk, bit-identical).
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_hc_post_partial_combine(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                                   const void* __restrict__ ey, int y_f32, const float* __restrict__ sy,
                                   const float* __restrict__ wts, int slots,
                                   const float* __restrict__ post, const float* __restrict__ comb,
                                   const __nv_bfloat16* __restrict__ fn, float* __restrict__ part, int64_t d,
                                   int64_t rows) {
  glm_pdl::enter();
  constexpr int R = 4, S = 4, NB = 16, KB = 1024;
  const int64_t r0 = (int64_t)blockIdx.y * R, by = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int64_t c = (by * 128 + t) * 8;
  const int c_dot = t & 15, m0 = (t >> 4) & 7;
  const int64_t wide = S * d;

  __shared__ __align__(16) __nv_bfloat16 xall[R][S][KB];  // 32 KiB
  __shared__ float smem_ss[R][S][4];

  for (int q = 0; q < R; ++q) {
    const int64_t r = r0 + q;
    if (r >= rows) break;
    float branch[8] = {};
    for (int k = 0; k < slots - 1; ++k) {
      const int64_t i = (r * slots + k) * d + c;
      float v[8];
      if (y_f32)
        glm_glue::ld8(static_cast<const float*>(ey) + i, v);
      else
        glm_glue::ld8(static_cast<const __nv_bfloat16*>(ey) + i, v);
      const float w = wts[r * slots + k];
#pragma unroll
      for (int j = 0; j < 8; ++j) branch[j] = __fmaf_rn(v[j], w, branch[j]);
    }
    {
      float v[8];
      glm_glue::ld8(sy + r * d + c, v);
      const float w = wts[r * slots + (slots - 1)];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float sv = y_f32 ? v[j] : rbf(v[j]);
        branch[j] = __fmaf_rn(sv, w, branch[j]);
      }
    }
    float xv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) glm_glue::ld8(x + r * S * d + s * d + c, xv[s]);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const float* cm = comb + r * 16 + s;
      const float c0 = cm[0], c1 = cm[4], c2 = cm[8], c3 = cm[12], p = post[r * 4 + s];
      uint4 ou;
      __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
      float ss_loc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float m = __fmul_rn(xv[1][j], c1);
        m = __fmaf_rn(xv[0][j], c0, m);
        m = __fmaf_rn(xv[2][j], c2, m);
        m = __fmaf_rn(xv[3][j], c3, m);
        const __nv_bfloat16 ov = __float2bfloat16_rn(__fmaf_rn(rbf(branch[j]), p, m));
        oh[j] = ov;
        const float f = bf(ov);
        ss_loc = __fmaf_rn(f, f, ss_loc);
      }
      *reinterpret_cast<uint4*>(xout + r * S * d + s * d + c) = ou;
      *reinterpret_cast<uint4*>(xall[q][s] + t * 8) = ou;
      for (int o = 16; o > 0; o >>= 1) ss_loc += __shfl_xor_sync(0xffffffffu, ss_loc, o);
      if (lane == 0) smem_ss[q][s][warp] = ss_loc;
    }
  }
  __syncthreads();
  if (t < R * S) {
    const int q = t >> 2, s = t & 3;
    if (r0 + q < rows) {
      part[((r0 + q) * NB + s * 4 + by) * 32 + 24] =
          (smem_ss[q][s][0] + smem_ss[q][s][2]) + (smem_ss[q][s][1] + smem_ss[q][s][3]);
    }
  }
  for (int s = 0; s < S; ++s) {
    const int64_t b = s * 4 + by;
    float acc[R][3] = {};
    for (int step = 0; step < KB / 128; ++step) {
      const int64_t base = b * KB + step * 128;
      float xf[R][8];
#pragma unroll
      for (int q = 0; q < R; ++q) {
        if (r0 + q < rows) {
          const uint4 ux = *reinterpret_cast<const uint4*>(xall[q][s] + step * 128 + c_dot * 8);
          const __nv_bfloat16* hx = reinterpret_cast<const __nv_bfloat16*>(&ux);
#pragma unroll
          for (int j = 0; j < 8; ++j) xf[q][j] = bf(hx[j]);
        }
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const uint4 uw = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)(m0 + 8 * i) * wide + base + c_dot * 8));
        const __nv_bfloat16* hw = reinterpret_cast<const __nv_bfloat16*>(&uw);
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = bf(hw[j]);
#pragma unroll
        for (int q = 0; q < R; ++q) {
          float d0 = __fmul_rn(xf[q][1], wf[1]);
          d0 = __fmaf_rn(xf[q][0], wf[0], d0);
#pragma unroll
          for (int j = 2; j < 8; ++j) d0 = __fmaf_rn(xf[q][j], wf[j], d0);
          for (int o = 8; o > 0; o >>= 1) d0 = d0 + __shfl_xor_sync(0xffffffffu, d0, o);
          acc[q][i] = acc[q][i] + d0;
        }
      }
    }
    for (int q = 0; q < R; ++q) {
      if (r0 + q >= rows) break;
      float* out = part + ((r0 + q) * NB + b) * 32;
      if (c_dot == 0) {
        out[m0] = acc[q][0];
        out[m0 + 8] = acc[q][1];
        out[m0 + 16] = acc[q][2];
      }
    }
  }
}

__device__ __forceinline__ void hc_mma16816_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <bool COMBINE>
__device__ __forceinline__ void hc_post_partial_r16_mma_body(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
    const void* __restrict__ g_or_ey, int y_f32, const float* __restrict__ sy, const float* __restrict__ wts, int slots,
    const float* __restrict__ post, const float* __restrict__ comb,
    const __nv_bfloat16* __restrict__ fn, float* __restrict__ part, int64_t d, int64_t rows,
    int64_t g_rs = 0, int world = 1, const void* __restrict__ own_part = nullptr, int own_rank = -1) {
  using glm_glue::bf;
  using glm_glue::rbf;
  constexpr int R = 16, KB = 1024, NB = 16, S = 4;
  const int64_t by = blockIdx.x;
  const int64_t r0 = static_cast<int64_t>(blockIdx.y) * R;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int64_t wide = S * d;
  const int q_t = t >> 4, c_t = t & 15;
  __shared__ __align__(16) union {
    __nv_bfloat16 x_tile[S][R][128];
    float red_out[S][R][24];
  } su;
  __shared__ __align__(16) __nv_bfloat16 w_tile[S][24][128];
  float ss_acc[S] = {};
  const int ws = warp >> 1, wk = warp & 1;
  float acc[3][4] = {};
  for (int step = 0; step < KB / 128; ++step) {
    const int64_t c = by * KB + step * 128 + c_t * 8;
    const int64_t r = r0 + q_t;
    if (r < rows) {
      float branch[8] = {};
      if constexpr (COMBINE) {
        if (slots == 0) {
          if (sy != nullptr) glm_glue::ld8(sy + r * d + c, branch);
          const int4 a0 = *reinterpret_cast<const int4*>(static_cast<const int*>(g_or_ey) + r * d + c);
          const int4 a1 = *reinterpret_cast<const int4*>(static_cast<const int*>(g_or_ey) + r * d + c + 4);
          constexpr float INV_SCALE = 1.0f / 65536.0f;
          branch[0] += static_cast<float>(a0.x) * INV_SCALE;
          branch[1] += static_cast<float>(a0.y) * INV_SCALE;
          branch[2] += static_cast<float>(a0.z) * INV_SCALE;
          branch[3] += static_cast<float>(a0.w) * INV_SCALE;
          branch[4] += static_cast<float>(a1.x) * INV_SCALE;
          branch[5] += static_cast<float>(a1.y) * INV_SCALE;
          branch[6] += static_cast<float>(a1.z) * INV_SCALE;
          branch[7] += static_cast<float>(a1.w) * INV_SCALE;
        } else {
          for (int k = 0; k < slots - 1; ++k) {
            const int64_t i = (r * slots + k) * d + c;
            float v[8];
            if (y_f32)
              glm_glue::ld8(static_cast<const float*>(g_or_ey) + i, v);
            else
              glm_glue::ld8(static_cast<const __nv_bfloat16*>(g_or_ey) + i, v);
            const float w = wts[r * slots + k];
#pragma unroll
            for (int j = 0; j < 8; ++j) branch[j] = __fmaf_rn(v[j], w, branch[j]);
          }
          {
            float v[8];
            glm_glue::ld8(sy + r * d + c, v);
            const float w = wts[r * slots + (slots - 1)];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const float sv = y_f32 ? v[j] : rbf(v[j]);
              branch[j] = __fmaf_rn(sv, w, branch[j]);
            }
          }
        }
      } else {
        if (y_f32) {
          if (world > 1) {
            if (own_part != nullptr) {
              const float* base_g = static_cast<const float*>(g_or_ey);
              const float* own_f = static_cast<const float*>(own_part);
              const int64_t off = r * d + c;
              for (int k = 0; k < world; ++k) {
                float v[8];
                glm_glue::ld8((k == own_rank ? own_f : (base_g + static_cast<int64_t>(k) * g_rs)) + off, v);
#pragma unroll
                for (int j = 0; j < 8; ++j) branch[j] = (k == 0) ? v[j] : (branch[j] + v[j]);
              }
            } else {
              glm_glue::ranks8(static_cast<const float*>(g_or_ey), g_rs, r * d + c, world, branch);
            }
          } else {
            glm_glue::ld8(static_cast<const float*>(g_or_ey) + r * d + c, branch);
          }
        } else {
          if (world > 1) {
            const __nv_bfloat16* base_g = static_cast<const __nv_bfloat16*>(g_or_ey);
            const __nv_bfloat16* own_b = static_cast<const __nv_bfloat16*>(own_part);
            const int64_t off = r * d + c;
            for (int k = 0; k < world; ++k) {
              float v[8];
              glm_glue::ld8(((own_b != nullptr && k == own_rank) ? own_b : (base_g + static_cast<int64_t>(k) * g_rs)) + off, v);
#pragma unroll
              for (int j = 0; j < 8; ++j) branch[j] = (k == 0) ? v[j] : (branch[j] + v[j]);
            }
          } else {
            glm_glue::ld8(static_cast<const __nv_bfloat16*>(g_or_ey) + r * d + c, branch);
          }
        }
      }
      float xv[S][8];
#pragma unroll
      for (int s = 0; s < S; ++s) glm_glue::ld8(x + r * wide + s * d + c, xv[s]);
#pragma unroll
      for (int s = 0; s < S; ++s) {
        const float* cm = comb + r * 16 + s;
        const float c0 = cm[0], c1 = cm[4], c2 = cm[8], c3 = cm[12], p = post[r * 4 + s];
        uint4 ou;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float m = __fmul_rn(xv[1][j], c1);
          m = __fmaf_rn(xv[0][j], c0, m);
          m = __fmaf_rn(xv[2][j], c2, m);
          m = __fmaf_rn(xv[3][j], c3, m);
          const __nv_bfloat16 ov = __float2bfloat16_rn(__fmaf_rn(rbf(branch[j]), p, m));
          oh[j] = ov;
          const float f = bf(ov);
          ss_acc[s] = __fmaf_rn(f, f, ss_acc[s]);
        }
        *reinterpret_cast<uint4*>(xout + r * wide + s * d + c) = ou;
        *reinterpret_cast<uint4*>(su.x_tile[s][q_t] + ((c_t ^ (q_t & 7)) * 8)) = ou;
      }
    } else {
      uint4 z = make_uint4(0, 0, 0, 0);
#pragma unroll
      for (int s = 0; s < S; ++s)
        *reinterpret_cast<uint4*>(su.x_tile[s][q_t] + ((c_t ^ (q_t & 7)) * 8)) = z;
    }
    {
      const int64_t b = ws * 4 + by;
      const int64_t base = b * KB + step * 128;
      const int lt = t & 63;
      const int wr0 = lt >> 4, wc = lt & 15;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int wr = i * 4 + wr0;
        *reinterpret_cast<uint4*>(w_tile[ws][wr] + ((wc ^ (wr & 7)) * 8)) =
            __ldg(reinterpret_cast<const uint4*>(fn + static_cast<int64_t>(wr) * wide + base + wc * 8));
      }
    }
    __syncthreads();
    {
      const int k0 = wk * 64;
#pragma unroll
      for (int kk = 0; kk < 64; kk += 16) {
        const int row_a = lane & 15;
        const int ch_a = ((k0 + kk) >> 3) + (lane >> 4);
        uint32_t a[4];
        unsigned addr_a = static_cast<unsigned>(__cvta_generic_to_shared(&su.x_tile[ws][row_a][(ch_a ^ (row_a & 7)) * 8]));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr_a));
#pragma unroll
        for (int nt = 0; nt < 3; ++nt) {
          const int row_b = nt * 8 + (lane & 7);
          const int ch_b = ((k0 + kk) >> 3) + ((lane >> 3) & 1);
          uint32_t b2[2];
          unsigned addr_b = static_cast<unsigned>(__cvta_generic_to_shared(&w_tile[ws][row_b][(ch_b ^ (row_b & 7)) * 8]));
          asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                       : "=r"(b2[0]), "=r"(b2[1]) : "r"(addr_b));
          hc_mma16816_bf16(acc[nt], a, b2);
        }
      }
    }
    __syncthreads();
  }
  for (int s = 0; s < S; ++s) {
    float v = ss_acc[s];
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (c_t == 0 && r0 + q_t < rows) {
      part[((r0 + q_t) * NB + s * 4 + by) * 32 + 24] = v;
    }
  }
  const int g = lane >> 2, qt = lane & 3;
  if (wk == 1) {
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      su.red_out[ws][g][nt * 8 + qt * 2] = acc[nt][0];
      su.red_out[ws][g][nt * 8 + qt * 2 + 1] = acc[nt][1];
      su.red_out[ws][g + 8][nt * 8 + qt * 2] = acc[nt][2];
      su.red_out[ws][g + 8][nt * 8 + qt * 2 + 1] = acc[nt][3];
    }
  }
  __syncthreads();
  if (wk == 0) {
    const int64_t b = ws * 4 + by;
#pragma unroll
    for (int nt = 0; nt < 3; ++nt) {
      if (r0 + g < rows) {
        float* o0 = part + ((r0 + g) * NB + b) * 32;
        o0[nt * 8 + qt * 2] = acc[nt][0] + su.red_out[ws][g][nt * 8 + qt * 2];
        o0[nt * 8 + qt * 2 + 1] = acc[nt][1] + su.red_out[ws][g][nt * 8 + qt * 2 + 1];
      }
      if (r0 + g + 8 < rows) {
        float* o1 = part + ((r0 + g + 8) * NB + b) * 32;
        o1[nt * 8 + qt * 2] = acc[nt][2] + su.red_out[ws][g + 8][nt * 8 + qt * 2];
        o1[nt * 8 + qt * 2 + 1] = acc[nt][3] + su.red_out[ws][g + 8][nt * 8 + qt * 2 + 1];
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_hc_post_partial_mma(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                               const float* __restrict__ g, const float* __restrict__ post,
                               const float* __restrict__ comb, const __nv_bfloat16* __restrict__ fn,
                               float* __restrict__ part, int64_t d, int64_t rows) {
  glm_pdl::enter();
  hc_post_partial_r16_mma_body<false>(x, xout, g, 1, nullptr, nullptr, 0, post, comb, fn, part, d, rows);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_hc_post_partial_mma_tp(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                                  const float* __restrict__ g, const float* __restrict__ post,
                                  const float* __restrict__ comb, const __nv_bfloat16* __restrict__ fn,
                                  float* __restrict__ part, int64_t d, int64_t rows, int64_t g_rs, int world,
                                  const float* __restrict__ own_part, int own_rank) {
  glm_pdl::enter();
  hc_post_partial_r16_mma_body<false>(x, xout, g, 1, nullptr, nullptr, 0, post, comb, fn, part, d, rows, g_rs, world, own_part, own_rank);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_hc_post_partial_mma_tp_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                                       const __nv_bfloat16* __restrict__ g, const float* __restrict__ post,
                                       const float* __restrict__ comb, const __nv_bfloat16* __restrict__ fn,
                                       float* __restrict__ part, int64_t d, int64_t rows, int64_t g_rs, int world,
                                       const __nv_bfloat16* __restrict__ own_part, int own_rank) {
  glm_pdl::enter();
  hc_post_partial_r16_mma_body<false>(x, xout, g, 0, nullptr, nullptr, 0, post, comb, fn, part, d, rows, g_rs, world, own_part, own_rank);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_hc_post_partial_mma_bf16(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                                    const __nv_bfloat16* __restrict__ g, const float* __restrict__ post,
                                    const float* __restrict__ comb, const __nv_bfloat16* __restrict__ fn,
                                    float* __restrict__ part, int64_t d, int64_t rows) {
  glm_pdl::enter();
  hc_post_partial_r16_mma_body<false>(x, xout, g, 0, nullptr, nullptr, 0, post, comb, fn, part, d, rows);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_hc_post_partial_combine_mma(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ xout,
                                       const void* __restrict__ ey, int y_f32, const float* __restrict__ sy,
                                       const float* __restrict__ wts, int slots,
                                       const float* __restrict__ post, const float* __restrict__ comb,
                                       const __nv_bfloat16* __restrict__ fn, float* __restrict__ part,
                                       int64_t d, int64_t rows) {
  glm_pdl::enter();
  hc_post_partial_r16_mma_body<true>(x, xout, ey, y_f32, sy, wts, slots, post, comb, fn, part, d, rows);
}

// Fused TP>=2 decode hc_post + hc_partial for rows in [1..32], D=4096, S=4:
// 32 CTAs (128 disjoint cols each) x 256 threads (8 warps); updates x in-place with bit-identical hc_post,
// preloads fn once per CTA (2x3 uint4), and writes 32 column-block partials into part[rows][32][32].
// Row-count invariant: every row's reduction depends only on its own 32 column blocks.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_hc_post_partial_dec32(
        __nv_bfloat16* __restrict__ x,
        const float* __restrict__ g,
        const float* __restrict__ prev_post,
        const float* __restrict__ prev_comb,
        const __nv_bfloat16* __restrict__ fn,
        float* __restrict__ part,
        int rows, int world) {
  glm_pdl::enter();
  constexpr int D = 4096, S = 4, CB = 128, NCB = 32;
  const int cb = blockIdx.x;
  const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
  const int64_t wide = S * D;
  const int64_t g_rs = (int64_t)rows * D;

  __shared__ __align__(16) __nv_bfloat16 x_sh[16][S][CB];
  __shared__ float ss_sh[16];

  const int r_in = t >> 4, c8 = t & 15;
  const int64_t col = (int64_t)cb * CB + c8 * 8;
  const int n_batches = (rows + 15) >> 4;

  const int s_l = lane >> 3;
  const int c16_l = (lane & 7) * 16;
  const int64_t fn_col0 = (int64_t)s_l * D + (int64_t)cb * CB + c16_l;
  uint4 fw0[3], fw1[3];
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    const int m = warp + 8 * i;
    fw0[i] = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)m * wide + fn_col0));
    fw1[i] = __ldg(reinterpret_cast<const uint4*>(fn + (int64_t)m * wide + fn_col0 + 8));
  }

  for (int bi = 0; bi < n_batches; ++bi) {
    const int r0 = bi * 16;
    const int nr = (rows - r0) < 16 ? (rows - r0) : 16;
    if (r_in < nr) {
      const int r = r0 + r_in;
      float branch[8];
      glm_glue::ranks8(g, g_rs, (int64_t)r * D + col, world, branch);
      float xv[S][8];
#pragma unroll
      for (int s = 0; s < S; ++s) glm_glue::ld8(x + (int64_t)r * wide + s * D + col, xv[s]);
      float r_ss = 0.0f;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        const float* cm = prev_comb + (int64_t)r * 16 + s;
        const float c0 = cm[0], c1 = cm[4], c2 = cm[8], c3 = cm[12], p = prev_post[(int64_t)r * 4 + s];
        uint4 ou;
        __nv_bfloat16* oh = reinterpret_cast<__nv_bfloat16*>(&ou);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float m = __fmul_rn(xv[1][j], c1);
          m = __fmaf_rn(xv[0][j], c0, m);
          m = __fmaf_rn(xv[2][j], c2, m);
          m = __fmaf_rn(xv[3][j], c3, m);
          const __nv_bfloat16 ov = __float2bfloat16_rn(__fmaf_rn(rbf(branch[j]), p, m));
          oh[j] = ov;
          const float fv = bf(ov);
          r_ss = __fmaf_rn(fv, fv, r_ss);
        }
        *reinterpret_cast<uint4*>(x + (int64_t)r * wide + s * D + col) = ou;
        *reinterpret_cast<uint4*>(x_sh[r_in][s] + c8 * 8) = ou;
      }
      const unsigned m16 = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
      r_ss += __shfl_xor_sync(m16, r_ss, 8);
      r_ss += __shfl_xor_sync(m16, r_ss, 4);
      r_ss += __shfl_xor_sync(m16, r_ss, 2);
      r_ss += __shfl_xor_sync(m16, r_ss, 1);
      if (c8 == 0) ss_sh[r_in] = r_ss;
    }
    __syncthreads();
    for (int q = 0; q < nr; ++q) {
      const int r = r0 + q;
      const uint4 ux0 = *reinterpret_cast<const uint4*>(x_sh[q][s_l] + c16_l);
      const uint4 ux1 = *reinterpret_cast<const uint4*>(x_sh[q][s_l] + c16_l + 8);
      const __nv_bfloat16* hx0 = reinterpret_cast<const __nv_bfloat16*>(&ux0);
      const __nv_bfloat16* hx1 = reinterpret_cast<const __nv_bfloat16*>(&ux1);
      float xv0[8], xv1[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        xv0[j] = bf(hx0[j]);
        xv1[j] = bf(hx1[j]);
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const __nv_bfloat16* hw0 = reinterpret_cast<const __nv_bfloat16*>(&fw0[i]);
        const __nv_bfloat16* hw1 = reinterpret_cast<const __nv_bfloat16*>(&fw1[i]);
        float d0 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d0 = __fmaf_rn(xv0[j], bf(hw0[j]), d0);
#pragma unroll
        for (int j = 0; j < 8; ++j) d0 = __fmaf_rn(xv1[j], bf(hw1[j]), d0);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        if (lane == 0) part[((int64_t)r * NCB + cb) * 32 + (warp + 8 * i)] = d0;
      }
    }
    if (t < nr) part[((int64_t)(r0 + t) * NCB + cb) * 32 + 24] = ss_sh[t];
    if (bi + 1 < n_batches) __syncthreads();
  }
}
