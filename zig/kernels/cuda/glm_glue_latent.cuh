// latent.py's BF16 absorb, expand and cache write by hand (the MLA layers' 512-wide latent, 256-wide heads).
#pragma once

#include "glm_pdl.cuh"

#include "glm_triton.cuh"
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"

using namespace glm_triton;

// latent._absorb_q(_rows), block (head, 32 latent columns, row block) of 128 threads; rows per block change no bits.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_absorb_q(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa, int64_t rows, int64_t heads,
                    int64_t rb) {
  glm_pdl::enter();
  constexpr int D = 256, LW = 512;
  __shared__ float smem[128];
  const int t = threadIdx.x, k0 = t >> 2, nq = t & 3, warp = t >> 5;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 32 + nq * 8, r0 = blockIdx.z * rb;
  float w[8][8];
  for (int rep = 0; rep < 8; ++rep)
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(wk[(h * D + k0 + 32 * rep) * LW + n0 + j]);
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float qv[8];
    for (int rep = 0; rep < 8; ++rep) qv[rep] = bf(q[(r * heads + h) * D + k0 + 32 * rep]);
    for (int j = 0; j < 8; ++j) {
      float a = fmul(w[1][j], qv[1]);
      a = __fmaf_rn(w[0][j], qv[0], a);
      for (int rep = 2; rep < 8; ++rep) a = __fmaf_rn(w[rep][j], qv[rep], a);
      for (int o = 16; o >= 4; o >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, o);
      if ((t & 28) == 0) smem[(nq * 8 + j) * 4 + warp] = a;
    }
    __syncthreads();
    float v = smem[t];
    v = v + __shfl_xor_sync(0xffffffffu, v, 2);
    v = v + __shfl_xor_sync(0xffffffffu, v, 1);
    if ((t & 3) == 0) qa[(r * heads + h) * LW + (int64_t)blockIdx.y * 32 + t / 4] = __float2bfloat16_rn(v);
    __syncthreads();
  }
}

// latent._expand_v(_rows), block (head, 16 outputs, row block) of 128 threads: o . wv by fma, lanes xor 16 .. 1.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_expand_v(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out, int64_t rows,
                    int64_t heads, int64_t rb) {
  glm_pdl::enter();
  constexpr int DV = 256, LW = 512;
  __shared__ float smem[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, kb = (warp & 1) * 256 + lane * 8, nb = warp >> 1;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 16, r0 = blockIdx.z * rb;
  float w[8][8];
  for (int rep = 0; rep < 8; ++rep)
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(wv[(h * DV + n0 + nb + 2 * rep) * LW + kb + j]);
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float o[8];
    for (int j = 0; j < 8; ++j) o[j] = bf(ol[(r * heads + h) * LW + kb + j]);
    for (int rep = 0; rep < 8; ++rep) {
      float a = fmul(w[rep][1], o[1]);
      a = __fmaf_rn(w[rep][0], o[0], a);
      for (int j = 2; j < 8; ++j) a = __fmaf_rn(w[rep][j], o[j], a);
      for (int s = 16; s > 0; s >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, s);
      if (lane == 0) smem[(nb + 2 * rep) * 2 + (warp & 1)] = a;
    }
    __syncthreads();
    if (t < 32) {
      float v = smem[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 1) == 0) out[(r * heads + h) * DV + n0 + t / 2] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

// Vectorized coalesced 64-col/CTA (128B full-cache-line) decode absorb_q: 256 threads, grid=(heads, 8, rb_blocks).
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_absorb_q_vec(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ wk,
                        __nv_bfloat16* __restrict__ qa, int64_t rows, int64_t heads, int64_t rb) {
  glm_pdl::enter();
  constexpr int D = 256, LW = 512;
  __shared__ float smem[64 * 8];
  const int t = threadIdx.x, k0 = t >> 3, nq = t & 7, warp = t >> 5;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 64 + nq * 8, r0 = blockIdx.z * rb;
  float w[8][8];
#pragma unroll
  for (int rep = 0; rep < 8; ++rep) {
    const uint4* ptr = reinterpret_cast<const uint4*>(wk + (h * D + k0 + 32 * rep) * LW + n0);
    uint4 u;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ptr));
    const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(hp[j]);
  }
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float qv[8];
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) qv[rep] = bf(q[(r * heads + h) * D + k0 + 32 * rep]);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float a = fmul(w[1][j], qv[1]);
      a = __fmaf_rn(w[0][j], qv[0], a);
#pragma unroll
      for (int rep = 2; rep < 8; ++rep) a = __fmaf_rn(w[rep][j], qv[rep], a);
      a = a + __shfl_xor_sync(0xffffffffu, a, 16);
      a = a + __shfl_xor_sync(0xffffffffu, a, 8);
      if ((t & 24) == 0) smem[(nq * 8 + j) * 8 + warp] = a;
    }
    __syncthreads();
    const int col = t >> 2, sub = t & 3;
    float v = smem[col * 8 + sub] + smem[col * 8 + sub + 4];
    v = v + __shfl_xor_sync(0xffffffffu, v, 2);
    v = v + __shfl_xor_sync(0xffffffffu, v, 1);
    if (sub == 0) qa[(r * heads + h) * LW + (int64_t)blockIdx.y * 64 + col] = __float2bfloat16_rn(v);
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_glm_expand_v_vec(const __nv_bfloat16* __restrict__ ol, const __nv_bfloat16* __restrict__ wv,
                        __nv_bfloat16* __restrict__ out, int64_t rows, int64_t heads, int64_t rb) {
  glm_pdl::enter();
  constexpr int DV = 256, LW = 512;
  __shared__ float smem[32];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, kb = (warp & 1) * 256 + lane * 8, nb = warp >> 1;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 16, r0 = blockIdx.z * rb;
  float w[8][8];
#pragma unroll
  for (int rep = 0; rep < 8; ++rep) {
    const uint4* ptr = reinterpret_cast<const uint4*>(wv + (h * DV + n0 + nb + 2 * rep) * LW + kb);
    uint4 u;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(ptr));
    const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(hp[j]);
  }
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    const uint4 ou = *reinterpret_cast<const uint4*>(ol + (r * heads + h) * LW + kb);
    const __nv_bfloat16* op = reinterpret_cast<const __nv_bfloat16*>(&ou);
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = bf(op[j]);
#pragma unroll
    for (int rep = 0; rep < 8; ++rep) {
      float a = fmul(w[rep][1], o[1]);
      a = __fmaf_rn(w[rep][0], o[0], a);
#pragma unroll
      for (int j = 2; j < 8; ++j) a = __fmaf_rn(w[rep][j], o[j], a);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, s);
      if (lane == 0) smem[(nb + 2 * rep) * 2 + (warp & 1)] = a;
    }
    __syncthreads();
    if (t < 32) {
      float v = smem[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 1) == 0) out[(r * heads + h) * DV + n0 + t / 2] = __float2bfloat16_rn(v);
    }
    __syncthreads();
  }
}

// Tensor Core MMA prefill absorb_q: qa[rows, heads, 512] = q[rows, heads, 256] @ wk[heads, 256, 512].
// Grid (cdiv(rows, 128), 4 [BN=128], heads): BM=128, BN=128, KS=32, WM=4, WN=2 (32 KiB SMEM, 2 CTAs/SM, halves q DRAM reads).
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_absorb_q_mma(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ wk,
                        __nv_bfloat16* __restrict__ qa, int64_t rows, int64_t heads) {
  glm_pdl::enter();
  constexpr int BM = 128, BN = 128, KS = 32, D = 256, LW = 512;
  constexpr int WM = 4, WN = 2, MT = BM / WM / 16, NT = BN / WN / 8;  // MT=2, NT=8
  __shared__ __align__(128) __nv_bfloat16 sa[2][BM * KS];
  __shared__ __align__(128) __nv_bfloat16 sb[2][KS * BN];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = (warp / WN) * MT * 16, wn = (warp % WN) * NT * 8;
  const int64_t m0 = (int64_t)blockIdx.x * BM, n0 = (int64_t)blockIdx.y * BN, h = blockIdx.z;
  auto swzA = [](int r, int ch) { return ch ^ ((r >> 1) & 3); };
  auto swzB = [](int k, int ch) { return ch ^ (k & 7); };
  auto load = [&](int st, int k0) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + u * 256;
      const int r = idx >> 2, ch = idx & 3;
      const int64_t row = m0 + r;
      tf_common::cp16z(&sa[st][r * KS + swzA(r, ch) * 8],
                       q + ((row < rows ? row : 0) * heads + h) * D + k0 + ch * 8, row < rows);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + u * 256;
      const int kr = idx >> 4, nch = idx & 15;
      tf_common::cp16(&sb[st][kr * BN + swzB(kr, nch) * 8],
                      wk + (h * D + k0 + kr) * LW + n0 + nch * 8);
    }
  };
  float acc[MT][NT][4] = {};
  load(0, 0);
  tf_common::cp_commit();
  for (int step = 0; step < D / KS; ++step) {
    if (step + 1 < D / KS) {
      load((step + 1) & 1, (step + 1) * KS);
      tf_common::cp_commit();
      tf_common::cp_wait<1>();
    } else {
      tf_common::cp_wait<0>();
    }
    __syncthreads();
    const __nv_bfloat16* A = sa[step & 1];
    const __nv_bfloat16* B = sb[step & 1];
#pragma unroll
    for (int k16 = 0; k16 < KS; k16 += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wm + i * 16 + (lane & 15);
        const int ch = (k16 >> 3) + (lane >> 4);
        qmm_frag::ldmatrix4(a[i], &A[r * KS + swzA(r, ch) * 8]);
      }
#pragma unroll
      for (int jb = 0; jb < NT / 2; ++jb) {
        uint32_t b[4];
        const int kr = k16 + (lane & 15);
        const int nch = (wn + jb * 16 + (lane >> 4) * 8) >> 3;
        qmm_frag::ldmatrix4t(b, &B[kr * BN + swzB(kr, nch) * 8]);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          qmm_frag::mma(acc[i][2 * jb], a[i], b[0], b[1]);
          qmm_frag::mma(acc[i][2 * jb + 1], a[i], b[2], b[3]);
        }
      }
    }
    __syncthreads();
  }
  const int g = lane >> 2, q_col = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int64_t col = n0 + wn + j * 8 + q_col;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int64_t row = m0 + wm + i * 16 + g + hf * 8;
        if (row < rows) {
          *reinterpret_cast<__nv_bfloat162*>(qa + (row * heads + h) * LW + col) =
              __floats2bfloat162_rn(acc[i][j][2 * hf], acc[i][j][2 * hf + 1]);
        }
      }
    }
}

// Tensor Core MMA prefill expand_v: out[rows, heads, 256] = ol[rows, heads, 512] @ wv[heads, 256, 512]^T.
// Grid (cdiv(rows, 128), 2 [BN=128], heads): BM=128, BN=128, KS=32, WM=4, WN=2 (32 KiB SMEM, 2 CTAs/SM, halves ol DRAM reads).
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_expand_v_mma(const __nv_bfloat16* __restrict__ ol, const __nv_bfloat16* __restrict__ wv,
                        __nv_bfloat16* __restrict__ out, int64_t rows, int64_t heads) {
  glm_pdl::enter();
  constexpr int BM = 128, BN = 128, KS = 32, DV = 256, LW = 512;
  constexpr int WM = 4, WN = 2, MT = BM / WM / 16, NT = BN / WN / 8;  // MT=2, NT=8
  __shared__ __align__(128) __nv_bfloat16 sa[2][BM * KS];
  __shared__ __align__(128) __nv_bfloat16 sb[2][BN * KS];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = (warp / WN) * MT * 16, wn = (warp % WN) * NT * 8;
  const int64_t m0 = (int64_t)blockIdx.x * BM, n0 = (int64_t)blockIdx.y * BN, h = blockIdx.z;
  auto swz4 = [](int r, int ch) { return ch ^ ((r >> 1) & 3); };
  auto load = [&](int st, int k0) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + u * 256;
      const int r = idx >> 2, ch = idx & 3;
      const int64_t row = m0 + r;
      tf_common::cp16z(&sa[st][r * KS + swz4(r, ch) * 8],
                       ol + ((row < rows ? row : 0) * heads + h) * LW + k0 + ch * 8, row < rows);
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int idx = tid + u * 256;
      const int n = idx >> 2, ch = idx & 3;
      tf_common::cp16(&sb[st][n * KS + swz4(n, ch) * 8], wv + (h * DV + n0 + n) * LW + k0 + ch * 8);
    }
  };
  float acc[MT][NT][4] = {};
  load(0, 0);
  tf_common::cp_commit();
  for (int step = 0; step < LW / KS; ++step) {
    if (step + 1 < LW / KS) {
      load((step + 1) & 1, (step + 1) * KS);
      tf_common::cp_commit();
      tf_common::cp_wait<1>();
    } else {
      tf_common::cp_wait<0>();
    }
    __syncthreads();
    const __nv_bfloat16* A = sa[step & 1];
    const __nv_bfloat16* B = sb[step & 1];
#pragma unroll
    for (int k16 = 0; k16 < KS; k16 += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) {
        const int r = wm + i * 16 + (lane & 15);
        const int ch = (k16 >> 3) + (lane >> 4);
        qmm_frag::ldmatrix4(a[i], &A[r * KS + swz4(r, ch) * 8]);
      }
#pragma unroll
      for (int jb = 0; jb < NT / 2; ++jb) {
        uint32_t b[4];
        const int nb = wn + jb * 16 + (lane >> 4) * 8 + (lane & 7);
        const int bch = (k16 >> 3) + ((lane >> 3) & 1);
        qmm_frag::ldmatrix4(b, &B[nb * KS + swz4(nb, bch) * 8]);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          qmm_frag::mma(acc[i][2 * jb], a[i], b[0], b[1]);
          qmm_frag::mma(acc[i][2 * jb + 1], a[i], b[2], b[3]);
        }
      }
    }
    __syncthreads();
  }
  const int g = lane >> 2, q_col = (lane & 3) * 2;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const int64_t col = n0 + wn + j * 8 + q_col;
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int64_t row = m0 + wm + i * 16 + g + hf * 8;
        if (row < rows) {
          *reinterpret_cast<__nv_bfloat162*>(out + (row * heads + h) * DV + col) =
              __floats2bfloat162_rn(acc[i][j][2 * hf], acc[i][j][2 * hf + 1]);
        }
      }
    }
}

namespace glm_pages {

// Row r's first element in a cache of `width`-element rows: in order (pt null), or row r % P of page pt[r / P].
template <int P>
__device__ __forceinline__ int64_t at(const int* pt, int64_t page_elems, int64_t r, int64_t width) {
  return pt ? (int64_t)pt[r / P] * page_elems + (r % P) * width : r * width;
}

}  // namespace glm_pages

// latent._lat_write (BF16 cache): row r of `lat` into cache slot pos + r (on pages, through the stream's table).
extern "C" __global__ void tf_glm_lat_write(const __nv_bfloat16* lat, int64_t lat_stride, __nv_bfloat16* cache,
                                            const int* pos, int64_t lw, const int* pt, int64_t ps) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = glm_pages::at<512>(pt, ps / 2, (int64_t)pos[0] + r, lw);
  for (int64_t k = threadIdx.x; k < lw; k += blockDim.x) cache[at + k] = lat[r * lat_stride + k];
}

#include "kv_fp8.cuh"

// One 512-wide latent row as E4M3 and its FP32 scale, with the same row-wise rounding as other FP8 caches.
extern "C" __global__ void __launch_bounds__(512)
    tf_glm_lat_write_fp8(const __nv_bfloat16* lat, int64_t stride, unsigned char* cache, float* scales, const int* pos) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = (int64_t)pos[0] + r;
  const int d = threadIdx.x;
  __shared__ float red[16];
  tf_kv_fp8::quant_row<512, true>(__bfloat162float(lat[r * stride + d]), d, cache + at * 512, scales + at, red);
}

// The same row on KV pages: page pt[at / 512] holds its codes at row at % 512 of this cache's part (from `cache`) and its
// scale at that row of the part's scales (from `scales`), the pages `ps` bytes apart; the rounding is the window's.
extern "C" __global__ void __launch_bounds__(512)
    tf_glm_lat_write_fp8_paged(const __nv_bfloat16* lat, int64_t stride, unsigned char* cache, float* scales,
                               const int* pos, const int* pt, int64_t ps) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, at = (int64_t)pos[0] + r;
  const int64_t page = (int64_t)pt[at / 512] * ps, row = at % 512;
  const int d = threadIdx.x;
  __shared__ float red[16];
  float* s = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(scales) + page) + row;
  tf_kv_fp8::quant_row<512, true>(__bfloat162float(lat[r * stride + d]), d, cache + page + row * 512, s, red);
}

struct LatWriteBatch {
  int n_segs;
  int pad;
  int row0[4];
  int rows[4];
  uint64_t cache[4];
  uint64_t scales[4];
  uint64_t pos[4];
  uint64_t pt[4];
  int64_t ps[4];
};

// Batched multi-stream FP8 paged latent write across up to 4 segments (bit-identical to per-segment launches).
extern "C" __global__ void __launch_bounds__(512)
    tf_glm_lat_write_fp8_paged_batch(const __nv_bfloat16* lat, int64_t stride,
                                     const __grid_constant__ LatWriteBatch b) {
  glm_pdl::enter();
  const int r = (int)blockIdx.x;
  int seg = -1;
  for (int i = 0; i < b.n_segs; ++i) {
    if (r >= b.row0[i] && r < b.row0[i] + b.rows[i]) {
      seg = i;
      break;
    }
  }
  if (seg < 0) return;
  const int64_t local_r = (int64_t)(r - b.row0[seg]);
  const int* pos = reinterpret_cast<const int*>(b.pos[seg]);
  const int* pt = reinterpret_cast<const int*>(b.pt[seg]);
  const int64_t at = (int64_t)pos[0] + local_r;
  const int64_t page = (int64_t)pt[at / 512] * b.ps[seg], row = at % 512;
  const int d = threadIdx.x;
  __shared__ float red[16];
  unsigned char* cache = reinterpret_cast<unsigned char*>(b.cache[seg]);
  float* scales = reinterpret_cast<float*>(b.scales[seg]);
  float* s = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(scales) + page) + row;
  tf_kv_fp8::quant_row<512, true>(__bfloat162float(lat[(int64_t)r * stride + d]), d, cache + page + row * 512, s, red);
}
