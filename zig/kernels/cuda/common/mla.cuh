// MLA attention bodies shared by GLM (glm_glue) and the mla image: chunk tiles over the latent (+ roped columns).
#pragma once

#include <cuda_fp8.h>
#include "glm_router_mma.cuh"

namespace glm_attn {

constexpr int LW = 512, KT = 32, CH = 512, KPAD = LW + 8;

// p fp32 summed as Triton's tile does: a thread's two columns, the quad (xor 2, 1), then warps (w0 + w2) + (w1 + w3).
__device__ __forceinline__ float quad_sum(float v) {
  v = v + __shfl_xor_sync(0xffffffffu, v, 2);
  return v + __shfl_xor_sync(0xffffffffu, v, 1);
}
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
  return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  tf_common::cp16z(dst, src, ok);
}
__device__ __forceinline__ void commit() { tf_common::cp_commit(); }
template <int N>
__device__ __forceinline__ void wait() { tf_common::cp_wait<N>(); }
template <bool TRANS>
__device__ __forceinline__ void ldm4(uint32_t* r, const void* p) {
  const unsigned a = tf_common::smem(p);
  if (TRANS) qmm_frag::ldmatrix4t(r, a);
  else qmm_frag::ldmatrix4(r, a);
}

// A KW-wide bf16 row's 16-byte unit u in shared memory, swizzled by the row so ldmatrix's eight rows hit eight banks.
template <int KW = LW>
__device__ __forceinline__ int wide(int row, int u) { return row * KW + ((u ^ (row & 7)) << 3); }
// p's [32][32] rows (64 bytes): unit u of row r.
__device__ __forceinline__ int narrow(int row, int u) { return row * KT + ((u ^ ((row >> 1) & 3)) << 3); }

// latent._dense_chunks/_sparse_chunks (sparse 0/1), block (row, HB heads, chunk), 8 warps: online softmax by KT keys.
template <int HB, int RW = 0, bool FP8 = false, int KT_ = KT>
constexpr int wide_smem() {
  constexpr int KV_BUFS = FP8 ? 1 : 2;
  return (HB * (LW + RW) + KV_BUFS * KT_ * (LW + RW) + HB * KT_) * 2 + (HB * 4 + 2 * HB) * 4;
}

// RW roped columns (Ling's 64) follow the latent in q and keys; SPLIT: block z is chunk z * sw + sr, keys page z.
// PAGED8: an E4M3 cache on KV pages (pt, pstep bytes apart): a dense chunk is one page, a sparse key's logical token goes
// through the table to its page; codes and scales then load as on a window, so the arithmetic is the window's.
template <int HB, bool FP8 = false, int RW = 0, bool SPLIT = false, bool PAGED8 = false>
__device__ void chunks_wide(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                            const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                            float scale, int sparse, const int* pt, int64_t pstep, const float* scales = nullptr,
                            int sw = 1, int sr = 0, int64_t pos_off = 0) {
  static_assert(!(FP8 && RW != 0), "the E4M3 cache holds the latent alone");
  static_assert(!(SPLIT && FP8), "a split cache holds BF16 rows");
  static_assert(!(PAGED8 && !FP8), "PAGED8 requires FP8");
  constexpr int MT = HB / 16, KW = LW + RW, KV_BUFS = FP8 ? 1 : 2;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* kvs = qs + HB * KW;
  __nv_bfloat16* ps = kvs + KV_BUFS * KT * KW;
  float* red = reinterpret_cast<float*>(ps + HB * KT);
  float* stat = red + HB * 4;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int kg = warp & 3, hh = warp >> 2;
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * HB, c = blockIdx.z;
  const int64_t n = sparse ? cnt[r] : 0, limit = sparse ? 0 : (int64_t)pos[0] + (r - pos_off);
  const int64_t start = (SPLIT ? c * sw + sr : c) * CH;
  const bool live = sparse ? start < n : start <= limit;
  // a dense chunk's 512 keys are one page, its rows from that page's; a sparse key's row comes as the token list has it
  const __nv_bfloat16* paged = !FP8 && pt && !sparse && live ? lc + ((int64_t)pt[c] * (pstep / 2) - start * KW) : lc;
  const __nv_bfloat16* keys_at = SPLIT ? lc + (c * CH - start) * KW : paged;
  const unsigned char* codes8 = reinterpret_cast<const unsigned char*>(lc);
  const float* scales8 = scales;
  if constexpr (PAGED8) {
    if (!sparse && live) {
      const int64_t page = (int64_t)pt[c] * pstep;
      codes8 += page - start * LW;
      scales8 = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page) - start;
    }
  }
  auto load_kv = [&](int tile) {
    __nv_bfloat16* dst = kvs + (FP8 ? 0 : (tile & 1)) * KT * KW;
    const int64_t first = start + tile * KT;
    for (int idx = t; idx < KT * (KW / 8); idx += blockDim.x) {
      const int key = idx / (KW / 8), u = idx % (KW / 8);
      const int64_t ki = first + key;
      const bool ok = sparse ? ki < n : ki <= limit;
      const int64_t src = ok ? (sparse ? (int64_t)tok[r * w + ki] : ki) : 0;
      if constexpr (FP8) {
        const unsigned char* code_base = codes8;
        int64_t code_row = src;
        float row_scale = 1.0f;
        if constexpr (PAGED8) {
          if (sparse) {
            const int s = ok ? (int)src : 0;
            const int64_t page = ok ? (int64_t)pt[s >> 9] * pstep : 0;
            const int row = s & (CH - 1);
            code_base = codes8 + page;
            code_row = row;
            row_scale = ok ? *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page + row * 4) : 1.0f;
          } else {
            row_scale = ok ? scales8[src] : 1.0f;
          }
        } else {
          row_scale = ok ? scales8[src] : 1.0f;
        }
        const uint2 raw = ok ? *reinterpret_cast<const uint2*>(code_base + code_row * LW + u * 8) : make_uint2(0u, 0u);
        uint4 out_vec;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
        const uint16_t pairs[4] = {
            static_cast<uint16_t>(raw.x & 0xffffu),
            static_cast<uint16_t>(raw.x >> 16),
            static_cast<uint16_t>(raw.y & 0xffffu),
            static_cast<uint16_t>(raw.y >> 16),
        };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 v = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3)));
          out2[p] = __halves2bfloat162(__float2bfloat16_rn(__fmul_rn(v.x, row_scale)),
                                       __float2bfloat16_rn(__fmul_rn(v.y, row_scale)));
        }
        *reinterpret_cast<uint4*>(dst + wide(key, u)) = out_vec;
      } else {
        cp16(dst + wide<KW>(key, u), keys_at + src * KW + u * 8, ok);
      }
    }
  };
  float m[MT][2], l[MT][2], o[MT][8][4];
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 2; ++e) m[i][e] = -INFINITY, l[i][e] = 0.0f;
  for (int i = 0; i < MT; ++i)
    for (int j = 0; j < 8; ++j)
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
  const int64_t end_k = sparse ? n : (limit + 1);
  const int64_t chunk_end = (sparse && blockIdx.z + 1 == gridDim.z) ? end_k : min(start + (int64_t)CH, end_k);
  const int tiles_live = live ? (int)((chunk_end - start + KT - 1) / KT) : 0;
  if (tiles_live > 0) {
    for (int idx = t; idx < HB * (KW / 8); idx += blockDim.x) {
      const int hd = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<KW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    load_kv(0);
    if constexpr (!FP8) {
      commit();
      if (tiles_live > 1) load_kv(1);
      commit();
    } else {
      commit();  // for qs cp16
    }
  }
  for (int tile = 0; tile < tiles_live; ++tile) {
    if constexpr (FP8) {
      if (tile == 0) wait<0>();
    } else {
      if (tile + 1 < tiles_live)
        wait<1>();
      else
        wait<0>();
    }
    __syncthreads();
    const __nv_bfloat16* kv = kvs + (FP8 ? 0 : (tile & 1)) * KT * KW;
    const int64_t first = start + tile * KT;
    float sc[4];
    if (hh < MT) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
      for (int kk = 0; kk < KW; kk += 32) {
        uint32_t a0[4], a1[4], b[4];
        ldm4<false>(a0, qs + wide<KW>(hh * 16 + (lane & 15), (kk >> 3) + (lane >> 4)));
        ldm4<false>(a1, qs + wide<KW>(hh * 16 + (lane & 15), ((kk + 16) >> 3) + (lane >> 4)));
        ldm4<false>(b, kv + wide<KW>(kg * 8 + (lane & 7), (kk >> 3) + (lane >> 3)));
        glm_router::mma16816(acc, a0, b);
        glm_router::mma16816(acc, a1, b + 2);
      }
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = sparse ? ki < n : ki <= limit;
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(hh * 16 + hf * 8 + g) * 4 + kg] = mx;
      }
    }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
      v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
      if ((t & 3) == 0) stat[t / 4] = v;
    }
    __syncthreads();
    float alpha[MT][2];
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const float tm = stat[i * 16 + hf * 8 + g];
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (i == hh) {
          float p[2];
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            const bool ok = sparse ? ki < n : ki <= limit;
            p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int hr = i * 16 + hf * 8 + g, col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) red[hr * 4 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    if (t < HB * 4) {
      float v = red[t];
      v = v + __shfl_xor_sync(0xffffffffu, v, 2);
      v = v + __shfl_xor_sync(0xffffffffu, v, 1);
      if ((t & 3) == 0) stat[HB + t / 4] = v;
    }
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);
#pragma unroll
    for (int k16 = 0; k16 < KT; k16 += 16) {
      uint32_t a[MT][4];
      for (int i = 0; i < MT; ++i) ldm4<false>(a[i], ps + narrow(i * 16 + (lane & 15), (k16 >> 3) + (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kv + wide<KW>(k16 + (lane & 15), ((warp * 64 + j * 8) >> 3) + (lane >> 4)));
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }
    __syncthreads();
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g]);
    if constexpr (FP8) {
      if (tile + 1 < tiles_live) load_kv(tile + 1);
    } else {
      if (tile + 2 < tiles_live) load_kv(tile + 2);
      commit();
    }
  }
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 4; ++e) {
      const int64_t hd = h0 + i * 16 + g + (e / 2) * 8;
      if (hd >= heads) continue;
      const int64_t base = (c * rows + r) * heads + hd;
      for (int j = 0; j < 8; ++j) po[base * LW + warp * 64 + j * 8 + q * 2 + e % 2] = o[i][j][e];
      if (warp == 0 && q == 0 && e % 2 == 0) {
        pm[base] = m[i][e / 2];
        pl[base] = l[i][e / 2];
      }
    }
}

// 64-head FP8 paged MLA chunk kernel (512 threads = 2 warp-groups of 8 warps, KT=16, 95.3 KiB SMEM).
// Reads and FP8-dequantizes each KV key ONCE for all 64 heads, with cp.async raw-FP8 prefetch overlapped with MMA!
__device__ void chunks_64_fp8_paged(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                    const int* pos, const int* tok, const int* cnt, float* po, float* pm, float* pl,
                                    int64_t rows, int64_t heads, int64_t w, float scale, int sparse, const int* pt,
                                    int64_t pstep) {
  constexpr int HB = 64, KT64 = 16, MT = 2, KW = LW;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);              // 64 * 512 * 2 = 65536 B
  __nv_bfloat16* kvs = qs + HB * KW;                                      // 16 * 512 * 2 = 16384 B
  unsigned char* kv8 = reinterpret_cast<unsigned char*>(kvs + KT64 * KW); // 16 * 512     =  8192 B (async FP8 buf)
  float* qkp = reinterpret_cast<float*>(kv8 + KT64 * KW);                 // 64 * 16 * 4  =  4096 B (disjoint with ps!)
  __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(qkp);              // 64 * 16 * 2  =  2048 B
  float* red = qkp + HB * KT64;                                           // 64 * 2 * 4   =   512 B
  float* stat = red + HB * 2;                                             // 2 * 64 * 4   =   512 B
  float* ksc = stat + HB * 2;                                             // 16 * 4       =    64 B
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int wg = warp >> 3, lw = warp & 7;  // wg in 0..1 (32 heads each), lw in 0..7 (8 warps per group)
  const int kg = lw & 1, hh = (lw >> 1) & 1, ks = lw >> 2;  // all 16 warps active in QK^T (ks=0: k 0..255, ks=1: k 256..511)
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * HB, c = blockIdx.z;
  const int64_t n = sparse ? cnt[r] : 0, limit = sparse ? 0 : (int64_t)pos[0] + r;
  const int64_t start = c * CH;
  const bool live = sparse ? start < n : start <= limit;
  const unsigned char* codes8 = lc;
  const float* scales8 = scales;
  if (!sparse && live) {
    const int64_t page = (int64_t)pt[c] * pstep;
    codes8 += page - start * LW;
    scales8 = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page) - start;
  }
  auto narrow16 = [](int row, int u) { return row * KT64 + ((u ^ (row & 1)) << 3); };
  auto prefetch_kv8 = [&](int tile) {
    const int64_t first = start + tile * KT64;
    const int key = t >> 5;
    const int col16 = t & 31;
    const int64_t ki = first + key;
    const bool ok = sparse ? ki < n : ki <= limit;
    int64_t page = 0;
    int code_row = 0;
    if (col16 == 0) {
      if (ok) {
        const int64_t src = sparse ? (int64_t)tok[r * w + ki] : ki;
        if (sparse) {
          const int s = (int)src;
          page = (int64_t)pt[s >> 9] * pstep;
          code_row = s & (CH - 1);
          ksc[key] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page + code_row * 4);
        } else {
          code_row = (int)src;
          ksc[key] = scales8[src];
        }
      } else {
        ksc[key] = 0.0f;
      }
    }
    const unsigned p_lo = __shfl_sync(0xffffffffu, (unsigned)(page & 0xffffffffu), 0);
    const unsigned p_hi = __shfl_sync(0xffffffffu, (unsigned)((uint64_t)page >> 32), 0);
    page = (int64_t)(((uint64_t)p_hi << 32) | p_lo);
    code_row = __shfl_sync(0xffffffffu, code_row, 0);
    cp16(kv8 + key * KW + col16 * 16, codes8 + page + (int64_t)code_row * LW + col16 * 16, ok);
    commit();
  };
  auto dequant_kv = [&]() {
    const int key = t >> 5;
    const int col16 = t & 31;
    const float row_scale = ksc[key];
    const uint4 raw4 = *reinterpret_cast<const uint4*>(kv8 + key * KW + col16 * 16);
    const uint32_t words[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint4 out_vec;
      __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
      const uint32_t w0 = words[half * 2], w1 = words[half * 2 + 1];
      const uint16_t pairs[4] = {
          static_cast<uint16_t>(w0 & 0xffffu), static_cast<uint16_t>(w0 >> 16),
          static_cast<uint16_t>(w1 & 0xffffu), static_cast<uint16_t>(w1 >> 16),
      };
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 v = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3)));
        out2[p] = __floats2bfloat162_rn(__fmul_rn(v.x, row_scale), __fmul_rn(v.y, row_scale));
      }
      *reinterpret_cast<uint4*>(kvs + wide(key, col16 * 2 + half)) = out_vec;
    }
  };
  float m[MT][2], l[MT][2], o[MT][8][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) m[i][e] = -INFINITY, l[i][e] = 0.0f;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
  const int64_t end_k = sparse ? n : (limit + 1);
  const int64_t chunk_end = (sparse && blockIdx.z + 1 == gridDim.z) ? end_k : min(start + (int64_t)CH, end_k);
  const int tiles_live = live ? (int)((chunk_end - start + KT64 - 1) / KT64) : 0;
  if (tiles_live > 0) {
    for (int idx = t; idx < HB * (KW / 8); idx += 512) {
      const int hd = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<KW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    commit();
    prefetch_kv8(0);
    wait<0>();
    __syncwarp();
    dequant_kv();
  }
  for (int tile = 0; tile < tiles_live; ++tile) {
    __syncthreads();
    if (tile + 1 < tiles_live) prefetch_kv8(tile + 1);
    const int64_t first = start + tile * KT64;
    // QK^T: all 16 warps active! Each warp computes 16 heads x 8 keys over half of LW (256 dims).
    const int h16 = wg * 32 + hh * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_start = ks * (KW / 2);
#pragma unroll 4
    for (int kk = 0; kk < KW / 2; kk += 32) {
      const int k_at = k_start + kk;
      uint32_t a0[4], a1[4], b[4];
      ldm4<false>(a0, qs + wide<KW>(h16 + (lane & 15), (k_at >> 3) + (lane >> 4)));
      ldm4<false>(a1, qs + wide<KW>(h16 + (lane & 15), ((k_at + 16) >> 3) + (lane >> 4)));
      ldm4<false>(b, kvs + wide<KW>(kg * 8 + (lane & 7), (k_at >> 3) + (lane >> 3)));
      glm_router::mma16816(acc, a0, b);
      glm_router::mma16816(acc, a1, b + 2);
    }
    if (ks == 1) {
      const int col = kg * 8 + q * 2;
      qkp[(h16 + g) * KT64 + col] = acc[0];
      qkp[(h16 + g) * KT64 + col + 1] = acc[1];
      qkp[(h16 + 8 + g) * KT64 + col] = acc[2];
      qkp[(h16 + 8 + g) * KT64 + col + 1] = acc[3];
    }
    __syncthreads();
    float sc[4];
    if (ks == 0) {
      const int col = kg * 8 + q * 2;
      acc[0] += qkp[(h16 + g) * KT64 + col];
      acc[1] += qkp[(h16 + g) * KT64 + col + 1];
      acc[2] += qkp[(h16 + 8 + g) * KT64 + col];
      acc[3] += qkp[(h16 + 8 + g) * KT64 + col + 1];
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = sparse ? ki < n : ki <= limit;
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(h16 + hf * 8 + g) * 2 + kg] = mx;
      }
    }
    __syncthreads();
    if (t < HB) {
      stat[t] = fmaxf(red[t * 2], red[t * 2 + 1]);
    }
    __syncthreads();
    float alpha[MT][2];
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const int hr = wg * 32 + i * 16 + hf * 8 + g;
        const float tm = stat[hr];
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (ks == 0 && i == hh) {
          float p[2];
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            const bool ok = sparse ? ki < n : ki <= limit;
            p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow16(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) red[hr * 2 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    if (t < HB) {
      stat[HB + t] = red[t * 2] + red[t * 2 + 1];
    }
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);
    // PV: all 16 warps active! wg=0 computes heads 0..31, wg=1 computes heads 32..63; lw in 0..7 covers 64 cols each.
    {
      uint32_t a[MT][4];
      for (int i = 0; i < MT; ++i) ldm4<false>(a[i], ps + narrow16(wg * 32 + i * 16 + (lane & 15), (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kvs + wide<KW>(lane & 15, ((lw * 64 + j * 8) >> 3) + (lane >> 4)));
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }
    __syncthreads();
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + wg * 32 + i * 16 + hf * 8 + g]);
    if (tile + 1 < tiles_live) {
      wait<0>();
      __syncwarp();
      dequant_kv();
    }
  }
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 4; ++e) {
      const int64_t hd = h0 + wg * 32 + i * 16 + g + (e / 2) * 8;
      if (hd >= heads) continue;
      const int64_t base = (c * rows + r) * heads + hd;
      for (int j = 0; j < 8; ++j) po[base * LW + lw * 64 + j * 8 + q * 2 + e % 2] = o[i][j][e];
      if (lw == 0 && q == 0 && e % 2 == 0) {
        pm[base] = m[i][e / 2];
        pl[base] = l[i][e / 2];
      }
    }
}

// Async KT=16 packed-FP8 paged small-row MLA (256 threads):
// HB=16 -> 44,352 B SMEM (2 CTAs/SM on GB10!), HB=32 -> 59,712 B SMEM; all 8 warps active in QK^T & PV, 16B cp.async FP8.
template <int HB>
constexpr int chunks_fp8_kt16_smem() {
  static_assert(HB == 16 || HB == 32);
  constexpr int QKP_FLOATS = (HB == 16) ? (3 * 16 * 16) : (32 * 16);
  return (HB * LW + 16 * LW) * 2 + 16 * LW + (QKP_FLOATS + HB * 2 + HB * 2 + 16) * 4;
}

template <int HB>
__device__ void chunks_fp8_paged_kt16(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                      const int* pos, const int* tok, const int* cnt, float* po, float* pm, float* pl,
                                      int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                                      const int* pt, int64_t pstep) {
  static_assert(HB == 16 || HB == 32);
  constexpr int KT16 = 16, MT = HB / 16, KW = LW;
  constexpr int QKP_FLOATS = (HB == 16) ? (3 * 16 * 16) : (32 * 16);
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* kvs = qs + HB * KW;
  unsigned char* kv8 = reinterpret_cast<unsigned char*>(kvs + KT16 * KW);
  float* qkp = reinterpret_cast<float*>(kv8 + KT16 * KW);
  __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(qkp);
  float* red = qkp + QKP_FLOATS;
  float* stat = red + HB * 2;
  float* ksc = stat + HB * 2;

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  // QK^T mapping:
  // HB=16 (MT=1): 8 warps = 2 key-tiles (kg = warp & 1) x 4 K-splits (ks = warp >> 1, 128 cols each)
  // HB=32 (MT=2): 8 warps = 2 key-tiles (kg = warp & 1) x 2 head-tiles (hh = (warp>>1)&1) x 2 K-splits (ks = warp>>2, 256 cols)
  const int kg = warp & 1;
  const int hh = (HB == 16) ? 0 : ((warp >> 1) & 1);
  const int ks = (HB == 16) ? (warp >> 1) : (warp >> 2);
  constexpr int K_SPLITS = (HB == 16) ? 4 : 2;
  constexpr int K_CHUNK = KW / K_SPLITS;
  const int64_t r = blockIdx.x, h0 = (int64_t)blockIdx.y * HB, c = blockIdx.z;
  const int64_t n = sparse ? cnt[r] : 0, limit = sparse ? 0 : (int64_t)pos[0] + r;
  const int64_t start = c * CH;
  const bool live = sparse ? start < n : start <= limit;
  const unsigned char* codes8 = lc;
  const float* scales8 = scales;
  if (!sparse && live) {
    const int64_t page = (int64_t)pt[c] * pstep;
    codes8 += page - start * LW;
    scales8 = reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page) - start;
  }
  auto narrow16 = [](int row, int u) { return row * KT16 + ((u ^ (row & 1)) << 3); };
  auto prefetch_kv8 = [&](int tile) {
    const int64_t first = start + tile * KT16;
    const int base_key = warp * 2;
#pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
      const int key = base_key + dk;
      const int64_t ki = first + key;
      const bool ok = sparse ? ki < n : ki <= limit;
      int64_t page = 0;
      int code_row = 0;
      if (lane == 0) {
        if (ok) {
          const int64_t src = sparse ? (int64_t)tok[r * w + ki] : ki;
          if (sparse) {
            const int s = (int)src;
            page = (int64_t)pt[s >> 9] * pstep;
            code_row = s & (CH - 1);
            ksc[key] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page + code_row * 4);
          } else {
            code_row = (int)src;
            ksc[key] = scales8[src];
          }
        } else {
          ksc[key] = 0.0f;
        }
      }
      const unsigned p_lo = __shfl_sync(0xffffffffu, (unsigned)(page & 0xffffffffu), 0);
      const unsigned p_hi = __shfl_sync(0xffffffffu, (unsigned)((uint64_t)page >> 32), 0);
      page = (int64_t)(((uint64_t)p_hi << 32) | p_lo);
      code_row = __shfl_sync(0xffffffffu, code_row, 0);
      cp16(kv8 + key * KW + lane * 16, codes8 + page + (int64_t)code_row * LW + lane * 16, ok);
    }
    commit();
  };
  auto dequant_kv = [&]() {
    const int base_key = warp * 2;
#pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
      const int key = base_key + dk;
      const float row_scale = ksc[key];
      const uint4 raw4 = *reinterpret_cast<const uint4*>(kv8 + key * KW + lane * 16);
      const uint32_t words[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        uint4 out_vec;
        __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
        const uint32_t w0 = words[half * 2], w1 = words[half * 2 + 1];
        const uint16_t pairs[4] = {
            static_cast<uint16_t>(w0 & 0xffffu), static_cast<uint16_t>(w0 >> 16),
            static_cast<uint16_t>(w1 & 0xffffu), static_cast<uint16_t>(w1 >> 16),
        };
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          const float2 v = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3)));
          out2[p] = __floats2bfloat162_rn(__fmul_rn(v.x, row_scale), __fmul_rn(v.y, row_scale));
        }
        *reinterpret_cast<uint4*>(kvs + wide(key, lane * 2 + half)) = out_vec;
      }
    }
  };
  float m[MT][2], l[MT][2], o[MT][8][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) m[i][e] = -INFINITY, l[i][e] = 0.0f;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
  const int64_t end_k = sparse ? n : (limit + 1);
  const int64_t chunk_end = (sparse && blockIdx.z + 1 == gridDim.z) ? end_k : min(start + (int64_t)CH, end_k);
  const int tiles_live = live ? (int)((chunk_end - start + KT16 - 1) / KT16) : 0;
  if (tiles_live > 0) {
    for (int idx = t; idx < HB * (KW / 8); idx += 256) {
      const int hd = idx / (KW / 8), u = idx % (KW / 8);
      const bool ok = h0 + hd < heads;
      cp16(qs + wide<KW>(hd, u), qa + (r * heads + (ok ? h0 + hd : 0)) * KW + u * 8, ok);
    }
    commit();
    prefetch_kv8(0);
    wait<0>();
    __syncwarp();
    dequant_kv();
  }
  for (int tile = 0; tile < tiles_live; ++tile) {
    __syncthreads();
    if (tile + 1 < tiles_live) prefetch_kv8(tile + 1);
    const int64_t first = start + tile * KT16;
    const int h16 = hh * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_start = ks * K_CHUNK;
#pragma unroll 4
    for (int kk = 0; kk < K_CHUNK; kk += 32) {
      const int k_at = k_start + kk;
      uint32_t a0[4], a1[4], b[4];
      ldm4<false>(a0, qs + wide<KW>(h16 + (lane & 15), (k_at >> 3) + (lane >> 4)));
      ldm4<false>(a1, qs + wide<KW>(h16 + (lane & 15), ((k_at + 16) >> 3) + (lane >> 4)));
      ldm4<false>(b, kvs + wide<KW>(kg * 8 + (lane & 7), (k_at >> 3) + (lane >> 3)));
      glm_router::mma16816(acc, a0, b);
      glm_router::mma16816(acc, a1, b + 2);
    }
    if constexpr (HB == 16) {
      const int col = kg * 8 + q * 2;
      if (ks > 0) {
        float* dstp = qkp + (ks - 1) * 256;
        dstp[g * KT16 + col] = acc[0];
        dstp[g * KT16 + col + 1] = acc[1];
        dstp[(8 + g) * KT16 + col] = acc[2];
        dstp[(8 + g) * KT16 + col + 1] = acc[3];
      }
    } else {
      if (ks == 1) {
        const int col = kg * 8 + q * 2;
        qkp[(h16 + g) * KT16 + col] = acc[0];
        qkp[(h16 + g) * KT16 + col + 1] = acc[1];
        qkp[(h16 + 8 + g) * KT16 + col] = acc[2];
        qkp[(h16 + 8 + g) * KT16 + col + 1] = acc[3];
      }
    }
    __syncthreads();
    float sc[4];
    if (ks == 0) {
      const int col = kg * 8 + q * 2;
      if constexpr (HB == 16) {
#pragma unroll
        for (int kp = 1; kp < 4; ++kp) {
          const float* srcp = qkp + (kp - 1) * 256;
          acc[0] += srcp[g * KT16 + col];
          acc[1] += srcp[g * KT16 + col + 1];
          acc[2] += srcp[(8 + g) * KT16 + col];
          acc[3] += srcp[(8 + g) * KT16 + col + 1];
        }
      } else {
        acc[0] += qkp[(h16 + g) * KT16 + col];
        acc[1] += qkp[(h16 + g) * KT16 + col + 1];
        acc[2] += qkp[(h16 + 8 + g) * KT16 + col];
        acc[3] += qkp[(h16 + 8 + g) * KT16 + col + 1];
      }
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = sparse ? ki < n : ki <= limit;
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(h16 + hf * 8 + g) * 2 + kg] = mx;
      }
    }
    __syncthreads();
    if (t < HB) stat[t] = fmaxf(red[t * 2], red[t * 2 + 1]);
    __syncthreads();
    float alpha[MT][2];
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const int hr = i * 16 + hf * 8 + g;
        const float tm = stat[hr];
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (ks == 0 && i == hh) {
          float p[2];
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            const bool ok = sparse ? ki < n : ki <= limit;
            p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow16(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) red[hr * 2 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    if (t < HB) stat[HB + t] = red[t * 2] + red[t * 2 + 1];
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);
    // PV: all 8 warps active! Each warp covers 64 cols (8 tiles of 8 cols) across all MT head-tiles.
    {
      uint32_t a[MT][4];
      for (int i = 0; i < MT; ++i) ldm4<false>(a[i], ps + narrow16(i * 16 + (lane & 15), (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kvs + wide<KW>(lane & 15, ((warp * 64 + j * 8) >> 3) + (lane >> 4)));
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }
    __syncthreads();
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[HB + i * 16 + hf * 8 + g]);
    if (tile + 1 < tiles_live) {
      wait<0>();
      __syncwarp();
      dequant_kv();
    }
  }
  for (int i = 0; i < MT; ++i)
    for (int e = 0; e < 4; ++e) {
      const int64_t hd = h0 + i * 16 + g + (e / 2) * 8;
      if (hd >= heads) continue;
      const int64_t base = (c * rows + r) * heads + hd;
      for (int j = 0; j < 8; ++j) po[base * LW + warp * 64 + j * 8 + q * 2 + e % 2] = o[i][j][e];
      if (warp == 0 && q == 0 && e % 2 == 0) {
        pm[base] = m[i][e / 2];
        pl[base] = l[i][e / 2];
      }
    }
}

// Single-pass 64-head FP8 paged MLA for prefill (rows >= 64): loops over ALL keys for row r, writes BF16 directly
// to ol (eliminates FP32 po partials, tf_glm_merge, and repeated qa reads), with overlapped cp.async FP8 prefetch.
__device__ void chunks_64_fp8_paged_direct(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                           const int* pos, const int* tok, const int* cnt, __nv_bfloat16* ol,
                                           int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                                           const int* pt, int64_t pstep) {
  constexpr int HB = 64, KT64 = 16, MT = 2, KW = LW;
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_bfloat16* qs = reinterpret_cast<__nv_bfloat16*>(smem);
  __nv_bfloat16* kvs = qs + HB * KW;
  unsigned char* kv8 = reinterpret_cast<unsigned char*>(kvs + KT64 * KW);
  float* qkp = reinterpret_cast<float*>(kv8 + KT64 * KW);
  __nv_bfloat16* ps = reinterpret_cast<__nv_bfloat16*>(qkp);
  float* red = qkp + HB * KT64;
  float* stat = red + HB * 2;
  float* ksc = stat + HB * 2;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int wg = warp >> 3, lw = warp & 7;
  const int kg = lw & 1, hh = (lw >> 1) & 1, ks = lw >> 2;
  // Reverse row order for dense causal attention so the longest rows launch first and fill the tail wave evenly.
  const int64_t r = sparse ? (int64_t)blockIdx.x : (rows - 1 - (int64_t)blockIdx.x);
  const int64_t n = sparse ? (int64_t)cnt[r] : ((int64_t)pos[0] + r + 1);
  if (n <= 0) return;  // sparse count-0 rows stay untouched (dense pass already wrote them)
  const int64_t tiles = (n + KT64 - 1) / KT64;
  auto narrow16 = [](int row, int u) { return row * KT64 + ((u ^ (row & 1)) << 3); };
  auto prefetch_kv8 = [&](int64_t tile) {
    const int64_t first = tile * KT64;
    const int key = t >> 5;
    const int col16 = t & 31;
    const int64_t ki = first + key;
    const bool ok = ki < n;
    int64_t page = 0;
    int row = 0;
    if (col16 == 0) {
      if (ok) {
        const int s = sparse ? tok[r * w + ki] : (int)ki;
        page = (int64_t)pt[s >> 9] * pstep;
        row = s & (CH - 1);
        ksc[key] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page + row * 4);
      } else {
        ksc[key] = 0.0f;
      }
    }
    const unsigned p_lo = __shfl_sync(0xffffffffu, (unsigned)(page & 0xffffffffu), 0);
    const unsigned p_hi = __shfl_sync(0xffffffffu, (unsigned)((uint64_t)page >> 32), 0);
    page = (int64_t)(((uint64_t)p_hi << 32) | p_lo);
    row = __shfl_sync(0xffffffffu, row, 0);
    cp16(kv8 + key * KW + col16 * 16, lc + page + (int64_t)row * LW + col16 * 16, ok);
    commit();
  };
  auto dequant_kv = [&]() {
    const int key = t >> 5;
    const int col16 = t & 31;
    const float row_scale = ksc[key];
    const uint4 raw4 = *reinterpret_cast<const uint4*>(kv8 + key * KW + col16 * 16);
    const uint32_t words[4] = {raw4.x, raw4.y, raw4.z, raw4.w};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      uint4 out_vec;
      __nv_bfloat162* out2 = reinterpret_cast<__nv_bfloat162*>(&out_vec);
      const uint32_t w0 = words[half * 2], w1 = words[half * 2 + 1];
      const uint16_t pairs[4] = {
          static_cast<uint16_t>(w0 & 0xffffu), static_cast<uint16_t>(w0 >> 16),
          static_cast<uint16_t>(w1 & 0xffffu), static_cast<uint16_t>(w1 >> 16),
      };
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float2 v = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pairs[p], __NV_E4M3)));
        out2[p] = __floats2bfloat162_rn(__fmul_rn(v.x, row_scale), __fmul_rn(v.y, row_scale));
      }
      *reinterpret_cast<uint4*>(kvs + wide(key, col16 * 2 + half)) = out_vec;
    }
  };
  float m[MT][2], l[MT][2], o[MT][8][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int e = 0; e < 2; ++e) m[i][e] = -INFINITY, l[i][e] = 0.0f;
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;
  for (int idx = t; idx < HB * (KW / 8); idx += 512) {
    const int hd = idx / (KW / 8), u = idx % (KW / 8);
    cp16(qs + wide<KW>(hd, u), qa + (r * heads + hd) * KW + u * 8, true);
  }
  commit();
  prefetch_kv8(0);
  wait<0>();
  __syncwarp();
  dequant_kv();
  for (int64_t tile = 0; tile < tiles; ++tile) {
    __syncthreads();
    if (tile + 1 < tiles) prefetch_kv8(tile + 1);
    const int64_t first = tile * KT64;
    const int h16 = wg * 32 + hh * 16;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_start = ks * (KW / 2);
#pragma unroll 4
    for (int kk = 0; kk < KW / 2; kk += 32) {
      const int k_at = k_start + kk;
      uint32_t a0[4], a1[4], b[4];
      ldm4<false>(a0, qs + wide<KW>(h16 + (lane & 15), (k_at >> 3) + (lane >> 4)));
      ldm4<false>(a1, qs + wide<KW>(h16 + (lane & 15), ((k_at + 16) >> 3) + (lane >> 4)));
      ldm4<false>(b, kvs + wide<KW>(kg * 8 + (lane & 7), (k_at >> 3) + (lane >> 3)));
      glm_router::mma16816(acc, a0, b);
      glm_router::mma16816(acc, a1, b + 2);
    }
    if (ks == 1) {
      const int col = kg * 8 + q * 2;
      qkp[(h16 + g) * KT64 + col] = acc[0];
      qkp[(h16 + g) * KT64 + col + 1] = acc[1];
      qkp[(h16 + 8 + g) * KT64 + col] = acc[2];
      qkp[(h16 + 8 + g) * KT64 + col + 1] = acc[3];
    }
    __syncthreads();
    float sc[4];
    if (ks == 0) {
      const int col = kg * 8 + q * 2;
      acc[0] += qkp[(h16 + g) * KT64 + col];
      acc[1] += qkp[(h16 + g) * KT64 + col + 1];
      acc[2] += qkp[(h16 + 8 + g) * KT64 + col];
      acc[3] += qkp[(h16 + 8 + g) * KT64 + col + 1];
      for (int e = 0; e < 2; ++e) {
        const int64_t ki = first + kg * 8 + q * 2 + e;
        const bool ok = ki < n;
        sc[e] = ok ? __fmul_rn(acc[e], scale) : -INFINITY;
        sc[e + 2] = ok ? __fmul_rn(acc[e + 2], scale) : -INFINITY;
      }
      for (int hf = 0; hf < 2; ++hf) {
        const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
        if (q == 0) red[(h16 + hf * 8 + g) * 2 + kg] = mx;
      }
    }
    __syncthreads();
    // All warps read red[hr*2..hr*2+1]; ks==0 writes disjoint stat[hr*2+kg] -> saves 1 full 512-thread barrier/tile.
    float alpha[MT][2];
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const int hr = wg * 32 + i * 16 + hf * 8 + g;
        const float tm = fmaxf(red[hr * 2], red[hr * 2 + 1]);
        const bool active = tm != -INFINITY;
        const float nm = active ? fmaxf(m[i][hf], tm) : m[i][hf];
        alpha[i][hf] = active ? (m[i][hf] == -INFINITY ? 0.0f : glm_triton::exp_approx(m[i][hf] - nm)) : 1.0f;
        if (ks == 0 && i == hh) {
          float p[2];
          for (int e = 0; e < 2; ++e) {
            const int64_t ki = first + kg * 8 + q * 2 + e;
            const bool ok = ki < n;
            p[e] = active && ok ? glm_triton::exp_approx(sc[hf * 2 + e] - nm) : 0.0f;
          }
          const int col = kg * 8 + q * 2;
          *reinterpret_cast<__nv_bfloat162*>(ps + narrow16(hr, col >> 3) + (col & 7)) = __floats2bfloat162_rn(p[0], p[1]);
          const float s = quad_sum(p[0] + p[1]);
          if (q == 0) stat[hr * 2 + kg] = s;
        }
        m[i][hf] = nm;
      }
    __syncthreads();
    for (int i = 0; i < MT; ++i)
      for (int hf = 0; hf < 2; ++hf) {
        const int hr = wg * 32 + i * 16 + hf * 8 + g;
        l[i][hf] = __fmaf_rn(l[i][hf], alpha[i][hf], stat[hr * 2] + stat[hr * 2 + 1]);
      }
    for (int i = 0; i < MT; ++i)
      for (int j = 0; j < 8; ++j)
        for (int e = 0; e < 4; ++e) o[i][j][e] = __fmul_rn(o[i][j][e], alpha[i][e / 2]);
    {
      uint32_t a[MT][4];
      for (int i = 0; i < MT; ++i) ldm4<false>(a[i], ps + narrow16(wg * 32 + i * 16 + (lane & 15), (lane >> 4)));
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldm4<true>(b, kvs + wide<KW>(lane & 15, ((lw * 64 + j * 8) >> 3) + (lane >> 4)));
        for (int i = 0; i < MT; ++i) {
          glm_router::mma16816(o[i][j], a[i], b);
          glm_router::mma16816(o[i][j + 1], a[i], b + 2);
        }
      }
    }
    if (tile + 1 < tiles) {
      __syncthreads();
      wait<0>();
      __syncwarp();
      dequant_kv();
    }
  }
  for (int i = 0; i < MT; ++i) {
    const float l0 = l[i][0], l1 = l[i][1];
    const int64_t hd0 = wg * 32 + i * 16 + g, hd1 = hd0 + 8;
    __nv_bfloat16* dst0 = ol + (r * heads + hd0) * LW + lw * 64;
    __nv_bfloat16* dst1 = ol + (r * heads + hd1) * LW + lw * 64;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      *reinterpret_cast<__nv_bfloat162*>(dst0 + j * 8 + q * 2) =
          __floats2bfloat162_rn(glm_triton::div_full(o[i][j][0], l0), glm_triton::div_full(o[i][j][1], l0));
      *reinterpret_cast<__nv_bfloat162*>(dst1 + j * 8 + q * 2) =
          __floats2bfloat162_rn(glm_triton::div_full(o[i][j][2], l1), glm_triton::div_full(o[i][j][3], l1));
    }
  }
}

__device__ __forceinline__ void mma16832_fp8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int swz8_off(int row, int c) {
  return row * LW + ((c ^ ((row & 7) ^ ((row >> 3) & 1))) << 4);
}
__device__ __forceinline__ int swzp_off(int row, int c) {
  return row * 32 + ((c ^ (row & 1)) << 4);
}

// Single-pass FP8 Tensor Core MLA (QMMA.16832.F32.E4M3.E4M3, KT=32, ST=2, 0 spills):
// Uses per-head dynamic Q scale + per-tile KV scale S_tile with direct-accumulate QMMA PV (3 barriers/32-key tile)
// and zero-conflict ldmatrix.m8n8.x4.trans + PRMT V transpose. Eliminates all FP8->BF16 KV dequantization.
// Instantiated for (HB=64, WARPS=16, 512t) on TP=1 and (HB=32, WARPS=8, 256t) on TP=2.
template <int HB, int WARPS, bool SINGLE_BUF = false>
__device__ void chunks_fp8_tc_direct_body(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                          const int* pos, const int* tok, const int* cnt, __nv_bfloat16* ol,
                                          int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                                          const int* pt, int64_t pstep) {
  constexpr int KT32 = 32, MT = 2, KW = LW;
  constexpr int KEYS_PER_WARP = KT32 / WARPS;
  constexpr int ST = SINGLE_BUF ? 1 : 2;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* qs8 = smem;                               // HB * 512 B
  unsigned char* kv8_ring = qs8 + HB * KW;                 // ST * 32 * 512 B
  unsigned char* ps8 = kv8_ring + ST * KT32 * KW;          // HB * 32 B
  float* qsc = reinterpret_cast<float*>(ps8 + HB * KT32);  // HB * 4 B
  float* ksc_ring = qsc + HB;                              // ST * 128 B
  float* red = ksc_ring + ST * KT32;                       // HB * 16 B
  float* stat = red + HB * 4;                              // HB * 16 B
  float* m_sh = stat + HB * 4;                             // HB * 4 B
  float* m_next = m_sh + HB;                               // HB * 4 B
  float* l_sh = m_next + HB;                               // HB * 4 B
  float* alp_sh = l_sh + HB;                               // HB * 4 B
  float* s_sh = alp_sh + HB;                               // 16 B (running S_tile, 448/S_tile, S_prev/S_tile)

  const int t = threadIdx.x, lane = t & 31, warp = t >> 5, g = lane >> 2, q = lane & 3;
  const int qk_h16 = (warp >> 2) * 16;
  const int qk_kg = warp & 3;
  const int wg = warp >> 3, lw = warp & 7;

  if (t < HB) {
    m_sh[t] = -INFINITY;
    l_sh[t] = 0.0f;
  }
  if (t == 0) s_sh[0] = 0.0f;

  const int64_t r = sparse ? (int64_t)blockIdx.x : (rows - 1 - (int64_t)blockIdx.x);
  const int64_t n = sparse ? (int64_t)cnt[r] : ((int64_t)pos[0] + r + 1);
  if (n <= 0) return;
  const int64_t tiles = (n + KT32 - 1) / KT32;

  for (int h = warp; h < HB; h += WARPS) {
    const __nv_bfloat16* qr = qa + (r * heads + h) * KW;
    float amax = 0.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(qr + (u * 32 + lane) * 2);
      const float2 f2 = __bfloat1622float2(b2);
      amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc_h = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_h = (amax > 0.0f) ? (448.0f / amax) : 0.0f;
    if (lane == 0) qsc[h] = sc_h * scale;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const int col = (u * 32 + lane) * 2;
      const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(qr + col);
      const float2 f2 = __bfloat1622float2(b2);
      const __nv_fp8_storage_t e0 = __nv_cvt_float_to_fp8(f2.x * inv_h, __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8_storage_t e1 = __nv_cvt_float_to_fp8(f2.y * inv_h, __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint16_t*>(qs8 + swz8_off(h, col >> 4) + (col & 15)) =
          static_cast<uint16_t>(e0) | (static_cast<uint16_t>(e1) << 8);
    }
  }

  auto prefetch_kv8 = [&](int64_t tile, int st) {
    unsigned char* dst_kv = kv8_ring + st * KT32 * KW;
    float* dst_ksc = ksc_ring + st * KT32;
    const int64_t first = tile * KT32;
#pragma unroll
    for (int kk = 0; kk < KEYS_PER_WARP; ++kk) {
      const int key = warp * KEYS_PER_WARP + kk;
      const int64_t ki = first + key;
      const bool ok = ki < n;
      int64_t page = 0;
      int row = 0;
      if (lane == 0) {
        if (ok) {
          const int s = sparse ? tok[r * w + ki] : (int)ki;
          page = (int64_t)pt[s >> 9] * pstep;
          row = s & (CH - 1);
          dst_ksc[key] = *reinterpret_cast<const float*>(reinterpret_cast<const unsigned char*>(scales) + page + row * 4);
        } else {
          dst_ksc[key] = 0.0f;
        }
      }
      const unsigned p_lo = __shfl_sync(0xffffffffu, (unsigned)(page & 0xffffffffu), 0);
      const unsigned p_hi = __shfl_sync(0xffffffffu, (unsigned)((uint64_t)page >> 32), 0);
      page = (int64_t)(((uint64_t)p_hi << 32) | p_lo);
      row = __shfl_sync(0xffffffffu, row, 0);
      cp16(dst_kv + swz8_off(key, lane), lc + page + (int64_t)row * LW + lane * 16, ok);
    }
    commit();
  };

  float o[MT][8][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[i][j][e] = 0.0f;

  prefetch_kv8(0, 0);
  wait<0>();
  __syncthreads();

  for (int64_t tile = 0; tile < tiles; ++tile) {
    const int st = SINGLE_BUF ? 0 : (int)(tile & 1);
    const unsigned char* kv8 = kv8_ring + st * KT32 * KW;
    const float* ksc = ksc_ring + st * KT32;
    const int64_t first = tile * KT32;

    if (warp == 0) {
      float km = ksc[lane];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, off));
      if (lane == 0) {
        const float s_prev = s_sh[0];
        const float s_new = fmaxf(km, 1e-12f);
        s_sh[0] = s_new;
        s_sh[1] = 448.0f / s_new;
        s_sh[2] = (s_prev > 0.0f) ? (s_prev / s_new) : 1.0f;
      }
    }
    if constexpr (!SINGLE_BUF) {
      if (tile + 1 < tiles) prefetch_kv8(tile + 1, st ^ 1);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int a_row = qk_h16 + (lane & 15);
    const int b_row = qk_kg * 8 + (lane & 7);
#pragma unroll 4
    for (int kc = 0; kc < 32; kc += 4) {
      uint32_t af0[4], af1[4], bf[4];
      ldm4<false>(af0, qs8 + swz8_off(a_row, kc + (lane >> 4)));
      ldm4<false>(bf, kv8 + swz8_off(b_row, kc + (lane >> 3)));
      mma16832_fp8(acc, af0, bf[0], bf[1]);
      ldm4<false>(af1, qs8 + swz8_off(a_row, kc + 2 + (lane >> 4)));
      mma16832_fp8(acc, af1, bf[2], bf[3]);
    }
    const float q0 = qsc[qk_h16 + g], q1 = qsc[qk_h16 + 8 + g];
    const int k0 = qk_kg * 8 + q * 2;
    const bool ok0 = (first + k0) < n, ok1 = (first + k0 + 1) < n;
    const float ks0 = ksc[k0], ks1 = ksc[k0 + 1];
    float sc[4];
    sc[0] = ok0 ? (acc[0] * q0 * ks0) : -INFINITY;
    sc[1] = ok1 ? (acc[1] * q0 * ks1) : -INFINITY;
    sc[2] = ok0 ? (acc[2] * q1 * ks0) : -INFINITY;
    sc[3] = ok1 ? (acc[3] * q1 * ks1) : -INFINITY;

    for (int hf = 0; hf < 2; ++hf) {
      const float mx = quad_max(fmaxf(sc[hf * 2], sc[hf * 2 + 1]));
      if (q == 0) red[(qk_h16 + hf * 8 + g) * 4 + qk_kg] = mx;
    }
    __syncthreads();

    const float p_mul0 = ks0 * s_sh[1];
    const float p_mul1 = ks1 * s_sh[1];
    const float s_ratio = s_sh[2];
    for (int hf = 0; hf < 2; ++hf) {
      const int hr = qk_h16 + hf * 8 + g;
      const float tm = fmaxf(fmaxf(red[hr * 4 + 0], red[hr * 4 + 1]), fmaxf(red[hr * 4 + 2], red[hr * 4 + 3]));
      const float om = m_sh[hr];
      const bool active = tm != -INFINITY;
      const float nm = active ? fmaxf(om, tm) : om;
      if (qk_kg == 0 && q == 0) {
        alp_sh[hr] = active ? (om == -INFINITY ? 0.0f : glm_triton::exp_approx(om - nm)) : 1.0f;
        m_next[hr] = nm;
      }
      const float p0 = (active && ok0) ? glm_triton::exp_approx(sc[hf * 2 + 0] - nm) : 0.0f;
      const float p1 = (active && ok1) ? glm_triton::exp_approx(sc[hf * 2 + 1] - nm) : 0.0f;
      const float s_sum = quad_sum(p0 + p1);
      if (q == 0) stat[hr * 4 + qk_kg] = s_sum;
      const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(p0 * p_mul0, __NV_SATFINITE, __NV_E4M3);
      const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(p1 * p_mul1, __NV_SATFINITE, __NV_E4M3);
      const int col = qk_kg * 8 + q * 2;
      *reinterpret_cast<uint16_t*>(ps8 + swzp_off(hr, col >> 4) + (col & 15)) =
          static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    }
    __syncthreads();

    if (t < HB) {
      const float ssum = (stat[t * 4 + 0] + stat[t * 4 + 1]) + (stat[t * 4 + 2] + stat[t * 4 + 3]);
      l_sh[t] = __fmaf_rn(l_sh[t], alp_sh[t], ssum);
      m_sh[t] = m_next[t];
    }

    for (int i = 0; i < MT; ++i) {
      const float a0 = alp_sh[wg * 32 + i * 16 + g] * s_ratio;
      const float a1 = alp_sh[wg * 32 + i * 16 + 8 + g] * s_ratio;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[i][j][0] = __fmul_rn(o[i][j][0], a0);
        o[i][j][1] = __fmul_rn(o[i][j][1], a0);
        o[i][j][2] = __fmul_rn(o[i][j][2], a1);
        o[i][j][3] = __fmul_rn(o[i][j][3], a1);
      }
    }

    {
      uint32_t ap[MT][4];
#pragma unroll
      for (int i = 0; i < MT; ++i) ldm4<false>(ap[i], ps8 + swzp_off(wg * 32 + i * 16 + (lane & 15), (lane >> 4)));
      const int v_row = ((lane >> 4) & 1) * 16 + (lane & 7) * 2 + ((lane >> 3) & 1);
      const int base_c = lw * 4;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        uint32_t u[4];
        ldm4<true>(u, kv8 + swz8_off(v_row, base_c + c));
        const uint32_t b_ev0 = __byte_perm(u[0], u[1], 0x6240);
        const uint32_t b_ev1 = __byte_perm(u[2], u[3], 0x6240);
        const uint32_t b_od0 = __byte_perm(u[0], u[1], 0x7351);
        const uint32_t b_od1 = __byte_perm(u[2], u[3], 0x7351);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
          mma16832_fp8(o[i][2 * c + 0], ap[i], b_ev0, b_ev1);
          mma16832_fp8(o[i][2 * c + 1], ap[i], b_od0, b_od1);
        }
      }
    }
    if (tile + 1 < tiles) {
      if constexpr (SINGLE_BUF) {
        __syncthreads();
        prefetch_kv8(tile + 1, 0);
      }
      wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();

  const float s_final = s_sh[0] * (1.0f / 448.0f);
  for (int i = 0; i < MT; ++i) {
    const int64_t hd0 = wg * 32 + i * 16 + g, hd1 = hd0 + 8;
    const float inv0 = glm_triton::div_full(s_final, l_sh[hd0]);
    const float inv1 = glm_triton::div_full(s_final, l_sh[hd1]);
    __nv_bfloat16* dst0 = ol + (r * heads + hd0) * LW + lw * 64;
    __nv_bfloat16* dst1 = ol + (r * heads + hd1) * LW + lw * 64;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const float* ev = o[i][2 * c + 0];
      const float* od = o[i][2 * c + 1];
      uint2 p0, p1;
      __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&p0);
      __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&p1);
      b0[0] = __floats2bfloat162_rn(ev[0] * inv0, od[0] * inv0);
      b0[1] = __floats2bfloat162_rn(ev[1] * inv0, od[1] * inv0);
      b1[0] = __floats2bfloat162_rn(ev[2] * inv1, od[2] * inv1);
      b1[1] = __floats2bfloat162_rn(ev[3] * inv1, od[3] * inv1);
      *reinterpret_cast<uint2*>(dst0 + c * 16 + q * 4) = p0;
      *reinterpret_cast<uint2*>(dst1 + c * 16 + q * 4) = p1;
    }
  }
}

__device__ void chunks_64_fp8_tc_direct(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                        const int* pos, const int* tok, const int* cnt, __nv_bfloat16* ol,
                                        int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                                        const int* pt, int64_t pstep) {
  chunks_fp8_tc_direct_body<64, 16>(qa, lc, scales, pos, tok, cnt, ol, rows, heads, w, scale, sparse, pt, pstep);
}

__device__ void chunks_32_fp8_tc_direct(const __nv_bfloat16* qa, const unsigned char* lc, const float* scales,
                                        const int* pos, const int* tok, const int* cnt, __nv_bfloat16* ol,
                                        int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                                        const int* pt, int64_t pstep) {
  chunks_fp8_tc_direct_body<32, 8, true>(qa, lc, scales, pos, tok, cnt, ol, rows, heads, w, scale, sparse, pt, pstep);
}

// Sparse / decode chunked attention: one warp per key tile...
}  // namespace glm_attn

// Ling-3.1's forms on the latent: per-rank merge, q absorb and v expand at D-wide heads, rope, head gate.
namespace tf_mla {

using namespace glm_triton;

// tf_glm_merge's loop (kept apart: GLM's SASS) over one rank's chunks of a split cache; o, m, l kept in fp32.
__device__ __forceinline__ void merge_part(const float* po, const float* pm, const float* pl, float* qo, float* qm,
                                           float* ql, int64_t rows, int64_t heads, int nch) {
  constexpr int LW = glm_attn::LW;
  const int64_t r = blockIdx.x, h = blockIdx.y;
  const int k0 = threadIdx.x * 4;
  float m = -INFINITY, l = 0.0f, o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < nch; ++c) {
    const int64_t base = (c * rows + r) * heads + h;
    const float cm = pm[base], cl = pl[base];
    const bool active = cl > 0.0f;
    const float nm = active ? fmaxf(m, cm) : m;
    const float b = active ? glm_triton::exp_approx(cm - nm) : 0.0f;
    if (c == 0) {
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(b, po[base * LW + k0 + j], 0.0f);
      l = __fmaf_rn(b, cl, 0.0f);
    } else {
      const float a = active ? (m == -INFINITY ? 0.0f : glm_triton::exp_approx(m - nm)) : 1.0f;
      for (int j = 0; j < 4; ++j) o[j] = __fmaf_rn(o[j], a, __fmul_rn(b, po[base * LW + k0 + j]));
      l = __fmaf_rn(l, a, __fmul_rn(b, cl));
    }
    m = nm;
  }
  for (int j = 0; j < 4; ++j) qo[(r * heads + h) * LW + k0 + j] = o[j];
  if (threadIdx.x == 0) {
    qm[r * heads + h] = m;
    ql[r * heads + h] = l;
  }
}

// tf_glm_absorb_q's arithmetic at D-wide q_nope: q rows qs apart a head, qa rows qaw apart (the roped columns after).
template <int D>
__device__ __forceinline__ void absorb_q(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa,
                                         int64_t rows, int64_t heads, int64_t rb, int64_t qs, int64_t qaw) {
  constexpr int LW = 512, R = D / 32;
  __shared__ float smem[128];
  const int t = threadIdx.x, k0 = t >> 2, nq = t & 3, warp = t >> 5;
  const int64_t h = blockIdx.x, n0 = (int64_t)blockIdx.y * 32 + nq * 8, r0 = blockIdx.z * rb;
  float w[R][8];
  for (int rep = 0; rep < R; ++rep)
    for (int j = 0; j < 8; ++j) w[rep][j] = bf(wk[(h * D + k0 + 32 * rep) * LW + n0 + j]);
  for (int64_t r = r0; r < r0 + rb && r < rows; ++r) {
    float qv[R];
    for (int rep = 0; rep < R; ++rep) qv[rep] = bf(q[(r * heads + h) * qs + k0 + 32 * rep]);
    for (int j = 0; j < 8; ++j) {
      float a = fmul(w[1][j], qv[1]);
      a = __fmaf_rn(w[0][j], qv[0], a);
      for (int rep = 2; rep < R; ++rep) a = __fmaf_rn(w[rep][j], qv[rep], a);
      for (int o = 16; o >= 4; o >>= 1) a = a + __shfl_xor_sync(0xffffffffu, a, o);
      if ((t & 28) == 0) smem[(nq * 8 + j) * 4 + warp] = a;
    }
    __syncthreads();
    float v = smem[t];
    v = v + __shfl_xor_sync(0xffffffffu, v, 2);
    v = v + __shfl_xor_sync(0xffffffffu, v, 1);
    if ((t & 3) == 0) qa[(r * heads + h) * qaw + (int64_t)blockIdx.y * 32 + t / 4] = __float2bfloat16_rn(v);
    __syncthreads();
  }
}

// tf_glm_expand_v's arithmetic at DV-wide v heads.
template <int DV>
__device__ __forceinline__ void expand_v(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out,
                                         int64_t rows, int64_t heads, int64_t rb) {
  constexpr int LW = 512;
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

// GPT-J pairs, block (row, head) of 32: x + r xs + h xh into out + r os + h oh, in place ok; cos and sin times scale.
__device__ __forceinline__ void rope(const __nv_bfloat16* x, int64_t xs, int64_t xh, __nv_bfloat16* out, int64_t os,
                                     int64_t oh, const int* pos, const float* inv_freq, float scale) {
  const int64_t r = blockIdx.x, h = blockIdx.y;
  const int i = threadIdx.x;  // pair i at angle fp32 inv_freq[i] (pos + r); explicit rn ops, no fma contraction
  const __nv_bfloat16* src = x + r * xs + h * xh + 2 * i;
  const float x0 = bf(src[0]), x1 = bf(src[1]);
  float s, c;
  sincosf(__fmul_rn(inv_freq[i], (float)((int64_t)pos[0] + r)), &s, &c);
  s = __fmul_rn(s, scale);  // YaRN's attention factor on cos and sin (exact at 1)
  c = __fmul_rn(c, scale);
  __nv_bfloat16* dst = out + r * os + h * oh + 2 * i;
  dst[0] = __float2bfloat16_rn(__fsub_rn(__fmul_rn(x0, c), __fmul_rn(x1, s)));
  dst[1] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(x1, c), __fmul_rn(x0, s)));
}

// The head-wise output gate: o [rows][heads][dv] times bf16(sigmoid(float(g [rows][gs], column h))), rounded to bf16.
__device__ __forceinline__ void gate(__nv_bfloat16* o, int64_t heads, const __nv_bfloat16* g, int64_t gs) {
  const int64_t r = blockIdx.x, h = blockIdx.y, dv = blockDim.x;
  const float z = bf(g[r * gs + h]);
  const float s = rbf(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(0.0f - z))));
  __nv_bfloat16* p = o + (r * heads + h) * dv + threadIdx.x;
  *p = __float2bfloat16_rn(__fmul_rn(bf(*p), s));
}

}  // namespace tf_mla
