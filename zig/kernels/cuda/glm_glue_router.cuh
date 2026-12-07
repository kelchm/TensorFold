// GLM's router mma helpers for the glue image: the m16n8k16 wrapper and register pairs from glm_router_mma.cuh.
#pragma once

#include "glm_pdl.cuh"
#include "glm_router_mma.cuh"

// Single-CTA warp-split-K decode router (M <= 16, 8 warps = 8 K-slices of D/8, bit-identical to router_tile(SK=8) + slice_sum).
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_router_wsk8(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
                       float* __restrict__ OUT, int64_t M, int64_t x_ld, int64_t D, int64_t E) {
  glm_pdl::enter();
  constexpr int KC2 = 32, LD2 = KC2 + 8, XR = 16, EB = 8, ROWS = XR + EB;
  __shared__ __align__(16) __nv_bfloat16 tile[2][8][ROWS][LD2];
  __shared__ float red[8][16][8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int e0 = blockIdx.x * EB, m0 = blockIdx.y * XR;
  const int K = (int)(D >> 3);
  const int k_base = warp * K;
  const int xr = min(XR, (int)(M - m0));
  const int stages = K / KC2;

  for (int st = 0; st < 2; ++st) {
    for (int v = lane; v < (XR - xr) * (KC2 / 8); v += 32) {
      const int r = xr + v / (KC2 / 8), u = v % (KC2 / 8);
      *reinterpret_cast<uint4*>(&tile[st][warp][r][u * 8]) = make_uint4(0, 0, 0, 0);
    }
  }
  auto load_warp = [&](int st) {
    const int k0 = k_base + st * KC2, buf = st & 1;
    for (int v = lane; v < (xr + EB) * (KC2 / 8); v += 32) {
      const int i = v / (KC2 / 8), u = v % (KC2 / 8);
      const bool x_row = i < xr;
      const int row = x_row ? i : XR + i - xr;
      const int r = x_row ? m0 + i : e0 + i - xr;
      const bool ok = x_row || r < E;
      const __nv_bfloat16* src = x_row ? (X + (int64_t)r * x_ld + k0 + u * 8)
                                       : (W + (int64_t)(ok ? r : 0) * D + k0 + u * 8);
      qmm_frag::cp16z(&tile[buf][warp][row][u * 8], src, ok);
    }
    qmm_frag::commit();
  };

  float acc[4] = {};
  load_warp(0);
  for (int st = 0; st < stages; ++st) {
    if (st + 1 < stages) load_warp(st + 1);
    if (st + 1 < stages) qmm_frag::wait<1>();
    else qmm_frag::wait<0>();
    __syncwarp();
    const int buf = st & 1;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t b[2], a[4];
      qmm_frag::ldmatrix2(b, &tile[buf][warp][XR + (lane & 7)][kk * 16 + ((lane >> 3) & 1) * 8]);
      qmm_frag::ldmatrix4(a, &tile[buf][warp][lane & 15][kk * 16 + (lane >> 4) * 8]);
      qmm_frag::mma(acc, a, b[0], b[1]);
    }
    __syncwarp();
  }
  const int c0 = 2 * t;
  red[warp][g][c0] = acc[0];
  red[warp][g][c0 + 1] = acc[1];
  red[warp][g + 8][c0] = acc[2];
  red[warp][g + 8][c0 + 1] = acc[3];
  __syncthreads();
  if (threadIdx.x < xr * EB) {
    const int r = threadIdx.x >> 3, e_off = threadIdx.x & 7;
    if (e0 + e_off < E) {
      float sum = 0.0f;
#pragma unroll
      for (int s = 0; s < 8; ++s) sum += red[s][r][e_off];
      OUT[(int64_t)(m0 + r) * E + e0 + e_off] = sum;
    }
  }
}
