// Common EXL3 prompt helpers, after @BobClawblaw (#976) and MiaAI-Lab (Apache-2.0, patches 0004 and 0009).
#pragma once
#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"
namespace tf_exl3_prompt {
using namespace tf_exl3;
// One mcg tile of K2 half-bits a value (8: 4 bits, 6: 3 bits, 4: 2 bits) from shared memory into this lane's B fragments.
template <int K2>
__device__ __forceinline__ void decode_tile_p(const uint32_t* tile, int lane, uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    constexpr int TW = tile_words<K2>();
    uint32_t w[lane_words<K2>()];
    int word, offset;
    lane_start<K2>(lane, word, offset);
#pragma unroll
    for (int i = 0; i < lane_words<K2>(); ++i) {
        const int idx = word + i;
        w[i] = tile[idx >= TW ? idx - TW : idx];
    }
    decode_lane<K2, CB_MCG>(w, lane, b0, b1);
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool valid) {
    tf_common::cp16z(dst, src, valid);
}
__device__ __forceinline__ void cp_async16_l2(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(tf_common::smem(dst)), "l"(src));
}
using tf_common::cp_commit;
using tf_common::cp_wait;
using qmm_frag::ldmatrix4;
}
namespace tf_exl3_prompt {

constexpr int TPM = 64, TNW = 8, TMT = 16 / TNW, TNB = TPM / 8, TT = TNW * 32, TPH = TPM / 2;
constexpr int TBK = 32, TKT = TBK / 16, TSTAGES = 3, TXS = TBK + 8;
template <int K2, int TKT_ = TKT>
constexpr int twords() { return 16 * TKT_ * tile_words<K2>(); }   // a stage's weight words: 16 tiles by TKT_
constexpr int GU_ES = 128 + 4, DN_ES = 256 + 4;                        // the epilogue sums' row strides (floats)
template <int XR, int K2, int TBK_ = TBK>
constexpr int tstage_halves() {
    constexpr int STRIDE = (TBK_ == 64) ? 64 : (TBK_ + 8);
    return XR * STRIDE + 2 * twords<K2, TBK_ / 16>();
}
template <int K2, int TBK_ = TBK, int TSTAGES_ = TSTAGES>
constexpr int tsmem_bytes() {
    const int gu = TSTAGES * tstage_halves<2 * TPM, K2, TBK>() * 2;   // gate and up rows apart (no shared rotation)
    const int sh = TSTAGES_ * tstage_halves<TPM, K2, TBK_>() * 2;      // shared rotation (XR == TPM) with TBK_
    const int ep = 2 * TPH * GU_ES * 4, dn = TPH * DN_ES * 4;
    const int m0 = gu > sh ? gu : sh;
    const int m1 = ep > dn ? ep : dn;
    return m0 > m1 ? m0 : m1;
}

// Which (matrix, weight tile) warp-tile q (0..15) of column block cb is.
template <int MATS>
__device__ __forceinline__ void ttile(int q, int cb, int& mat, int& nt) {
    mat = MATS == 2 ? q >> 3 : 0;
    nt = MATS == 2 ? cb * 8 + (q & 7) : cb * 16 + q;
}

// Main loop: acc[i][nb] = warp tile i x members nb * 8 .. + 7 over K; XR rows a stage (TPM if X0 == X1, else 2 TPM).
// TBK_ == 64 uses XOR-swizzled X SMEM (zero bank conflicts, 2x fewer barriers, 2x weights in flight, 256 threads active on K2=4 loadW).
template <int MATS, int XR, int K2, int TBK_ = TBK, int TSTAGES_ = TSTAGES, int CB = CB_MCG>
__device__ __forceinline__ void tmain(const half* __restrict__ X0, const half* __restrict__ X1, const uint64_t* __restrict__ tp0,
        const uint64_t* __restrict__ tp1, const int* rows_sh, int cnt, int e, int K, int NTILES, int cb, int xdiv,
        half* stage, float (&acc)[TMT][TNB][4]) {
    constexpr int TKT_ = TBK_ / 16;
    constexpr int TXS_ = (TBK_ == 64) ? 64 : (TBK_ + 8);
    constexpr int SH = tstage_halves<XR, K2, TBK_>();
    constexpr int TW = tile_words<K2>(), PIECES = TW / 4;   // a tile's 32-bit words and 16-byte pieces
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int mat, nt_unused;
    ttile<MATS>(warp * TMT, cb, mat, nt_unused);
    const int chunks = K / TBK_;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(tp1[e]);
    const int nblocks = (cnt + 15) >> 4;   // 16-member blocks in use
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int j = 0; j < TNB; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;
    // Hoist per-thread loop-invariant X and weight cp.async source/dest offsets out of the K-chunk loop.
    constexpr int X_ITERS = (XR * (TBK_ / 8) + TT - 1) / TT;
    const half* x_src_base[X_ITERS];
    uint32_t x_dst_off[X_ITERS];
    bool x_valid[X_ITERS];
    bool x_live[X_ITERS];
#pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int m = idx / (TPM * (TBK_ / 8)), rem = idx % (TPM * (TBK_ / 8)), i = rem / (TBK_ / 8), j = rem % (TBK_ / 8);
        x_live[u] = (idx < XR * (TBK_ / 8)) && (i < nblocks * 16);
        if (x_live[u]) {
            const int r = rows_sh[i];
            x_valid[u] = r >= 0;
            x_src_base[u] = (m ? X1 : X0) + (size_t)(r < 0 ? 0 : (xdiv > 1 ? (r / xdiv) : r)) * K + j * 8;
            const int dst_j = (TBK_ == 64) ? (j ^ (i & 7)) : j;
            x_dst_off[u] = (uint32_t)(((size_t)m * TPM + i) * TXS_ + dst_j * 8);
        } else {
            x_valid[u] = false;
            x_src_base[u] = X0;
            x_dst_off[u] = 0;
        }
    }
    constexpr int W_TOTAL = 16 * TKT_ * PIECES;
    constexpr int W_ITERS = (W_TOTAL + TT - 1) / TT;
    const uint32_t* w_src_base[W_ITERS];
    uint32_t w_dst_off[W_ITERS];
    bool w_live[W_ITERS];
#pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int idx = threadIdx.x + u * TT;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            // Coalesced mapping: kk outer, q (0..15) middle, part inner -> contiguous 512B/768B bursts per warp!
            const int kk = idx / (16 * PIECES);
            const int rem = idx % (16 * PIECES);
            const int q = rem / PIECES, part = rem % PIECES;
            int wm, nt;
            ttile<MATS>(q, cb, wm, nt);
            w_src_base[u] = (wm ? T1 : T0) + ((size_t)kk * NTILES + nt) * TW + part * 4;
            w_dst_off[u] = (uint32_t)(((size_t)kk * 16 + q) * TW + part * 4);
        } else {
            w_src_base[u] = T0;
            w_dst_off[u] = 0;
        }
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk % TSTAGES_) * SH;
        const int k0 = chunk * TBK_;
#pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (x_live[u]) cp_async16(dst + x_dst_off[u], x_src_base[u] + k0, x_valid[u]);
        }
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + (size_t)XR * TXS_);
        const size_t w_off = (size_t)chunk * w_chunk_stride;
#pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            if (w_live[u]) cp_async16_l2(wdst + w_dst_off[u], w_src_base[u] + w_off);
        }
    };
    // Hoist lane_start<K2> once per thread (constant across all chunks/kk/i).
    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    auto dec_tile = [&](const uint32_t* tile, uint32_t (&ai)[4]) {
        uint32_t w[lane_words<K2>()];
#pragma unroll
        for (int ii = 0; ii < lane_words<K2>(); ++ii) {
            const int idx = lword + ii;
            w[ii] = tile[idx >= TW ? idx - TW : idx];
        }
        uint32_t b0[2], b1[2];
        decode_lane<K2, CB>(w, lane, b0, b1);
        ai[0] = b0[0]; ai[1] = b1[0]; ai[2] = b0[1]; ai[3] = b1[1];
    };
#pragma unroll
    for (int c = 0; c < TSTAGES_ - 1; ++c) {
        if (c < chunks) load(c);
        cp_commit();
    }
    for (int c = 0; c < chunks; ++c) {
        cp_wait<TSTAGES_ - 2>();
        __syncthreads();
        if (c + TSTAGES_ - 1 < chunks) load(c + TSTAGES_ - 1);
        cp_commit();
        const half* base = stage + (size_t)(c % TSTAGES_) * SH;
        const half* xs = base + (size_t)(XR == TPM ? 0 : mat) * TPM * TXS_;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + (size_t)XR * TXS_);
        if (nblocks == TPM / 16) {
#pragma unroll
            for (int kk = 0; kk < TKT_; ++kk) {
                uint32_t rx[TPM / 16][4];
#pragma unroll
                for (int jb = 0; jb < TPM / 16; ++jb) {
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    const int ch = kk * 2 + ((lane >> 3) & 1);
                    const int sc = (TBK_ == 64) ? (ch ^ (row & 7)) : ch;
                    ldmatrix4(rx[jb], xs + (size_t)row * TXS_ + sc * 8);
                }
                if constexpr (TMT == 2 && TPM / 16 == 4) {
                    uint32_t ai0[4], ai1[4];
                    dec_tile(ws + ((size_t)kk * 16 + warp * 2) * TW, ai0);
#pragma unroll
                    for (int jb = 0; jb < 2; ++jb) {
                        qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
                    }
                    dec_tile(ws + ((size_t)kk * 16 + warp * 2 + 1) * TW, ai1);
#pragma unroll
                    for (int jb = 2; jb < 4; ++jb) {
                        qmm_frag::mma_f16(acc[0][2 * jb], ai0, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[0][2 * jb + 1], ai0, rx[jb][2], rx[jb][3]);
                    }
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) {
                        qmm_frag::mma_f16(acc[1][2 * jb], ai1, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[1][2 * jb + 1], ai1, rx[jb][2], rx[jb][3]);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < TMT; ++i) {
                        uint32_t ai[4];
                        dec_tile(ws + ((size_t)kk * 16 + warp * TMT + i) * TW, ai);
#pragma unroll
                        for (int jb = 0; jb < TPM / 16; ++jb) {
                            qmm_frag::mma_f16(acc[i][2 * jb], ai, rx[jb][0], rx[jb][1]);
                            qmm_frag::mma_f16(acc[i][2 * jb + 1], ai, rx[jb][2], rx[jb][3]);
                        }
                    }
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < TKT_; ++kk) {
                uint32_t rx[TPM / 16][4];
#pragma unroll
                for (int jb = 0; jb < TPM / 16; ++jb) {
                    if (jb < nblocks) {
                        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                        const int ch = kk * 2 + ((lane >> 3) & 1);
                        const int sc = (TBK_ == 64) ? (ch ^ (row & 7)) : ch;
                        ldmatrix4(rx[jb], xs + (size_t)row * TXS_ + sc * 8);
                    }
                }
#pragma unroll
                for (int i = 0; i < TMT; ++i) {
                    uint32_t ai[4];
                    dec_tile(ws + ((size_t)kk * 16 + warp * TMT + i) * TW, ai);
#pragma unroll
                    for (int jb = 0; jb < TPM / 16; ++jb) {
                        if (jb < nblocks) {
                            qmm_frag::mma_f16(acc[i][2 * jb], ai, rx[jb][0], rx[jb][1]);
                            qmm_frag::mma_f16(acc[i][2 * jb + 1], ai, rx[jb][2], rx[jb][3]);
                        }
                    }
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();   // the stages become the epilogue's sums
}

// acc (members TPH * hf .. + TPH - 1) -> E[member - TPH * hf][col] fp32, row stride ES; col0: first tile's column.
__device__ __forceinline__ void tspill(float* E, int ES, int col0, const float (&acc)[TMT][TNB][4], int hf) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int i = 0; i < TMT; ++i)
#pragma unroll
        for (int q = 0; q < TPM / 16; ++q) {
            const int nb = hf * (TPM / 16) + q;
            const int tok = q * 8 + 2 * t, col = col0 + i * 16 + g;
            E[(size_t)tok * ES + col] = acc[i][nb][0];
            E[(size_t)(tok + 1) * ES + col] = acc[i][nb][1];
            E[(size_t)tok * ES + col + 8] = acc[i][nb][2];
            E[(size_t)(tok + 1) * ES + col + 8] = acc[i][nb][3];
        }
}

template <int XR, int K2, int TBK_ = TBK, int TSTAGES_ = TSTAGES, int CB = CB_MCG>
__device__ __forceinline__ void tgateup(const half* __restrict__ Xg, const half* __restrict__ Xu, const uint64_t* __restrict__ Tg,
        const uint64_t* __restrict__ Tu, const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
        const half* __restrict__ svh_g, const half* __restrict__ svh_u, const half* __restrict__ suh_d, half* __restrict__ xd,
        int K, int N, int xdiv, float limit, int act_mode, unsigned char* smem_raw, int* rows_sh) {
    const int cb = blockIdx.x, item = blockIdx.y;
    if (item >= counts[0]) return;
    const int e = items[3 * item], first = items[3 * item + 1], cnt = items[3 * item + 2];
    if (threadIdx.x < TPM) rows_sh[threadIdx.x] = (int)threadIdx.x < cnt ? members[first + threadIdx.x] : -1;
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[TMT][TNB][4];
    tmain<2, XR, K2, TBK_, TSTAGES_, CB>(Xg, Xu, Tg, Tu, rows_sh, cnt, e, K, N >> 4, cb, xdiv, reinterpret_cast<half*>(smem_raw), acc);
    float* Eg = reinterpret_cast<float*>(smem_raw);
    int mat, nt;
    ttile<2>(warp * TMT, cb, mat, nt);
    const int col0 = (nt - cb * 8) * 16;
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
        if (hf) __syncthreads();   // the first half's rows are read
        tspill(Eg + (size_t)mat * TPH * GU_ES, GU_ES, col0, acc, hf);
        __syncthreads();
        for (int i = warp; i < TPH && hf * TPH + i < cnt; i += TNW) {
            const int p = rows_sh[hf * TPH + i];
            const float4 g4 = *reinterpret_cast<const float4*>(Eg + (size_t)i * GU_ES + 4 * lane);
            const float4 u4 = *reinterpret_cast<const float4*>(Eg + (size_t)(TPH + i) * GU_ES + 4 * lane);
            float gv[4] = {g4.x, g4.y, g4.z, g4.w};
            float uv[4] = {u4.x, u4.y, u4.z, u4.w};
            fwht128(gv, lane);
            fwht128(uv, lane);
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gg = gv[j] * HAD_SCALE * fsg[j];
                float uu = uv[j] * HAD_SCALE * fsu[j];
                if (act_mode == 0) { gg = bf16r(gg); uu = bf16r(uu); }
                if (limit > 0) { gg = upTo(gg, limit); uu = within(uu, limit); }
                float act = gg / (1.f + expf(-gg));
                if (act_mode == 0) act = bf16r(act);
                act *= uu;
                if (act_mode == 0) act = bf16r(act);
                v[j] = act * fsd[j];
            }
            fwht128(v, lane);
            half* o = xd + (size_t)p * N + n;
            uint2 packed;
            __half2* h2 = reinterpret_cast<__half2*>(&packed);
            h2[0] = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
            h2[1] = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
            *reinterpret_cast<uint2*>(o) = packed;
        }
    }
}

// Down-projection main loop with MT_W=1 (8 warps x 1 tile = 128 cols/CTA):
// Coalesced kk-outer L2::256B weight cp.async + ldmatrix4-before-decode + double-buffered ai + optional contiguous Xd[first+i].
template <int K2, int ST = 4, int CB = CB_MCG>
__device__ __forceinline__ void tmain_m1_k64(const half* __restrict__ X0, const uint64_t* __restrict__ tp0,
        const int* rows_sh, int cnt, int e, int K, int NTILES, int cb, half* stage, float (&acc)[TNB][4], int contig_first = -1) {
    constexpr int TKT_ = 4, TW = tile_words<K2>(), PIECES = TW / 4;
    constexpr int SH = TPM * 64 + 2 * 8 * TKT_ * TW;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunks = K / 64;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(tp0[e]);
    const int nblocks = (cnt + 15) >> 4;
#pragma unroll
    for (int j = 0; j < TNB; ++j)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[j][c] = 0.f;
    constexpr int X_ITERS = (TPM * 8 + TT - 1) / TT;
    const half* x_src_base[X_ITERS];
    uint32_t x_dst_off[X_ITERS];
    bool x_valid[X_ITERS], x_live[X_ITERS];
#pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int idx = threadIdx.x + u * TT;
        const int i = idx >> 3, j = idx & 7;
        x_live[u] = (i < nblocks * 16);
        if (x_live[u]) {
            const int r = (contig_first >= 0) ? (i < cnt ? contig_first + i : -1) : rows_sh[i];
            x_valid[u] = r >= 0;
            x_src_base[u] = X0 + (size_t)(r < 0 ? 0 : r) * K + j * 8;
            x_dst_off[u] = (uint32_t)(i * 64 + (j ^ (i & 7)) * 8);
        } else {
            x_valid[u] = false; x_src_base[u] = X0; x_dst_off[u] = 0;
        }
    }
    constexpr int W_TOTAL = 8 * TKT_ * PIECES;
    constexpr int W_ITERS = (W_TOTAL + TT - 1) / TT;
    const uint32_t* w_src_base[W_ITERS];
    uint32_t w_dst_off[W_ITERS];
    bool w_live[W_ITERS];
#pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int idx = threadIdx.x + u * TT;
        w_live[u] = idx < W_TOTAL;
        if (w_live[u]) {
            const int kk = idx / (8 * PIECES);
            const int rem = idx % (8 * PIECES);
            const int q = rem / PIECES, part = rem % PIECES;
            const int nt = cb * 8 + q;
            w_src_base[u] = T0 + ((size_t)kk * NTILES + nt) * TW + part * 4;
            w_dst_off[u] = (uint32_t)((kk * 8 + q) * TW + part * 4);
        } else {
            w_src_base[u] = T0; w_dst_off[u] = 0;
        }
    }
    const size_t w_chunk_stride = (size_t)TKT_ * NTILES * TW;
    auto load = [&](int chunk) {
        half* dst = stage + (size_t)(chunk % ST) * SH;
        const int k0 = chunk * 64;
#pragma unroll
        for (int u = 0; u < X_ITERS; ++u)
            if (x_live[u]) cp_async16(dst + x_dst_off[u], x_src_base[u] + k0, x_valid[u]);
        uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + TPM * 64);
        const size_t w_off = (size_t)chunk * w_chunk_stride;
#pragma unroll
        for (int u = 0; u < W_ITERS; ++u)
            if (w_live[u]) cp_async16_l2(wdst + w_dst_off[u], w_src_base[u] + w_off);
    };
    int lword, loff;
    lane_start<K2>(lane, lword, loff);
    const int w1_k5 = (lword + 1 >= TW) ? 0 : (lword + 1);
    auto dec_w = [&](const uint32_t* tile, uint32_t (&ai)[4]) {
        if constexpr (K2 == 5 && CB == CB_MUL1) {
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
        } else {
            uint32_t w[lane_words<K2>()];
#pragma unroll
            for (int ii = 0; ii < lane_words<K2>(); ++ii) {
                const int idx = lword + ii;
                w[ii] = tile[idx >= TW ? idx - TW : idx];
            }
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w, lane, b0, b1);
            ai[0] = b0[0]; ai[1] = b1[0]; ai[2] = b0[1]; ai[3] = b1[1];
        }
    };
    if constexpr (K2 == 5 && CB == CB_MUL1 && ST == 4) {
        const bool full = (cnt == TPM);
        if (full) {
            auto load_full = [&](int chunk) {
                half* dst = stage + (size_t)(chunk & 3) * SH;
                const int k0 = chunk * 64;
                cp_async16_l2(dst + x_dst_off[0], x_src_base[0] + k0);
                cp_async16_l2(dst + x_dst_off[1], x_src_base[1] + k0);
                uint32_t* wdst = reinterpret_cast<uint32_t*>(dst + TPM * 64);
                const size_t w_off = (size_t)chunk * w_chunk_stride;
#pragma unroll
                for (int u = 0; u < W_ITERS; ++u)
                    if (w_live[u]) cp_async16_l2(wdst + w_dst_off[u], w_src_base[u] + w_off);
            };
#pragma unroll
            for (int c = 0; c < ST - 1; ++c) {
                if (c < chunks) load_full(c);
                cp_commit();
            }
#pragma unroll 1
            for (int c = 0; c < chunks; ++c) {
                cp_wait<ST - 2>();
                __syncthreads();
                if (c + ST - 1 < chunks) load_full(c + ST - 1);
                cp_commit();
                const half* base = stage + (size_t)(c & 3) * SH;
                const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + TPM * 64);
                uint32_t ai_cur[4], ai_nxt[4], rx[4][4];
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    const int ch = (lane >> 3) & 1;
                    ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                }
                dec_w(ws + (size_t)warp * TW, ai_cur);
#pragma unroll
                for (int kk = 0; kk < TKT_; ++kk) {
                    if (kk > 0) {
#pragma unroll
                        for (int jb = 0; jb < 4; ++jb) {
                            const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                            const int ch = kk * 2 + ((lane >> 3) & 1);
                            ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                        }
                    }
#pragma unroll
                    for (int jb = 0; jb < 2; ++jb) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    if (kk + 1 < TKT_) dec_w(ws + ((size_t)(kk + 1) * 8 + warp) * TW, ai_nxt);
#pragma unroll
                    for (int jb = 2; jb < 4; ++jb) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    if (kk + 1 < TKT_) {
                        ai_cur[0] = ai_nxt[0]; ai_cur[1] = ai_nxt[1]; ai_cur[2] = ai_nxt[2]; ai_cur[3] = ai_nxt[3];
                    }
                }
            }
        } else {
#pragma unroll
            for (int c = 0; c < ST - 1; ++c) {
                if (c < chunks) load(c);
                cp_commit();
            }
#pragma unroll 1
            for (int c = 0; c < chunks; ++c) {
                cp_wait<ST - 2>();
                __syncthreads();
                if (c + ST - 1 < chunks) load(c + ST - 1);
                cp_commit();
                const half* base = stage + (size_t)(c & 3) * SH;
                const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + TPM * 64);
                uint32_t ai_cur[4], ai_nxt[4], rx[4][4];
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) if (jb < nblocks) {
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    const int ch = (lane >> 3) & 1;
                    ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                }
                dec_w(ws + (size_t)warp * TW, ai_cur);
#pragma unroll
                for (int kk = 0; kk < TKT_; ++kk) {
                    if (kk > 0) {
#pragma unroll
                        for (int jb = 0; jb < 4; ++jb) if (jb < nblocks) {
                            const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                            const int ch = kk * 2 + ((lane >> 3) & 1);
                            ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                        }
                    }
#pragma unroll
                    for (int jb = 0; jb < 2; ++jb) if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    if (kk + 1 < TKT_) dec_w(ws + ((size_t)(kk + 1) * 8 + warp) * TW, ai_nxt);
#pragma unroll
                    for (int jb = 2; jb < 4; ++jb) if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    if (kk + 1 < TKT_) {
                        ai_cur[0] = ai_nxt[0]; ai_cur[1] = ai_nxt[1]; ai_cur[2] = ai_nxt[2]; ai_cur[3] = ai_nxt[3];
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();
        return;
    }
#pragma unroll
    for (int c = 0; c < ST - 1; ++c) {
        if (c < chunks) load(c);
        cp_commit();
    }
    const bool full = (nblocks == TPM / 16);
    for (int c = 0; c < chunks; ++c) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (c + ST - 1 < chunks) load(c + ST - 1);
        cp_commit();
        const half* base = stage + (size_t)(c % ST) * SH;
        const uint32_t* ws = reinterpret_cast<const uint32_t*>(base + TPM * 64);
        if (full) {
            uint32_t ai_cur[4], ai_nxt[4];
            uint32_t rx[4][4];
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                const int ch = ((lane >> 3) & 1);
                ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
            }
            dec_w(ws + (size_t)warp * TW, ai_cur);
#pragma unroll
            for (int kk = 0; kk < TKT_; ++kk) {
                if (kk + 1 < TKT_) {
#pragma unroll
                    for (int jb = 0; jb < 2; ++jb) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    dec_w(ws + ((size_t)(kk + 1) * 8 + warp) * TW, ai_nxt);
#pragma unroll
                    for (int jb = 2; jb < 4; ++jb) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) {
                        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                        const int ch = (kk + 1) * 2 + ((lane >> 3) & 1);
                        ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) ai_cur[q] = ai_nxt[q];
                } else {
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                }
            }
        } else if constexpr (K2 == 5 && CB == CB_MUL1) {
            uint32_t ai_cur[4], ai_nxt[4];
            uint32_t rx[4][4];
#pragma unroll
            for (int jb = 0; jb < 4; ++jb) {
                if (jb < nblocks) {
                    const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                    const int ch = ((lane >> 3) & 1);
                    ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                }
            }
            dec_w(ws + (size_t)warp * TW, ai_cur);
#pragma unroll
            for (int kk = 0; kk < TKT_; ++kk) {
                if (kk + 1 < TKT_) {
#pragma unroll
                    for (int jb = 0; jb < 2; ++jb) if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                    dec_w(ws + ((size_t)(kk + 1) * 8 + warp) * TW, ai_nxt);
#pragma unroll
                    for (int jb = 2; jb < 4; ++jb) if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) if (jb < nblocks) {
                        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                        const int ch = (kk + 1) * 2 + ((lane >> 3) & 1);
                        ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) ai_cur[q] = ai_nxt[q];
                } else {
#pragma unroll
                    for (int jb = 0; jb < 4; ++jb) if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai_cur, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai_cur, rx[jb][2], rx[jb][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < TKT_; ++kk) {
                uint32_t rx[4][4];
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    if (jb < nblocks) {
                        const int row = jb * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
                        const int ch = kk * 2 + ((lane >> 3) & 1);
                        ldmatrix4(rx[jb], base + (size_t)row * 64 + (ch ^ (row & 7)) * 8);
                    }
                }
                uint32_t ai[4];
                dec_w(ws + ((size_t)kk * 8 + warp) * TW, ai);
#pragma unroll
                for (int jb = 0; jb < 4; ++jb) {
                    if (jb < nblocks) {
                        qmm_frag::mma_f16(acc[2 * jb], ai, rx[jb][0], rx[jb][1]);
                        qmm_frag::mma_f16(acc[2 * jb + 1], ai, rx[jb][2], rx[jb][3]);
                    }
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
}

}  // namespace tf_exl3_prompt
