// The grouped EXL3 experts' projection (tf_exl3_grouped_*), shared with the contract's baseline and planted faults.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "exl3_decode.cuh"

namespace tf_exl3 {

// One projection's grouped arguments; the fields must stay in launch.zig add order.
struct GroupedArgs {
    const half* x0; // fp16 [P, K], the rotated gate (or down) inputs
    const half* x1; // fp16 [P, K], the rotated up inputs
    const long long* tp0; // int64 [E], one trellis pointer per expert
    const long long* tp1;
    const int* k2_0; // int32 [E], half-bits a value
    const int* k2_1;
    const int* uids; // int32 [nexp_max], distinct routed experts in id order
    const int* ucount; // int32 [1]
    const int* members; // int32 [nexp_max, maxm], row * 32 + slot, -1 after the last member
    float* z; // fp32 partials, [(mat * sk + split) * P + p] * N + col
    int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip;
};

// Flat struct (no inheritance padding) for specialized kernels with shared-input row divisor `xdiv` at offset 124.
struct GroupedKArgs {
    const half* x0;
    const half* x1;
    const long long* tp0;
    const long long* tp1;
    const int* k2_0;
    const int* k2_1;
    const int* uids;
    const int* ucount;
    const int* members;
    float* z;
    int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip, xdiv;
};

// Flat struct for fused down-projection decode kernels (sk==1): applies fwht128 + svh_d and writes y_out directly.
struct GroupedDownArgs {
    const half* x0;
    const half* x1;
    const long long* tp0;
    const long long* tp1;
    const int* k2_0;
    const int* k2_1;
    const int* uids;
    const int* ucount;
    const int* members;
    float* z;
    int k, n, p, sk, maxm, slots, nexp_max, mats, ns, standard, skip, xdiv;
    const half* svh_d;
    float* y_out;
    int y_slot_stride, pad;
};

// How a warp reads its k tiles: main's loop, or a tile ahead (sm_120 up); SKIP and STALE are the contract's faults.
enum Load : int { PLAIN = 0, AHEAD = 1, SKIP = 2, STALE = 3 };

// One warp's k tiles [kt0, kt0 + nkt) of an expert matrix into acc: per-lane loads and the shared decode (same bits).
// For K2==4 (2-bit) and K2==6 (3-bit) with NT==8, use cooperative vectorized global loads (uint4 / 3x uint2) through a
// tiny per-warp shared buffer: 16x / 5.3x fewer LSU ops, coalesced 128B bursts, and 10-12 fewer prefetch registers.
template <int CB, int K2, int NT, int LOAD, bool MR8 = false, bool VEC = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void warp_tiles(const uint32_t* T, int ntiles, int kt0, int nkt, int nt0, const half* x0,
                                           const half* x1, bool ok0, bool ok1, int lane, float (&acc)[NT][2][4],
                                           uint32_t* wsh = nullptr) {
    constexpr int TW = tile_words<K2>(), LW = lane_words<K2>();
    const size_t kstride = (size_t)ntiles * TW;
    const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;
    auto ld_u4 = [](const uint4* p) -> uint4 {
        if constexpr (EVICT_FIRST) {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
            return v;
        } else {
            return tf_common::ld_nc(p);
        }
    };
    if constexpr (VEC && LOAD == AHEAD && NT == 8 && (K2 == 4 || K2 == 5 || K2 == 6)) {
        if constexpr (K2 == 4) {
            // 8 tiles * 16 u32 = 128 u32 = 32 uint4 (one 16B coalesced load per lane)
            uint4 nx4 = make_uint4(0u, 0u, 0u, 0u);
            if (nkt > 0) nx4 = ld_u4(reinterpret_cast<const uint4*>(tb) + lane);
            for (int i = 0; i < nkt; ++i) {
                reinterpret_cast<uint4*>(wsh)[lane] = nx4;
                if (i + 1 < nkt) nx4 = ld_u4(reinterpret_cast<const uint4*>(tb + (size_t)(i + 1) * kstride) + lane);
                __syncwarp();
                const int k = (kt0 + i) * 16;
                const uint32_t a[4] = {ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
                                       ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t w[LW];
                    load_lane_words<K2>(wsh + j * TW, lane, w);
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB>(w, lane, b0, b1);
                    mma16816(acc[j][0], a, b0);
                    mma16816(acc[j][1], a, b1);
                }
                __syncwarp();
            }
        } else if constexpr (K2 == 5) {
            // mul1 2.5bpw (K2 == 5): 40 uint4 per k-step -> bundle pairs of k-steps (80 uint4 = 32 + 32 + 16 lanes)
            // to double tail warp efficiency (50% vs 25%), halve __syncwarp() count, and double prefetch distance.
            const int pairs = nkt & ~1;
            uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u), tail = make_uint4(0u, 0u, 0u, 0u);
            auto load_pair = [&](int i) {
                const uint4* p0 = reinterpret_cast<const uint4*>(tb + (size_t)i * kstride);
                const uint4* p1 = reinterpret_cast<const uint4*>(tb + (size_t)(i + 1) * kstride);
                a0 = ld_u4(p0 + lane);
                a1 = ld_u4(p1 + lane);
                if (lane < 16) {
                    const uint4* pt = (lane < 8) ? (p0 + 32 + lane) : (p1 + 32 + (lane - 8));
                    tail = ld_u4(pt);
                }
            };
            if (pairs > 0) load_pair(0);
            for (int i = 0; i < pairs; i += 2) {
                uint4* d0 = reinterpret_cast<uint4*>(wsh);
                uint4* d1 = d0 + 40;
                d0[lane] = a0;
                d1[lane] = a1;
                if (lane < 16) {
                    if (lane < 8) d0[32 + lane] = tail;
                    else d1[32 + (lane - 8)] = tail;
                }
                if (i + 2 < pairs) load_pair(i + 2);
                __syncwarp();
#pragma unroll 1
                for (int s = 0; s < 2; ++s) {
                    const uint32_t* ws = wsh + s * 160;
                    const int k = (kt0 + i + s) * 16;
                    const uint32_t a[4] = {ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
                                           (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
                                           ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
                                           (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        uint32_t w[LW];
                        load_lane_words<K2>(ws + j * TW, lane, w);
                        uint32_t b0[2], b1[2];
                        decode_lane<K2, CB>(w, lane, b0, b1);
                        mma16816(acc[j][0], a, b0);
                        mma16816(acc[j][1], a, b1);
                    }
                }
                __syncwarp();
            }
            if (pairs < nkt) {
                const uint4* p0 = reinterpret_cast<const uint4*>(tb + (size_t)pairs * kstride);
                uint4* dst = reinterpret_cast<uint4*>(wsh);
                dst[lane] = ld_u4(p0 + lane);
                if (lane < 8) dst[32 + lane] = ld_u4(p0 + 32 + lane);
                __syncwarp();
                const int k = (kt0 + pairs) * 16;
                const uint32_t a[4] = {ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
                                       ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t w[LW];
                    load_lane_words<K2>(wsh + j * TW, lane, w);
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB>(w, lane, b0, b1);
                    mma16816(acc[j][0], a, b0);
                    mma16816(acc[j][1], a, b1);
                }
                __syncwarp();
            }
        } else {
            // K2 == 6 (mcg 3-bit): 48 uint4 (32 + 16 lanes).
            constexpr int EXTRA = 16;
            uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
            if (nkt > 0) {
                const uint4* p0 = reinterpret_cast<const uint4*>(tb);
                nx0 = ld_u4(p0 + lane);
                if (lane < EXTRA) nx1 = ld_u4(p0 + 32 + lane);
            }
            for (int i = 0; i < nkt; ++i) {
                uint4* dst = reinterpret_cast<uint4*>(wsh);
                dst[lane] = nx0;
                if (lane < EXTRA) dst[32 + lane] = nx1;
                if (i + 1 < nkt) {
                    const uint4* pn = reinterpret_cast<const uint4*>(tb + (size_t)(i + 1) * kstride);
                    nx0 = ld_u4(pn + lane);
                    if (lane < EXTRA) nx1 = ld_u4(pn + 32 + lane);
                }
                __syncwarp();
                const int k = (kt0 + i) * 16;
                const uint32_t a[4] = {ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
                                       ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
                                       (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    uint32_t w[LW];
                    load_lane_words<K2>(wsh + j * TW, lane, w);
                    uint32_t b0[2], b1[2];
                    decode_lane<K2, CB>(w, lane, b0, b1);
                    mma16816(acc[j][0], a, b0);
                    mma16816(acc[j][1], a, b1);
                }
                __syncwarp();
            }
        }
        return;
    }
    uint32_t nx[NT][LW];  // the next tile's words, in flight while this one decodes
    if (LOAD != PLAIN && nkt > 0)
#pragma unroll
        for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + j * TW, lane, nx[j]);
    for (int i = 0; i < nkt; ++i) {
        uint32_t w[NT][LW];
        if constexpr (LOAD == PLAIN) {
            const uint32_t* t0 = T + (size_t)(kt0 + i) * kstride + (size_t)nt0 * TW;
#pragma unroll
            for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(t0 + j * TW, lane, w[j]);
        } else {
#pragma unroll
            for (int j = 0; j < NT; ++j)
#pragma unroll
                for (int l = 0; l < LW; ++l) w[j][l] = nx[j][l];
            const int next = LOAD == SKIP ? (i + 2) % nkt : i + 1;  // SKIP: tile i + 2, in the warp's range
            const int last = LOAD == STALE ? nkt - 1 : nkt;  // STALE: the last tile decodes the one before's words
            if (i + 1 < last)
#pragma unroll
                for (int j = 0; j < NT; ++j) ldg_lane_words<K2>(tb + (size_t)next * kstride + j * TW, lane, nx[j]);
        }
        const int k = (kt0 + i) * 16;
        const uint32_t a[4] = {ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k) : 0u,
                               (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k) : 0u,
                               ok0 ? *reinterpret_cast<const uint32_t*>(x0 + k + 8) : 0u,
                               (!MR8 && ok1) ? *reinterpret_cast<const uint32_t*>(x1 + k + 8) : 0u};
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            uint32_t b0[2], b1[2];
            decode_lane<K2, CB>(w[j], lane, b0, b1);
            mma16816(acc[j][0], a, b0);
            mma16816(acc[j][1], a, b1);
        }
    }
}

// Program (expert u, n block, split, member tile): MR members (16, or 8 for decode <=8 rows) times W_q over K, summed in warp order.
// FIXED_K2: 0 for runtime dispatch from k2_0/k2_1; >0 for compile-time specialized width (fewer regs, higher occupancy).
template <int CB, int NT, int W, int LOAD, int FIXED_K2 = 0, int MR = 16, typename ArgsT = GroupedArgs, bool FUSE_DOWN = false, bool EVICT_FIRST = false>
__device__ __forceinline__ void grouped_body(const ArgsT a, int u, int nblock, int zz, int xdiv_arg = 1) {
    if constexpr (CB == CB_MUL1 && FIXED_K2 == 5 && NT == 8 && W == 4 && LOAD == AHEAD) {
        // Specialized mul1 2.5bpw (K2=5) decode path:
        // - Hoisted lane_start<5>, L2::256B weight prefetch, aliased SMEM (16.4 KiB), float2/float4 reduction.
        // - FUSE_DOWN overlaps first 2-step weight load from DRAM before grid_wait() (ucount/uids/members already ready!).
        qmm_frag::grid_launch();
        if constexpr (!FUSE_DOWN) qmm_frag::grid_wait();
        if (u >= a.ucount[0]) {
            if constexpr (FUSE_DOWN) qmm_frag::grid_wait();
            return;
        }
        const int MT = (a.maxm + 15) / 16;
        const int mtile = zz % MT;
        const int split = (zz / MT) % a.sk;
        const int mat = zz / MT / a.sk;
        const half* X = mat ? a.x1 : a.x0;
        const int e = a.standard ? a.uids[3 * u] : a.uids[u];
        if (a.standard && e == a.skip) {
            if constexpr (FUSE_DOWN) qmm_frag::grid_wait();
            return;
        }
        const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        const int g = lane >> 2, t = lane & 3;
        const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4);

        __shared__ int rows_sh[MR];
        if (threadIdx.x < MR) {
            const int m = mtile * 16 + threadIdx.x;
            const int count = a.standard ? a.uids[3 * u + 2] : a.maxm;
            const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
            const int code = m < count ? a.members[first + m] : -1;
            rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
        }
        __syncthreads();
        if (rows_sh[0] < 0) {
            if constexpr (FUSE_DOWN) qmm_frag::grid_wait();
            return;
        }
        const bool has_hi = (MR == 16) && (rows_sh[8] >= 0);
        const int xdiv = xdiv_arg > 1 ? xdiv_arg : 1;
        const int r0 = rows_sh[g];
        const int r1 = has_hi ? rows_sh[g + 8] : -1;
        const half* x0 = X + (size_t)(r0 < 0 ? 0 : (r0 / xdiv)) * a.k + 2 * t;
        const half* x1 = has_hi ? (X + (size_t)(r1 < 0 ? 0 : (r1 / xdiv)) * a.k + 2 * t) : x0;
        const int per_warp = (a.k >> 4) / a.sk / W;
        const int kt0 = split * (per_warp * W) + warp * per_warp;
        const int nt0 = nblock * NT;

        float acc[NT][2][4];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

        constexpr int RED_R = 8, TW = 20;
        __shared__ __align__(16) union {
            float red[W][RED_R][NT * 16];
            uint32_t wsh[W][2 * NT * TW];
        } smem;

        int lword, loff;
        lane_start<5>(lane, lword, loff);
        const int w1_idx = (lword + 1 >= TW) ? 0 : (lword + 1);
        const size_t kstride = (size_t)NTILES * TW;
        const uint32_t* tb = T + (size_t)kt0 * kstride + (size_t)nt0 * TW;
        uint32_t* wsh = smem.wsh[warp];
        const bool ok0 = r0 >= 0, ok1 = (MR == 16) && has_hi && (r1 >= 0);

        auto ld_w4 = [](const uint4* ptr) -> uint4 {
            uint4 u4;
            asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(u4.x), "=r"(u4.y), "=r"(u4.z), "=r"(u4.w) : "l"(ptr));
            return u4;
        };
        const int pairs = per_warp & ~1;
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u), tail = make_uint4(0u, 0u, 0u, 0u);
        auto load_pair = [&](int i) {
            const uint4* p0 = reinterpret_cast<const uint4*>(tb + (size_t)i * kstride);
            const uint4* p1 = reinterpret_cast<const uint4*>(tb + (size_t)(i + 1) * kstride);
            a0 = ld_w4(p0 + lane);
            a1 = ld_w4(p1 + lane);
            if (lane < 16) tail = ld_w4((lane < 8) ? (p0 + 32 + lane) : (p1 + 32 + (lane - 8)));
        };
        if (pairs > 0) load_pair(0);
        if constexpr (FUSE_DOWN) qmm_frag::grid_wait(); // overlap initial DRAM weight fetch with gateup_epilogue!

        auto run_k5 = [&](bool use_hi) {
            for (int i = 0; i < pairs; i += 2) {
                uint4* d0 = reinterpret_cast<uint4*>(wsh);
                uint4* d1 = d0 + 40;
                d0[lane] = a0;
                d1[lane] = a1;
                if (lane < 16) {
                    if (lane < 8) d0[32 + lane] = tail;
                    else d1[32 + (lane - 8)] = tail;
                }
                if (i + 2 < pairs) load_pair(i + 2);
                __syncwarp();
#pragma unroll 1
                for (int s = 0; s < 2; ++s) {
                    const uint32_t* ws = wsh + s * 160;
                    const int k = (kt0 + i + s) * 16;
                    const uint32_t ax[4] = {
                        ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k)) : 0u,
                        (use_hi && ok1) ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k)) : 0u,
                        ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k + 8)) : 0u,
                        (use_hi && ok1) ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k + 8)) : 0u};
#pragma unroll
                    for (int j = 0; j < NT; ++j) {
                        const uint32_t* tj = ws + j * TW;
                        const uint32_t w0 = tj[lword], w1 = tj[w1_idx];
                        const uint32_t hi = __funnelshift_l(w1, w0, loff);
                        const uint32_t mid = w1 << loff;
                        uint32_t sv[8];
#pragma unroll
                        for (int q = 0; q < 8; ++q) sv[q] = window16(hi, mid, 0u, stream_end<5>(q) - stream_end<5>(0));
                        uint32_t b0[2] = {decode2<CB_MUL1>(sv[0], sv[1]), decode2<CB_MUL1>(sv[2], sv[3])};
                        uint32_t b1[2] = {decode2<CB_MUL1>(sv[4], sv[5]), decode2<CB_MUL1>(sv[6], sv[7])};
                        mma16816(acc[j][0], ax, b0);
                        mma16816(acc[j][1], ax, b1);
                    }
                }
                __syncwarp();
            }
            if (pairs < per_warp) {
                const uint4* p0 = reinterpret_cast<const uint4*>(tb + (size_t)pairs * kstride);
                uint4* dst = reinterpret_cast<uint4*>(wsh);
                dst[lane] = ld_w4(p0 + lane);
                if (lane < 8) dst[32 + lane] = ld_w4(p0 + 32 + lane);
                __syncwarp();
                const int k = (kt0 + pairs) * 16;
                const uint32_t ax[4] = {
                    ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k)) : 0u,
                    (use_hi && ok1) ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k)) : 0u,
                    ok0 ? __ldg(reinterpret_cast<const uint32_t*>(x0 + k + 8)) : 0u,
                    (use_hi && ok1) ? __ldg(reinterpret_cast<const uint32_t*>(x1 + k + 8)) : 0u};
#pragma unroll
                for (int j = 0; j < NT; ++j) {
                    const uint32_t* tj = wsh + j * TW;
                    const uint32_t w0 = tj[lword], w1 = tj[w1_idx];
                    const uint32_t hi = __funnelshift_l(w1, w0, loff);
                    const uint32_t mid = w1 << loff;
                    uint32_t sv[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) sv[q] = window16(hi, mid, 0u, stream_end<5>(q) - stream_end<5>(0));
                    uint32_t b0[2] = {decode2<CB_MUL1>(sv[0], sv[1]), decode2<CB_MUL1>(sv[2], sv[3])};
                    uint32_t b1[2] = {decode2<CB_MUL1>(sv[4], sv[5]), decode2<CB_MUL1>(sv[6], sv[7])};
                    mma16816(acc[j][0], ax, b0);
                    mma16816(acc[j][1], ax, b1);
                }
                __syncwarp();
            }
        };
        if constexpr (MR == 8) run_k5(false);
        else if (!has_hi) run_k5(false);
        else run_k5(true);

        __syncthreads(); // wsh -> red alias barrier
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = i * 16 + h * 8 + 2 * t;
                *reinterpret_cast<float2*>(&smem.red[warp][g][col]) = make_float2(acc[i][h][0], acc[i][h][1]);
            }
        __syncthreads();
        if constexpr (FUSE_DOWN) {
            const int col = nt0 * 16 + lane * 4;
            const uint2 sv2 = *reinterpret_cast<const uint2*>(a.svh_d + (size_t)e * a.n + col);
            const half* sv = reinterpret_cast<const half*>(&sv2);
            const float fsv[4] = {__half2float(sv[0]), __half2float(sv[1]), __half2float(sv[2]), __half2float(sv[3])};
            for (int row = warp; row < RED_R; row += W) {
                const int p = rows_sh[row];
                if (p < 0) break;
                float4 s4 = *reinterpret_cast<const float4*>(&smem.red[0][row][lane * 4]);
#pragma unroll
                for (int w = 1; w < W; ++w) {
                    const float4 q4 = *reinterpret_cast<const float4*>(&smem.red[w][row][lane * 4]);
                    s4.x += q4.x; s4.y += q4.y; s4.z += q4.z; s4.w += q4.w;
                }
                float v[4] = {s4.x, s4.y, s4.z, s4.w};
                fwht128(v, lane);
                const int rr = p / a.slots, s_idx = p % a.slots;
                *reinterpret_cast<float4*>(a.y_out + ((size_t)rr * a.y_slot_stride + s_idx) * a.n + col) =
                    make_float4(v[0] * HAD_SCALE * fsv[0], v[1] * HAD_SCALE * fsv[1], v[2] * HAD_SCALE * fsv[2], v[3] * HAD_SCALE * fsv[3]);
            }
            if constexpr (MR == 16) {
                if (has_hi) {
                    __syncthreads();
#pragma unroll
                    for (int i = 0; i < NT; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int col2 = i * 16 + h * 8 + 2 * t;
                            *reinterpret_cast<float2*>(&smem.red[warp][g][col2]) = make_float2(acc[i][h][2], acc[i][h][3]);
                        }
                    __syncthreads();
                    for (int row = warp; row < RED_R; row += W) {
                        const int p = rows_sh[row + 8];
                        if (p < 0) break;
                        float4 s4 = *reinterpret_cast<const float4*>(&smem.red[0][row][lane * 4]);
#pragma unroll
                        for (int w = 1; w < W; ++w) {
                            const float4 q4 = *reinterpret_cast<const float4*>(&smem.red[w][row][lane * 4]);
                            s4.x += q4.x; s4.y += q4.y; s4.z += q4.z; s4.w += q4.w;
                        }
                        float v[4] = {s4.x, s4.y, s4.z, s4.w};
                        fwht128(v, lane);
                        const int rr = p / a.slots, s_idx = p % a.slots;
                        *reinterpret_cast<float4*>(a.y_out + ((size_t)rr * a.y_slot_stride + s_idx) * a.n + col) =
                            make_float4(v[0] * HAD_SCALE * fsv[0], v[1] * HAD_SCALE * fsv[1], v[2] * HAD_SCALE * fsv[2], v[3] * HAD_SCALE * fsv[3]);
                    }
                }
            }
            return;
        }
        for (int row = warp; row < RED_R; row += W) {
            const int r = rows_sh[row];
            if (r < 0) break;
            float4 s4 = *reinterpret_cast<const float4*>(&smem.red[0][row][lane * 4]);
#pragma unroll
            for (int w = 1; w < W; ++w) {
                const float4 q4 = *reinterpret_cast<const float4*>(&smem.red[w][row][lane * 4]);
                s4.x += q4.x; s4.y += q4.y; s4.z += q4.z; s4.w += q4.w;
            }
            *reinterpret_cast<float4*>(a.z + (((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + lane * 4) = s4;
        }
        if constexpr (MR == 16) {
            if (has_hi) {
                __syncthreads();
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col2 = i * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(&smem.red[warp][g][col2]) = make_float2(acc[i][h][2], acc[i][h][3]);
                    }
                __syncthreads();
                for (int row = warp; row < RED_R; row += W) {
                    const int r = rows_sh[row + 8];
                    if (r < 0) break;
                    float4 s4 = *reinterpret_cast<const float4*>(&smem.red[0][row][lane * 4]);
#pragma unroll
                    for (int w = 1; w < W; ++w) {
                        const float4 q4 = *reinterpret_cast<const float4*>(&smem.red[w][row][lane * 4]);
                        s4.x += q4.x; s4.y += q4.y; s4.z += q4.z; s4.w += q4.w;
                    }
                    *reinterpret_cast<float4*>(a.z + (((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + lane * 4) = s4;
                }
            }
        }
        return;
    }

    if constexpr (FIXED_K2 > 0) {
        qmm_frag::grid_launch();
        qmm_frag::grid_wait();
    }
    if (u >= a.ucount[0]) return;
    const int MT = (a.maxm + 15) / 16;
    const int mtile = zz % MT;
    const int split = (zz / MT) % a.sk;
    const int mat = zz / MT / a.sk;
    const half* X = mat ? a.x1 : a.x0;
    const int e = a.standard ? a.uids[3 * u] : a.uids[u];
    if (a.standard && e == a.skip) return;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? a.tp1[e] : a.tp0[e]);
    const int k2 = FIXED_K2 > 0 ? FIXED_K2 : (mat ? a.k2_1[e] : a.k2_0[e]);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = a.ns > 0 ? a.ns : (a.n >> 4); // row stride of the trellis, in tiles

    __shared__ int rows_sh[MR];
    if (threadIdx.x < MR) {
        const int m = mtile * 16 + threadIdx.x;
        const int count = a.standard ? a.uids[3 * u + 2] : a.maxm;
        const int first = a.standard ? a.uids[3 * u + 1] : u * a.maxm;
        const int code = m < count ? a.members[first + m] : -1;
        rows_sh[threadIdx.x] = a.standard ? code : (code >= 0 ? (code >> 5) * a.slots + (code & 31) : -1);
    }
    __syncthreads();
    if (rows_sh[0] < 0) return; // members come first, so this tile is empty
    const bool has_hi = (MR == 16) && (rows_sh[8] >= 0);
    const int xdiv = xdiv_arg > 1 ? xdiv_arg : 1;
    const int r0 = rows_sh[g];
    const int r1 = has_hi ? rows_sh[g + 8] : -1;
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : (r0 / xdiv)) * a.k + 2 * t;
    const half* x1 = has_hi ? (X + (size_t)(r1 < 0 ? 0 : (r1 / xdiv)) * a.k + 2 * t) : x0;
    const int per_warp = (a.k >> 4) / a.sk / W;
    const int kt0 = split * (per_warp * W) + warp * per_warp;
    const int nt0 = nblock * NT;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    // Half-height reduction buffer (16 KiB instead of 32 KiB) so MR=16 fits 4 CTAs/SM; rows 8..15 reuse it when has_hi.
    constexpr int RED_R = 8;
    __shared__ __align__(16) float red[W][RED_R][NT * 16];
    constexpr bool USE_VEC = (LOAD == AHEAD && NT == 8 && (FIXED_K2 == 4 || FIXED_K2 == 5 || FIXED_K2 == 6));
    constexpr int WSH_WORDS = USE_VEC ? ((FIXED_K2 == 5 ? 2 : 1) * NT * tile_words<FIXED_K2>()) : 1;
    __shared__ __align__(16) uint32_t wsh[W][WSH_WORDS];
    if constexpr (FIXED_K2 > 0) {
        if constexpr (MR == 8) {
            warp_tiles<CB, FIXED_K2, NT, LOAD, true, USE_VEC, EVICT_FIRST>(T, NTILES, kt0, per_warp, nt0, x0, x0, r0 >= 0, false, lane, acc, wsh[warp]);
        } else if (!has_hi) {
            warp_tiles<CB, FIXED_K2, NT, LOAD, true, USE_VEC, EVICT_FIRST>(T, NTILES, kt0, per_warp, nt0, x0, x0, r0 >= 0, false, lane, acc, wsh[warp]);
        } else {
            warp_tiles<CB, FIXED_K2, NT, LOAD, false, USE_VEC, EVICT_FIRST>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc, wsh[warp]);
        }
    } else {
        switch (k2) {
#define TF_EXL3X_CASE(K2_)                                                                                   \
    case K2_:                                                                                                \
        warp_tiles<CB, K2_, NT, LOAD>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc);          \
        break;
            TF_EXL3X_CASE(2)
            TF_EXL3X_CASE(3)
            TF_EXL3X_CASE(4)
            TF_EXL3X_CASE(5)
            TF_EXL3X_CASE(6)
            TF_EXL3X_CASE(7)
            TF_EXL3X_CASE(8)
            TF_EXL3X_CASE(9)
            TF_EXL3X_CASE(10)
            TF_EXL3X_CASE(11)
            TF_EXL3X_CASE(12)
            TF_EXL3X_CASE(13)
            TF_EXL3X_CASE(14)
            TF_EXL3X_CASE(15)
            TF_EXL3X_CASE(16)
#undef TF_EXL3X_CASE
            default:
                __trap();
        }
    }

#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            red[warp][g][col] = acc[i][h][0];
            red[warp][g][col + 1] = acc[i][h][1];
        }
    __syncthreads();
    if constexpr (FUSE_DOWN) {
        // Fused down epilogue (sk==1, mat==0): sum across W warps, fwht128, scale by svh_d (hoisted), write float4 directly!
        const int col = nt0 * 16 + lane * 4;
        const uint2 sv2 = *reinterpret_cast<const uint2*>(a.svh_d + (size_t)e * a.n + col);
        const half* sv = reinterpret_cast<const half*>(&sv2);
        const float fsv[4] = {
            __half2float(sv[0]),
            __half2float(sv[1]),
            __half2float(sv[2]),
            __half2float(sv[3]),
        };
        for (int row = warp; row < RED_R; row += W) {
            const int p = rows_sh[row];
            if (p < 0) break;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = red[0][row][lane * 4 + j];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][lane * 4 + j];
                v[j] = s;
            }
            fwht128(v, lane);
            const int rr = p / a.slots, s_idx = p % a.slots;
            float* dst = a.y_out + ((size_t)rr * a.y_slot_stride + s_idx) * a.n + col;
            *reinterpret_cast<float4*>(dst) = make_float4(
                v[0] * HAD_SCALE * fsv[0], v[1] * HAD_SCALE * fsv[1], v[2] * HAD_SCALE * fsv[2], v[3] * HAD_SCALE * fsv[3]);
        }
        if constexpr (MR == 16) {
            if (has_hi) {
                __syncthreads();
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col2 = i * 16 + h * 8 + 2 * t;
                        red[warp][g][col2] = acc[i][h][2];
                        red[warp][g][col2 + 1] = acc[i][h][3];
                    }
                __syncthreads();
                for (int row = warp; row < RED_R; row += W) {
                    const int p = rows_sh[row + 8];
                    if (p < 0) break;
                    float v[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s = red[0][row][lane * 4 + j];
#pragma unroll
                        for (int w = 1; w < W; ++w) s += red[w][row][lane * 4 + j];
                        v[j] = s;
                    }
                    fwht128(v, lane);
                    const int rr = p / a.slots, s_idx = p % a.slots;
                    float* dst = a.y_out + ((size_t)rr * a.y_slot_stride + s_idx) * a.n + col;
                    *reinterpret_cast<float4*>(dst) = make_float4(
                        v[0] * HAD_SCALE * fsv[0], v[1] * HAD_SCALE * fsv[1], v[2] * HAD_SCALE * fsv[2], v[3] * HAD_SCALE * fsv[3]);
                }
            }
        }
        return;
    }
    for (int idx = threadIdx.x; idx < RED_R * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
    }
    if constexpr (MR == 16) {
        if (has_hi) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < NT; ++i)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = i * 16 + h * 8 + 2 * t;
                    red[warp][g][col] = acc[i][h][2];
                    red[warp][g][col + 1] = acc[i][h][3];
                }
            __syncthreads();
            for (int idx = threadIdx.x; idx < RED_R * NT * 16; idx += W * 32) {
                const int row = idx / (NT * 16), col = idx % (NT * 16);
                const int r = rows_sh[row + 8];
                if (r < 0) continue;
                float s = red[0][row][col];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][col];
                a.z[(((size_t)mat * a.sk + split) * a.p + r) * a.n + nt0 * 16 + col] = s;
            }
        }
    }
}

}  // namespace tf_exl3
