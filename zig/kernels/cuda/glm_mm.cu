// GLM dense linears, ours: one tensor-core kernel for any row count, 64-groups then K slices in order; row-stable bits.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/qmm_frag.cuh"
#include "glm_pdl.cuh"

namespace {

using namespace qmm_frag;

// 16 codes from a packed chunk (ops.cu's layout), stored + 2^(BITS-1)
template <int BITS>
__device__ __forceinline__ void codes16(const uint32_t* __restrict__ p, int (&q)[16]) {
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 8] >> (4 * (i % 8))) & 15u) - 8;
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = (int)((p[i / 4] >> (8 * (i % 4))) & 255u) - 128;
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) q[i] = (int)((p[i / 5] >> (6 * (i % 5))) & 63u) - 32;
        q[15] = (int)((p[0] >> 30) | ((p[1] >> 30) << 2) | ((p[2] >> 30) << 4)) - 32;
    }
}

template <int BITS>
__device__ __forceinline__ void pack16(const int (&q)[16], uint32_t* __restrict__ out) {
    constexpr int half = 1 << (BITS - 1);
    uint32_t w[BITS / 2];
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) w[i] = 0u;
    if constexpr (BITS == 4) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 8] |= (uint32_t)(q[i] + half) << (4 * (i % 8));
    } else if constexpr (BITS == 8) {
#pragma unroll
        for (int i = 0; i < 16; ++i) w[i / 4] |= (uint32_t)(q[i] + half) << (8 * (i % 4));
    } else {
#pragma unroll
        for (int i = 0; i < 15; ++i) w[i / 5] |= (uint32_t)(q[i] + half) << (6 * (i % 5));
        const uint32_t last = (uint32_t)(q[15] + half);
#pragma unroll
        for (int j = 0; j < 3; ++j) w[j] |= ((last >> (2 * j)) & 3u) << 30;
    }
#pragma unroll
    for (int i = 0; i < BITS / 2; ++i) out[i] = w[i];
}

// input of value v (0..15) of lane ``lane``'s chunk within its group of 64
__device__ __forceinline__ int frag_k(int lane, int v) {
    const int t = lane & 3, kt = v >> 2, j = v & 3;
    return kt * 16 + 2 * t + (j & 1) + (j >> 1) * 8;
}

__device__ __forceinline__ void cp16_l2(void* dst, const void* src) {
#if __CUDA_ARCH__ >= 900
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(d), "l"(src));
#else
    cp16(dst, src);
#endif
}

// Bit-identical 8-bit decode helper (interleaved with MMA to cut register pressure).
__device__ __forceinline__ void bpairs8_kt(const uint32_t* __restrict__ p, int kt, uint32_t& b0, uint32_t& b1) {
    const uint32_t w = p[kt];
    const uint32_t u0 = __byte_perm(w, 0u, 0x4140);
    const uint32_t u1 = __byte_perm(w, 0u, 0x4342);
    const uint32_t t0 = (u0 & 0x007F007Fu) | 0x43004300u;
    const uint32_t s0 = 0x43804380u ^ (u0 & 0x00800080u);
    const uint32_t t1 = (u1 & 0x007F007Fu) | 0x43004300u;
    const uint32_t s1 = 0x43804380u ^ (u1 & 0x00800080u);
#if __CUDA_ARCH__ >= 900
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(b0) : "r"(t0), "r"(s0));
    asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(b1) : "r"(t1), "r"(s1));
#else
    const __nv_bfloat162 h0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&t0), *reinterpret_cast<const __nv_bfloat162*>(&s0));
    const __nv_bfloat162 h1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&t1), *reinterpret_cast<const __nv_bfloat162*>(&s1));
    b0 = *reinterpret_cast<const uint32_t*>(&h0);
    b1 = *reinterpret_cast<const uint32_t*>(&h1);
#endif
}

// the B-fragment bf16 pairs of a chunk: pairs 2 kt and 2 kt + 1 are step kt's b0 and b1
template <int BITS>
__device__ __forceinline__ void bpairs(const uint32_t* __restrict__ p, uint32_t (&b)[8]) {
    if constexpr (BITS == 16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) b[i] = p[i];
    } else if constexpr (BITS == 8) {
        // Exact bit-identical u8 (q + 128) -> bf16x2 conversion:
        // t = (u & 0x7F) | 0x4300 (= 128 + (u & 127)), bias = 0x4380 ^ (u & 0x80) (= 256 if u<128 else 128).
        // t - bias == u - 128 == q for all 256 values u in [0, 255].
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t w = p[i];
            const uint32_t u0 = __byte_perm(w, 0u, 0x4140);
            const uint32_t u1 = __byte_perm(w, 0u, 0x4342);
            const uint32_t t0 = (u0 & 0x007F007Fu) | 0x43004300u;
            const uint32_t s0 = 0x43804380u ^ (u0 & 0x00800080u);
            const uint32_t t1 = (u1 & 0x007F007Fu) | 0x43004300u;
            const uint32_t s1 = 0x43804380u ^ (u1 & 0x00800080u);
#if __CUDA_ARCH__ >= 900
            asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[2 * i]) : "r"(t0), "r"(s0));
            asm("sub.rn.bf16x2 %0, %1, %2;\n" : "=r"(b[2 * i + 1]) : "r"(t1), "r"(s1));
#else
            const __nv_bfloat162 h0 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&t0), *reinterpret_cast<const __nv_bfloat162*>(&s0));
            const __nv_bfloat162 h1 = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&t1), *reinterpret_cast<const __nv_bfloat162*>(&s1));
            b[2 * i] = *reinterpret_cast<const uint32_t*>(&h0);
            b[2 * i + 1] = *reinterpret_cast<const uint32_t*>(&h1);
#endif
        }
    } else {
        int q[16];
        codes16<BITS>(p, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat162 h = __floats2bfloat162_rn((float)q[2 * i], (float)q[2 * i + 1]);   // exact integers
            b[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
}

template <int BITS, int BM, int WM, int STAGES>
struct Tile {
    static constexpr int WN = 4, BN = 64, NT = 2, MT = BM / WM / 16, THREADS = WM * WN * 32;
    static constexpr int WPC = BITS / 2;
    static constexpr int ROW = 128, CHUNKS = 8;               // a row's 64 inputs: 128 bytes, 8 chunks of 16
    static constexpr int X = BM * ROW;
    static constexpr int W = 8 * 32 * WPC * 4;                // 8 column tiles' chunks
    static constexpr int S = 8 * 8 * 2;                       // their scales (fp16)
    static constexpr int STAGE = X + W + S;
    static constexpr int SMEM = STAGES * STAGE;
};

// ROWS_FIRST: row blocks fastest, so the blocks reading one weight tile run together and share it in L2 (prompts)
template <int BITS, int BM, int WM, int STAGES, bool ROWS_FIRST = false>
__device__ __forceinline__ void mm_kernel(const __nv_bfloat16* __restrict__ x, long long ldx,
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK, long long ldo = 0) {
    using T = Tile<BITS, BM, WM, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / T::WN, wn = warp % T::WN;
    const int KG = K >> 6, per = KG / SK, N8 = N >> 3;
    const int n0 = (ROWS_FIRST ? blockIdx.y : blockIdx.x) * T::BN, m0 = (ROWS_FIRST ? blockIdx.x : blockIdx.y) * BM;
    const int slice = blockIdx.z, g0 = slice * per;
    const int t0 = n0 >> 3;                                   // the block's first column tile
    auto stage = [&](int st) { return buf + st * T::STAGE; };
    const int xr = min(BM, M - m0);
    // Hoist BITS==8 decode base pointers out of the K-group loop (bit-identical, -0.18 ms/r across k.proj + k.o).
    const int b0_8 = t0 >> 3;
    const int tib_8 = min(8, N8 - (b0_8 << 3));
    const long long w_blk_base_8 = (long long)(b0_8 << 3) * KG;
    const int total_c_8 = tib_8 * (32 * T::WPC * 4 / 16);
    const unsigned char* wsrc_base_8 = reinterpret_cast<const unsigned char*>(w) + w_blk_base_8 * 512LL + tid * 16;
    const long long wstep_8 = (long long)tib_8 * 512LL;
    const __half* ssrc_base_8 = s + (w_blk_base_8 + tid) * 8LL;
    const long long sstep_8 = (long long)tib_8 * 8LL;
    const int xr_h = tid >> 3, xch_h = tid & 7;
    const bool xok_h = xr_h < xr;
    const __nv_bfloat16* xsrc_h = x + (long long)(m0 + (xok_h ? xr_h : 0)) * ldx + xch_h * 8;
    const int xdst_h = xr_h * T::ROW + swz<T::CHUNKS>(xr_h, xch_h) * 16;
    auto loadX = [&](int st, int g) {
        unsigned char* p = stage(st);
        if constexpr (BITS == 8 && BM <= 16 && T::THREADS >= BM * T::CHUNKS) {
            if (xok_h) cp16(p + xdst_h, xsrc_h + g * 64);
        } else {
            for (int c = tid; c < xr * T::CHUNKS; c += T::THREADS) {
                const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
                cp16(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + (long long)(m0 + r) * ldx + g * 64 + ch * 8);
            }
        }
    };
    auto loadW = [&](int st, int g) {
        unsigned char* pw = stage(st) + T::X;
        constexpr int PER_TILE = 32 * T::WPC * 4 / 16;        // 16-byte pieces of one column tile's chunks
        if constexpr (BITS == 8) {
            // Contiguous 64-col block layout [blk][g][in_blk][lane]: 1 single 4 KiB burst + 128 B scale line per K-group.
            const unsigned char* wsrc = wsrc_base_8 + (long long)g * wstep_8;
            if (tid < total_c_8) cp16_l2(pw + tid * 16, wsrc);
            if constexpr (T::THREADS < 256) {
                if (tid + T::THREADS < total_c_8) cp16_l2(pw + (tid + T::THREADS) * 16, wsrc + T::THREADS * 16);
            }
            unsigned char* ps = pw + T::W;
            if (tid < tib_8) cp16_l2(ps + tid * 16, ssrc_base_8 + (long long)g * sstep_8);
        } else {
            for (int c = tid; c < 8 * PER_TILE; c += T::THREADS) {
                const int tt = c / PER_TILE, off = c % PER_TILE;
                if (t0 + tt >= N8) continue;
                const long long src = ((long long)(t0 + tt) * KG + g) * 32 * T::WPC * 4 + off * 16;
                cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) + src);
            }
            if constexpr (BITS != 16) {
                unsigned char* ps = pw + T::W;
                for (int tt = tid; tt < 8; tt += T::THREADS) {
                    if (t0 + tt >= N8) continue;
                    cp16(ps + tt * 16, s + ((long long)(t0 + tt) * KG + g) * 8);
                }
            }
        }
    };
    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    // dependent launch: first stages' weights stream in early; overlap unused X zeroing with DRAM/PDL wait!
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < per) loadW(st, g0 + st);
    if (xr < BM) {
        const int zs = STAGES < per ? STAGES : per;
        for (int st = 0; st < zs; ++st) {
            unsigned char* p = stage(st);
            for (int c = tid; c < (BM - xr) * T::CHUNKS; c += T::THREADS) {
                const int r = xr + c / T::CHUNKS, ch = c % T::CHUNKS;
                *reinterpret_cast<uint4*>(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < per) loadX(st, g0 + st);
        commit();
    }
    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) {
            loadX(next % STAGES, g0 + next);
            loadW(next % STAGES, g0 + next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
        const __half* ps = reinterpret_cast<const __half*>(p + T::X + T::W);
        float d[T::MT][T::NT][4];
        if constexpr (BITS == 8) {
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a[T::MT][4];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
                }
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    uint32_t b0, b1;
                    bpairs8_kt(pw + ((wn * T::NT + j) * 32 + lane) * T::WPC, kt, b0, b1);
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        if (kt == 0) mma0(d[i][j], a[i], b0, b1);
                        else mma(d[i][j], a[i], b0, b1);
                    }
                }
            }
        } else {
            uint32_t b[T::NT][8];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) bpairs<BITS>(pw + ((wn * T::NT + j) * 32 + lane) * T::WPC, b[j]);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                uint32_t a[T::MT][4];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
                }
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        if (kt == 0) mma0(d[i][j], a[i], b[j][0], b[j][1]);
                        else mma(d[i][j], a[i], b[j][2 * kt], b[j][2 * kt + 1]);
                    }
            }
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            float s0 = 1.0f, s1 = 1.0f;
            if constexpr (BITS != 16) {
                const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * T::NT + j) * 8 + (lane & 3) * 2);
                s0 = __low2float(h);
                s1 = __high2float(h);
            }
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + (wn * T::NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (SK > 1) {
                    float* dst = part + ((long long)slice * M + row) * N + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else if (f32) {
                    const long long os = ldo > 0 ? ldo : (long long)N;
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * os + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    const long long os = ldo > 0 ? ldo : (long long)N;
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * os + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

// Bit-identical 8-bit prefill GEMM: BM=64, BN=128, WM=2, WN=4, STAGES=3 (49,920 B -> 2 CTAs/SM, 0 spills, interleaved bpairs8).
template <int BITS, int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void mm_kernel(
        const __nv_bfloat16* __restrict__ x, long long ldx, const uint32_t* __restrict__ w,
        const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK, long long ldo = 0) {
    (void)part; (void)SK;
    static_assert(BITS == 8 && BM == 64 && BN == 128 && WM == 2 && WN == 4 && STAGES == 3);
    constexpr int MT = 2, NT = 4, THREADS = 256;
    constexpr int WPC = 4, ROW = 128, CHUNKS = 8, NT8 = 16;
    constexpr int X_B = BM * ROW, W_B = NT8 * 32 * WPC * 4, S_B = NT8 * 8 * 2, STAGE = X_B + W_B + S_B;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K >> 6, N8 = N >> 3;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, t0 = n0 >> 3;
    auto stage = [&](int st) { return buf + st * STAGE; };
    const int xr = min(BM, M - m0);
    // Hoist loop-invariant X/W base pointers and swizzled SMEM offsets out of the K-group loop (-21.6 ms / 2048 tok, diff=0).
    constexpr int X_ITERS = (BM * CHUNKS) / THREADS; // 2
    const __nv_bfloat16* x_src[X_ITERS];
    uint32_t x_dst[X_ITERS];
    bool x_ok[X_ITERS];
#pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * THREADS;
        const int r = c >> 3, ch = c & 7;
        x_ok[u] = r < xr;
        x_src[u] = x + (long long)(m0 + r) * ldx + ch * 8;
        x_dst[u] = (uint32_t)(r * ROW + swz<CHUNKS>(r, ch) * 16);
    }
    const int b0 = t0 >> 3;
    const int tib0 = min(8, N8 - (b0 << 3));
    const int b1 = b0 + 1;
    const bool has_b1 = (b1 << 3) < N8;
    const int tib1 = has_b1 ? min(8, N8 - (b1 << 3)) : 0;
    const unsigned char* wsrc0_base = reinterpret_cast<const unsigned char*>(w) + (long long)(b0 << 3) * KG * 512LL + tid * 16;
    const __half* ssrc0_base = s + (long long)(b0 << 3) * KG * 8LL + tid * 8;
    const unsigned char* wsrc1_base = reinterpret_cast<const unsigned char*>(w) + (long long)(b1 << 3) * KG * 512LL + tid * 16;
    const __half* ssrc1_base = s + (long long)(b1 << 3) * KG * 8LL + tid * 8;
    const long long wstep0 = (long long)tib0 * 512LL, sstep0 = (long long)tib0 * 8LL;
    const long long wstep1 = (long long)tib1 * 512LL, sstep1 = (long long)tib1 * 8LL;
    auto loadX = [&](int st, int g) {
        unsigned char* p = stage(st);
#pragma unroll
        for (int u = 0; u < X_ITERS; ++u)
            if (x_ok[u]) cp16(p + x_dst[u], x_src[u] + g * 64);
    };
    auto loadW = [&](int st, int g) {
        unsigned char* pw = stage(st) + X_B;
        if (tid < tib0 * 32) cp16_l2(pw + tid * 16, wsrc0_base + g * wstep0);
        if (tid < tib0) cp16_l2(pw + W_B + tid * 16, ssrc0_base + g * sstep0);
        if (has_b1) {
            if (tid < tib1 * 32) cp16_l2(pw + 4096 + tid * 16, wsrc1_base + g * wstep1);
            if (tid < tib1) cp16_l2(pw + W_B + 128 + tid * 16, ssrc1_base + g * sstep1);
        }
    };
    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
    if (xr < BM) {
        const int zs = STAGES < KG ? STAGES : KG;
        for (int st = 0; st < zs; ++st) {
            unsigned char* p = stage(st);
            for (int c = tid; c < (BM - xr) * CHUNKS; c += THREADS) {
                const int r = xr + c / CHUNKS, ch = c % CHUNKS;
                *reinterpret_cast<uint4*>(p + r * ROW + swz<CHUNKS>(r, ch) * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    grid_launch();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st)
        if (st < KG) loadW(st, st);
    grid_wait();
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < KG) loadX(st, st);
        commit();
    }
    for (int it = 0; it < KG; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < KG) {
            loadX(next % STAGES, next);
            loadW(next % STAGES, next);
        }
        commit();
        const unsigned char* p = stage(it % STAGES);
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + X_B);
        const __half* ps = reinterpret_cast<const __half*>(p + X_B + W_B);
        float d[MT][NT][4];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[MT][4];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                const int r = wm * 32 + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * ROW + swz<CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < NT; ++j) {
                uint32_t b0, b1;
                bpairs8_kt(pw + ((wn * NT + j) * 32 + lane) * WPC, kt, b0, b1);
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (kt == 0) mma0(d[i][j], a[i], b0, b1);
                    else mma(d[i][j], a[i], b0, b1);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const __half2 h = *reinterpret_cast<const __half2*>(ps + (wn * NT + j) * 8 + (lane & 3) * 2);
            const float s0 = __low2float(h), s1 = __high2float(h);
#pragma unroll
            for (int i = 0; i < MT; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
        }
    }
    wait<0>();
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j) {
            const int col = n0 + (wn * NT + j) * 8 + (lane & 3) * 2;
            if (col >= N) continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * 32 + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                if (f32 == 2) {
                    int* dst = reinterpret_cast<int*>(out) + (long long)row * N + col;
                    dst[0] = __float2int_rn(fminf(fmaxf(v0 * 65536.0f, -2.0e8f), 2.0e8f));
                    dst[1] = __float2int_rn(fminf(fmaxf(v1 * 65536.0f, -2.0e8f), 2.0e8f));
                } else if (f32) {
                    const long long os = ldo > 0 ? ldo : (long long)N;
                    float* dst = reinterpret_cast<float*>(out) + (long long)row * os + col;
                    dst[0] = v0;
                    dst[1] = v1;
                } else {
                    const long long os = ldo > 0 ? ldo : (long long)N;
                    *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + (long long)row * os + col) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256, 2) glm_mm8_rows_64x128(
        const __nv_bfloat16* __restrict__ x, long long ldx, const uint32_t* __restrict__ w,
        const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK) {
    mm_kernel<8, 64, 128, 2, 4, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK);
}

// The K slices' partials added in slice order, then rounded once. Vectorized 4x when aligned.
extern "C" __global__ void glm_mm_reduce(const float* __restrict__ part, void* __restrict__ out, long long total, int SK, int f32) {
    glm_pdl::enter();
    const bool vec4 = ((total & 3) == 0) && ((reinterpret_cast<uintptr_t>(part) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & (f32 ? 15u : 7u)) == 0u);
    if (vec4) {
        const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        const long long total4 = total >> 2;
        if (idx4 >= total4) return;
        float4 acc = reinterpret_cast<const float4*>(part)[idx4];
        for (int sl = 1; sl < SK; ++sl) {
            const float4 p = reinterpret_cast<const float4*>(part)[sl * total4 + idx4];
            acc.x = acc.x + p.x;
            acc.y = acc.y + p.y;
            acc.z = acc.z + p.z;
            acc.w = acc.w + p.w;
        }
        if (f32) {
            reinterpret_cast<float4*>(out)[idx4] = acc;
        } else {
            uint2 v;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
            b2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            b2[1] = __floats2bfloat162_rn(acc.z, acc.w);
            reinterpret_cast<uint2*>(out)[idx4] = v;
        }
        return;
    }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int sl = 1; sl < SK; ++sl) acc = acc + part[sl * total + i];
    if (f32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

// Strided K-slice reduction: writes row r, col c directly into out[r * ldo + c] (eliminates columns() copies).
extern "C" __global__ void glm_mm_reduce_strided(const float* __restrict__ part, void* __restrict__ out,
                                                 int M, int N, long long ldo, int SK, int f32) {
    glm_pdl::enter();
    const long long total = (long long)M * N;
    const bool vec4 = ((N & 3) == 0) && ((ldo & 3) == 0) && ((reinterpret_cast<uintptr_t>(part) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & (f32 ? 15u : 7u)) == 0u);
    if (vec4) {
        const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        const long long total4 = total >> 2;
        if (idx4 >= total4) return;
        const int n4 = N >> 2;
        const int row = (int)(idx4 / n4);
        const int col4 = (int)(idx4 % n4);
        const long long dst4 = (long long)row * (ldo >> 2) + col4;
        float4 acc = reinterpret_cast<const float4*>(part)[idx4];
        for (int sl = 1; sl < SK; ++sl) {
            const float4 p = reinterpret_cast<const float4*>(part)[sl * total4 + idx4];
            acc.x = acc.x + p.x;
            acc.y = acc.y + p.y;
            acc.z = acc.z + p.z;
            acc.w = acc.w + p.w;
        }
        if (f32) {
            reinterpret_cast<float4*>(out)[dst4] = acc;
        } else {
            uint2 v;
            __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&v);
            b2[0] = __floats2bfloat162_rn(acc.x, acc.y);
            b2[1] = __floats2bfloat162_rn(acc.z, acc.w);
            reinterpret_cast<uint2*>(out)[dst4] = v;
        }
        return;
    }
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int row = (int)(i / N);
    const int col = (int)(i % N);
    const long long dst = (long long)row * ldo + col;
    float acc = part[i];
    for (int sl = 1; sl < SK; ++sl) acc = acc + part[sl * total + i];
    if (f32) reinterpret_cast<float*>(out)[dst] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[dst] = __float2bfloat16_rn(acc);
}

// Strided BF16 prompt GEMM (SK=1): writes directly into out[row * ldo + col] (eliminates prefill columns() copy).
extern "C" __global__ void __launch_bounds__(256, 1) glm_mm16_rows_strided(
        const __nv_bfloat16* __restrict__ x, long long ldx, const uint32_t* __restrict__ w,
        const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,
        int f32, int M, int N, int K, int SK, long long ldo) {
    mm_kernel<16, 128, 2, 3, true>(x, ldx, w, s, out, part, f32, M, N, K, SK, ldo);
}

// one instance a (bits, row bucket): (16, 1 warp row), (32, 1), (64, 2), (128, 2);
// 8-bit decode uses STAGES=5 for BM=16 (31.4 KiB SMEM, 3 CTAs/SM, +7-11 GB/s on GB10) and STAGES=4 for BM=32.
#define GLM_MM_ALL_ST(B, ST16, ST32)                                                                                    \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_16(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 16, 1, ST16>(x, ldx, w, s, out, part, f32, M, N, K, SK); } \
    extern "C" __global__ void __launch_bounds__(128) glm_mm##B##_32(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 32, 1, ST32>(x, ldx, w, s, out, part, f32, M, N, K, SK); } \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_64(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 64, 2, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }     \
    extern "C" __global__ void __launch_bounds__(256) glm_mm##B##_128(const __nv_bfloat16* __restrict__ x, long long ldx, \
        const uint32_t* __restrict__ w, const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part, \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 128, 2, 3>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
// prompts: 128-row blocks, row blocks fastest (one slice: a prompt's rows fill the GPU and share weight tiles in L2).
// Packed variants use STAGES=2 (<=41 KiB SMEM -> 2 CTAs/SM occupancy on GB10).
#define GLM_MM_ROWS(B, ST)                                                                                              \
    extern "C" __global__ void __launch_bounds__(256, ST == 2 ? 2 : 1) glm_mm##B##_rows(                                \
        const __nv_bfloat16* __restrict__ x, long long ldx, const uint32_t* __restrict__ w,                             \
        const __half* __restrict__ s, void* __restrict__ out, float* __restrict__ part,                                 \
        int f32, int M, int N, int K, int SK) { mm_kernel<B, 128, 2, ST, true>(x, ldx, w, s, out, part, f32, M, N, K, SK); }
GLM_MM_ROWS(16, 3)
GLM_MM_ROWS(8, 2)
GLM_MM_ROWS(6, 2)
GLM_MM_ROWS(4, 2)
#undef GLM_MM_ROWS
GLM_MM_ALL_ST(4, 3, 3)
GLM_MM_ALL_ST(6, 3, 3)
GLM_MM_ALL_ST(8, 4, 4)
GLM_MM_ALL_ST(16, 3, 3)

// -- tiling at load: ops.cu's packed rows and fp16 scales [N][K / 64] -> the tiled chunks and scales ---------------
template <int BITS>
__device__ __forceinline__ void tile_packed(const uint32_t* __restrict__ src, const __half* __restrict__ ss,
                                            uint32_t* __restrict__ dst, __half* __restrict__ ds, int N, int K) {
    constexpr int WPC = BITS / 2;
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // a destination chunk: (tile, group, lane)
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
    const uint32_t* row = src + (long long)n * (K >> 4) * WPC;
    int q[16];
#pragma unroll
    for (int v = 0; v < 16; ++v) {
        const int k = g * 64 + frag_k(lane, v);
        int sq[16];
        codes16<BITS>(row + (long long)(k >> 4) * WPC, sq);
        q[v] = sq[k & 15];
    }
    if constexpr (BITS == 8) {
        const int blk = tt >> 3, in_blk = tt & 7;
        const int tib = min(8, N8 - (blk << 3));
        const long long dst_tile = (long long)(blk << 3) * KG + (long long)g * tib + in_blk;
        pack16<BITS>(q, dst + (dst_tile * 32 + lane) * WPC);
        if (lane < 8) ds[dst_tile * 8 + lane] = ss[(long long)(tt * 8 + lane) * KG + g];
    } else {
        pack16<BITS>(q, dst + c * WPC);
        if (lane < 8) ds[(tg * 8) + lane] = ss[(long long)(tt * 8 + lane) * KG + g];
    }
}

extern "C" __global__ void glm_mm_tile4(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<4>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile6(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<6>(src, ss, dst, ds, N, K);
}
extern "C" __global__ void glm_mm_tile8(const uint32_t* src, const __half* ss, uint32_t* dst, __half* ds, int N, int K) {
    glm_pdl::enter_weights();
    tile_packed<8>(src, ss, dst, ds, N, K);
}

// bf16 rows [N][K] -> the tiled chunks (16 bf16 a chunk, in pair order)
extern "C" __global__ void glm_mm_tile16(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int N, int K) {
    glm_pdl::enter_weights();
    const int KG = K >> 6, N8 = N >> 3;
    const long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (long long)N8 * KG * 32) return;
    const int lane = (int)(c & 31);
    const long long tg = c >> 5;
    const int g = (int)(tg % KG), tt = (int)(tg / KG);
    const int n = tt * 8 + (lane >> 2);
#pragma unroll
    for (int v = 0; v < 16; ++v) dst[c * 16 + v] = src[(long long)n * K + g * 64 + frag_k(lane, v)];
}

// GPU bit-exact equivalent of cuda_qpack.zig:quantize(bits, src, N, K, words, scales) for bits in {4, 6, 8}.
// 1 warp = 1 group of 64 BF16 elements (2 elements/lane), 128 threads (4 warps) per CTA.
extern "C" __global__ void glm_mm_qpack(const uint16_t* __restrict__ src, uint32_t* __restrict__ words,
                                        uint16_t* __restrict__ scales, int N, int K, int bits) {
    glm_pdl::enter();
    const int groups = K >> 6;
    const size_t gid = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= (size_t)N * groups) return;
    const int lane = threadIdx.x & 31;
    const int half_off = 1 << (bits - 1);
    const float qmax = (float)(half_off - 1);
    const uint16_t* gp = src + gid * 64;
    const float v0 = __uint_as_float((uint32_t)gp[2 * lane] << 16);
    const float v1 = __uint_as_float((uint32_t)gp[2 * lane + 1] << 16);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const __half s16 = __float2half_rn(__fdiv_rn(amax, qmax));
    if (lane == 0) scales[gid] = __half_as_ushort(s16);
    const float sc = __half2float(s16);
    auto quant_one = [&](float v) -> uint32_t {
        if (sc == 0.f) return (uint32_t)half_off;
        float r = rintf(__fdiv_rn(v, sc));
        r = fmaxf(-qmax, fminf(qmax, r));
        return (uint32_t)((int)r + half_off);
    };
    const uint32_t q0 = quant_one(v0);
    const uint32_t q1 = quant_one(v1);
    const int wpc = bits >> 1;
    uint32_t* wout = words + gid * 4 * wpc;
    if (bits == 8) {
        const uint32_t pair_lo = q0 | (q1 << 8);
        const uint32_t pair_hi = __shfl_down_sync(0xffffffffu, pair_lo, 1);
        if ((lane & 1) == 0) wout[lane >> 1] = pair_lo | (pair_hi << 16);
    } else if (bits == 4) {
        const uint32_t p0 = q0 | (q1 << 4);
        const uint32_t p1 = __shfl_down_sync(0xffffffffu, p0, 1);
        const uint32_t p2 = __shfl_down_sync(0xffffffffu, p0, 2);
        const uint32_t p3 = __shfl_down_sync(0xffffffffu, p0, 3);
        if ((lane & 3) == 0) wout[lane >> 2] = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
    } else {
        const int c = lane >> 3, sub = lane & 7;
        uint32_t vals[16];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            vals[2 * s] = __shfl_sync(0xffffffffu, q0, c * 8 + s);
            vals[2 * s + 1] = __shfl_sync(0xffffffffu, q1, c * 8 + s);
        }
        if (sub == 0) {
            uint32_t o0 = 0, o1 = 0, o2 = 0;
#pragma unroll
            for (int i = 0; i < 5; ++i) o0 |= vals[i] << (6 * i);
#pragma unroll
            for (int i = 5; i < 10; ++i) o1 |= vals[i] << (6 * (i - 5));
#pragma unroll
            for (int i = 10; i < 15; ++i) o2 |= vals[i] << (6 * (i - 10));
            o0 |= (vals[15] & 3u) << 30;
            o1 |= ((vals[15] >> 2) & 3u) << 30;
            o2 |= ((vals[15] >> 4) & 3u) << 30;
            wout[c * 3 + 0] = o0;
            wout[c * 3 + 1] = o1;
            wout[c * 3 + 2] = o2;
        }
    }
}
