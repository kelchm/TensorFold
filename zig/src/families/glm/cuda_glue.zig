//! GLM-5.3-Flash's glue on CUDA: the Python family's cuda/glue.py on glm_glue.cu, whose kernels keep Triton's bytes.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const mm_mod = @import("cuda_mm.zig");
const index_mod = @import("cuda_index.zig");

pub const Exl3Scratch = struct { xh: u64 = 0, xh_elems: usize = 0, z: u64 = 0, counters: u64 = 0, x_tmp: u64 = 0, out_tmp: u64 = 0 };

/// What the forward's kernels launch from: our glue's, glm_mm's when tiled, qlinear's lane for FP8 kinds, copy_rows.
pub const Set = struct {
    glue: *const Kernels,
    index: ?*const index_mod.Kernels = null,
    mm: ?*const mm_mod.Kernels = null,
    packs: ?*const mm_mod.Packed = null,
    prompt: bool = false,
    linear: cuda.qlinear.Linear = .{},
    exl3_linear: ?*const cuda.exl3.Linear = null,
    exl3_pfd: ?*const cuda.exl3.Pfdense = null,
    exl3_scratch: Exl3Scratch = .{},
    copy_rows: ?cuda.Function = null,
    /// A decode window's DSA select on many CTAs (cuda_sparse.decodeSelect; TF_GLM_DSEL, default on).
    dsel: bool = false,
};

/// A hidden-size norm's weight: bf16, or float32 (FP4-Local's) read as float32 by the _f32w kernels.
pub const Norm = union(enum) { bf16: u64, f32: u64 };

/// Our glm_glue.cu's functions.
pub const Kernels = struct {
    rmsnorm_4096: cuda.Function,
    rmsnorm_1536: cuda.Function,
    rmsnorm_512: cuda.Function,
    rmsnorm_4096_f32w: cuda.Function,
    residual_add: cuda.Function,
    stream_mean: cuda.Function,
    rank_sum: cuda.Function,
    hc_post: cuda.Function,
    hc_post_partial: cuda.Function,
    hc_post_partial_combine: cuda.Function,
    hc_post_partial_mma: cuda.Function,
    hc_post_partial_mma_tp: cuda.Function,
    hc_post_partial_mma_tp_bf16: cuda.Function,
    hc_post_partial_mma_bf16: cuda.Function,
    hc_post_partial_combine_mma: cuda.Function,
    hc_post_partial_dec32: cuda.Function,
    combine: cuda.Function,
    combine_shared: cuda.Function,
    combine_shared_bf16: cuda.Function,
    combine_hc_post: cuda.Function,
    slice_sum: cuda.Function,
    top1: cuda.Function,
    top1_sums: cuda.Function,
    put_words: cuda.Function,
    embed_b16: cuda.Function,
    conv_shift: cuda.Function,
    swiglu_512: cuda.Function,
    swiglu_64: cuda.Function,
    group_sums: cuda.Function,
    topk: cuda.Function,
    router_tile: cuda.Function,
    router_tile_sk1: cuda.Function,
    router_wsk8: cuda.Function,
    hc_partial: cuda.Function,
    hc_partial8: cuda.Function,
    hc_partial_dec: cuda.Function,
    hc_finish: cuda.Function,
    hc_finish_f32w: cuda.Function,
    absorb_q: cuda.Function,
    expand_v: cuda.Function,
    absorb_q_vec: cuda.Function,
    expand_v_vec: cuda.Function,
    absorb_q_mma: cuda.Function,
    expand_v_mma: cuda.Function,
    lat_write: cuda.Function,
    lat_write_fp8: cuda.Function,
    lat_write_fp8_paged: cuda.Function,
    lat_write_fp8_paged_batch: cuda.Function,
    index_write: cuda.Function,
    index_write_batch: cuda.Function,
    pool_keys: cuda.Function,
    pool_keys_batch: cuda.Function,
    select_rows: cuda.Function,
    select_rows_wide: cuda.Function,
    dsel_scan: cuda.Function, // glm_index_decode.cuh: a decode window's rows marked on many CTAs
    dsel_merge: cuda.Function, // and their picks, a CTA a row
    bmm_decode: cuda.Function,
    bmm_rows: cuda.Function,
    bmm_tile: cuda.Function,
    bmm_tile1: cuda.Function,
    bmm_d32s1: cuda.Function,
    bmm_d32s2: cuda.Function,
    bmm_d32s3: cuda.Function,
    bmm_d64s2: cuda.Function,
    chunks_16: cuda.Function,
    chunks_32: cuda.Function,
    chunks_16_fp8: cuda.Function,
    chunks_32_fp8: cuda.Function,
    chunks_16_fp8_paged: cuda.Function,
    chunks_32_fp8_paged: cuda.Function,
    chunks_16_fp8_paged_batch: cuda.Function,
    chunks_32_fp8_paged_batch: cuda.Function,
    chunks_16_fp8_paged_sp: cuda.Function,
    chunks_32_fp8_paged_sp: cuda.Function,
    chunks_64_fp8_paged: cuda.Function,
    chunks_64_fp8_paged_direct: cuda.Function,
    chunks_64_fp8_tc_direct: cuda.Function,
    chunks_32_fp8_tc_direct: cuda.Function,
    merge: cuda.Function,
    merge_batch: cuda.Function,
    scores: cuda.Function,

    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |name| @field(k, name) = try m.function("tf_glm_" ++ name);
        try k.bmm_tile.allowDynamicShared(bmm_tile_smem);
        try k.bmm_tile1.allowDynamicShared(bmm_tile1_smem[1]);
        try k.chunks_16.allowDynamicShared(chunksSmem(16));
        try k.chunks_32.allowDynamicShared(chunksSmem(32));
        try k.chunks_16_fp8.allowDynamicShared(chunksSmemFp8(16));
        try k.chunks_32_fp8.allowDynamicShared(chunksSmemFp8(32));
        try k.chunks_16_fp8_paged.allowDynamicShared(chunksSmemFp8(16));
        try k.chunks_32_fp8_paged.allowDynamicShared(chunksSmemFp8(32));
        try k.chunks_16_fp8_paged_batch.allowDynamicShared(chunksSmemFp8(16));
        try k.chunks_32_fp8_paged_batch.allowDynamicShared(chunksSmemFp8(32));
        try k.chunks_16_fp8_paged_sp.allowDynamicShared(chunksSmemFp8Kt16(16));
        try k.chunks_32_fp8_paged_sp.allowDynamicShared(chunksSmemFp8Kt16(32));
        try k.chunks_64_fp8_paged.allowDynamicShared(chunks64_fp8_smem);
        try k.chunks_64_fp8_paged_direct.allowDynamicShared(chunks64_fp8_smem);
        try k.chunks_64_fp8_tc_direct.allowDynamicShared(chunks64_fp8_tc_smem);
        try k.chunks_32_fp8_tc_direct.allowDynamicShared(chunks32_fp8_tc_smem);
        return k;
    }
};

/// An element-wise kernel's launch: a block of 256 columns, `rows` x the blocks to cover `d`.
fn rowsLaunch(f: cuda.Function, stream: cuda.Stream, a: *cuda.Args, rows: usize, d: usize) !void {
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(d, 256) }, .block = .{ .x = 256 } }, stream, a);
}

/// As above, 8 columns a thread (16-byte loads), 1024 a block of 128 (Triton's BLOCK); d % 8 == 0, rows 16B-aligned.
fn rows8Launch(f: cuda.Function, stream: cuda.Stream, a: *cuda.Args, rows: usize, d: usize, ptrs: anytype) !void {
    if (d % 8 != 0) return error.WidthNotEights;
    inline for (ptrs) |p| if (p % 16 != 0) return error.RowsUnaligned;
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(d, 1024) }, .block = .{ .x = 128 } }, stream, a);
}

fn i64of(v: usize) i64 {
    return @intCast(v);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn pow2(d: usize) i64 {
    return @intCast(std.math.ceilPowerOfTwoAssert(usize, d));
}

/// glue.rmsnorm: bf16(w * bf16(x / sqrt(mean(x^2) + eps))) into `out`, with `xs` each 64 outputs' fp32 sum.
pub fn rmsnorm(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, w: u64, out: u64, o_stride: usize, xs: ?u64, eps: f32, rows: usize, d: usize) !void {
    const f, const warps: u32 = switch (d) {
        4096 => .{ set.glue.rmsnorm_4096, 8 },
        1536 => .{ set.glue.rmsnorm_1536, 4 },
        512 => .{ set.glue.rmsnorm_512, 4 },
        else => return error.NoRmsnormWidth,
    };
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i64, @intCast(x_stride)));
    a.add(w);
    a.add(out);
    a.add(@as(i64, @intCast(o_stride)));
    a.add(xs orelse @as(u64, 0));
    a.add(eps);
    a.add(@as(c_int, @intFromBool(xs != null)));
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = warps * 32 } }, stream, &a);
}

/// rmsnorm by a Norm: a float32 weight (the hidden size) through rmsnorm_4096_f32w, rmsnorm_4096's arithmetic.
pub fn rmsnormBy(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, n: Norm, out: u64, o_stride: usize, xs: ?u64, eps: f32, rows: usize, d: usize) !void {
    const g = switch (n) {
        .bf16 => |w| return rmsnorm(set, stream, x, x_stride, w, out, o_stride, xs, eps, rows, d),
        .f32 => |g| g,
    };
    if (d != 4096) return error.NoRmsnormWidth;
    var a: cuda.Args = .{};
    inline for (.{ x, i64of(x_stride), g, out, i64of(o_stride), xs orelse @as(u64, 0), eps, @as(c_int, @intFromBool(xs != null)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.rmsnorm_4096_f32w, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &a);
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// swiglu's column block: 512 where it divides the width, else 64 (TP=3's 704 and 640, the latter 128 in glue.py).
fn swigluBlock(w: usize) !usize {
    if (w % 512 == 0) return 512;
    if (w % 64 == 0) return 64;
    return error.NoSwigluBlock;
}

/// glue.swiglu: [gate | up] -> bf16(bf16(silu(min(g, L))) * clip(u, -L, L)), 64-sums in `xs`.
pub fn swiglu(set: Set, stream: cuda.Stream, gu: u64, out: u64, xs: u64, limit: f32, rows: usize, w: usize) !void {
    const block = try swigluBlock(w);
    const f, const threads: u32 = if (block == 512) .{ set.glue.swiglu_512, 128 } else .{ set.glue.swiglu_64, 64 };
    var a: cuda.Args = .{};
    inline for (.{ gu, out, xs, limit, i64of(w) }) |v| a.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(w / block) }, .block = .{ .x = threads } }, stream, &a);
}

/// glm_glue_bmm.cuh's Tile::smem(f32) of tf_glm_bmm_tile: 3 stages of 128 x and 64 w rows, 64 bf16 a row.
pub const bmm_tile_smem: u32 = 3 * (128 + 64) * 64 * 2;
/// tf_glm_bmm_tile1's [bf16, fp32 out]: 3 stages of 128 x and 128 w rows, 32 bf16 a row, or the fp32 tile if larger.
pub const bmm_tile1_smem = [2]u32{ 3 * (128 + 128) * 32 * 2, 128 * (128 + 4) * 4 };
/// common/mla.cuh's wide_smem<hb>(): q (hb x 512), two 32-key tiles, p (hb x 32) in bf16, then max/sum scratch.
pub fn chunksSmem(comptime hb: u32) u32 {
    return (hb * 512 + 2 * 32 * 512 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4;
}
/// Single-buffer FP8 wide_smem<hb, 0, true>(): q (hb x 512), one 32-key tile, p (hb x 32) in bf16, max/sum scratch.
pub fn chunksSmemFp8(comptime hb: u32) u32 {
    return (hb * 512 + 32 * 512 + hb * 32) * 2 + (hb * 4 + 2 * hb) * 4;
}
/// Async KT=16 packed-FP8 paged small-row MLA (HB=16 -> 44,352 B = 2 CTAs/SM; HB=32 -> 59,712 B).
pub fn chunksSmemFp8Kt16(comptime hb: u32) u32 {
    const qkp: u32 = if (hb == 16) 3 * 16 * 16 else 32 * 16;
    return (hb * 512 + 16 * 512) * 2 + 16 * 512 + (qkp + hb * 2 + hb * 2 + 16) * 4;
}
/// 64-head FP8 paged MLA chunk/direct kernels (KT=16, 512 threads, async FP8 prefetch, ps aliased with qkp): 95,296 B.
pub const chunks64_fp8_smem: u32 = (64 * 512 + 16 * 512) * 2 + 16 * 512 + (64 * 16 + 64 * 2 + 2 * 64 + 16) * 4;
/// 64-head FP8 Tensor Core MLA direct kernel (QMMA.16832, KT=32, ST=2, 512 threads): 71,680 B.
pub const chunks64_fp8_tc_smem: u32 = 64 * 512 + 2 * 32 * 512 + 64 * 32 + 4096;
/// 32-head FP8 Tensor Core MLA direct kernel (QMMA.16832, KT=32, ST=1, 256 threads): 35,840 B (2 CTAs/SM on sm_121).
pub const chunks32_fp8_tc_smem: u32 = 32 * 512 + 32 * 512 + 32 * 32 + 2048;

/// K slices of the router's dot (glue.ROUTER_KS): fixed by the shape, as the sliced and the single pass differ in bits.
pub const router_ks = 8;

/// Shared bytes tf_glm_router_tile stages (common/router_mma.cuh): two stages of 64 rows and 32 experts by 64 + 8.
pub const router_tile_smem: u32 = 2 * (64 + 32) * (64 + 8) * 2;

/// glue.router: out [m][ne] fp32 = x . w rows; d a multiple of router_ks x 64, rows on 16 bytes; K slices in `part`.
pub fn router(set: Set, stream: cuda.Stream, x: u64, x_stride: usize, w: u64, out: u64, part: u64, m: usize, d: usize, ne: usize) !void {
    if (d % (router_ks * 64) != 0) return error.RouterWidth; // the Python family's single-pass _router: no GLM width
    if (x % 16 != 0 or x_stride % 8 != 0 or w % 16 != 0) return error.RowShape; // the tiles stage rows by cp.async
    if (m >= 64) {
        var a: cuda.Args = .{};
        inline for (.{ x, w, out, i64of(m), i64of(x_stride), i64of(d), i64of(ne) }) |v| a.add(v);
        return cuda_pdl.launch(set.glue.router_tile_sk1, .{ .grid = .{ .x = cdiv(m, 64), .y = cdiv(ne, 32), .z = 1 }, .block = .{ .x = 128 }, .shared = router_tile_smem }, stream, &a);
    }
    if (m <= 16 and ne % 8 == 0 and d % (router_ks * 64) == 0) {
        var a: cuda.Args = .{};
        inline for (.{ x, w, out, i64of(m), i64of(x_stride), i64of(d), i64of(ne) }) |v| a.add(v);
        return cuda_pdl.launch(set.glue.router_wsk8, .{ .grid = .{ .x = cdiv(ne, 8), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }
    var a: cuda.Args = .{};
    inline for (.{ x, w, part, i64of(m), i64of(x_stride), i64of(d), i64of(ne), @as(c_int, router_ks) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.router_tile, .{ .grid = .{ .x = cdiv(m, 64), .y = cdiv(ne, 32), .z = router_ks }, .block = .{ .x = 128 }, .shared = router_tile_smem }, stream, &a);
    try sliceSum(set, stream, part, out, m * ne, router_ks, true);
}

/// glue.select: top_k by sigmoid + bias (lower id on ties), normed if `norm`, times `scale`, then the shared expert.
pub fn select(set: Set, stream: cuda.Stream, logits: u64, bias: u64, pick: u64, wts: u64, rows: usize, top_k: usize, experts: usize, scale: f32, norm: bool) !void {
    if (experts > 512 or top_k >= 32) return error.TopkTooWide;
    var a: cuda.Args = .{};
    inline for (.{ logits, bias, pick, wts, scale, cint(experts), cint(top_k), @as(c_int, @intFromBool(norm)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.topk, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 32 } }, stream, &a);
}

/// glue.combine: out [rows][d] fp32 = sum over slots in order of wts[r][k] y[r][k] (y fp32 in decode, bf16 in prefill).
pub fn combine(set: Set, stream: cuda.Stream, y: u64, y_f32: bool, wts: u64, out: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, @as(c_int, @intFromBool(y_f32)), wts, out, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine, stream, &a, rows, d, .{ y, out });
}

/// glue.combine + shared slot read directly from sy (fp32 [rows][d]): skips tf_glm_put_slot copy, bit-identical!
pub fn combineShared(set: Set, stream: cuda.Stream, y: u64, y_f32: bool, sy: u64, wts: u64, out: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, @as(c_int, @intFromBool(y_f32)), sy, wts, out, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine_shared, stream, &a, rows, d, .{ y, sy, out });
}

/// Same as `combineShared` for Q16 int32 `ey` (slots==0), writing BF16 partial directly (pairBody BF16 split partials).
pub fn combineSharedBf16(set: Set, stream: cuda.Stream, y: u64, sy: u64, wts: u64, out: u64, rows: usize, d: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ y, @as(c_int, 1), sy, wts, out, i64of(d), @as(c_int, 0) }) |v| a.add(v);
    try rows8Launch(set.glue.combine_shared_bf16, stream, &a, rows, d, .{ y, sy, out });
}

/// K blocks of the hyper-connection mixing dots (glue.HC_BLOCKS): fixed by the shape, like the router's slices.
pub const hc_blocks = 16;

/// The mixing kernels' scratch: rows x blocks x 32 fp32 (24 dots and the sum of squares of each K block).
/// Decode windows (rows <= 64) allocate 32 blocks for fused TP>=2 `hc_post_partial_dec32`.
pub fn hcPartBytes(rows: usize) usize {
    const blocks: usize = if (rows <= 64) 32 else hc_blocks;
    return rows * blocks * 32 * 4;
}

/// glue.hc_pre: streams [rows][s d] -> the collapsed RMS-normed row and its 64-sums `xs`; `post`, `comb` (Sinkhorn).
pub fn hcPre(set: Set, stream: cuda.Stream, x: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    var a: cuda.Args = .{};
    inline for (.{ x, fn_w, part, i64of(s * d), @as(c_int, hc_blocks) }) |v| a.add(v);
    // Decode windows: rows in [1..32] read fn once on 48 CTAs (grid 16x3), 100% bit-identical to hc_partial8.
    if (rows >= 1 and rows <= 32) {
        a.add(cint(rows));
        try cuda_pdl.launch(set.glue.hc_partial_dec, .{ .grid = .{ .x = hc_blocks, .y = 3 }, .block = .{ .x = 1024 } }, stream, &a);
    } else if (rows < 64) {
        try cuda_pdl.launch(set.glue.hc_partial8, .{ .grid = .{ .x = @intCast(rows), .y = hc_blocks }, .block = .{ .x = 1024 } }, stream, &a);
    } else {
        a.add(i64of(rows));
        try cuda_pdl.launch(set.glue.hc_partial, .{ .grid = .{ .x = cdiv(rows, 4), .y = hc_blocks }, .block = .{ .x = 128 } }, stream, &a);
    }
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    var b: cuda.Args = .{};
    inline for (.{ x, part, base, scale, w, out, xs, post, comb, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &b);
}

var hc_mma_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn hcMmaOn() bool {
    const v = hc_mma_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_HC_MMA")) |s| s[0] != '0' else true;
    hc_mma_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

var hc_dec_fuse_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn hcDecFuseOn() bool {
    const v = hc_dec_fuse_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_HC_DEC_FUSE")) |s| s[0] != '0' else true;
    hc_dec_fuse_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// Fused hc_post + hc_pre for TP>=2 decode (rows in 1..32, S=4, D=4096): 2-kernel PDL chain (hc_post_partial_dec32 + hc_finish).
pub fn hcPostPreDecTp(set: Set, stream: cuda.Stream, x: u64, g: u64, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize, world: usize) !void {
    if (d != 4096 or s != 4 or rows == 0 or rows > 32) return error.HcShape;
    var a: cuda.Args = .{};
    inline for (.{ x, g, prev_post, prev_comb, fn_w, part, cint(rows), cint(world) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.hc_post_partial_dec32, .{ .grid = .{ .x = 32 }, .block = .{ .x = 256 } }, stream, &a);
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    var b: cuda.Args = .{};
    inline for (.{ x, part, base, scale, w, out, xs, post, comb, eps, hc_eps, @as(c_int, 32), cint(iters) }) |v| b.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &b);
}

/// Fused hc_post + hc_pre for TP=1 prefill (world==1, S=4, D=4096): 384-row strips keep 12 MiB xout hot in GB10 L2 for hc_finish.
pub fn hcPostPre(set: Set, stream: cuda.Stream, x: u64, g: u64, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    const mma = rows >= 64 and hcMmaOn();
    const strip: usize = if (mma and rows > 256) 256 else rows;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += strip) {
        const nr = @min(strip, rows - r0);
        const xr = x + r0 * s * d * 2;
        const gr = g + r0 * d * 4;
        const ppr = prev_post + r0 * s * 4;
        const pcr = prev_comb + r0 * s * s * 4;
        const or_ = out + r0 * d * 2;
        const xsr = if (xs != 0) xs + r0 * (d / 64) * 4 else 0;
        const pr = post + r0 * s * 4;
        const cr = comb + r0 * s * s * 4;
        var a: cuda.Args = .{};
        inline for (.{ xr, xr, gr, ppr, pcr, fn_w, part, i64of(d), i64of(nr) }) |v| a.add(v);
        if (mma) {
            try cuda_pdl.launch(set.glue.hc_post_partial_mma, .{ .grid = .{ .x = 4, .y = cdiv(nr, 16) }, .block = .{ .x = 256 } }, stream, &a);
        } else {
            try cuda_pdl.launch(set.glue.hc_post_partial, .{ .grid = .{ .x = 4, .y = cdiv(nr, 4) }, .block = .{ .x = 128 } }, stream, &a);
        }
        var b: cuda.Args = .{};
        inline for (.{ xr, part, base, scale, w, or_, xsr, pr, cr, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
        try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, stream, &b);
    }
}

/// Fused hc_post + hc_pre for TP prefill (world>=1, S=4, D=4096): 256-row L2-hot strips; g layout is [world][rows][d] fp32.
pub fn hcPostPreTp(set: Set, stream: cuda.Stream, x: u64, g: u64, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize, world: usize) !void {
    return hcPostPreTpOwn(set, stream, x, g, 0, -1, prev_post, prev_comb, fn_w, base, scale, norm, out, xs, post, comb, part, eps, hc_eps, iters, rows, d, s, world);
}

/// Same as `hcPostPreTp`, optionally reading rank `own_rank`'s partial directly from `own_part` (zero-copy split prefill).
pub fn hcPostPreTpOwn(set: Set, stream: cuda.Stream, x: u64, g: u64, own_part: u64, own_rank: c_int, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize, world: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    if (world <= 1) return hcPostPre(set, stream, x, g, prev_post, prev_comb, fn_w, base, scale, norm, out, xs, post, comb, part, eps, hc_eps, iters, rows, d, s);
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    const g_rs = rows * d;
    const strip: usize = if (rows > 256) 256 else rows;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += strip) {
        const nr = @min(strip, rows - r0);
        const xr = x + r0 * s * d * 2;
        const gr = g + r0 * d * 4;
        const opr = if (own_part != 0) own_part + r0 * d * 4 else 0;
        const ppr = prev_post + r0 * s * 4;
        const pcr = prev_comb + r0 * s * s * 4;
        const or_ = out + r0 * d * 2;
        const xsr = if (xs != 0) xs + r0 * (d / 64) * 4 else 0;
        const pr = post + r0 * s * 4;
        const cr = comb + r0 * s * s * 4;
        var a: cuda.Args = .{};
        inline for (.{ xr, xr, gr, ppr, pcr, fn_w, part, i64of(d), i64of(nr), i64of(g_rs), cint(world), opr, own_rank }) |v| a.add(v);
        try cuda_pdl.launch(set.glue.hc_post_partial_mma_tp, .{ .grid = .{ .x = 4, .y = cdiv(nr, 16) }, .block = .{ .x = 256 } }, stream, &a);
        var b: cuda.Args = .{};
        inline for (.{ xr, part, base, scale, w, or_, xsr, pr, cr, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
        try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, stream, &b);
    }
}

/// Same as `hcPostPreTpOwn`, reading BF16 partials from `g` [world][rows][d] and `own_part` [rows][d] (pairBody BF16 split partials).
pub fn hcPostPreTpOwnBf16(set: Set, stream: cuda.Stream, x: u64, g: u64, own_part: u64, own_rank: c_int, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize, world: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    if (world <= 1) return hcPostPreBf16(set, stream, x, g, prev_post, prev_comb, fn_w, base, scale, norm, out, xs, post, comb, part, eps, hc_eps, iters, rows, d, s);
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    const g_rs = rows * d;
    const strip: usize = if (rows > 256) 256 else rows;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += strip) {
        const nr = @min(strip, rows - r0);
        const xr = x + r0 * s * d * 2;
        const gr = g + r0 * d * 2;
        const opr = if (own_part != 0) own_part + r0 * d * 2 else 0;
        const ppr = prev_post + r0 * s * 4;
        const pcr = prev_comb + r0 * s * s * 4;
        const or_ = out + r0 * d * 2;
        const xsr = if (xs != 0) xs + r0 * (d / 64) * 4 else 0;
        const pr = post + r0 * s * 4;
        const cr = comb + r0 * s * s * 4;
        var a: cuda.Args = .{};
        inline for (.{ xr, xr, gr, ppr, pcr, fn_w, part, i64of(d), i64of(nr), i64of(g_rs), cint(world), opr, own_rank }) |v| a.add(v);
        try cuda_pdl.launch(set.glue.hc_post_partial_mma_tp_bf16, .{ .grid = .{ .x = 4, .y = cdiv(nr, 16) }, .block = .{ .x = 256 } }, stream, &a);
        var b: cuda.Args = .{};
        inline for (.{ xr, part, base, scale, w, or_, xsr, pr, cr, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
        try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, stream, &b);
    }
}

/// Fused hc_post + hc_pre for TP=1 prefill with BF16 branch `g` (bit-identical: hc_post rounds g via rbf before FMA).
pub fn hcPostPreBf16(set: Set, stream: cuda.Stream, x: u64, g: u64, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    const strip: usize = if (rows > 256) 256 else rows;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += strip) {
        const nr = @min(strip, rows - r0);
        const xr = x + r0 * s * d * 2;
        const gr = g + r0 * d * 2;
        const ppr = prev_post + r0 * s * 4;
        const pcr = prev_comb + r0 * s * s * 4;
        const or_ = out + r0 * d * 2;
        const xsr = if (xs != 0) xs + r0 * (d / 64) * 4 else 0;
        const pr = post + r0 * s * 4;
        const cr = comb + r0 * s * s * 4;
        var a: cuda.Args = .{};
        inline for (.{ xr, xr, gr, ppr, pcr, fn_w, part, i64of(d), i64of(nr) }) |v| a.add(v);
        try cuda_pdl.launch(set.glue.hc_post_partial_mma_bf16, .{ .grid = .{ .x = 4, .y = cdiv(nr, 16) }, .block = .{ .x = 256 } }, stream, &a);
        var b: cuda.Args = .{};
        inline for (.{ xr, part, base, scale, w, or_, xsr, pr, cr, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
        try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, stream, &b);
    }
}

/// Fused combineShared + hc_post + hc_pre for TP=1 MoE prefill: 256-row L2-hot strips keep xout hot in GB10 L2.
pub fn hcPostPreCombine(set: Set, stream: cuda.Stream, x: u64, ey: u64, y_f32: bool, sy: u64, wts: u64, slots: usize, prev_post: u64, prev_comb: u64, fn_w: u64, base: u64, scale: u64, norm: Norm, out: u64, xs: u64, post: u64, comb: u64, part: u64, eps: f32, hc_eps: f32, iters: usize, rows: usize, d: usize, s: usize) !void {
    if (d != 4096 or s != 4) return error.HcShape;
    const f, const w = switch (norm) {
        .bf16 => |p| .{ set.glue.hc_finish, p },
        .f32 => |p| .{ set.glue.hc_finish_f32w, p },
    };
    const mma = rows >= 64 and hcMmaOn();
    const strip: usize = if (mma and rows > 256) 256 else rows;
    const ey_eb: usize = if (y_f32) 4 else 2;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += strip) {
        const nr = @min(strip, rows - r0);
        const xr = x + r0 * s * d * 2;
        const eyr = ey + r0 * (if (slots == 0) @as(usize, 1) else slots) * d * ey_eb;
        const syr = if (sy != 0) sy + r0 * d * 4 else 0;
        const wtsr = wts + r0 * slots * 4;
        const ppr = prev_post + r0 * s * 4;
        const pcr = prev_comb + r0 * s * s * 4;
        const or_ = out + r0 * d * 2;
        const xsr = if (xs != 0) xs + r0 * (d / 64) * 4 else 0;
        const pr = post + r0 * s * 4;
        const cr = comb + r0 * s * s * 4;
        var a: cuda.Args = .{};
        inline for (.{ xr, xr, eyr, @as(c_int, @intFromBool(y_f32)), syr, wtsr, cint(slots), ppr, pcr, fn_w, part, i64of(d), i64of(nr) }) |v| a.add(v);
        if (mma) {
            try cuda_pdl.launch(set.glue.hc_post_partial_combine_mma, .{ .grid = .{ .x = 4, .y = cdiv(nr, 16) }, .block = .{ .x = 256 } }, stream, &a);
        } else {
            try cuda_pdl.launch(set.glue.hc_post_partial_combine, .{ .grid = .{ .x = 4, .y = cdiv(nr, 4) }, .block = .{ .x = 128 } }, stream, &a);
        }
        var b: cuda.Args = .{};
        inline for (.{ xr, part, base, scale, w, or_, xsr, pr, cr, eps, hc_eps, @as(c_int, hc_blocks), cint(iters) }) |v| b.add(v);
        try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(nr) }, .block = .{ .x = 256 } }, stream, &b);
    }
}

/// Fused combineShared + hc_post for TP=1 decode (world==1, S=4): skips b.gathered write/read & 42 launches/round.
pub fn combineHcPost(set: Set, stream: cuda.Stream, ey: u64, y_f32: bool, sy: u64, wts: u64, x: u64, xout: u64, post: u64, comb: u64, rows: usize, d: usize, slots: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ ey, @as(c_int, @intFromBool(y_f32)), sy, wts, x, xout, post, comb, i64of(d), cint(slots) }) |v| a.add(v);
    try rows8Launch(set.glue.combine_hc_post, stream, &a, rows, d, .{ ey, sy, xout });
}

/// glue.hc_post: branch = bf16(`g`, rank 0 first); xout[s] = bf16(post[s] branch + sum_t comb[t][s] x[t]); x may alias.
pub fn hcPost(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, post: u64, comb: u64, rows: usize, d: usize, s: usize, world: usize) !void {
    if (s != 4) return error.StreamsNotFour;
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, post, comb, i64of(rows * d), i64of(d), cint(world) }) |v| a.add(v);
    try rows8Launch(set.glue.hc_post, stream, &a, rows, d, .{ x, xout, g });
}

/// glue.rank_sum: out bf16 = partials summed rank 0 first, `me`'s from `own`, others' from `peers` in rank order.
pub fn rankSum(set: Set, stream: cuda.Stream, own: u64, peers: u64, peer_stride: usize, out: u64, me: usize, rows: usize, d: usize, world: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ own, peers, out, i64of(peer_stride), i64of(d), cint(world), cint(me) }) |v| a.add(v);
    try rows8Launch(set.glue.rank_sum, stream, &a, rows, d, .{ own, peers, out });
}

/// glue.residual_add (the MTP block's plain residual): xout = bf16(x + bf16(the partials `g` summed rank 0 first)).
pub fn residualAdd(set: Set, stream: cuda.Stream, x: u64, xout: u64, g: u64, rows: usize, d: usize, world: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, xout, g, i64of(rows * d), i64of(d), cint(world) }) |v| a.add(v);
    try rows8Launch(set.glue.residual_add, stream, &a, rows, d, .{ x, xout, g });
}

/// glue.stream_mean: out [rows][d] = bf16 of the s streams' mean (the final collapse).
pub fn streamMean(set: Set, stream: cuda.Stream, x: u64, out: u64, rows: usize, d: usize, s: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ x, out, i64of(d), cint(s) }) |v| a.add(v);
    try rows8Launch(set.glue.stream_mean, stream, &a, rows, d, .{ x, out });
}

/// glue.embed of a BF16 table: each row's token (ids i32) as `copies` streams of d values, out [rows][copies d].
pub fn embedB16(set: Set, stream: cuda.Stream, ids: u64, table: u64, out: u64, rows: usize, d: usize, copies: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ ids, table, out, i64of(d), cint(copies) }) |v| a.add(v);
    try rowsLaunch(set.glue.embed_b16, stream, &a, rows, d);
}

/// forward._shift_conv: each layer's 3-row conv window becomes rows keep .. keep + 2 of [window; projection rows].
pub fn convShift(set: Set, stream: cuda.Stream, conv: u64, proj: u64, keep: usize, proj_layer: usize, proj_row: usize, layers: usize, c: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ conv, proj, i64of(keep), i64of(3 * c), i64of(proj_layer), i64of(proj_row), i64of(c) }) |v| a.add(v);
    try rowsLaunch(set.glue.conv_shift, stream, &a, layers, c);
}

/// glue._router_sum and qmm._reduce: `total` values summed over `ks` slices in slice order, fp32 or bf16 out.
pub fn sliceSum(set: Set, stream: cuda.Stream, part: u64, out: u64, total: usize, ks: usize, wide: bool) !void {
    var a: cuda.Args = .{};
    inline for (.{ part, out, i64of(total), cint(ks), @as(c_int, @intFromBool(wide)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.slice_sum, .{ .grid = .{ .x = cdiv(total, 1024) }, .block = .{ .x = 128 } }, stream, &a);
}

test "the norm's block is the next power of two of the width" {
    try std.testing.expectEqual(@as(i64, 4096), pow2(4096));
    try std.testing.expectEqual(@as(i64, 8192), pow2(6144));
}

test "the wrappers' shape rules as glue.py's" {
    try std.testing.expectEqual(@as(usize, 512), try swigluBlock(6144)); // swiglu's block at the dense TP=2 width
    try std.testing.expectEqual(@as(usize, 512), try swigluBlock(1024)); // a routed expert's rows at TP=2
    try std.testing.expectEqual(@as(usize, 64), try swigluBlock(704)); // TP=3's first two ranks
    try std.testing.expectEqual(@as(usize, 64), try swigluBlock(640)); // TP=3's last rank
    try std.testing.expectError(error.NoSwigluBlock, swigluBlock(96));
    try std.testing.expectEqual(@as(i64, 512), pow2(288 + 1)); // _topk's BLOCK for 288 experts
    try std.testing.expectEqual(@as(i64, 16), pow2(8 + 1)); // its SLOTP for top-8 and the shared slot
}
