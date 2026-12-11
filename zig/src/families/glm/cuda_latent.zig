//! GLM-5.3-Flash's MLA on the 512-wide latent cache (DSA layers): the Python family's latent on BF16, row by row.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");

/// latent.CHUNK, KT, HB, HB_WIDE, PROMPT_ROWS, PROMPT_RB.
pub const chunk = 512;
pub const key_tile = 32;
pub const heads_tile = 16;
pub const heads_tile_wide = 32;
pub const prompt_rows = 64;
pub const prompt_rb = 64;

/// latent.head_block: a rank's 32 heads a program in prompt chunks (each key read once), 16 in decode windows.
pub fn headBlock(rows: usize) usize {
    return if (rows >= 64) heads_tile_wide else heads_tile;
}

/// latent.chunks_for: 512-key chunks to cover `length` keys.
pub fn chunksFor(length: usize) usize {
    return (length + chunk - 1) / chunk;
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

var absorb_mma_state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on
fn absorbMmaOn() bool {
    const v = absorb_mma_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_ABSORB_MMA")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
    absorb_mma_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

var mla64_state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on
pub fn mla64On() bool {
    const v = mla64_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_MLA64")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
    mla64_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

var mla_fp8_tc_state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on (default on)
pub fn mlaFp8TcOn() bool {
    const v = mla_fp8_tc_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_MLA_FP8_TC")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
    mla_fp8_tc_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// latent.absorb_q (BF16 kv_b): out [rows][heads][lw] bf16 = q [rows][heads][d] . wk [heads][d][lw], fp32 sums.
pub fn absorbQ(set: glue.Set, stream: cuda.Stream, q: u64, wk: u64, out: u64, rows: usize, heads: usize, d: usize, lw: usize) !void {
    if (d != 256 or lw != 512) return error.LatentShape;
    if (rows >= 32 and absorbMmaOn()) {
        var a: cuda.Args = .{};
        inline for (.{ q, wk, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)) }) |v| a.add(v);
        return cuda_pdl.launch(set.glue.absorb_q_mma, .{ .grid = .{ .x = cdiv(rows, 128), .y = 4, .z = @intCast(heads) }, .block = .{ .x = 256 } }, stream, &a);
    }
    try rowBlocksN(set.glue.absorb_q_vec, stream, q, wk, out, rows, heads, lw / 64, 256);
}

/// The absorb and expand launches: rows in one block in decode windows, prompt_rb a block in prompt chunks.
fn rowBlocks(f: cuda.Function, stream: cuda.Stream, in: u64, w: u64, out: u64, rows: usize, heads: usize, cols: usize) !void {
    return rowBlocksN(f, stream, in, w, out, rows, heads, cols, 128);
}

fn rowBlocksN(f: cuda.Function, stream: cuda.Stream, in: u64, w: u64, out: u64, rows: usize, heads: usize, cols: usize, block_x: u32) !void {
    const rb = if (rows >= prompt_rows) prompt_rb else rows;
    var a: cuda.Args = .{};
    inline for (.{ in, w, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(rb)) }) |v| a.add(v);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(heads), .y = @intCast(cols), .z = cdiv(rows, rb) }, .block = .{ .x = block_x } }, stream, &a);
}

/// latent.expand_v (BF16 kv_b): out [rows][heads][dv] bf16 = o_lat [rows][heads][lw] . wv [heads][dv][lw].
pub fn expandV(set: glue.Set, stream: cuda.Stream, ol: u64, wv: u64, out: u64, rows: usize, heads: usize, dv: usize, lw: usize) !void {
    if (dv != 256 or lw != 512) return error.LatentShape;
    if (rows >= 32 and absorbMmaOn()) {
        var a: cuda.Args = .{};
        inline for (.{ ol, wv, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)) }) |v| a.add(v);
        return cuda_pdl.launch(set.glue.expand_v_mma, .{ .grid = .{ .x = cdiv(rows, 128), .y = 2, .z = @intCast(heads) }, .block = .{ .x = 256 } }, stream, &a);
    }
    try rowBlocks(set.glue.expand_v_vec, stream, ol, wv, out, rows, heads, dv / 16);
}

/// A latent cache holds BF16 rows, or E4M3 rows followed by one FP32 scale per row.
pub fn cacheBytes(capacity: usize, lw: usize, kv8: bool) !usize {
    if (kv8 and lw != 512) return error.LatentShape;
    const row = if (kv8) try std.math.add(usize, lw, 4) else try std.math.mul(usize, lw, 2);
    return std.math.mul(usize, capacity, row);
}

/// On pages: the stream's table (i32 page ids) and the step from page to page in bytes and latent rows; 0: in order.
/// `logical`: the sparse token lists stay positions (an E4M3 cache, whose chunks take each key through `pt`, its codes
/// and scales being different units); otherwise tf_glm_dsa_tokens writes each token's BF16 row on the pages.
pub const Table = struct { pt: u64 = 0, ps: u64 = 0, page_rows: u64 = 0, logical: bool = false };

/// BF16 rows through `t`, or E4M3 rows and their scales (scales nonzero): in order, or on pages through `t`, where
/// `cache` and `scales` are this cache's codes and scales in page 0 and pages lie `t.ps` bytes apart.
pub fn latentWriteFormat(set: glue.Set, stream: cuda.Stream, lat: u64, lat_stride: usize, cache: u64, scales: u64, t: Table, pos: u64, rows: usize, lw: usize) !void {
    if (scales == 0) return latentWrite(set, stream, lat, lat_stride, cache, t, pos, rows, lw);
    if (lw != 512) return error.LatentShape;
    var a: cuda.Args = .{};
    inline for (.{ lat, @as(i64, @intCast(lat_stride)), cache, scales, pos }) |v| a.add(v);
    if (t.pt != 0) {
        a.add(t.pt);
        a.add(@as(i64, @intCast(t.ps)));
    }
    const f = if (t.pt != 0) set.glue.lat_write_fp8_paged else set.glue.lat_write_fp8;
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 512 } }, stream, &a);
}

pub const LatWriteBatch = extern struct {
    n_segs: c_int = 0,
    pad: c_int = 0,
    row0: [4]c_int = .{ 0, 0, 0, 0 },
    rows: [4]c_int = .{ 0, 0, 0, 0 },
    cache: [4]u64 = .{ 0, 0, 0, 0 },
    scales: [4]u64 = .{ 0, 0, 0, 0 },
    pos: [4]u64 = .{ 0, 0, 0, 0 },
    pt: [4]u64 = .{ 0, 0, 0, 0 },
    ps: [4]i64 = .{ 0, 0, 0, 0 },
};

pub const MlaDenseBatch = extern struct {
    n_segs: c_int = 0,
    pad: c_int = 0,
    row0: [4]c_int = .{ 0, 0, 0, 0 },
    rows: [4]c_int = .{ 0, 0, 0, 0 },
    nch: [4]c_int = .{ 0, 0, 0, 0 },
    lc: [4]u64 = .{ 0, 0, 0, 0 },
    scales: [4]u64 = .{ 0, 0, 0, 0 },
    pos: [4]u64 = .{ 0, 0, 0, 0 },
    pt: [4]u64 = .{ 0, 0, 0, 0 },
    pstep: [4]i64 = .{ 0, 0, 0, 0 },
};

pub fn latentWriteFormatBatch(set: glue.Set, stream: cuda.Stream, lat: u64, lat_stride: usize, total_rows: usize, batch: LatWriteBatch) !void {
    var a: cuda.Args = .{};
    a.add(lat);
    a.add(@as(i64, @intCast(lat_stride)));
    a.add(batch);
    try cuda_pdl.launch(set.glue.lat_write_fp8_paged_batch, .{ .grid = .{ .x = @intCast(total_rows) }, .block = .{ .x = 512 } }, stream, &a);
}

pub fn attentionDenseBatch(set: glue.Set, stream: cuda.Stream, qa: u64, p: Partials, out: u64, total_rows: usize, heads: usize, max_nch: usize, scale: f32, batch: MlaDenseBatch) !void {
    const use_32 = (heads == 64 and total_rows * max_nch >= 14) or (heads == 32 and total_rows * max_nch >= 24);
    const hb: usize = if (use_32) heads_tile_wide else heads_tile;
    const f = if (use_32) set.glue.chunks_32_fp8_paged_batch else set.glue.chunks_16_fp8_paged_batch;
    var a: cuda.Args = .{};
    inline for (.{ qa, p.po, p.pm, p.pl, @as(i64, @intCast(total_rows)), @as(i64, @intCast(heads)), scale }) |v| a.add(v);
    a.add(batch);
    const shared = if (use_32) glue.chunksSmemFp8(heads_tile_wide) else glue.chunksSmemFp8(heads_tile);
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(total_rows), .y = cdiv(heads, hb), .z = @intCast(max_nch) }, .block = .{ .x = 256 }, .shared = shared }, stream, &a);
    var ma: cuda.Args = .{};
    inline for (.{ p.po, p.pm, p.pl, out, @as(i64, @intCast(total_rows)), @as(i64, @intCast(heads)) }) |v| ma.add(v);
    ma.add(batch);
    try cuda_pdl.launch(set.glue.merge_batch, .{ .grid = .{ .x = @intCast(total_rows), .y = @intCast(heads) }, .block = .{ .x = 128 } }, stream, &ma);
}

/// latent.latent_write: rows of `lat` (stride `lat_stride`) into slots pos .. pos + rows - 1 (pos an i32 on device).
pub fn latentWrite(set: glue.Set, stream: cuda.Stream, lat: u64, lat_stride: usize, cache: u64, t: Table, pos: u64, rows: usize, lw: usize) !void {
    var a: cuda.Args = .{};
    inline for (.{ lat, @as(i64, @intCast(lat_stride)), cache, pos, @as(i64, @intCast(lw)), t.pt, @as(i64, @intCast(t.ps)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.lat_write, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 128 } }, stream, &a);
}

/// The chunk partials of one attention call: po fp32 [nch][rows][heads][lw], pm and pl fp32 [nch][rows][heads].
pub const Partials = struct { po: u64, pm: u64, pl: u64 };

/// latent.attention: causal qa over the cache in `nch` 512-key chunks into out bf16; `dummy`: the merge's count i32.
pub fn attention(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, t: Table, pos: u64, p: Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32, hb: usize) !void {
    return attentionFormat(set, stream, qa, cache, 0, t, pos, p, out, dummy, rows, heads, lw, nch, scale, hb);
}

pub fn useDirect64(scales: u64, t: Table, rows: usize, heads: usize) bool {
    return scales != 0 and t.pt != 0 and (heads == 64 or (heads == 32 and mlaFp8TcOn())) and rows >= 64 and mla64On();
}

fn chunksDirect64(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, tokens: u64, counts: u64, out: u64, rows: usize, heads: usize, lw: usize, w: usize, scale: f32, sparse: bool) !void {
    if (lw != 512) return error.LatentShape;
    if (sparse and !t.logical) return error.TokenUnits;
    var a: cuda.Args = .{};
    inline for (.{ qa, cache, scales, pos, tokens, counts, out, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(w)), scale, @as(c_int, @intFromBool(sparse)), t.pt, @as(i64, @intCast(t.ps)) }) |v| a.add(v);
    if (heads == 32) {
        try cuda_pdl.launch(set.glue.chunks_32_fp8_tc_direct, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 256 }, .shared = glue.chunks32_fp8_tc_smem }, stream, &a);
    } else if (mlaFp8TcOn()) {
        try cuda_pdl.launch(set.glue.chunks_64_fp8_tc_direct, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 512 }, .shared = glue.chunks64_fp8_tc_smem }, stream, &a);
    } else {
        try cuda_pdl.launch(set.glue.chunks_64_fp8_paged_direct, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = 1 }, .block = .{ .x = 512 }, .shared = glue.chunks64_fp8_smem }, stream, &a);
    }
}

pub fn attentionFormat(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, p: Partials, out: u64, dummy: u64, rows: usize, heads: usize, lw: usize, nch: usize, scale: f32, hb: usize) !void {
    if (useDirect64(scales, t, rows, heads)) {
        return chunksDirect64(set, stream, qa, cache, scales, t, pos, 0, 0, out, rows, heads, lw, 0, scale, false);
    }
    try chunks(set, stream, qa, cache, scales, t, pos, 0, 0, p, rows, heads, lw, nch, 0, scale, hb, false);
    try merge(set, stream, p, out, dummy, rows, heads, lw, nch, false);
}

/// latent._dense_chunks (sparse false: keys through pos + r) and _sparse_chunks (row r's `counts` tokens of `tokens`).
/// BF16 takes the table always (pt 0: in order); E4M3 on pages its _paged kernels, the window's arguments then the table.
fn chunks(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, pos: u64, tokens: u64, counts: u64, p: Partials, rows: usize, heads: usize, lw: usize, nch: usize, w: usize, scale: f32, hb: usize, sparse: bool) !void {
    if (lw != 512) return error.LatentShape;
    const kv8 = scales != 0;
    const paged8 = kv8 and t.pt != 0;
    // a paged sparse list's units are the kernel's: positions for E4M3 (Table.logical), the BF16 rows otherwise
    if (sparse and t.pt != 0 and t.logical != paged8) return error.TokenUnits;
    const use_64 = paged8 and heads == 64 and (rows >= 16 or (rows * nch >= 24)) and mla64On();
    // On 48-SM GB10, rows * nch in [14..23] (e.g. R=4..5 sparse decode with 4 chunks) spills chunks_16 (64 CTAs)
    // into a partial 2nd wave; chunks_32 (32 CTAs) fits in 1 wave and saves ~0.8 ms/round.
    const eff_hb = if (!use_64 and paged8 and hb == heads_tile and ((heads == 64 and rows * nch >= 14) or (heads == 32 and rows * nch >= 24))) heads_tile_wide else hb;
    const use_sp_kt16 = !use_64 and paged8 and sparse and (eff_hb == heads_tile or eff_hb == heads_tile_wide);
    const f = if (use_64) set.glue.chunks_64_fp8_paged else switch (eff_hb) {
        heads_tile => if (!kv8) set.glue.chunks_16 else if (use_sp_kt16) set.glue.chunks_16_fp8_paged_sp else if (paged8) set.glue.chunks_16_fp8_paged else set.glue.chunks_16_fp8,
        heads_tile_wide => if (!kv8) set.glue.chunks_32 else if (use_sp_kt16) set.glue.chunks_32_fp8_paged_sp else if (paged8) set.glue.chunks_32_fp8_paged else set.glue.chunks_32_fp8,
        else => return error.HeadBlock,
    };
    var a: cuda.Args = .{};
    a.add(qa);
    a.add(cache);
    if (kv8) a.add(scales);
    inline for (.{ pos, tokens, counts, p.po, p.pm, p.pl, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(i64, @intCast(w)), scale, @as(c_int, @intFromBool(sparse)) }) |v| a.add(v);
    if (!kv8 or paged8) {
        a.add(t.pt);
        a.add(@as(i64, @intCast(t.ps)));
    }
    if (use_64) {
        return cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = 1, .z = @intCast(nch) }, .block = .{ .x = 512 }, .shared = glue.chunks64_fp8_smem }, stream, &a);
    }
    const shared = if (use_sp_kt16)
        (if (eff_hb == heads_tile_wide) glue.chunksSmemFp8Kt16(heads_tile_wide) else glue.chunksSmemFp8Kt16(heads_tile))
    else if (kv8)
        (if (eff_hb == heads_tile_wide) glue.chunksSmemFp8(heads_tile_wide) else glue.chunksSmemFp8(heads_tile))
    else
        (if (eff_hb == heads_tile_wide) glue.chunksSmem(heads_tile_wide) else glue.chunksSmem(heads_tile));
    try cuda_pdl.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = cdiv(heads, eff_hb), .z = @intCast(nch) }, .block = .{ .x = 256 }, .shared = shared }, stream, &a);
}

/// latent.sparse_attention: rows with counts > 0 over their selected tokens (i32 [rows][w]); others left alone.
pub fn sparseAttention(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, t: Table, tokens: u64, counts: u64, w: usize, p: Partials, out: u64, rows: usize, heads: usize, lw: usize, scale: f32) !void {
    return sparseAttentionFormat(set, stream, qa, cache, 0, t, tokens, counts, w, p, out, rows, heads, lw, scale);
}

pub fn sparseAttentionFormat(set: glue.Set, stream: cuda.Stream, qa: u64, cache: u64, scales: u64, t: Table, tokens: u64, counts: u64, w: usize, p: Partials, out: u64, rows: usize, heads: usize, lw: usize, scale: f32) !void {
    if (useDirect64(scales, t, rows, heads)) {
        return chunksDirect64(set, stream, qa, cache, scales, t, 0, tokens, counts, out, rows, heads, lw, w, scale, true);
    }
    const nch = if (w > chunk and (w % chunk) <= 16) w / chunk else chunksFor(w);
    try chunks(set, stream, qa, cache, scales, t, 0, tokens, counts, p, rows, heads, lw, nch, w, scale, headBlock(rows), true);
    try merge(set, stream, p, out, counts, rows, heads, lw, nch, true);
}

fn merge(set: glue.Set, stream: cuda.Stream, p: Partials, out: u64, counts: u64, rows: usize, heads: usize, lw: usize, nch: usize, sparse: bool) !void {
    if (lw != 512) return error.LatentShape;
    var a: cuda.Args = .{};
    inline for (.{ p.po, p.pm, p.pl, out, counts, @as(i64, @intCast(rows)), @as(i64, @intCast(heads)), @as(c_int, @intCast(nch)), @as(c_int, @intFromBool(sparse)) }) |v| a.add(v);
    try cuda_pdl.launch(set.glue.merge, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(heads) }, .block = .{ .x = 128 } }, stream, &a);
}

test "latent.py's tiling rules" {
    try std.testing.expectEqual(@as(usize, 16), headBlock(8));
    try std.testing.expectEqual(@as(usize, 32), headBlock(64));
    try std.testing.expectEqual(@as(usize, 3), chunksFor(1025));
    try std.testing.expectEqual(@as(usize, 1), chunksFor(512));
}
