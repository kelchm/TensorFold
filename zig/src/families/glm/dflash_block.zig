//! DFlash2's device passes: the context ingest (taps through fc into the rings) and the block (embed to candidates).
const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");
const mm = @import("cuda_mm.zig");
const q4 = @import("cuda_q4.zig");
const df = @import("dflash.zig");
const Drafter = df.Drafter;
const D = df.D;
const BLOCK = df.BLOCK;

fn go(f: cuda.Function, grid: cuda.Dim3, threads: u32, e: anytype, a: *cuda.Args) !void {
    try cuda_pdl.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, e.stream, a);
}

fn set(e: anytype) glue.Set {
    return .{ .glue = &e.m.glue, .mm = &e.m.mm };
}

/// out[m, n] = x[m, k] . w^T, bf16 out (`wide`: fp32, glm_mm only); `have_gs`: dr.gs already filled by rmsnorm.
fn linGs(dr: *const Drafter, e: anytype, x: u64, w: df.Lin, out: u64, m: usize, wide: bool, have_gs: bool) !void {
    switch (w) {
        .bf16 => |t| try mm.matmul(&e.m.mm, e.stream, x, t.k, t, out, dr.part, m, wide, false),
        .q4 => |q| {
            if (wide) return error.WideFromFourBits;
            if (!have_gs) {
                var a: cuda.Args = .{};
                a.add(x);
                a.add(@as(i32, @intCast(q.k)));
                a.add(@as(i32, @intCast(q.k)));
                a.add(dr.gs);
                try go(dr.k.gsum, .{ .x = @intCast(m) }, 128, e, &a);
            }
            var r0: usize = 0;
            while (r0 < m) : (r0 += 128) {
                const rows = @min(128, m - r0);
                try q4.matmul(&e.m.q4, e.stream, x + r0 * q.k * 2, q.k, dr.gs + r0 * (q.k / 64) * 4, q, out + r0 * q.n * 2, rows);
            }
        },
    }
}

fn lin(dr: *const Drafter, e: anytype, x: u64, w: df.Lin, out: u64, m: usize, wide: bool) !void {
    try linGs(dr, e, x, w, out, m, wide, false);
}

fn linB(dr: *const Drafter, e: anytype, x: u64, w: mm.Tiled, out: u64, m: usize, wide: bool) !void {
    try lin(dr, e, x, .{ .bf16 = w }, out, m, wide);
}

pub fn copy(e: anytype, dst: u64, src: u64, bytes: usize) !void {
    try e.d.check(e.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, e.stream.handle), "cuMemcpyDtoDAsync");
}

pub fn upload(dr: *const Drafter, e: anytype, dst: u64, bytes: []const u8) !void {
    _ = dr;
    try e.d.check(e.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, e.stream.handle), "cuMemcpyHtoDAsync");
}

/// After the pass: the stream idle, a failed RoCE gather's error raised, `src` read into `dst`.
pub fn download(dr: *const Drafter, e: anytype, dst: []u8, src: u64) !void {
    _ = dr;
    try e.stream.synchronize();
    if (e.group) |g| try g.check();
    try cuda.memory.download(e.d, src, std.mem.sliceAsBytes(dst)[0..dst.len]);
}

/// Every rank's `bytes` at buf + rank * bytes into every rank's buf, rank order (the engine's gathers' route).
fn gather(e: anytype, buf: u64, bytes: usize) !void {
    if (e.spans.len == 1) return;
    if (e.group) |g| return g.allGather(e.stream, buf + e.share.rank * bytes, buf, bytes);
    try e.lib.check(e.lib.api.ncclAllGather(buf + e.share.rank * bytes, buf, bytes, .u8, e.comm, e.stream.handle), "ncclAllGather");
}

/// `N` context rows (at `cin_ptr`, with cpos/crings at `cpos_ptr`/`crings_ptr`) through fc, hidden norm and each layer's k, v into the rings.
pub fn ingestPassAtPtrs(dr: *Drafter, e: anytype, cin_ptr: u64, cpos_ptr: u64, crings_ptr: u64, N: usize) !void {
    try lin(dr, e, cin_ptr, dr.fc, dr.c1, N, false);
    try glue.rmsnorm(set(e), e.stream, dr.c1, D, dr.hnorm, dr.ctx, D, dr.gs, df.EPS, N, D);
    for (dr.layers, 0..) |l, li| {
        try linGs(dr, e, dr.ctx, l.kv, dr.ckv, N, false, true);
        var a: cuda.Args = .{};
        a.add(dr.ckv);
        a.add(l.kn);
        a.add(cpos_ptr);
        a.add(crings_ptr);
        a.add(@as(i32, @intCast(li)));
        a.add(df.EPS);
        a.add(df.THETA);
        try go(dr.k.ctx_kv, .{ .x = @intCast(N), .y = 8 }, 64, e, &a);
    }
}

pub fn ingestPassAt(dr: *Drafter, e: anytype, cin_ptr: u64, N: usize) !void {
    return ingestPassAtPtrs(dr, e, cin_ptr, dr.cpos, dr.crings, N);
}

pub fn ingestPass(dr: *Drafter, e: anytype, N: usize) !void {
    return ingestPassAt(dr, e, dr.cin, N);
}

fn conv(dr: *const Drafter, e: anytype, z: u64, which: i32, base: u64, out: u64, add: bool, M: usize, emit_gs: bool) !void {
    var a: cuda.Args = .{};
    a.add(z);
    a.add(dr.dyn);
    a.add(which);
    a.add(base);
    a.add(out);
    a.add(@as(i32, @intFromBool(add)));
    a.add(if (emit_gs) dr.gs else @as(u64, 0));
    try go(dr.k.conv, .{ .x = @intCast(M), .y = D / 1024 }, 256, e, &a);
}

/// The block pass for `S` streams (tables uploaded): embed, 5 layers, norm, each rank's 16 best a row, gathered.
pub fn pass(dr: *Drafter, e: anytype, S: usize, rank0: bool, nch: usize) !void {
    const M = S * BLOCK;
    try glue.embedB16(set(e), e.stream, dr.ids, e.w.embed, dr.x, M, D, 1);
    for (dr.layers, 0..) |l, li| {
        // attention, wrapped in the attention conv
        try glue.rmsnorm(set(e), e.stream, dr.x, D, l.in_norm, dr.y, D, dr.gs, df.EPS, M, D);
        try linGs(dr, e, dr.y, l.a_proj, dr.dyn, M, false, true);
        try conv(dr, e, dr.y, 0, l.a_base, dr.y2, false, M, l.qkv == .q4);
        try linGs(dr, e, dr.y2, l.qkv, dr.qkv, M, false, l.qkv == .q4);
        {
            var a: cuda.Args = .{};
            a.add(dr.qkv);
            a.add(@as(i32, @intCast(df.QKV)));
            a.add(l.qn);
            a.add(l.kn);
            a.add(dr.bpos);
            a.add(df.EPS);
            a.add(df.THETA);
            a.add(dr.q);
            a.add(dr.kb);
            a.add(dr.vb);
            try go(dr.k.block_qkv, .{ .x = @intCast(M), .y = 32 + 8 }, 64, e, &a);
        }
        if (nch == 1) {
            var a: cuda.Args = .{};
            for ([_]u64{ dr.q, dr.kb, dr.vb, dr.rings, dr.starts, dr.froms }) |p| a.add(p);
            a.add(@as(i32, @intCast(li)));
            a.add(df.SCALE);
            a.add(dr.att);
            a.add(if (l.o == .q4) dr.gs else @as(u64, 0));
            try go(dr.k.attn, .{ .x = @intCast(S), .y = 8 }, 256, e, &a);
        } else {
            var a: cuda.Args = .{};
            for ([_]u64{ dr.q, dr.kb, dr.vb, dr.rings, dr.starts, dr.froms }) |p| a.add(p);
            a.add(@as(i32, @intCast(li)));
            a.add(df.SCALE);
            for ([_]u64{ dr.pm, dr.pl, dr.pacc }) |p| a.add(p);
            a.add(@as(i32, @intCast(nch)));
            if (df.attnTcOn()) {
                try go(dr.k.attn_part_tc, .{ .x = @intCast(S), .y = 8, .z = @intCast(nch) }, 64, e, &a);
            } else {
                try go(dr.k.attn_part, .{ .x = @intCast(S), .y = 8, .z = @intCast(nch) }, 256, e, &a);
            }
            var b: cuda.Args = .{};
            for ([_]u64{ dr.pm, dr.pl, dr.pacc, dr.att }) |p| b.add(p);
            b.add(if (l.o == .q4) dr.gs else @as(u64, 0));
            b.add(@as(i32, @intCast(nch)));
            try go(dr.k.attn_merge, .{ .x = @intCast(M), .y = df.QH }, df.HD, e, &b);
        }
        try linGs(dr, e, dr.att, l.o, dr.a, M, false, l.o == .q4);
        try conv(dr, e, dr.a, 1, l.a_base + 2 * D * 2, dr.x, true, M, false);
        // the MLP, wrapped in the MLP conv
        try glue.rmsnorm(set(e), e.stream, dr.x, D, l.post_norm, dr.y, D, dr.gs, df.EPS, M, D);
        try linGs(dr, e, dr.y, l.m_proj, dr.dyn, M, false, true);
        try conv(dr, e, dr.y, 0, l.m_base, dr.y2, false, M, l.gu == .q4);
        try linGs(dr, e, dr.y2, l.gu, dr.gu, M, false, l.gu == .q4);
        {
            var a: cuda.Args = .{};
            a.add(dr.gu);
            a.add(dr.act);
            a.add(@as(i32, @intCast(dr.ff)));
            a.add(if (l.down == .q4) dr.gs else @as(u64, 0));
            try go(dr.k.swiglu, .{ .x = @intCast(M), .y = @intCast((dr.ff + 1023) / 1024) }, 256, e, &a);
        }
        if (dr.split) { // each rank's share of down's K as partials, gathered and summed in rank order
            if (l.down == .q4) {
                const bytes = M * D * 2;
                try linGs(dr, e, dr.act, l.down, dr.sums + e.share.rank * bytes, M, false, true);
                try gather(e, dr.sums, bytes);
                var a: cuda.Args = .{};
                a.add(dr.sums);
                a.add(dr.a);
                a.add(@as(i32, @intCast(M)));
                a.add(@as(i32, @intCast(dr.world)));
                try go(dr.k.sumn_bf16, .{ .x = @intCast(M), .y = D / 1024 }, 256, e, &a);
            } else {
                const bytes = M * D * 4;
                try lin(dr, e, dr.act, l.down, dr.sums + e.share.rank * bytes, M, true);
                try gather(e, dr.sums, bytes);
                var a: cuda.Args = .{};
                a.add(dr.sums);
                a.add(dr.a);
                a.add(@as(i32, @intCast(M)));
                a.add(@as(i32, @intCast(dr.world)));
                try go(dr.k.sumn, .{ .x = @intCast(M), .y = D / 1024 }, 256, e, &a);
            }
        } else try linGs(dr, e, dr.act, l.down, dr.a, M, false, l.down == .q4);
        try conv(dr, e, dr.a, 1, l.m_base + 2 * D * 2, dr.x, true, M, false);
    }
    // Every row through the drafts' 4-bit head (this rank's vocabulary), its 16 best, gathered; rank 0's projections.
    // On TP=1 and TP=2 (world<=2), anchor rows (0, 8, 16, 24) are never read by dflash_select: compact non-anchor rows (7*S).
    const compact = dr.world <= 2;
    const m_out: usize = if (compact) S * (df.BLOCK - 1) else M;
    const src_x: u64 = if (!compact) dr.x else if (S == 1) dr.x + D * 2 else blk: {
        const m2d: cuda.abi.Memcpy2D = .{
            .src = dr.x + D * 2,
            .src_pitch = df.BLOCK * D * 2,
            .dst = dr.a,
            .dst_pitch = (df.BLOCK - 1) * D * 2,
            .width = (df.BLOCK - 1) * D * 2,
            .height = S,
        };
        try e.d.check(e.d.api.cuMemcpy2DAsync_v2(&m2d, e.stream.handle), "cuMemcpy2DAsync");
        break :blk dr.a;
    };
    try glue.rmsnorm(set(e), e.stream, src_x, D, dr.norm, dr.hn, D, dr.xs, df.EPS, m_out, D);
    // Run hproj before the 341 MB draft head matmul while dr.hn is still hot in GB10's L2.
    if (rank0) try linB(dr, e, dr.hn, dr.hproj, dr.g, m_out, true);
    const head = e.w.draft.?;
    var r0: usize = 0;
    while (r0 < m_out) : (r0 += 128) {
        const rows = @min(128, m_out - r0);
        try q4.matmul(&e.m.q4, e.stream, dr.hn + r0 * D * 2, D, dr.xs + r0 * (D / 64) * 4, head, dr.logits + r0 * head.n * 2, rows);
    }
    const chunks = (head.n + 4095) / 4096;
    const nw = m_out * df.CW;
    {
        var a: cuda.Args = .{};
        a.add(dr.logits);
        a.add(@as(i32, @intCast(head.n)));
        a.add(@as(i32, @intCast(e.share.vocab.lo)));
        a.add(dr.pv);
        a.add(dr.pi);
        try go(dr.k.top16_part, .{ .x = @intCast(m_out), .y = @intCast(chunks) }, 256, e, &a);
        const nw128 = S * df.RERANK_POS * df.RERANK_CW;
        if (compact and dr.world == 2) {
            const pack_n = nw + nw128;
            var b: cuda.Args = .{};
            b.add(dr.pv);
            b.add(dr.pi);
            b.add(@as(i32, @intCast(chunks)));
            b.add(dr.gpack + (e.share.rank * pack_n) * 4);
            try go(dr.k.top16_merge, .{ .x = @intCast(m_out) }, 256, e, &b);
            var c128: cuda.Args = .{};
            c128.add(dr.pv);
            c128.add(dr.pi);
            c128.add(@as(i32, @intCast(chunks)));
            c128.add(dr.gpack + (e.share.rank * pack_n + nw) * 4);
            try go(dr.k.top128_merge, .{ .x = @intCast(S * df.RERANK_POS) }, 512, e, &c128);
            try gather(e, dr.gpack, pack_n * 4);
        } else {
            var b: cuda.Args = .{};
            b.add(dr.pv);
            b.add(dr.pi);
            b.add(@as(i32, @intCast(chunks)));
            b.add(dr.gtk + (e.share.rank * nw) * 4);
            try go(dr.k.top16_merge, .{ .x = @intCast(m_out) }, 256, e, &b);
            if (compact and (dr.world > 1 or rank0)) {
                var c128: cuda.Args = .{};
                c128.add(dr.pv);
                c128.add(dr.pi);
                c128.add(@as(i32, @intCast(chunks)));
                c128.add(dr.gtk128 + (e.share.rank * nw128) * 4);
                try go(dr.k.top128_merge, .{ .x = @intCast(S * df.RERANK_POS) }, 512, e, &c128);
                if (dr.world > 1) try gather(e, dr.gtk128, nw128 * 4);
            }
            try gather(e, dr.gtk, nw * 4);
        }
    }
}
