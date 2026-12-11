//! The existing pieced prompt exchanges, isolated so their diagnostic spans stay beside each stream operation.
const std = @import("std");
const cuda = @import("cuda");
const relay = @import("cuda_relay.zig");
const taps = @import("cuda_taps.zig");
const fw = @import("cuda_forward.zig");
const prof = @import("cuda_prof.zig");
const Forward = fw.Forward;
const Site = fw.Forward.Site;
const room = fw.Forward.room;
const share = fw.Forward.share;

var pair_bf16_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn pairBf16On() bool {
    const v = pair_bf16_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const mode: u8 = if (std.c.getenv("TF_GLM_PAIR_BF16")) |s| (if (s[0] == '0') 1 else 2) else 2;
    pair_bf16_mode.store(mode, .monotonic);
    return mode == 2;
}

pub fn useBf16Part(f: *const Forward, j: usize, site: Site, n: usize, total_rows: usize) bool {
    if (!f.splits(n) or f.exchange != .nccl or f.ring) return false;
    const r = f.ranks[0];
    const world = r.w.share.world;
    if (world != 2 or !pairBf16On()) return false;
    // The partials exchange is a collective, so every rank must take the same path. canGlueZeroCopy's
    // nr >= 64 is per-rank (a rank's own glued rows), and rank_scatter.share gives the first n % world
    // ranks one extra row: an uneven piece like 127 rows splits 64/63, putting rank 0 (64) on the BF16
    // zero-copy path and rank 1 (63) on fp32, whose mismatched NCCL send/recv datatypes deadlock both
    // ranks (issue #5: any 127-row prefill piece). Decide on the smallest share any rank gets, n / world.
    if (!f.canGlueZeroCopy(j, site, n / world)) return false;
    return f.canFillBf16(r.w.layers[j], site, total_rows, r.b.prefill);
}

/// overlap.ROW_STEP and PIECES_MAX: piece boundaries on the BF16 prompt matmul's 128-row blocks, at most 16 pieces.
pub const row_step = 128;
pub const max_pieces = 16;

/// overlap.ranges: [lo, hi) row pieces of a chunk of `rows`, about equal on row_step boundaries (fewer when short).
pub fn ranges(rows: usize, pieces: usize, out: *[max_pieces][2]usize) usize {
    const per = (rows + pieces - 1) / pieces;
    const size = (per + row_step - 1) / row_step * row_step;
    var n: usize = 0;
    var lo: usize = 0;
    while (lo < rows) : (lo += size) {
        out[n] = .{ lo, @min(rows, lo + size) };
        n += 1;
    }
    return n;
}

/// A prompt chunk's pieced exchanges (overlap.Overlap): second stream and events; `count`: TF_GLM_OVERLAP_PIECES (3).
pub const Pieces = struct {
    count: usize = 4,
    side: cuda.Stream,
    filled: [max_pieces]cuda.Event,
    gathered: [max_pieces]cuda.Event,
    glues: [max_pieces]cuda.Event, // split: a piece's own rows glued
    shared: [max_pieces]cuda.Event, // split: every rank's glued rows of a piece in
    owns_side: bool = true, // a paired step's second chunk (initTwin) runs on the first's side stream

    /// With `pair` (TF_GLM_PROMPT_PAIR) the side stream runs at the highest priority, ahead of the main stream's grids.
    pub fn init(d: *const cuda.Driver, count: usize, pair: bool) !Pieces {
        if (count == 0 or count > max_pieces) return error.BadPieces;
        return make(d, count, if (pair) try cuda.Stream.initPriority(d, .highest) else try cuda.Stream.init(d, false), true);
    }

    /// A paired step's second chunk on `of`'s side stream: every rank posts both chunks' exchanges in one order.
    pub fn initTwin(d: *const cuda.Driver, of: *const Pieces) !Pieces {
        return make(d, of.count, of.side, false);
    }

    fn make(d: *const cuda.Driver, count: usize, side: cuda.Stream, owns_side: bool) !Pieces {
        var p: Pieces = .{ .count = count, .side = side, .filled = undefined, .gathered = undefined, .glues = undefined, .shared = undefined, .owns_side = owns_side };
        for (&p.filled, &p.gathered, &p.glues, &p.shared) |*a, *b, *g, *s| {
            a.* = try cuda.Event.init(d, false);
            b.* = try cuda.Event.init(d, false);
            g.* = try cuda.Event.init(d, false);
            s.* = try cuda.Event.init(d, false);
        }
        return p;
    }

    pub fn deinit(p: *Pieces) void {
        for (&p.filled, &p.gathered, &p.glues, &p.shared) |*a, *b, *g, *s| {
            a.deinit();
            b.deinit();
            g.deinit();
            s.deinit();
        }
        if (p.owns_side) p.side.deinit();
        p.* = undefined;
    }
};

/// overlap.Overlap.partials: each piece filled on the main stream, exchanged on the second (gathered or split).
pub fn exchangePieces(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize) !void {
    return exchangePiecesOpt(f, p, j, site, cut, false);
}

pub fn exchangePiecesOpt(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize, skip_p0_shared: bool) !void {
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    const D = f.ranks[0].w.config.hidden;
    const total_rows = if (cut.len > 0) cut[cut.len - 1][1] else 0;
    for (cut, 0..) |piece, q| {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const lo = piece[0];
        const n = piece[1] - lo;
        const split = f.splits(n);
        const bf16_part = useBf16Part(f, j, site, n, total_rows);
        const skip_sh = skip_p0_shared and q == 0;
        if (bf16_part) {
            for (f.ranks) |r| try f.fillRowsWideOpt(r, r.w.layers[j], site, lo, piece[1], total_rows, r.b.part + lo * D * 2, false, skip_sh);
        } else {
            for (f.ranks) |r| try f.fillRowsWideOpt(r, r.w.layers[j], site, lo, piece[1], total_rows, if (split) r.b.part + lo * D * 4 else room(r, lo) + r.w.share.rank * n * D * 4, true, skip_sh);
        }
        try p.filled[q].record(f.stream);
        var stamp = prof.span(f.prof, p.side, .wait_filled);
        try p.side.wait(p.filled[q]);
        stamp.end();
        stamp = prof.span(f.prof, p.side, .partials);
        if (bf16_part) {
            try partialsOptBf16(f, p, lo, n);
        } else {
            try partials(f, p, lo, n, split);
        }
        stamp.end();
        try p.gathered[q].record(p.side);
    }
}

/// overlap.Overlap.glue: each piece's glue once its exchange is in, its rows then shared on the second stream.
pub fn gluePieces(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize) !void {
    const sent = try gluePiecesBegin(f, p, j, site, cut);
    try awaitSharedFrom(f, p, j, site, sent, 0, cut.len);
}

/// Glue all pieces and launch shareGlued on `p.side`, returning the bitmask of pieces with pending `p.shared[q]` events.
pub fn gluePiecesBegin(f: *const Forward, p: *const Pieces, j: usize, site: Site, cut: []const [2]usize) !usize {
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    const D = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    const last = site == .ffn and j + 1 == f.ranks[0].w.layers.len;
    const total_rows = if (cut.len > 0) cut[cut.len - 1][1] else 0;
    var sent: usize = 0;
    for (cut, 0..) |piece, q| {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const lo = piece[0];
        const n = piece[1] - lo;
        var stamp = prof.span(f.prof, f.stream, .wait_gathered);
        try f.stream.wait(p.gathered[q]);
        stamp.end();
        if (!f.splits(n)) {
            for (f.ranks) |r| try f.glueRows(r, j, site, lo, piece[1], room(r, lo));
            continue;
        }
        const bf16_part = useBf16Part(f, j, site, n, total_rows);
        for (f.ranks) |r| {
            const mine = share(n, world, r.w.share.rank);
            if (bf16_part) {
                try f.glueRowsOwnBf16(r, j, site, lo + mine[0], lo + mine[1], room(r, lo), r.b.part + (lo + mine[0]) * D * 2, @intCast(r.w.share.rank));
            } else {
                try f.glueRows(r, j, site, lo + mine[0], lo + mine[1], room(r, lo));
            }
        }
        try p.glues[q].record(f.stream);
        stamp = prof.span(f.prof, p.side, .wait_glues);
        try p.side.wait(p.glues[q]);
        stamp.end();
        stamp = prof.span(f.prof, p.side, .glued);
        try shareGlued(f, p, lo, n, last);
        stamp.end();
        try p.shared[q].record(p.side);
        sent |= @as(usize, 1) << @intCast(q);
    }
    return sent;
}

pub fn awaitSharedPiece(f: *const Forward, p: *const Pieces, j: usize, site: Site, sent: usize, q: usize) !void {
    if ((sent >> @intCast(q)) & 1 == 0) return;
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
    const stamp = prof.span(f.prof, f.stream, .wait_shared);
    try f.stream.wait(p.shared[q]);
    stamp.end();
}

pub fn awaitSharedFrom(f: *const Forward, p: *const Pieces, j: usize, site: Site, sent: usize, start_q: usize, count: usize) !void {
    defer prof.context(f.prof, j, null, if (site == .mixer) .mixer else .ffn);
    for (start_q..count) |q| if ((sent >> @intCast(q)) & 1 == 1) {
        prof.context(f.prof, j, q, if (site == .mixer) .mixer else .ffn);
        const stamp = prof.span(f.prof, f.stream, .wait_shared);
        try f.stream.wait(p.shared[q]);
        stamp.end();
    };
}

/// DFlash2's taps after layer j: split glue posts a rank's own rows of x only, so it taps those (shareTaps sends them).
pub fn tapPieces(f: *const Forward, t: taps.Taps, j: usize, cut: []const [2]usize) !void {
    if (taps.slot(j) == null) return;
    const r = f.ranks[0];
    const world = r.w.share.world;
    const row = r.w.config.hc * r.w.config.hidden * 2;
    for (cut) |piece| {
        const lo = piece[0];
        const n = piece[1] - lo;
        if (f.splits(n) and f.exchange == .nccl) {
            const mine = share(n, world, r.w.share.rank);
            try t.at(f.stream, j, r.b.x, lo + mine[0], mine[1] - mine[0]);
            continue;
        }
        if (f.splits(n)) for (f.ranks) |from| if (from.w.share.rank != r.w.share.rank) {
            const mine = share(n, world, from.w.share.rank);
            try f.copy(f.stream, r.b.x + (lo + mine[0]) * row, from.b.x + (lo + mine[0]) * row, (mine[1] - mine[0]) * row);
        };
        try t.at(f.stream, j, r.b.x, lo, n);
    }
}

/// After a pieced pass: every split piece's own tap rows (tapPieces) to every rank, so each rank's taps hold every row.
pub fn shareTaps(f: *const Forward, t: taps.Taps, cut: []const [2]usize) !void {
    const x = switch (f.exchange) {
        .local => return, // tapPieces copied the owners' residual rows in
        .nccl => |x| x,
    };
    const r = f.ranks[0];
    const dims = taps.layers.len * taps.hidden;
    for (cut) |piece| {
        const n = piece[1] - piece[0];
        if (!f.splits(n)) continue;
        const plan: relay.Relay = .{ .world = r.w.share.world, .rank = r.w.share.rank, .n = n };
        if (f.ring) try relay.glued(x.lib, x.comm, f.stream, plan, t.out, piece[0], dims) else try relay.splitGlued(x.lib, x.comm, f.stream, plan, t.out, piece[0], dims);
    }
}

/// A piece's partials on the side stream: gathered whole, or split (each rank's rows of every partial to their owner).
pub fn partials(f: *const Forward, p: *const Pieces, lo: usize, n: usize, split: bool) !void {
    return partialsOpt(f, p, lo, n, split, true);
}

/// Same as `partials`, optionally skipping rank `me`'s local D2D copy when `glueRowsOwn` reads `r.b.part` directly.
pub fn partialsOpt(f: *const Forward, p: *const Pieces, lo: usize, n: usize, split: bool, copy_own: bool) !void {
    const D = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    const bytes = n * D * 4;
    if (!split) switch (f.exchange) {
        .local => for (f.ranks) |to| for (f.ranks) |from| {
            if (to.w.share.rank == from.w.share.rank) continue;
            const off = from.w.share.rank * bytes;
            try f.copy(p.side, room(to, lo) + off, room(from, lo) + off, bytes);
        },
        .nccl => |x| {
            const r = f.ranks[0];
            try x.lib.check(x.lib.api.ncclAllGather(room(r, lo) + r.w.share.rank * bytes, room(r, lo), n * D, .f32, x.comm, p.side.handle), "ncclAllGather");
        },
    } else switch (f.exchange) {
        .local => for (f.ranks) |to| {
            const mine = share(n, world, to.w.share.rank);
            const own = mine[1] - mine[0];
            for (f.ranks) |from| try f.copy(p.side, room(to, lo) + from.w.share.rank * own * D * 4, from.b.part + (lo + mine[0]) * D * 4, own * D * 4);
        },
        .nccl => |x| {
            const r = f.ranks[0];
            const me = r.w.share.rank;
            const mine = share(n, world, me);
            const own = mine[1] - mine[0];
            const plan: relay.Relay = .{ .world = world, .rank = me, .n = n };
            if (f.ring) try relay.partials(x.lib, x.comm, p.side, plan, room(r, lo), r.b.part, lo, D) else try relay.splitPartials(x.lib, x.comm, p.side, plan, room(r, lo), r.b.part, lo, D);
            if (copy_own) try f.copy(p.side, room(r, lo) + me * own * D * 4, r.b.part + (lo + mine[0]) * D * 4, own * D * 4);
        },
    }
}

/// Zero-copy split BF16 partial exchange on `p.side` (direct NCCL send/recv, half wire & DRAM bandwidth).
pub fn partialsOptBf16(f: *const Forward, p: *const Pieces, lo: usize, n: usize) !void {
    const D = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    const x = switch (f.exchange) {
        .local => return error.BadPair,
        .nccl => |x| x,
    };
    const r = f.ranks[0];
    const plan: relay.Relay = .{ .world = world, .rank = r.w.share.rank, .n = n };
    try relay.splitPartialsBf16(x.lib, x.comm, p.side, plan, room(r, lo), r.b.part, lo, D);
}

/// A split piece's glued rows (normed, or hidden after the last layer) to every rank on the side stream.
pub fn shareGlued(f: *const Forward, p: *const Pieces, lo: usize, n: usize, last: bool) !void {
    const D: usize = f.ranks[0].w.config.hidden;
    const world = f.ranks[0].w.share.world;
    switch (f.exchange) {
        .local => for (f.ranks) |from| {
            const mine = share(n, world, from.w.share.rank);
            const bytes = (mine[1] - mine[0]) * D * 2;
            for (f.ranks) |to| if (to.w.share.rank != from.w.share.rank) {
                const at = (lo + mine[0]) * D * 2;
                try f.copy(p.side, (if (last) to.b.hidden else to.b.normed) + at, (if (last) from.b.hidden else from.b.normed) + at, bytes);
            };
        },
        .nccl => |x| {
            const r = f.ranks[0];
            const me = r.w.share.rank;
            const rows_of = if (last) r.b.hidden else r.b.normed;
            const plan: relay.Relay = .{ .world = world, .rank = me, .n = n };
            if (f.ring) try relay.glued(x.lib, x.comm, p.side, plan, rows_of, lo, D) else try relay.splitGlued(x.lib, x.comm, p.side, plan, rows_of, lo, D);
        },
    }
}
