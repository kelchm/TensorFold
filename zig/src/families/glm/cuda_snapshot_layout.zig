//! A compact prefix of a rank's committed GLM state; live sequence addresses and kernel layouts stay fixed.
const std = @import("std");
const State = @import("cuda_state.zig").State;
const page_rows = @import("cuda_state.zig").page_rows;
const Shape = @import("cuda_state.zig").Shape;
const Config = @import("config.zig").Config;
const cache = @import("cuda_dsa_block.zig");

const walk = @import("core").state_walk.Device;

/// TF_GLM_KV_LIVE_HALF=1 (checked by cuda_ranks): a keep holds the live KDA half alone; a disk image must name it.
pub fn liveHalfEnabled() bool {
    return std.mem.eql(u8, @import("profile").lookup("TF_GLM_KV_LIVE_HALF") orelse return false, "1");
}

/// The half a plan keeps: `on` with every KDA layer on the same half gives that half; otherwise both (null).
pub fn halfOf(cur: []const u1, layers: usize, on: bool) ?u1 {
    if (!on or layers == 0 or cur.len != layers) return null;
    const h = cur[0];
    for (cur) |b| if (b != h) return null;
    return h;
}

/// `len` bytes from `live`, or on a paged sequence's pages `span` bytes a page `page` bytes apart, from byte `from`.
pub const Part = walk.Part;
/// Latent caches a plan carries at most: full GLM-5.3's 78 DSA layers and its MTP layer (GLM-5.3-Flash: 12).
pub const max_caches = 79;
pub const Plan = struct {
    parts: [5 * max_caches + 2 + 2 * @import("dflash_snapshot.zig").bands]Part = undefined,
    count: usize = 0,
    len: usize = 0,
    ids: []const u32 = &.{}, // a paged sequence's pages in row order
    sizing: bool = false, // `size`: the rows counted, not read, so no page need be mapped
    shared: usize = 0, // a paged sequence's first pages a page-sharing store holds: their rows stay on them
    half: ?u1 = null, // TF_GLM_KV_LIVE_HALF: the KDA half the plan carries (null: both, the arena head whole)

    const Mode = enum { save, restore, size };

    /// The state at `at`; past `shared` pages only, on a paged sequence whose first pages the store holds.
    pub fn init(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize) !Plan {
        return make(st, c, at, head, shared, .save, halfOf(st.cur, st.kda_layers, liveHalfEnabled()));
    }

    /// A restore's plan: the kept state's own `cur` bits say which half it carries (the slot's may differ by now).
    pub fn initFor(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, cur: []const u1) !Plan {
        return make(st, c, at, head, shared, .restore, halfOf(cur, st.kda_layers, liveHalfEnabled()));
    }

    /// The save plan with a given half (tests and tools): both halves for null.
    pub fn withHalf(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, half: ?u1) !Plan {
        return make(st, c, at, head, shared, .save, half);
    }

    /// The restore plan with a given half (tests and tools): rings land at offset 0 for compact bases.
    pub fn withHalfFor(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, half: ?u1) !Plan {
        return make(st, c, at, head, shared, .restore, half);
    }

    /// A prefix's bytes at `at`, rows to `capacity` counted held or not (a paged sequence holds its request's alone).
    pub fn size(st: *const State, c: *const Config, capacity: usize, at: usize, head: ?usize, shared: usize) !usize {
        return sizeWithHalf(st, c, capacity, at, head, shared, halfOf(st.cur, st.kda_layers, liveHalfEnabled()));
    }

    /// `size` for an explicit KDA `half` (null: both halves); used by disk `seal` to match the image's header.
    pub fn sizeWithHalf(st: *const State, c: *const Config, capacity: usize, at: usize, head: ?usize, shared: usize, half: ?u1) !usize {
        var whole = st.*;
        whole.capacity = capacity;
        return (try make(&whole, c, at, head, shared, .size, half)).len;
    }

    fn make(st: *const State, c: *const Config, at: usize, head: ?usize, shared: usize, mode: Mode, half: ?u1) !Plan {
        if (at > st.capacity or st.caches.len >= max_caches) return error.SnapshotShape;
        if (st.rings.len != 2 * (st.caches.len + 1) or st.pool == 0 or st.pool > st.ring_rows) return error.SnapshotShape;
        if (shared > 0 and (st.table == 0 or shared * page_rows > at)) return error.SnapshotShape; // below `at`
        var p: Plan = .{ .ids = st.pages, .sizing = mode == .size, .shared = shared, .half = half };
        // Arena head ends at st.proj: [st.proj, first) is verify-window scratch (pending == 0 at keep).
        const first = if (st.table != 0) st.rings[0] else if (st.caches.len > 0) st.caches[0].lc else st.mtp_caches.lc;
        if (st.proj < st.arena.buf.ptr or first < st.proj) return error.SnapshotShape;
        if (half) |h| {
            // the arena head in two parts around the dead half: [start, dead) and [dead + len, st.proj)
            const len = try std.math.mul(usize, st.kda_layers, st.rec_layer);
            const dead = st.rec + @as(u64, 1 - h) * len;
            if (dead < st.arena.buf.ptr or dead > st.proj or st.proj - dead < len) return error.SnapshotShape;
            try p.add(st, st.arena.buf.ptr, @intCast(dead - st.arena.buf.ptr));
            try p.add(st, dead + len, @intCast(st.proj - (dead + len)));
        } else try p.add(st, st.arena.buf.ptr, @intCast(st.proj - st.arena.buf.ptr));
        for (st.caches, 0..) |x, j| try p.rows(st, c, x, j, at, st.base, mode);
        if (head) |n| {
            if (n > st.capacity) return error.SnapshotShape;
            try p.rows(st, c, st.mtp_caches, st.caches.len, n, st.mtp_base, mode);
        }
        if (st.mtp_pos_dev < st.arena.buf.ptr or st.mtp_pos_dev - st.arena.buf.ptr > st.arena.buf.len)
            return error.SnapshotShape;
        const end = if (st.table != 0) st.table else st.arena.buf.ptr + st.arena.buf.len; // its table stays its own
        if (end < st.mtp_pos_dev) return error.SnapshotShape;
        try p.add(st, st.mtp_pos_dev, @intCast(end - st.mtp_pos_dev));
        return p;
    }

    fn rows(p: *Plan, st: *const State, c: *const Config, x: cache.Caches, j: usize, at: usize, live_base: usize, mode: Mode) !void {
        const s = Shape.of(c, st.caches.len + 1);
        if (st.pool != s.pool) return error.SnapshotShape;
        const latent = try std.math.mul(usize, at, s.row * @as(usize, if (x.ls == 0) 2 else 1));
        const nb = at / st.pool * st.pool;
        const tail = at - nb; // live incomplete pool tail (0..pool-1); whole pools live in x.pk
        const ring_off: u64 = if (x.pk_rows == 0) 0 else switch (mode) {
            .save => blk: {
                if (nb < live_base or at - live_base > st.ring_rows) return error.SnapshotShape;
                break :blk try std.math.mul(u64, nb - live_base, st.ring_row);
            },
            .restore, .size => blk: {
                if (tail > st.ring_rows) return error.SnapshotShape;
                break :blk 0;
            },
        };
        const ring = if (x.pk_rows == 0) 0 else try std.math.mul(usize, tail, st.ring_row); // shared: none
        const pooled = try std.math.mul(usize, @min(at / s.pool + 2, x.pk_rows), s.i_dim * 2);
        const latent_row = s.row * @as(usize, if (x.ls == 0) 2 else 1);
        try p.addCache(st, x, x.lc, latent, page_rows * latent_row, x.ps);
        // E4M3 scales: beside the codes in the arena, or on pages a part's 512 after its codes
        if (x.ls != 0) try p.addCache(st, x, x.ls, try std.math.mul(usize, at, @sizeOf(f32)), page_rows * @sizeOf(f32), x.ps);
        try p.add(st, st.rings[2 * j] + ring_off, ring);
        try p.add(st, st.rings[2 * j + 1] + ring_off, ring);
        try p.addCache(st, x, x.pk, pooled, s.pkBytes(), if (x.pks != 0) x.pks else x.ps);
    }

    /// A cache's rows: in the arena, or on the sequence's pages, `span` bytes a page (past the store's `shared`).
    fn addCache(p: *Plan, st: *const State, x: cache.Caches, live: u64, len: usize, span: usize, page: u64) !void {
        if (x.pt == 0) return p.add(st, live, len);
        const from = @min(len, p.shared * span);
        if (len == from) return;
        if ((!p.sizing and (len - 1) / span >= p.ids.len) or p.count == p.parts.len) return error.SnapshotShape;
        p.len = try std.math.add(usize, p.len, len - from);
        p.parts[p.count] = .{ .live = live, .len = len - from, .span = span, .page = page, .from = from };
        p.count += 1;
    }

    /// Where a part's bytes from `done` on sit, as many as lie in a row there.
    pub fn piece(p: *const Plan, part: Part, done: usize) Part {
        return walk.piece(p.ids, part, done);
    }

    fn add(p: *Plan, st: *const State, live: u64, len: usize) !void {
        if (len == 0) return;
        if (live < st.arena.buf.ptr) return error.SnapshotShape;
        const off = live - st.arena.buf.ptr;
        if (off > st.arena.buf.len or len > st.arena.buf.len - off or p.count == p.parts.len)
            return error.SnapshotShape;
        p.len = try std.math.add(usize, p.len, len);
        p.parts[p.count] = .{ .live = live, .len = len };
        p.count += 1;
    }
};
