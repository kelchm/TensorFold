//! A GLM kept state's disk image on one rank: its parts at a position, and where each image byte sits in its lease.
const std = @import("std");
const cuda = @import("cuda");
const st_mod = @import("cuda_state.zig");
const sparse = @import("cuda_sparse.zig");
const Config = @import("config.zig").Config;
const pages = @import("cuda_snapshot_pages.zig");
const State = st_mod.State;
const window_rows = st_mod.window_rows;

/// The image's first bytes: format, position, head rows, ring bases, KDA copy bits, layout, owner and cut digest.
pub const Words = struct {
    at: u64,
    mtp_len: u64,
    base: u64,
    mtp_base: u64,
    cur: u64,
    world: u64, // the ranks that wrote it
    layout: Layout = .unsplit,
    owner: u64 = no_owner, // the rank holding its latent rows alone (split layouts); unsplit: no_owner
    below: u64 = 0, // cuda_prompt_cuts.below of the pass that kept it (0 on the plain grid)
    half: ?u1 = null, // TF_GLM_KV_LIVE_HALF=1: the single KDA half the image holds (null: both halves)

    pub const count = 10;
    pub const bytes: u64 = count * 8;
    const format: u64 = 3;
    const layout_mask: u64 = 0xff;
    const live_half_flag: u64 = 1 << 8;
    const half_bit: u64 = 1 << 9;

    /// Which rows each rank's image holds: unsplit, every rank every row (the only layout written so far).
    pub const Layout = enum(u64) { unsplit = 0, _ };
    pub const no_owner: u64 = std.math.maxInt(u64);

    pub fn encode(w: Words) [count]u64 {
        const lword = @backingInt(w.layout) | if (w.half) |h| (live_half_flag | (@as(u64, h) << 9)) else 0;
        return .{ format, w.at, w.mtp_len, w.base, w.mtp_base, w.cur, w.world, lword, w.owner, w.below };
    }

    /// Words read back, refused by name unless this format at `at`, written by `world` ranks in this server's `layout`.
    pub fn decode(x: [count]u64, at: u32, world: u32, layout: Layout) !Words {
        return decodeMode(x, at, world, layout, false);
    }

    /// `decode` checking the encoded KDA live-half bit against this server's `live_half` mode.
    pub fn decodeMode(x: [count]u64, at: u32, world: u32, layout: Layout, live_half: bool) !Words {
        if (x[0] != format or x[1] != at) return error.DiskWords;
        if (x[6] != world) return error.DiskWorld;
        if (x[7] & ~(layout_mask | live_half_flag | half_bit) != 0) return error.DiskLayout;
        const has_half = (x[7] & live_half_flag) != 0;
        const half_val = (x[7] & half_bit) != 0;
        if (!has_half and half_val) return error.DiskLayout;
        if (has_half != live_half) return error.DiskLayout;
        const l: Layout = @fromBackingInt(x[7] & layout_mask);
        if (l != layout) return error.DiskLayout;
        if (if (l == .unsplit) x[8] != no_owner else x[8] >= world) return error.DiskLayout;
        return .{ .at = x[1], .mtp_len = x[2], .base = x[3], .mtp_base = x[4], .cur = x[5], .world = x[6], .layout = l, .owner = x[8], .below = x[9], .half = if (has_half) @intFromBool(half_val) else null };
    }
};

/// A part as the rows store takes it: `row` bytes for each `per` tokens from position 0, or the state's own (row 0).
pub const Part = struct { bytes: u64, row: u32 = 0, per: u32 = 1 };

/// `len` image bytes from `img`: the words, `lease` bytes into the state's lease, or zeros the lease does not hold.
pub const Seg = struct { img: u64, len: u64, from: union(enum) { words, lease: u64, zeros } };

/// What a rank's kept state holds, read from a sequence of the engine (its addresses are not used past here).
pub const Shape = struct {
    prefix: u64, // the sequence's own fields before its caches: KDA conv and states, a window's saved rows
    tail: u64, // its fields after them: the head's position and first-draft row
    layers: u32, // DSA layers, whose rows are shared by position
    latent: u32, // a latent row's bytes
    scales: bool, // fp8 latent rows: a 4-byte scale each
    ring_rows: u32,
    ring_row: u32,
    pool: u32 = sparse.pool,
    pk_rows: u32,
    pooled_row: u32,
    capacity: u32,
    head: bool, // the MTP head's caches are kept (drafting)
    live_half: bool = false, // TF_GLM_KV_LIVE_HALF=1 with KDA layers: prefix carries only the live KDA half
    window: u64, // the prefix's bytes before verify-window scratch (equals prefix once [st.proj, first) is trimmed)
    draft: u64, // the tail's bytes before the first-draft row (written at a prompt pass's end)

    pub fn of(st: *const State, c: *const Config, capacity: usize, head: bool) !Shape {
        return ofMode(st, c, capacity, head, @import("cuda_snapshot_layout.zig").liveHalfEnabled());
    }

    pub fn ofMode(st: *const State, c: *const Config, capacity: usize, head: bool, live_half: bool) !Shape {
        if (st.rings.len == 0 or st.pool == 0 or st.pool > st.ring_rows) return error.SnapshotShape;
        const base = st.arena.buf.ptr;
        const first = if (st.table != 0) st.rings[0] else if (st.caches.len > 0) st.caches[0].lc else st.mtp_caches.lc;
        const end = if (st.table != 0) st.table else base + st.arena.buf.len;
        if (first < base or st.mtp_pos_dev < first or end < st.mtp_pos_dev) return error.SnapshotShape;
        if (st.proj < base or first < st.proj or st.prompt_hidden < st.mtp_pos_dev or end < st.prompt_hidden) return error.SnapshotShape;
        const half_len: u64 = if (live_half and st.kda_layers > 0) try std.math.mul(u64, st.kda_layers, st.rec_layer) else 0;
        if (half_len > 0 and (st.rec < base or st.proj < st.rec or st.proj - st.rec < 2 * half_len)) return error.SnapshotShape;
        const fp8 = st.kv8 or (if (st.caches.len > 0) st.caches[0].ls != 0 else st.mtp_caches.ls != 0);
        return .{
            .window = (st.proj - base) - half_len,
            .draft = st.prompt_hidden - st.mtp_pos_dev,
            .prefix = (st.proj - base) - half_len,
            .tail = end - st.mtp_pos_dev,
            .layers = @intCast(st.caches.len),
            .latent = c.kv_lora * @as(u32, if (fp8) 1 else 2),
            .scales = fp8,
            .ring_rows = @intCast(st.ring_rows),
            .ring_row = @intCast(st.ring_row),
            .pool = @intCast(st.pool),
            .pk_rows = @intCast(capacity / sparse.pool + 2),
            .pooled_row = c.i_dim * 2,
            .capacity = @intCast(capacity),
            .head = head,
            .live_half = half_len > 0,
        };
    }

    /// Rows the image keeps of the head's caches at `at`: a verify window past it, as the cache charges a state.
    pub fn headRows(sh: Shape, at: u32) u32 {
        return @min(sh.capacity, at + window_rows);
    }
};

/// One cache's parts in the lease's order, for `n` rows: latent, scales, live index-ring tail, pooled keys.
fn cache(sh: Shape, n: u64) [5]u64 {
    const ring = (n % sh.pool) * sh.ring_row;
    return .{
        n * sh.latent,
        if (sh.scales) n * 4 else 0,
        ring,
        ring,
        @min(n / sparse.pool + 2, sh.pk_rows) * sh.pooled_row,
    };
}

/// Fixed MTP head disk slot at `n` rows: rings reserve up to `pool - 1` rows so `full >= held` for any `mtp_len <= n`.
fn headCache(sh: Shape, n: u64) [5]u64 {
    var c = cache(sh, n);
    const ring = @min(n, sh.pool - 1) * sh.ring_row;
    c[2] = ring;
    c[3] = ring;
    return c;
}

/// The longest state an image holds: up to the sequence's capacity.
pub fn longest(sh: Shape) u32 {
    return sh.capacity;
}

/// The image at `at` (any cold cut): the words, the prefix, each DSA layer's rows, the head's caches, the tail.
pub fn parts(sh: Shape, at: u32, out: *std.ArrayList(Part), a: std.mem.Allocator) !void {
    if (at == 0 or at > sh.capacity) return error.SnapshotShape;
    try out.appendSlice(a, &.{ .{ .bytes = Words.bytes }, .{ .bytes = sh.prefix } });
    const pooled: u64 = at / sparse.pool;
    for (0..sh.layers) |_| {
        const c = cache(sh, at);
        try out.append(a, .{ .bytes = c[0], .row = sh.latent });
        if (sh.scales) try out.append(a, .{ .bytes = c[1], .row = 4 });
        if (c[2] > 0) try out.appendSlice(a, &.{ .{ .bytes = c[2] }, .{ .bytes = c[3] } });
        // whole pools are rows by position; the pool past them and the spare row stay the state's own
        try out.appendSlice(a, &.{ .{ .bytes = pooled * sh.pooled_row, .row = sh.pooled_row, .per = sparse.pool }, .{ .bytes = c[4] - pooled * sh.pooled_row } });
    }
    if (sh.head) for (headCache(sh, sh.headRows(at))) |n| if (n > 0) try out.append(a, .{ .bytes = n });
    try out.append(a, .{ .bytes = sh.tail });
}

/// The image's segments in order for a state at `at` whose head holds `mtp_len` rows (0 without a head).
pub fn segments(sh: Shape, at: u32, mtp_len: u64, out: *std.ArrayList(Seg), a: std.mem.Allocator) !void {
    if (sh.head and mtp_len > sh.headRows(at)) return error.SnapshotShape;
    var img: u64 = Words.bytes;
    var lease: u64 = 0;
    try out.append(a, .{ .img = 0, .len = Words.bytes, .from = .words });
    const f = front(sh, at);
    try out.append(a, .{ .img = img, .len = f, .from = .{ .lease = 0 } });
    img += f;
    lease += f;
    if (sh.head) for (headCache(sh, sh.headRows(at)), cache(sh, mtp_len)) |full, held| {
        if (held > 0) try out.append(a, .{ .img = img, .len = held, .from = .{ .lease = lease } });
        if (full > held) try out.append(a, .{ .img = img + held, .len = full - held, .from = .zeros });
        img += full;
        lease += held;
    };
    if (sh.tail > 0) try out.append(a, .{ .img = img, .len = sh.tail, .from = .{ .lease = lease } });
}

/// The image bytes after the words that sit in the lease as in the image: the prefix and every DSA layer's parts.
pub fn front(sh: Shape, at: u32) u64 {
    var n: u64 = sh.prefix;
    for (0..sh.layers) |_| for (cache(sh, at)) |x| {
        n += x;
    };
    return n;
}

/// The lease bytes of a state at `at` whose head holds `mtp_len` rows (layout.Plan's length for it).
pub fn leaseBytes(sh: Shape, at: u32, mtp_len: u64) u64 {
    var n: u64 = sh.prefix + sh.tail;
    for (0..sh.layers) |_| for (cache(sh, at)) |x| {
        n += x;
    };
    if (sh.head) for (cache(sh, mtp_len)) |x| {
        n += x;
    };
    return n;
}

/// Rank 0's image bytes at `at` (its head counted at a verify window past `at`).
pub fn imageBytes(sh: Shape, at: u32) u64 {
    var n: u64 = Words.bytes + front(sh, at) + sh.tail;
    if (sh.head) for (headCache(sh, sh.headRows(at))) |x| {
        n += x;
    };
    return n;
}

/// `len` bytes at `off` of rank `rank`'s image; `shared`: past rank 0's prefix, the same bytes every rank holds.
pub const Piece = struct { rank: u32, off: u64, len: u64, shared: bool };

/// The store's image at `at`: rank 0's, then each other rank's prefix (rank 0's bytes stand for all the rest).
pub fn storeParts(sh: Shape, prefixes: []const u64, at: u32, out: *std.ArrayList(Part), a: std.mem.Allocator) !void {
    try parts(sh, at, out, a);
    for (prefixes[1..]) |p| try out.append(a, .{ .bytes = p });
}

/// Store image bytes [off, off + len) split by rank: rank 0's image, then rank r's prefix after its words.
pub fn route(sh: Shape, prefixes: []const u64, at: u32, off: u64, len: u64, out: *std.ArrayList(Piece), a: std.mem.Allocator) !void {
    const own = Words.bytes + sh.prefix; // rank 0's bytes no other rank holds
    var start: u64 = 0; // the section's first store byte
    for (prefixes, 0..) |p, r| {
        const size = if (r == 0) imageBytes(sh, at) else p;
        defer start += size;
        const lo = @max(off, start);
        const hi = @min(off + len, start + size);
        if (lo >= hi) continue;
        if (r > 0) {
            try out.append(a, .{ .rank = @intCast(r), .off = Words.bytes + lo - start, .len = hi - lo, .shared = false });
            continue;
        }
        if (lo < own) try out.append(a, .{ .rank = 0, .off = lo, .len = @min(hi, own) - lo, .shared = false });
        if (hi > own) try out.append(a, .{ .rank = 0, .off = @max(lo, own), .len = hi - @max(lo, own), .shared = true });
    }
    if (off + len > start) return error.SnapshotShape;
}

/// `len` store image bytes at `off`.
pub const Span = struct { off: u64, len: u64 };

/// Store image bytes no prompt pass to `at` writes: each rank's window rows, pools past the whole ones, the draft row.
pub fn unwritten(sh: Shape, prefixes: []const u64, windows: []const u64, at: u32, mtp_len: u64, out: *std.ArrayList(Span), a: std.mem.Allocator) !void {
    if (windows.len != prefixes.len or windows.len == 0 or windows[0] != sh.window or sh.window > sh.prefix) return error.SnapshotShape;
    if (sh.head and mtp_len > sh.headRows(at)) return error.SnapshotShape;
    var img: u64 = Words.bytes + sh.prefix;
    if (sh.prefix > sh.window) try out.append(a, .{ .off = Words.bytes + sh.window, .len = sh.prefix - sh.window });
    for (0..sh.layers) |_| {
        const c = cache(sh, at);
        const whole = at / sparse.pool * sh.pooled_row;
        img += c[0] + c[1] + c[2] + c[3];
        try out.append(a, .{ .off = img + whole, .len = c[4] - whole });
        img += c[4];
    }
    if (sh.head) {
        const full = headCache(sh, sh.headRows(at));
        const held = cache(sh, mtp_len)[4];
        const whole = mtp_len / sparse.pool * sh.pooled_row;
        img += full[0] + full[1] + full[2] + full[3];
        try out.append(a, .{ .off = img + whole, .len = held - whole }); // past `held`, the image's zeros
        img += full[4];
    }
    if (sh.tail > sh.draft) try out.append(a, .{ .off = img + sh.draft, .len = sh.tail - sh.draft });
    img += sh.tail;
    for (prefixes[1..], windows[1..]) |p, w| {
        if (w > p) return error.SnapshotShape;
        if (p > w) try out.append(a, .{ .off = img + w, .len = p - w }); // a rank's section is its prefix alone
        img += p;
    }
}

/// Zeros `spans` of `bytes`, store image bytes from `from`, where they overlap.
pub fn clear(spans: []const Span, from: u64, bytes: []u8) void {
    for (spans) |s| {
        const lo = @max(s.off, from);
        const hi = @min(s.off + s.len, from + bytes.len);
        if (lo < hi) @memset(bytes[@intCast(lo - from)..@intCast(hi - from)], 0);
    }
}

/// Copies between `host` and image bytes [off, off + host.len) of a lease: out (lease to host) or in.
pub const Copy = struct {
    d: *const cuda.Driver,
    pool: *const pages.Pool,
    lease: *const pages.Lease,
    segs: []const Seg,
    words: *[Words.count]u64,

    pub fn run(c: Copy, off: u64, host: []u8, out: bool) !void {
        const end = off + host.len;
        for (c.segs) |s| {
            const lo = @max(off, s.img);
            const hi = @min(end, s.img + s.len);
            if (lo >= hi) continue;
            const h = host[@intCast(lo - off)..][0..@intCast(hi - lo)];
            switch (s.from) {
                .words => {
                    const w = std.mem.asBytes(c.words)[@intCast(lo - s.img)..][0..h.len];
                    if (out) @memcpy(h, w) else @memcpy(w, h);
                },
                .zeros => if (out) @memset(h, 0),
                .lease => |at| try c.leased(at + (lo - s.img), h, out),
            }
        }
    }

    /// `len` device bytes at `src` into image bytes from `off`, queued on `stream`: no host copy (a link's buffer).
    pub fn fromDevice(c: Copy, off: u64, src: u64, len: u64, stream: cuda.abi.Stream) !void {
        const arena = c.pool.arena orelse return error.NoSnapshotRoom;
        const end = off + len;
        for (c.segs) |s| {
            const lo = @max(off, s.img);
            const hi = @min(end, s.img + s.len);
            if (lo >= hi) continue;
            const at = switch (s.from) {
                .words => return error.SnapshotShape, // the words go with the seal, from the host
                .zeros => continue,
                .lease => |x| x + (lo - s.img),
            };
            if (at + (hi - lo) > c.lease.ids.items.len * pages.page) return error.SnapshotSize;
            var done: u64 = 0;
            while (done < hi - lo) {
                const x = at + done;
                const n = @min(hi - lo - done, pages.page - x % pages.page);
                const dev = arena.ptr() + @as(u64, c.lease.ids.items[@intCast(x / pages.page)]) * pages.page + x % pages.page;
                try c.d.check(c.d.api.cuMemcpyDtoDAsync_v2(dev, src + (lo - off) + done, @intCast(n), stream), "cuMemcpyDtoDAsync");
                done += n;
            }
        }
    }

    /// Lease bytes from `at`, a page at a time (each page is a run of the snapshot arena).
    fn leased(c: Copy, at: u64, host: []u8, out: bool) !void {
        const arena = c.pool.arena orelse return error.NoSnapshotRoom;
        if (at + host.len > c.lease.ids.items.len * pages.page) return error.SnapshotSize;
        var done: usize = 0;
        while (done < host.len) {
            const x = at + done;
            const n = @min(host.len - done, pages.page - x % pages.page);
            const dev = arena.ptr() + @as(u64, c.lease.ids.items[@intCast(x / pages.page)]) * pages.page + x % pages.page;
            const p = host[done..][0..n];
            if (out) {
                try cuda.memory.download(c.d, dev, p); // staged through the pinned buffer on an integrated GPU
            } else try c.d.check(c.d.api.cuMemcpyHtoD_v2(dev, p.ptr, n), "cuMemcpyHtoD");
            done += n;
        }
    }
};

test {
    _ = @import("cuda_disk_image_test.zig");
}
