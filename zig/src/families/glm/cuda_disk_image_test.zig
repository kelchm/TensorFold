//! GLM's disk image on a driver whose device memory is host memory: sizes against the snapshot plan, a round trip.
const std = @import("std");
const cuda = @import("cuda");
const weights = @import("cuda_weights.zig");
const shard = @import("cuda_shard.zig");
const image = @import("cuda_disk_image.zig");
const State = @import("cuda_state.zig").State;
const Plan = @import("cuda_snapshot_layout.zig").Plan;
const pages = @import("cuda_snapshot_pages.zig");
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectError = std.testing.expectError;

/// Device addresses are host addresses: allocations from the page allocator, copies and fills as memcpy and memset.
pub const H = struct {
    var held: [16]struct { ptr: u64 = 0, len: usize = 0 } = @splat(.{});
    pub fn bytes(p: u64, n: usize) []u8 {
        return @as([*]u8, @ptrFromInt(p))[0..n];
    }
    fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
        const m = std.heap.page_allocator.alloc(u8, n) catch return 2;
        for (&held) |*h| if (h.ptr == 0) {
            h.* = .{ .ptr = @intFromPtr(m.ptr), .len = n };
            out.* = h.ptr;
            return 0;
        };
        std.heap.page_allocator.free(m);
        return 2;
    }
    fn free(p: u64) callconv(.c) cuda.abi.Result {
        for (&held) |*h| if (h.ptr == p) {
            std.heap.page_allocator.free(bytes(h.ptr, h.len));
            h.* = .{};
            return 0;
        };
        return 1;
    }
    fn set(p: u64, v: u8, n: usize) callconv(.c) cuda.abi.Result {
        @memset(bytes(p, n), v);
        return 0;
    }
    fn set32(p: u64, v: c_uint, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        @memset(@as([*]u32, @ptrFromInt(p))[0..n], v);
        return 0;
    }
    fn dtod(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        @memcpy(bytes(dst, n), bytes(src, n));
        return 0;
    }
    fn dtoh(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], bytes(src, n));
        return 0;
    }
    fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn contextDevice(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn deviceAttribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0; // a discrete card: cuda.memory.download copies straight to the host
        return 0;
    }
    pub fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD8_v2 = set;
        d.api.cuMemsetD32Async = set32;
        d.api.cuMemcpyDtoDAsync_v2 = dtod;
        d.api.cuMemcpyDtoH_v2 = dtoh;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuStreamSynchronize = wait;
        d.api.cuCtxGetDevice = contextDevice;
        d.api.cuDeviceGetAttribute = deviceAttribute;
        return d;
    }
};

pub const capacity = 6144; // past the index rings' 4,096 rows, so a state at the end holds a full ring

/// TP=2 rank 0's shapes on KDA, DSA, KDA, DSA layers.
pub const Model = struct {
    layers: [4]weights.Layer,
    w: weights.Weights,

    pub fn init(m: *Model) !void {
        for (&m.layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
        m.w = undefined;
        m.w.config = .{};
        m.w.share = try shard.Share.of(&m.w.config, 0, 2);
        m.w.layers = &m.layers;
    }
};

test "GLM disk image: the lease bytes the image counts are the snapshot plan's, at each position and head length" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    for ([_]bool{ false, true }) |kv8| {
        var st = try State.initFormat(std.testing.allocator, &d, &m.w, capacity, kv8);
        defer st.deinit();
        for ([_]bool{ false, true }) |head| {
            const sh = try image.Shape.of(&st, &m.w.config, capacity, head);
            for ([_]u32{ 2048, 4096, 6144 }) |at| {
                for ([_]u64{ at - 1, at, sh.headRows(at) }) |mtp| {
                    st.base = (at -| 1024) / st.pool * st.pool;
                    st.mtp_base = (@as(usize, @intCast(mtp)) -| 1024) / st.pool * st.pool;
                    const plan = try Plan.init(&st, &m.w.config, at, if (head) mtp else null, 0);
                    try expectEqual(@as(u64, plan.len), image.leaseBytes(sh, at, if (head) mtp else 0));
                }
            }
        }
    }
}

test "GLM disk image: the longest state is a position the store's parts take, so the staging floor prices it" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    // capacities off and on a pool's edge: rows.attach prices `longest` and falls back to its default on an error
    for ([_]usize{ capacity, capacity + 1, capacity + 3 }) |cap| {
        var st = try State.initFormat(a, &d, &m.w, cap, false);
        defer st.deinit();
        const sh = try image.Shape.of(&st, &m.w.config, cap, true);
        const at = image.longest(sh);
        try expectEqual(@as(u32, @intCast(cap)), at);
        var parts: std.ArrayList(image.Part) = .empty;
        defer parts.deinit(a);
        try image.storeParts(sh, &.{ sh.prefix, sh.prefix }, at, &parts, a);
        try expect(parts.items.len > 0);
        try expectError(error.SnapshotShape, image.storeParts(sh, &.{ sh.prefix, sh.prefix }, at + 1, &parts, a));
    }
}

test "GLM disk image: the store's rows are by position from 0 in whole blocks; rings, pools in progress and the head are its own" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    var st = try State.initFormat(std.testing.allocator, &d, &m.w, capacity, true);
    defer st.deinit();
    const sh = try image.Shape.of(&st, &m.w.config, capacity, true);
    const a = std.testing.allocator;
    var list: std.ArrayList(image.Part) = .empty;
    defer list.deinit(a);
    var segs: std.ArrayList(image.Seg) = .empty;
    defer segs.deinit(a);
    const at: u32 = 6144;
    try image.parts(sh, at, &list, a);
    try image.segments(sh, at, at, &segs, a);
    var total: u64 = 0;
    var rows: usize = 0;
    for (list.items) |p| {
        total += p.bytes;
        if (p.row == 0) continue;
        rows += 1;
        try expect(256 % p.per == 0);
        try expectEqual(@as(u64, at / p.per) * p.row, p.bytes); // a pooled part counts the whole pools alone
    }
    try expectEqual(@as(usize, 3 * 2), rows); // each DSA layer's latent rows, scales and whole pools
    const last = segs.items[segs.items.len - 1];
    try expectEqual(total, last.img + last.len);
    try expectEqual(@as(u64, 2 * 256), list.items[5].bytes); // layer 0's pools past `at`: the spare rows (0 ring tail at 6144)
    try expectError(error.SnapshotShape, image.segments(sh, at, sh.headRows(at) + 1, &segs, a));
}

test "GLM disk image: a kept state's image read out of its lease restores every planned byte into another sequence" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    const c = &m.w.config;
    var st = try State.initFormat(a, &d, &m.w, capacity, false);
    defer st.deinit();
    for (H.bytes(st.arena.buf.ptr, st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    var pool = try pages.Pool.init(a, &d, 64 << 20, false);
    defer pool.deinit();
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const at: u32 = 2048;
    const mtp: u64 = at - 1; // a head one row behind: its last image row is not in the lease
    const sh = try image.Shape.of(&st, c, capacity, true);
    const plan = try Plan.init(&st, c, at, mtp, 0);
    var kept = try pool.take(plan.len);
    defer pool.give(&kept);
    try pool.move(stream, &kept, &plan, true);
    var segs: std.ArrayList(image.Seg) = .empty;
    defer segs.deinit(a);
    try image.segments(sh, at, mtp, &segs, a);
    const last = segs.items[segs.items.len - 1];
    const img = try a.alloc(u8, @intCast(last.img + last.len));
    defer a.free(img);
    var words = (image.Words{ .at = at, .mtp_len = mtp, .base = at / 4 * 4, .mtp_base = mtp / 4 * 4, .cur = 0b10, .world = 2 }).encode();
    const out: image.Copy = .{ .d = &d, .pool = &pool, .lease = &kept, .segs = segs.items, .words = &words };
    const cut = [_]u64{ 0, 1000, plan.len / 2, img.len }; // the store asks for ranges, not the whole image
    for (cut[0..3], cut[1..]) |lo, hi| try out.run(lo, img[@intCast(lo)..@intCast(hi)], true);
    for (segs.items) |s| if (s.from == .zeros) for (img[@intCast(s.img)..][0..@intCast(s.len)]) |b| try expectEqual(@as(u8, 0), b);
    // a blank state as a disk read takes it (room for the head's whole window), filled from the image
    var blank = try pool.take(@intCast(image.imageBytes(sh, at) - image.Words.bytes));
    defer pool.give(&blank);
    var back: [image.Words.count]u64 = undefined;
    const in: image.Copy = .{ .d = &d, .pool = &pool, .lease = &blank, .segs = segs.items, .words = &back };
    try in.run(0, img, false);
    const w = try image.Words.decode(back, at, 2, .unsplit);
    try expectEqual(mtp, w.mtp_len);
    try expectEqual(@as(u64, 0b10), w.cur);
    try expectError(error.DiskWords, image.Words.decode(back, at + 2048, 2, .unsplit));
    var fresh = try State.initFormat(a, &d, &m.w, capacity, false);
    defer fresh.deinit();
    const into = try Plan.initFor(&fresh, c, at, w.mtp_len, 0, fresh.cur);
    try expectEqual(plan.len, into.len);
    try pool.move(stream, &blank, &into, false);
    for (plan.parts[0..plan.count], into.parts[0..into.count]) |x, y| {
        try std.testing.expectEqualSlices(u8, H.bytes(x.live, x.len), H.bytes(y.live, y.len));
    }
}

test "GLM disk image: the store's image is rank 0's then each other rank's prefix, and routes every byte once" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    var st = try State.initFormat(a, &d, &m.w, capacity, true);
    defer st.deinit();
    const sh = try image.Shape.of(&st, &m.w.config, capacity, true);
    const at: u32 = 4096;
    const prefixes = [_]u64{ sh.prefix, sh.prefix - 4096, sh.prefix + 512 }; // TP=3: heads one by one
    var list: std.ArrayList(image.Part) = .empty;
    defer list.deinit(a);
    try image.storeParts(sh, &prefixes, at, &list, a);
    var total: u64 = 0;
    for (list.items) |p| total += p.bytes;
    try expectEqual(image.imageBytes(sh, at) + prefixes[1] + prefixes[2], total);
    var pieces: std.ArrayList(image.Piece) = .empty;
    defer pieces.deinit(a);
    var seen: [3]u64 = .{ 0, 0, 0 };
    var shared: u64 = 0;
    const cuts = [_]u64{ 0, 40, image.Words.bytes + sh.prefix - 8, image.imageBytes(sh, at) + 100, total }; // ranges across the seams
    for (cuts[0 .. cuts.len - 1], cuts[1..]) |lo, hi| {
        pieces.clearRetainingCapacity();
        try image.route(sh, &prefixes, at, lo, hi - lo, &pieces, a);
        var n: u64 = 0;
        for (pieces.items) |p| {
            n += p.len;
            seen[p.rank] += p.len;
            if (p.shared) shared += p.len;
            if (p.rank > 0) try expect(p.off >= image.Words.bytes and p.off + p.len <= image.Words.bytes + prefixes[p.rank] and !p.shared);
            if (p.shared) try expect(p.rank == 0 and p.off >= image.Words.bytes + sh.prefix);
        }
        try expectEqual(hi - lo, n);
    }
    try expectEqual(image.imageBytes(sh, at), seen[0]);
    try expectEqual(prefixes[1], seen[1]);
    try expectEqual(prefixes[2], seen[2]);
    try expectEqual(image.imageBytes(sh, at) - image.Words.bytes - sh.prefix, shared);
    try expectError(error.SnapshotShape, image.route(sh, &prefixes, at, total - 4, 8, &pieces, a));
}

/// The fields of an engine the kept-state functions read, over a host-memory driver.
const Fake = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    c: @import("config.zig").Config,
    cur: struct { st: State, in_head: usize = 0 },
    capacity: usize = capacity,
    mtp: bool = true,
    snaps: std.AutoHashMapUnmanaged(u64, @import("cuda_engine_types.zig").Snap) = .empty,
    snap_pages: ?pages.Pool = null,
    share_pages: bool = false,
};

test "GLM disk image: a disk read's blank state is refused until sealed, and its seal checks the words" {
    const snaps = @import("cuda_snapshots.zig");
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    var e: Fake = .{ .gpa = a, .d = &d, .stream = .{ .d = &d, .handle = null }, .c = m.w.config, .cur = .{ .st = try State.initFormat(a, &d, &m.w, capacity, false) } };
    defer e.cur.st.deinit();
    e.snap_pages = try pages.Pool.init(a, &d, 256 << 20, false);
    defer e.snap_pages.?.deinit();
    try e.snaps.ensureTotalCapacity(a, 8);
    defer e.snaps.deinit(a);
    const at: u32 = 2048;
    try snaps.blankAs(&e, 7, at);
    defer {
        var s = e.snaps.get(7).?;
        snaps.free(&e, &s);
    }
    try expectError(error.StateKept, snaps.blankAs(&e, 7, at));
    try expectError(error.UnsealedState, snaps.restore(&e, 7));
    try expectError(error.DiskWords, snaps.seal(&e, 7, at + @import("cuda_state.zig").window_rows + 1, .{ 0, 0 }, 0, 0)); // a head past its verify window
    try expectError(error.DiskWords, snaps.seal(&e, 7, at, .{ 0, 0 }, @as(u64, 1) << @intCast(e.cur.st.cur.len), 0)); // a copy bit no layer has
    try expectError(error.DiskWords, snaps.seal(&e, 7, at - 1, .{ at + 1, 2044 }, 0, 0)); // non-compact main base
    try expectError(error.DiskWords, snaps.seal(&e, 7, at - 1, .{ 2048, at }, 0, 0)); // non-compact head base
    try expectError(error.DiskWords, snaps.seal(&e, 7, at - 1, .{ 0, 0 }, 0, 0)); // legacy uncompacted bases refused
    try snaps.seal(&e, 7, at - 1, .{ 2048, 2044 }, 0b01, 0x1235);
    const s = e.snaps.get(7).?;
    const sh = try image.Shape.of(&e.cur.st, &e.c, capacity, true);
    try expectEqual(image.leaseBytes(sh, at, at - 1), @as(u64, s.len));
    try expectEqual(@as(usize, at - 1), s.mtp_len);
    try expectEqual([2]usize{ 2048, 2044 }, s.bases);
    try expectEqual(@as(u64, 0x1235), s.below);
    try std.testing.expectEqualSlices(u1, &.{ 1, 0 }, s.cur);
    try expectError(error.StateKept, snaps.seal(&e, 7, at, .{ 2048, 2048 }, 0, 0));
    const far: u32 = capacity - 1024; // a state past the rings' rows
    try snaps.blankAs(&e, 8, far);
    defer {
        var held = e.snaps.get(8).?;
        snaps.free(&e, &held);
    }
    try expectError(error.DiskWords, snaps.seal(&e, 8, far, .{ far - 4, far }, 0, 0)); // main base behind compact pool
    try expectError(error.DiskWords, snaps.seal(&e, 8, far, .{ far, far - 4 }, 0, 0)); // head base behind compact pool
    try snaps.seal(&e, 8, far, .{ far, far }, 0, 0);
    try snaps.blankAs(&e, 9, far);
    defer {
        var held = e.snaps.get(9).?;
        snaps.free(&e, &held);
    }
    try snaps.seal(&e, 9, 0, .{ far, 0 }, 0, 0); // no head rows yet (as without drafts): compact main base, 0 head base
}

test "GLM disk image: the words record the world, the layout, the owner and the cut digest, and a read refuses another by name" {
    const at: u32 = 4096;
    const w: image.Words = .{ .at = at, .mtp_len = 7, .base = 1, .mtp_base = 2, .cur = 0b1, .world = 3, .below = 0x9876_5431 };
    const x = w.encode();
    try expectEqual(@as(u64, 80), image.Words.bytes);
    try expectEqual(@as(usize, image.Words.bytes), @sizeOf(@TypeOf(x)));
    // an unsplit state: every rank holds every row, so no rank owns it; word 9 holds the cut digest
    try std.testing.expectEqualSlices(u64, &.{ 3, 0, image.Words.no_owner, 0x9876_5431 }, x[6..]);
    try expectEqual(w, try image.Words.decode(x, at, 3, .unsplit));
    try expectError(error.DiskWorld, image.Words.decode(x, at, 2, .unsplit)); // written by three ranks, read by two
    try expectError(error.DiskWorld, image.Words.decode(x, at, 4, .unsplit));
    const split: image.Words.Layout = @fromBackingInt(@intCast(1));
    try expectError(error.DiskLayout, image.Words.decode(x, at, 3, split)); // this server splits, the image does not
    var y = x;
    y[7] = 1; // an image of a split layout read unsplit
    try expectError(error.DiskLayout, image.Words.decode(y, at, 3, .unsplit));
    var z = y;
    z[8] = 2;
    const owned = try image.Words.decode(z, at, 3, split);
    try expectEqual(@as(u64, 2), owned.owner);
    try expectEqual(@as(u64, 0x9876_5431), owned.below);
    try expectError(error.DiskLayout, image.Words.decode(y, at, 3, split)); // a split image names an owner rank
    z[8] = 3;
    try expectError(error.DiskLayout, image.Words.decode(z, at, 3, split));
    y = x;
    y[8] = 0; // an unsplit image that names an owner
    try expectError(error.DiskLayout, image.Words.decode(y, at, 3, .unsplit));
    for ([_]u64{ 1, 2, 4 }) |bad_fmt| {
        y = x;
        y[0] = bad_fmt; // the format comes first: a format this server does not read is DiskWords, whatever its layout
        try expectError(error.DiskWords, image.Words.decode(y, at, 2, .unsplit));
    }
}

/// A state's store image at `at` for two ranks, rank 1's prefix a copy of rank 0's: what the load's probe gathers.
fn storeImage(a: std.mem.Allocator, d: *const cuda.Driver, pool: *pages.Pool, st: *const State, c: *const @import("config.zig").Config, sh: image.Shape, at: u32, mtp: u64) ![]u8 {
    const plan = try Plan.init(st, c, at, mtp, 0);
    var kept = try pool.take(plan.len);
    defer pool.give(&kept);
    try pool.move(.{ .d = d, .handle = null }, &kept, &plan, true);
    var segs: std.ArrayList(image.Seg) = .empty;
    defer segs.deinit(a);
    try image.segments(sh, at, mtp, &segs, a);
    const own = image.imageBytes(sh, at);
    const out = try a.alloc(u8, @intCast(own + sh.prefix));
    errdefer a.free(out);
    @memset(out[0..image.Words.bytes], 0); // the words are not the probe's question
    const copy: image.Copy = .{ .d = d, .pool = pool, .lease = &kept, .segs = segs.items, .words = undefined };
    try copy.run(image.Words.bytes, out[image.Words.bytes..@intCast(own)], true);
    @memcpy(out[@intCast(own)..], out[image.Words.bytes..][0..@intCast(sh.prefix)]);
    return out;
}

test "GLM disk image: the probe's hash leaves out what a prompt pass does not write, whatever the slot ran before" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    const c = &m.w.config;
    var st = try State.initFormat(a, &d, &m.w, capacity, false);
    defer st.deinit();
    for (H.bytes(st.arena.buf.ptr, st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    var pool = try pages.Pool.init(a, &d, 64 << 20, false);
    defer pool.deinit();
    const at: u32 = 2048;
    const mtp: u64 = at - 1; // the head a row behind: its last pool unfinished
    const sh = try image.Shape.of(&st, c, capacity, true);
    const prefixes = [_]u64{ sh.prefix, sh.prefix };
    var loose: std.ArrayList(image.Span) = .empty;
    defer loose.deinit(a);
    try image.unwritten(sh, &prefixes, &.{ sh.window, sh.window }, at, mtp, &loose, a);
    try expectError(error.SnapshotShape, image.unwritten(sh, &prefixes, &.{ sh.window + 1, sh.window }, at, mtp, &loose, a));
    const before = try storeImage(a, &d, &pool, &st, c, sh, at, mtp);
    defer a.free(before);
    // what load's timed windows leave in the slot: a window's rows, keys past `at`'s whole pools, the first-draft row
    const row = c.i_dim * 2;
    const pool_rows = @import("cuda_sparse.zig").pool;
    @memset(H.bytes(st.proj, st.caches[0].lc - st.proj), 0xa5);
    for (st.caches) |x| @memset(H.bytes(x.pk + at / pool_rows * row, 2 * row), 0xa5);
    @memset(H.bytes(st.mtp_caches.pk + mtp / pool_rows * row, 2 * row), 0xa5);
    @memset(H.bytes(st.prompt_hidden, c.hidden * 2), 0xa5);
    const after = try storeImage(a, &d, &pool, &st, c, sh, at, mtp);
    defer a.free(after);
    try expect(!std.mem.eql(u8, before, after)); // the image carries them: hashed whole, two loads named two stores
    image.clear(loose.items, 0, before);
    image.clear(loose.items, 0, after);
    try std.testing.expectEqualSlices(u8, before, after);
    // what the prompt writes still names the store: a KDA state, a whole pool's keys
    for ([_]u64{ st.conv, st.caches[1].pk }) |p| {
        H.bytes(p, 1)[0] ^= 1;
        defer H.bytes(p, 1)[0] ^= 1;
        const changed = try storeImage(a, &d, &pool, &st, c, sh, at, mtp);
        defer a.free(changed);
        image.clear(loose.items, 0, changed);
        try expect(!std.mem.eql(u8, before, changed));
    }
}

fn pagedRow(st: *const State, x: @import("cuda_dsa_block.zig").Caches, base: u64, r: usize, width: usize, per: usize) u64 {
    return base + @as(u64, st.pages[r / per]) * x.ps + (r % per) * width;
}

test "GLM disk image: paged FP8 and BF16 round-trip across disjoint shuffled pages with and without MTP head" {
    const state = @import("cuda_state.zig");
    const snaps = @import("cuda_snapshots.zig");
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    const c = &m.w.config;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    const at: u32 = 2048;
    const table_len = (capacity + state.page_rows - 1) / state.page_rows;
    const ids_a = [_]u32{ 11, 2, 15, 6, 0, 9, 4, 13, 7, 1, 14, 3 };
    const ids_b = [_]u32{ 5, 18, 8, 21, 10, 19, 12, 23, 16, 20, 17, 22 };
    for ([_]bool{ false, true }) |kv8| for ([_]bool{ false, true }) |head| {
        const page = state.pageBytesOf(&m.w, kv8, head);
        var kv = try cuda.DeviceBuffer.alloc(&d, 24 * page);
        defer kv.free();
        const layout: state.Paged = .{ .kv = kv.ptr, .pages = table_len, .page_bytes = page };
        var sa = try State.initPagedFormat(a, &d, &m.w, capacity, layout, kv8, head);
        defer sa.deinit();
        var sb = try State.initPagedFormat(a, &d, &m.w, capacity, layout, kv8, head);
        defer sb.deinit();
        sa.pages = &ids_a;
        sa.capacity = capacity;
        sb.pages = &ids_b;
        sb.capacity = capacity;
        for (H.bytes(sa.arena.buf.ptr, sa.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
        for (ids_a) |pid| for (H.bytes(kv.ptr + pid * page, page), 0..) |*b, i| {
            b.* = @truncate(i *% 17 +% pid +% @as(usize, @intFromBool(kv8)));
        };
        @memset(H.bytes(sa.table, table_len * 4), 0x77);
        @memset(H.bytes(sb.table, table_len * 4), 0x88);
        const sh = try image.Shape.of(&sa, c, capacity, head);
        try expectEqual(kv8, sh.scales);
        try expectEqual(head, sh.head);
        const mtp: u64 = if (head) at - 1 else 0;
        try sa.restoreHost(stream, at, @intCast(mtp), &.{ 0, 1 }, .{ 0, 0 });
        const plan_a = try Plan.init(&sa, c, at, if (head) mtp else null, 0);
        try expectEqual(@as(u64, plan_a.len), image.leaseBytes(sh, at, mtp));
        var pool = try pages.Pool.init(a, &d, 64 << 20, false);
        defer pool.deinit();
        var kept = try pool.take(plan_a.len);
        defer pool.give(&kept);
        try pool.move(stream, &kept, &plan_a, true);
        var segs: std.ArrayList(image.Seg) = .empty;
        defer segs.deinit(a);
        try image.segments(sh, at, mtp, &segs, a);
        const last = segs.items[segs.items.len - 1];
        const img = try a.alloc(u8, @intCast(last.img + last.len));
        defer a.free(img);
        var words = (image.Words{ .at = at, .mtp_len = mtp, .base = at / 4 * 4, .mtp_base = mtp / 4 * 4, .cur = 0b10, .world = 2 }).encode();
        const out: image.Copy = .{ .d = &d, .pool = &pool, .lease = &kept, .segs = segs.items, .words = &words };
        const cuts = [_]u64{ 0, 999, plan_a.len / 2, img.len };
        for (cuts[0..3], cuts[1..]) |lo, hi| try out.run(lo, img[@intCast(lo)..@intCast(hi)], true);
        // Restore via blankAs -> Copy in -> seal -> restore into sb on disjoint physical pages.
        @memset(H.bytes(sb.arena.buf.ptr, sb.arena.buf.len), 0xE9);
        @memset(H.bytes(sb.table, table_len * 4), 0x88);
        for (ids_b) |pid| @memset(H.bytes(kv.ptr + pid * page, page), 0xE9);
        const saved_a = try a.dupe(u8, H.bytes(kv.ptr, kv.len));
        defer a.free(saved_a);
        var e: Fake = .{ .gpa = a, .d = &d, .stream = stream, .c = c.*, .cur = .{ .st = sb }, .mtp = head };
        e.snap_pages = try pages.Pool.init(a, &d, 64 << 20, false);
        defer e.snap_pages.?.deinit();
        try e.snaps.ensureTotalCapacity(a, 4);
        defer e.snaps.deinit(a);
        try snaps.blankAs(&e, 1, at);
        defer {
            var s = e.snaps.get(1).?;
            snaps.free(&e, &s);
        }
        var back: [image.Words.count]u64 = undefined;
        const in: image.Copy = .{ .d = &d, .pool = &e.snap_pages.?, .lease = &e.snaps.getPtr(1).?.lease, .segs = segs.items, .words = &back };
        try in.run(0, img, false);
        const w = try image.Words.decode(back, at, 2, .unsplit);
        try snaps.seal(&e, 1, w.mtp_len, .{ w.base, w.mtp_base }, w.cur, w.below);
        try snaps.restore(&e, 1);
        try std.testing.expectEqualSlices(u8, H.bytes(sa.arena.buf.ptr, @intCast(sh.prefix)), H.bytes(e.cur.st.arena.buf.ptr, @intCast(sh.prefix)));
        try std.testing.expectEqualSlices(u8, H.bytes(sa.mtp_pos_dev, @intCast(sh.tail)), H.bytes(e.cur.st.mtp_pos_dev, @intCast(sh.tail)));
        const lat_w = c.kv_lora * @as(usize, if (kv8) 1 else 2);
        for (0..sa.caches.len + @as(usize, @intFromBool(head))) |j| {
            const rows: usize = if (j < sa.caches.len) at else @intCast(mtp);
            const x = if (j < sa.caches.len) sa.caches[j] else sa.mtp_caches;
            const y = if (j < e.cur.st.caches.len) e.cur.st.caches[j] else e.cur.st.mtp_caches;
            for (0..rows) |r| {
                try std.testing.expectEqualSlices(u8, H.bytes(pagedRow(&sa, x, x.lc, r, lat_w, 512), lat_w), H.bytes(pagedRow(&e.cur.st, y, y.lc, r, lat_w, 512), lat_w));
                if (kv8) try std.testing.expectEqualSlices(u8, H.bytes(pagedRow(&sa, x, x.ls, r, 4, 512), 4), H.bytes(pagedRow(&e.cur.st, y, y.ls, r, 4, 512), 4));
            }
            const tail_rows = rows % sa.pool;
            const src_off = (rows / sa.pool * sa.pool) * sa.ring_row;
            for (0..2) |k| try std.testing.expectEqualSlices(u8, H.bytes(sa.rings[2 * j + k] + src_off, tail_rows * sa.ring_row), H.bytes(e.cur.st.rings[2 * j + k], tail_rows * sa.ring_row));
            for (0..@min(rows / 4 + 2, x.pk_rows)) |p| try std.testing.expectEqualSlices(u8, H.bytes(pagedRow(&sa, x, x.pk, p, c.i_dim * 2, 128), c.i_dim * 2), H.bytes(pagedRow(&e.cur.st, y, y.pk, p, c.i_dim * 2, 128), c.i_dim * 2));
        }
        for (ids_a) |pid| try std.testing.expectEqualSlices(u8, saved_a[pid * page ..][0..page], H.bytes(kv.ptr + pid * page, page));
        for (H.bytes(sa.table, table_len * 4)) |b| try expectEqual(@as(u8, 0x77), b);
        for (H.bytes(e.cur.st.table, table_len * 4)) |b| try expectEqual(@as(u8, 0x88), b);
    };
}

test "GLM disk image: off-grid positions (at % 4 != 0) match Plan sizes, validate rows_image, and zero partial pools" {
    const rows_img = @import("engine_api").prompt_cache.rows.image;
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    const c = &m.w.config;
    for ([_]bool{ false, true }) |kv8| {
        var st = try State.initFormat(a, &d, &m.w, capacity, kv8);
        defer st.deinit();
        const sh = try image.Shape.of(&st, c, capacity, true);
        for ([_]u32{ 1, 3, 255, 1027 }) |at| {
            const mtp: u64 = at - 1;
            const plan = try Plan.init(&st, c, at, mtp, 0);
            try expectEqual(@as(u64, plan.len), image.leaseBytes(sh, at, mtp));
            var list: std.ArrayList(image.Part) = .empty;
            defer list.deinit(a);
            try image.parts(sh, at, &list, a);
            var rparts: std.ArrayList(rows_img.Part) = .empty;
            defer rparts.deinit(a);
            for (list.items) |p| try rparts.append(a, .{ .bytes = p.bytes, .row = p.row, .per = p.per });
            try expect(rows_img.valid(rparts.items, at, 256));
            try expectEqual(image.imageBytes(sh, at), rows_img.imageBytes(rparts.items));
            var loose: std.ArrayList(image.Span) = .empty;
            defer loose.deinit(a);
            try image.unwritten(sh, &.{sh.prefix}, &.{sh.window}, at, mtp, &loose, a);
            // Each DSA layer's partial/spare pools ([at / 4 * pooled_row, c[4])) are covered as unwritten.
            var pooled_spans: usize = 0;
            for (loose.items) |sp| if (sp.len == 2 * sh.pooled_row) {
                pooled_spans += 1;
            };
            try expectEqual(@as(usize, sh.layers + 1), pooled_spans);
        }
    }
}

test "GLM disk image: live-half Words and Shape shrink prefix/window by one KDA half and reject cross-mode decode" {
    var m: Model = undefined;
    try m.init();
    var d = H.driver();
    const a = std.testing.allocator;
    var st = try State.initFormat(a, &d, &m.w, capacity, true);
    defer st.deinit();
    const half_len: u64 = st.kda_layers * st.rec_layer;
    try expect(half_len > 0);
    const full = try image.Shape.ofMode(&st, &m.w.config, capacity, true, false);
    const live = try image.Shape.ofMode(&st, &m.w.config, capacity, true, true);
    try expect(!full.live_half and live.live_half);
    try expectEqual(full.prefix - half_len, live.prefix);
    try expectEqual(full.window - half_len, live.window);
    try expectEqual(full.prefix - full.window, live.prefix - live.window);
    for ([_]u1{ 0, 1 }) |h| {
        const plan = try Plan.withHalf(&st, &m.w.config, 2048, 2047, 0, h);
        try expectEqual(@as(u64, plan.len), image.leaseBytes(live, 2048, 2047));
        const w: image.Words = .{ .at = 2048, .mtp_len = 2047, .base = 0, .mtp_base = 0, .cur = if (h == 1) 0b11 else 0, .world = 2, .half = h };
        const enc = w.encode();
        try expectEqual(w, try image.Words.decodeMode(enc, 2048, 2, .unsplit, true));
        try expectError(error.DiskLayout, image.Words.decodeMode(enc, 2048, 2, .unsplit, false));
    }
    const w_full: image.Words = .{ .at = 2048, .mtp_len = 2047, .base = 0, .mtp_base = 0, .cur = 0b10, .world = 2 };
    const enc_full = w_full.encode();
    try expectEqual(w_full, try image.Words.decodeMode(enc_full, 2048, 2, .unsplit, false));
    try expectError(error.DiskLayout, image.Words.decodeMode(enc_full, 2048, 2, .unsplit, true));
    var bad = enc_full;
    bad[7] |= @as(u64, 1) << 9; // stray half bit without live_half_flag
    try expectError(error.DiskLayout, image.Words.decodeMode(bad, 2048, 2, .unsplit, false));
    bad[7] = @as(u64, 1) << 12; // unknown layout flag bit
    try expectError(error.DiskLayout, image.Words.decodeMode(bad, 2048, 2, .unsplit, true));
}
