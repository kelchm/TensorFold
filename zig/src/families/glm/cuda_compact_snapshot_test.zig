//! Compact GLM snapshots: verify-window scratch trim ([st.proj, first)), live ring tails (at % pool), MTP head slot.
const std = @import("std");
const cuda = @import("cuda");
const image = @import("cuda_disk_image.zig");
const layout = @import("cuda_snapshot_layout.zig");
const snaps = @import("cuda_snapshots.zig");
const pages = @import("cuda_snapshot_pages.zig");
const state = @import("cuda_state.zig");
const fixture = @import("cuda_disk_image_test.zig");
const H = fixture.H;
const State = state.State;
const Plan = layout.Plan;
const t = std.testing;

const FakeEngine = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    c: @import("config.zig").Config,
    cur: struct { st: State, in_head: usize = 0 },
    capacity: usize = fixture.capacity,
    mtp: bool = true,
    snaps: std.AutoHashMapUnmanaged(u64, @import("cuda_engine_types.zig").Snap) = .empty,
    snap_pages: ?pages.Pool = null,
    share_pages: bool = false,
    prompt_profs: [1]?*anyopaque = .{null},
    share: struct { rank: usize = 0 } = .{},
    drafter: ?*@import("dflash.zig").Drafter = null,
    slot: u32 = 0,
    io: std.Io = undefined,
};

fn initFake(a: std.mem.Allocator, d: *const cuda.Driver, m: *fixture.Model, kv8: bool, mtp: bool) !FakeEngine {
    var e: FakeEngine = .{
        .gpa = a,
        .d = d,
        .stream = .{ .d = d, .handle = null },
        .c = m.w.config,
        .cur = .{ .st = try State.initFormat(a, d, &m.w, fixture.capacity, kv8) },
        .mtp = mtp,
    };
    errdefer e.cur.st.deinit();
    e.snap_pages = try pages.Pool.init(a, d, 128 << 20, false);
    errdefer e.snap_pages.?.deinit();
    try e.snaps.ensureTotalCapacity(a, 16);
    return e;
}

fn deinitFake(e: *FakeEngine) void {
    var it = e.snaps.valueIterator();
    while (it.next()) |s| snaps.free(e, s);
    e.snaps.deinit(e.gpa);
    if (e.snap_pages) |*p| p.deinit();
    e.cur.st.deinit();
}

test "compact snapshots: rebased save, restore, and disk round-trip across all at % 4 exclude scratch and stale rings" {
    var m: fixture.Model = undefined;
    try m.init();
    var d = H.driver();
    const a = t.allocator;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    var src = try initFake(a, &d, &m, true, true);
    defer deinitFake(&src);
    var dst = try initFake(a, &d, &m, true, true);
    defer deinitFake(&dst);

    const st = &src.cur.st;
    const scratch_len: usize = @intCast(st.caches[0].lc - st.proj);
    try t.expect(scratch_len > 0);
    const sh = try image.Shape.of(st, &src.c, fixture.capacity, true);
    try t.expectEqual(@as(u64, @intCast(st.proj - st.arena.buf.ptr)), sh.prefix);
    try t.expectEqual(sh.prefix, sh.window);
    try t.expectEqual(@as(u32, 4), sh.pool);

    // Validate save bounds: nb < base and at - base > ring_rows fail with error.SnapshotShape.
    try st.restoreHost(stream, 4100, 4100, &.{ 0, 1 }, .{ 4096, 4096 });
    try t.expectError(error.SnapshotShape, Plan.init(st, &src.c, 4095, 4100, 0));
    try st.restoreHost(stream, 4096, 4096, &.{ 0, 1 }, .{ 0, 0 });
    try t.expectError(error.SnapshotShape, Plan.init(st, &src.c, 4097, 4096, 0));

    // Rebased state (base=2048, mtp_base=2044) across every at % 4 (0, 1, 2, 3).
    const src_base: usize = 2048;
    const src_mtp_base: usize = 2044;
    for ([_]u32{ 5120, 5121, 5122, 5123 }, 1..) |at, id_idx| {
        const id: u64 = @intCast(id_idx);
        const mtp: u32 = at - 1;
        const nb: usize = at / 4 * 4;
        const mtp_nb: usize = mtp / 4 * 4;
        const tail: usize = at - nb;
        const mtp_tail: usize = mtp - mtp_nb;

        for (H.bytes(st.arena.buf.ptr, st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 37 +% @as(usize, @intCast(at)));
        @memset(H.bytes(st.proj, scratch_len), 0xA5); // verify-window scratch canary
        for (0..st.caches.len + 1) |j| {
            const lb = if (j < st.caches.len) src_base else src_mtp_base;
            const cur_nb = if (j < st.caches.len) nb else mtp_nb;
            const cur_tail = if (j < st.caches.len) tail else mtp_tail;
            for (0..2) |k| {
                const base_ptr = st.rings[2 * j + k];
                @memset(H.bytes(base_ptr, (cur_nb - lb) * st.ring_row), 0x5A); // stale ring rows canary
                const live = H.bytes(base_ptr + (cur_nb - lb) * st.ring_row, cur_tail * st.ring_row);
                for (live, 0..) |*b, i| b.* = @truncate(0xC0 +% j * 13 +% k * 7 +% i);
            }
        }
        try st.restoreHost(stream, at, mtp, &.{ 1, 0 }, .{ src_base, src_mtp_base });
        try snaps.keepAs(&src, id);
        const kept = src.snaps.get(id).?;
        try t.expectEqual([2]usize{ nb, mtp_nb }, kept.bases);
        try t.expectEqual(image.leaseBytes(sh, at, mtp), @as(u64, kept.len));

        // Disk round-trip: Copy out -> blankAs -> Copy in -> Words.decode -> seal -> restore into sentinel dst.
        var segs: std.ArrayList(image.Seg) = .empty;
        defer segs.deinit(a);
        try image.segments(sh, at, mtp, &segs, a);
        const raw = try a.alloc(u8, @intCast(image.imageBytes(sh, at)));
        defer a.free(raw);
        var enc = (image.Words{ .at = at, .mtp_len = mtp, .base = nb, .mtp_base = mtp_nb, .cur = 0b01, .world = 2 }).encode();
        const out_cp: image.Copy = .{ .d = &d, .pool = &src.snap_pages.?, .lease = &kept.lease, .segs = segs.items, .words = &enc };
        try out_cp.run(0, raw, true);

        @memset(H.bytes(dst.cur.st.arena.buf.ptr, dst.cur.st.arena.buf.len), 0xCC);
        @memset(H.bytes(dst.cur.st.proj, scratch_len), 0xDD);
        try snaps.blankAs(&dst, id, at);
        var back: [image.Words.count]u64 = undefined;
        const in_cp: image.Copy = .{ .d = &d, .pool = &dst.snap_pages.?, .lease = &dst.snaps.getPtr(id).?.lease, .segs = segs.items, .words = &back };
        try in_cp.run(0, raw, false);
        const w = try image.Words.decode(back, at, 2, .unsplit);
        try t.expectEqual(@as(u64, nb), w.base);
        try t.expectEqual(@as(u64, mtp_nb), w.mtp_base);
        try snaps.seal(&dst, id, w.mtp_len, .{ w.base, w.mtp_base }, w.cur, w.below);
        try snaps.restore(&dst, id);

        try t.expectEqual(nb, dst.cur.st.base);
        try t.expectEqual(mtp_nb, dst.cur.st.mtp_base);
        try t.expectEqualSlices(u8, H.bytes(st.arena.buf.ptr, @intCast(sh.prefix)), H.bytes(dst.cur.st.arena.buf.ptr, @intCast(sh.prefix)));
        for (H.bytes(dst.cur.st.proj, scratch_len)) |b| try t.expectEqual(@as(u8, 0xDD), b); // scratch untouched
        for (0..st.caches.len + 1) |j| {
            const lb = if (j < st.caches.len) src_base else src_mtp_base;
            const cur_nb = if (j < st.caches.len) nb else mtp_nb;
            const cur_tail = if (j < st.caches.len) tail else mtp_tail;
            const live_bytes = cur_tail * st.ring_row;
            for (0..2) |k| {
                const want = H.bytes(st.rings[2 * j + k] + (cur_nb - lb) * st.ring_row, live_bytes);
                const got = H.bytes(dst.cur.st.rings[2 * j + k], live_bytes);
                try t.expectEqualSlices(u8, want, got);
                const untouched = H.bytes(dst.cur.st.rings[2 * j + k] + live_bytes, (st.ring_rows - cur_tail) * st.ring_row);
                for (untouched) |b| try t.expectEqual(@as(u8, 0xCC), b); // stale ring slots untouched
            }
        }
    }
}

test "compact snapshots: MTP head slot reserves pool-1 ring rows when headRows % 4 == 0 and mtp_len % 4 == 3" {
    var m: fixture.Model = undefined;
    try m.init();
    var d = H.driver();
    const a = t.allocator;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    var src = try initFake(a, &d, &m, true, true);
    defer deinitFake(&src);
    var dst = try initFake(a, &d, &m, true, true);
    defer deinitFake(&dst);
    const sh = try image.Shape.of(&src.cur.st, &src.c, fixture.capacity, true);

    // at=2048 (headRows=2080, mtp=2079) and at=capacity=6144 (headRows=6144, mtp=6143: lease(6143) > lease(6144)).
    for ([_][2]u32{ .{ 2048, 2079 }, .{ fixture.capacity, fixture.capacity - 1 } }, 1..) |pair, idx| {
        const at = pair[0];
        const mtp = pair[1];
        const id: u64 = @intCast(idx);
        try t.expectEqual(@as(u32, 0), sh.headRows(at) % 4);
        try t.expectEqual(@as(u32, 3), mtp % 4);
        if (at == fixture.capacity) try t.expect(image.leaseBytes(sh, at, mtp) > image.leaseBytes(sh, at, sh.headRows(at)));

        const base = (at -| 1024) / 4 * 4;
        const mtp_base = (mtp -| 1024) / 4 * 4;
        for (H.bytes(src.cur.st.arena.buf.ptr, src.cur.st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 19 +% idx);
        try src.cur.st.restoreHost(stream, at, mtp, &.{ 0, 1 }, .{ base, mtp_base });
        try snaps.keepAs(&src, id);

        var segs: std.ArrayList(image.Seg) = .empty;
        defer segs.deinit(a);
        try image.segments(sh, at, mtp, &segs, a); // must not underflow when full=3*256 and held=3*256
        const last = segs.items[segs.items.len - 1];
        try t.expectEqual(image.imageBytes(sh, at), last.img + last.len);

        const raw = try a.alloc(u8, @intCast(image.imageBytes(sh, at)));
        defer a.free(raw);
        var enc = (image.Words{ .at = at, .mtp_len = mtp, .base = at / 4 * 4, .mtp_base = mtp / 4 * 4, .cur = 0b10, .world = 2 }).encode();
        const out_cp: image.Copy = .{ .d = &d, .pool = &src.snap_pages.?, .lease = &src.snaps.get(id).?.lease, .segs = segs.items, .words = &enc };
        try out_cp.run(0, raw, true);

        // blankAs reserves worst-case MTP ring tail so seal succeeds even at at=capacity with mtp=capacity-1.
        try snaps.blankAs(&dst, id, at);
        try t.expect(snaps.targetBytes(&dst, at) >= pages.rounded(@intCast(image.leaseBytes(sh, at, mtp))) catch unreachable);
        var back: [image.Words.count]u64 = undefined;
        const in_cp: image.Copy = .{ .d = &d, .pool = &dst.snap_pages.?, .lease = &dst.snaps.getPtr(id).?.lease, .segs = segs.items, .words = &back };
        try in_cp.run(0, raw, false);
        const w = try image.Words.decode(back, at, 2, .unsplit);
        try snaps.seal(&dst, id, w.mtp_len, .{ w.base, w.mtp_base }, w.cur, w.below);
        try snaps.restore(&dst, id);

        const mj = src.cur.st.caches.len;
        const mtp_nb = mtp / 4 * 4;
        for (0..2) |k| {
            const want = H.bytes(src.cur.st.rings[2 * mj + k] + (mtp_nb - mtp_base) * src.cur.st.ring_row, 3 * src.cur.st.ring_row);
            const got = H.bytes(dst.cur.st.rings[2 * mj + k], 3 * dst.cur.st.ring_row);
            try t.expectEqualSlices(u8, want, got);
        }
    }
}

test "compact snapshots: Words format 2 and non-compact bases fail with DiskWords; live-half composes cleanly" {
    var m: fixture.Model = undefined;
    try m.init();
    var d = H.driver();
    const a = t.allocator;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };

    // Legacy format=2 rejected with DiskWords.
    const w3: image.Words = .{ .at = 2051, .mtp_len = 2050, .base = 2048, .mtp_base = 2048, .cur = 0b11, .world = 2, .half = 1 };
    var enc = w3.encode();
    try t.expectEqual(@as(u64, 3), enc[0]);
    try t.expectEqual(w3, try image.Words.decodeMode(enc, 2051, 2, .unsplit, true));
    enc[0] = 2;
    try t.expectError(error.DiskWords, image.Words.decodeMode(enc, 2051, 2, .unsplit, true));

    // Non-compact bases rejected by seal with DiskWords.
    var e = try initFake(a, &d, &m, true, true);
    defer deinitFake(&e);
    try snaps.blankAs(&e, 1, 2051);
    try t.expectError(error.DiskWords, snaps.seal(&e, 1, 2050, .{ 2044, 2048 }, 0, 0));
    try t.expectError(error.DiskWords, snaps.seal(&e, 1, 2050, .{ 2048, 2044 }, 0, 0));
    try snaps.seal(&e, 1, 2050, .{ 2048, 2048 }, 0, 0);

    // live_half=true shrinks prefix by BOTH [st.proj, first) scratch and one KDA half, round-tripping at=2051.
    var st = try State.initFormat(a, &d, &m.w, fixture.capacity, true);
    defer st.deinit();
    var dst = try State.initFormat(a, &d, &m.w, fixture.capacity, true);
    defer dst.deinit();
    const half_len: u64 = st.kda_layers * st.rec_layer;
    const scratch_len: u64 = st.caches[0].lc - st.proj;
    try t.expect(half_len > 0 and scratch_len > 0);
    const sh_full = try image.Shape.ofMode(&st, &m.w.config, fixture.capacity, false, false);
    const sh_live = try image.Shape.ofMode(&st, &m.w.config, fixture.capacity, false, true);
    try t.expectEqual(@as(u64, st.proj - st.arena.buf.ptr), sh_full.prefix);
    try t.expectEqual(sh_full.prefix - half_len, sh_live.prefix);
    try t.expectEqual(sh_live.prefix, sh_live.window);
    try t.expectEqual((st.caches[0].lc - st.arena.buf.ptr) - scratch_len - half_len, sh_live.prefix);

    var pool = try pages.Pool.init(a, &d, 64 << 20, false);
    defer pool.deinit();
    const at: u32 = 2051; // tail = 3
    for ([_]u1{ 0, 1 }) |h| {
        const opp: u1 = 1 - h;
        for (H.bytes(st.arena.buf.ptr, st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 23 +% @as(usize, h) * 17);
        @memset(H.bytes(st.rec + @as(u64, opp) * half_len, @intCast(half_len)), 0xDE);
        @memset(H.bytes(st.proj, @intCast(scratch_len)), 0xA5);
        try st.restoreHost(stream, at, 0, &.{ h, h }, .{ 1024, 0 });
        const save_plan = try Plan.withHalf(&st, &m.w.config, at, null, 0, h);
        try t.expectEqual(image.leaseBytes(sh_live, at, 0), @as(u64, save_plan.len));
        var lease = try pool.take(save_plan.len);
        defer pool.give(&lease);
        try pool.move(stream, &lease, &save_plan, true);

        @memset(H.bytes(dst.arena.buf.ptr, dst.arena.buf.len), 0xCC);
        @memset(H.bytes(dst.rec + @as(u64, opp) * half_len, @intCast(half_len)), 0x77);
        @memset(H.bytes(dst.proj, @intCast(scratch_len)), 0xDD);
        const rest_plan = try Plan.withHalfFor(&dst, &m.w.config, at, null, 0, h);
        try t.expectEqual(save_plan.len, rest_plan.len);
        try pool.move(stream, &lease, &rest_plan, false);

        try t.expectEqualSlices(u8, H.bytes(st.rec + @as(u64, h) * half_len, @intCast(half_len)), H.bytes(dst.rec + @as(u64, h) * half_len, @intCast(half_len)));
        for (H.bytes(dst.rec + @as(u64, opp) * half_len, @intCast(half_len))) |b| try t.expectEqual(@as(u8, 0x77), b);
        for (H.bytes(dst.proj, @intCast(scratch_len))) |b| try t.expectEqual(@as(u8, 0xDD), b);
        for (0..st.caches.len) |j| for (0..2) |k| {
            const want = H.bytes(st.rings[2 * j + k] + (2048 - 1024) * st.ring_row, 3 * st.ring_row);
            try t.expectEqualSlices(u8, want, H.bytes(dst.rings[2 * j + k], 3 * st.ring_row));
        };
    }
}
