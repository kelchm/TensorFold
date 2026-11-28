//! Two-rank live-half (TF_GLM_KV_LIVE_HALF=1) collective agreement tests for GLM disk images.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const glm = @import("glm_cuda");
const sys = @import("sys");
const glm_disk = @import("cuda_glm_disk.zig");
const lh = @import("cuda_glm_disk_live_half_test.zig");
const rows = api.prompt_cache.rows;
const img = glm.disk_image;
const ranks = glm.disk_ranks;
const Engine = glm.engine.Engine;
const Kept = glm.engine.Kept;
const Seq = @typeInfo(@FieldType(Engine, "cur")).pointer.child;
const t = std.testing;

const FakeNccl = struct {
    const Op = enum { none, bcast, allgather };
    const Slot = struct { op: Op = .none, send: u64 = 0, recv: u64 = 0, count: usize = 0, root: c_int = 0 };
    const RankComm = struct { bus: *FakeNccl, rank: usize };

    mu: std.atomic.Mutex = .unlocked,
    slots: [2]Slot = @splat(.{}),
    arrived: usize = 0,
    gen: usize = 0,
    last_err: cuda.nccl.Result = 0,

    fn lock(self: *FakeNccl) void {
        while (!self.mu.tryLock()) std.Thread.yield() catch {};
    }

    fn rendezvous(self: *FakeNccl, rank: usize, s: Slot) cuda.nccl.Result {
        self.lock();
        const my_gen = self.gen;
        self.slots[rank] = s;
        self.arrived += 1;
        if (self.arrived == 2) {
            const a = self.slots[0];
            const b = self.slots[1];
            var res: cuda.nccl.Result = 0;
            if (a.op != b.op or a.count != b.count) {
                res = 1;
            } else switch (a.op) {
                .bcast => if (a.root != b.root or a.root < 0 or a.root > 1) {
                    res = 1;
                } else {
                    const src = self.slots[@intCast(a.root)].send;
                    for (self.slots) |dst| if (dst.recv != src) @memcpy(lh.Host.bytes(dst.recv, a.count), lh.Host.bytes(src, a.count));
                },
                .allgather => {
                    for (0..2) |r| {
                        const src = self.slots[r].send;
                        for (self.slots) |dst| {
                            const out = dst.recv + r * a.count;
                            if (out != src) @memcpy(lh.Host.bytes(out, a.count), lh.Host.bytes(src, a.count));
                        }
                    }
                },
                .none => res = 1,
            }
            self.arrived = 0;
            self.last_err = res;
            self.gen += 1;
            self.mu.unlock();
            return res;
        }
        self.mu.unlock();
        const end = rows.write.nowNs() + 2 * std.time.ns_per_s;
        while (rows.write.nowNs() < end) {
            self.lock();
            const done = self.gen != my_gen;
            const res = self.last_err;
            self.mu.unlock();
            if (done) return res;
            std.Thread.yield() catch {};
        }
        return 1;
    }

    fn bcast(send: cuda.abi.DevicePtr, recv: cuda.abi.DevicePtr, count: usize, _: cuda.nccl.DataType, root: c_int, comm: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        const rc: *RankComm = @ptrCast(@alignCast(comm.?));
        return rc.bus.rendezvous(rc.rank, .{ .op = .bcast, .send = send, .recv = recv, .count = count, .root = root });
    }

    fn allgather(send: cuda.abi.DevicePtr, recv: cuda.abi.DevicePtr, count: usize, _: cuda.nccl.DataType, comm: cuda.nccl.Comm, _: cuda.abi.Stream) callconv(.c) cuda.nccl.Result {
        const rc: *RankComm = @ptrCast(@alignCast(comm.?));
        return rc.bus.rendezvous(rc.rank, .{ .op = .allgather, .send = send, .recv = recv, .count = count });
    }

    fn errStr(_: cuda.nccl.Result) callconv(.c) ?[*:0]const u8 {
        return "fake nccl mismatch or timeout";
    }

    fn library() cuda.nccl.Library {
        var lib: cuda.nccl.Library = undefined;
        lib.api.ncclBroadcast = bcast;
        lib.api.ncclAllGather = allgather;
        lib.api.ncclGetErrorString = errStr;
        return lib;
    }
};

test "CUDA disk open: 2-rank live-half agreement passes on matching halves and rejects mismatch or follower mixed cur" {
    const gpa = t.allocator;
    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_GLM_KV_LIVE_HALF", "1", 1));
    defer _ = sys.env.unsetenv("TF_GLM_KV_LIVE_HALF");
    const saved_prefixes = glm_disk.prefixes;
    const saved_link = ranks.link;
    defer {
        glm_disk.prefixes = saved_prefixes;
        ranks.link = saved_link;
    }

    var layers: [4]glm.weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    var w0: glm.weights.Weights = undefined;
    w0.config = .{};
    w0.share = try glm.shard.Share.of(&w0.config, 0, 2);
    w0.layers = &layers;
    var w1 = w0;
    w1.share = try glm.shard.Share.of(&w1.config, 1, 2);

    var d = lh.Host.driver();
    const cap: usize = 1024;
    const at: u32 = 512;
    var seq0: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w0, cap, true) };
    defer {
        seq0.deinitMeta(gpa);
        seq0.st.deinit();
    }
    var seq1: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w1, cap, true) };
    defer {
        seq1.deinitMeta(gpa);
        seq1.st.deinit();
    }
    const e0 = try lh.initRankEngine(gpa, &d, &w0, cap, &seq0);
    defer lh.freeRankEngine(gpa, e0);
    const e1 = try lh.initRankEngine(gpa, &d, &w1, cap, &seq1);
    defer lh.freeRankEngine(gpa, e1);

    var bus: FakeNccl = .{};
    var rc0: FakeNccl.RankComm = .{ .bus = &bus, .rank = 0 };
    var rc1: FakeNccl.RankComm = .{ .bus = &bus, .rank = 1 };
    var lib = FakeNccl.library();
    var link0 = try glm.follow.Link.init(gpa, &d, &lib, @ptrCast(&rc0), .{ .d = &d, .handle = null }, 65536);
    defer link0.deinit();
    link0.wait = true;
    var link1 = try glm.follow.Link.init(gpa, &d, &lib, @ptrCast(&rc1), .{ .d = &d, .handle = null }, 65536);
    defer link1.deinit();
    link1.wait = true;
    ranks.link = &link0;

    const Follower = struct {
        e: *Engine,
        link: *glm.follow.Link,
        err: ?anyerror = null,
        fn run(self: *@This()) void {
            while (true) {
                const st = self.link.receive() catch |err| {
                    self.err = err;
                    return;
                };
                if (st.h.kind == @backingInt(glm.follow.Kind.end)) return;
                if (st.h.kind == @backingInt(glm.follow.Kind.drop)) {
                    for (st.ids) |id| self.e.dropState(id);
                    continue;
                }
                if (st.h.kind != @backingInt(glm.follow.Kind.disk)) {
                    self.err = error.BadStep;
                    return;
                }
                ranks.step(self.e, self.link, st.h, st.ids) catch |err| {
                    self.err = err;
                    return;
                };
            }
        }
    };
    var follower: Follower = .{ .e = e1, .link = &link1 };
    const th = try std.Thread.spawn(.{}, Follower.run, .{&follower});
    var ended = false;
    defer if (!ended) {
        link0.send(e0.m.glue.put_words, .{ .kind = @backingInt(glm.follow.Kind.end) }, &.{}) catch {};
        th.join();
    };

    try ranks.prefixes(e0, glm_disk.prefix_buf[0..2], glm_disk.window_buf[0..2]);
    glm_disk.prefixes = glm_disk.prefix_buf[0..2];
    const sh = try ranks.shape(e0);
    const own = img.imageBytes(sh, at);
    const total = own + glm_disk.prefixes[1];
    const buf = try gpa.alloc(u8, @intCast(total));
    defer gpa.free(buf);
    const from = img.Words.bytes + sh.prefix;
    const theirs = try gpa.alloc(u8, @intCast(own - from));
    defer gpa.free(theirs);

    // (a) Matching halves 0/0 and 1/1 pass agreeWords, gather, and ranks.same.
    for ([_]u1{ 0, 1 }) |half| {
        @memset(seq0.st.cur, half);
        @memset(seq1.st.cur, half);
        seq0.st.pos = at;
        seq1.st.pos = at;
        lh.fillDistinctHalves(&seq0.st, half, 41 + @as(u8, half) * 19);
        lh.fillDistinctHalves(&seq1.st, half, 41 + @as(u8, half) * 19);
        const s0 = try glm.native.snap_save(e0, null, at);
        defer glm.native.snap_drop(e0, s0);
        const s1 = try glm.native.snap_save(e1, null, at);
        defer glm.native.snap_drop(e1, s1);
        const k0: *Kept = @ptrCast(@alignCast(s0));
        try ranks.agreeWords(e0, k0.id);
        try glm_disk.image.gather(e0, s0, &.{.{ .off = 0, .len = total }}, buf);
        var loose: std.ArrayList(img.Span) = .empty;
        defer loose.deinit(gpa);
        try img.unwritten(sh, glm_disk.prefixes, glm_disk.window_buf[0..2], at, 0, &loose, gpa);
        img.clear(loose.items, 0, buf);
        var past: std.ArrayList(img.Span) = .empty;
        defer past.deinit(gpa);
        for (loose.items) |x| if (x.off >= from) try past.append(gpa, .{ .off = x.off - from, .len = x.len });
        try ranks.same(e0, k0.id, glm_disk.prefixes, buf[@intCast(from)..@intCast(own)], past.items, theirs);
    }

    // (b) Opposite halves (rank 0 half=0, rank 1 half=1) fail with error.RanksDiffer before any take.
    @memset(seq0.st.cur, 0);
    @memset(seq1.st.cur, 1);
    lh.fillDistinctHalves(&seq0.st, 0, 77);
    lh.fillDistinctHalves(&seq1.st, 1, 77);
    const s0_opp = try glm.native.snap_save(e0, null, at);
    defer glm.native.snap_drop(e0, s0_opp);
    const s1_opp = try glm.native.snap_save(e1, null, at);
    defer glm.native.snap_drop(e1, s1_opp);
    const k_opp: *Kept = @ptrCast(@alignCast(s0_opp));
    try t.expectError(error.RanksDiffer, ranks.agreeWords(e0, k_opp.id));
    try t.expectError(error.RanksDiffer, glm_disk.image.gather(e0, s0_opp, &.{.{ .off = 0, .len = total }}, buf));
    try t.expectError(error.RanksDiffer, ranks.same(e0, k_opp.id, glm_disk.prefixes, buf[@intCast(from)..@intCast(own)], &.{}, theirs));

    // (c) Rank 0 uniform + rank 1 mixed cur fails with error.SnapshotShape and completes the collective cleanly.
    const r1_snap = e1.snaps.getPtr(k_opp.id).?;
    r1_snap.cur[0] = 0;
    r1_snap.cur[1] = 1;
    try t.expectError(error.SnapshotShape, ranks.agreeWords(e0, k_opp.id));
    try t.expectError(error.SnapshotShape, glm_disk.image.gather(e0, s0_opp, &.{.{ .off = 0, .len = total }}, buf));
    try t.expectError(error.SnapshotShape, ranks.same(e0, k_opp.id, glm_disk.prefixes, buf[@intCast(from)..@intCast(own)], &.{}, theirs));

    try link0.send(e0.m.glue.put_words, .{ .kind = @backingInt(glm.follow.Kind.end) }, &.{});
    ended = true;
    th.join();
    try t.expect(follower.err == null);
}
