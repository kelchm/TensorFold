//! Live-half (TF_GLM_KV_LIVE_HALF=1) disk persistence: round-trip both halves, opposite-half restore, identity, marks.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const glm = @import("glm_cuda");
const lanes = @import("lanes");
const sys = @import("sys");
const cuda_disk = @import("cuda_disk.zig");
const glm_disk = @import("cuda_glm_disk.zig");
const rows = api.prompt_cache.rows;
const img = glm.disk_image;
const ranks = glm.disk_ranks;
const Engine = glm.engine.Engine;
const Kept = glm.engine.Kept;
const Seq = @typeInfo(@FieldType(Engine, "cur")).pointer.child;
const t = std.testing;

pub const Host = struct {
    var mu: std.atomic.Mutex = .unlocked;
    var held: [128]struct { ptr: u64 = 0, len: usize = 0 } = @splat(.{});

    fn lock() void {
        while (!mu.tryLock()) std.Thread.yield() catch {};
    }
    pub fn bytes(p: u64, n: usize) []u8 {
        return @as([*]u8, @ptrFromInt(p))[0..n];
    }
    fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
        const m = std.heap.page_allocator.alloc(u8, n) catch return 2;
        lock();
        defer mu.unlock();
        for (&held) |*h| if (h.ptr == 0) {
            h.* = .{ .ptr = @intFromPtr(m.ptr), .len = n };
            out.* = h.ptr;
            return 0;
        };
        std.heap.page_allocator.free(m);
        return 2;
    }
    fn free(p: u64) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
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
    fn htodAsync(dst: u64, src: ?*const anyopaque, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        var p: u64 = 0;
        const r = alloc(&p, n);
        if (r == 0) out.* = @ptrFromInt(p);
        return r;
    }
    fn hostFree(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        return free(@intFromPtr(p.?));
    }
    fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn evOk(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn ctxDev(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn devAttr(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn devName(out: [*]u8, len: c_int, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
        const s = "FakeGB10";
        const n = @min(@as(usize, @intCast(len - 1)), s.len);
        @memcpy(out[0..n], s[0..n]);
        out[n] = 0;
        return 0;
    }
    fn driverVer(out: *c_int) callconv(.c) cuda.abi.Result {
        out.* = 13030;
        return 0;
    }
    pub fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemHostAlloc = hostAlloc;
        d.api.cuMemFreeHost = hostFree;
        d.api.cuEventCreate = evCreate;
        d.api.cuEventDestroy_v2 = evOk;
        d.api.cuEventRecord = evRecord;
        d.api.cuEventQuery = evOk;
        d.api.cuEventSynchronize = evOk;
        d.api.cuMemsetD8_v2 = set;
        d.api.cuMemsetD32Async = set32;
        d.api.cuMemcpyDtoDAsync_v2 = dtod;
        d.api.cuMemcpyDtoH_v2 = dtoh;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuMemcpyHtoDAsync_v2 = htodAsync;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxGetDevice = ctxDev;
        d.api.cuDeviceGetAttribute = devAttr;
        d.api.cuDeviceGetName = devName;
        d.api.cuDriverGetVersion = driverVer;
        return d;
    }
};

pub fn fillDistinctHalves(st: *const glm.state.State, live_half: u1, seed: u8) void {
    const half_len = st.kda_layers * st.rec_layer;
    for (Host.bytes(st.arena.buf.ptr, st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 29 +% seed);
    const live_ptr = st.rec + @as(u64, live_half) * half_len;
    const dead_ptr = st.rec + @as(u64, 1 - live_half) * half_len;
    for (Host.bytes(live_ptr, half_len), 0..) |*b, i| b.* = @truncate((i *% 37 +% seed) ^ 0x5A);
    @memset(Host.bytes(dead_ptr, half_len), if (live_half == 0) 0xDE else 0xAD);
}

test "CUDA disk open: TF_GLM_KV_LIVE_HALF=1 round-trips half 0 & 1 into opposite-half slots and honors marks" {
    const gpa = t.allocator;
    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_GLM_KV_LIVE_HALF", "1", 1));
    defer _ = sys.env.unsetenv("TF_GLM_KV_LIVE_HALF");
    const saved_prefixes = glm_disk.prefixes;
    const saved_link = ranks.link;
    defer {
        glm_disk.prefixes = saved_prefixes;
        ranks.link = saved_link;
    }
    ranks.link = null;

    var layers: [4]glm.weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    var w: glm.weights.Weights = undefined;
    w.config = .{};
    w.share = try glm.shard.Share.of(&w.config, 0, 2); // TP=2 KDA shard (32 heads)
    w.layers = &layers;
    var d = Host.driver();
    const cap: usize = 2048;
    const at: u32 = 1027; // off-grid marks position

    var src_seq: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w, cap, true) };
    defer {
        src_seq.deinitMeta(gpa);
        src_seq.st.deinit();
    }
    var dst_seq: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w, cap, true) };
    defer {
        dst_seq.deinitMeta(gpa);
        dst_seq.st.deinit();
    }
    const half_len = src_seq.st.kda_layers * src_seq.st.rec_layer;
    try t.expect(half_len > 0);

    const e = try initRankEngine(gpa, &d, &w, cap, &src_seq);
    defer freeRankEngine(gpa, e);

    const sh_live = try ranks.shape(e);
    const sh_full = try img.Shape.ofMode(&src_seq.st, &w.config, cap, false, false);
    try t.expect(sh_live.live_half and !sh_full.live_half);
    try t.expectEqual(sh_full.prefix - half_len, sh_live.prefix);
    try t.expectEqual(sh_full.window - half_len, sh_live.window);
    try t.expectEqual(img.imageBytes(sh_full, at) - half_len, img.imageBytes(sh_live, at));
    glm_disk.prefix_buf[0] = sh_live.prefix;
    glm_disk.window_buf[0] = sh_live.window;
    glm_disk.prefixes = glm_disk.prefix_buf[0..1];

    var prompt: [1600]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast(500 + i);
    const server_chunks = [_]u32{ 300, 650, at, 1500 };

    // Test both saved KDA halves (0 and 1), restoring each onto a live slot currently on the OPPOSITE half.
    for ([_]u1{ 0, 1 }) |saved_half| {
        const opp_half: u1 = 1 - saved_half;
        e.cur = &src_seq;
        src_seq.resetMeta();
        src_seq.track_executed = true;
        try src_seq.cuts.appendSlice(gpa, &.{at});
        @memset(src_seq.st.cur, saved_half);
        src_seq.st.pos = at;
        src_seq.st.mtp_len = 0;
        src_seq.st.pending = 0;
        fillDistinctHalves(&src_seq.st, saved_half, 17 + @as(u8, saved_half) * 53);

        const want_live = try gpa.dupe(u8, Host.bytes(src_seq.st.rec + @as(u64, saved_half) * half_len, half_len));
        defer gpa.free(want_live);
        const want_conv = try gpa.dupe(u8, Host.bytes(src_seq.st.conv, @intCast(src_seq.st.rec - src_seq.st.conv)));
        defer gpa.free(want_conv);
        const saved = try glm.native.snap_save(e, null, at);
        defer glm.native.snap_drop(e, saved);
        const orig: *Kept = @ptrCast(@alignCast(saved));
        try t.expect(orig.has_executed and orig.executed.len == 0);
        const w_enc = try ranks.wordsOf(e, orig.id);
        try t.expectEqual(@as(?u1, saved_half), w_enc.half);

        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(t.io, ".", gpa);
        defer gpa.free(root);
        const vt: api.prompt_cache.Snapshots.VTable = .{ .bytes = glm.native.snap_bytes, .save = glm.native.snap_save, .restore = glm.native.snap_restore, .drop = glm.native.snap_drop, .rows = &glm_disk.image };
        var store = api.prompt_cache.Store.init(gpa, .{ .ptr = e, .vtable = &vt }, .{ .lookahead = 1, .planned = true, .grid = 2048 }, 64 << 20);
        const r = try glm_disk.openWithFloor(&store, .{ .dir = "d", .model_type = "glm5_next", .learn = root, .learn_conversations = true, .learn_gib = 1, .learn_min_free_gib = 0, .learn_daily_gib = 1 }, root, @as(u64, 800) + saved_half, cap, 64 << 10, true);
        defer r.deinit();
        defer store.deinit();

        var entry: api.prompt_cache.Entry = .{ .tokens = prompt[0 .. at + 1], .at = at, .saved = saved, .bytes = 1, .born = 1600, .used = 1, .last = &prompt };
        rows.write.queued(r, &entry, &server_chunks);
        try t.expectEqual(@as(usize, 0), rows.write.drain(r, rows.write.nowNs() + 10 * std.time.ns_per_s));
        try t.expectEqual(@as(u64, 1), r.counts.writes);

        // Reload on a fresh destination slot sitting on the OPPOSITE KDA half with sentinel bytes in both halves.
        e.cur = &dst_seq;
        @memset(dst_seq.st.cur, opp_half);
        @memset(Host.bytes(dst_seq.st.arena.buf.ptr, dst_seq.st.arena.buf.len), 0xCC);
        const sentinel: u8 = if (opp_half == 0) 0x33 else 0x77;
        @memset(Host.bytes(dst_seq.st.rec + @as(u64, opp_half) * half_len, half_len), sentinel);

        const idx = r.best(&prompt, &server_chunks, &.{}, 0) orelse return error.DiskStateMissing;
        const rest_saved = try rows.read.read(r, idx);
        defer glm.native.snap_drop(e, rest_saved);
        const rest: *Kept = @ptrCast(@alignCast(rest_saved));
        try t.expect(rest.has_executed and rest.executed.len == 0);
        try t.expectEqual(at, rest.at);

        // Marks resumeFrom accepts the reloaded live-half handle.
        var s = try lanes.Stream.init(gpa, .{ .id = "lh", .prompt = &prompt, .max_new = 16, .drafts = false, .chunks = &server_chunks, .reuse = .{ .saved = rest_saved, .at = at } });
        defer s.deinit(gpa);
        var l_marks: glm.lanes.Lanes = .{ .x = .{ .e = e, .link = undefined }, .request_starts = .marks };
        const res = l_marks.resumeFrom(&s, prompt.len) orelse return error.ExpectedMarksResume;
        try t.expectEqual(rest.id, res.id);

        // snapshots.restore writes saved_half, updates dst_seq.st.cur, and leaves opp_half untouched.
        try glm.snapshots.restore(e, rest.id);
        for (dst_seq.st.cur) |bit| try t.expectEqual(saved_half, bit);
        try t.expectEqualSlices(u8, want_conv, Host.bytes(dst_seq.st.conv, want_conv.len));
        try t.expectEqualSlices(u8, want_live, Host.bytes(dst_seq.st.rec + @as(u64, saved_half) * half_len, half_len));
        for (Host.bytes(dst_seq.st.rec + @as(u64, opp_half) * half_len, half_len)) |b| try t.expectEqual(sentinel, b);
    }

    // Mismatched cur vs half bit rejected by sealWithHalf.
    const bad_id = try ranks.blank(e, at);
    defer glm.snapshots.drop(e, bad_id);
    try t.expectError(error.DiskWords, glm.snapshots.sealWithHalf(e, bad_id, 0, .{ at / 4 * 4, 0 }, 0b01, 0, 1));
    try t.expectError(error.DiskWords, glm.snapshots.sealWithHalf(e, bad_id, 0, .{ at / 4 * 4, 0 }, 0b11, 0, 0));
    try t.expectError(error.DiskLayout, glm.snapshots.sealWithHalf(e, bad_id, 0, .{ at / 4 * 4, 0 }, 0, 0, null));
}

test "CUDA disk open: kv_live_half changes attachFacts identity and shrinks staging_bytes floor" {
    const gpa = t.allocator;
    const saved_prefixes = glm_disk.prefixes;
    const saved_link = ranks.link;
    defer {
        glm_disk.prefixes = saved_prefixes;
        ranks.link = saved_link;
        _ = sys.env.unsetenv("TF_GLM_KV_LIVE_HALF");
    }
    ranks.link = null;
    var layers: [4]glm.weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    var w: glm.weights.Weights = undefined;
    w.config = .{};
    w.share = try glm.shard.Share.of(&w.config, 0, 2);
    w.layers = &layers;
    var d = Host.driver();
    var seq: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w, 2048, true) };
    defer seq.st.deinit();

    const sh_off = try img.Shape.ofMode(&seq.st, &w.config, 2048, false, false);
    const sh_on = try img.Shape.ofMode(&seq.st, &w.config, 2048, false, true);
    const f_off = try glm_disk.attachFacts(gpa, 2, sh_off, false, &.{ sh_off.prefix, sh_off.prefix });
    defer gpa.free(f_off);
    const f_on = try glm_disk.attachFacts(gpa, 2, sh_on, false, &.{ sh_on.prefix, sh_on.prefix });
    defer gpa.free(f_on);
    try t.expectEqual(@as(usize, 9), f_off.len); // legacy 7-word header + 2 rank prefixes unchanged when off
    try t.expectEqual(@as(usize, 10), f_on.len);
    try t.expectEqual(@as(u64, 1), f_on[7]);
    var sh_no_kda = sh_off;
    sh_no_kda.live_half = false;
    const f_no_kda = try glm_disk.attachFacts(gpa, 2, sh_no_kda, false, &.{ sh_no_kda.prefix, sh_no_kda.prefix });
    defer gpa.free(f_no_kda);
    try t.expectEqualSlices(u64, f_off, f_no_kda);

    var ckpt = t.tmpDir(.{});
    defer ckpt.cleanup();
    const ckpt_dir = try ckpt.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(ckpt_dir);
    var gpu: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const id_off = try cuda_disk.identityOf(gpa, t.io, &gpu, ckpt_dir, null, f_off, 12345, .{ .family = "glm5_next", .backend = "cuda" });
    const id_on = try cuda_disk.identityOf(gpa, t.io, &gpu, ckpt_dir, null, f_on, 12345, .{ .family = "glm5_next", .backend = "cuda" });
    try t.expect(id_off != id_on);

    // Staging floor shrinks under live-half when budget fits the full capacity.
    const e = try initRankEngine(gpa, &d, &w, 2048, &seq);
    defer freeRankEngine(gpa, e);
    try glm_disk.refusal(e);
    e.c.dsa = true;
    try t.expectError(error.UnsupportedModel, glm_disk.refusal(e));
    e.c.dsa = false;
    const vt: api.prompt_cache.Snapshots.VTable = .{ .bytes = glm.native.snap_bytes, .save = glm.native.snap_save, .restore = glm.native.snap_restore, .drop = glm.native.snap_drop, .rows = &glm_disk.image };
    var root_tmp = t.tmpDir(.{});
    defer root_tmp.cleanup();
    const root = try root_tmp.dir.realPathFileAlloc(t.io, ".", gpa);
    defer gpa.free(root);

    _ = sys.env.unsetenv("TF_GLM_KV_LIVE_HALF");
    glm_disk.prefix_buf[0] = sh_off.prefix;
    glm_disk.window_buf[0] = sh_off.window;
    glm_disk.prefixes = glm_disk.prefix_buf[0..1];
    var s_off = api.prompt_cache.Store.init(gpa, .{ .ptr = e, .vtable = &vt }, .{ .lookahead = 1 }, 128 << 20);
    const r_off = try glm_disk.openWithFloor(&s_off, .{ .dir = "d", .model_type = "glm5_next", .learn = root, .learn_conversations = true, .learn_gib = 1, .learn_min_free_gib = 0, .learn_daily_gib = 1 }, root, 901, 2048, 64 << 10, false);
    const stage_off = r_off.staging_bytes;
    s_off.deinit();
    r_off.deinit();

    try t.expectEqual(@as(c_int, 0), sys.env.setenv("TF_GLM_KV_LIVE_HALF", "1", 1));
    glm_disk.prefix_buf[0] = sh_on.prefix;
    glm_disk.window_buf[0] = sh_on.window;
    glm_disk.prefixes = glm_disk.prefix_buf[0..1];
    var s_on = api.prompt_cache.Store.init(gpa, .{ .ptr = e, .vtable = &vt }, .{ .lookahead = 1 }, 128 << 20);
    const r_on = try glm_disk.openWithFloor(&s_on, .{ .dir = "d", .model_type = "glm5_next", .learn = root, .learn_conversations = true, .learn_gib = 1, .learn_min_free_gib = 0, .learn_daily_gib = 1 }, root, 902, 2048, 64 << 10, false);
    const stage_on = r_on.staging_bytes;
    s_on.deinit();
    r_on.deinit();
    try t.expect(stage_on < stage_off);
}

pub fn initRankEngine(gpa: std.mem.Allocator, d: *const cuda.Driver, w: *const glm.weights.Weights, cap: usize, seq: *Seq) !*Engine {
    const e = try gpa.create(Engine);
    errdefer gpa.destroy(e);
    e.gpa = gpa;
    e.d = d;
    e.stream = .{ .d = d, .handle = null };
    e.c = w.config;
    e.share = w.share;
    e.capacity = cap;
    e.mtp = false;
    e.settings = .{ .kv_live_half = true };
    e.drafter = null;
    e.slot = 0;
    e.cur = seq;
    e.share_pages = false;
    e.announce = 0;
    e.dropped = .empty;
    try e.dropped.ensureTotalCapacity(gpa, 16);
    errdefer e.dropped.deinit(gpa);
    e.prompt_profs = @splat(null);
    e.snaps = .empty;
    try e.snaps.ensureTotalCapacity(gpa, 16);
    errdefer e.snaps.deinit(gpa);
    e.next_snap = 1;
    e.snap_pages = try glm.snapshots.pages.Pool.init(gpa, d, 256 << 20, false);
    e.m.glue.put_words = undefined;
    return e;
}

pub fn freeRankEngine(gpa: std.mem.Allocator, e: *Engine) void {
    e.snap_pages.?.deinit();
    e.snaps.deinit(gpa);
    e.dropped.deinit(gpa);
    gpa.destroy(e);
}

test {
    _ = @import("cuda_glm_disk_ranks_test.zig");
}
