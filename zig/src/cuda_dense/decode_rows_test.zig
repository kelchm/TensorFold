//! A recipe whose kernels take fewer decode rows than a round: the planner is told, and a wider round never runs.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const pass = @import("pass.zig");
const mdl = @import("model.zig");
const kern = @import("kernels.zig");
const backend = @import("backend.zig");
const fixtures = @import("tiny_test.zig");
const fail = @import("device_fail_test.zig");
const t = std.testing;

const limit = 64;

/// A recipe with one non-finite flag a decode row and no other work: a sampled round reads tokens, then the flags.
const Flagged = struct {
    const Base = fixtures.Tiny;
    const P = pass.Pass(Flagged);
    pub const decode_rows: usize = limit;
    pub const name = Base.name;
    pub const model_type = Base.model_type;
    pub const formats = Base.formats;
    pub const default_context = Base.default_context;
    pub const reasoning = false;
    pub const post_embed: ?fn (*const P) anyerror!void = null;
    pub const Tower: ?type = null;
    pub const Weights = Base.Weights;
    pub const Kernels = struct { flags: cuda.DeviceBuffer };
    pub const geometry = Base.geometry;
    pub const load = Base.load;
    pub const weightBytes = Base.weightBytes;
    pub const head = Base.head;
    pub const explain = Base.explain;
    pub fn embed(_: *const P) !void {}
    pub fn layer(_: *const P, _: usize) !void {}
    pub fn final(_: *const P) !void {}
    pub fn projectHead(_: *const P, _: usize, _: usize) !void {}
    pub fn headNonfinite(e: pass.Engine(Flagged), _: usize) ?u64 {
        return e.own.flags.ptr;
    }
};

/// The fake device with an integrated GPU's staged downloads, each refused unless it lies in one live allocation.
const Strict = struct {
    const Span = struct { at: u64, len: usize };
    var spans: [512]Span = undefined;
    var used: usize = 0;
    var next: u64 = 0;
    var refused: usize = 0;

    fn alloc(out: *u64, len: usize) callconv(.c) c_int {
        out.* = next;
        spans[used] = .{ .at = next, .len = len };
        used += 1;
        next += std.mem.alignForward(u64, len, 256) + 256;
        return 0;
    }
    fn free(at: u64) callconv(.c) c_int {
        for (spans[0..used]) |*s| if (s.at == at) {
            s.len = 0;
            return 0;
        };
        return 1;
    }
    fn down(dst: ?*anyopaque, src: u64, len: usize) callconv(.c) c_int {
        for (spans[0..used]) |s| if (src >= s.at and src + len <= s.at + s.len) {
            @memset(@as([*]u8, @ptrCast(dst.?))[0..len], 0);
            return 0;
        };
        refused += 1;
        return 1; // CUDA_ERROR_INVALID_VALUE
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) c_int {
        out.* = 1;
        return 0;
    }
    fn words(_: cuda.abi.Result, _: *?[*:0]const u8) callconv(.c) c_int {
        return 1;
    }
    fn driver() cuda.Driver {
        used = 0;
        next = 0x200000;
        refused = 0;
        var d = fail.Fake.driver();
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyDtoH_v2 = down;
        d.api.cuDeviceGetAttribute = attribute;
        d.api.cuGetErrorName = words;
        d.api.cuGetErrorString = words;
        return d;
    }
};

const Round = struct {
    streams: [2]lanes.Stream,
    out: [2][limit + 1]u32 = undefined,

    /// One round of a window a stream, `rows` rows each, every row at its keyed position.
    fn verify(r: *Round, b: lanes.backend.Backend, rows: [2]usize) !void {
        const drafts: [limit]u32 = @splat(9);
        var held: [2][limit]u32 = undefined;
        var positions: [2][limit]u64 = undefined;
        var windows: [2]lanes.backend.Window = undefined;
        var got: [2]lanes.backend.Verified = undefined;
        for (&windows, &got, &r.streams, rows, 0..) |*w, *o, *s, n, i| {
            for (positions[i][0..n], 0..) |*p, j| p.* = 4 + j + 1;
            w.* = .{ .stream = s, .pending = 7, .held = 0, .tokens = drafts[0 .. n - 1], .parents = null, .positions = positions[i][0..n] };
            o.* = .{ .sampled = r.out[i][0..n], .drafts = held[i][0 .. n - 1] };
        }
        try b.verify(&windows, &got);
    }
};

test "sampled streams whose windows pass the recipe's decode rows are refused before the forward, not at its readback" {
    var d = Strict.driver();
    cuda.download_stage.forget();
    const s: cuda.Stream = .{ .d = &d, .handle = fail.Fake.queue };
    var lane = fail.lane();
    var k: kern.Kernels = undefined;
    k.lane = lane;
    const nop: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(9) };
    k.draws = .{ .draw_fn = nop, .draw_ids_fn = nop, .logprob_rows_fn = nop, .topk_slices_fn = nop, .topk_merge_fn = nop, .draw_rows_fn = nop };
    var m = try mdl.Model.init(t.allocator, &d, s, fixtures.tiny, 4096, &lane);
    defer m.deinit();
    var own: Flagged.Kernels = .{ .flags = try cuda.DeviceBuffer.alloc(&d, limit * @sizeOf(u32)) };
    defer own.flags.free();
    const weights: Flagged.Weights = .{};
    var x = try backend.Dense(Flagged).init(t.allocator, &d, &m, &k, &own, &weights, s, {});
    defer {
        x.deinit();
        cuda.download_stage.closeDriver(&d);
        cuda.copy_source.dropSpares(&d, cuda.copy_source.current());
    }
    try x.attach(1, 4);

    var r: Round = .{ .streams = undefined };
    const sampling: lanes.Sampling = .{ .temperature = 1, .seed = 3 };
    for (&r.streams, [_][]const u8{ "one", "two" }) |*st, id| st.* = try lanes.Stream.init(t.allocator, .{ .id = id, .prompt = &.{ 1, 2, 3, 4 }, .max_new = 128, .sampling = sampling });
    defer for (&r.streams) |*st| st.deinit(t.allocator);
    const b = x.backend();
    for (&r.streams) |*st| try b.prefill(st);

    try r.verify(b, .{ limit - 16, 16 }); // the widest round the recipe takes
    for (&r.streams) |*st| x.lanes.getPtr(st).?.len = 4;
    try t.expectError(error.RoundTooWide, r.verify(b, .{ limit, 1 })); // a full window beside a stream's first round
    try t.expectEqual(@as(usize, 0), Strict.refused);
}

test "the planner takes the recipe's decode rows as a shared round's most, whatever its rows are learned to cost" {
    const x: *const backend.Dense(Flagged) = undefined;
    try t.expectEqual(@as(u32, limit), backend.Dense(Flagged).facts(x).batch_rows);
    try t.expectEqual(@as(u32, mdl.round_rows), backend.Dense(fixtures.Tiny).facts(undefined).batch_rows);
    // Muse Glimmer 1.5's timed table, two streams offering whole copied windows, rows learned cheaper than the table
    var costs: [limit]lanes.config.Cost = undefined;
    for (&costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = if (w <= 16) 71.3 else if (w <= 32) 73.8 else 80.1 };
    var model = backend.Dense(Flagged).facts(x);
    model.shared_costs = &costs;
    var cfg = try lanes.Config.init(t.allocator, model, backend.max_window, backend.max_window - 1);
    defer cfg.deinit(t.allocator);
    const copy = try lanes.allocate.chainProbabilities(t.allocator, &.{cfg.copy_rate}, cfg.max_copy);
    defer t.allocator.free(copy);
    const counts = try lanes.allocate.allocateDrafts(t.allocator, &.{ 1, 1 }, &.{ copy, copy }, &cfg.shared_costs, 8, cfg.batch_rows, .{ .row_ms = -0.5 });
    defer t.allocator.free(counts);
    try t.expect(2 + counts[0] + counts[1] <= limit);
}
