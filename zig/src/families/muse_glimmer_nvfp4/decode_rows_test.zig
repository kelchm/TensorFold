//! Muse Glimmer's 64 decode rows without a GPU: the planner's limit, the fused flags, swizzled weights off qmmf.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const mg = @import("cuda.zig");
const weights = @import("weights.zig");
const t = std.testing;

const Backend = dense.backend.Dense(mg);

/// A device whose launches are named by handle and stop the layer at its first projection, on whichever lane that is.
const Fake = struct {
    const queue: cuda.abi.Stream = @ptrFromInt(0x1800);
    const other = 1;
    const w4a16 = 2; // reads qmmf order
    const w4a16_mma4 = 3; // reads the swizzled layout
    const qmmf = 4; // the lane: reads qmmf order
    var reached: usize = 0;

    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        const id = @intFromPtr(f.?);
        if (id == other) return 0;
        reached = id;
        return cuda.abi.error_not_ready;
    }

    fn driver() cuda.Driver {
        reached = 0;
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuLaunchKernel = launch;
        return d;
    }
};

fn function(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}

fn fp4(n: u32, k: u32) cuda.qmmf.Weight {
    return .{ .mode = .fp4, .codes = 0x1000, .scales = 0x2000, .n = n, .k = k, .npad = n, .sk = 1 };
}

const Case = struct { rows: usize, swizzled: bool, prompt: bool = false, sm12x: bool = true };

/// The lane layer 0's q|k|v|gate projection reaches on a device of the case's kind, or the error that stopped it.
fn projection(c: Case) !usize {
    var d = Fake.driver();
    var own: mg.Kernels = undefined;
    own.sm12x_fp4 = c.sm12x;
    own.fast_decode = true;
    own.decode_f16 = true;
    own.rmsnorm_fn = function(&d, Fake.other);
    own.w4a16_decode_many_f16 = @splat(function(&d, Fake.w4a16));
    own.w4a16_decode_many_f16_mma4 = @splat(function(&d, Fake.w4a16_mma4));
    own.w4a16_decode_many64_s4_f16_mma4 = function(&d, Fake.w4a16_mma4);
    own.w4a16_decode_many32_bn128_w8_f16_mma4 = function(&d, Fake.w4a16_mma4);
    own.w4a16_qkvg_prefill_fn = function(&d, Fake.qmmf);
    own.sms = 48;
    var k: dense.kernels.Kernels = undefined;
    k.lane.clusters = false;
    k.lane.pdl = false;
    k.lane.many = @splat(function(&d, Fake.qmmf));
    var layers = [_]weights.Layer{undefined};
    layers[0].input_norm = 0;
    layers[0].q = fp4(4096, 6656);
    layers[0].k = fp4(256, 6656);
    layers[0].v = fp4(256, 6656);
    layers[0].gate = fp4(4096, 6656);
    layers[0].o = fp4(6656, 4096);
    layers[0].mlp_gate = fp4(19968, 6656);
    layers[0].mlp_up = fp4(19968, 6656);
    layers[0].mlp_down = fp4(6656, 19968);
    const w: mg.Weights = .{ .gpa = t.allocator, .cfg = .{}, .layers = &layers, .attn_mma4 = c.swizzled, .mlp_mma4 = c.swizzled };
    const g: dense.Geometry = .{ .hidden = 6656, .layers = 52, .heads = 32, .kv_heads = 2, .head_dim = 128, .vocab = 202048, .eps = 1e-5, .context = 131072, .acc = 4608, .wide = 39936, .mid = 19968, .theta = 5e5 };
    var m: dense.model.Model = .{ .gpa = t.allocator, .d = &d, .g = g, .context = 131072, .acc_width = 4608, .part_bytes = 0 };
    m.s = std.mem.zeroes(@TypeOf(m.s));
    m.s.acc = 0x1000000;
    m.s.wide = 0x8000000;
    const p: dense.Pass(mg) = .{ .m = &m, .k = &k, .own = &own, .w = &w, .s = .{ .d = &d, .handle = Fake.queue }, .g = g, .chains = &.{}, .rows = c.rows, .prompt = c.prompt };
    mg.layer(&p, 0) catch |err| return if (err == error.NotReady) Fake.reached else err;
    return error.NoProjectionReached;
}

test "the round loop is told Muse Glimmer's 64 decode rows, one flag each" {
    try t.expectEqual(@as(usize, 64), mg.decode_rows);
    try t.expectEqual(@as(u32, 64), Backend.facts(undefined).batch_rows);
}

test "the fused non-finite flags cover a round of 64 rows, and a wider one is left to the argmax" {
    var own: mg.Kernels = undefined;
    own.fast_decode = true;
    own.head_nonfinite = .{ .d = undefined, .ptr = 0x4000, .len = mg.decode_rows * @sizeOf(u32) };
    const w: mg.Weights = .{ .gpa = t.allocator, .cfg = .{}, .head = fp4(202112, 6656) };
    const e: dense.pass.Engine(mg) = .{ .m = undefined, .k = undefined, .own = &own, .w = &w, .s = undefined };
    for ([_]usize{ 1, 64 }) |heads| try t.expectEqual(@as(?u64, 0x4000), mg.headNonfinite(e, heads));
    for ([_]usize{ 0, 65, 128 }) |heads| try t.expectEqual(@as(?u64, null), mg.headNonfinite(e, heads));
}

test "swizzled weights go to their own decode kernels, and are refused where only a qmmf-order reader is left" {
    for ([_]usize{ 1, 16, 32, 64 }) |rows| for ([_]bool{ true, false }) |swizzled| {
        const reader: usize = if (swizzled) Fake.w4a16_mma4 else Fake.w4a16;
        try t.expectEqual(reader, try projection(.{ .rows = rows, .swizzled = swizzled }));
    };
    try t.expectEqual(@as(usize, Fake.qmmf), try projection(.{ .rows = 65, .swizzled = false })); // the layout that lane reads
    for ([_]Case{
        .{ .rows = 65, .swizzled = true },
        .{ .rows = 128, .swizzled = true },
        .{ .rows = 128, .swizzled = true, .prompt = true, .sm12x = false }, // a prompt off its FP4 kernels
    }) |c| {
        try t.expectError(error.SwizzledWeightLane, projection(c));
        try t.expectEqual(@as(usize, 0), Fake.reached);
    }
}
