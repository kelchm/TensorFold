//! A GLM-5.3-Flash projection as its checkpoint stores it: bf16 through the glue's matmuls, FP8 kinds through qlinear.

const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const b16 = @import("cuda_b16.zig");
const cuda_pdl = @import("cuda_pdl.zig");

pub const Exl3Proj = struct {
    parts: [3]cuda.exl3.Weight = undefined,
    len: u8 = 0,
};

/// A rank's projection: bf16 rows for the glue, FP8_PB_WO / MXFP8 for qlinear, or native EXL3 weights.
pub const Proj = union(enum) { bf16: u64, fp8g: cuda.qmmf.Weight, mxfp8: cuda.qmmf.Weight, exl3: Exl3Proj };

/// x [m][k] (rows `x_stride` apart) by `w` into out [m][n]: bf16, or fp32 with `wide`; `part` the bf16 path's slices.
pub fn matmul(set: glue.Set, stream: cuda.Stream, w: Proj, x: u64, x_stride: usize, out: u64, part: u64, m: usize, n: usize, k: usize, wide: bool) !void {
    switch (w) {
        .bf16 => |p| return b16.matmul(set, stream, x, x_stride, p, out, part, m, n, k, wide),
        .fp8g, .mxfp8 => |q| {
            if (q.n != n or q.k != k) return error.ShapeMismatch;
            const lane = set.linear.lane orelse return error.FormatNotLoaded;
            // GB10's lane meets its K slices in a cluster; a GPU that sums them in memory would need partials held here
            if (lane.partBytes(m, q) != 0) return error.SlicePartialsNotHeld;
            const in: cuda.qlinear.Rows = .{ .x = x, .ldx = x_stride };
            const f: cuda.qlinear.Weight = if (w == .fp8g) .{ .fp8g = q } else .{ .mxfp8 = q };
            return if (wide) set.linear.decodeF32(stream, f, in, out, m) else set.linear.decode(stream, f, in, out, m);
        },
        .exl3 => |ex| {
            const lin = set.exl3_linear orelse return error.FormatNotLoaded;
            const sc = set.exl3_scratch;
            var total_n: usize = 0;
            for (ex.parts[0..ex.len]) |pw| {
                if (pw.k != k) return error.ShapeMismatch;
                total_n += pw.n;
            }
            if (total_n != n or ex.len == 0) return error.ShapeMismatch;
            var x_in = x;
            if (m > 1 and x_stride != k) {
                const cr = set.copy_rows orelse return error.FormatNotLoaded;
                if (sc.x_tmp == 0) return error.Exl3Scratch;
                var ca: cuda.Args = .{};
                ca.add(x);
                ca.add(@as(c_longlong, @intCast(x_stride * 2)));
                ca.add(sc.x_tmp);
                ca.add(@as(c_longlong, @intCast(k * 2)));
                ca.add(@as(c_int, @intCast(m)));
                ca.add(@as(c_int, @intCast(k * 2)));
                try cuda_pdl.launch(cr, .{ .grid = .{ .x = @intCast((m * k * 2 + 255) / 256) }, .block = .{ .x = 256 } }, stream, &ca);
                x_in = sc.x_tmp;
            }
            const elem_bytes: usize = if (wide) 4 else 2;
            const y_dtype: cuda.exl3.DType = if (wide) .f32 else .bf16;
            var n_off: usize = 0;
            for (ex.parts[0..ex.len]) |pw| {
                const out_p = out + n_off * elem_bytes;
                if (m <= 128 and (ex.len == 1 or m == 1)) {
                    try lin.matmul(stream, pw, x_in, .bf16, m, out_p, y_dtype, sc.xh, sc.z, sc.counters);
                } else if (m <= 16 and ex.len > 1 and sc.out_tmp != 0) {
                    const cr = set.copy_rows orelse return error.FormatNotLoaded;
                    try lin.matmul(stream, pw, x_in, .bf16, m, sc.out_tmp, y_dtype, sc.xh, sc.z, sc.counters);
                    var ca: cuda.Args = .{};
                    ca.add(sc.out_tmp);
                    ca.add(@as(c_longlong, @intCast(pw.n * elem_bytes)));
                    ca.add(out_p);
                    ca.add(@as(c_longlong, @intCast(n * elem_bytes)));
                    ca.add(@as(c_int, @intCast(m)));
                    ca.add(@as(c_int, @intCast(pw.n * elem_bytes)));
                    try cuda_pdl.launch(cr, .{ .grid = .{ .x = @intCast((m * pw.n * elem_bytes + 255) / 256) }, .block = .{ .x = 256 } }, stream, &ca);
                } else {
                    const pfd = set.exl3_pfd orelse return error.FormatNotLoaded;
                    try pfd.matmul(lin, stream, pw, x_in, .bf16, m, out_p, y_dtype, n, sc.xh);
                }
                n_off += pw.n;
            }
        },
    }
}

pub fn canMatmulQ16(set: glue.Set, w: Proj, m: usize, n: usize, k: usize) bool {
    return switch (w) {
        .bf16 => |p| b16.canMatmulQ16(set, p, m, n, k),
        else => false,
    };
}

pub fn matmulQ16(set: glue.Set, stream: cuda.Stream, w: Proj, x: u64, x_stride: usize, out: u64, part: u64, m: usize, n: usize, k: usize) !void {
    return switch (w) {
        .bf16 => |p| b16.matmulQ16(set, stream, x, x_stride, p, out, part, m, n, k),
        else => error.BadShape,
    };
}

/// error.SlicePartialsNotHeld when `matmul` would refuse `w` on `lane` at some row count: the loader's check.
pub fn fits(lane: *const cuda.qmmf.Lane, w: cuda.qmmf.Weight) error{SlicePartialsNotHeld}!void {
    // one row stands for all: under qmmf.fused_rows the plan is the same for every row count, and over it none reduces
    if (lane.partBytes(1, w) != 0) return error.SlicePartialsNotHeld;
}

test "a block-FP8 projection is refused before any launch when the call's shape or the loaded kernels do not fit" {
    const q = cuda.fp8.weight(0, 0, 64, 4096);
    const s: cuda.Stream = undefined; // never reached: the refusals come first
    var set: glue.Set = .{ .glue = undefined };
    try std.testing.expectError(error.ShapeMismatch, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 128, 4096, false));
    try std.testing.expectError(error.FormatNotLoaded, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 64, 4096, true));
    var lane: cuda.qmmf.Lane = undefined;
    lane.clusters = false; // a GPU before sm_90: 64 outputs from 4,096 inputs take K slices summed in memory
    lane.pdl = false;
    set.linear = .{ .lane = &lane };
    try std.testing.expectError(error.SlicePartialsNotHeld, matmul(set, s, .{ .fp8g = q }, 0, 4096, 0, 0, 1, 64, 4096, true));
    try std.testing.expectError(error.SlicePartialsNotHeld, matmul(set, s, .{ .mxfp8 = cuda.mxfp8.weight(0, 0, 64, 4096) }, 0, 4096, 0, 0, 1, 64, 4096, true));
}

test "the loader's check refuses an FP8 projection exactly when matmul would at some row count" {
    var flat: cuda.qmmf.Lane = undefined;
    flat.clusters = false; // a GPU before sm_90
    flat.pdl = false;
    var gb10: cuda.qmmf.Lane = undefined;
    gb10.clusters = true;
    gb10.pdl = false;
    // FP4-Local's stored kda q, kv_a and MLA o, a 64-output cut, an lm_head share, and inputs too few for K slices
    const shapes = [_][2]usize{ .{ 8192, 4096 }, .{ 512, 4096 }, .{ 4096, 16384 }, .{ 64, 4096 }, .{ 77440, 4096 }, .{ 64, 512 } };
    for (shapes) |nk| for ([_]*const cuda.qmmf.Lane{ &flat, &gb10 }) |lane| {
        const q = cuda.fp8.weight(0, 0, nk[0], nk[1]);
        var refused = false; // matmul's own test, at decode rows, partial tiles, the fused rows and a prompt chunk
        for ([_]usize{ 1, 4, 16, 17, 64, 255, 256, 2048 }) |m| refused = refused or lane.partBytes(m, q) != 0;
        if (refused) try std.testing.expectError(error.SlicePartialsNotHeld, fits(lane, q)) else try fits(lane, q);
    };
    try std.testing.expectError(error.SlicePartialsNotHeld, fits(&flat, cuda.fp8.weight(0, 0, 8192, 4096)));
    try std.testing.expectError(error.SlicePartialsNotHeld, fits(&flat, cuda.mxfp8.weight(0, 0, 4096, 16384)));
    try fits(&flat, cuda.fp8.weight(0, 0, 77440, 4096));
    try fits(&gb10, cuda.mxfp8.weight(0, 0, 4096, 16384));
}
