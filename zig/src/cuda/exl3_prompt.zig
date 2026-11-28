//! The common EXL3 prompt path, after @BobClawblaw's #976 design and MiaAI-Lab's transposed kernels.
const std = @import("std");
const ex = @import("exl3_experts.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const tile = 64;
/// TF_EXL3_PROMPT_GU's GLM gate/up: tf_exl3_prompt_gu_glm, or pc (tf_exl3_prompt_gu_glm_pc, shared rotation only).
pub const Gu = enum { plain, pc };
/// A launch's geometry: route tile, gate/up and down block threads and opt-in shared bytes, down blocks per item.
pub const Geometry = struct { tile: usize, threads: u32, shared: u32 = 0, down_threads: u32 = 256, down_shared: u32 = 0, halves: usize = 1 };
pub const narrow: Geometry = .{ .tile = tile, .threads = 256 };
/// tsmem_bytes<8, 128>(): three stages of 256 rows of 40 halves and 16 tiles of two k steps' words (4 KiB).
pub const wide_shared: u32 = 3 * (256 * 40 * 2 + 4096);
/// TF_EXL3_PROMPT_TILE=128: 128-member items on 512-thread gate/up and down kernels in opt-in dynamic shared.
pub const wide: Geometry = .{ .tile = 2 * tile, .threads = 512, .shared = wide_shared, .down_threads = 512, .down_shared = wide_shared };
/// pc: 128-member items, 640-thread gate/up (PSMEM bytes); down takes each 64-member half.
pub const pc: Geometry = .{ .tile = 2 * tile, .threads = 640, .shared = 96832, .halves = 2 };
/// pc + TF_EXL3_PROMPT_TILE=128: 640-thread gate/up composed with 512-thread 128-member down (one block per item).
pub const pc_wide: Geometry = .{ .tile = 2 * tile, .threads = 640, .shared = 96832, .down_threads = 512, .down_shared = wide_shared };
/// b16: write routed slot rows as bf16 (runGlm 4-bit GLM kernels only; common run refuses b16).
pub const Scratch = struct { xg: u64, xu: u64, xd: u64, rows: usize, slots: usize, b16: bool = false };
/// A group's verified half-bit width: its own field, else uniform_k2; 0 when unverified or the two disagree.
fn verified(group: u32, uniform: u32) u32 {
    if (group == 0) return uniform;
    return if (uniform == 0 or uniform == group) group else 0;
}
/// The verified widths of gate/up and of down (0: unverified); the prompt kernels take 6 (3 bits) and 8 (4 bits).
pub fn widths(l: ex.Layer) struct { gu: u32, d: u32 } {
    return .{ .gu = verified(l.uniform_k2_gu, l.uniform_k2), .d = verified(l.uniform_k2_d, l.uniform_k2) };
}
fn built(k2: u32) bool {
    return k2 == 6 or k2 == 8;
}
/// The mixed kernels' widths (Kernels.gateup_m and down_m): 2, 3 and 4 bits, a bit each in mixed_built.
const mixed_widths = [_]u5{ 4, 6, 8 };
const mixed_built: u32 = 1 << 4 | 1 << 6 | 1 << 8;
/// A projection's widths a launch each (mixed: Layer.mixed_gu or mixed_d) when not one verified width.
fn builtMixed(mask: u32) bool {
    return mask != 0 and mask & ~mixed_built == 0;
}
pub fn eligible(l: ex.Layer) bool {
    const w = widths(l);
    const gu = built(w.gu) or builtMixed(l.mixed_gu);
    const d = built(w.d) or builtMixed(l.mixed_d);
    return l.codebook == .mcg and gu and d and l.gu_stride == 0 and l.dims > 0 and l.width > 0 and l.dims % 256 == 0 and l.width % 128 == 0 and (l.act_mode == 0 or l.act_mode == 1);
}
fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.Exl3Shape;
}
fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.Exl3Shape;
}
fn aligned(n: usize) !usize {
    return (try add(n, 255)) / 256 * 256;
}
fn sizes(l: ex.Layer, rows: usize, slots: usize) ![3]usize {
    if (!eligible(l) or rows == 0 or slots == 0 or slots > 32 or l.experts == 0 or l.experts > grouped.max_experts) return error.Exl3Shape;
    const pairs = try mul(rows, slots);
    if (pairs > std.math.maxInt(i32) or l.dims > std.math.maxInt(i32) or l.width > std.math.maxInt(i32)) return error.Exl3Shape;
    const rotated = try aligned(try mul(try mul(if (l.shared_input) rows else pairs, l.dims), 2));
    return .{ rotated, if (l.shared_input) 0 else rotated, try aligned(try mul(try mul(pairs, l.width), 2)) };
}
pub fn bytes(l: ex.Layer, rows: usize, slots: usize) !usize {
    const ns = try sizes(l, rows, slots);
    var sum: usize = 0;
    for (ns) |n| sum = try add(sum, n);
    return sum;
}
pub fn scratch(base: u64, l: ex.Layer, rows: usize, slots: usize) !Scratch {
    const ns = try sizes(l, rows, slots);
    const total = try bytes(l, rows, slots);
    _ = std.math.add(u64, base, total) catch return error.Exl3Shape;
    return .{ .xg = base, .xu = if (l.shared_input) base else base + ns[0], .xd = base + ns[0] + ns[1], .rows = rows, .slots = slots };
}
fn go(f: Function, s: Stream, grid: [3]usize, threads: u32, shared: u32, values: anytype) !void {
    var args: launch.Args = .{};
    inline for (values) |v| args.add(v);
    try launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared }, s, &args);
}
fn i(n: usize) i32 {
    return @intCast(n);
}
pub const Kernels = struct {
    rotate: Function,
    gateup: Function, // 4-bit gate and up
    down: Function, // 4-bit down
    gateup_k6: Function, // 3-bit gate and up, gateup's arguments
    down_k6: Function, // 3-bit down, down's arguments
    gateup_m: [3]Function, // mixed widths at 2, 3 and 4 bits: gateup's arguments, then the per-expert widths
    down_m: [3]Function,
    gateup_glm: ?Function = null,
    down_glm: ?Function = null,
    down_glm_b16: ?Function = null,
    gateup_glm_pc: ?Function = null, // TF_EXL3_PROMPT_GU=pc, and the half-item down kernel
    down_glm_h: ?Function = null,
    down_glm_h_b16: ?Function = null,
    gateup_glm128: ?Function = null, // TF_EXL3_PROMPT_TILE=128: 512-thread 128-member kernels
    down_glm128: ?Function = null,
    down_glm128_b16: ?Function = null,
    gu: Gu = .plain,
    tile: usize = tile, // TF_EXL3_PROMPT_TILE: runGlm's item members, 64 or 128 (the same bytes)
    pub fn resolve(mod: Module) !Kernels {
        const gu_pc = try mod.function("tf_exl3_prompt_gu_glm_pc");
        try gu_pc.allowDynamicShared(pc.shared);
        const w128 = [3]Function{ try mod.function("tf_exl3_prompt_gu_glm128"), try mod.function("tf_exl3_prompt_down_glm128"), try mod.function("tf_exl3_prompt_down_glm128_b16") };
        for (w128) |f| try f.allowDynamicShared(wide.shared);
        return .{
            .rotate = try mod.function("tf_exl3_prompt_rotate"),
            .gateup = try mod.function("tf_exl3_prompt_gu"),
            .down = try mod.function("tf_exl3_prompt_down"),
            .gateup_k6 = try mod.function("tf_exl3_prompt_gu_k6"),
            .down_k6 = try mod.function("tf_exl3_prompt_down_k6"),
            .gateup_m = .{ try mod.function("tf_exl3_prompt_gu_m4"), try mod.function("tf_exl3_prompt_gu_m6"), try mod.function("tf_exl3_prompt_gu_m8") },
            .down_m = .{ try mod.function("tf_exl3_prompt_down_m4"), try mod.function("tf_exl3_prompt_down_m6"), try mod.function("tf_exl3_prompt_down_m8") },
            .gateup_glm = try mod.function("tf_exl3_prompt_gu_glm"),
            .down_glm = try mod.function("tf_exl3_prompt_down_glm"),
            .down_glm_b16 = try mod.function("tf_exl3_prompt_down_glm_b16"),
            .gateup_glm_pc = gu_pc,
            .down_glm_h = try mod.function("tf_exl3_prompt_down_glm_h"),
            .down_glm_h_b16 = try mod.function("tf_exl3_prompt_down_glm_h_b16"),
            .gateup_glm128 = w128[0],
            .down_glm128 = w128[1],
            .down_glm128_b16 = w128[2],
        };
    }
    /// GLM opts into ahead-staged 4-bit prompt kernels (pc and/or tile=128); 3-bit and mixed keep common kernels.
    pub fn runGlm(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize) !void {
        const w = widths(l);
        if (w.gu != 8 or w.d != 8) {
            if (sc.b16) return error.Exl3Shape;
            return k.run(e, router, s, l, x, stride, picks, rows, sc, p, y, skip);
        }
        if (y % @as(u64, if (sc.b16) 8 else 16) != 0 or sc.xd % 8 != 0) return error.Exl3Shape;
        if (k.tile != tile and k.tile != wide.tile) return error.Exl3Shape;
        var tuned = k;
        const use_wide = k.tile == wide.tile;
        const use_pc = k.gu == .pc and l.shared_input; // separate gate and up rotations keep non-pc kernels
        const g: Geometry = if (use_pc) (if (use_wide) pc_wide else pc) else if (use_wide) wide else narrow;
        tuned.gateup = (if (use_pc) k.gateup_glm_pc else if (use_wide) k.gateup_glm128 else k.gateup_glm) orelse return error.Exl3Shape;
        tuned.down = (if (use_wide)
            (if (sc.b16) k.down_glm128_b16 else k.down_glm128)
        else if (use_pc)
            (if (sc.b16) k.down_glm_h_b16 else k.down_glm_h)
        else
            (if (sc.b16) k.down_glm_b16 else k.down_glm)) orelse return error.Exl3Shape;
        var plain = sc;
        plain.b16 = false; // run/runAt refuses b16: only the GLM down kernels chosen here write bf16
        try tuned.runAt(e, router, s, l, x, stride, picks, rows, plain, p, y, skip, g);
    }
    /// `skip` is the shared expert's id, equal to the routed count; its output slot stays owned by the caller.
    pub fn run(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize) !void {
        if (sc.b16) return error.Exl3Shape;
        return k.runAt(e, router, s, l, x, stride, picks, rows, sc, p, y, skip, narrow);
    }
    /// `g`'s items: the plan, the gate/up grid and block, and down's blocks per item.
    fn runAt(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize, g: Geometry) !void {
        if (!eligible(l) or sc.b16 or rows == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        _ = try bytes(l, rows, sc.slots);
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        const count = l.experts + @intFromBool(skip != null);
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pairs = rows * sc.slots;
        const w = widths(l);
        if (g.tile != tile and (w.gu != 8 or w.d != 8)) return error.Exl3Shape;
        try router.route(s, picks, pairs, count, g.tile, p);
        if (l.shared_input) {
            try go(k.rotate, s, .{ rows, l.dims / 128, 1 }, 32, 0, .{ x, i(stride), l.suh_g, sc.xg, i(l.dims) });
        } else {
            var args: launch.Args = .{};
            inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
            try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &args);
        }
        const items = grouped.maxItems(pairs, count, g.tile);
        const gu = .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id };
        if (built(w.gu)) {
            try go(if (w.gu == 6) k.gateup_k6 else k.gateup, s, .{ l.width / 128, items, 1 }, g.threads, g.shared, gu);
        } else for (k.gateup_m, mixed_widths) |f, k2| { // a launch a width the layer has
            if (l.mixed_gu & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.width / 128, items, 1 }, 256, 0, gu ++ .{l.gate_k2});
        }
        const dn = .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id };
        if (built(w.d)) {
            try go(if (w.d == 6) k.down_k6 else k.down, s, .{ l.dims / 256, items * g.halves, 1 }, g.down_threads, g.down_shared, dn);
        } else for (k.down_m, mixed_widths) |f, k2| {
            if (l.mixed_d & @as(u32, 1) << k2 != 0) try go(f, s, .{ l.dims / 256, items, 1 }, 256, 0, dn ++ .{l.down_k2});
        }
    }
};

test "per-projection widths: the group fields, else uniform_k2, and a disagreement unverified" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expectEqual(@as(u32, 8), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    l.uniform_k2 = 0;
    l.uniform_k2_gu = 6;
    l.uniform_k2_d = 8;
    try std.testing.expectEqual(@as(u32, 6), widths(l).gu);
    try std.testing.expectEqual(@as(u32, 8), widths(l).d);
    try std.testing.expect(eligible(l));
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).d);
    try std.testing.expect(!eligible(l));
    l.uniform_k2 = 8;
    l.uniform_k2_d = 0;
    try std.testing.expectEqual(@as(u32, 0), widths(l).gu); // gate/up 6 against every projection 8: unverified
    try std.testing.expect(!eligible(l));
    l.uniform_k2_gu = 8;
    try std.testing.expect(eligible(l));
}

test "mixed widths: 2, 3 and 4 bits an expert take a launch a width; a 5-bit expert or no mask does not" {
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .experts = 9, .dims = 512, .width = 256, .codebook = .mcg };
    try std.testing.expect(!eligible(l));
    l.mixed_gu = 1 << 4 | 1 << 6;
    l.mixed_d = 1 << 4 | 1 << 6 | 1 << 8;
    try std.testing.expect(eligible(l));
    l.mixed_d |= 1 << 10;
    try std.testing.expect(!eligible(l));
    l.mixed_d = 0;
    l.uniform_k2_d = 6;
    try std.testing.expect(eligible(l)); // mixed gate and up, one verified down width
}
