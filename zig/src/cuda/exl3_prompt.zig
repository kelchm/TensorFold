//! The common EXL3 prompt path, after @BobClawblaw's #976 design and MiaAI-Lab's transposed kernels.
const std = @import("std");
const ex = @import("exl3_experts.zig");
const launch = @import("launch.zig");
const grouped = @import("grouped.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const tile = 64;
pub const Scratch = struct { xg: u64, xu: u64, xd: u64, rows: usize, slots: usize };
/// A group's verified half-bit width: its own field, else uniform_k2; 0 when unverified or the two disagree.
fn verified(group: u32, uniform: u32) u32 {
    if (group == 0) return uniform;
    return if (uniform == 0 or uniform == group) group else 0;
}
/// The verified widths of gate/up and of down (0: unverified); the prompt kernels take 4 (2 bits), 6 (3 bits) and 8 (4 bits).
pub fn widths(l: ex.Layer) struct { gu: u32, d: u32 } {
    return .{ .gu = verified(l.uniform_k2_gu, l.uniform_k2), .d = verified(l.uniform_k2_d, l.uniform_k2) };
}
fn built(k2: u32) bool {
    return k2 == 4 or k2 == 6 or k2 == 8;
}
pub fn eligible(l: ex.Layer) bool {
    const w = widths(l);
    const ok_cb = (l.codebook == .mcg and built(w.gu) and built(w.d)) or
        (l.codebook == .mul1 and (w.gu == 4 or w.gu == 5 or w.gu == 8) and (w.d == 4 or w.d == 5 or w.d == 8));
    return ok_cb and l.gu_stride == 0 and l.dims > 0 and l.width > 0 and l.dims % 256 == 0 and l.width % 128 == 0 and (l.act_mode == 0 or l.act_mode == 1);
}
/// Atomic-sy prompt path (3-bit mcg, or 2/2.5/4-bit mul1 down): accumulates weighted routed outputs directly into pre-populated `sy[rows, D]` via column-grouped bit-deterministic atomicAdd.
pub fn canAtomicSy(l: ex.Layer) bool {
    if (!eligible(l)) return false;
    const w = widths(l);
    const ok_down = (l.codebook == .mcg and w.d == 6) or (l.codebook == .mul1 and (w.d == 4 or w.d == 5 or w.d == 8));
    return ok_down and (l.width & 63) == 0 and (l.dims / 128) % 4 == 0;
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
/// Whether the specialized 2.5-bit / 4-bit mul1 non-shared-X interleaved prompt path applies.
pub fn useNsx(l: ex.Layer, slots: usize, has_skip: bool) bool {
    const w = widths(l);
    const ok_gu = w.gu == 5 or (w.gu == 8 and l.dims <= 8192 and expertsFp8TcOn());
    return l.codebook == .mul1 and ok_gu and (w.d == 4 or w.d == 5 or w.d == 8) and !l.shared_input and has_skip and
        slots >= 2 and slots - 1 <= 8 and (l.dims & 127) == 0 and (l.width & 63) == 0 and l.act_mode == 0;
}
fn sizesFor(l: ex.Layer, rows: usize, slots: usize, has_skip: bool) ![3]usize {
    if (!eligible(l) or rows == 0 or slots == 0 or slots > 32 or l.experts == 0 or l.experts > grouped.max_experts) return error.Exl3Shape;
    const pairs = try mul(rows, slots);
    if (pairs > std.math.maxInt(i32) or l.dims > std.math.maxInt(i32) or l.width > std.math.maxInt(i32)) return error.Exl3Shape;
    if (useNsx(l, slots, has_skip)) {
        const routed_pairs = try mul(rows, slots - 1);
        const xgu = try aligned(try mul(try mul(routed_pairs, try mul(2, l.dims)), 2));
        const xd = try aligned(try mul(try mul(routed_pairs, l.width), 2));
        return .{ xgu, 0, xd };
    }
    const rotated = try aligned(try mul(try mul(if (l.shared_input) rows else pairs, l.dims), 2));
    return .{ rotated, if (l.shared_input) 0 else rotated, try aligned(try mul(try mul(pairs, l.width), 2)) };
}
pub fn bytesFor(l: ex.Layer, rows: usize, slots: usize, has_skip: bool) !usize {
    const ns = try sizesFor(l, rows, slots, has_skip);
    var sum: usize = 0;
    for (ns) |n| sum = try add(sum, n);
    return sum;
}
pub fn bytes(l: ex.Layer, rows: usize, slots: usize) !usize {
    return bytesFor(l, rows, slots, false);
}
pub fn scratchFor(base: u64, l: ex.Layer, rows: usize, slots: usize, has_skip: bool) !Scratch {
    const ns = try sizesFor(l, rows, slots, has_skip);
    const total = try bytesFor(l, rows, slots, has_skip);
    _ = std.math.add(u64, base, total) catch return error.Exl3Shape;
    return .{ .xg = base, .xu = if (ns[1] == 0) base else base + ns[0], .xd = base + ns[0] + ns[1], .rows = rows, .slots = slots };
}
pub fn scratch(base: u64, l: ex.Layer, rows: usize, slots: usize) !Scratch {
    return scratchFor(base, l, rows, slots, false);
}
fn goSmem(f: Function, s: Stream, grid: [3]usize, threads: u32, shared: u32, pdl: bool, values: anytype) !void {
    var args: launch.Args = .{};
    inline for (values) |v| args.add(v);
    try launch.launch(f, .{ .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) }, .block = .{ .x = threads }, .shared = shared, .pdl = pdl }, s, &args);
}
fn go(f: Function, s: Stream, grid: [3]usize, threads: u32, pdl: bool, values: anytype) !void {
    return goSmem(f, s, grid, threads, 0, pdl, values);
}
fn i(n: usize) i32 {
    return @intCast(n);
}
var experts_fp8_tc_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
fn expertsFp8TcOn() bool {
    const v = experts_fp8_tc_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const mode: u8 = if (std.c.getenv("TF_GLM_EXPERTS_FP8_TC")) |s|
        (if (s[0] == '0') 1 else 2)
    else
        2;
    experts_fp8_tc_mode.store(mode, .monotonic);
    return mode == 2;
}
var experts_down_fp8_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
fn expertsDownFp8On() bool {
    const v = experts_down_fp8_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const mode: u8 = if (std.c.getenv("TF_GLM_DOWN_FP8")) |s|
        (if (s[0] == '0') 1 else 2)
    else
        2;
    experts_down_fp8_mode.store(mode, .monotonic);
    return mode == 2;
}
var experts_down_fp8_g: std.atomic.Value(u32) = .init(0); // 0=unchecked, 1=default, >1=value+1
fn expertsDownFp8Groups(total_cb: usize, width: usize) usize {
    var v = experts_down_fp8_g.load(.monotonic);
    if (v == 0) {
        const parsed: u32 = if (std.c.getenv("TF_GLM_DOWN_FP8_G")) |s|
            std.fmt.parseInt(u32, std.mem.span(s), 10) catch 0
        else
            0;
        v = if (parsed == 0) 1 else parsed + 1;
        experts_down_fp8_g.store(v, .monotonic);
    }
    if (v > 1) {
        const g: usize = v - 1;
        if (g >= 1 and (total_cb % g) == 0) return g;
    }
    // W >= 1024 (TP=2 GLM-5.3-Flash: 33.5 MiB Xd8 at 4K rows > 24 MiB L2): G=8 avoids 16x Xd8 re-reads (-15 ms/4K, -18 ms/2K).
    if (width >= 1024 and (total_cb % 8) == 0) return 8;
    if ((total_cb % 16) == 0) return 16;
    if ((total_cb % 8) == 0) return 8;
    return 1;
}

pub const Kernels = struct {
    rotate: Function,
    gateup: Function, // 4-bit gate and up
    down: Function, // 4-bit down
    gateup_k6: Function, // 3-bit gate and up, gateup's arguments
    down_k6: Function, // 3-bit down, down's arguments
    down_k6_m1: Function, // 3-bit down (128 cols/CTA, MT_W=1, TBK=64)
    down_k6_m1_atomic: Function, // 3-bit down column-grouped FP32 atomicAdd directly into sy (skips 8-slot ey)
    gateup_k4: Function, // 2-bit gate and up, gateup's arguments (49.2 KiB dynamic SMEM)
    gateup_k4_shx: Function, // specialized 2-bit shared-X gate/up (K%64==0, act_mode=0, limit=0, optional contig Xd)
    down_k4: Function, // 2-bit down, down's arguments
    gateup_k4_mul1: Function, // 2-bit mul1 gate and up (49.2 KiB dynamic SMEM)
    down_k4_mul1: Function, // 2-bit mul1 down
    down_k4_m1_mul1: Function, // 2-bit mul1 down (128 cols/CTA, MT_W=1, TBK=64)
    down_k4_m1_atomic_mul1: Function, // 2-bit mul1 down column-grouped atomicAdd directly into sy
    gateup_k5_mul1: Function, // 2.5-bit mul1 gate and up (49.2 KiB dynamic SMEM)
    gateup_k5_mul1_nsx: Function, // specialized 2.5-bit mul1 non-shared-X interleaved gate/up (TBK=32, ST=4, contig Xd)
    gateup_k5_mul1_nsx_fp8: Function, // sm_121 FP8 Tensor Core (QMMA.16832) 2.5-bit mul1 non-shared-X gate/up
    gateup_k5_mul1_nsx_fp8_xd8: Function, // same, emitting k16-permuted FP8 Xd8 + per-128-block Xd_sc
    invert_members: Function, // pos[members[first + i]] = first + i for interleaved Xgu scatter
    rot_in_interleaved: Function, // row-grouped interleaved Xgu[pos[p], 2, K] rotation
    rot_in_interleaved_fp8: Function, // single-pass k16-permuted FP8 interleaved Xgu8[pos[p], 2, K] + Xgu_sc rotation
    rot_in_interleaved_fp8_1r: Function, // 1-CTA-per-row K=4096 FP8 interleaved rotation (64 regs, 4 CTAs/SM)
    down_k5_mul1: Function, // 2.5-bit mul1 down
    down_k5_m1_mul1: Function, // 2.5-bit mul1 down (128 cols/CTA, MT_W=1, TBK=64)
    down_k5_m1_atomic_mul1: Function, // 2.5-bit mul1 down column-grouped atomicAdd directly into sy
    down_k5_m1_atomic_mul1_fp8: Function, // sm_121 FP8 Tensor Core (QMMA.16832) 2.5-bit mul1 down (128 cols/CTA, 128-K fused scale, G=16)
    down_k5_m2_atomic_mul1: Function, // 2.5-bit mul1 down (256 cols/CTA, TMT=2, TBK=64, ST=3, G=8 L2-tiled sy_i32)
    gateup_k8_mul1: Function, // 4-bit mul1 gate and up fallback
    gateup_k8_mul1_nsx_fp8: Function, // sm_121 FP8 Tensor Core (QMMA.16832) 4-bit mul1 non-shared-X gate/up (49.2 KiB dyn SMEM)
    gateup_k8_mul1_nsx_fp8_xd8: Function, // same, emitting k16-permuted FP8 Xd8 + per-128-block Xd_sc
    down_k8_mul1: Function, // 4-bit mul1 down fallback
    down_k8_m1_mul1: Function, // 4-bit mul1 down (128 cols/CTA, MT_W=1, TBK=64, ST=3)
    down_k8_m1_atomic_mul1: Function, // 4-bit mul1 down column-grouped atomicAdd directly into sy
    down_k8_m1_atomic_mul1_fp8: Function, // sm_121 FP8 Tensor Core (QMMA.16832) 4-bit mul1 down (128 cols/CTA, 128-K fused scale, ST=4)
    pub fn resolve(mod: Module) !Kernels {
        const gu_k4 = try mod.function("tf_exl3_prompt_gu_k4");
        try gu_k4.allowDynamicShared(49152);
        const gu_k4_shx = try mod.function("tf_exl3_prompt_gu_k4_shx");
        try gu_k4_shx.allowDynamicShared(49152);
        const gu_k4_mul1 = try mod.function("tf_exl3_prompt_gu_k4_mul1");
        try gu_k4_mul1.allowDynamicShared(49152);
        const gu_k5_mul1 = try mod.function("tf_exl3_prompt_gu_k5_mul1");
        try gu_k5_mul1.allowDynamicShared(49152);
        const gu_k8_mul1_nsx_fp8 = try mod.function("tf_exl3_prompt_gu_k8_mul1_nsx_fp8");
        try gu_k8_mul1_nsx_fp8.allowDynamicShared(49152);
        const gu_k8_mul1_nsx_fp8_xd8 = try mod.function("tf_exl3_prompt_gu_k8_mul1_nsx_fp8_xd8");
        try gu_k8_mul1_nsx_fp8_xd8.allowDynamicShared(49152);
        return .{
            .rotate = try mod.function("tf_exl3_prompt_rotate"),
            .gateup = try mod.function("tf_exl3_prompt_gu"),
            .down = try mod.function("tf_exl3_prompt_down"),
            .gateup_k6 = try mod.function("tf_exl3_prompt_gu_k6"),
            .down_k6 = try mod.function("tf_exl3_prompt_down_k6"),
            .down_k6_m1 = try mod.function("tf_exl3_prompt_down_k6_m1"),
            .down_k6_m1_atomic = try mod.function("tf_exl3_prompt_down_k6_m1_atomic"),
            .gateup_k4 = gu_k4,
            .gateup_k4_shx = gu_k4_shx,
            .down_k4 = try mod.function("tf_exl3_prompt_down_k4"),
            .gateup_k4_mul1 = gu_k4_mul1,
            .down_k4_mul1 = try mod.function("tf_exl3_prompt_down_k4_mul1"),
            .down_k4_m1_mul1 = try mod.function("tf_exl3_prompt_down_k4_m1_mul1"),
            .down_k4_m1_atomic_mul1 = try mod.function("tf_exl3_prompt_down_k4_m1_atomic_mul1"),
            .gateup_k5_mul1 = gu_k5_mul1,
            .gateup_k5_mul1_nsx = try mod.function("tf_exl3_prompt_gu_k5_mul1_nsx"),
            .gateup_k5_mul1_nsx_fp8 = try mod.function("tf_exl3_prompt_gu_k5_mul1_nsx_fp8"),
            .gateup_k5_mul1_nsx_fp8_xd8 = try mod.function("tf_exl3_prompt_gu_k5_mul1_nsx_fp8_xd8"),
            .invert_members = try mod.function("tf_exl3_prompt_invert_members"),
            .rot_in_interleaved = try mod.function("tf_exl3_prompt_rot_in_interleaved"),
            .rot_in_interleaved_fp8 = try mod.function("tf_exl3_prompt_rot_in_interleaved_fp8"),
            .rot_in_interleaved_fp8_1r = try mod.function("tf_exl3_prompt_rot_in_interleaved_fp8_1r"),
            .down_k5_mul1 = try mod.function("tf_exl3_prompt_down_k5_mul1"),
            .down_k5_m1_mul1 = try mod.function("tf_exl3_prompt_down_k5_m1_mul1"),
            .down_k5_m1_atomic_mul1 = try mod.function("tf_exl3_prompt_down_k5_m1_atomic_mul1"),
            .down_k5_m1_atomic_mul1_fp8 = try mod.function("tf_exl3_prompt_down_k5_m1_atomic_mul1_fp8"),
            .down_k5_m2_atomic_mul1 = try mod.function("tf_exl3_prompt_down_k5_m2_atomic_mul1"),
            .gateup_k8_mul1 = try mod.function("tf_exl3_prompt_gu_k8_mul1"),
            .gateup_k8_mul1_nsx_fp8 = gu_k8_mul1_nsx_fp8,
            .gateup_k8_mul1_nsx_fp8_xd8 = gu_k8_mul1_nsx_fp8_xd8,
            .down_k8_mul1 = try mod.function("tf_exl3_prompt_down_k8_mul1"),
            .down_k8_m1_mul1 = try mod.function("tf_exl3_prompt_down_k8_m1_mul1"),
            .down_k8_m1_atomic_mul1 = try mod.function("tf_exl3_prompt_down_k8_m1_atomic_mul1"),
            .down_k8_m1_atomic_mul1_fp8 = try mod.function("tf_exl3_prompt_down_k8_m1_atomic_mul1_fp8"),
        };
    }
    /// `skip` is the shared expert's id, equal to the routed count; its output slot stays owned by the caller.
    pub fn run(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, rows: usize, sc: Scratch, p: grouped.Plan, y: u64, skip: ?usize) !void {
        if (!eligible(l) or rows == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        // Skip routing dummy shared-expert pairs (e == l.experts): plan_rank/scatter ignore e >= E, saving 64K+ dummy CTAs/chunk.
        const skip_shared = skip != null and skip.? == l.experts;
        _ = try bytesFor(l, rows, sc.slots, skip_shared);
        const route_count = if (skip_shared) l.experts else (l.experts + @intFromBool(skip != null));
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pairs = rows * sc.slots;
        const routed_pairs = if (skip_shared) rows * (sc.slots - 1) else pairs;
        const w = widths(l);
        try router.route(s, picks, pairs, route_count, tile, p);
        const items = grouped.maxItems(routed_pairs, route_count, tile);
        const use_nsx = useNsx(l, sc.slots, skip_shared);
        const use_fp8_gu = use_nsx and (w.gu == 8 or rows >= 128) and l.dims <= 8192 and expertsFp8TcOn();
        const xgu_sc_ptr: u64 = if (use_fp8_gu) sc.xg + try aligned(routed_pairs * 2 * l.dims) else 0;
        if (use_fp8_gu) {
            try go(k.invert_members, s, .{ items, 1, 1 }, 64, e.pdl, .{ p.items, p.counts, p.members, p.rank });
            if (l.dims == 4096) {
                try go(k.rot_in_interleaved_fp8_1r, s, .{ rows, 1, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, xgu_sc_ptr, i(l.dims), i(sc.slots - 1), i(l.experts) });
            } else {
                try go(k.rot_in_interleaved_fp8, s, .{ sc.slots - 1, rows, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, xgu_sc_ptr, i(l.dims), i(sc.slots - 1), i(l.experts) });
            }
        } else if (use_nsx) {
            try go(k.invert_members, s, .{ items, 1, 1 }, 64, e.pdl, .{ p.items, p.counts, p.members, p.rank });
            try go(k.rot_in_interleaved, s, .{ l.dims / 128, rows, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, i(l.dims), i(sc.slots - 1), i(l.experts) });
        } else if (l.shared_input) {
            try go(k.rotate, s, .{ rows, l.dims / 128, 1 }, 32, e.pdl, .{ x, i(stride), l.suh_g, sc.xg, i(l.dims) });
        } else {
            var args: launch.Args = .{};
            inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
            try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &args);
        }
        const gu_smem: u32 = if (w.gu == 4 or (l.codebook == .mul1 and w.gu == 5)) 49152 else 0;
        const use_shx = l.codebook == .mcg and w.gu == 4 and l.shared_input and (l.dims & 63) == 0 and l.limit == 0.0 and l.act_mode == 0;
        const use_m1 = ((l.codebook == .mcg and w.d == 6) or (l.codebook == .mul1 and (w.d == 4 or w.d == 5 or w.d == 8))) and (l.width & 63) == 0;
        const contig_xd: i32 = if ((use_shx or use_nsx) and use_m1) 1 else 0;
        if (use_fp8_gu) {
            if (w.gu == 8) {
                try goSmem(k.gateup_k8_mul1_nsx_fp8, s, .{ l.width / 128, items, 1 }, 256, 49152, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            } else {
                try go(k.gateup_k5_mul1_nsx_fp8, s, .{ l.width / 128, items, 1 }, 256, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            }
        } else if (use_nsx) {
            try go(k.gateup_k5_mul1_nsx, s, .{ l.width / 128, items, 1 }, 256, e.pdl, .{ sc.xg, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
        } else if (use_shx) {
            try goSmem(k.gateup_k4_shx, s, .{ l.width / 128, items, 1 }, 256, gu_smem, e.pdl, .{ sc.xg, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(sc.slots), skip_id, contig_xd });
        } else {
            const gu_fn = if (l.codebook == .mul1) (if (w.gu == 8) k.gateup_k8_mul1 else if (w.gu == 5) k.gateup_k5_mul1 else k.gateup_k4_mul1) else if (w.gu == 4) k.gateup_k4 else if (w.gu == 6) k.gateup_k6 else k.gateup;
            try goSmem(gu_fn, s, .{ l.width / 128, items, 1 }, 256, gu_smem, e.pdl, .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id });
        }
        if (use_m1) {
            const dn_m1_fn = if (l.codebook == .mul1) (if (w.d == 8) k.down_k8_m1_mul1 else if (w.d == 5) k.down_k5_m1_mul1 else k.down_k4_m1_mul1) else k.down_k6_m1;
            try go(dn_m1_fn, s, .{ l.dims / 128, items, 1 }, 256, e.pdl, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id, contig_xd });
        } else {
            const dn_fn = if (l.codebook == .mul1) (if (w.d == 8) k.down_k8_mul1 else if (w.d == 5) k.down_k5_mul1 else k.down_k4_mul1) else if (w.d == 4) k.down_k4 else if (w.d == 6) k.down_k6 else k.down;
            try go(dn_fn, s, .{ l.dims / 256, items, 1 }, 256, e.pdl, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, y, i(l.width), i(l.dims), skip_id });
        }
    }

    pub fn runAtomicSy(k: Kernels, e: *const ex.Experts, router: grouped.Router, s: Stream, l: ex.Layer, x: u64, stride: usize, picks: u64, wts: u64, rows: usize, sc: Scratch, p: grouped.Plan, sy: u64, skip: ?usize, zero_sy: bool) !void {
        if (!canAtomicSy(l) or rows == 0 or rows > sc.rows or stride < l.dims or stride > std.math.maxInt(i32)) return error.Exl3Shape;
        if (skip) |id| if (id != l.experts or l.experts == grouped.max_experts) return error.Exl3Shape;
        const skip_shared = skip != null and skip.? == l.experts;
        _ = try bytesFor(l, rows, sc.slots, skip_shared);
        const route_count = if (skip_shared) l.experts else (l.experts + @intFromBool(skip != null));
        const skip_id: i32 = if (skip) |id| i(id) else -1;
        const pairs = rows * sc.slots;
        const routed_pairs = if (skip_shared) rows * (sc.slots - 1) else pairs;
        const w = widths(l);
        try router.route(s, picks, pairs, route_count, tile, p);
        const items = grouped.maxItems(routed_pairs, route_count, tile);
        const use_nsx = useNsx(l, sc.slots, skip_shared);
        const use_fp8_gu = use_nsx and (w.gu == 8 or rows >= 128) and l.dims <= 8192 and expertsFp8TcOn();
        const xgu_sc_ptr: u64 = if (use_fp8_gu) sc.xg + try aligned(routed_pairs * 2 * l.dims) else 0;
        if (use_fp8_gu) {
            try go(k.invert_members, s, .{ items, 1, 1 }, 64, e.pdl, .{ p.items, p.counts, p.members, p.rank });
            if (l.dims == 4096) {
                try go(k.rot_in_interleaved_fp8_1r, s, .{ rows, 1, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, xgu_sc_ptr, i(l.dims), i(sc.slots - 1), i(l.experts) });
            } else {
                try go(k.rot_in_interleaved_fp8, s, .{ sc.slots - 1, rows, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, xgu_sc_ptr, i(l.dims), i(sc.slots - 1), i(l.experts) });
            }
        } else if (use_nsx) {
            try go(k.invert_members, s, .{ items, 1, 1 }, 64, e.pdl, .{ p.items, p.counts, p.members, p.rank });
            try go(k.rot_in_interleaved, s, .{ l.dims / 128, rows, 1 }, 256, e.pdl, .{ x, i(stride), picks, i(sc.slots), p.rank, l.suh_g, l.suh_u, sc.xg, i(l.dims), i(sc.slots - 1), i(l.experts) });
        } else if (l.shared_input) {
            try go(k.rotate, s, .{ rows, l.dims / 128, 1 }, 32, e.pdl, .{ x, i(stride), l.suh_g, sc.xg, i(l.dims) });
        } else {
            var args: launch.Args = .{};
            inline for (.{ x, i(stride), @as(i32, @backingInt(ex.DType.bf16)), picks, l.suh_g, l.suh_u, sc.xg, sc.xu, i(l.dims), i(sc.slots), i(l.experts) }) |v| args.add(v);
            try launch.launch(e.rot_in, .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(l.dims / 128), .z = 2 }, .block = .{ .x = 32 } }, s, &args);
        }
        const gu_smem: u32 = if (w.gu == 4 or (l.codebook == .mul1 and w.gu == 5)) 49152 else 0;
        const use_shx = l.codebook == .mcg and w.gu == 4 and l.shared_input and (l.dims & 63) == 0 and l.limit == 0.0 and l.act_mode == 0;
        const contig_xd: i32 = if (use_shx or use_nsx) 1 else 0;
        const use_fp8_down = use_fp8_gu and l.codebook == .mul1 and (w.d == 5 or w.d == 8) and l.width <= 1024 and rows >= 1024 and (l.dims % 128) == 0 and (l.width % 128) == 0 and contig_xd == 1 and expertsDownFp8On();
        const xd_sc_ptr: u64 = if (use_fp8_down) sc.xd + try aligned(routed_pairs * l.width) else 0;
        if (use_fp8_down) {
            if (w.gu == 8) {
                try goSmem(k.gateup_k8_mul1_nsx_fp8_xd8, s, .{ l.width / 128, items, 1 }, 256, 49152, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, xd_sc_ptr, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            } else {
                try go(k.gateup_k5_mul1_nsx_fp8_xd8, s, .{ l.width / 128, items, 1 }, 256, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, xd_sc_ptr, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            }
        } else if (use_fp8_gu) {
            if (w.gu == 8) {
                try goSmem(k.gateup_k8_mul1_nsx_fp8, s, .{ l.width / 128, items, 1 }, 256, 49152, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            } else {
                try go(k.gateup_k5_mul1_nsx_fp8, s, .{ l.width / 128, items, 1 }, 256, e.pdl, .{ sc.xg, xgu_sc_ptr, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
            }
        } else if (use_nsx) {
            try go(k.gateup_k5_mul1_nsx, s, .{ l.width / 128, items, 1 }, 256, e.pdl, .{ sc.xg, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), l.limit, skip_id, contig_xd });
        } else if (use_shx) {
            try goSmem(k.gateup_k4_shx, s, .{ l.width / 128, items, 1 }, 256, gu_smem, e.pdl, .{ sc.xg, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(sc.slots), skip_id, contig_xd });
        } else {
            const gu_fn = if (l.codebook == .mul1) (if (w.gu == 8) k.gateup_k8_mul1 else if (w.gu == 5) k.gateup_k5_mul1 else k.gateup_k4_mul1) else if (w.gu == 4) k.gateup_k4 else if (w.gu == 6) k.gateup_k6 else k.gateup;
            try goSmem(gu_fn, s, .{ l.width / 128, items, 1 }, 256, gu_smem, e.pdl, .{ sc.xg, sc.xu, l.gate, l.up, p.items, p.counts, p.members, l.svh_g, l.svh_u, l.suh_d, sc.xd, i(l.dims), i(l.width), i(if (l.shared_input) sc.slots else 1), l.limit, l.act_mode, skip_id });
        }
        if (zero_sy) try s.d.check(s.d.api.cuMemsetD32Async(sy, 0, rows * l.dims, s.handle), "cuMemsetD32Async");
        if (use_fp8_down) {
            const total_cb = l.dims / 128;
            const groups: usize = expertsDownFp8Groups(total_cb, l.width);
            const cb_per_g: usize = total_cb / groups;
            const dn_fp8_fn = if (w.d == 8) k.down_k8_m1_atomic_mul1_fp8 else k.down_k5_m1_atomic_mul1_fp8;
            try go(dn_fp8_fn, s, .{ cb_per_g, items, groups }, 256, e.pdl, .{ sc.xd, xd_sc_ptr, l.down, p.items, p.counts, p.members, l.svh_d, wts, sy, i(l.width), i(l.dims), i(sc.slots), i(cb_per_g), skip_id, contig_xd });
        } else if (l.codebook == .mul1 and w.d == 5 and (l.dims % 256) == 0) {
            const total_cb2 = l.dims / 256;
            // TP=1 (width=1536): G=1 avoids 8x Xd DRAM re-reads at rows=4096.
            // TP>=2 (width<=1024): half-size Xd stays L2-hot, so G=8 cuts atomic contention & improves tile reuse (-35 ms/2K, bit-exact).
            const groups: usize = if (l.width <= 1024 and rows >= 1024 and (total_cb2 % 8) == 0) 8 else 1;
            const cb2_per_g: usize = total_cb2 / groups;
            try go(k.down_k5_m2_atomic_mul1, s, .{ cb2_per_g, items, groups }, 256, e.pdl, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, wts, sy, i(l.width), i(l.dims), i(sc.slots), i(cb2_per_g), skip_id, contig_xd });
        } else {
            const groups: usize = if (l.codebook == .mul1) 1 else if (rows > 2048) 4 else if (rows > 1024) 2 else 1;
            const cb_per_g: usize = (l.dims / 128) / groups;
            const dn_atomic_fn = if (l.codebook == .mul1) (if (w.d == 8) k.down_k8_m1_atomic_mul1 else if (w.d == 5) k.down_k5_m1_atomic_mul1 else k.down_k4_m1_atomic_mul1) else k.down_k6_m1_atomic;
            try go(dn_atomic_fn, s, .{ cb_per_g, items, groups }, 256, e.pdl, .{ sc.xd, l.down, p.items, p.counts, p.members, l.svh_d, wts, sy, i(l.width), i(l.dims), i(sc.slots), i(cb_per_g), skip_id, contig_xd });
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
