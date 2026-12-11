//! The EXL3 routed experts (exl3/experts.cu's device code): the group, the grouped GEMMs, the epilogues.
const std = @import("std");
const driver = @import("driver.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const exl3 = @import("exl3.zig");
const Driver = driver.Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const DType = exl3.DType;
pub const Codebook = exl3.Codebook;
pub const prompt = @import("exl3_prompt.zig");

/// One layer's routed experts (experts.py's Exl3RoutedExperts): per-expert trellis pointers, stacked scales, the clamp.
pub const Layer = struct {
    gate: u64, // int64 [E], one trellis pointer per expert
    up: u64,
    down: u64,
    gate_k2: u64, // int32 [E], half-bits a value (2 * bits)
    up_k2: u64,
    down_k2: u64,
    suh_g: u64, // fp16 [E, D]
    suh_u: u64,
    svh_g: u64, // fp16 [E, I]
    svh_u: u64,
    suh_d: u64, // fp16 [E, I]
    svh_d: u64, // fp16 [E, D]
    experts: usize, // E
    dims: usize, // D (model width)
    width: usize, // I (expert width)
    codebook: Codebook,
    uniform_k2: u32 = 0, // nonzero only when the loader verified this half-bit width for every projection
    uniform_k2_gu: u32 = 0, // nonzero when the loader verified this half-bit width for every gate and up matrix
    uniform_k2_d: u32 = 0, // nonzero when the loader verified this half-bit width for every down matrix
    shared_input: bool = false, // the loader verified identical gate/up input scales across every expert
    gu_stride: usize = 0, // gate/up trellis row stride in tiles (0: contiguous per projection)
    limit: f32 = 0, // the SwiGLU clamp (0: none)
    act_mode: i32 = 0, // 0: GLM's bf16 roundings (the route RED-SNOW runs), 1: fp32, 2: SwiGLU-OAI (Grouped only)
    alpha: f32 = 0, // SwiGLU-OAI's sigmoid scale (act_mode 2)
};

/// What one projection launches (experts.py default_config): the 8-tile 4-warp K splits, shape-fixed; n % 128 required.
pub fn plan(k: usize, n: usize, gateup: bool) !u32 {
    const cands = [_]usize{ if (gateup) 4 else 1, 2, 1 };
    for (cands) |sk| {
        if (k % (16 * sk * 4) == 0 and n % 128 == 0) return @intCast(sk);
    }
    return error.TileNotBuilt;
}

/// One call's buffers (exl3/experts.py Scratch), laid out in scratch()'s order, each 256-byte aligned.
pub const Scratch = struct {
    xg: u64, // fp16 [P, D], the rotated gate inputs
    xu: u64, // fp16 [P, D], the rotated up inputs
    xd: u64, // fp16 [P, I], the rotated gate and up outputs (the down inputs)
    z: u64, // fp32, gate and up write 2 * sk_gu * P * I partials, down sk_d * P * D
    y: u64, // fp32 [P, D], the per-slot outputs
    ids: u64, // int32 [min(P, E)], distinct routed experts in id order
    count: u64, // int32 [1]
    members: u64, // int32 [min(P, E), rows], row * 32 + slot, -1 after the last member
    rows: usize, // the row capacity the buffers hold
    slots: usize, // slots a row, at most 32
};

/// The byte size of the scratch buffers for a layer and row capacity, or error.TileNotBuilt when plan() fails.
pub fn scratchBytes(l: Layer, rows: usize, slots: usize) !usize {
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const p = rows * slots;
    const maxu = @min(p, l.experts);
    return align256(p * l.dims * 2) + align256(p * l.dims * 2) + align256(p * l.width * 2) +
        align256(@max(2 * g_sk * l.width, d_sk * l.dims) * p * 4) + align256(p * l.dims * 4) +
        align256(maxu * 4) + 256 + align256(maxu * rows * 4);
}

fn align256(n: usize) usize {
    return (n + 255) / 256 * 256;
}

/// The pointers into one allocation of scratchBytes(), or error.TileNotBuilt when plan() fails.
pub fn scratch(base: u64, l: Layer, rows: usize, slots: usize) !Scratch {
    const p = rows * slots;
    const g_sk = try plan(l.dims, l.width, true);
    const d_sk = try plan(l.width, l.dims, false);
    const maxu = @min(p, l.experts);
    var at = base;
    const take = struct {
        fn f(a: *u64, bytes: usize) u64 {
            const r = a.*;
            a.* = r + align256(bytes);
            return r;
        }
    }.f;
    const xg = take(&at, p * l.dims * 2);
    const xu = take(&at, p * l.dims * 2);
    const xd = take(&at, p * l.width * 2);
    const z = take(&at, @max(2 * g_sk * l.width, d_sk * l.dims) * p * 4);
    const y = take(&at, p * l.dims * 4);
    const ids = take(&at, maxu * 4);
    const count = take(&at, 4);
    const members = take(&at, maxu * rows * 4);
    return .{ .xg = xg, .xu = xu, .xd = xd, .z = z, .y = y, .ids = ids, .count = count, .members = members, .rows = rows, .slots = slots };
}

/// The loaded kernels.
pub const Experts = struct {
    mod: Module,
    group: Function,
    rot_in: Function,
    rot_in_strided: Function = undefined,
    dequant_bf16: Function = undefined,
    grouped: [3]Function, // one per codebook
    grouped_mcg_k4: Function = undefined, // specialized mcg 2-bit with xdiv (MR=16)
    grouped_mcg_k6: Function = undefined, // specialized mcg 3-bit with xdiv (MR=16)
    grouped_mcg_k8: Function = undefined, // specialized mcg 4-bit with xdiv (MR=16)
    grouped_mcg_k4_m8: Function = undefined, // specialized mcg 2-bit with xdiv (MR=8, rows<=8)
    grouped_mcg_k6_m8: Function = undefined, // specialized mcg 3-bit with xdiv (MR=8, rows<=8)
    grouped_mcg_k8_m8: Function = undefined, // specialized mcg 4-bit with xdiv (MR=8, rows<=8)
    grouped_mcg_k4_down: Function = undefined, // fused down epilogue (sk==1, MR=16)
    grouped_mcg_k6_down: Function = undefined,
    grouped_mcg_k8_down: Function = undefined,
    grouped_mcg_k4_m8_down: Function = undefined, // fused down epilogue (sk==1, MR=8)
    grouped_mcg_k6_m8_down: Function = undefined,
    grouped_mcg_k8_m8_down: Function = undefined,
    grouped_mul1_k4: Function = undefined, // specialized mul1 2-bit with xdiv (MR=16)
    grouped_mul1_k4_m8: Function = undefined, // specialized mul1 2-bit with xdiv (MR=8, rows<=8)
    grouped_mul1_k4_down: Function = undefined, // fused down epilogue (sk==1, MR=16)
    grouped_mul1_k4_m8_down: Function = undefined, // fused down epilogue (sk==1, MR=8)
    grouped_mul1_k5: Function = undefined, // specialized mul1 2.5-bit with xdiv (MR=16)
    grouped_mul1_k5_m8: Function = undefined, // specialized mul1 2.5-bit with xdiv (MR=8, rows<=8)
    grouped_mul1_k5_down: Function = undefined, // fused down epilogue (sk==1, MR=16)
    grouped_mul1_k5_m8_down: Function = undefined, // fused down epilogue (sk==1, MR=8)
    grouped_mul1_k8: Function = undefined, // specialized mul1 4-bit with xdiv (MR=16)
    grouped_mul1_k8_m8: Function = undefined, // specialized mul1 4-bit with xdiv (MR=8, rows<=8)
    grouped_mul1_k8_down: Function = undefined, // fused down epilogue (sk==1, MR=16)
    grouped_mul1_k8_m8_down: Function = undefined, // fused down epilogue (sk==1, MR=8)
    gateup_sk_env: u32 = 0, // TF_EXL3_GATEUP_SK override (0: auto)
    pdl: bool = false, // dependent launches for specialized/strided EXL3 kernels
    group_bm_on: bool = true, // TF_EXL3_GROUP_BM: O(1) bitmask grouping for E<=320, rows*slots<=256
    group_bm: Function = undefined,
    group_strided: Function = undefined,
    group_strided_bm: Function = undefined,
    gateup_strided: Function = undefined,
    down_slots_strided: Function = undefined,
    gateup: Function,
    down_combine: Function,
    prompt: prompt.Kernels = undefined,
    plan_rotate: Function = undefined,
    plan_finish: Function = undefined,
    plan_finish_after: Function = undefined, // the same, the clamp on silu's output (experts.Layer.after: Ling)

    pub fn load(d: *const Driver) !Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var e: Experts = .{
            .mod = try Module.load(d, kernels.exl3_experts),
            .group = undefined,
            .rot_in = undefined,
            .grouped = undefined,
            .gateup = undefined,
            .down_combine = undefined,
        };
        errdefer e.mod.unload();
        e.prompt = try prompt.Kernels.resolve(e.mod);
        e.plan_rotate = try e.mod.function("tf_exl3_plan_rotate");
        e.plan_finish = try e.mod.function("tf_exl3_plan_finish");
        e.plan_finish_after = try e.mod.function("tf_exl3_plan_finish_after");
        e.group = try e.mod.function("tf_exl3_group");
        try e.group.allowDynamicShared(64 * 1024);
        e.rot_in = try e.mod.function("tf_exl3_experts_rot_in");
        e.rot_in_strided = try e.mod.function("tf_exl3_experts_rot_in_strided");
        e.dequant_bf16 = try e.mod.function("tf_exl3_dequant_bf16");
        try e.dequant_bf16.allowDynamicShared(66048);
        e.grouped = .{
            try e.mod.function("tf_exl3_grouped_0"),
            try e.mod.function("tf_exl3_grouped_1"),
            try e.mod.function("tf_exl3_grouped_2"),
        };
        e.grouped_mcg_k4 = try e.mod.function("tf_exl3_grouped_1_k4");
        e.grouped_mcg_k6 = try e.mod.function("tf_exl3_grouped_1_k6");
        e.grouped_mcg_k8 = try e.mod.function("tf_exl3_grouped_1_k8");
        e.grouped_mcg_k4_m8 = try e.mod.function("tf_exl3_grouped_1_k4_m8");
        e.grouped_mcg_k6_m8 = try e.mod.function("tf_exl3_grouped_1_k6_m8");
        e.grouped_mcg_k8_m8 = try e.mod.function("tf_exl3_grouped_1_k8_m8");
        e.grouped_mcg_k4_down = try e.mod.function("tf_exl3_grouped_1_k4_down");
        e.grouped_mcg_k6_down = try e.mod.function("tf_exl3_grouped_1_k6_down");
        e.grouped_mcg_k8_down = try e.mod.function("tf_exl3_grouped_1_k8_down");
        e.grouped_mcg_k4_m8_down = try e.mod.function("tf_exl3_grouped_1_k4_m8_down");
        e.grouped_mcg_k6_m8_down = try e.mod.function("tf_exl3_grouped_1_k6_m8_down");
        e.grouped_mcg_k8_m8_down = try e.mod.function("tf_exl3_grouped_1_k8_m8_down");
        e.grouped_mul1_k4 = try e.mod.function("tf_exl3_grouped_2_k4");
        e.grouped_mul1_k4_m8 = try e.mod.function("tf_exl3_grouped_2_k4_m8");
        e.grouped_mul1_k4_down = try e.mod.function("tf_exl3_grouped_2_k4_down");
        e.grouped_mul1_k4_m8_down = try e.mod.function("tf_exl3_grouped_2_k4_m8_down");
        e.grouped_mul1_k5 = try e.mod.function("tf_exl3_grouped_2_k5");
        e.grouped_mul1_k5_m8 = try e.mod.function("tf_exl3_grouped_2_k5_m8");
        e.grouped_mul1_k5_down = try e.mod.function("tf_exl3_grouped_2_k5_down");
        e.grouped_mul1_k5_m8_down = try e.mod.function("tf_exl3_grouped_2_k5_m8_down");
        e.grouped_mul1_k8 = try e.mod.function("tf_exl3_grouped_2_k8");
        e.grouped_mul1_k8_m8 = try e.mod.function("tf_exl3_grouped_2_k8_m8");
        e.grouped_mul1_k8_down = try e.mod.function("tf_exl3_grouped_2_k8_down");
        e.grouped_mul1_k8_m8_down = try e.mod.function("tf_exl3_grouped_2_k8_m8_down");
        if (std.c.getenv("TF_EXL3_GATEUP_SK")) |raw| {
            const v = std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0;
            if (v == 1 or v == 2 or v == 4) e.gateup_sk_env = v;
        }
        e.gateup = try e.mod.function("tf_exl3_gateup_epilogue");
        e.down_combine = try e.mod.function("tf_exl3_down_combine");
        e.group_bm = try e.mod.function("tf_exl3_group_bm");
        e.group_strided = try e.mod.function("tf_exl3_group_strided");
        try e.group_strided.allowDynamicShared(64 * 1024);
        e.group_strided_bm = try e.mod.function("tf_exl3_group_strided_bm");
        e.gateup_strided = try e.mod.function("tf_exl3_gateup_epilogue_strided");
        e.down_slots_strided = try e.mod.function("tf_exl3_down_slots_strided");
        e.pdl = if (std.c.getenv("TF_GLM_PDL")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
        e.group_bm_on = if (std.c.getenv("TF_EXL3_GROUP_BM")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
        return e;
    }

    pub fn unload(e: *Experts) void {
        e.mod.unload();
    }

    /// Dequantize a slice [row_lo, row_hi) x [col_lo, col_hi) of an EXL3 matrix (shape K x N in trellis) to BF16 [N, K] row-major.
    pub fn dequantBf16(
        e: *const Experts,
        s: Stream,
        trellis: u64,
        suh: u64,
        svh: u64,
        out: u64,
        k: usize,
        n: usize,
        k2: u32,
        cb: Codebook,
        row_lo: usize,
        row_hi: usize,
        col_lo: usize,
        col_hi: usize,
        out_stride: usize,
    ) !void {
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or row_lo >= row_hi or row_hi > n or col_lo >= col_hi or col_hi > k or out_stride < col_hi - col_lo) {
            return error.BadExl3Dequant;
        }
        const blk_k_count = ((col_hi - 1) >> 7) - (col_lo >> 7) + 1;
        const blk_n_count = ((row_hi - 1) >> 7) - (row_lo >> 7) + 1;
        var a: launch_.Args = .{};
        a.add(trellis);
        a.add(suh);
        a.add(svh);
        a.add(out);
        a.add(@as(i32, @intCast(k)));
        a.add(@as(i32, @intCast(n)));
        a.add(@as(i32, @intCast(k2)));
        a.add(@as(i32, @backingInt(cb)));
        a.add(@as(i32, @intCast(row_lo)));
        a.add(@as(i32, @intCast(row_hi)));
        a.add(@as(i32, @intCast(col_lo)));
        a.add(@as(i32, @intCast(col_hi)));
        a.add(@as(i32, @intCast(out_stride)));
        try launch_.launch(
            e.dequant_bf16,
            .{ .grid = .{ .x = @intCast(blk_k_count), .y = @intCast(blk_n_count), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 }, .shared = 66048 },
            s,
            &a,
        );
    }

    /// Per-slot FP32 outputs after the same BF16-up contract; the caller owns its routing-weight reduction.
    pub fn runSlots(e: *const Experts, s: Stream, l: Layer, x: u64, stride: usize, dtype: DType, pick: u64, rows: usize, sc: Scratch) !void {
        try e.run(s, l, x, stride, dtype, pick, 0, rows, 0, sc);
    }

    /// Per-slot FP32 outputs reading picks with row stride `pick_stride` and writing directly into `y_out` with slot stride `y_slot_stride`.
    /// Eliminates 2D compact/scatter copies when the caller's pick and ey buffers include an extra shared-expert slot.
    pub fn runSlotsStrided(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, pick_stride: usize, rows: usize, y_out: u64, y_slot_stride: usize, sc: Scratch) !void {
        const d = l.dims;
        const w = l.width;
        const slots = sc.slots;
        std.debug.assert(rows >= 1 and rows <= sc.rows);
        std.debug.assert(slots >= 1 and slots <= 32 and pick_stride >= slots and y_slot_stride >= slots);
        if (l.act_mode != 0 and l.act_mode != 1) return error.BadExperts;
        const plan_g_sk = try plan(d, w, true);
        const is_mul1 = l.codebook == .mul1;
        // Dedicated quant-path split-K cutoffs:
        // - mcg (2.33bpw, K2=4/6): keep original rows>=9 cutoff (C=1 rows<=8 bit-identical).
        // - mul1 (2.5bpw, K2=5): TP=1 (w=2048) hits peak BW at sk=1 from rows>=2;
        //   TP>=2 (w<=1024, 8 N-blocks on GLM-5.3-Flash) keeps uniform plan_g_sk (4) across all rows>=1
        //   (-1.04 ms verify 2, -0.65 ms verify 3, -1.42 ms/r C=4, 100% row-count-invariant across all verify widths).
        const g_sk_cut: usize = if (is_mul1) 2 else 9;
        const g_sk: u32 = if (e.gateup_sk_env != 0 and e.gateup_sk_env <= plan_g_sk and d % (16 * e.gateup_sk_env * 4) == 0)
            e.gateup_sk_env
        else if (is_mul1 and w <= 1024 and d % (16 * plan_g_sk * 4) == 0)
            plan_g_sk
        else if (rows >= g_sk_cut and d % (16 * 4) == 0)
            1
        else
            plan_g_sk;
        const d_sk = try plan(w, d, false);
        const p = rows * slots;
        const maxu = @min(p, l.experts);
        const mt = (rows + 15) / 16;
        const i32d = struct {
            fn f(v: usize) i32 {
                return @intCast(v);
            }
        }.f;
        const fixedFn = struct {
            fn f(ex: *const Experts, cb: Codebook, k2: u32, m8: bool) ?Function {
                return switch (cb) {
                    .mcg => switch (k2) {
                        4 => if (m8) ex.grouped_mcg_k4_m8 else ex.grouped_mcg_k4,
                        6 => if (m8) ex.grouped_mcg_k6_m8 else ex.grouped_mcg_k6,
                        8 => if (m8) ex.grouped_mcg_k8_m8 else ex.grouped_mcg_k8,
                        else => null,
                    },
                    .mul1 => switch (k2) {
                        4 => if (m8) ex.grouped_mul1_k4_m8 else ex.grouped_mul1_k4,
                        5 => if (m8) ex.grouped_mul1_k5_m8 else ex.grouped_mul1_k5,
                        8 => if (m8) ex.grouped_mul1_k8_m8 else ex.grouped_mul1_k8,
                        else => null,
                    },
                    else => null,
                };
            }
        }.f;
        const ws = prompt.widths(l);
        const m8 = rows <= 8;
        const gu_m8 = if (is_mul1) (if (w <= 1024) rows <= 6 else rows <= 2) else rows <= 4;
        const gu_fixed = fixedFn(e, l.codebook, ws.gu, gu_m8);
        const dn_fixed = fixedFn(e, l.codebook, ws.d, m8);
        if (x_dtype != .bf16 or gu_fixed == null) return error.UnsupportedStrided;

        var a: launch_.Args = .{};
        a.add(pick);
        a.add(sc.ids);
        a.add(sc.count);
        a.add(sc.members);
        a.add(i32d(rows));
        a.add(i32d(slots));
        a.add(i32d(pick_stride));
        a.add(i32d(l.experts));
        a.add(i32d(rows));
        if (e.group_bm_on and l.experts <= 320 and p <= 256) {
            try launch_.launch(e.group_strided_bm, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 320, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        } else {
            try launch_.launch(e.group_strided, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .shared = @intCast(rows * slots * 4), .pdl = e.pdl }, s, &a);
        }

        if (l.shared_input) {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(l.suh_g);
            r.add(sc.xg);
            r.add(i32d(d));
            try launch_.launch(e.prompt.rotate, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &r);
        } else {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(@as(i32, @backingInt(x_dtype)));
            r.add(pick);
            r.add(l.suh_g);
            r.add(l.suh_u);
            r.add(sc.xg);
            r.add(sc.xu);
            r.add(i32d(d));
            r.add(i32d(slots));
            r.add(i32d(pick_stride));
            r.add(i32d(l.experts));
            try launch_.launch(e.rot_in_strided, .{ .grid = .{ .x = @intCast(p), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &r);
        }

        var g: launch_.Args = .{};
        g.add(sc.xg);
        g.add(if (l.shared_input) sc.xg else sc.xu);
        g.add(l.gate);
        g.add(l.up);
        g.add(l.gate_k2);
        g.add(l.up_k2);
        g.add(sc.ids);
        g.add(sc.count);
        g.add(sc.members);
        g.add(sc.z);
        g.add(i32d(d));
        g.add(i32d(w));
        g.add(i32d(p));
        g.add(i32d(g_sk));
        g.add(i32d(rows));
        g.add(i32d(slots));
        g.add(i32d(maxu));
        g.add(@as(i32, 2));
        g.add(i32d(l.gu_stride));
        g.add(@as(i32, 0));
        g.add(@as(i32, -1));
        g.add(i32d(if (l.shared_input) slots else 1));
        const gu_grid: launch_.Dim3 = .{ .x = @intCast(w / 128), .y = @intCast(2 * g_sk * mt), .z = @intCast(maxu) };
        try launch_.launch(gu_fixed.?, .{ .grid = gu_grid, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &g);

        var ep: launch_.Args = .{};
        ep.add(sc.z);
        ep.add(pick);
        ep.add(l.svh_g);
        ep.add(l.svh_u);
        ep.add(l.suh_d);
        ep.add(sc.xd);
        ep.add(i32d(p));
        ep.add(i32d(w));
        ep.add(i32d(g_sk));
        ep.add(i32d(l.experts));
        ep.add(i32d(slots));
        ep.add(i32d(pick_stride));
        ep.add(l.limit);
        ep.add(l.act_mode);
        try launch_.launch(e.gateup_strided, .{ .grid = .{ .x = @intCast(p), .y = @intCast(w / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &ep);

        var dn: launch_.Args = .{};
        dn.add(sc.xd);
        dn.add(sc.xd);
        dn.add(l.down);
        dn.add(l.down);
        dn.add(l.down_k2);
        dn.add(l.down_k2);
        dn.add(sc.ids);
        dn.add(sc.count);
        dn.add(sc.members);
        dn.add(sc.z);
        dn.add(i32d(w));
        dn.add(i32d(d));
        dn.add(i32d(p));
        dn.add(i32d(d_sk));
        dn.add(i32d(rows));
        dn.add(i32d(slots));
        dn.add(i32d(maxu));
        dn.add(@as(i32, 1));
        dn.add(@as(i32, 0));
        dn.add(@as(i32, 0));
        dn.add(@as(i32, -1));
        const fusedDownFn = struct {
            fn f(ex: *const Experts, cb: Codebook, k2: u32, use_m8: bool) ?Function {
                return switch (cb) {
                    .mcg => switch (k2) {
                        4 => if (use_m8) ex.grouped_mcg_k4_m8_down else ex.grouped_mcg_k4_down,
                        6 => if (use_m8) ex.grouped_mcg_k6_m8_down else ex.grouped_mcg_k6_down,
                        8 => if (use_m8) ex.grouped_mcg_k8_m8_down else ex.grouped_mcg_k8_down,
                        else => null,
                    },
                    .mul1 => switch (k2) {
                        4 => if (use_m8) ex.grouped_mul1_k4_m8_down else ex.grouped_mul1_k4_down,
                        5 => if (use_m8) ex.grouped_mul1_k5_m8_down else ex.grouped_mul1_k5_down,
                        8 => if (use_m8) ex.grouped_mul1_k8_m8_down else ex.grouped_mul1_k8_down,
                        else => null,
                    },
                    else => null,
                };
            }
        }.f;
        const dn_fused = if (d_sk == 1) fusedDownFn(e, l.codebook, ws.d, m8) else null;
        if (dn_fused) |f| {
            dn.add(@as(i32, 1));
            dn.add(l.svh_d);
            dn.add(y_out);
            dn.add(i32d(y_slot_stride));
            dn.add(@as(i32, 0));
            return launch_.launch(f, .{ .grid = .{ .x = @intCast(d / 128), .y = @intCast(maxu), .z = @intCast(mt) }, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &dn);
        }
        if (dn_fixed) |f| {
            dn.add(@as(i32, 1));
            const dn_grid: launch_.Dim3 = .{ .x = @intCast(d / 128), .y = @intCast(d_sk * mt), .z = @intCast(maxu) };
            try launch_.launch(f, .{ .grid = dn_grid, .block = .{ .x = 128, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &dn);
        } else {
            try launch_.launch(e.grouped[@backingInt(l.codebook)], .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(d / 128), .z = @intCast(d_sk * mt) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);
        }

        var cb: launch_.Args = .{};
        cb.add(sc.z);
        cb.add(pick);
        cb.add(l.svh_d);
        cb.add(y_out);
        cb.add(i32d(p));
        cb.add(i32d(d));
        cb.add(i32d(d_sk));
        cb.add(i32d(l.experts));
        cb.add(i32d(slots));
        cb.add(i32d(pick_stride));
        cb.add(i32d(y_slot_stride));
        try launch_.launch(e.down_slots_strided, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = @intCast(32 * slots), .y = 1, .z = 1 }, .pdl = e.pdl }, s, &cb);
    }

    /// The routed experts of `rows` rows: group, rotate in, grouped gate/up, SwiGLU, grouped down, wts-weighted sum.
    pub fn run(e: *const Experts, s: Stream, l: Layer, x: u64, x_stride: usize, x_dtype: DType, pick: u64, wts: u64, rows: usize, out: u64, sc: Scratch) !void {
        const d = l.dims;
        const w = l.width;
        const slots = sc.slots;
        std.debug.assert(rows >= 1 and rows <= sc.rows);
        std.debug.assert(slots >= 1 and slots <= 32);
        std.debug.assert(l.experts >= 1 and l.experts <= 4096);
        if (l.act_mode != 0 and l.act_mode != 1) return error.BadExperts; // SwiGLU-OAI runs through Grouped only
        const plan_g_sk = try plan(d, w, true);
        const is_mul1 = l.codebook == .mul1;
        // Dedicated quant-path split-K cutoffs:
        // - mcg (2.33bpw, K2=4/6): keep original rows>=9 cutoff (C=1 rows<=8 bit-identical).
        // - mul1 (2.5bpw, K2=5): TP=1 (w=2048) hits peak BW at sk=1 from rows>=2;
        //   TP>=2 (w<=1024, 8 N-blocks on GLM-5.3-Flash) keeps uniform plan_g_sk (4) across all rows>=1
        //   (-1.04 ms verify 2, -0.65 ms verify 3, -1.42 ms/r C=4, 100% row-count-invariant across all verify widths).
        const g_sk_cut: usize = if (is_mul1) 2 else 9;
        const g_sk: u32 = if (e.gateup_sk_env != 0 and e.gateup_sk_env <= plan_g_sk and d % (16 * e.gateup_sk_env * 4) == 0)
            e.gateup_sk_env
        else if (is_mul1 and w <= 1024 and d % (16 * plan_g_sk * 4) == 0)
            plan_g_sk
        else if (rows >= g_sk_cut and d % (16 * 4) == 0)
            1
        else
            plan_g_sk;
        const d_sk = try plan(w, d, false);
        const p = rows * slots;
        const maxu = @min(p, l.experts);
        const mt = (rows + 15) / 16;
        const i32d = struct {
            fn f(v: usize) i32 {
                return @intCast(v);
            }
        }.f;
        const fixedFn = struct {
            fn f(ex: *const Experts, cb: Codebook, k2: u32, m8: bool) ?Function {
                return switch (cb) {
                    .mcg => switch (k2) {
                        4 => if (m8) ex.grouped_mcg_k4_m8 else ex.grouped_mcg_k4,
                        6 => if (m8) ex.grouped_mcg_k6_m8 else ex.grouped_mcg_k6,
                        8 => if (m8) ex.grouped_mcg_k8_m8 else ex.grouped_mcg_k8,
                        else => null,
                    },
                    .mul1 => switch (k2) {
                        4 => if (m8) ex.grouped_mul1_k4_m8 else ex.grouped_mul1_k4,
                        5 => if (m8) ex.grouped_mul1_k5_m8 else ex.grouped_mul1_k5,
                        8 => if (m8) ex.grouped_mul1_k8_m8 else ex.grouped_mul1_k8,
                        else => null,
                    },
                    else => null,
                };
            }
        }.f;
        const ws = prompt.widths(l);
        const m8 = rows <= 8;
        const gu_m8 = if (is_mul1) (if (w <= 1024) rows <= 6 else rows <= 2) else rows <= 4;
        const gu_fixed = fixedFn(e, l.codebook, ws.gu, gu_m8);
        const dn_fixed = fixedFn(e, l.codebook, ws.d, m8);
        const shared_rot = l.shared_input and x_dtype == .bf16 and gu_fixed != null;

        var a: launch_.Args = .{};
        a.add(pick);
        a.add(sc.ids);
        a.add(sc.count);
        a.add(sc.members);
        a.add(i32d(rows));
        a.add(i32d(slots));
        a.add(i32d(l.experts));
        a.add(i32d(rows));
        if (e.group_bm_on and l.experts <= 320 and p <= 256) {
            try launch_.launch(e.group_bm, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 320, .y = 1, .z = 1 }, .pdl = e.pdl }, s, &a);
        } else {
            try launch_.launch(e.group, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 1024, .y = 1, .z = 1 }, .shared = @intCast(rows * slots * 4) }, s, &a);
        }

        if (shared_rot) {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(l.suh_g);
            r.add(sc.xg);
            r.add(i32d(d));
            try launch_.launch(e.prompt.rotate, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);
        } else {
            var r: launch_.Args = .{};
            r.add(x);
            r.add(i32d(x_stride));
            r.add(@as(i32, @backingInt(x_dtype)));
            r.add(pick);
            r.add(l.suh_g);
            r.add(l.suh_u);
            r.add(sc.xg);
            r.add(sc.xu);
            r.add(i32d(d));
            r.add(i32d(slots));
            r.add(i32d(l.experts));
            try launch_.launch(e.rot_in, .{ .grid = .{ .x = @intCast(p), .y = @intCast(d / 128), .z = 2 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &r);
        }

        var g: launch_.Args = .{};
        g.add(sc.xg);
        g.add(if (shared_rot) sc.xg else sc.xu);
        g.add(l.gate);
        g.add(l.up);
        g.add(l.gate_k2);
        g.add(l.up_k2);
        g.add(sc.ids);
        g.add(sc.count);
        g.add(sc.members);
        g.add(sc.z);
        g.add(i32d(d));
        g.add(i32d(w));
        g.add(i32d(p));
        g.add(i32d(g_sk));
        g.add(i32d(rows));
        g.add(i32d(slots));
        g.add(i32d(maxu));
        g.add(@as(i32, 2));
        g.add(i32d(l.gu_stride));
        g.add(@as(i32, 0));
        g.add(@as(i32, -1));
        if (gu_fixed) |f| {
            g.add(i32d(if (shared_rot) slots else 1));
            const gu_grid: launch_.Dim3 = .{ .x = @intCast(w / 128), .y = @intCast(2 * g_sk * mt), .z = @intCast(maxu) };
            try launch_.launch(f, .{ .grid = gu_grid, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &g);
        } else {
            try launch_.launch(e.grouped[@backingInt(l.codebook)], .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(w / 128), .z = @intCast(2 * g_sk * mt) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &g);
        }

        var ep: launch_.Args = .{};
        ep.add(sc.z);
        ep.add(pick);
        ep.add(l.svh_g);
        ep.add(l.svh_u);
        ep.add(l.suh_d);
        ep.add(sc.xd);
        ep.add(i32d(p));
        ep.add(i32d(w));
        ep.add(i32d(g_sk));
        ep.add(i32d(l.experts));
        ep.add(l.limit);
        ep.add(l.act_mode);
        try launch_.launch(e.gateup, .{ .grid = .{ .x = @intCast(p), .y = @intCast(w / 128), .z = 1 }, .block = .{ .x = 32, .y = 1, .z = 1 } }, s, &ep);

        var dn: launch_.Args = .{};
        dn.add(sc.xd);
        dn.add(sc.xd);
        dn.add(l.down);
        dn.add(l.down);
        dn.add(l.down_k2);
        dn.add(l.down_k2);
        dn.add(sc.ids);
        dn.add(sc.count);
        dn.add(sc.members);
        dn.add(sc.z);
        dn.add(i32d(w));
        dn.add(i32d(d));
        dn.add(i32d(p));
        dn.add(i32d(d_sk));
        dn.add(i32d(rows));
        dn.add(i32d(slots));
        dn.add(i32d(maxu));
        dn.add(@as(i32, 1));
        dn.add(@as(i32, 0));
        dn.add(@as(i32, 0));
        dn.add(@as(i32, -1));
        if (dn_fixed) |f| {
            dn.add(@as(i32, 1));
            const dn_grid: launch_.Dim3 = .{ .x = @intCast(d / 128), .y = @intCast(d_sk * mt), .z = @intCast(maxu) };
            try launch_.launch(f, .{ .grid = dn_grid, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);
        } else {
            try launch_.launch(e.grouped[@backingInt(l.codebook)], .{ .grid = .{ .x = @intCast(maxu), .y = @intCast(d / 128), .z = @intCast(d_sk * mt) }, .block = .{ .x = 128, .y = 1, .z = 1 } }, s, &dn);
        }

        var cb: launch_.Args = .{};
        cb.add(sc.z);
        cb.add(pick);
        cb.add(l.svh_d);
        cb.add(sc.y);
        cb.add(wts);
        cb.add(out);
        cb.add(i32d(p));
        cb.add(i32d(d));
        cb.add(i32d(d_sk));
        cb.add(i32d(l.experts));
        cb.add(i32d(slots));
        try launch_.launch(e.down_combine, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(d / 128), .z = 1 }, .block = .{ .x = @intCast(32 * slots), .y = 1, .z = 1 } }, s, &cb);
    }
};

test "the plan matches experts.py's for known shapes" {
    try std.testing.expectEqual(@as(u32, 4), try plan(4096, 2048, true)); // GLM_GATEUP
    try std.testing.expectEqual(@as(u32, 1), try plan(2048, 4096, false)); // GLM_DOWN
    try std.testing.expectEqual(@as(u32, 4), try plan(512, 256, true));
    try std.testing.expectEqual(@as(u32, 1), try plan(256, 512, false));
    try std.testing.expectError(error.TileNotBuilt, plan(300, 256, true));
}

test "the scratch layout is 256-aligned and covered by scratchBytes" {
    const l: Layer = .{
        .gate = 0,
        .up = 0,
        .down = 0,
        .gate_k2 = 0,
        .up_k2 = 0,
        .down_k2 = 0,
        .suh_g = 0,
        .suh_u = 0,
        .svh_g = 0,
        .svh_u = 0,
        .suh_d = 0,
        .svh_d = 0,
        .experts = 9,
        .dims = 512,
        .width = 256,
        .codebook = .mul1,
    };
    const bytes = try scratchBytes(l, 64, 8);
    var buf: [4096]u8 align(256) = undefined;
    const sc = try scratch(@intFromPtr(&buf), l, 64, 8);
    try std.testing.expectEqual(@as(u64, @intFromPtr(&buf)), sc.xg);
    try std.testing.expectEqual(@as(u64, 0), sc.xg % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xu % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.xd % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.z % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.y % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.ids % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.count % 256);
    try std.testing.expectEqual(@as(u64, 0), sc.members % 256);
    try std.testing.expectEqual(@as(usize, @intFromPtr(&buf) + bytes), sc.members + @as(usize, 9) * 64 * 4);
}
