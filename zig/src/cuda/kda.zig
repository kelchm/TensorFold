//! Shared CUDA KDA: 128 key/value channels, four conv taps, BF16 rows and FP32 state and sums.

const std = @import("std");
const cuda = @import("root.zig");

/// Key and value channels a head (kda.cuh DK, DV); zig/kda_header_host.zig holds these and taps to the header.
pub const dk = 128;
pub const dv = 128;
/// The conv window's taps (kda.cuh TAPS): three kept rows and the current one.
pub const taps = 4;
/// Windows of this many rows or more (prefill chunks) take the three-kernel chain (kda.WIDE_ROWS).
pub const wide_rows = 64;

/// A model's KDA shape against the one the kernels are built for, refused before anything is allocated or launched.
pub fn geometry(key_dim: usize, value_dim: usize, conv_taps: usize) error{KdaGeometry}!void {
    if (key_dim != dk or value_dim != dv or conv_taps != taps) return error.KdaGeometry;
}

/// glm_kda.cu's entries.
pub const Kernels = struct {
    chain: cuda.Function,
    replay: cuda.Function,
    replay_layers: cuda.Function,
    prep: cuda.Function,
    prep_tile: ?cuda.Function = null,
    prep_tile_wy: ?cuda.Function = null,
    step: cuda.Function,
    step_wide: ?cuda.Function = null,
    step_wy16_out: ?cuda.Function = null,
    prep_wy16_out: ?cuda.Function = null,
    prep_wy16_phase1: ?cuda.Function = null,
    step_wy16_dv32: ?cuda.Function = null,
    out_tile16: ?cuda.Function = null,
    step_lazy: ?cuda.Function = null,
    step_lazy_batched: ?cuda.Function = null,
    prep_batched: ?cuda.Function = null,
    out_batched: ?cuda.Function = null,
    out: cuda.Function,
    out_save: ?cuda.Function = null,
    pdl: bool, // dependent launches (each entry opens with glm_pdl::enter()); the loader's caller opts in

    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (.{ "chain", "replay", "replay_layers", "prep", "step", "out" }) |name| @field(k, name) = try m.function("tf_glm_kda_" ++ name);
        k.step_wide = loadOptional(m, "tf_glm_kda_step_wide");
        k.prep_tile = loadOptional(m, "tf_glm_kda_prep_tile");
        k.prep_tile_wy = loadOptional(m, "tf_glm_kda_prep_tile_wy");
        k.step_wy16_out = loadOptional(m, "tf_glm_kda_step_wy16_out");
        k.prep_wy16_out = loadOptional(m, "tf_glm_kda_prep_wy16_out");
        k.prep_wy16_phase1 = loadOptional(m, "tf_glm_kda_prep_wy16_phase1");
        k.step_wy16_dv32 = loadOptional(m, "tf_glm_kda_step_wy16_dv32");
        k.out_tile16 = loadOptional(m, "tf_glm_kda_out_tile16");
        k.step_lazy = loadOptional(m, "tf_glm_kda_step_lazy");
        k.step_lazy_batched = loadOptional(m, "tf_glm_kda_step_lazy_batched");
        k.prep_batched = loadOptional(m, "tf_glm_kda_prep_batched");
        k.out_batched = loadOptional(m, "tf_glm_kda_out_batched");
        k.out_save = loadOptional(m, "tf_glm_kda_out_save");
        k.pdl = false;
        return k;
    }

    fn loadOptional(m: cuda.Module, comptime name: [:0]const u8) ?cuda.Function {
        var handle: cuda.abi.Function = null;
        return if (m.d.api.cuModuleGetFunction(&handle, m.handle, name) == 0)
            .{ .d = m.d, .handle = handle }
        else
            null;
    }

    pub fn lazyReady(ks: *const Kernels) bool {
        return ks.step_wide != null and ks.step_lazy != null and ks.out_save != null;
    }

    pub fn wyReady(ks: *const Kernels) bool {
        return ks.prep_tile_wy != null and ks.step_wy16_out != null and kdaWyOn();
    }

    pub fn wySplitReady(ks: *const Kernels) bool {
        return ks.prep_wy16_phase1 != null and ks.step_wy16_dv32 != null and ks.out_tile16 != null and kdaWyOn();
    }
};

var kda_wy_state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on
fn kdaWyOn() bool {
    const v = kda_wy_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_KDA_WY")) |raw| !std.mem.eql(u8, std.mem.span(raw), "0") else true;
    kda_wy_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

/// One layer's chain inputs, `heads` heads: p rows [q|k|v|f_a|g_a|...] (beta at `b_off`), decay and gate rows, states.
pub const Chain = struct {
    p: u64,
    p_stride: usize,
    b_off: usize,
    a: u64,
    a_stride: usize,
    g: u64,
    g_stride: usize,
    conv_state: u64,
    conv_w: u64,
    state_in: u64,
    a_log: u64,
    dt_bias: u64,
    norm_w: u64,
    eps: f32,
    lower: f32,
    heads: usize,
};

/// Where a chain writes: out bf16, state_out like state_in, and replay's rows: k fp32, v bf16, decay and beta fp32.
pub const Saves = struct { out: u64, state_out: u64, k: u64, v: u64, g: u64, b: u64 };

/// The three-kernel chain's scratch: q fp32 and the read-out bf16, [rows][heads][128] each.
pub const Wide = struct { q: u64, y: u64 };

/// Previous decode rounds' committed rows awaiting materialization into `s.state_out`.
pub const Lazy = struct { prev_k: u64, prev_v: u64, prev_g: u64, prev_b: u64, prev_rows: usize, flush: bool = true };

/// Per-segment descriptor for batched multi-segment lazy decode step (matches glm_kda.cu KdaSegStep/KdaSegBatch).
pub const SegStep = extern struct {
    state_in: u64,
    prev_k: u64,
    prev_v: u64,
    prev_g: u64,
    prev_b: u64,
    q_in: u64,
    k_save: u64,
    v_save: u64,
    g_save: u64,
    b_save: u64,
    y_out: u64,
    state_out: u64,
    prev_rows: c_int,
    rows: c_int,
};
pub const SegBatch = extern struct { s: [4]SegStep, count: c_int, pad: c_int = 0 };
pub const PrepSeg = extern struct {
    p_src: u64,
    p_dst: u64,
    a: u64,
    conv_state: u64,
    q_out: u64,
    k_save: u64,
    v_save: u64,
    g_save: u64,
    b_save: u64,
    rows: c_int,
    pad: c_int = 0,
};
pub const PrepBatch = extern struct { s: [4]PrepSeg, count: c_int, pad: c_int = 0 };
pub const OutSeg = extern struct {
    y_in: u64,
    g: u64,
    out: u64,
    k_src: u64,
    v_src: u64,
    g_src: u64,
    b_src: u64,
    k_dst: u64,
    v_dst: u64,
    g_dst: u64,
    b_dst: u64,
    rows: c_int,
    has_save: c_int,
};
pub const OutBatch = extern struct { s: [4]OutSeg, count: c_int, pad: c_int = 0 };
comptime {
    std.debug.assert(@sizeOf(SegStep) == 104 and @sizeOf(SegBatch) == 424);
    std.debug.assert(@sizeOf(PrepSeg) == 80 and @sizeOf(PrepBatch) == 328);
    std.debug.assert(@sizeOf(OutSeg) == 96 and @sizeOf(OutBatch) == 392);
}

pub fn prepBatched(ks: *const Kernels, stream: cuda.Stream, heads: usize, p_stride: usize, b_off: usize, a_stride: usize, conv_w: u64, a_log: u64, dt_bias: u64, lower: f32, max_rows: usize, batch: PrepBatch) !void {
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    a.add(@as(c_int, @intCast(p_stride)));
    a.add(@as(c_int, @intCast(b_off)));
    a.add(@as(c_int, @intCast(a_stride)));
    for ([_]u64{ conv_w, a_log, dt_bias }) |v| a.add(v);
    a.add(lower);
    a.add(batch);
    try cuda.launch.launch(ks.prep_batched.?, .{ .grid = .{ .x = @intCast(max_rows), .y = @intCast(heads), .z = @intCast(batch.count) }, .block = .{ .x = 512 }, .pdl = ks.pdl }, stream, &a);
}

pub fn stepLazyOnly(ks: *const Kernels, stream: cuda.Stream, heads: usize, d: SegStep) !void {
    const h: c_int = @intCast(heads);
    if (d.prev_rows > 0) {
        var b: cuda.Args = .{};
        b.add(h);
        b.add(d.state_in);
        for ([_]u64{ d.prev_k, d.prev_v, d.prev_g, d.prev_b }) |v| b.add(v);
        b.add(d.prev_rows);
        for ([_]u64{ d.q_in, d.k_save, d.v_save, d.g_save, d.b_save }) |v| b.add(v);
        b.add(d.rows);
        b.add(d.y_out);
        b.add(d.state_out);
        return cuda.launch.launch(ks.step_lazy.?, .{ .grid = .{ .x = dv / 4 / 8, .y = @intCast(heads) }, .block = .{ .x = 8 * 32 }, .pdl = ks.pdl }, stream, &b);
    }
    var b: cuda.Args = .{};
    b.add(h);
    for ([_]u64{ d.state_in, d.q_in, d.k_save, d.v_save, d.g_save, d.b_save }) |v| b.add(v);
    b.add(d.rows);
    b.add(d.y_out);
    b.add(@as(u64, 0));
    return cuda.launch.launch(ks.step_wide.?, .{ .grid = .{ .x = dv / 4 / 16, .y = @intCast(heads) }, .block = .{ .x = 16 * 32 }, .pdl = ks.pdl }, stream, &b);
}

pub fn outBatched(ks: *const Kernels, stream: cuda.Stream, heads: usize, g_stride: usize, norm_w: u64, eps: f32, max_rows: usize, batch: OutBatch) !void {
    var o: cuda.Args = .{};
    o.add(@as(c_int, @intCast(heads)));
    o.add(@as(c_int, @intCast(g_stride)));
    o.add(norm_w);
    o.add(eps);
    o.add(batch);
    try cuda.launch.launch(ks.out_batched.?, .{ .grid = .{ .x = @intCast(max_rows), .y = @intCast(heads), .z = @intCast(batch.count) }, .block = .{ .x = dv }, .pdl = ks.pdl }, stream, &o);
}

pub fn prepOnly(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, s: Saves, w: Wide) !void {
    try validate(c, rows);
    const h: c_int = @intCast(c.heads);
    const pdl = ks.pdl and rows < wide_rows;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
    a.add(c.lower);
    for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
    try cuda.launch.launch(ks.prep, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(c.heads) }, .block = .{ .x = 512 }, .pdl = pdl }, stream, &a);
}

pub fn stepLazyBatched(ks: *const Kernels, stream: cuda.Stream, heads: usize, batch: SegBatch) !void {
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    a.add(batch);
    try cuda.launch.launch(ks.step_lazy_batched.?, .{ .grid = .{ .x = dv / 4 / 8, .y = @intCast(heads), .z = @intCast(batch.count) }, .block = .{ .x = 8 * 32 }, .pdl = ks.pdl }, stream, &a);
}

pub fn outOnly(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, s: Saves, w: Wide, lazy: ?Lazy) !void {
    const h: c_int = @intCast(c.heads);
    const pdl = ks.pdl and rows < wide_rows;
    const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = @intCast(c.heads) };
    if (lazy) |lz| {
        var o: cuda.Args = .{};
        o.add(h);
        o.add(w.y);
        o.add(c.g);
        o.add(@as(c_int, @intCast(c.g_stride)));
        o.add(c.norm_w);
        o.add(c.eps);
        o.add(s.out);
        for ([_]u64{ s.k, s.v, s.g, s.b, lz.prev_k, lz.prev_v, lz.prev_g, lz.prev_b }) |v| o.add(v);
        return cuda.launch.launch(ks.out_save.?, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
    }
    var o: cuda.Args = .{};
    o.add(h);
    o.add(w.y);
    o.add(c.g);
    o.add(@as(c_int, @intCast(c.g_stride)));
    o.add(c.norm_w);
    o.add(c.eps);
    o.add(s.out);
    return cuda.launch.launch(ks.out, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
}

/// Lazy-commit decode chain: skips writing end-of-window speculative state; when `lazy` is set, replays its
/// `prev_rows` in registers, writes the committed state to `s.state_out`, and copies the new saves back in `out_save`.
pub fn chainLazy(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, s: Saves, w: Wide, lazy: ?Lazy) !void {
    try validate(c, rows);
    const h: c_int = @intCast(c.heads);
    const pdl = ks.pdl and rows < wide_rows;
    var a: cuda.Args = .{};
    a.add(h);
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
    a.add(c.lower);
    for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
    const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = @intCast(c.heads) };
    try cuda.launch.launch(ks.prep, .{ .grid = grid, .block = .{ .x = 512 }, .pdl = pdl }, stream, &a);
    if (lazy) |lz| {
        if (lz.prev_rows == 0 or lz.prev_rows > std.math.maxInt(c_int)) return error.KdaShape;
        var b: cuda.Args = .{};
        b.add(h);
        b.add(c.state_in);
        for ([_]u64{ lz.prev_k, lz.prev_v, lz.prev_g, lz.prev_b }) |v| b.add(v);
        b.add(@as(c_int, @intCast(lz.prev_rows)));
        for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(w.y);
        b.add(if (lz.flush) s.state_out else @as(u64, 0));
        try cuda.launch.launch(ks.step_lazy.?, .{ .grid = .{ .x = dv / 4 / 8, .y = @intCast(c.heads) }, .block = .{ .x = 8 * 32 }, .pdl = pdl }, stream, &b);
        var o: cuda.Args = .{};
        o.add(h);
        o.add(w.y);
        o.add(c.g);
        o.add(@as(c_int, @intCast(c.g_stride)));
        o.add(c.norm_w);
        o.add(c.eps);
        o.add(s.out);
        if (lz.flush) {
            for ([_]u64{ s.k, s.v, s.g, s.b, lz.prev_k, lz.prev_v, lz.prev_g, lz.prev_b }) |v| o.add(v);
            return cuda.launch.launch(ks.out_save.?, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
        }
        return cuda.launch.launch(ks.out, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
    }
    var b: cuda.Args = .{};
    b.add(h);
    b.add(c.state_in);
    for ([_]u64{ s.k, s.v, s.g, s.b }) |v| b.add(v);
    b.add(@as(c_int, 0));
    for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| b.add(v);
    b.add(@as(c_int, @intCast(rows)));
    b.add(w.y);
    b.add(@as(u64, 0)); // state_out = NULL: defer commit write until journal flush
    try cuda.launch.launch(ks.step_lazy.?, .{ .grid = .{ .x = dv / 4 / 8, .y = @intCast(c.heads) }, .block = .{ .x = 8 * 32 }, .pdl = pdl }, stream, &b);
    var o: cuda.Args = .{};
    o.add(h);
    o.add(w.y);
    o.add(c.g);
    o.add(@as(c_int, @intCast(c.g_stride)));
    o.add(c.norm_w);
    o.add(c.eps);
    o.add(s.out);
    return cuda.launch.launch(ks.out, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
}

/// kda.chain: `rows` rows through the fused kernel, or with `wide` through prep, step and out (WARPS 8, TR 16).
pub fn chain(ks: *const Kernels, stream: cuda.Stream, c: Chain, rows: usize, s: Saves, wide: ?Wide) !void {
    try validate(c, rows);
    const h: c_int = @intCast(c.heads);
    if (wide) |w| {
        const pdl = ks.pdl and rows < wide_rows; // a prompt chunk's chain launches plain: dependent, its first token comes later
        if (rows >= 256 and (rows % 16) == 0 and c.heads <= 32 and ks.wySplitReady()) {
            const nchunks = rows / 16;
            const half_bytes = rows * c.heads * dk * 2;
            const q_out = w.q;
            const k_out = w.q + half_bytes;
            const w_out = s.k;
            const u_out = s.k + half_bytes;
            const m_bytes = nchunks * c.heads * 16 * 16 * 2;
            const m_out = s.g;
            const g_last_out = s.g + m_bytes;
            var p1: cuda.Args = .{};
            p1.add(h);
            p1.add(c.p);
            p1.add(@as(c_int, @intCast(c.p_stride)));
            p1.add(@as(c_int, @intCast(c.b_off)));
            p1.add(c.a);
            p1.add(@as(c_int, @intCast(c.a_stride)));
            for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| p1.add(v);
            p1.add(c.lower);
            p1.add(@as(c_int, @intCast(rows)));
            for ([_]u64{ q_out, k_out, w_out, u_out, m_out, g_last_out }) |v| p1.add(v);
            try cuda.launch.launch(ks.prep_wy16_phase1.?, .{ .grid = .{ .x = @intCast(c.heads), .y = @intCast(nchunks) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &p1);
            var p2: cuda.Args = .{};
            p2.add(h);
            for ([_]u64{ c.state_in, q_out, k_out, w_out, u_out, m_out, g_last_out }) |v| p2.add(v);
            p2.add(@as(c_int, @intCast(rows)));
            p2.add(w.y);
            p2.add(s.state_out);
            try cuda.launch.launch(ks.step_wy16_dv32.?, .{ .grid = .{ .x = 4, .y = @intCast(c.heads) }, .block = .{ .x = 64 }, .pdl = pdl }, stream, &p2);
            var p3: cuda.Args = .{};
            p3.add(h);
            p3.add(w.y);
            p3.add(c.g);
            p3.add(@as(c_int, @intCast(c.g_stride)));
            p3.add(c.norm_w);
            p3.add(c.eps);
            p3.add(@as(c_int, @intCast(rows)));
            p3.add(s.out);
            return cuda.launch.launch(ks.out_tile16.?, .{ .grid = .{ .x = @intCast(c.heads), .y = @intCast(nchunks) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &p3);
        }
        if (rows >= wide_rows and ks.prep_wy16_out != null and kdaWyOn()) {
            var f: cuda.Args = .{};
            f.add(h);
            f.add(c.p);
            f.add(@as(c_int, @intCast(c.p_stride)));
            f.add(@as(c_int, @intCast(c.b_off)));
            f.add(c.a);
            f.add(@as(c_int, @intCast(c.a_stride)));
            for ([_]u64{ c.conv_state, c.conv_w, c.state_in, c.a_log, c.dt_bias, c.g }) |v| f.add(v);
            f.add(@as(c_int, @intCast(c.g_stride)));
            f.add(c.norm_w);
            f.add(c.eps);
            f.add(c.lower);
            f.add(@as(c_int, @intCast(rows)));
            f.add(s.out);
            f.add(s.state_out);
            return cuda.launch.launch(ks.prep_wy16_out.?, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &f);
        }
        if (rows >= wide_rows and ks.wyReady()) {
            var a: cuda.Args = .{};
            a.add(h);
            a.add(@as(c_int, @intCast(rows)));
            a.add(c.p);
            a.add(@as(c_int, @intCast(c.p_stride)));
            a.add(@as(c_int, @intCast(c.b_off)));
            a.add(c.a);
            a.add(@as(c_int, @intCast(c.a_stride)));
            for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
            a.add(c.lower);
            for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
            try cuda.launch.launch(ks.prep_tile_wy.?, .{ .grid = .{ .x = @intCast((rows + 63) / 64), .y = @intCast(c.heads) }, .block = .{ .x = 128 }, .pdl = pdl }, stream, &a);
            var b: cuda.Args = .{};
            b.add(h);
            for ([_]u64{ c.state_in, w.q, s.k, s.v, s.g, s.b, c.g }) |v| b.add(v);
            b.add(@as(c_int, @intCast(c.g_stride)));
            b.add(c.norm_w);
            b.add(c.eps);
            b.add(@as(c_int, @intCast(rows)));
            b.add(s.out);
            b.add(s.state_out);
            return cuda.launch.launch(ks.step_wy16_out.?, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = 256 }, .pdl = pdl }, stream, &b);
        }
        const grid: cuda.launch.Dim3 = .{ .x = @intCast(rows), .y = @intCast(c.heads) };
        if (rows >= wide_rows and ks.prep_tile != null) {
            var a: cuda.Args = .{};
            a.add(h);
            a.add(@as(c_int, @intCast(rows)));
            a.add(c.p);
            a.add(@as(c_int, @intCast(c.p_stride)));
            a.add(@as(c_int, @intCast(c.b_off)));
            a.add(c.a);
            a.add(@as(c_int, @intCast(c.a_stride)));
            for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
            a.add(c.lower);
            for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
            try cuda.launch.launch(ks.prep_tile.?, .{ .grid = .{ .x = @intCast((rows + 63) / 64), .y = @intCast(c.heads) }, .block = .{ .x = 128 }, .pdl = pdl }, stream, &a);
        } else {
            var a: cuda.Args = .{};
            a.add(h);
            a.add(c.p);
            a.add(@as(c_int, @intCast(c.p_stride)));
            a.add(@as(c_int, @intCast(c.b_off)));
            a.add(c.a);
            a.add(@as(c_int, @intCast(c.a_stride)));
            for ([_]u64{ c.conv_state, c.conv_w, c.a_log, c.dt_bias }) |v| a.add(v);
            a.add(c.lower);
            for ([_]u64{ w.q, s.k, s.v, s.g, s.b }) |v| a.add(v);
            try cuda.launch.launch(ks.prep, .{ .grid = grid, .block = .{ .x = 512 }, .pdl = pdl }, stream, &a);
        }
        var b: cuda.Args = .{};
        b.add(h);
        for ([_]u64{ c.state_in, w.q, s.k, s.v, s.g, s.b }) |v| b.add(v);
        b.add(@as(c_int, @intCast(rows)));
        b.add(w.y);
        b.add(s.state_out);
        if (ks.step_wide) |sw| {
            try cuda.launch.launch(sw, .{ .grid = .{ .x = dv / 4 / 16, .y = @intCast(c.heads) }, .block = .{ .x = 16 * 32 }, .pdl = pdl }, stream, &b);
        } else {
            try cuda.launch.launch(ks.step, .{ .grid = .{ .x = @intCast(c.heads), .y = dv / 4 / 8 }, .block = .{ .x = 8 * 32 }, .pdl = pdl }, stream, &b);
        }
        var o: cuda.Args = .{};
        o.add(h);
        o.add(w.y);
        o.add(c.g);
        o.add(@as(c_int, @intCast(c.g_stride)));
        o.add(c.norm_w);
        o.add(c.eps);
        o.add(s.out);
        return cuda.launch.launch(ks.out, .{ .grid = grid, .block = .{ .x = dv }, .pdl = pdl }, stream, &o);
    }
    var a: cuda.Args = .{};
    a.add(h);
    a.add(c.p);
    a.add(@as(c_int, @intCast(c.p_stride)));
    a.add(@as(c_int, @intCast(c.b_off)));
    a.add(c.a);
    a.add(@as(c_int, @intCast(c.a_stride)));
    a.add(c.g);
    a.add(@as(c_int, @intCast(c.g_stride)));
    for ([_]u64{ c.conv_state, c.conv_w, c.state_in, c.a_log, c.dt_bias, c.norm_w }) |v| a.add(v);
    a.add(c.eps);
    a.add(c.lower);
    a.add(@as(c_int, @intCast(rows)));
    for ([_]u64{ s.out, s.state_out, s.k, s.v, s.g, s.b }) |v| a.add(v);
    try cuda.launch.launch(ks.chain, .{ .grid = .{ .x = @intCast(c.heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

/// kda.replay: the state after the first `rows` saved rows, from state_in.
pub fn replay(ks: *const Kernels, stream: cuda.Stream, state_in: u64, k: u64, v: u64, g: u64, b: u64, rows: usize, heads: usize, state_out: u64) !void {
    if (heads == 0 or heads > std.math.maxInt(c_int) or rows > std.math.maxInt(c_int)) return error.KdaShape;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    for ([_]u64{ state_in, k, v, g, b }) |x| a.add(x);
    a.add(@as(c_int, @intCast(rows)));
    a.add(state_out);
    try cuda.launch.launch(ks.replay, .{ .grid = .{ .x = @intCast(heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

/// The fixed kernel envelope; strides are elements, never bytes. Refuse before narrowing or launching.
fn validate(c: Chain, rows: usize) !void {
    const limit = std.math.maxInt(c_int);
    if (c.heads == 0 or c.heads > limit / (3 * dk) or rows == 0 or rows > limit) return error.KdaShape;
    const n = c.heads * dk;
    if (c.p_stride > limit or c.a_stride > limit or c.g_stride > limit or c.b_off > limit) return error.KdaShape;
    if (c.b_off < 3 * n or c.b_off + c.heads > c.p_stride or c.a_stride < n or c.g_stride < n) return error.KdaShape;
}

/// Batched replay strides are FP32/BF16 elements as declared by the original kernel, not byte offsets.
pub const Replay = struct {
    state_in: u64,
    state_stride: usize,
    k: u64,
    v: u64,
    g: u64,
    b: u64,
    kv_stride: usize,
    b_stride: usize,
    state_out: u64,
};

/// Restore each layer after a rejected suffix, preserving the saved-row order and the original launch ABI.
pub fn replayLayers(ks: *const Kernels, stream: cuda.Stream, s: Replay, rows: usize, heads: usize, layers: usize) !void {
    if (heads == 0 or heads > std.math.maxInt(c_int) or rows > std.math.maxInt(c_int) or
        layers == 0 or layers > std.math.maxInt(u32) / heads) return error.KdaShape;
    var a: cuda.Args = .{};
    a.add(@as(c_int, @intCast(heads)));
    a.add(s.state_in);
    a.add(s.state_stride);
    for ([_]u64{ s.k, s.v, s.g, s.b }) |x| a.add(x);
    a.add(s.kv_stride);
    a.add(s.b_stride);
    a.add(@as(c_int, @intCast(rows)));
    a.add(s.state_out);
    try cuda.launch.launch(ks.replay_layers, .{ .grid = .{ .x = @intCast(layers * heads) }, .block = .{ .x = 1024 }, .pdl = ks.pdl }, stream, &a);
}

test {
    _ = @import("kda_test.zig");
}
