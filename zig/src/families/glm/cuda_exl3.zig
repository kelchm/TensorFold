//! GLM-5.3-Flash's EXL3 routed experts on CUDA: mcg trellis experts (Mia-AiLab's 4-bit checkpoint, or 3- and 4-bit
//! projections mixed by layer), the rest bf16. Each trellis's shape gives its width; a table a projection holds them.

const std = @import("std");
const core = @import("core");
const modelopt = core.modelopt;
const Span = @import("cuda_shard.zig").Span;
const cuda = @import("cuda");
const experts = @import("cuda_experts.zig");

/// config.json's quantization_config (top level, else text_config's), when it has one.
fn block(root: std.json.Value) ?std.json.ObjectMap {
    if (root != .object) return null;
    if (root.object.get("quantization_config")) |q| if (q == .object) return q.object;
    if (root.object.get("text_config")) |t| if (t == .object) if (t.object.get("quantization_config")) |q| if (q == .object) return q.object;
    return null;
}

/// Whether config.json names EXL3 (quant_method "exl3"): `admit` then says whether this family reads it.
pub fn isExl3(gpa: std.mem.Allocator, config_json: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, config_json, .{}) catch return false;
    defer parsed.deinit();
    const q = block(parsed.value) orelse return false;
    const m = q.get("quant_method") orelse return false;
    return m == .string and std.mem.eql(u8, m.string, "exl3");
}

/// The half-bit widths (2 * bits) the grouped kernels decode on mcg: whole bits from 1 to 8 (odd halves are mul1's).
pub const min_k2 = 2;
pub const max_k2 = 16;

/// A trellis's half-bit width from its last dimension (8 * k2 int16 a tile), for mcg (whole bits only).
pub fn halves(last: usize) ?u32 {
    if (last % 8 != 0) return null;
    const k2 = last / 8;
    if (k2 < min_k2 or k2 > max_k2 or k2 % 2 != 0) return null;
    return @intCast(k2);
}

/// A trellis's half-bit width for a specific codebook: mcg takes whole bits (even k2); mul1 also takes half steps (odd k2).
pub fn halvesFor(last: usize, cb: cuda.exl3.Codebook) ?u32 {
    if (last % 8 != 0) return null;
    const k2 = last / 8;
    if (k2 < min_k2 or k2 > max_k2) return null;
    if (cb == .mcg and k2 % 2 != 0) return null;
    return @intCast(k2);
}

/// A JSON number as f64, or null.
fn number(v: std.json.Value) ?f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

/// The EXL3 checkpoints the kernels read: routed experts on the "mcg" or "mul1" codebook at 1 to 8 bits (non-expert EXL3
/// linears dequantized to bf16 at load time). The loader takes each trellis's width from its shape, so "bits" may be fractional
/// (an EXL3 checkpoint's average bpw) or absent ("avg_bits"); any value given must lie in [1, 8].
pub fn admit(gpa: std.mem.Allocator, config_json: []const u8, why: *modelopt.Why) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, config_json, .{});
    defer parsed.deinit();
    const q = block(parsed.value) orelse {
        why.set("no quantization_config", .{});
        return error.UnsupportedQuant;
    };
    const lo: f64 = min_k2 / 2;
    const hi: f64 = max_k2 / 2;
    if (q.get("bits")) |bits| {
        const b = number(bits);
        if (b == null or !(b.? >= lo and b.? <= hi)) {
            why.set("EXL3 at {f} bits: the CUDA family reads mcg or mul1 checkpoints of 1 to 8 bits", .{std.json.fmt(bits, .{})});
            return error.UnsupportedQuant;
        }
    }
    if (q.get("avg_bits")) |avg| {
        const b = number(avg);
        if (b == null or !(b.? >= lo and b.? <= hi)) {
            why.set("EXL3 averaging {f} bits: the CUDA family reads mcg or mul1 checkpoints of 1 to 8 bits", .{std.json.fmt(avg, .{})});
            return error.UnsupportedQuant;
        }
    }
    const book = q.get("codebook") orelse std.json.Value{ .null = {} };
    if (book != .string or (!std.mem.eql(u8, book.string, "mcg") and !std.mem.eql(u8, book.string, "mul1"))) {
        why.set("EXL3 codebook {f}: the CUDA family reads \"mcg\" or \"mul1\"", .{std.json.fmt(book, .{})});
        return error.UnsupportedQuant;
    }
}

/// One layer's EXL3 experts on a rank: trellis words [E][K/16][N/16][8 * k2] and fp16 scales (suh [E][K], svh [E][N]).
pub const Experts = struct {
    gt: u64, // int64 [E]: each expert's gate trellis
    ut: u64,
    dt: u64,
    suh_g: u64,
    suh_u: u64,
    svh_g: u64,
    svh_u: u64,
    suh_d: u64,
    svh_d: u64,
    k2: u64, // int32 [E]: every expert's gate half-bit width (2 * bits); up's and down's too unless theirs are set
    k2_up: u64 = 0, // int32 [E]: up's widths (0: k2's)
    k2_down: u64 = 0, // int32 [E]: down's widths (0: k2's)
    // The widths the loader found in every gate and up matrix, and every down matrix (0: they differ). A literal
    // without them is upstream's: Mia-AiLab's 4-bit checkpoint, 8 half-bits throughout.
    uniform_gu: u32 = 8,
    uniform_d: u32 = 8,
    codebook: cuda.exl3.Codebook = .mcg,
    shx: bool, // every expert's gate and up share one input rotation: a prompt rotates a row once, not once a pick

    /// The gate, up and down width tables.
    pub fn tables(w: Experts) [3]u64 {
        return .{ w.k2, if (w.k2_up != 0) w.k2_up else w.k2, if (w.k2_down != 0) w.k2_down else w.k2 };
    }
};

/// A 16 x 16 tile's bytes at `k2` half-bits a value (128 at 4 bits, 96 at 3).
pub fn tileBytes(k2: u32) usize {
    return 16 * @as(usize, k2);
}

/// The width every entry of `k2s` has, or 0 when they differ (or there are none).
fn uniform(k2s: []const i32) u32 {
    if (k2s.len == 0) return 0;
    for (k2s) |k| if (k != k2s[0]) return 0;
    return @intCast(k2s[0]);
}

/// Why trellis `t` of a K x N projection is not one the kernels read (mcg: whole bits), or null when it is.
pub fn refusal(t: core.checkpoint.Tensor, k: usize, n: usize) ?[]const u8 {
    return refusalFor(t, k, n, .mcg);
}

/// Why trellis `t` of a K x N projection is not readable under codebook `cb`, or null when it is.
pub fn refusalFor(t: core.checkpoint.Tensor, k: usize, n: usize, cb: cuda.exl3.Codebook) ?[]const u8 {
    if (t.dtype != .i16 or t.rank != 3) return "not an int16 trellis [K/16, N/16, 8 * k2]";
    if (t.dim(0) != k / 16 or t.dim(1) != n / 16) return "its tiles do not cover the projection's K x N";
    if (halvesFor(t.dim(2), cb) == null) return if (cb == .mcg)
        "a width other than 1 to 8 whole bits (16 to 128 int16 a tile)"
    else
        "a width other than 1 to 8 bits in 0.5-bit steps (16 to 128 int16 a tile)";
    if (t.bytes.len != t.numel() * 2) return "its bytes do not match its shape";
    return null;
}

/// Read a module's codebook marker (.mcg or .mul1) through `L` (real Loader uses `ck.has` to avoid missing-tensor logs).
fn readMarker(L: anytype, hint: ?cuda.exl3.Codebook, comptime fmt: []const u8, args: anytype) !cuda.exl3.Codebook {
    const check = struct {
        fn one(loader: anytype, comptime suffix: []const u8, want: u32, comptime f: []const u8, a: anytype) !?bool {
            if (comptime @hasField(@TypeOf(loader.*), "ck")) {
                var buf: [224]u8 = undefined;
                const full = try std.fmt.bufPrint(&buf, "model.language_model." ++ f ++ suffix, a);
                if (!loader.ck.has(full)) return null;
            }
            const marker = loader.get(f ++ suffix, a) catch return null;
            if (marker.dtype != .i32 or marker.numel() != 1 or marker.bytes.len != 4 or
                std.mem.readInt(u32, marker.bytes[0..4], .little) != want)
                return error.UnreadableExl3;
            return true;
        }
    }.one;
    if (hint == .mul1) {
        if ((try check(L, ".mul1", core.exl3_load.markers[1].value, fmt, args)) != null) return .mul1;
        if ((try check(L, ".mcg", core.exl3_load.markers[0].value, fmt, args)) != null) return .mcg;
    } else {
        if ((try check(L, ".mcg", core.exl3_load.markers[0].value, fmt, args)) != null) return .mcg;
        if ((try check(L, ".mul1", core.exl3_load.markers[1].value, fmt, args)) != null) return .mul1;
    }
    return error.UnreadableExl3;
}

/// Shape and codebook of a non-expert EXL3 linear module in `ck`.
pub const MatrixInfo = struct { k: usize, n: usize, k2: u32, cb: cuda.exl3.Codebook };

pub fn matrixInfo(ck: *core.Checkpoint, module: []const u8) !MatrixInfo {
    var buf: [256]u8 = undefined;
    if (ck.has(try std.fmt.bufPrint(&buf, "{s}.out_scales", .{module}))) {
        std.log.err("{s}: EXL3 out_scales tensors are not supported by the BF16 dequant loader", .{module});
        return error.UnreadableExl3;
    }
    const t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{module}));
    if (t.dtype != .i16 or t.rank != 3) return error.UnreadableExl3;
    const k = t.dim(0) * 16;
    const n = t.dim(1) * 16;
    var cb: ?cuda.exl3.Codebook = null;
    if (ck.has(try std.fmt.bufPrint(&buf, "{s}.mcg", .{module}))) {
        const m = try ck.get(try std.fmt.bufPrint(&buf, "{s}.mcg", .{module}));
        if (m.dtype != .i32 or m.numel() != 1 or m.bytes.len != 4 or
            std.mem.readInt(u32, m.bytes[0..4], .little) != core.exl3_load.markers[0].value)
            return error.UnreadableExl3;
        cb = .mcg;
    } else if (ck.has(try std.fmt.bufPrint(&buf, "{s}.mul1", .{module}))) {
        const m = try ck.get(try std.fmt.bufPrint(&buf, "{s}.mul1", .{module}));
        if (m.dtype != .i32 or m.numel() != 1 or m.bytes.len != 4 or
            std.mem.readInt(u32, m.bytes[0..4], .little) != core.exl3_load.markers[1].value)
            return error.UnreadableExl3;
        cb = .mul1;
    }
    const codebook = cb orelse return error.UnreadableExl3;
    const k2 = halvesFor(t.dim(2), codebook) orelse return error.UnreadableExl3;
    if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0 or t.bytes.len != t.numel() * 2) return error.UnreadableExl3;
    return .{ .k = k, .n = n, .k2 = k2, .cb = codebook };
}

/// Dequantize [row_lo, row_hi) x [col_lo, col_hi) of an EXL3 linear `module` from `ck` directly into BF16 device memory `dst_ptr`.
pub fn dequantInto(
    L: anytype,
    ck: *core.Checkpoint,
    module: []const u8,
    row_lo: usize,
    row_hi: usize,
    col_lo: usize,
    col_hi: usize,
    dst_ptr: u64,
    out_stride: usize,
) !void {
    const xk = L.tools.exl3 orelse return error.UnreadableExl3;
    const info = try matrixInfo(ck, module);
    var buf: [256]u8 = undefined;
    const t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{module}));
    const suh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.suh", .{module}));
    const svh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.svh", .{module}));
    if (suh.dtype != .f16 or suh.numel() != info.k or svh.dtype != .f16 or svh.numel() != info.n) return error.UnreadableExl3;
    if (comptime @hasField(@TypeOf(L.*), "exl3_t")) {
        const upload = struct {
            fn f(d: *const cuda.Driver, slot: *?cuda.DeviceBuffer, data: []const u8) !u64 {
                if (slot.*) |*b| {
                    if (b.len >= data.len) {
                        try b.upload(0, data);
                        return b.ptr;
                    }
                    b.free();
                    slot.* = null;
                }
                const b = try cuda.DeviceBuffer.fromHost(d, data);
                slot.* = b;
                return b.ptr;
            }
        }.f;
        const pt = try upload(L.d, &L.exl3_t, t.bytes);
        const psuh = try upload(L.d, &L.exl3_suh, suh.bytes);
        const psvh = try upload(L.d, &L.exl3_svh, svh.bytes);
        try xk.dequantBf16(L.stream, pt, psuh, psvh, dst_ptr, info.k, info.n, info.k2, info.cb, row_lo, row_hi, col_lo, col_hi, out_stride);
        try L.stream.synchronize();
        return;
    }
    var d_t = try cuda.DeviceBuffer.fromHost(L.d, t.bytes);
    defer d_t.free();
    var d_suh = try cuda.DeviceBuffer.fromHost(L.d, suh.bytes);
    defer d_suh.free();
    var d_svh = try cuda.DeviceBuffer.fromHost(L.d, svh.bytes);
    defer d_svh.free();
    try xk.dequantBf16(L.stream, d_t.ptr, d_suh.ptr, d_svh.ptr, dst_ptr, info.k, info.n, info.k2, info.cb, row_lo, row_hi, col_lo, col_hi, out_stride);
    try L.stream.synchronize();
}

pub fn linearSupported(info: MatrixInfo) bool {
    return info.cb == .mul1 and (info.k2 == 10 or info.k2 == 12) and info.k % 128 == 0 and info.n % 128 == 0;
}

pub fn linearCutSupported(info: MatrixInfo, row_lo: usize, row_hi: usize, col_lo: usize, col_hi: usize) bool {
    return linearSupported(info) and
        row_lo < row_hi and row_hi <= info.n and (row_lo % 128) == 0 and (row_hi % 128) == 0 and
        col_lo < col_hi and col_hi <= info.k and (col_lo % 128) == 0 and (col_hi % 128) == 0;
}

/// Upload an EXL3 linear `module` from `ck` directly (trellis, suh, svh) without dequantization.
pub fn loadLinear(L: anytype, ck: *core.Checkpoint, module: []const u8, comptime name: []const u8, args: anytype) !cuda.exl3.Weight {
    const info = try matrixInfo(ck, module);
    return loadLinearCut(L, ck, module, 0, info.n, 0, info.k, null, name, args);
}

/// Upload a 128-aligned slice [row_lo, row_hi) x [col_lo, col_hi) of an EXL3 linear `module` directly without dequantization.
/// Because EXL3 Hadamard transforms operate independently on 128-element blocks along both K and N, any 128-aligned slice is exact.
pub fn loadLinearCut(
    L: anytype,
    ck: *core.Checkpoint,
    module: []const u8,
    row_lo: usize,
    row_hi: usize,
    col_lo: usize,
    col_hi: usize,
    shared_suh: ?u64,
    comptime name: []const u8,
    args: anytype,
) !cuda.exl3.Weight {
    const info = try matrixInfo(ck, module);
    if (!linearCutSupported(info, row_lo, row_hi, col_lo, col_hi)) return error.UnreadableExl3;
    var buf: [256]u8 = undefined;
    const t = try ck.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{module}));
    const suh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.suh", .{module}));
    const svh = try ck.get(try std.fmt.bufPrint(&buf, "{s}.svh", .{module}));
    if (suh.dtype != .f16 or suh.numel() != info.k or svh.dtype != .f16 or svh.numel() != info.n) return error.UnreadableExl3;
    const sub_n = row_hi - row_lo;
    const sub_k = col_hi - col_lo;
    const tile = tileBytes(info.k2);
    const full_row_bytes = (info.n / 16) * tile;
    const kt0 = col_lo / 16;
    const kt_len = sub_k / 16;
    const nt0 = row_lo / 16;
    const nt_len = sub_n / 16;
    const keep_mod = @import("cuda_upload_owner.zig");
    const pt = if (row_lo == 0 and row_hi == info.n)
        try keep_mod.keep(L, try cuda.DeviceBuffer.fromHost(L.d, t.bytes[kt0 * full_row_bytes ..][0 .. kt_len * full_row_bytes]), name ++ ".t", args)
    else blk: {
        const sliced = try L.gpa.alloc(u8, kt_len * nt_len * tile);
        defer L.gpa.free(sliced);
        for (0..kt_len) |kr| {
            const src_off = (kt0 + kr) * full_row_bytes + nt0 * tile;
            @memcpy(sliced[kr * nt_len * tile ..][0 .. nt_len * tile], t.bytes[src_off..][0 .. nt_len * tile]);
        }
        break :blk try keep_mod.keep(L, try cuda.DeviceBuffer.fromHost(L.d, sliced), name ++ ".t", args);
    };
    const psuh = shared_suh orelse try keep_mod.keep(L, try cuda.DeviceBuffer.fromHost(L.d, suh.bytes[col_lo * 2 .. col_hi * 2]), name ++ ".suh", args);
    const psvh = try keep_mod.keep(L, try cuda.DeviceBuffer.fromHost(L.d, svh.bytes[row_lo * 2 .. row_hi * 2]), name ++ ".svh", args);
    const st = cuda.exl3.strides(sub_k, sub_n, info.k2, false);
    return .{
        .trellis = pt,
        .suh = psuh,
        .svh = psvh,
        .bias = 0,
        .k = @intCast(sub_k),
        .n = @intCast(sub_n),
        .halves = info.k2,
        .codebook = info.cb,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
}

/// Layer `i`'s EXL3 experts through `L` (cuda_weights' loader): gate, up by `cut`'s tile columns, down by its rows.
/// Every expert and projection keeps its own width (its trellis's last dimension); the tables hold them by expert.
pub fn load(L: anytype, i: u32, count: usize, dims: usize, inter: usize, cut: Span) !Experts {
    if (dims % 128 != 0 or cut.lo % 128 != 0 or cut.hi % 128 != 0) return error.UnreadableExl3;
    const width = cut.len();
    var out: Experts = undefined;
    out.shx = true;
    var layer_cb: ?cuda.exl3.Codebook = null;
    const k2s = try L.gpa.alloc(i32, 3 * count); // gate's, up's, down's by expert
    defer L.gpa.free(k2s);
    const Mat = struct { k: usize, n: usize, by_cols: bool };
    const mats = [_]Mat{
        .{ .k = dims, .n = inter, .by_cols = true },
        .{ .k = dims, .n = inter, .by_cols = true },
        .{ .k = inter, .n = dims, .by_cols = false },
    };
    var first_suh: ?[]const u8 = null;
    inline for (mats, .{ "gate_proj", "up_proj", "down_proj" }, .{ "gt", "ut", "dt" }, .{ "suh_g", "suh_u", "suh_d" }, .{ "svh_g", "svh_u", "svh_d" }, 0..) |m, proj, tw, su, sv, pi| {
        const kt = (if (m.by_cols) m.k else width) / 16; // the rank's tiles
        const nt = (if (m.by_cols) width else m.n) / 16;
        const mine = k2s[pi * count ..][0..count];
        for (0..count, mine) |e, *k2| {
            const cb = try readMarker(L, layer_cb, "layers.{d}.mlp.experts.{d}." ++ proj, .{ i, e });
            if (layer_cb) |prev| {
                if (prev != cb) return error.UnreadableExl3;
            } else layer_cb = cb;
            const t = try L.get("layers.{d}.mlp.experts.{d}." ++ proj ++ ".trellis", .{ i, e });
            if (refusalFor(t, m.k, m.n, cb)) |why| {
                std.log.err("{s}: {s} (shape {any}); GLM's CUDA experts read mcg or mul1 trellises of 1 to 8 bits", .{ L.last, why, t.shape[0..t.rank] });
                return error.UnreadableExl3;
            }
            const h = halvesFor(t.dim(2), cb).?;
            const tile = tileBytes(h);
            if (m.by_cols) { // every tile row, the rank's tile columns
                if (cut.lo == 0 and width == m.n) {
                    try L.host.appendSlice(L.gpa, t.bytes);
                } else {
                    const row = (m.n / 16) * tile;
                    for (0..kt) |r| try L.host.appendSlice(L.gpa, t.bytes[r * row + (cut.lo / 16) * tile ..][0 .. nt * tile]);
                }
            } else try L.host.appendSlice(L.gpa, t.bytes[(cut.lo / 16) * nt * tile ..][0 .. kt * nt * tile]); // its tile rows
            k2.* = @intCast(h);
        }
        const base = try L.put("layers.{d}.moe.exl3." ++ tw, .{i});
        var ptr: u64 = base;
        for (mine) |k2| { // each expert's trellis follows the one before, at its own width
            try L.host.appendSlice(L.gpa, std.mem.asBytes(&ptr));
            ptr += kt * nt * tileBytes(@intCast(k2));
        }
        @field(out, tw) = try L.put("layers.{d}.moe.exl3." ++ tw ++ "_ptrs", .{i});
        for (0..count) |e| { // suh: the input's scales (gate, up: every input; down: the rank's)
            const t = try L.get("layers.{d}.mlp.experts.{d}." ++ proj ++ ".suh", .{ i, e });
            if (t.dtype != .f16 or t.numel() != m.k) return error.UnreadableExl3;
            const own = if (m.by_cols) t.bytes else t.bytes[cut.lo * 2 .. cut.hi * 2];
            if (m.by_cols) { // one rotation shared by the layer's every gate and up input?
                if (first_suh) |f| (if (!std.mem.eql(u8, f, own)) {
                    out.shx = false;
                }) else first_suh = own;
            }
            try L.host.appendSlice(L.gpa, own);
        }
        @field(out, su) = try L.put("layers.{d}.moe.exl3." ++ su, .{i});
        for (0..count) |e| { // svh: the output's scales (gate, up: the rank's; down: every output)
            const t = try L.get("layers.{d}.mlp.experts.{d}." ++ proj ++ ".svh", .{ i, e });
            if (t.dtype != .f16 or t.numel() != m.n) return error.UnreadableExl3;
            try L.host.appendSlice(L.gpa, if (m.by_cols) t.bytes[cut.lo * 2 .. cut.hi * 2] else t.bytes);
        }
        @field(out, sv) = try L.put("layers.{d}.moe.exl3." ++ sv, .{i});
    }
    out.codebook = layer_cb orelse .mcg;
    out.uniform_gu = uniform(k2s[0 .. 2 * count]);
    out.uniform_d = uniform(k2s[2 * count ..]);
    const tabs = [3][]const i32{ k2s[0..count], k2s[count .. 2 * count], k2s[2 * count ..] };
    if (std.mem.eql(i32, tabs[0], tabs[1]) and std.mem.eql(i32, tabs[0], tabs[2])) { // one table, as a 4-bit layer has it
        try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(tabs[0]));
        out.k2 = try L.put("layers.{d}.moe.exl3.k2", .{i});
        out.k2_up = out.k2;
        out.k2_down = out.k2;
        return out;
    }
    var ptrs: [3]u64 = undefined;
    inline for (tabs, .{ "k2_gate", "k2_up", "k2_down" }, 0..) |tab, name, p| { // a table a distinct projection
        var same: ?u64 = null;
        for (tabs[0..p], ptrs[0..p]) |before, ptr| if (same == null and std.mem.eql(i32, before, tab)) {
            same = ptr;
        };
        ptrs[p] = same orelse blk: {
            try L.host.appendSlice(L.gpa, std.mem.sliceAsBytes(tab));
            break :blk try L.put("layers.{d}.moe.exl3." ++ name, .{i});
        };
    }
    out.k2, out.k2_up, out.k2_down = ptrs;
    return out;
}

/// The selected common EXL3 owner. This file adapts the family's checkpoint shard and slot layout only.
pub const Kernels = cuda.exl3_experts.Experts;
const common = cuda.exl3_experts;
pub const Scratch = struct { picks: u64, xg: u64, xu: u64, z: u64 };
pub const top_k = 8;
/// Rows a call to the common experts takes: each call reads every expert's weights, so a prompt pass needs few calls.
pub const chunk_rows = 1024;
/// The prompt item plan has no decode grouper's shared-memory cap; one call covers a supported whole prompt pass.
pub const prompt_rows = 4096;
/// The common module's layer: a width table a projection, and the widths the loader found uniform.
pub fn layer(w: Experts, count: usize, dims: usize, width: usize, limit: f32) common.Layer {
    return .{
        .gate = w.gt,
        .up = w.ut,
        .down = w.dt,
        .gate_k2 = w.tables()[0],
        .up_k2 = w.tables()[1],
        .down_k2 = w.tables()[2],
        .suh_g = w.suh_g,
        .suh_u = w.suh_u,
        .svh_g = w.svh_g,
        .svh_u = w.svh_u,
        .suh_d = w.suh_d,
        .svh_d = w.svh_d,
        .experts = count,
        .dims = dims,
        .width = width,
        .codebook = w.codebook,
        .limit = limit,
        .act_mode = 0,
        .uniform_k2 = if (w.uniform_gu == w.uniform_d) w.uniform_gu else 0,
        .uniform_k2_gu = w.uniform_gu,
        .uniform_k2_d = w.uniform_d,
        .shared_input = w.shx,
    };
}
/// A chunk's compacted picks ahead of the common scratch, 256-aligned; the usize keeps @min from narrowing to u7.
pub fn picksBytes(rows: usize) usize {
    const cap: usize = @min(rows, chunk_rows);
    return std.mem.alignForward(usize, cap * top_k * 4, 256);
}
/// The scratch `run` takes on `w`'s experts: the prompt kernels' when `prefill` and they take this layer, else the
/// grouped path's (a layer the prompt kernels refuse runs its prompt chunks there, in the same arena).
pub fn scratchFor(rows: usize, dims: usize, width: usize, prefill: bool, w: Experts) [4]usize {
    const l = layer(w, cuda.grouped.max_experts, dims, width, 0);
    if (prefill and common.prompt.eligible(l)) return .{ common.prompt.bytesFor(l, @min(rows, prompt_rows), top_k + 1, true) catch unreachable, 4, 4, 4 };
    const n: usize = @min(rows, chunk_rows);
    return .{ picksBytes(rows) + (common.scratchBytes(l, n, top_k) catch unreachable), 4, 4, 4 };
}
/// `scratchFor` a 4-bit layer (every projection 8 half-bits), `shx` its shared rotation.
pub fn scratchBytes(rows: usize, dims: usize, width: usize, prefill: bool, shx: bool) [4]usize {
    return scratchFor(rows, dims, width, prefill, .{ .gt = 0, .ut = 0, .dt = 0, .k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .uniform_gu = 8, .uniform_d = 8, .shx = shx });
}
/// `most` raised to `w`'s scratch, entry by entry: buffers every layer's experts run in take the largest.
pub fn mostScratch(most: *[4]usize, rows: usize, dims: usize, width: usize, prefill: bool, w: Experts) void {
    for (most, scratchFor(rows, dims, width, prefill, w)) |*m, v| m.* = @max(m.*, v);
}
/// `height` rows of `width` bytes, `spitch` apart at `src`, to `dpitch` apart at `dst`, in one call.
fn copyRows(stream: cuda.Stream, dst: u64, dpitch: usize, src: u64, spitch: usize, width: usize, height: usize, what: []const u8) !void {
    const m: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = spitch, .dst = dst, .dst_pitch = dpitch, .width = width, .height = height };
    try stream.d.check(stream.d.api.cuMemcpy2DAsync_v2(&m, stream.handle), what);
}
pub fn canAtomicSy(w: Experts, count: usize, dims: usize, width: usize, limit: f32) bool {
    return dims % 256 == 0 and width % 128 == 0 and common.prompt.canAtomicSy(layer(w, count, dims, width, limit));
}

pub fn runAtomicSy(k: *const Kernels, ek: *const experts.Kernels, stream: cuda.Stream, w: Experts, sc: Scratch, plan_buf: cuda.grouped.Plan, x: u64, x_stride: usize, picks: u64, wts: u64, slots: usize, rows: usize, count: usize, dims: usize, width: usize, limit: f32, sy: u64, zero_sy: bool) !void {
    if (slots != top_k + 1) return error.UnsupportedTopK;
    const l = layer(w, count, dims, width, limit);
    const scratch = try common.prompt.scratchFor(sc.picks, l, @min(rows, prompt_rows), slots, true);
    var at: usize = 0;
    while (at < rows) : (at += prompt_rows) {
        const n: usize = @min(prompt_rows, rows - at);
        try k.prompt.runAtomicSy(k, ek.router, stream, l, x + at * x_stride * 2, x_stride, picks + at * slots * 4, wts + at * slots * 4, n, scratch, plan_buf, sy + at * dims * 4, count, zero_sy);
    }
}

pub fn run(k: *const Kernels, ek: *const experts.Kernels, stream: cuda.Stream, w: Experts, sc: Scratch, plan_buf: cuda.grouped.Plan, x: u64, x_stride: usize, picks: u64, slots: usize, rows: usize, count: usize, dims: usize, width: usize, limit: f32, prompt: bool, ey: u64, xd: u64) !void {
    _ = xd;
    if (slots != top_k + 1) return error.UnsupportedTopK;
    if (dims % 256 != 0 or width % 128 != 0) return error.UnreadableExl3;
    const l = layer(w, count, dims, width, limit);
    if (prompt and common.prompt.eligible(l)) {
        const scratch = try common.prompt.scratchFor(sc.picks, l, @min(rows, prompt_rows), slots, true);
        var at: usize = 0;
        while (at < rows) : (at += prompt_rows) {
            const n: usize = @min(prompt_rows, rows - at);
            try k.prompt.run(k, ek.router, stream, l, x + at * x_stride * 2, x_stride, picks + at * slots * 4, n, scratch, plan_buf, ey + at * slots * dims * 4, count);
        }
        return;
    }
    return compact(k, stream, w, sc, x, x_stride, picks, slots, rows, count, dims, width, limit, ey);
}

/// Compact routed picks and output for decode or prompt layers without the whole-pass kernel.
fn compact(k: *const Kernels, stream: cuda.Stream, w: Experts, sc: Scratch, x: u64, x_stride: usize, picks: u64, slots: usize, rows: usize, count: usize, dims: usize, width: usize, limit: f32, ey: u64) !void {
    const l = layer(w, count, dims, width, limit);
    const cap: usize = @min(rows, chunk_rows);
    const arena = sc.picks + picksBytes(rows);
    const ws = common.prompt.widths(l);
    const can_strided = (l.codebook == .mcg and (ws.gu == 4 or ws.gu == 6 or ws.gu == 8)) or
        (l.codebook == .mul1 and (ws.gu == 4 or ws.gu == 5));
    var at: usize = 0;
    while (at < rows) : (at += chunk_rows) {
        const n: usize = @min(chunk_rows, rows - at);
        const scratch = try common.scratch(arena, l, cap, top_k);
        if (can_strided) {
            try k.runSlotsStrided(stream, l, x + at * x_stride * 2, x_stride, .bf16, picks + at * slots * 4, slots, n, ey + at * slots * dims * 4, slots, scratch);
        } else {
            try copyRows(stream, sc.picks, top_k * 4, picks + at * slots * 4, slots * 4, top_k * 4, n, "EXL3 compact route rows");
            try k.runSlots(stream, l, x + at * x_stride * 2, x_stride, .bf16, sc.picks, n, scratch);
            const output = scratch.y;
            try copyRows(stream, ey + at * slots * dims * 4, slots * dims * 4, output, top_k * dims * 4, top_k * dims * 4, n, "EXL3 routed output slots");
        }
    }
}

test {
    _ = @import("cuda_exl3_test.zig");
}

test "a chunk's compacted picks end before the common scratch at every row count" {
    for (1..3 * chunk_rows) |rows| {
        const cap: usize = @min(rows, chunk_rows);
        try std.testing.expect(picksBytes(rows) >= cap * top_k * 4);
        try std.testing.expectEqual(@as(usize, 0), picksBytes(rows) % 256);
    }
}

test "GLM's routed experts run on the common EXL3 module's kernels" {
    try std.testing.expect(Kernels == cuda.exl3_experts.Experts);
}
