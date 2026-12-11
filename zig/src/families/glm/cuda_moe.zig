//! GLM-5.3-Flash's MoE on CUDA, a rank's share of the Python family's moe_block: top-8 plus shared, grouped NVFP4.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");
const experts = @import("cuda_experts.zig");
const exl3 = @import("cuda_exl3.zig");
const prof_mod = @import("cuda_prof.zig");
const projection = @import("cuda_proj.zig");

/// One MoE layer on a rank: router (bf16 [count][dims]) and fp32 bias, routed experts, shared [gate | up] and down.
pub const Layer = struct {
    router: u64,
    bias: u64,
    routed: cuda.experts.Layer, // NVFP4 experts, or only the shape (width, dims, limit) when `exl3` holds them
    exl3: ?exl3.Experts = null,
    count: usize,
    shared_gu: projection.Proj, // as the checkpoint stores them: bf16, block FP8 or the MTP's MXFP8
    shared_down: projection.Proj,
    shared: usize,
    top_k: usize,
    scale: f32,
    norm: bool,
};

/// The block's scratch for up to `rows` rows (forward.Buffers' MoE part).
pub const Scratch = struct {
    mlog: u64, // fp32 [rows][count]
    router_part: u64, // fp32 [router_ks][rows][count]
    pick: u64, // i32 [rows][top_k + 1]
    wts: u64, // fp32 [rows][top_k + 1]
    plan: cuda.grouped.Plan,
    eact: u64, // bf16 [rows (top_k + 1)][width]
    ey: u64, // [rows][top_k + 1][dims]: fp32, bf16 in a prompt chunk
    sgu: u64, // bf16 [rows][2 shared]
    sact: u64, // bf16 [rows][shared]
    sxs: u64, // fp32 [rows][shared / 64]
    sy: u64, // fp32 [rows][dims]
    mm_part: u64, // fp32 split-K partials of the shared expert's matmuls
    x3: exl3.Scratch = .{ .picks = 0, .xg = 0, .xu = 0, .z = 0 }, // EXL3 experts (eact holds their down inputs)
};

/// The kernels the block runs: the captured Triton set, the grouped NVFP4 experts, the plan, and glm_ops.
pub const Kernels = struct { set: glue.Set, experts: *const experts.Kernels, exl3: *const exl3.Kernels, put_slot: cuda.Function, prof: ?*prof_mod.Prof = null };

/// forward.moe_block: out [rows][dims] fp32 partial; `prompt`: 64-pair items, the prompt kernels, bf16 slot rows.
pub fn block(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, prompt: bool, out: u64) !void {
    try body(k, stream, l, s, x, x_stride, rows, prompt);
    try fill(k, stream, l, s, x, x_stride, 0, rows, prompt, out);
}

/// Whether this MoE layer supports atomic-sy prompt accumulation (skips 8-slot ey DRAM traffic).
pub fn canAtomicSy(l: Layer) bool {
    const w = l.exl3 orelse return false;
    return exl3.canAtomicSy(w, l.count, l.routed.dims, l.routed.width, l.routed.limit);
}

/// Prefill MoE body accumulating weighted routed outputs into int32 fixed-point `s.ey[rows, D]` (100% bit-deterministic).
pub fn bodyAtomicSy(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, zero_ey: bool) !void {
    const d = l.routed.dims;
    const slots = l.top_k + 1;
    var stamp = prof_mod.span(k.prof, stream, .router);
    try glue.router(k.set, stream, x, x_stride, l.router, s.mlog, s.router_part, rows, d, l.count);
    try glue.select(k.set, stream, s.mlog, l.bias, s.pick, s.wts, rows, l.top_k, l.count, l.scale, l.norm);
    stamp.end();
    stamp = prof_mod.span(k.prof, stream, .experts);
    defer stamp.end();
    if (k.prof) |p| p.mark(stream, .router);
    defer if (k.prof) |p| p.mark(stream, .routed);
    return exl3.runAtomicSy(k.exl3, k.experts, stream, l.exl3.?, s.x3, s.plan, x, x_stride, s.pick, s.wts, slots, rows, l.count, d, l.routed.width, l.routed.limit, s.ey, zero_ey);
}

/// The block up to its fill: the router, the top-k pick, the plan and the routed experts into the slot rows.
pub fn body(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, prompt: bool) !void {
    const d = l.routed.dims;
    const slots = l.top_k + 1;
    const shared_id: i32 = @intCast(l.count);
    var stamp = prof_mod.span(k.prof, stream, .router);
    try glue.router(k.set, stream, x, x_stride, l.router, s.mlog, s.router_part, rows, d, l.count);
    try glue.select(k.set, stream, s.mlog, l.bias, s.pick, s.wts, rows, l.top_k, l.count, l.scale, l.norm);
    stamp.end();
    stamp = prof_mod.span(k.prof, stream, .experts);
    defer stamp.end();
    if (k.prof) |p| p.mark(stream, .router);
    defer if (k.prof) |p| p.mark(stream, .routed);
    if (l.exl3) |w| return exl3.run(k.exl3, k.experts, stream, w, s.x3, s.plan, x, x_stride, s.pick, slots, rows, l.count, d, l.routed.width, l.routed.limit, prompt, s.ey, s.eact);
    const plan: experts.Plan = .{ .route = s.plan, .slots = slots, .experts = l.count + 1, .prompt = prompt, .fact = !prompt and k.experts.fact and l.routed.format == .nvfp4 };
    try experts.route(k.experts, stream, s.pick, rows * slots, plan);
    try experts.run(k.experts, stream, .gate_up, l.routed, plan, x, x_stride, rows, s.eact, shared_id);
    try experts.run(k.experts, stream, if (prompt) .down else .down_f32, l.routed, plan, s.eact, l.routed.width, rows, s.ey, shared_id);
}

/// Whether shared_down can write Q16 int32 directly into `s.ey` before atomic routed accumulation (eliminates memset + sy).
pub fn canSharedToEyI32(k: Kernels, l: Layer, rows: usize) bool {
    return projection.canMatmulQ16(k.set, l.shared_down, rows, l.routed.dims, l.shared);
}

/// Shared expert writing Q16 int32 directly into `s.ey[lo..hi]` so `bodyAtomicSy(..., zero_ey=false)` adds routed outputs in place.
pub fn fillSharedToEyI32(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try projection.matmul(k.set, stream, l.shared_gu, x + lo * x_stride * 2, x_stride, s.sgu + lo * 2 * l.shared * 2, s.mm_part, n, 2 * l.shared, d, false);
    try glue.swiglu(k.set, stream, s.sgu + lo * 2 * l.shared * 2, s.sact + lo * l.shared * 2, s.sxs + lo * (l.shared / 64) * 4, l.routed.limit, n, l.shared);
    try projection.matmulQ16(k.set, stream, l.shared_down, s.sact + lo * l.shared * 2, l.shared, s.ey + lo * d * 4, s.mm_part, n, d, l.shared);
}

/// Shared expert into s.sy[lo..hi] without combining into out (for fused combine + hc_post_partial).
pub fn fillShared(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try projection.matmul(k.set, stream, l.shared_gu, x + lo * x_stride * 2, x_stride, s.sgu + lo * 2 * l.shared * 2, s.mm_part, n, 2 * l.shared, d, false);
    try glue.swiglu(k.set, stream, s.sgu + lo * 2 * l.shared * 2, s.sact + lo * l.shared * 2, s.sxs + lo * (l.shared / 64) * 4, l.routed.limit, n, l.shared);
    try projection.matmul(k.set, stream, l.shared_down, s.sact + lo * l.shared * 2, l.shared, s.sy + lo * d * 4, s.mm_part, n, d, l.shared, true);
}

/// moe_block's fill of rows lo..hi: shared expert into the last slot, slot sum into out fp32 (any range, same bits).
pub fn fill(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, prompt: bool, out: u64) !void {
    try fillShared(k, stream, l, s, x, x_stride, lo, hi);
    return combineOnly(k, stream, l, s, lo, hi, prompt, out);
}

/// Slot sum of routed `s.ey` and precomputed shared `s.sy` into `out` fp32 (same bits as `fill`).
pub fn combineOnly(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, prompt: bool, out: u64) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const slots = l.top_k + 1;
    const n = hi - lo;
    const bf16_slots = prompt and l.exl3 == null; // the slot rows: bf16 in an NVFP4 prompt chunk, else fp32
    const eb: usize = if (bf16_slots) 2 else 4;
    try glue.combineShared(k.set, stream, s.ey + lo * slots * d * eb, !bf16_slots, s.sy + lo * d * 4, s.wts + lo * slots * 4, out, n, d, slots);
}

/// moe_block's fill of rows lo..hi when bodyAtomicSy accumulated Q16 int32 routed outputs into s.ey[rows, D].
pub fn fillAtomic(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, out: u64) !void {
    try fillShared(k, stream, l, s, x, x_stride, lo, hi);
    return combineAtomicOnly(k, stream, l, s, lo, hi, out);
}

/// Same as `fillAtomic` when `s.sy[lo..hi]` was already computed by `fillShared`.
pub fn combineAtomicOnly(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try glue.combineShared(k.set, stream, s.ey + lo * d * 4, true, s.sy + lo * d * 4, s.wts, out, n, d, 0);
}

/// Same as `fillAtomic`, writing BF16 partial directly (pieced BF16 split partials).
pub fn fillAtomicBf16(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, out: u64) !void {
    try fillShared(k, stream, l, s, x, x_stride, lo, hi);
    return combineAtomicOnlyBf16(k, stream, l, s, lo, hi, out);
}

/// Same as `fillAtomicBf16` when `s.sy[lo..hi]` was already computed by `fillShared`.
pub fn combineAtomicOnlyBf16(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try glue.combineSharedBf16(k.set, stream, s.ey + lo * d * 4, s.sy + lo * d * 4, s.wts, out, n, d);
}

/// moe_block's fill of rows lo..hi when fillSharedToEyI32 + bodyAtomicSy already accumulated both into s.ey[rows, D] Q16 int32.
pub fn fillAtomicEyOnly(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try glue.combineShared(k.set, stream, s.ey + lo * d * 4, true, 0, s.wts, out, n, d, 0);
}

/// Same as `fillAtomicEyOnly`, writing BF16 partial directly (pairBody BF16 split partials).
pub fn fillAtomicEyOnlyBf16(k: Kernels, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    const stamp = prof_mod.span(k.prof, stream, .shared_expert);
    defer stamp.end();
    const d = l.routed.dims;
    const n = hi - lo;
    try glue.combineSharedBf16(k.set, stream, s.ey + lo * d * 4, 0, s.wts, out, n, d);
}
