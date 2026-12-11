//! GLM-5.3-Flash's TP forward on CUDA (the Python family's forward.compute and commit), partials over NCCL or copied.

const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const weights = @import("cuda_weights.zig");
const glue = @import("cuda_glue.zig");
const kda = cuda.kda;
const b16 = @import("cuda_b16.zig");
const projection = @import("cuda_proj.zig");
const latent = @import("cuda_latent.zig");
const sparse = @import("cuda_sparse.zig");
const experts = @import("cuda_experts.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const mlp = @import("cuda_mlp.zig");
const moe = @import("cuda_moe.zig");
const quant = @import("cuda_quant.zig");
const q4 = @import("cuda_q4.zig");
const taps_mod = @import("cuda_taps.zig");
const state = @import("cuda_state.zig");
const mm_mod = @import("cuda_mm.zig");
const prof_mod = @import("cuda_prof.zig");
const images_mod = @import("cuda_images.zig");
const exl3 = @import("cuda_exl3.zig");
const shared = @import("cuda_shared.zig");
const index_mod = @import("cuda_index.zig");
const l2pf_mod = @import("cuda_l2pf.zig");
const pieces_mod = @import("cuda_forward_pieces.zig");
const kv_attn = @import("cuda_kv_shard_attn.zig");

pub const prefill_rows = state.prefill_rows;
pub const solo_rows = state.solo_rows;
pub const pair4096_rows = state.pair4096_rows;
pub const window_rows = state.window_rows;
pub const State = state.State;
pub const Buffers = state.Buffers;

/// The modules a forward launches from: our fatbins.
pub const Modules = struct {
    glue: glue.Kernels,
    mods: [8]cuda.Module,
    kda: kda.Kernels,
    lane: cuda.qmmf.Lane, // the NVFP4 linears' decode rows (qlinear)
    prompt: cuda.nvfp4.Prompt, // and their prompt rows
    experts: experts.Kernels,
    exl3: exl3.Kernels, // an EXL3 checkpoint's routed experts
    exl3_linear: cuda.exl3.Linear, // native EXL3 dense decode (1..128 rows)
    exl3_pfd: cuda.exl3.Pfdense, // native EXL3 dense prefill (5/6 bpw)
    mm: mm_mod.Kernels, // glm_mm: the bf16 linears on tiled weights
    index: ?index_mod.Kernels, // TF_GLM_INDEX_CUDA: a prompt chunk's indexer scores and pools (glm_index)
    dsel: bool, // TF_GLM_DSEL (default on): a decode window's DSA select on many CTAs (cuda_sparse.decodeSelect)
    tiled: bool = false, // eligible bf16 linears are tiled; KDA inputs with uneven strides retain their row-major path
    packs: ?*const mm_mod.Packed = null, // the linears packed to 4, 6 or 8 bits (TF_GLM_DENSE_BITS, _HEAD_BITS)
    copy_rows: cuda.Function,
    put_slot: cuda.Function,
    pack_dense: cuda.Function,
    quant: quant.Kernels,
    q4: q4.Kernels,

    /// `block32`: a csf0_v1 checkpoint's block 32 experts' image too, for its codes' values (experts.wantsBlock32).
    pub fn load(d: *const cuda.Driver, ctx: *const cuda.Context, block32: ?cuda.experts32.Values) !Modules {
        const k = cuda.kernels;
        var m: Modules = undefined;
        var n: usize = 0;
        errdefer for (m.mods[0..n]) |*x| x.unload();
        for (&m.mods, [_][]const u8{ k.glm_kda, k.glm_ops, k.experts, k.affine4_pack, k.glm_quant, k.qmm_group, k.glm_glue, k.glm_mm }) |*x, image| {
            x.* = try cuda.Module.load(d, image);
            n += 1;
        }
        m.lane = try cuda.qmmf.Lane.load(d, @intCast(try ctx.attribute(.compute_capability_major)));
        m.lane.pdl = @import("cuda_pdl.zig").on();
        errdefer m.lane.unload();
        m.prompt = try cuda.nvfp4.Prompt.load(d);
        errdefer m.prompt.unload();
        m.kda = try kda.Kernels.load(m.mods[0]);
        m.kda.pdl = @import("cuda_pdl.zig").on();
        m.experts = try experts.Kernels.load(d, m.mods[2], @intCast(try ctx.attribute(.multiprocessor_count)), block32);
        errdefer m.experts.unload();
        m.copy_rows = try m.mods[1].function("tf_glm_copy_rows");
        m.put_slot = try m.mods[1].function("tf_glm_put_slot");
        m.pack_dense = try m.mods[3].function("tf_pack_dense");
        m.quant = try quant.Kernels.load(m.mods[4]);
        m.q4 = try q4.Kernels.load(m.mods[5], m.mods[3], ctx);
        m.glue = try glue.Kernels.load(m.mods[6]);
        m.exl3 = try exl3.Kernels.load(d);
        errdefer m.exl3.unload();
        m.exl3_linear = try cuda.exl3.Linear.load(d);
        errdefer m.exl3_linear.unload();
        m.exl3_pfd = try cuda.exl3.Pfdense.load(d);
        errdefer m.exl3_pfd.unload();
        m.mm = try mm_mod.Kernels.load(m.mods[7]);
        m.index = null;
        errdefer if (m.index) |*x| x.unload();
        const mode = index_mod.Mode.read() catch return error.BadIndexSetting;
        if (mode != .off) m.index = index_mod.Kernels.load(d, k.glm_index, mode) catch |err| blk: {
            std.log.warn("glm: the indexer kernels are not used ({t}); prompt chunks use tf_glm_scores, as with TF_GLM_INDEX_CUDA=0", .{err});
            break :blk null;
        };
        m.dsel = try @import("sys").environment.read(bool, "TF_GLM_DSEL", true);
        if (!m.dsel) std.log.warn("TF_GLM_DSEL=0: a decode window's DSA select keeps one 1,024-thread CTA a row", .{});
        m.tiled = false;
        m.packs = null; // `m` starts undefined: the field default does not apply
        return m;
    }

    /// What weights.load runs: the dense packing, the FP8 lane, EXL3 dequant, and the MTP head's quantizers and 4-bit tiling.
    pub fn tools(m: *const Modules) weights.Tools {
        return .{ .pack_dense = m.pack_dense, .lane = &m.lane, .exl3 = &m.exl3, .quant = &m.quant, .q4 = &m.q4 };
    }

    pub fn ops(m: *const Modules) cuda.Module {
        return m.mods[1];
    }

    pub fn deinit(m: *Modules) void {
        if (m.index) |*x| x.unload();
        m.exl3_pfd.unload();
        m.exl3_linear.unload();
        m.exl3.unload();
        for (&m.mods) |*x| x.unload();
        m.lane.unload();
        m.prompt.unload();
        m.experts.unload();
        m.* = undefined;
    }
};

pub const row_step = pieces_mod.row_step;
pub const max_pieces = pieces_mod.max_pieces;
pub const ranges = pieces_mod.ranges;
pub const Pieces = pieces_mod.Pieces;

/// How the ranks' partials meet: every rank in-process copying into the others' slots, or one rank over NCCL.
pub const Exchange = union(enum) {
    local,
    // collective: the boundary's gathers through it (the group's RoCE route once installed); side streams stay raw
    nccl: struct { lib: *const cuda.nccl.Library, comm: cuda.nccl.Comm, collective: ?@import("tp").Collective = null },
};

/// One rank of the forward: its weights, its sequence's caches, the window's buffers.
pub const Rank = struct {
    w: *const weights.Weights,
    st: *State,
    b: *Buffers,
    /// A shared window (Buffers.initShared): each stream's rows in row order; empty: every row on `st`.
    segs: []const Seg = &.{},
};

/// The engine's image rows and the sequence the forward runs on (they splice into that sequence's rows only).
pub const ImageRows = struct { v: *images_mod.Images, slot: u32 };

/// One stream's rows of a shared window: rows row0..row0 + rows, on sequence `st` from its position.
pub const Seg = struct { st: *State, row0: usize, rows: usize };

var kda_jflush_cached: std.atomic.Value(u32) = .init(0); // 0=unset, >0=flush threshold in rows (1..window_rows)
fn kdaJflush() usize {
    const v = kda_jflush_cached.load(.monotonic);
    if (v != 0) return v;
    const raw: u32 = if (std.c.getenv("TF_GLM_KDA_JFLUSH")) |s|
        std.fmt.parseInt(u32, std.mem.span(s), 10) catch 8
    else
        8;
    const clamped: u32 = std.math.clamp(raw, 1, @as(u32, window_rows));
    kda_jflush_cached.store(clamped, .monotonic);
    return clamped;
}

var l2pf_rmax_cached: std.atomic.Value(u32) = .init(0); // 0=unset, 1=use path default, >1=env value + 1
fn l2pfRmax(is_mul1: bool) usize {
    const v = l2pf_rmax_cached.load(.monotonic);
    if (v != 0) return if (v == 1) (if (is_mul1) 5 else 16) else @as(usize, v - 1);
    const parsed: u32 = if (std.c.getenv("TF_GLM_L2PF_RMAX")) |s|
        std.fmt.parseInt(u32, std.mem.span(s), 10) catch 0
    else
        0;
    const stored: u32 = if (parsed == 0) 1 else parsed + 1;
    l2pf_rmax_cached.store(stored, .monotonic);
    return if (stored == 1) (if (is_mul1) 5 else 16) else @as(usize, stored - 1);
}

pub const Forward = struct {
    d: *const cuda.Driver,
    m: *const Modules,
    stream: cuda.Stream,
    ranks: []const Rank, // every rank of a local check, or this process's one
    exchange: Exchange,
    kda_wide: bool = true, // TF_GLM_KDA_DECODE_WIDE (the Python family's default): decode windows on KDA's three-kernel chain
    pieces: ?*const Pieces = null, // a prompt chunk's exchanges in row pieces on a second stream (null: whole)
    split: bool = true, // TF_GLM_PREFILL_REDUCE=split (the default with send/recv): each rank glues its own rows
    ring: bool = false, // TF_GLM_PREFILL_REDUCE=ring: split, its exchanges passed along the ring (cuda_relay)
    images: ?ImageRows = null, // a prompt pass's image rows over their placeholders' embeddings (its sequence only)
    prof: ?*prof_mod.Prof = null, // TF_GLM_PROF=1: events between the sections
    taps: ?taps_mod.Taps = null, // DFlash2 (--drafter): the tapped layers' rows, after each such layer
    index_split: bool = false, // TF_GLM_INDEX_SPLIT: this prompt chunk's indexer rows split across the ranks (rank 0's choice)
    l2pf: ?*const l2pf_mod.L2pf = null, // TF_GLM_L2PF: a decode window's sites read their next weights into L2
    kv: ?*const kv_attn.Ctx = null, // TF_GLM_KV_SHARD: owner-computed attention's exchange room (null: unsharded)
    skip_finish: bool = false, // non-final prefill chunk with no prompt_logprobs/MTP: skip streamMean + final norm + head
    shared_in_ffn: bool = false, // pairBody: write shared_down directly into Q16 s.ey before atomic routed MoE (skips memset + s.sy)

    /// TF_GLM_L2PF on this forward: a decode window of this process's one rank (a prompt chunk reads at full rate).
    pub fn prefetch(f: *const Forward) ?*const l2pf_mod.L2pf {
        return if (f.ranks.len == 1 and !f.ranks[0].b.prefill) f.l2pf else null;
    }

    pub fn set(f: *const Forward) glue.Set {
        return .{ .glue = &f.m.glue, .index = if (f.m.index) |*x| x else null, .mm = if (f.m.tiled) &f.m.mm else null, .packs = f.m.packs, .prompt = f.ranks[0].b.prefill, .linear = .{ .lane = &f.m.lane }, .exl3_linear = &f.m.exl3_linear, .exl3_pfd = &f.m.exl3_pfd, .exl3_scratch = f.ranks[0].b.exl3, .copy_rows = f.m.copy_rows, .dsel = f.m.dsel };
    }

    /// The layer sums' boundary (cuda_boundary.zig): every rank's fp32 partial into every gathered buffer.
    pub fn resolve(f: *const Forward, rows: usize) !void {
        return @import("cuda_boundary.zig").resolve(f, rows);
    }

    fn slot(r: Rank, rows: usize) u64 {
        return r.b.gathered + r.w.share.rank * rows * r.w.config.hidden * 4;
    }

    /// forward._pre: hc_pre of every row at a site into b.normed, xs, post and comb.
    pub fn pre(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        try glue.hcPre(f.set(), f.stream, b.x, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

var atomic_sy_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn exl3AtomicSyOn() bool {
    const v = atomic_sy_state.load(.monotonic);
    if (v != 0) return v == 2;
    const on = if (std.c.getenv("TF_GLM_EXL3_ATOMIC_SY")) |s| s[0] != '0' else true;
    atomic_sy_state.store(if (on) 2 else 1, .monotonic);
    return on;
}

    fn postPreFrom(f: *const Forward, r: Rank, g: u64, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        try glue.hcPostPre(f.set(), f.stream, b.x, g, b.post, b.comb, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

    fn postPre(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        return f.postPreFrom(r, r.b.gathered, hc, norm, rows);
    }

    fn postPreDecTp(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        try glue.hcPostPreDecTp(f.set(), f.stream, b.x, b.gathered, b.post, b.comb, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc, r.w.share.world);
    }

    fn postPreBf16(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        try glue.hcPostPreBf16(f.set(), f.stream, b.x, b.gathered, b.post, b.comb, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

    fn postCombineAtomic(f: *const Forward, r: Rank, rows: usize, read_sy: bool) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        const sy: u64 = if (read_sy) b.moe.sy else 0;
        try glue.combineHcPost(f.set(), f.stream, b.moe.ey, true, sy, b.moe.wts, b.x, b.x, b.post, b.comb, rows, c.hidden, 0);
    }

    fn postPreCombineAtomic(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, rows: usize, read_sy: bool) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        const sy: u64 = if (read_sy) b.moe.sy else 0;
        try glue.hcPostPreCombine(f.set(), f.stream, b.x, b.moe.ey, true, sy, b.moe.wts, 0, b.post, b.comb, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

    fn postPreCombine(f: *const Forward, r: Rank, m: moe.Layer, hc: weights.Hc, norm: glue.Norm, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        const y_f32 = !b.prefill or m.exl3 != null;
        try glue.hcPostPreCombine(f.set(), f.stream, b.x, b.moe.ey, y_f32, b.moe.sy, b.moe.wts, m.top_k + 1, b.post, b.comb, hc.fn_w, hc.base, hc.scale, norm, b.normed, b.xs, b.post, b.comb, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, rows, c.hidden, c.hc);
    }

    fn postCombineAt(f: *const Forward, r: Rank, m: moe.Layer, x_in: u64, x_out: u64, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        const y_f32 = !b.prefill or m.exl3 != null;
        try glue.combineHcPost(f.set(), f.stream, b.moe.ey, y_f32, b.moe.sy, b.moe.wts, x_in, x_out, b.post, b.comb, rows, c.hidden, m.top_k + 1);
    }

    fn postCombine(f: *const Forward, r: Rank, m: moe.Layer, rows: usize) !void {
        return f.postCombineAt(r, m, r.b.x, r.b.x, rows);
    }

    fn postFrom(f: *const Forward, r: Rank, g: u64, rows: usize) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        try glue.hcPost(f.set(), f.stream, r.b.x, r.b.x, g, r.b.post, r.b.comb, rows, c.hidden, c.hc, r.w.share.world);
    }

    fn post(f: *const Forward, r: Rank, rows: usize) !void {
        return f.postFrom(r, r.b.gathered, rows);
    }

    /// forward._mixer: the layer's KDA or DSA block on b.normed; `li`/`di`: its index among loaded KDA / DSA layers.
    pub fn mixer(f: *const Forward, r: Rank, l: weights.Layer, li: usize, di: usize, rows: usize, nch: usize, out: ?u64) !void {
        return f.mixerOut(r, l, li, di, rows, nch, out, true);
    }

    fn mixerOut(f: *const Forward, r: Rank, l: weights.Layer, li: usize, di: usize, rows: usize, nch: usize, out: ?u64, wide: bool) !void {
        const c = &r.w.config;
        const b = r.b;
        const st = r.st;
        switch (l.mixer) {
            .kda => |k| {
                const cur = st.cur[li];
                var s = b.kda;
                s.p = if (b.prefill) b.kproj else st.proj + li * st.proj_layer * 2;
                s.saves.state_out = st.recAt(1 - cur, li);
                const conv = st.conv + li * 3 * st.conv_c * 2;
                const o_site: ?l2pf_mod.At = if (f.prefetch()) |p| .{ .l2 = p, .layer = l.index } else null;
                if (!b.prefill and f.kda_wide and f.m.kda.lazyReady()) {
                    const kv = li * window_rows * st.heads * kda.dk;
                    const sk = st.save_k + kv * 4;
                    const sv = st.save_v + kv * 2;
                    const sg = st.save_g + kv * 4;
                    const sb = st.save_b + li * window_rows * st.heads * 4;
                    const d = st.deferred_keep;
                    if (st.deferred_flush) {
                        const lz: kda.Lazy = .{ .prev_k = sk, .prev_v = sv, .prev_g = sg, .prev_b = sb, .prev_rows = d, .flush = true };
                        try kda_block.bodyProfileLazy(f.set(), &f.m.kda, f.stream, k, s, b.normed, c.hidden, rows, conv, st.recAt(cur, li), lz, f.prof, o_site);
                        st.cur[li] = 1 - cur;
                    } else {
                        const row_off = d * st.heads * kda.dk;
                        s.saves.k = sk + row_off * 4;
                        s.saves.v = sv + row_off * 2;
                        s.saves.g = sg + row_off * 4;
                        s.saves.b = sb + d * st.heads * 4;
                        const lz: ?kda.Lazy = if (d > 0) .{ .prev_k = sk, .prev_v = sv, .prev_g = sg, .prev_b = sb, .prev_rows = d, .flush = false } else null;
                        try kda_block.bodyProfileLazy(f.set(), &f.m.kda, f.stream, k, s, b.normed, c.hidden, rows, conv, st.recAt(cur, li), lz, f.prof, o_site);
                    }
                } else {
                    if (!b.prefill) { // a window's saved rows stay with the layer until its commit
                        const kv = li * window_rows * st.heads * kda.dk;
                        s.saves.k = st.save_k + kv * 4;
                        s.saves.v = st.save_v + kv * 2;
                        s.saves.g = st.save_g + kv * 4;
                        s.saves.b = st.save_b + li * window_rows * st.heads * 4;
                    }
                    try kda_block.bodyProfile(f.set(), &f.m.kda, f.stream, k, s, b.normed, c.hidden, rows, conv, st.recAt(cur, li), !b.prefill and f.kda_wide, b.prefill, f.prof, o_site);
                    if (b.prefill) st.cur[li] = 1 - cur; // a prompt chunk keeps every row: the layer commits now
                }
                if (out) |o| try kda_block.fillOut(f.set(), f.stream, k, s, 0, rows, o, wide);
            },
            .mla => |a| {
                const k: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops(), .prof = f.prof, .split = f.indexSplit(r) };
                // TF_GLM_KV_SHARD: one rank holds this sequence's latent rows, so it attends for both ranks' heads
                if (kv_attn.wanted(f, r)) try kv_attn.single(f, r, a, di, rows, nch, k) else try dsa_block.body(k, f.stream, a, st.caches[di], b.dsa, b.normed, c.hidden, rows, st.pos_dev, st.pos, nch, b.part_rows);
                if (out) |o| try dsa_block.fillOut(f.set(), f.stream, a, b.dsa, 0, rows, o, wide);
            },
        }
    }

    /// A prompt chunk's indexer rows split across the ranks (index_split) over NCCL; in-process ranks pick every row.
    fn indexSplit(f: *const Forward, r: Rank) ?sparse.Split {
        if (!f.index_split or !r.b.prefill) return null;
        return switch (f.exchange) {
            .local => null,
            .nccl => |x| .{ .lib = x.lib, .comm = x.comm, .rank = r.w.share.rank, .world = r.w.share.world },
        };
    }

    /// forward._ffn: the dense MLP or MoE block on b.normed into this rank's slot.
    pub fn ffn(f: *const Forward, r: Rank, l: weights.Layer, rows: usize, out: ?u64) !void {
        return f.ffnOut(r, l, rows, out, true);
    }

    fn usePiecedAtomicSy(l: weights.Layer, rows: usize, prefill: bool) bool {
        return prefill and rows >= 128 and l.ffn == .moe and moe.canAtomicSy(l.ffn.moe) and exl3AtomicSyOn();
    }

    fn useSharedInFfn(f: *const Forward, l: weights.Layer, rows: usize, prefill: bool) bool {
        return f.shared_in_ffn and usePiecedAtomicSy(l, rows, prefill) and moe.canSharedToEyI32(f.moeKernels(), l.ffn.moe, rows);
    }

    fn ffnOut(f: *const Forward, r: Rank, l: weights.Layer, rows: usize, out: ?u64, wide: bool) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .ffn);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        switch (l.ffn) {
            .dense => |m| {
                try mlp.body(f.mlpKernels(), f.stream, m, b.dense, b.normed, c.hidden, rows, b.prefill);
                if (out) |o| try mlp.fillOut(f.mlpKernels(), f.stream, m, b.dense, 0, rows, b.prefill, o, wide);
            },
            .moe => |m| {
                if (out == null and usePiecedAtomicSy(l, rows, b.prefill)) {
                    if (f.useSharedInFfn(l, rows, b.prefill)) {
                        try moe.fillSharedToEyI32(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, 0, rows);
                        try moe.bodyAtomicSy(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, rows, false);
                    } else {
                        try moe.bodyAtomicSy(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, rows, true);
                    }
                    return;
                }
                try moe.body(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, rows, b.prefill);
                if (out) |o| try moe.fill(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, 0, rows, b.prefill, o);
            },
        }
    }

    fn mlpKernels(f: *const Forward) mlp.Kernels {
        return .{ .set = f.set(), .linear = .{ .lane = &f.m.lane, .nvfp4_prompt = &f.m.prompt }, .copy_rows = f.m.copy_rows };
    }

    fn moeKernels(f: *const Forward) moe.Kernels {
        return .{ .set = f.set(), .experts = &f.m.experts, .exl3 = &f.m.exl3, .put_slot = f.m.put_slot, .prof = f.prof };
    }

    pub const Site = enum { mixer, ffn };

    /// forward.out_proj's fill of rows lo..hi at a site of layer `l` into `out` (this rank's rows of a piece).
    pub fn fillRows(f: *const Forward, r: Rank, l: weights.Layer, site: Site, lo: usize, hi: usize, total_rows: usize, out: u64) !void {
        return f.fillRowsWide(r, l, site, lo, hi, total_rows, out, true);
    }

    pub fn canFillBf16(f: *const Forward, l: weights.Layer, site: Site, total_rows: usize, prefill: bool) bool {
        return switch (site) {
            .mixer => true,
            .ffn => switch (l.ffn) {
                .dense => true,
                .moe => f.useSharedInFfn(l, total_rows, prefill) or usePiecedAtomicSy(l, total_rows, prefill),
            },
        };
    }

    pub fn fillRowsWide(f: *const Forward, r: Rank, l: weights.Layer, site: Site, lo: usize, hi: usize, total_rows: usize, out: u64, wide: bool) !void {
        return f.fillRowsWideOpt(r, l, site, lo, hi, total_rows, out, wide, false);
    }

    pub fn fillRowsWideOpt(f: *const Forward, r: Rank, l: weights.Layer, site: Site, lo: usize, hi: usize, total_rows: usize, out: u64, wide: bool, skip_shared: bool) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .output_projection);
        defer stamp.end();
        const c = &r.w.config;
        const b = r.b;
        switch (site) {
            .mixer => switch (l.mixer) {
                .kda => |k| try kda_block.fillOut(f.set(), f.stream, k, b.kda, lo, hi, out, wide),
                .mla => |a| try dsa_block.fillOut(f.set(), f.stream, a, b.dsa, lo, hi, out, wide),
            },
            .ffn => switch (l.ffn) {
                .dense => |m| try mlp.fillOut(f.mlpKernels(), f.stream, m, b.dense, lo, hi, b.prefill, out, wide),
                .moe => |m| if (f.useSharedInFfn(l, total_rows, b.prefill))
                    (if (wide) try moe.fillAtomicEyOnly(f.moeKernels(), f.stream, m, b.moe, lo, hi, out) else try moe.fillAtomicEyOnlyBf16(f.moeKernels(), f.stream, m, b.moe, lo, hi, out))
                else if (usePiecedAtomicSy(l, total_rows, b.prefill))
                    (if (skip_shared)
                        (if (wide) try moe.combineAtomicOnly(f.moeKernels(), f.stream, m, b.moe, lo, hi, out) else try moe.combineAtomicOnlyBf16(f.moeKernels(), f.stream, m, b.moe, lo, hi, out))
                    else
                        (if (wide) try moe.fillAtomic(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, lo, hi, out) else try moe.fillAtomicBf16(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, lo, hi, out)))
                else
                    try moe.fill(f.moeKernels(), f.stream, m, b.moe, b.normed, c.hidden, lo, hi, b.prefill, out),
            },
        }
    }

    /// Piece [lo, hi)'s room in a rank's gathered buffer (pieces never share bytes): [world][hi - lo][dims] fp32.
    pub fn room(r: Rank, lo: usize) u64 {
        return r.b.gathered + r.w.share.world * lo * r.w.config.hidden * 4;
    }

    /// reduce.shares: [lo, hi) of the rows of a piece of `n` each rank owns: about equal, the first n % world one more.
    pub fn share(n: usize, world: usize, rank: usize) [2]usize {
        return cuda.rank_scatter.share(n, world, rank);
    }

    /// Whether piece [lo, lo + n) splits (TF_GLM_PREFILL_REDUCE=split): at least one row for every rank.
    pub fn splits(f: *const Forward, n: usize) bool {
        return f.split and n >= f.ranks[0].w.share.world;
    }

    pub fn copy(f: *const Forward, stream: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.handle), "cuMemcpyDtoDAsync");
    }

    const exchangePieces = @import("cuda_forward_pieces.zig").exchangePieces;
    const exchangePiecesOpt = @import("cuda_forward_pieces.zig").exchangePiecesOpt;

    /// hc_post of rows lo..hi from partials `g` [world][hi - lo][D] (a gathered room or a split one's own rows).
    fn postRows(f: *const Forward, r: Rank, lo: usize, hi: usize, g: u64) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        const x = b.x + lo * S * D * 2;
        try glue.hcPost(f.set(), f.stream, x, x, g, b.post + lo * S * 4, b.comb + lo * S * S * 4, hi - lo, D, S, r.w.share.world);
    }

    /// forward._pre of rows lo..hi.
    fn preRows(f: *const Forward, r: Rank, hc: weights.Hc, norm: glue.Norm, lo: usize, hi: usize) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        try glue.hcPre(f.set(), f.stream, b.x + lo * S * D * 2, hc.fn_w, hc.base, hc.scale, norm, b.normed + lo * D * 2, b.xs + lo * (D / 64) * 4, b.post + lo * S * 4, b.comb + lo * S * S * 4, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, hi - lo, D, S);
    }

    /// Fused hc_post + hc_pre of rows lo..hi from partials `g` [world][hi - lo][D] (optional zero-copy `own_part`).
    fn postPreRows(f: *const Forward, r: Rank, g: u64, own_part: u64, own_rank: c_int, hc: weights.Hc, norm: glue.Norm, lo: usize, hi: usize) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        try glue.hcPostPreTpOwn(f.set(), f.stream, b.x + lo * S * D * 2, g, own_part, own_rank, b.post + lo * S * 4, b.comb + lo * S * S * 4, hc.fn_w, hc.base, hc.scale, norm, b.normed + lo * D * 2, b.xs + lo * (D / 64) * 4, b.post + lo * S * 4, b.comb + lo * S * S * 4, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, hi - lo, D, S, r.w.share.world);
    }

    fn postPreRowsBf16(f: *const Forward, r: Rank, g: u64, own_part: u64, own_rank: c_int, hc: weights.Hc, norm: glue.Norm, lo: usize, hi: usize) !void {
        const c = &r.w.config;
        const b = r.b;
        const S: usize = c.hc;
        const D: usize = c.hidden;
        try glue.hcPostPreTpOwnBf16(f.set(), f.stream, b.x + lo * S * D * 2, g, own_part, own_rank, b.post + lo * S * 4, b.comb + lo * S * S * 4, hc.fn_w, hc.base, hc.scale, norm, b.normed + lo * D * 2, b.xs + lo * (D / 64) * 4, b.post + lo * S * 4, b.comb + lo * S * S * 4, b.hcpart, c.eps, c.hc_eps, c.sinkhorn, hi - lo, D, S, r.w.share.world);
    }

    /// Whether `glueRows` takes the fused `postPreRows` path (safe to skip rank's own partial D2D copy).
    pub fn canGlueZeroCopy(f: *const Forward, j: usize, site: Site, nr: usize) bool {
        const c = &f.ranks[0].w.config;
        return nr >= 64 and c.hidden == 4096 and c.hc == 4 and glue.hcMmaOn() and (site == .mixer or j + 1 < f.ranks[0].w.layers.len);
    }

    /// One piece's glue after a site: hc_post, then the next layer's hc_pre or (after the last layer) the stream mean.
    pub fn glueRows(f: *const Forward, r: Rank, j: usize, site: Site, lo: usize, hi: usize, g: u64) !void {
        return f.glueRowsOwn(r, j, site, lo, hi, g, 0, -1);
    }

    pub fn glueRowsOwn(f: *const Forward, r: Rank, j: usize, site: Site, lo: usize, hi: usize, g: u64, own_part: u64, own_rank: c_int) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const c = &r.w.config;
        const layers = r.w.layers;
        const nr = hi - lo;
        if (f.canGlueZeroCopy(j, site, nr)) {
            if (site == .mixer) return f.postPreRows(r, g, own_part, own_rank, layers[j].ffn_hc, layers[j].post_norm, lo, hi);
            return f.postPreRows(r, g, own_part, own_rank, layers[j + 1].attn_hc, layers[j + 1].in_norm, lo, hi);
        }
        try f.postRows(r, lo, hi, g);
        if (site == .mixer) return f.preRows(r, layers[j].ffn_hc, layers[j].post_norm, lo, hi);
        if (j + 1 < layers.len) return f.preRows(r, layers[j + 1].attn_hc, layers[j + 1].in_norm, lo, hi);
        try glue.streamMean(f.set(), f.stream, r.b.x + lo * c.hc * c.hidden * 2, r.b.hidden + lo * c.hidden * 2, hi - lo, c.hidden, c.hc);
    }

    pub fn glueRowsOwnBf16(f: *const Forward, r: Rank, j: usize, site: Site, lo: usize, hi: usize, g: u64, own_part: u64, own_rank: c_int) !void {
        const stamp = prof_mod.span(f.prof, f.stream, .glue);
        defer stamp.end();
        const layers = r.w.layers;
        if (site == .mixer) return f.postPreRowsBf16(r, g, own_part, own_rank, layers[j].ffn_hc, layers[j].post_norm, lo, hi);
        return f.postPreRowsBf16(r, g, own_part, own_rank, layers[j + 1].attn_hc, layers[j + 1].in_norm, lo, hi);
    }

    const gluePieces = @import("cuda_forward_pieces.zig").gluePieces;
    const gluePiecesBegin = @import("cuda_forward_pieces.zig").gluePiecesBegin;
    const awaitSharedPiece = @import("cuda_forward_pieces.zig").awaitSharedPiece;
    const awaitSharedFrom = @import("cuda_forward_pieces.zig").awaitSharedFrom;
    const tapPieces = @import("cuda_forward_pieces.zig").tapPieces;
    const shareTaps = @import("cuda_forward_pieces.zig").shareTaps;

    var pieced_overlap_state: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
    fn piecedOverlapOn() bool {
        const v = pieced_overlap_state.load(.monotonic);
        if (v != 0) return v == 2;
        const on = if (std.c.getenv("TF_GLM_PIECED_OVERLAP")) |s| s[0] != '0' else true;
        pieced_overlap_state.store(if (on) 2 else 1, .monotonic);
        return on;
    }

    fn mixerPrefillFrom(f: *const Forward, r: Rank, l: weights.Layer, li: usize, di: usize, prep_lo: usize, rows: usize, nch: usize) !void {
        const c = &r.w.config;
        const b = r.b;
        const st = r.st;
        switch (l.mixer) {
            .kda => |k| {
                const cur = st.cur[li];
                var s = b.kda;
                s.p = b.kproj;
                s.saves.state_out = st.recAt(1 - cur, li);
                const conv = st.conv + li * 3 * st.conv_c * 2;
                try kda_block.bodyProfileFrom(f.set(), &f.m.kda, f.stream, k, s, b.normed, c.hidden, prep_lo, rows, conv, st.recAt(cur, li), false, true, f.prof, null);
                st.cur[li] = 1 - cur;
            },
            .mla => |a| {
                const k: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops(), .prof = f.prof, .split = f.indexSplit(r) };
                try dsa_block.bodyFrom(k, f.stream, a, st.caches[di], b.dsa, b.normed, c.hidden, prep_lo, rows, st.pos_dev, st.pos, nch, b.part_rows);
            },
        }
    }

    /// forward.pieced_layers: a prompt chunk's layers with exchanges in row pieces; same kernels and bits as unpieced.
    fn pieced(f: *const Forward, p: *const Pieces, R: usize, cut: []const [2]usize) !void {
        const layers = f.ranks[0].w.layers;
        for (f.ranks) |r| try f.pre(r, r.w.layers[0].attn_hc, r.w.layers[0].in_norm, R);
        const overlap = cut.len >= 2 and f.ranks.len == 1 and f.ranks[0].segs.len == 0 and f.ranks[0].w.share.world > 1 and piecedOverlapOn();
        var li: usize = 0;
        var di: usize = 0;
        var prep_lo: usize = 0;
        for (layers, 0..) |_, j| {
            prof_mod.context(f.prof, j, null, .mixer);
            if (prep_lo > 0) {
                const r = f.ranks[0];
                try f.mixerPrefillFrom(r, r.w.layers[j], li, di, prep_lo, R, @min(latent.chunksFor(r.st.pos + R), r.b.nch));
                prep_lo = 0;
            } else {
                for (f.ranks) |r| if (r.segs.len > 0) try shared.mixer(f, r, r.w.layers[j], li, di, R, null) else try f.mixer(r, r.w.layers[j], li, di, R, @min(latent.chunksFor(r.st.pos + R), r.b.nch), null);
            }
            try f.exchangePieces(p, j, .mixer, cut);
            const sent_m = try f.gluePiecesBegin(p, j, .mixer, cut);
            const p0_shared = overlap and layers[j].ffn == .moe and usePiecedAtomicSy(layers[j], R, true) and !f.useSharedInFfn(layers[j], R, true);
            const p0_dense = overlap and layers[j].ffn == .dense;
            if (p0_shared) {
                try f.awaitSharedPiece(p, j, .mixer, sent_m, 0);
                prof_mod.context(f.prof, j, 0, .ffn);
                const r = f.ranks[0];
                try moe.fillShared(f.moeKernels(), f.stream, r.w.layers[j].ffn.moe, r.b.moe, r.b.normed, r.w.config.hidden, cut[0][0], cut[0][1]);
                try f.awaitSharedFrom(p, j, .mixer, sent_m, 1, cut.len);
            } else if (p0_dense) {
                try f.awaitSharedPiece(p, j, .mixer, sent_m, 0);
                prof_mod.context(f.prof, j, 0, .ffn);
                const r = f.ranks[0];
                const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                try mlp.bodyRange(f.mlpKernels(), f.stream, r.w.layers[j].ffn.dense, r.b.dense, r.b.normed, r.w.config.hidden, cut[0][0], cut[0][1], true);
                stamp.end();
                try f.awaitSharedFrom(p, j, .mixer, sent_m, 1, cut.len);
            } else {
                try f.awaitSharedFrom(p, j, .mixer, sent_m, 0, cut.len);
            }
            prof_mod.context(f.prof, j, null, .ffn);
            if (p0_dense) {
                const r = f.ranks[0];
                const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                try mlp.bodyRange(f.mlpKernels(), f.stream, r.w.layers[j].ffn.dense, r.b.dense, r.b.normed, r.w.config.hidden, cut[0][1], R, true);
                stamp.end();
            } else {
                for (f.ranks) |r| try f.ffn(r, r.w.layers[j], R, null);
            }
            try f.exchangePiecesOpt(p, j, .ffn, cut, p0_shared);
            const sent_f = try f.gluePiecesBegin(p, j, .ffn, cut);
            if (f.taps) |t| try f.tapPieces(t, j, cut);
            switch (layers[j].mixer) {
                .kda => li += 1,
                .mla => di += 1,
            }
            if (overlap and j + 1 < layers.len) {
                const r = f.ranks[0];
                const nl = r.w.layers[j + 1];
                switch (nl.mixer) {
                    .kda => |k| {
                        try f.awaitSharedPiece(p, j, .ffn, sent_f, 0);
                        prof_mod.context(f.prof, j + 1, 0, .mixer);
                        var s = r.b.kda;
                        s.p = r.b.kproj;
                        const stamp = prof_mod.span(f.prof, f.stream, .projections);
                        try kda_block.projectRange(f.set(), f.stream, k, s, r.b.normed, r.w.config.hidden, cut[0][0], cut[0][1]);
                        stamp.end();
                        prep_lo = cut[0][1];
                        try f.awaitSharedFrom(p, j, .ffn, sent_f, 1, cut.len);
                    },
                    .mla => |a| if (!kv_attn.wanted(f, r)) {
                        try f.awaitSharedPiece(p, j, .ffn, sent_f, 0);
                        prof_mod.context(f.prof, j + 1, 0, .mixer);
                        try dsa_block.prepareRangeNoAbsorb(f.set(), f.stream, a, r.b.dsa, r.b.normed, r.w.config.hidden, cut[0][0], cut[0][1], dsa_block.sparseRows(a, r.st.pos, R), f.prof);
                        prep_lo = cut[0][1];
                        try f.awaitSharedFrom(p, j, .ffn, sent_f, 1, cut.len);
                    } else {
                        try f.awaitSharedFrom(p, j, .ffn, sent_f, 0, cut.len);
                    },
                }
            } else {
                try f.awaitSharedFrom(p, j, .ffn, sent_f, 0, cut.len);
            }
        }
        if (f.taps) |t| try f.shareTaps(t, cut);
    }

    pub const pairBody = @import("cuda_forward_pair.zig").pairBody;

    /// forward.forward of `ids`: logits in b.logits; a prompt chunk's KDA layers committed, a window's at `commit`.
    pub fn run(f: *const Forward, ids: []const i32) !void {
        const R = ids.len;
        const lazy_decode = f.kda_wide and f.m.kda.lazyReady();
        const jflush = kdaJflush();
        for (f.ranks) |r| {
            if (R == 0 or R > r.b.rows) return error.BadWindow;
            if (r.segs.len == 0) {
                if (r.b.prefill or !lazy_decode) try r.st.flushDeferred(&f.m.kda, f.stream);
                try r.st.ready(f.stream, R);
                r.st.pending = R;
                r.st.prompt = r.b.prefill;
                r.st.deferred_flush = lazy_decode and !r.b.prefill and r.st.deferred_keep > 0 and (r.st.deferred_keep >= jflush or r.st.deferred_keep + R > window_rows);
            } else {
                if (r.b.prefill or !lazy_decode) for (r.segs) |g| try g.st.flushDeferred(&f.m.kda, f.stream);
                try shared.begin(r, R, f.stream);
                for (r.segs) |g| {
                    g.st.deferred_flush = lazy_decode and !r.b.prefill and g.st.deferred_keep > 0 and (g.st.deferred_keep >= jflush or g.st.deferred_keep + g.rows > window_rows);
                }
            }
            try cuda.copy_source.enqueue(f.d, r.b.ids, std.mem.sliceAsBytes(ids), f.stream);
        }
        const c = &f.ranks[0].w.config;
        const embed_stamp = prof_mod.span(f.prof, f.stream, .embed);
        for (f.ranks) |r| try glue.embedB16(f.set(), f.stream, r.b.ids, r.w.embed, r.b.x, R, c.hidden, c.hc);
        if (f.images) |im| for (f.ranks) |r| try im.v.splice(f.stream, im.slot, r.st.pos, r.st.pos + R, r.b.x, c.hc);
        embed_stamp.end();
        if (f.prof) |p| p.mark(f.stream, .embed);
        var cut: [max_pieces][2]usize = undefined;
        const pieces = if (f.pieces) |p| (if (f.ranks[0].b.prefill and f.ranks[0].w.share.world > 1) ranges(R, p.count, &cut) else 0) else 0;
        // overlap.Overlap.begin: pieced with two pieces or more, and split takes a chunk of one piece too
        if (pieces > 1 or (pieces == 1 and f.splits(R))) try f.pieced(f.pieces.?, R, cut[0..pieces]) else try f.whole(R);
        if (lazy_decode) for (f.ranks) |r| if (!r.b.prefill) {
            if (r.segs.len == 0) {
                if (r.st.deferred_flush) r.st.deferred_keep = 0;
                r.st.deferred_flush = false;
            } else for (r.segs) |g| {
                if (g.st.deferred_flush) g.st.deferred_keep = 0;
                g.st.deferred_flush = false;
            }
        };
        if (!f.skip_finish) try f.finish(R);
        if (f.prof) |p| p.mark(f.stream, .head);
    }

    /// The unpieced loop over the layers (and the stream mean): each site's partials whole, then the glue.
    fn whole(f: *const Forward, R: usize) !void {
        const c = &f.ranks[0].w.config;
        const pf = f.prefetch();
        const fuse_hc = f.ranks.len == 1 and f.ranks[0].w.share.world == 1 and R >= 64 and c.hidden == 4096 and c.hc == 4;
        const fuse_hc_dec_tp = !fuse_hc and f.ranks.len == 1 and !f.ranks[0].b.prefill and f.ranks[0].w.share.world > 1 and R >= 1 and R <= 32 and c.hidden == 4096 and c.hc == 4 and glue.hcDecFuseOn();
        const bf16_g = fuse_hc and R >= 128 and f.ranks[0].segs.len == 0 and glue.hcMmaOn();
        var li: usize = 0;
        var di: usize = 0;
        const layers = f.ranks[0].w.layers;
        if ((fuse_hc or fuse_hc_dec_tp) and layers.len > 0) {
            prof_mod.context(f.prof, 0, null, .mixer);
            try f.pre(f.ranks[0], layers[0].attn_hc, layers[0].in_norm, R);
        }
        for (layers, 0..) |_, j| {
            prof_mod.context(f.prof, j, null, .mixer);
            for (f.ranks) |r| {
                const l = r.w.layers[j];
                if (!fuse_hc and !fuse_hc_dec_tp) try f.pre(r, l.attn_hc, l.in_norm, R);
                if (r.segs.len > 0) try shared.mixer(f, r, l, li, di, R, slot(r, R)) else try f.mixerOut(r, l, li, di, R, @min(latent.chunksFor(r.st.pos + R), r.b.nch), slot(r, R), !bf16_g);
            }
            if (f.prof) |p| p.mark(f.stream, if (layers[j].mixer == .kda) .kda else .mla);
            if (pf) |p| if (f.ranks[0].w.share.world > 1 or R <= l2pfRmax(f.ranks[0].w.quantPath() == .mul1)) try p.fork(f.stream, j, .f);
            try f.resolve(R);
            if (f.prof) |p| p.mark(f.stream, .gather_a);
            prof_mod.context(f.prof, j, null, .ffn);
            const fuse_moe_hc = fuse_hc and j + 1 < layers.len and layers[j].ffn == .moe;
            const atomic_moe_sy = fuse_hc and layers[j].ffn == .moe and R >= 128 and moe.canAtomicSy(layers[j].ffn.moe) and exl3AtomicSyOn();
            const shared_to_ey = atomic_moe_sy and moe.canSharedToEyI32(f.moeKernels(), layers[j].ffn.moe, R);
            const dense_bf16_g = bf16_g and j + 1 < layers.len and layers[j].ffn == .dense;
            const fuse_dec_combine = !fuse_hc and f.ranks.len == 1 and f.ranks[0].w.share.world == 1 and layers[j].ffn == .moe and c.hc == 4;
            for (f.ranks) |r| {
                const l = r.w.layers[j];
                if (bf16_g) {
                    try f.postPreBf16(r, l.ffn_hc, l.post_norm, R);
                } else if (fuse_hc) {
                    try f.postPre(r, l.ffn_hc, l.post_norm, R);
                } else if (fuse_hc_dec_tp) {
                    try f.postPreDecTp(r, l.ffn_hc, l.post_norm, R);
                } else {
                    try f.post(r, R);
                    try f.pre(r, l.ffn_hc, l.post_norm, R);
                }
                if (shared_to_ey) {
                    const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                    defer stamp.end();
                    const m = l.ffn.moe;
                    try moe.fillSharedToEyI32(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, 0, R);
                    try moe.bodyAtomicSy(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, R, false);
                } else if (atomic_moe_sy) {
                    const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                    defer stamp.end();
                    const m = l.ffn.moe;
                    try moe.bodyAtomicSy(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, R, true);
                    try moe.fillShared(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, 0, R);
                } else if (fuse_moe_hc or fuse_dec_combine) {
                    const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                    defer stamp.end();
                    const m = l.ffn.moe;
                    try moe.body(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, R, r.b.prefill);
                    try moe.fillShared(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, 0, R);
                } else if (!fuse_hc and !r.b.prefill and r.w.share.world > 1 and l.ffn == .moe) {
                    // TP>=2 decode: run shared expert before routed experts so L2-prefetched shared_gu/shared_down + router
                    // (~9.3 MiB total) hit GB10's 24 MiB L2 before routed expert weights (47-150 MiB) evict them. Bit-identical.
                    const stamp = prof_mod.span(f.prof, f.stream, .ffn);
                    defer stamp.end();
                    const m = l.ffn.moe;
                    try moe.fillShared(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, 0, R);
                    try moe.body(f.moeKernels(), f.stream, m, r.b.moe, r.b.normed, c.hidden, R, false);
                    try moe.combineOnly(f.moeKernels(), f.stream, m, r.b.moe, 0, R, false, slot(r, R));
                } else {
                    try f.ffnOut(r, l, R, slot(r, R), !dense_bf16_g);
                }
            }
            if (f.prof) |p| p.mark(f.stream, if (layers[j].ffn == .dense) .dense else .shared); // MoE: its fill
            if (pf) |p| try p.fork(f.stream, j, .n);
            try f.resolve(R);
            if (atomic_moe_sy) {
                if (j + 1 < layers.len) {
                    try f.postPreCombineAtomic(f.ranks[0], layers[j + 1].attn_hc, layers[j + 1].in_norm, R, !shared_to_ey);
                } else {
                    try f.postCombineAtomic(f.ranks[0], R, !shared_to_ey);
                }
            } else if (fuse_moe_hc) {
                try f.postPreCombine(f.ranks[0], layers[j].ffn.moe, layers[j + 1].attn_hc, layers[j + 1].in_norm, R);
            } else if (fuse_dec_combine) {
                try f.postCombine(f.ranks[0], layers[j].ffn.moe, R);
            } else if (dense_bf16_g) {
                try f.postPreBf16(f.ranks[0], layers[j + 1].attn_hc, layers[j + 1].in_norm, R);
            } else if (fuse_hc and j + 1 < layers.len) {
                try f.postPre(f.ranks[0], layers[j + 1].attn_hc, layers[j + 1].in_norm, R);
            } else if (fuse_hc_dec_tp and j + 1 < layers.len) {
                try f.postPreDecTp(f.ranks[0], layers[j + 1].attn_hc, layers[j + 1].in_norm, R);
            } else {
                for (f.ranks) |r| try f.post(r, R);
            }
            if (f.taps) |t| try t.at(f.stream, j, f.ranks[0].b.x, 0, R);
            if (f.prof) |p| p.mark(f.stream, .gather_b);
            switch (layers[j].mixer) {
                .kda => li += 1,
                .mla => di += 1,
            }
        }
        if (!f.skip_finish) for (f.ranks) |r| try glue.streamMean(f.set(), f.stream, r.b.x, r.b.hidden, R, c.hidden, c.hc);
        if (pf) |p| try p.join(f.stream);
    }

    /// The final norm and this rank's rows of the head (a prompt buffer's last row only).
    pub fn finish(f: *const Forward, R: usize) !void {
        prof_mod.context(f.prof, null, null, .chunk);
        const stamp = prof_mod.span(f.prof, f.stream, .head);
        defer stamp.end();
        const c = &f.ranks[0].w.config;
        for (f.ranks) |r| {
            const b = r.b;
            try glue.rmsnormBy(f.set(), f.stream, b.hidden, c.hidden, r.w.norm, b.fnormed, c.hidden, b.fxs, c.eps, R, c.hidden);
            if (b.prefill and r.segs.len > 0) {
                try shared.heads(f, r);
                continue;
            }
            const head_rows: usize = if (b.prefill) 1 else R;
            const first = if (b.prefill) R - 1 else 0;
            try projection.matmul(f.set(), f.stream, r.w.head, b.fnormed + first * c.hidden * 2, c.hidden, b.logits, b.kda.mm_part, head_rows, r.w.share.vocab.len(), c.hidden, false);
        }
    }

    /// mtp.mtp_forward: caches from mtp_len, drafts in b.logits; a prompt chunk past its caches runs its last row.
    pub fn mtp(f: *const Forward, ids: []const i32, hidden: []const u64) !void {
        return f.mtpMode(ids, hidden, true);
    }

    pub fn mtpMode(f: *const Forward, ids: []const i32, hidden: []const u64, propose: bool) !void {
        const n = ids.len;
        const c = &f.ranks[0].w.config;
        const D: usize = c.hidden;
        // every rank shares this buffer and this row count, so every rank takes the same path and the gathers match
        const last_row = propose and f.ranks[0].b.prefill and n > 1;
        const tail = if (last_row) (n - 1) * D * 2 else 0; // b.mx's last row, or its front
        const rows: usize = if (last_row) 1 else n; // the pass past the caches works on that row alone
        for (f.ranks, hidden) |r, h| {
            if (r.w.mtp == null) return error.NoMtpHead;
            if (n == 0 or n > r.b.rows) return error.BadWindow;
            try r.st.readyMtp(f.stream, n);
            try cuda.copy_source.enqueue(f.d, r.b.ids, std.mem.sliceAsBytes(ids), f.stream);
            if (h != r.b.hin) try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(r.b.hin, h, n * D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
            const m = r.w.mtp.?;
            const b = r.b;
            try glue.embedB16(f.set(), f.stream, b.ids, r.w.embed, b.me, n, D, 1);
            // the head reads each row's next token: an image's rows one place on
            if (f.images) |im| try im.v.splice(f.stream, im.slot, r.st.mtp_len + 1, r.st.mtp_len + 1 + n, b.me, 1);
            if (r.st.mtp_len == 0) try f.d.check(f.d.api.cuMemsetD8Async(b.me, 0, D * 2, f.stream.handle), "cuMemsetD8Async"); // position 0's embedding is zeroed
            try glue.rmsnorm(f.set(), f.stream, b.me, D, m.enorm, b.mcat, 2 * D, null, c.eps, n, D);
            try glue.rmsnorm(f.set(), f.stream, b.hin, D, m.hnorm, b.mcat + D * 2, 2 * D, null, c.eps, n, D);
            try b16.matmul(f.set(), f.stream, b.mcat, 2 * D, m.eh, b.mx, b.kda.mm_part, n, D, 2 * D, false);
            try glue.rmsnormBy(f.set(), f.stream, b.mx, D, m.layer.in_norm, b.normed, D, b.xs, c.eps, n, D);
            const nch = @min(latent.chunksFor(r.st.mtp_len + n), b.nch);
            const k: dsa_block.Kernels = .{ .set = f.set(), .ops = f.m.ops() };
            if (!propose) {
                try dsa_block.commit(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len);
            } else if (last_row) { // all n rows' caches, one row's attention, its partial in the slot's row 0
                try dsa_block.blockLastRow(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len, nch, slot(r, 1));
            } else {
                try dsa_block.block(k, f.stream, m.layer.mixer.mla, r.st.mtp_caches, b.dsa, b.normed, D, n, r.st.mtp_pos_dev, r.st.mtp_len, nch, b.part_rows, slot(r, n));
            }
        }
        if (!propose) return;
        try f.resolve(rows);
        for (f.ranks) |r| {
            const m = r.w.mtp.?;
            const b = r.b;
            try glue.residualAdd(f.set(), f.stream, b.mx + tail, b.mx + tail, b.gathered, rows, D, r.w.share.world);
            try glue.rmsnormBy(f.set(), f.stream, b.mx + tail, D, m.layer.post_norm, b.normed, D, b.xs, c.eps, rows, D);
            try f.ffn(r, m.layer, rows, slot(r, rows));
        }
        try f.resolve(rows);
        for (f.ranks) |r| {
            const m = r.w.mtp.?;
            const b = r.b;
            try glue.residualAdd(f.set(), f.stream, b.mx + tail, b.mx + tail, b.gathered, rows, D, r.w.share.world);
            try glue.rmsnorm(f.set(), f.stream, b.mx + (n - 1) * D * 2, D, m.norm, b.fnormed, D, b.fxs, c.eps, 1, D);
            if (!b.prefill) try q4.matmul(&f.m.q4, f.stream, b.fnormed, D, b.fxs, m.draft, b.logits, 1);
        }
    }

    /// forward.commit: keep the first `keep` rows; window KDA layers take new states (replayed if fewer), conv shifted.
    pub fn commit(f: *const Forward, keep: usize) !void {
        for (f.ranks) |r| {
            const st = r.st;
            if (keep == 0 or keep > st.pending or (st.prompt and keep != st.pending)) return error.BadCommit;
            if (!st.prompt and st.kda_layers > 0) {
                const cur = st.cur[0];
                for (st.cur) |x| if (x != cur) return error.KdaLayersOutOfStep;
                if (f.kda_wide and f.m.kda.lazyReady()) {
                    st.deferred_keep += keep;
                } else {
                    if (keep < st.pending) {
                        const h = st.heads;
                        try kda.replayLayers(&f.m.kda, f.stream, .{
                            .state_in = st.recAt(cur, 0),
                            .state_stride = st.rec_layer / 4,
                            .k = st.save_k,
                            .v = st.save_v,
                            .g = st.save_g,
                            .b = st.save_b,
                            .kv_stride = window_rows * h * kda.dk,
                            .b_stride = window_rows * h,
                            .state_out = st.recAt(1 - cur, 0),
                        }, keep, h, st.kda_layers);
                    }
                    for (st.cur) |*x| x.* = 1 - x.*;
                }
                if (st.kda_layers > 0) try glue.convShift(f.set(), f.stream, st.conv, st.proj, keep, st.proj_layer, st.proj_row, st.kda_layers, st.conv_c);
            }
            st.pending = 0;
            try st.setPos(f.stream, st.pos + keep);
        }
    }
};
