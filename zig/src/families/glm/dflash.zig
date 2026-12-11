//! DFlash2 drafts (--drafter): incoai/GLM-5.3-Flash-DFlash2 (Apache-2.0, read unmodified), after z-lab (MIT).
const std = @import("std");
const cuda = @import("cuda");
const mm = @import("cuda_mm.zig");
const q4 = @import("cuda_q4.zig");
const taps_mod = @import("cuda_taps.zig");
const select = @import("dflash_select.zig");
const block = @import("dflash_block.zig");
const sampler = @import("cuda_sampler.zig");

pub const BLOCK: usize = 8;
pub const MASK: u32 = 154856;
pub const WIN: i64 = 2048; // the context window (and a ring's slots)
pub const LAYERS: usize = 5;
pub const D: usize = 4096;
pub const KVW: usize = 1024;
pub const QKV: usize = 4096 + 2 * KVW;
pub const FF: usize = 12288;
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const THETA: f32 = 10000;
pub const EPS: f32 = 1e-5;
pub const SCALE: f32 = 0.08838834764831845; // 128^-0.5
pub const VOCAB: usize = 154880;
pub const QH: usize = 32;
pub const HD: usize = 128;
pub const CH: usize = 16; // key chunks of the chunked attention (df_attn_part)
pub const CW: usize = 2 * TOPK; // a row's gathered ints: 16 ids, then 16 values' bits
pub const RERANK_M: usize = 128; // top-128 chunk-top rerank pool for t=2..4 (world==1)
pub const RERANK_POS: usize = 3; // positions t=2, 3, 4
pub const RERANK_CW: usize = 2 * RERANK_M; // 128 ids, then 128 values' bits
pub const MAX_S: usize = 16; // streams one block pass drafts for
pub const MAX_M: usize = MAX_S * BLOCK; // block rows at most
pub const MAX_CTX: usize = 2048; // context rows one ingest takes (a prompt chunk's)
pub const STEP_ROWS: usize = 32; // a verify's tap rows (the shared windows' rows at most)
pub const TAP_ROW: usize = taps_mod.layers.len * D * 2; // bytes of one row's taps

/// Device bytes a stream's context ring takes (K and V of every layer).
pub const ring_bytes: u64 = LAYERS * 2 * @as(u64, @intCast(WIN)) * KVW * 2;

/// taps_prefill's rows: a prompt pass's taps whole (TF_GLM_CHUNK_SOLO: two chunks); an ingest keeps its window's.
pub fn tapRows(prompt_rows: usize) usize {
    return @max(MAX_CTX, prompt_rows);
}

/// TF_GLM_DRAFT_CONFIDENCE: where a DFlash2 chain's chance product stops it (glm_cuda's 0.7).
pub fn confidence() !f64 {
    return @import("sys").environment.read(f64, "TF_GLM_DRAFT_CONFIDENCE", 0.7);
}

/// Confidence cut for `world` ranks: honors TF_GLM_DRAFT_CONFIDENCE (default 0.7).
pub fn confidenceFor(world: usize) !f64 {
    _ = world;
    return confidence();
}

var attn_tc_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
pub fn attnTcOn() bool {
    const v = attn_tc_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const mode: u8 = if (std.c.getenv("TF_GLM_DF_ATTN_TC")) |s| (if (s[0] == '0') 1 else 2) else 2;
    attn_tc_mode.store(mode, .monotonic);
    return mode == 2;
}

/// The drafter MLP split: two ranks as before; three or more only with `wide` (TF_ROCE=1) and 256-aligned shares of FF.
pub const MlpSplit = struct { split: bool, ff: usize };
pub fn mlpSplit(world: usize, wide: bool) MlpSplit {
    if (world < 2 or (world > 2 and !wide) or FF % world != 0 or (FF / world) % 256 != 0) return .{ .split = false, .ff = FF };
    return .{ .split = true, .ff = FF / world };
}

/// Device bytes of the loader's raw scratch: a 4-bit linear's words, scales and biases, for the largest at `world`.
pub fn rawBytes(bits: u8, world: usize, wide: bool) usize {
    const ff = mlpSplit(world, wide).ff; // the MLP width a rank holds, as dflash_load splits it
    const nk: usize = @max(5 * D * D, 2 * ff * D); // fc, or gate and up stacked
    return if (bits == 4) nk / 2 + 2 * nk / 32 + 1024 else 256;
}

/// glm_dflash's functions.
pub const Kernels = struct {
    tap: cuda.Function,
    block_qkv: cuda.Function,
    ctx_kv: cuda.Function,
    conv: cuda.Function,
    swiglu: cuda.Function,
    attn: cuda.Function,
    attn_part: cuda.Function,
    attn_part_tc: cuda.Function,
    attn_merge: cuda.Function,
    sumn: cuda.Function, // the split down's fp32 partials of every rank summed in rank order
    sumn_bf16: cuda.Function, // the Q4 split down's bf16 partials of every rank summed in rank order
    top16_part: cuda.Function,
    top16_merge: cuda.Function,
    top128_merge: cuda.Function,
    gsum: cuda.Function,

    pub fn load(m: cuda.Module) !Kernels {
        var k: Kernels = undefined;
        inline for (@typeInfo(Kernels).@"struct".field_names) |n| @field(k, n) = try m.function("df_" ++ n);
        return k;
    }
};

/// A drafter linear: 4 bits (--drafter-bits 4, the default; they only propose) or bf16 tiled for glm_mm.
pub const Lin = union(enum) { q4: q4.Q4, bf16: mm.Tiled };

/// The selector's projection (and split down) stay bf16; unsplit down (TP=1) uses the drafter's linear precision.
pub const LayerW = struct { in_norm: u64, post_norm: u64, qn: u64, kn: u64, a_base: u64, m_base: u64, qkv: Lin, kv: Lin, o: Lin, gu: Lin, down: Lin, a_proj: Lin, m_proj: Lin };

/// A stream's drafter state by slot: its ring, where its context starts, and its last verify's tap rows.
pub const Slot = struct {
    ring: ?cuda.DeviceBuffer = null,
    from: i64 = 0, // the first position the ring holds for this sequence
    v_step: u64 = 0, // the verify that wrote its rows (Drafter.verifies then)
    v_row0: usize = 0,
    v_rows: usize = 0,
    v_pos0: i64 = 0,
    mc_pos: i64 = -1,
    mc_anchor: u32 = 0,
    mc_dists: [BLOCK - 1]sampler.DraftDist = @splat(.{}),
};

/// One stream's request: `n` rows of its last verify into its context first (0: none), the anchor, rank 0's `out`.
pub const Req = struct { slot: u32, pos: i64, n: usize, anchor: u32, propose: bool = true, out: ?[]u32 = null, probs: ?[]f64 = null, rule: ?sampler.Rule = null };

/// Context runs: `n` tap rows at `taps` (consecutive), positions pos0.., into `ring`.
pub const Run = struct { ring: u64, taps: u64, n: usize, pos0: i64 };

/// Every rank runs the ingest and the block pass on its half of the MLP and head; rank 0 selects the drafts.
pub const Drafter = struct {
    checkpoint_digest: [32]u8 = @splat(0), // the loaded artifact, for the window-price cache key
    bits: u8 = 0, // the loader's actual linear precision
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    module: cuda.Module,
    k: Kernels,
    weights: cuda.DeviceBuffer,
    layers: [LAYERS]LayerW = undefined,
    fc: Lin = undefined,
    hproj: mm.Tiled = undefined,
    hnorm: u64 = 0,
    norm: u64 = 0,
    pred: []u16 = &.{}, // the selector's codebooks, bf16 [VOCAB][RANK] (host: it reads 16 rows a draft)
    succ: []u16 = &.{},
    split: bool, // the MLP split across the ranks (gate and up by rows, down by K): mlpSplit
    ff: usize, // the MLP width this rank holds
    rank: usize,
    world: usize,
    temp: f64 = 1.0, // the selector's softmax temperature for the drafts' chances
    tap_rows: usize = MAX_CTX, // taps_prefill's rows (tapRows of the engine's prompt buffers)
    scratch: cuda.DeviceBuffer = undefined,
    slots: std.ArrayList(Slot) = .empty,
    verifies: u64 = 0, // verifies so far: a slot's rows are still in taps_step while its v_step is the latest
    lost: u64 = 0, // drafts whose verify rows were gone (their context restarted)
    calls: u64 = 0,
    log: u64 = 0, // TF_GLM_DFLASH2_LOG=n: the first n rounds' drafts logged (rank 0)
    prof: ?std.Io = null, // TF_GLM_DFLASH2_PROF=1: each phase synchronized and timed, logged every 64 rounds
    phase_ms: [4]f64 = @splat(0), // ingest, tables, block pass, selector
    // device scratch (carved by dflash_load)
    x: u64 = 0,
    y: u64 = 0,
    y2: u64 = 0,
    dyn: u64 = 0,
    qkv: u64 = 0,
    q: u64 = 0,
    kb: u64 = 0,
    vb: u64 = 0,
    att: u64 = 0,
    a: u64 = 0,
    gu: u64 = 0,
    act: u64 = 0,
    hn: u64 = 0,
    xs: u64 = 0,
    g: u64 = 0,
    logits: u64 = 0,
    part: u64 = 0, // the linears' K-slice partials
    gs: u64 = 0, // a 4-bit linear's input group sums [MAX_CTX][5 * D / 64]
    sums: u64 = 0, // the split down's gathered fp32 partials [world][MAX_M][D]
    cin: u64 = 0,
    c1: u64 = 0,
    ctx: u64 = 0,
    ckv: u64 = 0,
    taps_step: u64 = 0,
    taps_prefill: u64 = 0,
    ids: u64 = 0,
    bpos: u64 = 0,
    rings: u64 = 0,
    starts: u64 = 0,
    froms: u64 = 0,
    cpos: u64 = 0,
    crings: u64 = 0,
    tk: u64 = 0,
    gtk: u64 = 0,
    gtk128: u64 = 0,
    gpack: u64 = 0, // TP=2 combined [gtk | gtk128] gather buffer (saves 1 RoCE round-trip + 1 D2H transfer)
    pv: u64 = 0,
    pi: u64 = 0,
    pm: u64 = 0,
    pl: u64 = 0,
    pacc: u64 = 0,
    hbuf: ?cuda.HostBuffer = null, // zero-copy mapped host buffer for decode block tables + TP=1/TP=2 outputs
    hdev: u64 = 0,
    graphs: [MAX_S][CH]?cuda.graph.Exec = @splat(@splat(null)), // per-(S, nch) CUDA graph cache for block.pass
    ingest_graphs: [BLOCK]?cuda.graph.Exec = @splat(null), // per-N (1..BLOCK) CUDA graph cache for C=1 decode ingest
    graphs_on: bool = true,
    // host tables
    h_ids: [MAX_M]i32 = undefined,
    h_bpos: [MAX_M]i32 = undefined,
    h_rings: [MAX_S]u64 = undefined,
    h_starts: [MAX_S]i64 = undefined,
    h_froms: [MAX_S]i64 = undefined,
    h_cpos: []i64 = &.{},
    h_crings: []u64 = &.{},
    cand: []i32 = &.{}, // all ranks' gathered candidates, [world][MAX_M][CW]
    cand128: []i32 = &.{}, // rank-0 top-128 chunk-top candidates for t=2..4, [MAX_S][RERANK_POS][RERANK_CW]
    gh: []f32 = &.{}, // the selector's hidden projections [MAX_M][RANK]

    pub fn deinit(dr: *Drafter) void {
        for (&dr.graphs) |*row| for (row) |*slot_g| if (slot_g.*) |*ex| {
            ex.deinit();
            slot_g.* = null;
        };
        for (&dr.ingest_graphs) |*ig| if (ig.*) |*ex| {
            ex.deinit();
            ig.* = null;
        };
        if (dr.hbuf) |*hb| hb.free();
        for (dr.slots.items) |*s| if (s.ring) |*r| r.free();
        dr.slots.deinit(dr.gpa);
        dr.scratch.free();
        dr.weights.free();
        dr.module.unload();
        const g = dr.gpa;
        for ([_][]u16{ dr.pred, dr.succ }) |b| g.free(b);
        g.free(dr.h_cpos);
        g.free(dr.h_crings);
        g.free(dr.cand);
        g.free(dr.cand128);
        g.free(dr.gh);
        g.destroy(dr);
    }

    /// TF_GLM_DFLASH2_PROF: the stream idle, the time since `since` added to its phase; the new mark.
    fn mark(dr: *Drafter, e: anytype, since: ?struct { i96, usize }) !i96 {
        const io = dr.prof orelse return 0;
        try e.stream.synchronize();
        const now = std.Io.Clock.awake.now(io).toNanoseconds();
        if (since) |s| dr.phase_ms[s[1]] += @as(f64, @floatFromInt(now - s[0])) / 1e6;
        return now;
    }

    /// Where a forward's taps go: a prompt chunk's rows or a verify's.
    pub fn taps(dr: *const Drafter, chunk: bool) taps_mod.Taps {
        return .{ .f = dr.k.tap, .out = if (chunk) dr.taps_prefill else dr.taps_step };
    }

    fn slot(dr: *Drafter, i: u32) !*Slot {
        if (i >= dr.slots.items.len) try dr.slots.appendNTimes(dr.gpa, .{}, i + 1 - dr.slots.items.len);
        const s = &dr.slots.items[i];
        if (s.ring == null) s.ring = try cuda.DeviceBuffer.alloc(dr.d, ring_bytes);
        return s;
    }

    /// A fresh sequence on slot `i` whose rows are tapped from position `from` (0, or a kept prompt state's).
    pub fn restart(dr: *Drafter, i: u32, from: usize) !void {
        const s = try dr.slot(i);
        s.from = @intCast(from);
        s.v_rows = 0;
        s.mc_pos = -1;
        s.mc_anchor = 0;
        s.mc_dists = @splat(.{});
    }

    /// A verify on slot `i` wrote `rows` tap rows at row `row0` of taps_step, for positions pos0...
    pub fn noteVerify(dr: *Drafter, i: u32, row0: usize, rows: usize, pos0: usize, first: bool) !void {
        if (first) dr.verifies += 1; // a shared verify's parts share one
        const s = try dr.slot(i);
        s.* = .{ .ring = s.ring, .from = s.from, .v_step = dr.verifies, .v_row0 = row0, .v_rows = rows, .v_pos0 = @intCast(pos0), .mc_pos = s.mc_pos, .mc_anchor = s.mc_anchor, .mc_dists = s.mc_dists };
    }

    /// A prompt chunk on slot `i` (rows start.. of a `len`-id prompt): its rows within the last window into the ring.
    pub fn prompt(dr: anytype, e: anytype, i: u32, start: usize, rows: usize, len: usize) !void {
        return dr.promptSegment(e, i, start, rows, len, 0);
    }

    /// The same ordinary context ingest, with this prompt's rows at row0 in the batched tap buffer.
    pub const promptSegment = ingestPrompt;

    /// The runs' rows through fc, the hidden norm and each layer's k, v into their rings.
    pub fn ingest(dr: *Drafter, e: anytype, runs: []const Run) !void {
        var N: usize = 0;
        for (runs) |r| N += r.n;
        if (N == 0) return;
        if (N > MAX_CTX) return error.DrafterContextTooWide;
        const cin_ptr = if (runs.len == 1) runs[0].taps else blk: {
            var row: usize = 0;
            for (runs) |r| {
                try block.copy(e, dr.cin + row * TAP_ROW, r.taps, r.n * TAP_ROW);
                row += r.n;
            }
            break :blk dr.cin;
        };
        var row: usize = 0;
        for (runs) |r| {
            for (0..r.n) |j| {
                dr.h_cpos[row + j] = r.pos0 + @as(i64, @intCast(j));
                dr.h_crings[row + j] = r.ring;
            }
            row += r.n;
        }
        const is_decode_taps = (cin_ptr == dr.cin) or (cin_ptr >= dr.taps_step and cin_ptr < dr.taps_step + STEP_ROWS * TAP_ROW);
        var cpos_ptr = dr.cpos;
        var crings_ptr = dr.crings;
        if (is_decode_taps and N <= STEP_ROWS and dr.hbuf != null) {
            const hb = dr.hbuf.?;
            const mo = mappedLayout(dr.world);
            @memcpy(hb.bytes[mo.cpos_dec..][0 .. N * 8], std.mem.sliceAsBytes(dr.h_cpos[0..N]));
            @memcpy(hb.bytes[mo.crings_dec..][0 .. N * 8], std.mem.sliceAsBytes(dr.h_crings[0..N]));
            cpos_ptr = dr.hdev + mo.cpos_dec;
            crings_ptr = dr.hdev + mo.crings_dec;
        } else {
            try block.upload(dr, e, dr.cpos, std.mem.sliceAsBytes(dr.h_cpos[0..N]));
            try block.upload(dr, e, dr.crings, std.mem.sliceAsBytes(dr.h_crings[0..N]));
        }
        const can_igraph = dr.graphs_on and dr.hbuf != null and runs.len == 1 and cin_ptr == dr.taps_step and N >= 1 and N <= BLOCK;
        if (can_igraph) {
            if (dr.ingest_graphs[N - 1]) |exec| {
                try exec.launchOn(e.stream);
                return;
            }
            try e.stream.synchronize();
            try cuda.graph.beginCapture(e.stream, .thread_local);
            block.ingestPassAtPtrs(dr, e, cin_ptr, cpos_ptr, crings_ptr, N) catch |err| {
                if (cuda.graph.endCapture(e.stream)) |g| {
                    var gg = g;
                    gg.deinit();
                } else |_| {}
                return err;
            };
            var g = try cuda.graph.endCapture(e.stream);
            defer g.deinit();
            if (g.instantiate()) |exec| {
                try exec.upload(e.stream);
                dr.ingest_graphs[N - 1] = exec;
                try exec.launchOn(e.stream);
                return;
            } else |err| {
                if (err == error.GraphNotPermitted) {
                    dr.graphs_on = false;
                } else return err;
            }
        }
        try block.ingestPassAtPtrs(dr, e, cin_ptr, cpos_ptr, crings_ptr, N);
    }

    /// Maximal-coupling proposal distribution for `slot_idx`'s `idx`-th drafted token (0..BLOCK-2) validated against (pos, anchor).
    pub fn draftDistFor(dr: *const Drafter, slot_idx: usize, pos: i64, anchor: u32, idx: usize) sampler.DraftDist {
        if (slot_idx < dr.slots.items.len and idx < BLOCK - 1) {
            const s = &dr.slots.items[slot_idx];
            if (s.mc_pos == pos and s.mc_anchor == anchor) return s.mc_dists[idx];
        }
        return .{};
    }

    /// Maximal-coupling proposal distribution for `slot_idx`'s `idx`-th drafted token (0..BLOCK-2).
    pub fn draftDist(dr: *const Drafter, slot_idx: usize, idx: usize) sampler.DraftDist {
        if (slot_idx < dr.slots.items.len and idx < BLOCK - 1) return dr.slots.items[slot_idx].mc_dists[idx];
        return .{};
    }

    /// Kept rows into each context, then the block pass for every stream (every rank); rank 0 selects 7 drafts each.
    pub fn draft(dr: *Drafter, e: anytype, reqs: []const Req) !void {
        if (reqs.len == 0) return;
        if (reqs.len > MAX_S) return error.TooManyStreams;
        var tm = try dr.mark(e, null);
        var runs: [MAX_S]Run = undefined;
        var nr: usize = 0;
        for (reqs) |q| {
            const s = try dr.slot(q.slot);
            if (q.n == 0) continue;
            if (s.v_step != dr.verifies or q.n > s.v_rows or s.v_pos0 + @as(i64, @intCast(q.n)) != q.pos) {
                s.from = q.pos; // its verify rows were overwritten (or never written): its context restarts here
                dr.lost += 1;
                continue;
            }
            runs[nr] = .{ .ring = s.ring.?.ptr, .taps = dr.taps_step + s.v_row0 * TAP_ROW, .n = q.n, .pos0 = s.v_pos0 };
            nr += 1;
        }
        try dr.ingest(e, runs[0..nr]);
        tm = try dr.mark(e, .{ tm, 0 });
        var chosen: [MAX_S]Req = undefined;
        const active = @import("dflash_proposals.zig").active(reqs, &chosen);
        if (active.len == 0) return;
        const S = active.len;
        var max_t: usize = BLOCK;
        for (active, 0..) |q, i| {
            const s = &dr.slots.items[q.slot];
            dr.h_rings[i] = s.ring.?.ptr;
            dr.h_starts[i] = q.pos;
            dr.h_froms[i] = s.from;
            const lo = @max(@as(i64, 0), @max(s.from, q.pos - @as(i64, WIN - 1)));
            const n_ctx: usize = if (q.pos > lo) @intCast(q.pos - lo) else 0;
            max_t = @max(max_t, n_ctx + BLOCK);
            for (0..BLOCK) |t| {
                dr.h_ids[i * BLOCK + t] = @intCast(if (t == 0) q.anchor else MASK);
                dr.h_bpos[i * BLOCK + t] = @intCast(q.pos + @as(i64, @intCast(t)));
            }
        }
        // SM-aware chunk cap: BF16-TC df_attn_part_tc peaks at nch<=8 (S=1) and nch<=4 (S>=2) to keep df_attn_merge lean.
        const long_ctx = max_t > 768;
        const max_ch: usize = if (attnTcOn())
            (if (S == 1) (if (long_ctx) @as(usize, 8) else 6) else 4)
        else if (S == 1)
            (if (long_ctx) 12 else 6)
        else
            @max(@as(usize, 1), @min(CH, ((if (long_ctx) @as(usize, 384) else 96) + S * 8 - 1) / (S * 8)));
        const nch: usize = std.math.clamp((max_t + 127) / 128, 1, max_ch);
        const M = S * BLOCK;
        if (dr.hbuf) |hb| {
            const mo = mappedLayout(dr.world);
            @memcpy(hb.bytes[mo.ids..][0 .. M * 4], std.mem.sliceAsBytes(dr.h_ids[0..M]));
            @memcpy(hb.bytes[mo.bpos..][0 .. M * 4], std.mem.sliceAsBytes(dr.h_bpos[0..M]));
            @memcpy(hb.bytes[mo.rings..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_rings[0..S]));
            @memcpy(hb.bytes[mo.starts..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_starts[0..S]));
            @memcpy(hb.bytes[mo.froms..][0 .. S * 8], std.mem.sliceAsBytes(dr.h_froms[0..S]));
        } else {
            try block.upload(dr, e, dr.ids, std.mem.sliceAsBytes(dr.h_ids[0..M]));
            try block.upload(dr, e, dr.bpos, std.mem.sliceAsBytes(dr.h_bpos[0..M]));
            try block.upload(dr, e, dr.rings, std.mem.sliceAsBytes(dr.h_rings[0..S]));
            try block.upload(dr, e, dr.starts, std.mem.sliceAsBytes(dr.h_starts[0..S]));
            try block.upload(dr, e, dr.froms, std.mem.sliceAsBytes(dr.h_froms[0..S]));
        }
        const rank0 = active[0].out != null;
        tm = try dr.mark(e, .{ tm, 1 });
        const down_bytes: usize = M * D * (if (dr.layers[0].down == .q4) @as(usize, 2) else 4);
        const gpack_bytes: usize = (S * (BLOCK - 1) * CW + S * RERANK_POS * RERANK_CW) * 4;
        const max_gather_bytes: usize = if (dr.split) @max(down_bytes, gpack_bytes) else gpack_bytes;
        const roce_ok = dr.world == 1 or (e.group != null and e.group.?.fast != null and e.group.?.fast.?.fits(max_gather_bytes));
        const can_graph = dr.graphs_on and dr.hbuf != null and roce_ok and rank0 == (dr.rank == 0) and S >= 1 and S <= MAX_S and nch >= 1 and nch <= CH;
        if (can_graph) {
            if (dr.graphs[S - 1][nch - 1]) |exec| {
                try exec.launchOn(e.stream);
            } else {
                try e.stream.synchronize();
                try cuda.graph.beginCapture(e.stream, .thread_local);
                block.pass(dr, e, S, rank0, nch) catch |err| {
                    if (cuda.graph.endCapture(e.stream)) |g| {
                        var gg = g;
                        gg.deinit();
                    } else |_| {}
                    return err;
                };
                var g = try cuda.graph.endCapture(e.stream);
                defer g.deinit();
                if (g.instantiate()) |exec| {
                    try exec.upload(e.stream);
                    dr.graphs[S - 1][nch - 1] = exec;
                    try exec.launchOn(e.stream);
                } else |err| {
                    if (err == error.GraphNotPermitted) {
                        dr.graphs_on = false;
                        try block.pass(dr, e, S, rank0, nch);
                    } else return err;
                }
            }
        } else {
            try block.pass(dr, e, S, rank0, nch);
        }
        tm = try dr.mark(e, .{ tm, 2 });
        if (rank0) {
            try e.stream.synchronize();
            if (e.group) |g| try g.check();
            const m_sel = if (dr.world <= 2) S * (BLOCK - 1) else M;
            const cand_len = @import("dflash_candidates.zig").Layout.init(dr.world, m_sel, CW).read;
            if (dr.hbuf != null and dr.world == 1) {
                const hb = dr.hbuf.?;
                const mo = mappedLayout(dr.world);
                @memcpy(std.mem.sliceAsBytes(dr.cand[0..cand_len]), hb.bytes[mo.gtk..][0 .. cand_len * 4]);
                const c128_len = S * RERANK_POS * RERANK_CW;
                @memcpy(std.mem.sliceAsBytes(dr.cand128[0..c128_len]), hb.bytes[mo.gtk128..][0 .. c128_len * 4]);
                @memcpy(std.mem.sliceAsBytes(dr.gh[0 .. m_sel * RANK]), hb.bytes[mo.g..][0 .. m_sel * RANK * 4]);
            } else if (dr.world == 2) {
                const nw = m_sel * CW;
                const nw128 = S * RERANK_POS * RERANK_CW;
                const pack_n = nw + nw128;
                if (dr.hbuf) |hb| {
                    const mo = mappedLayout(dr.world);
                    const gpack_slice: []const i32 = @alignCast(std.mem.bytesAsSlice(i32, hb.bytes[mo.gpack..][0 .. 2 * pack_n * 4]));
                    @memcpy(dr.cand[0..nw], gpack_slice[0..nw]);
                    @memcpy(dr.cand[nw .. 2 * nw], gpack_slice[pack_n .. pack_n + nw]);
                    @memcpy(dr.cand128[0..nw128], gpack_slice[nw .. nw + nw128]);
                    @memcpy(dr.cand128[nw128 .. 2 * nw128], gpack_slice[pack_n + nw .. 2 * pack_n]);
                    @memcpy(std.mem.sliceAsBytes(dr.gh[0 .. m_sel * RANK]), hb.bytes[mo.g..][0 .. m_sel * RANK * 4]);
                } else {
                    var gpack_buf: [2 * (MAX_M * CW + MAX_S * RERANK_POS * RERANK_CW)]i32 = undefined;
                    try cuda.memory.download(e.d, dr.gpack, std.mem.sliceAsBytes(gpack_buf[0 .. 2 * pack_n]));
                    @memcpy(dr.cand[0..nw], gpack_buf[0..nw]);
                    @memcpy(dr.cand[nw .. 2 * nw], gpack_buf[pack_n .. pack_n + nw]);
                    @memcpy(dr.cand128[0..nw128], gpack_buf[nw .. nw + nw128]);
                    @memcpy(dr.cand128[nw128 .. 2 * nw128], gpack_buf[pack_n + nw .. 2 * pack_n]);
                    try cuda.memory.download(e.d, dr.g, std.mem.sliceAsBytes(dr.gh[0 .. m_sel * RANK]));
                }
            } else {
                try cuda.memory.download(e.d, dr.gtk, std.mem.sliceAsBytes(dr.cand[0..cand_len]));
                if (dr.world <= 2) {
                    const c128_len = dr.world * S * RERANK_POS * RERANK_CW;
                    try cuda.memory.download(e.d, dr.gtk128, std.mem.sliceAsBytes(dr.cand128[0..c128_len]));
                }
                if (dr.hbuf) |hb| {
                    const mo = mappedLayout(dr.world);
                    @memcpy(std.mem.sliceAsBytes(dr.gh[0 .. m_sel * RANK]), hb.bytes[mo.g..][0 .. m_sel * RANK * 4]);
                } else {
                    try cuda.memory.download(e.d, dr.g, std.mem.sliceAsBytes(dr.gh[0 .. m_sel * RANK]));
                }
            }
            for (active, 0..) |q, i| {
                if (q.slot < dr.slots.items.len) {
                    dr.slots.items[q.slot].mc_pos = q.pos;
                    dr.slots.items[q.slot].mc_anchor = q.anchor;
                }
                select.select(dr, i, m_sel, S, q);
            }
            if (dr.log > dr.calls) for (active) |q| std.log.info("dflash2 round {d}: slot {d} pos {d} kept {d} anchor {d} drafts {any}", .{ dr.calls, q.slot, q.pos, q.n, q.anchor, q.out.?[0 .. BLOCK - 1] });
            if (dr.calls % 256 == 255) std.log.info("dflash2: {d} rounds, {d} contexts restarted", .{ dr.calls + 1, dr.lost });
        }
        _ = try dr.mark(e, .{ tm, 3 });
        dr.calls += 1;
        if (dr.prof != null and dr.calls % 64 == 0) {
            const k: f64 = 64;
            std.log.info("dflash2 ms a round: ingest {d:.2} tables {d:.2} block {d:.2} select {d:.2}", .{ dr.phase_ms[0] / k, dr.phase_ms[1] / k, dr.phase_ms[2] / k, dr.phase_ms[3] / k });
            dr.phase_ms = @splat(0);
        }
    }

    pub fn mappedLayout(world: usize) struct { ids: usize, bpos: usize, rings: usize, starts: usize, froms: usize, cpos_dec: usize, crings_dec: usize, gtk: usize, gtk128: usize, g: usize, gpack: usize, total: usize } {
        const ids: usize = 0;
        const bpos = std.mem.alignForward(usize, ids + MAX_M * 4, 64);
        const rings = std.mem.alignForward(usize, bpos + MAX_M * 4, 64);
        const starts = std.mem.alignForward(usize, rings + MAX_S * 8, 64);
        const froms = std.mem.alignForward(usize, starts + MAX_S * 8, 64);
        const cpos_dec = std.mem.alignForward(usize, froms + MAX_S * 8, 64);
        const crings_dec = std.mem.alignForward(usize, cpos_dec + STEP_ROWS * 8, 64);
        const gtk = std.mem.alignForward(usize, crings_dec + STEP_ROWS * 8, 256);
        const gtk_b = @import("dflash_candidates.zig").Layout.init(world, MAX_M, CW).device * 4;
        const gtk128 = std.mem.alignForward(usize, gtk + gtk_b, 256);
        const gtk128_b = MAX_S * RERANK_POS * RERANK_CW * 4;
        const g = std.mem.alignForward(usize, gtk128 + gtk128_b, 256);
        const gpack = std.mem.alignForward(usize, g + MAX_M * RANK * 4, 256);
        const gpack_b: usize = if (world == 2) 2 * (MAX_M * CW + MAX_S * RERANK_POS * RERANK_CW) * 4 else 0;
        const total = std.mem.alignForward(usize, gpack + gpack_b, 256);
        return .{ .ids = ids, .bpos = bpos, .rings = rings, .starts = starts, .froms = froms, .cpos_dec = cpos_dec, .crings_dec = crings_dec, .gtk = gtk, .gtk128 = gtk128, .g = g, .gpack = gpack, .total = total };
    }
};

/// Prompt context retained in the window; row0 is a tap-buffer offset, not a position; cap is that buffer's rows.
pub fn promptRun(ring: u64, taps: u64, start: usize, rows: usize, len: usize, row0: usize, cap: usize) !?Run {
    if (start > len or rows > len - start) return error.BadPromptContext;
    if (rows > cap or row0 > cap - rows) return error.DrafterContextTooWide;
    const keep_from = len -| @as(usize, @intCast(WIN));
    if (start + rows <= keep_from) return null;
    const lo = keep_from -| start;
    return .{ .ring = ring, .taps = taps + (row0 + lo) * TAP_ROW, .n = rows - lo, .pos0 = @intCast(start + lo) };
}

pub fn ingestPrompt(dr: anytype, e: anytype, i: u32, start: usize, rows: usize, len: usize, row0: usize) !void {
    const s = try dr.slot(i);
    const run = (try promptRun(s.ring.?.ptr, dr.taps_prefill, start, rows, len, row0, dr.tap_rows)) orelse return;
    try dr.ingest(e, &.{run});
}
