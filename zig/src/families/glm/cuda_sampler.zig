//! Sampled draws on upstream's sample.cu (#542 option C): every rank runs tf_draw.

const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Span = @import("cuda_shard.zig").Span;
const Exchange = @import("cuda_forward.zig").Exchange;

pub const Sampling = lanes.Sampling;

/// The request's rule as the engine runs it: null (or temperature 0) decodes greedily.
pub fn check(s: ?Sampling) ?Sampling {
    const x = s orelse return null;
    return if (x.temperature > 0) x else null;
}

pub const Rule = cuda.sample.Rule;

/// Per-row discrete proposal distribution for Exact Maximal Coupling (matches sample.cu DraftDist, 144 bytes).
pub const DraftDist = extern struct {
    draft_id: u32 = 0,
    n: u32 = 0, // 0 = disabled (standard Gumbel-Max), 1..16 = exact maximal coupling
    q_draft: f32 = 0,
    pad: u32 = 0,
    ids: [16]u32 = @splat(0),
    q: [16]f32 = @splat(0),
};
comptime {
    std.debug.assert(@sizeOf(DraftDist) == 144);
}

/// The rule sample.cu reads for `s` (cuda.sample.rule over lanes.gpu_rule).
pub fn rule(s: Sampling) Rule {
    return cuda.sample.rule(s);
}

/// A rank's logits rows: bf16 [rows][its vocabulary span].
pub const Local = struct { rank: usize, logits: u64 };

/// The gather's BF16 rank blocks occupy the same extent as the whole vocabulary rows.
pub fn stagingBytes(vocab: usize, rows: usize) usize {
    return rows * vocab * @sizeOf(u16);
}

pub const Sampler = struct {
    d: *const cuda.Driver,
    module: cuda.Module,
    tf_draw: cuda.Function,
    tf_draw_rows: cuda.Function,
    tf_draw_mc: cuda.Function,
    tf_draw_rows_mc: cuda.Function,
    tf_logprob_rows: cuda.Function,
    tf_grammar_mask: cuda.Function,
    vocab: usize,
    rows: usize,
    full: cuda.DeviceBuffer, // bf16 [rows][vocab]: every rank's columns in place
    stage: cuda.DeviceBuffer, // bf16, rows * vocab: every rank's columns as one block a rank (gather)
    rule: cuda.DeviceBuffer,
    meta: cuda.DeviceBuffer,
    mc: cuda.DeviceBuffer, // DraftDist[slots] for Exact Maximal Coupling
    tok: cuda.DeviceBuffer,
    prob: cuda.DeviceBuffer,
    hbuf: ?cuda.HostBuffer = null, // zero-copy mapped host buffer on unified memory (rules, metas, mc, tok)
    hdev: u64 = 0,

    fn mappedOffs(slots: usize) struct { meta: usize, mc: usize, tok: usize, total: usize } {
        const o_meta = std.mem.alignForward(usize, slots * @sizeOf(Rule), 64);
        const o_mc = std.mem.alignForward(usize, o_meta + slots * 16, 64);
        const o_tok = std.mem.alignForward(usize, o_mc + slots * @sizeOf(DraftDist), 64);
        const total = std.mem.alignForward(usize, o_tok + slots * 4, 64);
        return .{ .meta = o_meta, .mc = o_mc, .tok = o_tok, .total = total };
    }

    pub fn init(d: *const cuda.Driver, vocab: usize, rows: usize) !Sampler {
        var m = try cuda.Module.load(d, cuda.kernels.sample);
        errdefer m.unload();
        const f = try m.function("tf_draw");
        const fr = try m.function("tf_draw_rows");
        const fmc = try m.function("tf_draw_mc");
        const frmc = try m.function("tf_draw_rows_mc");
        const lp = try m.function("tf_logprob_rows");
        const gm = try m.function("tf_grammar_mask");
        var full = try cuda.DeviceBuffer.alloc(d, rows * vocab * 2);
        errdefer full.free();
        var stage = try cuda.DeviceBuffer.alloc(d, stagingBytes(vocab, rows));
        errdefer stage.free();
        const slots = @max(rows, 16);
        var r = try cuda.DeviceBuffer.alloc(d, slots * @sizeOf(Rule));
        errdefer r.free();
        var meta = try cuda.DeviceBuffer.alloc(d, slots * 16);
        errdefer meta.free();
        var mc = try cuda.DeviceBuffer.alloc(d, slots * @sizeOf(DraftDist));
        errdefer mc.free();
        var tok = try cuda.DeviceBuffer.alloc(d, rows * 4);
        errdefer tok.free();
        const prob = try cuda.DeviceBuffer.alloc(d, rows * 4);
        var hbuf: ?cuda.HostBuffer = null;
        var hdev: u64 = 0;
        const mo = mappedOffs(slots);
        if (cuda.HostBuffer.allocMapped(d, mo.total)) |hb| {
            if (hb.device()) |dp| {
                hbuf = hb;
                hdev = dp;
            } else |_| {
                var hb_mut = hb;
                hb_mut.free();
            }
        } else |_| {}
        return .{ .d = d, .module = m, .tf_draw = f, .tf_draw_rows = fr, .tf_draw_mc = fmc, .tf_draw_rows_mc = frmc, .tf_logprob_rows = lp, .tf_grammar_mask = gm, .vocab = vocab, .rows = rows, .full = full, .stage = stage, .rule = r, .meta = meta, .mc = mc, .tok = tok, .prob = prob, .hbuf = hbuf, .hdev = hdev };
    }

    pub fn deinit(s: *Sampler) void {
        if (s.hbuf) |*hb| hb.free();
        s.prob.free();
        s.tok.free();
        s.mc.free();
        s.meta.free();
        s.rule.free();
        s.stage.free();
        s.full.free();
        s.module.unload();
    }

    /// `rows` rows of `mine` -> `out`, tokens at positions first, first + 1, ...; `spans`: every rank's, rank order.
    pub fn draw(s: *Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, mine: []const Local, rows: usize, first: u64, r: Rule, out: []u32) !void {
        if (spans.len == 1 and mine.len == 1 and spans[0].lo == 0 and spans[0].len() == s.vocab) {
            return s.drawAt(stream, mine[0].logits, rows, first, r, out);
        }
        try s.gather(stream, exchange, spans, mine, rows, s.stage.ptr, s.full.ptr);
        try s.drawFull(stream, rows, first, r, out);
    }

    /// `rows` whole rows already in `full` -> `out` under `r`, tokens at positions first, first + 1, ...
    pub fn drawFull(s: *Sampler, stream: cuda.Stream, rows: usize, first: u64, r: Rule, out: []u32) !void {
        return s.drawAt(stream, s.full.ptr, rows, first, r, out);
    }

    /// `rows` whole contiguous rows at `logits` -> `out` under `r`, tokens at positions first, first + 1, ...
    pub fn drawAt(s: *Sampler, stream: cuda.Stream, logits: u64, rows: usize, first: u64, r: Rule, out: []u32) !void {
        std.debug.assert(rows <= s.rows and out.len >= rows and first >= 1);
        const V = s.vocab;
        const meta = [4]i32{ @intCast(first - 1), 0, 0, 0 }; // row r keys meta[0] + r + 1
        var p_rule = s.rule.ptr;
        var p_meta = s.meta.ptr;
        var p_tok = s.tok.ptr;
        const mo = mappedOffs(@max(s.rows, 16));
        if (s.hbuf) |hb| {
            @memcpy(hb.bytes[0..@sizeOf(Rule)], std.mem.asBytes(&r));
            @memcpy(hb.bytes[mo.meta..][0..16], std.mem.asBytes(&meta));
            p_rule = s.hdev;
            p_meta = s.hdev + mo.meta;
            p_tok = s.hdev + mo.tok;
        } else {
            try s.rule.uploadAsync(0, std.mem.asBytes(&r), stream.handle);
            try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
        }
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(@as(u32, @intCast(V)));
        args.add(p_rule);
        args.add(p_meta);
        args.add(@as(i32, 0));
        args.add(p_tok);
        args.add(@as(u64, 0)); // PROB unused: skips full-vocab expf mass() pass in sample_full
        try cuda.launch.launch(s.tf_draw, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        if (s.hbuf) |hb| {
            @memcpy(std.mem.sliceAsBytes(out[0..rows]), hb.bytes[mo.tok..][0 .. rows * 4]);
        } else {
            try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
        }
    }

    /// Batched TP=1 sampled draw across multiple streams in one shared verify: zero-copy mapped host buffer when available.
    pub const BatchPart = struct { row0: usize, rows: usize, first: u64, rule: Rule };
    pub fn drawBatch(s: *Sampler, stream: cuda.Stream, logits: u64, total_rows: usize, parts: []const BatchPart, out: []u32) !void {
        std.debug.assert(total_rows <= s.rows and total_rows <= 64 and out.len >= total_rows and parts.len <= 16);
        var rules: [64]Rule = undefined;
        var metas: [64]i32 = undefined;
        for (parts) |p| {
            for (0..p.rows) |j| {
                rules[p.row0 + j] = p.rule;
                metas[p.row0 + j] = @intCast(p.first - 1 + j);
            }
        }
        var p_rule = s.rule.ptr;
        var p_meta = s.meta.ptr;
        var p_tok = s.tok.ptr;
        const mo = mappedOffs(@max(s.rows, 16));
        if (s.hbuf) |hb| {
            @memcpy(hb.bytes[0 .. total_rows * @sizeOf(Rule)], std.mem.sliceAsBytes(rules[0..total_rows]));
            @memcpy(hb.bytes[mo.meta..][0 .. total_rows * 4], std.mem.sliceAsBytes(metas[0..total_rows]));
            p_rule = s.hdev;
            p_meta = s.hdev + mo.meta;
            p_tok = s.hdev + mo.tok;
        } else {
            try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..total_rows]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..total_rows]), stream.handle);
        }
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(p_rule);
        args.add(p_meta);
        args.add(p_tok);
        try cuda.launch.launch(s.tf_draw_rows, .{ .grid = .{ .x = @intCast(total_rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        if (s.hbuf) |hb| {
            @memcpy(std.mem.sliceAsBytes(out[0..total_rows]), hb.bytes[mo.tok..][0 .. total_rows * 4]);
        } else {
            try s.tok.download(0, std.mem.sliceAsBytes(out[0..total_rows]));
        }
    }

    /// Single-stream Exact Maximal Coupling draw (`dists.len == rows`).
    pub fn drawAtMc(s: *Sampler, stream: cuda.Stream, logits: u64, rows: usize, first: u64, r: Rule, dists: []const DraftDist, out: []u32) !void {
        std.debug.assert(rows <= s.rows and dists.len == rows and out.len >= rows and first >= 1);
        const meta = [4]i32{ @intCast(first - 1), 0, 0, 0 };
        var p_rule = s.rule.ptr;
        var p_meta = s.meta.ptr;
        var p_mc = s.mc.ptr;
        var p_tok = s.tok.ptr;
        const mo = mappedOffs(@max(s.rows, 16));
        if (s.hbuf) |hb| {
            @memcpy(hb.bytes[0..@sizeOf(Rule)], std.mem.asBytes(&r));
            @memcpy(hb.bytes[mo.meta..][0..16], std.mem.asBytes(&meta));
            @memcpy(hb.bytes[mo.mc..][0 .. rows * @sizeOf(DraftDist)], std.mem.sliceAsBytes(dists));
            p_rule = s.hdev;
            p_meta = s.hdev + mo.meta;
            p_mc = s.hdev + mo.mc;
            p_tok = s.hdev + mo.tok;
        } else {
            try s.rule.uploadAsync(0, std.mem.asBytes(&r), stream.handle);
            try s.meta.uploadAsync(0, std.mem.asBytes(&meta), stream.handle);
            try s.mc.uploadAsync(0, std.mem.sliceAsBytes(dists), stream.handle);
        }
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(p_rule);
        args.add(p_meta);
        args.add(@as(i32, 0));
        args.add(p_tok);
        args.add(p_mc);
        try cuda.launch.launch(s.tf_draw_mc, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        if (s.hbuf) |hb| {
            @memcpy(std.mem.sliceAsBytes(out[0..rows]), hb.bytes[mo.tok..][0 .. rows * 4]);
        } else {
            try s.tok.download(0, std.mem.sliceAsBytes(out[0..rows]));
        }
    }

    /// Batched multi-stream Exact Maximal Coupling draw (`dists.len == total_rows`).
    pub fn drawBatchMc(s: *Sampler, stream: cuda.Stream, logits: u64, total_rows: usize, parts: []const BatchPart, dists: []const DraftDist, out: []u32) !void {
        std.debug.assert(total_rows <= s.rows and total_rows <= 64 and dists.len == total_rows and out.len >= total_rows and parts.len <= 16);
        var rules: [64]Rule = undefined;
        var metas: [64]i32 = undefined;
        for (parts) |p| {
            for (0..p.rows) |j| {
                rules[p.row0 + j] = p.rule;
                metas[p.row0 + j] = @intCast(p.first - 1 + j);
            }
        }
        var p_rule = s.rule.ptr;
        var p_meta = s.meta.ptr;
        var p_mc = s.mc.ptr;
        var p_tok = s.tok.ptr;
        const mo = mappedOffs(@max(s.rows, 16));
        if (s.hbuf) |hb| {
            @memcpy(hb.bytes[0 .. total_rows * @sizeOf(Rule)], std.mem.sliceAsBytes(rules[0..total_rows]));
            @memcpy(hb.bytes[mo.meta..][0 .. total_rows * 4], std.mem.sliceAsBytes(metas[0..total_rows]));
            @memcpy(hb.bytes[mo.mc..][0 .. total_rows * @sizeOf(DraftDist)], std.mem.sliceAsBytes(dists));
            p_rule = s.hdev;
            p_meta = s.hdev + mo.meta;
            p_mc = s.hdev + mo.mc;
            p_tok = s.hdev + mo.tok;
        } else {
            try s.rule.uploadAsync(0, std.mem.sliceAsBytes(rules[0..total_rows]), stream.handle);
            try s.meta.uploadAsync(0, std.mem.sliceAsBytes(metas[0..total_rows]), stream.handle);
            try s.mc.uploadAsync(0, std.mem.sliceAsBytes(dists), stream.handle);
        }
        var args: cuda.Args = .{};
        args.add(logits);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(p_rule);
        args.add(p_meta);
        args.add(p_tok);
        args.add(p_mc);
        try cuda.launch.launch(s.tf_draw_rows_mc, .{ .grid = .{ .x = @intCast(total_rows) }, .block = .{ .x = 1024 } }, stream, &args);
        try stream.synchronize();
        if (s.hbuf) |hb| {
            @memcpy(std.mem.sliceAsBytes(out[0..total_rows]), hb.bytes[mo.tok..][0 .. total_rows * 4]);
        } else {
            try s.tok.download(0, std.mem.sliceAsBytes(out[0..total_rows]));
        }
    }

    /// `full` (bf16 [rows][vocab]) whole on every rank: one broadcast a rank into `stage`, one strided copy a rank.
    pub fn gather(s: *const Sampler, stream: cuda.Stream, exchange: Exchange, spans: []const Span, mine: []const Local, rows: usize, stage: u64, full: u64) !void {
        switch (exchange) {
            .local => for (mine) |l| try s.place(stream, full, l.logits, spans[l.rank], rows),
            .nccl => |x| {
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .stage = stage, .spans = spans, .mine = mine, .rows = rows }, Spread.post);
                for (spans) |span| try s.place(stream, full, stage + rows * span.lo * 2, span, rows);
            },
        }
    }

    /// Fast TP=2 RoCE all-gather into `stage`, with `place` into `full` only when `need_full` (rank 0); falls back to NCCL.
    pub fn gatherRoce(s: *const Sampler, stream: cuda.Stream, group: ?*const cuda.tp_group.Group, exchange: Exchange, spans: []const Span, mine: []const Local, rows: usize, stage: u64, full: u64, need_full: bool) !void {
        if (exchange == .nccl and group != null and spans.len == 2 and mine.len == 1 and spans[0].lo == 0 and spans[0].len() == spans[1].len() and spans[1].lo == spans[0].len()) {
            const bytes = rows * spans[0].len() * 2;
            try group.?.allGather(stream, mine[0].logits, stage, bytes);
            if (need_full) {
                for (spans) |span| try s.place(stream, full, stage + rows * span.lo * 2, span, rows);
            }
            return;
        }
        switch (exchange) {
            .local => if (need_full) for (mine) |l| try s.place(stream, full, l.logits, spans[l.rank], rows),
            .nccl => |x| {
                try x.lib.group(Spread{ .lib = x.lib, .comm = x.comm, .stream = stream, .stage = stage, .spans = spans, .mine = mine, .rows = rows }, Spread.post);
                if (need_full) {
                    for (spans) |span| try s.place(stream, full, stage + rows * span.lo * 2, span, rows);
                }
            },
        }
    }

    /// One rank's columns (bf16 [rows][span], packed) into their columns of `full`.
    fn place(s: *const Sampler, stream: cuda.Stream, full: u64, src: u64, span: Span, rows: usize) !void {
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = span.len() * 2, .dst = full + span.lo * 2, .dst_pitch = s.vocab * 2, .width = span.len() * 2, .height = rows };
        try s.d.check(s.d.api.cuMemcpy2DAsync_v2(&p, stream.handle), "cuMemcpy2DAsync");
    }

    /// Structured output: each of `rows` whole rows in `full` keeps its allowed tokens (`words` u32 a row at `bits`).
    pub fn mask(s: *const Sampler, stream: cuda.Stream, rows: usize, bits: u64, words: usize) !void {
        var args: cuda.Args = .{};
        args.add(s.full.ptr);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(bits);
        args.add(@as(u32, @intCast(words)));
        try cuda.launch.launch(s.tf_grammar_mask, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
    }

    /// sample.cu's logprob words of `rows` whole rows at `full`: each row's pick in `picks`, its `k` best, its rank.
    pub fn logprobRows(s: *const Sampler, stream: cuda.Stream, full: u64, rows: usize, picks: u64, k: u8, out: u64) !void {
        var args: cuda.Args = .{};
        args.add(full);
        args.add(@as(u32, @intCast(s.vocab)));
        args.add(picks);
        args.add(@as(u32, k));
        args.add(@as(u32, 1)); // the rank too: vLLM's prompt_logprobs give it
        args.add(out);
        try cuda.launch.launch(s.tf_logprob_rows, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 1024 } }, stream, &args);
    }

    /// The whole rows a draw read (bf16 [rows][vocab]), for checks against the host rule.
    pub fn rowsRead(s: *const Sampler, rows: usize, host: []u16) !void {
        try s.full.download(0, std.mem.sliceAsBytes(host[0 .. rows * s.vocab]));
    }

    fn copy(s: *const Sampler, stream: cuda.Stream, dst: u64, src: u64, bytes: usize) !void {
        try s.d.check(s.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, stream.handle), "cuMemcpyDtoDAsync");
    }
};

test "rules as nemotron/cuda_sampler fills them; temperature 0 is greedy" {
    const s: Sampling = .{ .seed = 1234, .temperature = 0.5, .top_k = 20, .top_p = 0.95 };
    const r = rule(check(s).?);
    try std.testing.expectEqual(@as(f32, 2.0), r.inv_t);
    try std.testing.expectEqual(@as(u32, 20), r.top_k);
    try std.testing.expect(std.math.isInf(r.min_log));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Rule));
    try std.testing.expectEqual(@as(?Sampling, null), check(.{ .seed = 0, .temperature = 0 }));
}

test "GLM sampler rule: the hand-built rule it replaced, byte for byte; check is ruleFor's gate" {
    const Hand = extern struct { seed: u64, inv_t: f32, top_p: f32, near: f32, min_log: f32, top_k: u32, pad: u32 = 0 };
    const inf = std.math.inf(f64);
    const seeds = [_]u64{ 0, 1234, 1 << 63 | 5, std.math.maxInt(u64) };
    const temps = [_]f64{ -1, 0, 1e-9, 1e-6, 0.5, 0.7, 1, 2, inf };
    const ks = [_]u32{ 0, 1, 20, 1024, 1025 };
    const ps = [_]f64{ 0, 0.5, 0.95, 1, 1.5 };
    const mins = [_]f64{ -1, 0, 1e-12, 0.05, 1 };
    var sampled: usize = 0;
    for (seeds) |seed| for (temps) |t| for (ks) |k| for (ps) |p| for (mins) |m| {
        const s: Sampling = .{ .seed = seed, .temperature = t, .top_k = k, .top_p = p, .min_p = m };
        const h: Hand = .{ .seed = s.seed, .inv_t = @floatCast(1.0 / @max(s.temperature, 1e-6)), .top_p = @floatCast(s.top_p), .near = 20.0, .min_log = @floatCast(s.minLog()), .top_k = s.top_k };
        const r = rule(s);
        try std.testing.expectEqualSlices(u8, std.mem.asBytes(&h), std.mem.asBytes(&r));
        const via = cuda.sample.ruleFor(@as(?Sampling, s));
        try std.testing.expectEqual(check(s) == null, via == null);
        if (via) |v| {
            try std.testing.expectEqualSlices(u8, std.mem.asBytes(&h), std.mem.asBytes(&v));
            sampled += 1;
        }
    };
    try std.testing.expectEqual(@as(usize, 4 * 7 * 5 * 5 * 5), sampled);
    try std.testing.expect(cuda.sample.ruleFor(@as(?Sampling, null)) == null);
}

/// Each rank's columns as one block from that rank (spans may differ in width: TP=3), in one group: world broadcasts.
const Spread = struct {
    lib: *const cuda.nccl.Library,
    comm: cuda.nccl.Comm,
    stream: cuda.Stream,
    stage: u64,
    spans: []const Span,
    mine: []const Local,
    rows: usize,

    fn post(t: Spread) anyerror!void {
        for (t.spans, 0..) |span, q| {
            const at = t.stage + t.rows * span.lo * 2;
            var send = at;
            for (t.mine) |l| if (l.rank == q) {
                send = l.logits;
            };
            try t.lib.check(t.lib.api.ncclBroadcast(send, at, t.rows * span.len(), .bf16, @intCast(q), t.comm, t.stream.handle), "ncclBroadcast");
        }
    }
};
