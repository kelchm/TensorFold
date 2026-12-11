//! GLM-5.3-Flash's DSA block on CUDA, a rank's latent-path share (the Python family's dsa_block) to an fp32 partial.

const std = @import("std");
const cuda = @import("cuda");
const cuda_pdl = @import("cuda_pdl.zig");
const glue = @import("cuda_glue.zig");
const projection = @import("cuda_proj.zig");
const latent = @import("cuda_latent.zig");
const sparse = @import("cuda_sparse.zig");
const prof = @import("cuda_prof.zig");
const kv_host = @import("cuda_kv_host.zig");

/// A prompt chunk's rows one dense latent attention call takes (geometry.MLA_PROMPT_ATT_ROWS).
pub const prompt_att_rows = 512;

/// The indexer's weights, replicated: [wk | weights_proj] [d + heads][dims], wq_b (as stored), gate, LayerNorm, bias.
pub const Index = struct { kw: projection.Proj, gate: u64, ln_w: u64, ln_b: u64, ape: u64, qb: projection.Proj, heads: usize, d: usize };

/// One DSA layer on a rank of `heads` heads: proj, norms, q_b, kv_b per head as wk/wv, o, indexer; shapes from config.
pub const Layer = struct {
    proj: projection.Proj, // [q_a | kv_a], q_b and o as the checkpoint stores them: bf16, block FP8 or the MTP's MXFP8
    q_norm: u64,
    kv_norm: u64,
    q_b: projection.Proj,
    wk: u64,
    wv: u64,
    o: projection.Proj,
    index: Index,
    heads: usize,
    qk: usize,
    dv: usize,
    lw: usize,
    q_lora: usize,
    dims: usize,
    eps: f32,
    dense_limit: usize, // the largest context whose top-k selection keeps every visible key (Config.keyWidth)
};

/// The caches: latent bf16 [capacity][lw], index keys/gates bf16 [capacity][128], pooled keys bf16 [pk_rows][128].
pub const Caches = struct {
    lc: u64,
    ls: u64 = 0,
    ik: u64,
    ig: u64,
    pk: u64,
    pk_rows: usize,
    pt: u64 = 0, // on pages: the stream's table (i32 page ids), lc and pk then this cache's place in page 0; 0: rows
    ps: u64 = 0, // on pages: bytes from one page to the next
    pks: u64 = 0, // TF_GLM_KV_HOST: the pooled keys' own page stride (their pages on the device); 0: ps
    lpt: u64 = 0, // sharded (TF_GLM_KV_SHARD): the latent rows' own table and stride (lc, ls); 0: pt and ps
    lps: u64 = 0,

    /// The latent rows' table and page stride: pt and ps, or sharded the latent pages' own.
    pub fn latPt(c: Caches) u64 {
        return if (c.lpt != 0) c.lpt else c.pt;
    }

    pub fn latPs(c: Caches) u64 {
        return if (c.lpt != 0) c.lps else c.ps;
    }
};

/// The block's scratch for up to `rows` rows.
pub const Scratch = struct {
    dp: u64, // bf16 [rows][q_lora + lw]
    qr: u64, // bf16 [rows][q_lora]
    xs_qr: u64, // fp32 [rows][q_lora / 64]
    lat: u64, // bf16 [rows][lw]
    xs_lat: u64, // fp32 [rows][lw / 64]
    q: u64, // bf16 [rows][heads qk]
    ikr: u64, // bf16 [rows][160]
    igr: u64, // fp32 [rows][128]
    router_part: u64, // fp32 [router_ks][rows][128]
    qa: u64, // bf16 [rows][heads][lw]
    ol: u64, // bf16 [rows][heads][lw]
    vn: u64, // bf16 [rows][heads dv]
    qi: u64, // bf16 [rows][index heads d]
    partials: latent.Partials,
    dummy: u64, // an i32
    select: sparse.Scratch,
    tokens: u64, // i32 [rows][sparse.width]
    counts: u64, // i32 [rows]
    mm_part: u64, // fp32 split-K partials
    at: u64, // an i32: a prompt block's first position (pos + its first row)
};

/// The kernels: the captured Triton set and glm_ops (the token lists and position offsets).
pub const Kernels = struct { set: glue.Set, ops: cuda.Module, prof: ?*prof.Prof = null, split: ?sparse.Split = null };

/// forward.dsa_block (latent path) of `rows` rows at pos to an fp32 partial; `nch`: 512-key chunks, `part_rows`: block.
pub fn block(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, x: u64, x_stride: usize, rows: usize, pos: u64, host_pos: usize, nch: usize, part_rows: usize, out: u64) !void {
    try body(k, stream, l, c, s, x, x_stride, rows, pos, host_pos, nch, part_rows);
    try fill(k.set, stream, l, s, 0, rows, out);
}

/// forward.out_proj's fill for the DSA block: o_proj of rows lo..hi (s.vn) into out [hi - lo][dims] (fp32 if wide, else bf16).
pub fn fillOut(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64, wide: bool) !void {
    const w = l.heads * l.dv;
    try projection.matmul(set, stream, l.o, s.vn + lo * w * 2, w, out, s.mm_part, hi - lo, l.dims, w, wide);
}

/// forward.out_proj's fill for the DSA block: o_proj of rows lo..hi (s.vn) into out [hi - lo][dims] fp32.
pub fn fill(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, lo: usize, hi: usize, out: u64) !void {
    return fillOut(set, stream, l, s, lo, hi, out, true);
}

/// The block up to its out_proj (s.vn holds the expanded rows).
pub fn body(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, x: u64, x_stride: usize, rows: usize, pos: u64, host_pos: usize, nch: usize, part_rows: usize) !void {
    return bodyFrom(k, stream, l, c, s, x, x_stride, 0, rows, pos, host_pos, nch, part_rows);
}

pub fn bodyFrom(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, x: u64, x_stride: usize, prep_lo: usize, rows: usize, pos: u64, host_pos: usize, nch: usize, part_rows: usize) !void {
    if (prep_lo < rows) {
        if (prep_lo > 0) {
            try prepareRangeNoAbsorb(k.set, stream, l, s, x, x_stride, prep_lo, rows, sparseRows(l, host_pos, rows), k.prof);
        } else {
            try prepareRange(k.set, stream, l, s, x, x_stride, prep_lo, rows, sparseRows(l, host_pos, rows), k.prof);
        }
    }
    // Piece and tail absorb_q calls are not equivalent (issue #3). Early MLA overlap prepares the
    // other products, then absorbs every query row once after the tail has completed q_b.
    if (prep_lo > 0) try latent.absorbQ(k.set, stream, s.q, l.wk, s.qa, rows, l.heads, l.qk, l.lw);
    try attend(k, stream, l, c, s, 0, rows, pos, host_pos, nch, part_rows);
    const stamp = prof.span(k.prof, stream, .projections);
    defer stamp.end();
    try latent.expandV(k.set, stream, s.ol, l.wv, s.vn, rows, l.heads, l.dv, l.lw);
}

/// Whether a sequence at `host_pos` has rows past the dense limit among its next `rows` (the sparse pass).
pub fn sparseRows(l: Layer, host_pos: usize, rows: usize) bool {
    return host_pos + rows - 1 >= l.dense_limit;
}

/// The block's row-by-row part for a shared window: projections, norms, q_b, indexer, absorbed query, `qi`'s query.
pub fn prepare(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, qi: bool) !void {
    return prepareProfile(set, stream, l, s, x, x_stride, rows, qi, null);
}

pub fn prepareRange(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, qi: bool, profile: ?*prof.Prof) !void {
    return prepareRangeOpt(set, stream, l, s, x, x_stride, lo, hi, qi, profile, false);
}

/// Prepare a range without absorb_q; bodyFrom absorbs the full rows after the tail.
pub fn prepareRangeNoAbsorb(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, qi: bool, profile: ?*prof.Prof) !void {
    return prepareRangeOpt(set, stream, l, s, x, x_stride, lo, hi, qi, profile, true);
}

fn prepareRangeOpt(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, lo: usize, hi: usize, qi: bool, profile: ?*prof.Prof, defer_absorb: bool) !void {
    if (lo == 0) return prepareProfileOpt(set, stream, l, s, x, x_stride, hi, qi, profile, defer_absorb);
    const ix = l.index;
    var v = s;
    v.dp += lo * (l.q_lora + l.lw) * 2;
    v.qr += lo * l.q_lora * 2;
    v.xs_qr += lo * (l.q_lora / 64) * 4;
    v.lat += lo * l.lw * 2;
    v.xs_lat += lo * (l.lw / 64) * 4;
    v.q += lo * l.heads * l.qk * 2;
    v.ikr += lo * (ix.d + ix.heads) * 2;
    v.igr += lo * ix.d * 4;
    v.qa += lo * l.heads * l.lw * 2;
    v.qi += lo * ix.heads * ix.d * 2;
    return prepareProfileOpt(set, stream, l, v, x + lo * x_stride * 2, x_stride, hi - lo, qi, profile, defer_absorb);
}

pub fn prepareProfile(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, qi: bool, profile: ?*prof.Prof) !void {
    return prepareProfileOpt(set, stream, l, s, x, x_stride, rows, qi, profile, false);
}

fn prepareProfileOpt(set: glue.Set, stream: cuda.Stream, l: Layer, s: Scratch, x: u64, x_stride: usize, rows: usize, qi: bool, profile: ?*prof.Prof, defer_absorb: bool) !void {
    var stamp = prof.span(profile, stream, .replicated_qakva);
    const width = l.q_lora + l.lw;
    try projection.matmul(set, stream, l.proj, x, x_stride, s.dp, s.mm_part, rows, width, l.dims, false);
    try glue.rmsnorm(set, stream, s.dp, width, l.q_norm, s.qr, l.q_lora, s.xs_qr, l.eps, rows, l.q_lora);
    try glue.rmsnorm(set, stream, s.dp + l.q_lora * 2, width, l.kv_norm, s.lat, l.lw, s.xs_lat, l.eps, rows, l.lw);
    stamp.end();
    stamp = prof.span(profile, stream, .projections);
    defer stamp.end();
    try projection.matmul(set, stream, l.q_b, s.qr, l.q_lora, s.q, s.mm_part, rows, l.heads * l.qk, l.q_lora, false);
    const ix = l.index;
    try projection.matmul(set, stream, ix.kw, x, x_stride, s.ikr, s.mm_part, rows, ix.d + ix.heads, l.dims, false);
    try glue.router(set, stream, x, x_stride, ix.gate, s.igr, s.router_part, rows, l.dims, ix.d);
    if (!defer_absorb) try latent.absorbQ(set, stream, s.q, l.wk, s.qa, rows, l.heads, l.qk, l.lw);
    if (qi) try projection.matmul(set, stream, ix.qb, s.qr, l.q_lora, s.qi, s.mm_part, rows, ix.heads * ix.d, l.q_lora, false);
}

fn attendScratch(l: Layer, s: Scratch, r0: usize) Scratch {
    const ix = l.index;
    var v = s; // the scratch from row r0
    v.lat += r0 * l.lw * 2;
    v.ikr += r0 * (ix.d + ix.heads) * 2;
    v.igr += r0 * ix.d * 4;
    v.qa += r0 * l.heads * l.lw * 2;
    v.ol += r0 * l.heads * l.lw * 2;
    v.qi += r0 * ix.heads * ix.d * 2;
    return v;
}

pub const BatchSeg = struct {
    c: Caches,
    row0: usize,
    rows: usize,
    pos: u64,
    host_pos: usize,
    nch: usize,
};

/// Batched multi-stream dense FP8 paged attend across 2..4 segments (bit-identical to per-segment attend).
pub fn attendBatch(k: Kernels, stream: cuda.Stream, l: Layer, segs: []const BatchSeg, s: Scratch, total_rows: usize) !void {
    const set = k.set;
    const ix = l.index;
    const kw_rows = ix.d + ix.heads;
    var wb: latent.LatWriteBatch = .{ .n_segs = @intCast(segs.len) };
    var mb: latent.MlaDenseBatch = .{ .n_segs = @intCast(segs.len) };
    var ib: sparse.IndexUpdateBatch = .{ .n_segs = @intCast(segs.len) };
    var max_nch: usize = 0;
    var max_rows: usize = 0;
    for (segs, 0..) |g, i| {
        const lt, const tk = try tables(l, g.c);
        wb.row0[i] = @intCast(g.row0);
        wb.rows[i] = @intCast(g.rows);
        wb.cache[i] = g.c.lc;
        wb.scales[i] = g.c.ls;
        wb.pos[i] = g.pos;
        wb.pt[i] = lt.pt;
        wb.ps[i] = @intCast(lt.ps);
        mb.row0[i] = @intCast(g.row0);
        mb.rows[i] = @intCast(g.rows);
        mb.nch[i] = @intCast(g.nch);
        mb.lc[i] = g.c.lc;
        mb.scales[i] = g.c.ls;
        mb.pos[i] = g.pos;
        mb.pt[i] = lt.pt;
        mb.pstep[i] = @intCast(lt.ps);
        ib.row0[i] = @intCast(g.row0);
        ib.rows[i] = @intCast(g.rows);
        ib.ik[i] = g.c.ik;
        ib.ig[i] = g.c.ig;
        ib.pk[i] = g.c.pk;
        ib.pos[i] = g.pos;
        ib.pt[i] = tk.pt;
        ib.ps[i] = @intCast(tk.ps);
        max_nch = @max(max_nch, g.nch);
        max_rows = @max(max_rows, g.rows);
    }
    try latent.latentWriteFormatBatch(set, stream, s.lat, l.lw, total_rows, wb);
    try sparse.indexUpdateBatch(set, stream, s.ikr, kw_rows, s.igr, ix.ln_w, ix.ln_b, ix.ape, total_rows, max_rows, ib);
    const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(l.qk), -0.5));
    try latent.attentionDenseBatch(set, stream, s.qa, s.partials, s.ol, total_rows, l.heads, max_nch, scale, mb);
}

/// One sequence's rows r0..r0 + rows at pos: latent and index keys written, dense then sparse attention into s.ol.
pub fn attend(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, r0: usize, rows: usize, pos: u64, host_pos: usize, nch: usize, part_rows: usize) !void {
    const set = k.set;
    const ix = l.index;
    const kw_rows = ix.d + ix.heads;
    const v = attendScratch(l, s, r0);
    try writeKeys(k, stream, l, c, v, rows, pos);
    const t, const tk = try tables(l, c);
    const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(l.qk), -0.5));
    if (host_pos < l.dense_limit) {
        const dense_rows = @min(rows, l.dense_limit - host_pos);
        const stamp = prof.span(k.prof, stream, .mla);
        var dc = c;
        if (c.pks != 0) if (kv_host.active) |*g| { // host rows: the visible ones, in order, into the slots
            dc = .{ .lc = try g.visible(k.ops, stream, c.lc, c.pt, t.page_rows, pos, dense_rows, l.dense_limit + dense_rows), .ik = c.ik, .ig = c.ig, .pk = c.pk, .pk_rows = c.pk_rows };
        };
        try denseAttention(k, stream, l, dc, v, pos, dense_rows, nch, part_rows, scale);
        stamp.end();
    }
    if (sparseRows(l, host_pos, rows)) {
        try sparse.selectTokensProfile(set, k.ops, stream, v.qi, v.ikr + ix.d * 2, kw_rows, c.pk, tk, pos, host_pos, rows, ix.heads, ix.d, c.pk_rows - 2, v.select, v.tokens, v.counts, k.split, k.prof);
        const stamp = prof.span(k.prof, stream, .mla);
        defer stamp.end();
        if (c.pks != 0) if (kv_host.active) |*g| { // host rows: gather the picks into device slots, attend there
            const slots = try g.gather(k.ops, stream, ix.gate, c.lc, c.pt, t.page_rows, pos, v.tokens, v.counts, rows, sparse.width);
            return latent.sparseAttentionFormat(set, stream, v.qa, slots, 0, .{}, v.tokens, v.counts, sparse.width, v.partials, v.ol, rows, l.heads, l.lw, scale);
        };
        try latent.sparseAttentionFormat(set, stream, v.qa, c.lc, c.ls, latTable(l, c), v.tokens, v.counts, sparse.width, v.partials, v.ol, rows, l.heads, l.lw, scale);
    }
}

/// attend without its attention, for a rank that holds none of the stream's latent rows (TF_GLM_KV_SHARD): the rows'
/// latents written (into this rank's trash page), their index keys and gates, and the token lists (every rank picks,
/// and a split selection all-gathers); the holder attends for both ranks' heads.
pub fn attendNoLatent(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, r0: usize, rows: usize, pos: u64, host_pos: usize) !Scratch {
    const ix = l.index;
    _, const tk = try tables(l, c);
    const v = attendScratch(l, s, r0);
    try writeKeys(k, stream, l, c, v, rows, pos);
    if (sparseRows(l, host_pos, rows)) try sparse.selectTokensProfile(k.set, k.ops, stream, v.qi, v.ikr + ix.d * 2, ix.d + ix.heads, c.pk, tk, pos, host_pos, rows, ix.heads, ix.d, c.pk_rows - 2, v.select, v.tokens, v.counts, k.split, k.prof);
    return v;
}

/// attend's attention alone, for `rows` rows whose latents, keys and token lists are in place: the queries at `qa`, the
/// outputs into `ol` ([rows][heads][lw] bf16), the lists at `tokens` and `counts` (sparse rows), the scratch's partials
/// and position slot; the same launches `attend` makes for those rows. Owner-computed attention (cuda_kv_shard_attn)
/// runs it for the other rank's heads, with that rank's queries.
pub fn attendOnly(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, rows: usize, pos: u64, host_pos: usize, nch: usize, part_rows: usize, qa: u64, ol: u64, tokens: u64, counts: u64) !void {
    var v = s;
    v.qa = qa;
    v.ol = ol;
    const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(l.qk), -0.5));
    if (host_pos < l.dense_limit) {
        const dense_rows = @min(rows, l.dense_limit - host_pos);
        const stamp = prof.span(k.prof, stream, .mla);
        try denseAttention(k, stream, l, c, v, pos, dense_rows, nch, part_rows, scale);
        stamp.end();
    }
    if (sparseRows(l, host_pos, rows)) {
        const stamp = prof.span(k.prof, stream, .mla);
        defer stamp.end();
        try latent.sparseAttentionFormat(k.set, stream, qa, c.lc, c.ls, latTable(l, c), tokens, counts, sparse.width, v.partials, ol, rows, l.heads, l.lw, scale);
    }
}

/// A prompt MTP chunk's block: every row's caches, then the last row's attention and o_proj partial into `out` row 0.
pub fn blockLastRow(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, x: u64, x_stride: usize, rows: usize, pos: u64, host_pos: usize, nch: usize, out: u64) !void {
    if (rows == 0) return error.BadWindow;
    const t, const tk = try tables(l, c);
    const ix = l.index;
    const kw_rows = ix.d + ix.heads;
    try prepareProfile(k.set, stream, l, s, x, x_stride, rows, sparseRows(l, host_pos, rows), k.prof); // every row keeps its query, its latent, its keys
    var stamp = prof.span(k.prof, stream, .cache_write);
    try latent.latentWriteFormat(k.set, stream, s.lat, l.lw, c.lc, c.ls, t, pos, rows, l.lw); // all rows, at pos, before any of them attends
    stamp.end();
    stamp = prof.span(k.prof, stream, .index_update);
    try sparse.indexUpdate(k.set, stream, s.ikr, kw_rows, s.igr, ix.ln_w, ix.ln_b, ix.ape, c.ik, c.ig, c.pk, tk, pos, rows);
    stamp.end();
    try attendLastRow(k, stream, l, c, s, rows, pos, host_pos, nch, t, tk);
    const pstamp = prof.span(k.prof, stream, .projections);
    defer pstamp.end();
    const off = (rows - 1) * l.heads * l.lw * 2;
    try latent.expandV(k.set, stream, s.ol + off, l.wv, s.vn, 1, l.heads, l.dv, l.lw); // its o, into vn's row 0
    try fill(k.set, stream, l, s, 0, 1, out);
}

/// A chunk's last row attending over caches already written: its own query, causal limit and token list.
fn attendLastRow(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, rows: usize, pos: u64, host_pos: usize, nch: usize, t: latent.Table, tk: latent.Table) !void {
    const ix = l.index;
    const r0 = rows - 1;
    var v = s; // the scratch from the last row (its token lists and partials stay at the front)
    v.qa += r0 * l.heads * l.lw * 2;
    v.ol += r0 * l.heads * l.lw * 2;
    v.qi += r0 * ix.heads * ix.d * 2;
    var at = pos; // the last row's own position on the device: pos + r0, so its causal limit is unchanged
    if (r0 > 0) {
        var a: cuda.Args = .{};
        a.add(pos);
        a.add(@as(c_int, @intCast(r0)));
        a.add(v.at);
        try cuda_pdl.launch(try k.ops.function("tf_glm_add_i32"), .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, stream, &a);
        at = v.at;
    }
    const scale: f32 = @floatCast(std.math.pow(f64, @floatFromInt(l.qk), -0.5));
    if (host_pos < l.dense_limit) { // the same keys today's whole-chunk call read for this row
        var stamp = prof.span(k.prof, stream, .mla);
        try latent.attentionFormat(k.set, stream, v.qa, c.lc, c.ls, .{ .pt = c.latPt(), .ps = c.latPs() }, at, v.partials, v.ol, v.dummy, 1, l.heads, l.lw, nch, scale, latent.headBlock(rows));
        stamp.end();
    }
    if (sparseRows(l, host_pos, rows)) {
        // one row at host_pos + r0: the same pool bucket, score columns and token list its block computed for it
        try sparse.selectTokensProfile(k.set, k.ops, stream, v.qi, s.ikr + r0 * (ix.d + ix.heads) * 2 + ix.d * 2, ix.d + ix.heads, c.pk, tk, at, host_pos + r0, 1, ix.heads, ix.d, c.pk_rows - 2, v.select, v.tokens, v.counts, null, k.prof);
        var stamp = prof.span(k.prof, stream, .mla);
        defer stamp.end();
        try latent.sparseAttentionFormat(k.set, stream, v.qa, c.lc, c.ls, t, v.tokens, v.counts, sparse.width, v.partials, v.ol, 1, l.heads, l.lw, scale);
    }
}

/// forward.dense_attention: latent.attention in `part_rows`-row blocks, each at its first row's position.
fn denseAttention(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, pos: u64, rows: usize, nch: usize, part_rows: usize, scale: f32) !void {
    const hb = latent.headBlock(rows);
    const t: latent.Table = .{ .pt = c.latPt(), .ps = c.latPs() };
    // Direct 64-head FP8 paged attention writes BF16 directly without partials, so all rows run in one launch.
    if (latent.useDirect64(c.ls, t, rows, l.heads)) {
        return latent.attentionFormat(k.set, stream, s.qa, c.lc, c.ls, t, pos, s.partials, s.ol, s.dummy, rows, l.heads, l.lw, nch, scale, hb);
    }
    var r0: usize = 0;
    while (r0 < rows) : (r0 += part_rows) {
        const n = @min(part_rows, rows - r0);
        var at = pos;
        if (r0 > 0) {
            var a: cuda.Args = .{};
            a.add(pos);
            a.add(@as(c_int, @intCast(r0)));
            a.add(s.at);
            try cuda_pdl.launch(try k.ops.function("tf_glm_add_i32"), .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, stream, &a);
            at = s.at;
        }
        const off = r0 * l.heads * l.lw * 2;
        try latent.attentionFormat(k.set, stream, s.qa + off, c.lc, c.ls, t, at, s.partials, s.ol + off, s.dummy, n, l.heads, l.lw, nch, scale, hb);
    }
}

/// A cache's tables: latent rows `t`, and pooled keys `tk` (on their own device pages under TF_GLM_KV_HOST).
/// The latent table is the latent pages' own (`latPt`/`latPs`): sharded (TF_GLM_KV_SHARD) they are not the key pages'.
fn tables(l: Layer, c: Caches) !struct { latent.Table, latent.Table } {
    if (c.ps % (l.lw * 2) != 0 or c.latPs() % (l.lw * 2) != 0) return error.LatentShape; // pages whole latent rows apart (the token lists' unit)
    const t = latTable(l, c);
    // the pooled keys' table decides how tf_glm_dsa_tokens writes the lists, so it carries the latent table's units too
    return .{ t, .{ .pt = c.pt, .ps = if (c.pks != 0) c.pks else c.ps, .page_rows = c.ps / (l.lw * 2), .logical = t.logical } };
}

/// The latent rows' table (`tables`[0] but through Caches.latPt/latPs: the same unsharded).
fn latTable(l: Layer, c: Caches) latent.Table {
    return .{ .pt = c.latPt(), .ps = c.latPs(), .page_rows = c.latPs() / (l.lw * 2), .logical = c.ls != 0 };
}

fn writeKeys(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, rows: usize, pos: u64) !void {
    const set = k.set;
    const ix = l.index;
    const kw_rows = ix.d + ix.heads;
    _, const tk = try tables(l, c);
    var stamp = prof.span(k.prof, stream, .cache_write);
    try latent.latentWriteFormat(set, stream, s.lat, l.lw, c.lc, c.ls, latTable(l, c), pos, rows, l.lw);
    stamp.end();
    stamp = prof.span(k.prof, stream, .index_update);
    try sparse.indexUpdate(set, stream, s.ikr, kw_rows, s.igr, ix.ln_w, ix.ln_b, ix.ape, c.ik, c.ig, c.pk, tk, pos, rows);
    stamp.end();
}

/// The existing row projections and cache writes, without attention or output projections.
pub fn commit(k: Kernels, stream: cuda.Stream, l: Layer, c: Caches, s: Scratch, x: u64, stride: usize, rows: usize, pos: u64, host_pos: usize) !void {
    try prepareProfile(k.set, stream, l, s, x, stride, rows, sparseRows(l, host_pos, rows), k.prof);
    try writeKeys(k, stream, l, c, s, rows, pos);
}
