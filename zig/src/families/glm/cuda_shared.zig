//! GLM-5.3-Flash's shared windows: several streams' verify windows or whole prompts in one forward, chains per segment.

const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const weights = @import("cuda_weights.zig");
const kda = cuda.kda;
const latent = @import("cuda_latent.zig");
const kda_block = @import("cuda_kda_block.zig");
const dsa_block = @import("cuda_dsa_block.zig");
const glue = @import("cuda_glue.zig");
const projection = @import("cuda_proj.zig");

/// Checks a shared window's segments (a prompt buffer's: whole prompts) against its `rows` rows; each holds its own.
pub fn begin(r: fw.Rank, rows: usize, stream: cuda.Stream) !void {
    const most: usize = if (r.b.prefill) fw.prefill_rows else fw.window_rows;
    if (r.b.prefill and r.segs.len > @import("cuda_state.zig").prompt_heads) return error.BadWindow;
    var at: usize = 0;
    for (r.segs) |g| {
        if (g.row0 != at or g.rows == 0 or g.rows > most) return error.BadWindow;
        try g.st.ready(stream, g.rows);
        at += g.rows;
    }
    if (at != rows) return error.BadWindow;
    for (r.segs) |g| {
        g.st.pending = g.rows;
        g.st.prompt = r.b.prefill;
    }
}

/// Forward.finish's head on a prompt buffer: each segment's last final-norm row, logits row k for segment k.
pub fn heads(f: *const fw.Forward, r: fw.Rank) !void {
    const D = r.w.config.hidden;
    const b = r.b;
    for (r.segs, 0..) |g, k| try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(b.normed + k * D * 2, b.fnormed + (g.row0 + g.rows - 1) * D * 2, D * 2, f.stream.handle), "cuMemcpyDtoDAsync");
    try projection.matmul(f.set(), f.stream, r.w.head, b.normed, D, b.logits, b.kda.mm_part, r.segs.len, r.w.share.vocab.len(), D, false);
}

/// Forward.mixer on a shared window: all rows' projections, each segment's chain or attention, o_proj (null: pieced).
pub fn mixer(f: *const fw.Forward, r: fw.Rank, l: weights.Layer, li: usize, di: usize, rows: usize, out: ?u64) !void {
    const c = &r.w.config;
    const b = r.b;
    switch (l.mixer) {
        .kda => |k| {
            const n = k.heads * kda.dk;
            const w = k.matWidth(); // TF_GLM_KDA_PAD: the projection rows carry the padded width
            var s = b.kda;
            s.p = b.kproj;
            try kda_block.project(f.set(), f.stream, k, s, b.normed, c.hidden, rows);
            if (f.prefetch()) |p| try p.fork(f.stream, l.index, .o); // TF_GLM_L2PF: o read into L2 while the chains run
            if (!b.prefill and f.kda_wide and f.m.kda.lazyReady() and f.m.kda.step_lazy_batched != null and f.m.kda.prep_batched != null and f.m.kda.out_batched != null and r.segs.len >= 2 and r.segs.len <= 4) {
                const fa = 3 * n;
                var prep_b: kda.PrepBatch = std.mem.zeroes(kda.PrepBatch);
                var batch: kda.SegBatch = std.mem.zeroes(kda.SegBatch);
                var out_b: kda.OutBatch = std.mem.zeroes(kda.OutBatch);
                prep_b.count = @intCast(r.segs.len);
                batch.count = @intCast(r.segs.len);
                out_b.count = @intCast(r.segs.len);
                var max_rows: usize = 0;
                for (r.segs, 0..) |g, idx| {
                    const st = g.st;
                    const cur = st.cur[li];
                    const vp = st.proj + li * st.proj_layer * 2;
                    const kv = li * fw.window_rows * st.heads * kda.dk;
                    const sk = st.save_k + kv * 4;
                    const sv = st.save_v + kv * 2;
                    const sg = st.save_g + kv * 4;
                    const sb = st.save_b + li * fw.window_rows * st.heads * 4;
                    const conv = st.conv + li * 3 * st.conv_c * 2;
                    const w_slice: kda.Wide = .{ .q = s.wide.q + g.row0 * n * 4, .y = s.wide.y + g.row0 * n * 2 };
                    var saves_slice: kda.Saves = .{
                        .out = s.saves.out + g.row0 * n * 2,
                        .state_out = st.recAt(1 - cur, li),
                        .k = s.saves.k + g.row0 * n * 4,
                        .v = s.saves.v + g.row0 * n * 2,
                        .g = s.saves.g + g.row0 * n * 4,
                        .b = s.saves.b + g.row0 * k.heads * 4,
                    };
                    const d = st.deferred_keep;
                    const flush = st.deferred_flush;
                    if (!flush) {
                        const row_off = d * st.heads * kda.dk;
                        saves_slice.k = sk + row_off * 4;
                        saves_slice.v = sv + row_off * 2;
                        saves_slice.g = sg + row_off * 4;
                        saves_slice.b = sb + d * st.heads * 4;
                    }
                    max_rows = @max(max_rows, g.rows);
                    prep_b.s[idx] = .{
                        .p_src = b.kproj + g.row0 * w * 2,
                        .p_dst = vp,
                        .a = s.ka + g.row0 * n * 2,
                        .conv_state = conv,
                        .q_out = w_slice.q,
                        .k_save = saves_slice.k,
                        .v_save = saves_slice.v,
                        .g_save = saves_slice.g,
                        .b_save = saves_slice.b,
                        .rows = @intCast(g.rows),
                    };
                    batch.s[idx] = .{
                        .state_in = st.recAt(cur, li),
                        .prev_k = sk, .prev_v = sv, .prev_g = sg, .prev_b = sb,
                        .q_in = w_slice.q, .k_save = saves_slice.k, .v_save = saves_slice.v, .g_save = saves_slice.g, .b_save = saves_slice.b,
                        .y_out = w_slice.y, .state_out = if (flush) saves_slice.state_out else 0,
                        .prev_rows = @intCast(d), .rows = @intCast(g.rows),
                    };
                    out_b.s[idx] = .{
                        .y_in = w_slice.y,
                        .g = s.kg + g.row0 * n * 2,
                        .out = saves_slice.out,
                        .k_src = saves_slice.k, .v_src = saves_slice.v, .g_src = saves_slice.g, .b_src = saves_slice.b,
                        .k_dst = sk, .v_dst = sv, .g_dst = sg, .b_dst = sb,
                        .rows = @intCast(g.rows),
                        .has_save = @intFromBool(flush),
                    };
                    if (flush) st.cur[li] = 1 - cur;
                }
                try kda.prepBatched(&f.m.kda, f.stream, k.heads, w, fa + 2 * kda.dk, n, k.conv_w, k.a_log, k.dt_bias, k.lower, max_rows, prep_b);
                if (r.segs.len >= 2) {
                    try kda.stepLazyBatched(&f.m.kda, f.stream, k.heads, batch);
                } else {
                    for (0..r.segs.len) |idx| try kda.stepLazyOnly(&f.m.kda, f.stream, k.heads, batch.s[idx]);
                }
                try kda.outBatched(&f.m.kda, f.stream, k.heads, n, k.norm_w, k.eps, max_rows, out_b);
            } else for (r.segs) |g| {
                const st = g.st;
                const cur = st.cur[li];
                var v = s;
                v.ka += g.row0 * n * 2;
                v.kg += g.row0 * n * 2;
                v.saves.out += g.row0 * n * 2;
                v.saves.state_out = st.recAt(1 - cur, li);
                const conv = st.conv + li * 3 * st.conv_c * 2;
                if (b.prefill) { // a whole prompt: its rows in place, the layer committed now (as Forward.mixer)
                    v.p = b.kproj + g.row0 * w * 2;
                    try kda_block.chainRows(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), false);
                    try glue.convShift(f.set(), f.stream, conv, v.p, g.rows, g.rows * w, w, 1, 3 * n);
                    st.cur[li] = 1 - cur;
                    continue;
                }
                v.p = st.proj + li * st.proj_layer * 2; // the window's rows stay with the layer until its commit
                try f.d.check(f.d.api.cuMemcpyDtoDAsync_v2(v.p, b.kproj + g.row0 * w * 2, g.rows * w * 2, f.stream.handle), "cuMemcpyDtoDAsync");
                const kv = li * fw.window_rows * st.heads * kda.dk;
                const sk = st.save_k + kv * 4;
                const sv = st.save_v + kv * 2;
                const sg = st.save_g + kv * 4;
                const sb = st.save_b + li * fw.window_rows * st.heads * 4;
                if (f.kda_wide and f.m.kda.lazyReady()) {
                    const d = st.deferred_keep;
                    if (st.deferred_flush) {
                        const lz: kda.Lazy = .{ .prev_k = sk, .prev_v = sv, .prev_g = sg, .prev_b = sb, .prev_rows = d, .flush = true };
                        try kda_block.chainRowsLazy(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), lz);
                        st.cur[li] = 1 - cur;
                    } else {
                        const row_off = d * st.heads * kda.dk;
                        v.saves.k = sk + row_off * 4;
                        v.saves.v = sv + row_off * 2;
                        v.saves.g = sg + row_off * 4;
                        v.saves.b = sb + d * st.heads * 4;
                        const lz: ?kda.Lazy = if (d > 0) .{ .prev_k = sk, .prev_v = sv, .prev_g = sg, .prev_b = sb, .prev_rows = d, .flush = false } else null;
                        try kda_block.chainRowsLazy(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), lz);
                    }
                } else {
                    v.saves.k = sk;
                    v.saves.v = sv;
                    v.saves.g = sg;
                    v.saves.b = sb;
                    try kda_block.chainRows(&f.m.kda, f.stream, k, v, g.rows, conv, st.recAt(cur, li), f.kda_wide);
                }
            }
            if (out) |o| try kda_block.fill(f.set(), f.stream, k, s, 0, rows, o);
        },
        .mla => |a| {
            if (@import("cuda_kv_shard_attn.zig").wanted(f, r)) { // TF_GLM_KV_SHARD: a segment one rank holds alone
                try @import("cuda_kv_shard_attn.zig").shared(f, r, a, di, rows);
                if (out) |o| try dsa_block.fill(f.set(), f.stream, a, b.dsa, 0, rows, o);
                return;
            }
            var sparse_any = false;
            for (r.segs) |g| sparse_any = sparse_any or dsa_block.sparseRows(a, g.st.pos, g.rows);
            try dsa_block.prepare(f.set(), f.stream, a, b.dsa, b.normed, c.hidden, rows, sparse_any);
            // Cohort dispatch: batch all dense-eligible FP8 paged segments (>= 2) together even when another
            // stream in the same batch is long/sparse (e.g. mixed 3-short + 1-long C=4).
            var bsegs: [4]dsa_block.BatchSeg = undefined;
            var n_dense: usize = 0;
            var is_dense: [4]bool = @splat(false);
            if (r.segs.len >= 2 and r.segs.len <= 4 and rows <= b.part_rows and a.lw == 512) {
                for (r.segs, 0..) |g, si| {
                    const cc = g.st.caches[di];
                    if (cc.ls != 0 and cc.latPt() != 0 and cc.pks == 0 and g.st.pos + g.rows <= a.dense_limit) {
                        is_dense[si] = true;
                        bsegs[n_dense] = .{
                            .c = cc,
                            .row0 = g.row0,
                            .rows = g.rows,
                            .pos = g.st.pos_dev,
                            .host_pos = g.st.pos,
                            .nch = @min(latent.chunksFor(g.st.pos + g.rows), b.nch),
                        };
                        n_dense += 1;
                    }
                }
            }
            if (n_dense >= 2) {
                try dsa_block.attendBatch(.{ .set = f.set(), .ops = f.m.ops() }, f.stream, a, bsegs[0..n_dense], b.dsa, rows);
                for (r.segs, 0..) |g, si| {
                    if (is_dense[si]) continue;
                    const nch = @min(latent.chunksFor(g.st.pos + g.rows), b.nch);
                    try dsa_block.attend(.{ .set = f.set(), .ops = f.m.ops() }, f.stream, a, g.st.caches[di], b.dsa, g.row0, g.rows, g.st.pos_dev, g.st.pos, nch, b.part_rows);
                }
            } else {
                for (r.segs) |g| {
                    const nch = @min(latent.chunksFor(g.st.pos + g.rows), b.nch);
                    try dsa_block.attend(.{ .set = f.set(), .ops = f.m.ops() }, f.stream, a, g.st.caches[di], b.dsa, g.row0, g.rows, g.st.pos_dev, g.st.pos, nch, b.part_rows);
                }
            }
            try latent.expandV(f.set(), f.stream, b.dsa.ol, a.wv, b.dsa.vn, rows, a.heads, a.dv, a.lw);
            if (out) |o| try dsa_block.fill(f.set(), f.stream, a, b.dsa, 0, rows, o);
        },
    }
}
