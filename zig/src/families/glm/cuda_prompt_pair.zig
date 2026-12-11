//! A prompt step of two chunks in one pass (TF_GLM_PROMPT_PAIR): each chunk's exchanges under the other's sites.
const std = @import("std");
const cuda = @import("cuda");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const weights = @import("cuda_weights.zig");
const snapshots = @import("cuda_snapshots.zig");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;

/// The fewest rows a paired step's second chunk takes: a shorter one's sites end before the first's exchanges do.
pub const min_rows = fw.prefill_rows / 4;

/// A paired step's second chunk: twins of the prompt buffers, pieces on their side stream, and its first position.
pub const Pair = struct {
    bp: fw.Buffers,
    pieces: fw.Pieces,
    pos: cuda.DeviceBuffer, // an i32: where the second chunk's view of the sequence starts
    steps: u64 = 0, // paired steps so far (glm-pair-check counts them)

    pub fn init(d: *const cuda.Driver, w: *const weights.Weights, bp: *const fw.Buffers, pieces: *const fw.Pieces, capacity: usize) !Pair {
        var b = try fw.Buffers.initTwin(d, w, bp, capacity);
        errdefer b.deinit();
        var p = try fw.Pieces.initTwin(d, pieces);
        errdefer p.deinit();
        return .{ .bp = b, .pieces = p, .pos = try cuda.DeviceBuffer.alloc(d, 4) };
    }

    pub fn deinit(p: *Pair) void {
        p.pos.free();
        p.pieces.deinit();
        p.bp.deinit();
        p.* = undefined;
    }
};

/// Whether an engine makes the pair's twin: TF_GLM_PROMPT_PAIR on, no solo passes, and ranks to hide exchanges from.
pub fn wanted(on: bool, solo: bool, world: usize) bool {
    return on and !solo and world > 1;
}

/// Whether a step at `start` of a `len`-id prompt takes the next chunk too: min_rows or more there, and no mark inside the pair.
pub fn takesTwo(start: usize, len: usize, world: usize, marks: []const u32) bool {
    const next = start + fw.prefill_rows;
    if (next >= len or len - next < @max(min_rows, world)) return false;
    const rb = @min(len - next, fw.prefill_rows);
    return !hasMarkIn(marks, start, start + fw.prefill_rows + rb - 1);
}

/// Whether a pair with first chunk `ra` and second chunk `rb` at `start` fits in the index ring with matching rebase.
pub fn ringsAgreeFor(base: usize, ring: usize, start: usize, ra: usize, rb: usize) bool {
    return start + fw.prefill_rows > base + ring or start + ra + rb <= base + ring;
}

/// Whether a pair at `start` (b of `rb` rows) rebases the index rings where chunks one at a time do: at a, or not.
pub fn ringsAgree(base: usize, ring: usize, start: usize, rb: usize) bool {
    return ringsAgreeFor(base, ring, start, fw.prefill_rows, rb);
}

fn hasMarkIn(marks: []const u32, lo_excl: usize, hi_incl: usize) bool {
    for (marks) |mk| if (mk > lo_excl and mk <= hi_incl) return true;
    return false;
}

/// The pieces a forward over `b` exchanges in: the engine's, or the pair's for its twin; none for other buffers.
pub fn piecesOf(e: *const Engine, b: *const fw.Buffers) ?*const fw.Pieces {
    if (b == &e.bp) return &e.pieces;
    const p = if (e.pair) |*p| p else return null;
    return if (b == &p.bp) &p.pieces else null;
}

/// Balanced first-chunk size for a final pair4096 step with `rem = len - start` in `[prefill_rows + 256, pair4096_rows]`.
/// Keeps `ra` and `rb = rem - ra` balanced (128-aligned when possible) while respecting `world` and `dflash.WIN`.
fn tailPairRa(start: usize, len: usize, ra_max: usize, world: usize, has_drafter: bool) ?usize {
    if (len <= start) return null;
    const rem = len - start;
    const min_ra_tail: usize = 256;
    if (rem < fw.prefill_rows + min_ra_tail or rem > 2 * ra_max) return null;
    const min_rb = @max(@max(min_rows, world), if (has_drafter) @as(usize, @intCast(dflash.WIN)) else 0);
    if (rem < min_rb + min_ra_tail) return null;
    const max_ra = @min(ra_max, rem - min_rb);
    const min_ra = @max(@max(min_ra_tail, world), rem -| ra_max);
    if (min_ra > max_ra) return null;
    const half_aligned = ((rem / 2) / 128) * 128;
    const clamped = std.math.clamp(half_aligned, min_ra, max_ra);
    const aligned = (clamped / 128) * 128;
    const ra = if (aligned >= min_ra) aligned else clamped;
    if (ra < min_ra_tail or ra > ra_max or rem - ra < min_rb or rem - ra > ra_max) return null;
    return ra;
}

/// Rank 0's paired step width at `start` (0: not paired, `solo_rows`: 2x2048 pair, `pair4096_rows`: 2x4096 pair).
pub fn pairedRows(e: *const Engine, start: usize, len: usize, from: ?engine.Resume, marks: ?engine.Marks) usize {
    if (e.pair == null or !e.settings.pair or e.settings.kv_shard.on or e.prompt_logprobs != null or e.prompt_profs[3] != null) return 0;
    if (e.cur.cuts.items.len > 0) return 0; // a paired step would step over a request start
    if (e.pieces.count == 1 and !e.settings.split) return 0; // run takes such a chunk whole
    const m_at = if (marks) |m| m.at else &.{};
    const base = if (from) |r| (e.snaps.get(r.id) orelse return 0).bases[0] else e.cur.st.base;
    const ring = e.cur.st.ring_rows;
    const no_img = if (e.images) |v| v.rowCount() == 0 else true;
    // Prefer 2x4096 paired passes on TP=2 when buffers + index ring support it (halves MoE/dense weight reads).
    if (no_img and e.bp.rows >= fw.solo_rows and ring >= fw.pair4096_rows) {
        if (len > start and len - start <= fw.pair4096_rows) {
            if (tailPairRa(start, len, fw.solo_rows, e.share.world, e.drafter != null)) |ra| {
                const rb = len - start - ra;
                // A paired step only fires marks at `start`: any mark strictly inside (start, start + ra + rb) would be skipped.
                if (!hasMarkIn(m_at, start, start + ra + rb - 1) and ringsAgreeFor(base, ring, start, ra, rb)) return fw.pair4096_rows;
            }
        } else {
            const ra = fw.solo_rows;
            const next = start + ra;
            if (next < len and len - next >= @max(min_rows, e.share.world)) {
                const rb = @min(len - next, ra);
                const taps_ok = e.drafter == null or next <= len -| @as(usize, @intCast(dflash.WIN));
                if (!hasMarkIn(m_at, start, start + ra + rb - 1) and taps_ok and ringsAgreeFor(base, ring, start, ra, rb)) return fw.pair4096_rows;
            }
        }
    }
    if (!takesTwo(start, len, e.share.world, m_at)) return 0;
    if (e.drafter != null and start + fw.prefill_rows > len -| @as(usize, @intCast(dflash.WIN))) return 0;
    if (ringsAgree(base, ring, start, @min(len - start - fw.prefill_rows, fw.prefill_rows))) return fw.solo_rows;
    return 0;
}

/// Rank 0's choice for the step at `start` (the others take the ids it sends); not with prompt rows, kv_shard or prof.
/// With DFlash2, chunk `a` must finish at or before `len -| dflash.WIN` (no taps needed for `a`; `b` taps into `taps_prefill`).
pub fn pairedAt(e: *const Engine, start: usize, len: usize, from: ?engine.Resume, marks: ?engine.Marks) bool {
    return pairedRows(e, start, len, from, marks) > 0;
}

/// Engine.prefillChunk of two chunks (`part`: both, then the next id): one pass, then each chunk's MTP rows and commit.
pub fn prefill(e: *Engine, part: []const u32, start: usize, len: usize, step_rows: usize, cancel: ?engine.Cancel, marks: ?engine.Marks, split: bool) !?u32 {
    const no_img = if (e.images) |v| v.rowCount() == 0 else true;
    const use_tail = step_rows > fw.solo_rows or (no_img and len - start <= fw.solo_rows and e.bp.rows >= fw.solo_rows and e.cur.st.ring_rows >= fw.pair4096_rows);
    const ra: usize = if (use_tail)
        (tailPairRa(start, len, fw.solo_rows, e.share.world, e.drafter != null) orelse fw.solo_rows)
    else
        fw.prefill_rows;
    if (len <= start + ra or ra > e.bp.rows) return error.BadChunk;
    const rb_max: usize = if (use_tail) fw.solo_rows else fw.prefill_rows;
    const rb: usize = @min(len - start - ra, rb_max);
    const pair = if (e.pair) |*p| p else return error.BadChunk;
    const keep_from = len -| @as(usize, @intCast(dflash.WIN));
    if (rb < e.share.world or part.len != @min(len - start, ra + rb + 1) or (e.drafter != null and start + ra > keep_from) or e.prompt_logprobs != null) return error.BadChunk;
    if (!ringsAgreeFor(e.cur.st.base, e.cur.st.ring_rows, start, ra, rb)) return error.BadChunk; // pairedRows's rule, every rank
    if (marks) |m| if (start > 0 and std.mem.indexOfScalar(u32, m.at, @intCast(start)) != null) m.call(m.ctx, @intCast(start));
    e.gate(cancel) catch |err| {
        if (err == error.Cancelled) try snapshots.interrupted(e, marks, @intCast(start));
        return err;
    };
    var one: [1]fw.Rank = undefined;
    var two: [1]fw.Rank = undefined;
    var fa = e.view(&e.bp, &one);
    var fb = e.view(&pair.bp, &two);
    fa.prof = null;
    fb.prof = null;
    fa.taps = null;
    if (start + ra + rb <= keep_from) fb.taps = null;
    const last = start + ra + rb == len;
    const need_mtp = e.mtp and e.w.mtp != null;
    fa.skip_finish = e.prompt_logprobs == null and !need_mtp;
    fb.skip_finish = !last and e.prompt_logprobs == null and !need_mtp;
    fa.shared_in_ffn = true;
    fb.shared_in_ffn = true;
    fa.index_split = split; // the step's choice (TF_GLM_INDEX_SPLIT) for both chunks
    fb.index_split = split;
    const st = &e.cur.st;
    try st.ready(e.stream, ra + rb); // one rebase for both chunks, at a as a chunk at a time, before b's view copies it
    var sb = st.*;
    sb.pos_dev = pair.pos.ptr;
    try sb.setPos(e.stream, st.pos + ra);
    two[0].st = &sb;
    st.pending = ra;
    st.prompt = true;
    const ids: []const i32 = @ptrCast(part);
    try cuda.copy_source.enqueue(e.d, e.bp.ids, std.mem.sliceAsBytes(ids[0..ra]), e.stream);
    try cuda.copy_source.enqueue(e.d, pair.bp.ids, std.mem.sliceAsBytes(ids[ra .. ra + rb]), e.stream);
    try fw.Forward.pairBody(&fa, &fb, ra, rb);
    pair.steps += 1;
    e.index_splits += @intFromBool(split);
    if (e.drafter) |dr| try dr.prompt(e, e.slot, start + ra, rb, len);
    try mtpRows(e, &fa, ids[1 .. ra + 1], e.bp.fnormed);
    try fa.commit(ra);
    st.pending = rb;
    st.prompt = true;
    var first: ?u32 = null;
    if (last) {
        var t: [1]u32 = undefined;
        try e.draw(pair.bp.logits, 1, len, 0, &t);
        first = t[0];
        try e.holdPrompt(pair.bp.fnormed + (rb - 1) * e.c.hidden * 2);
    }
    try mtpRows(e, &fa, ids[ra + 1 ..], pair.bp.fnormed); // the MTP head on a's buffers, over b's rows
    try fa.commit(rb);
    return first;
}

/// decode._absorb_rows of a chunk: the MTP head over its next ids `nxt` on its final-norm rows `hidden`.
fn mtpRows(e: *Engine, f: *fw.Forward, nxt: []const i32, hidden: u64) !void {
    if (!e.mtp or e.w.mtp == null or nxt.len == 0) return;
    var done: usize = 0;
    while (done < nxt.len) {
        const sub = nxt[done..@min(nxt.len, done + fw.prefill_rows)];
        try f.mtp(sub, &.{hidden + done * e.c.hidden * 2});
        try e.cur.st.setMtpLen(e.stream, e.cur.st.mtp_len + sub.len);
        done += sub.len;
    }
}

test "a prompt step takes the next chunk when it holds min_rows or more and no kept state starts there" {
    const C = fw.prefill_rows;
    try std.testing.expect(takesTwo(0, 2 * C, 3, &.{}));
    try std.testing.expect(takesTwo(0, C + min_rows, 3, &.{}));
    try std.testing.expect(!takesTwo(0, C + min_rows - 1, 3, &.{})); // a shorter tail goes alone
    try std.testing.expect(!takesTwo(0, C, 3, &.{}));
    try std.testing.expect(!takesTwo(C, 2 * C, 3, &.{})); // the prompt's last chunk
    try std.testing.expect(takesTwo(2 * C, 5 * C, 3, &.{}));
    try std.testing.expect(!takesTwo(0, 3 * C, 3, &.{C})); // a state kept at the next chunk's start: that chunk starts a step
    try std.testing.expect(takesTwo(0, 3 * C, 3, &.{ 2 * C, 3 * C })); // marks past the pair
}

test "a pair rebases the index rings where a chunk at a time would, so a ring based at chunk 0 pairs from chunk 2" {
    const C = fw.prefill_rows;
    try std.testing.expect(ringsAgree(0, 2 * C, 0, C)); // neither rebases
    try std.testing.expect(!ringsAgree(0, 2 * C, C, C)); // a chunk at a time rebases at b's start, a pair at a's
    try std.testing.expect(!ringsAgree(0, 2 * C, C, 1));
    try std.testing.expect(ringsAgree(0, 2 * C, 2 * C, C)); // both at a's start
    try std.testing.expect(ringsAgree(C, 2 * C, C, C));
}

test "only ranks that exchange make the twin: TP=1 has no exchanges to hide" {
    try std.testing.expect(!wanted(true, false, 1));
    try std.testing.expect(wanted(true, false, 2));
    try std.testing.expect(!wanted(false, false, 3));
}

test "a server with solo passes holds no twin: they take the pair's steps" {
    try std.testing.expect(!wanted(true, true, 2));
    try std.testing.expect(!wanted(true, true, 3));
}

test "pair4096 and takesTwo decline pairing when a prompt-cache mark sits in chunk b" {
    const C = fw.prefill_rows;
    const ra_tail = tailPairRa(0, 2502, fw.solo_rows, 2, true).?;
    const rb_tail = 2502 - ra_tail;
    try std.testing.expect(ra_tail < C);
    try std.testing.expect(hasMarkIn(&.{C}, 0, ra_tail + rb_tail - 1));
    try std.testing.expect(!hasMarkIn(&.{2502}, 0, ra_tail + rb_tail - 1));
    try std.testing.expect(hasMarkIn(&.{ 3 * C }, 0, 4 * C - 1));
    try std.testing.expect(!hasMarkIn(&.{ 4 * C }, 0, 4 * C - 1));
    try std.testing.expect(!takesTwo(0, 3 * C, 2, &.{ C + 512 }));
    try std.testing.expect(takesTwo(0, 3 * C, 2, &.{ 2 * C }));
}
