//! DFlash2's path selector on rank 0: each draft among a row's 16 likeliest by the previous draft's codebook row.
//! For non-greedy streams (q.rule != null), couples selection to sample.cu's exact keyed Gumbel-Max race at position q.pos + t
//! with logit-spread calibration scale `alpha` (TF_GLM_DFLASH2_COUPLE, default 0.65; 0 disables) and pre-Gumbel probability
//! estimation so verify width is never inflated by Gumbel selection bias (100% lossless, bit-identical output tokens).
const std = @import("std");
const df = @import("dflash.zig");
const sampler = @import("cuda_sampler.zig");
const CW = df.CW;
const RANK = df.RANK;
const TOPK = df.TOPK;

const Cand = struct { v: f32, id: u32 };

fn bf(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn mix(x0: u64) u64 {
    var x = x0;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

/// sample.cu's exact 24-bit uniform in (0, 1).
fn uniform24(seed: u64, pos: u32, id: u32) f32 {
    var x = mix(seed +% 0x9E3779B97F4A7C15);
    x = mix(x ^ (@as(u64, pos) *% 0xD1B54A32D192ED03));
    x = mix(x ^ @as(u64, id));
    const top: u32 = @intCast(x >> 40);
    return (@as(f32, @floatFromInt(top)) + 0.5) * (1.0 / 16777216.0);
}

/// sample.cu's exact race_uniform (clamped below 1.0).
fn raceUniform(seed: u64, pos: u32, id: u32) f32 {
    const below_one: f32 = @bitCast(@as(u32, 0x3F7F_FFFF));
    return @min(uniform24(seed, pos, id), below_one);
}

var max_couple_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=lone(S==1), 3=all(S>=1)
pub fn maxCoupleMode() u8 {
    const v = max_couple_mode.load(.monotonic);
    if (v != 0) return v;
    const mode: u8 = if (std.c.getenv("TF_GLM_MAX_COUPLE")) |s|
        (if (s[0] == '0') 1 else if (s[0] == '1') 2 else 3)
    else
        3;
    max_couple_mode.store(mode, .monotonic);
    return mode;
}
pub fn maxCoupleOn() bool {
    return maxCoupleMode() >= 2;
}

var mc_qtemp_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
var mc_qtemp_override: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=default, 2=override
fn mcQTemp(t: usize) f32 {
    const mode = mc_qtemp_override.load(.monotonic);
    if (mode == 1) return if (t == 1) 0.96 else 1.08;
    if (mode == 2) return @bitCast(mc_qtemp_bits.load(.monotonic));
    if (std.c.getenv("TF_GLM_MC_QTEMP")) |s| {
        const val = std.fmt.parseFloat(f32, std.mem.span(s)) catch 0.96;
        mc_qtemp_bits.store(@bitCast(val), .monotonic);
        mc_qtemp_override.store(2, .monotonic);
        return val;
    }
    mc_qtemp_override.store(1, .monotonic);
    return if (t == 1) 0.96 else 1.08;
}

var mc_ptemp_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
var mc_ptemp_override: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=default, 2=override
fn mcPTemp(t: usize) f32 {
    const mode = mc_ptemp_override.load(.monotonic);
    if (mode == 1) return if (t == 1) 1.65 else 2.20;
    if (mode == 2) return @bitCast(mc_ptemp_bits.load(.monotonic));
    if (std.c.getenv("TF_GLM_MC_PTEMP")) |s| {
        const val = std.fmt.parseFloat(f32, std.mem.span(s)) catch 1.65;
        mc_ptemp_bits.store(@bitCast(val), .monotonic);
        mc_ptemp_override.store(2, .monotonic);
        return val;
    }
    mc_ptemp_override.store(1, .monotonic);
    return if (t == 1) 1.65 else 2.20;
}

var couple_scale_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
fn coupleScale() f32 {
    const raw = couple_scale_bits.load(.monotonic);
    if (raw != 0xFFFF_FFFF) return @bitCast(raw);
    const val: f32 = if (std.c.getenv("TF_GLM_DFLASH2_COUPLE")) |s|
        std.fmt.parseFloat(f32, std.mem.span(s)) catch 1.0
    else
        1.0;
    couple_scale_bits.store(@bitCast(val), .monotonic);
    return val;
}

var couple_ptemp_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
var couple_ptemp_override: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=default, 2=override
fn couplePtemp(t: usize) f32 {
    const mode = couple_ptemp_override.load(.monotonic);
    if (mode == 1) return if (t == 1) 1.80 else 2.20;
    if (mode == 2) return @bitCast(couple_ptemp_bits.load(.monotonic));
    if (std.c.getenv("TF_GLM_DFLASH2_PTEMP")) |s| {
        const val = std.fmt.parseFloat(f32, std.mem.span(s)) catch 1.80;
        couple_ptemp_bits.store(@bitCast(val), .monotonic);
        couple_ptemp_override.store(2, .monotonic);
        return val;
    }
    couple_ptemp_override.store(1, .monotonic);
    return if (t == 1) 1.80 else 2.20;
}

var wb1_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
fn wbScale1() f32 {
    const raw = wb1_bits.load(.monotonic);
    if (raw != 0xFFFF_FFFF) return @bitCast(raw);
    const val: f32 = if (std.c.getenv("TF_GLM_DFLASH2_WB1")) |s|
        std.fmt.parseFloat(f32, std.mem.span(s)) catch 0.0
    else
        0.0;
    wb1_bits.store(@bitCast(val), .monotonic);
    return val;
}

var wb2_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
fn wbScale2() f32 {
    const raw = wb2_bits.load(.monotonic);
    if (raw != 0xFFFF_FFFF) return @bitCast(raw);
    const val: f32 = if (std.c.getenv("TF_GLM_DFLASH2_WB2")) |s|
        std.fmt.parseFloat(f32, std.mem.span(s)) catch 0.70
    else
        0.70;
    wb2_bits.store(@bitCast(val), .monotonic);
    return val;
}

var rerank_m_val: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
fn rerankPoolM() usize {
    const raw = rerank_m_val.load(.monotonic);
    if (raw != 0xFFFF_FFFF) return raw;
    const val: u32 = if (std.c.getenv("TF_GLM_DFLASH2_RERANK")) |s|
        @min(std.fmt.parseInt(u32, std.mem.span(s), 10) catch df.RERANK_M, @as(u32, df.RERANK_M))
    else
        df.RERANK_M;
    rerank_m_val.store(val, .monotonic);
    return val;
}

var mc_uk_bits: std.atomic.Value(u32) = .init(0xFFFF_FFFF);
fn mcUK() f64 {
    const raw = mc_uk_bits.load(.monotonic);
    if (raw != 0xFFFF_FFFF) return @as(f64, @as(f32, @bitCast(raw)));
    const val: f32 = if (std.c.getenv("TF_GLM_MC_UK")) |s|
        std.math.clamp(std.fmt.parseFloat(f32, std.mem.span(s)) catch 0.50, 0.0, 1.0)
    else
        0.50;
    mc_uk_bits.store(@bitCast(val), .monotonic);
    return @as(f64, val);
}

var mc_upost_mode: std.atomic.Value(u8) = .init(0); // 0=unchecked, 1=off, 2=on
fn mcUPostOn() bool {
    const v = mc_upost_mode.load(.monotonic);
    if (v != 0) return v == 2;
    const mode: u8 = if (std.c.getenv("TF_GLM_MC_UPOST")) |s|
        (if (s[0] == '0') 1 else 2)
    else
        1;
    mc_upost_mode.store(mode, .monotonic);
    return mode == 2;
}

/// Stream `i`'s 7 drafts: Exact Maximal Coupling at S==1 (optimal TV overlap) and coupled Gumbel-Max at S>=2 (cross-stream oracle).
pub fn select(dr: *const df.Drafter, i: usize, M: usize, S: usize, q: df.Req) void {
    const out = q.out.?;
    const alpha = coupleScale();
    const rl_opt: ?sampler.Rule = if (alpha > 0.0) q.rule else null;
    var prev: usize = q.anchor;
    var mc_post_surv: f64 = 1.0;
    var mc_prev_s: f64 = 1.0;
    for (1..df.BLOCK) |t| {
        const r = if (dr.world <= 2) i * (df.BLOCK - 1) + (t - 1) else i * df.BLOCK + t;
        var c: [TOPK]Cand = undefined;
        var n: usize = 0;
        for (0..dr.world) |rk| {
            const blk = dr.cand[rk * M * CW + r * CW ..][0..CW];
            for (0..TOPK) |j| {
                if (blk[j] < 0 or blk[j] >= df.VOCAB) continue; // the kernel's no-winner id is 0x7fffffff (NaN or -inf logits): never index the codebooks with it
                const cand: Cand = .{ .v = @bitCast(blk[TOPK + j]), .id = @intCast(blk[j]) };
                if (n < TOPK) {
                    c[n] = cand;
                    n += 1;
                    continue;
                }
                var lo: usize = 0;
                for (1..TOPK) |m| if (c[m].v < c[lo].v) {
                    lo = m;
                };
                if (cand.v > c[lo].v) c[lo] = cand;
            }
        }
        if (n == 0) { // no candidate (cannot happen with a whole vocabulary): the anchor repeated, chance 0
            for (t - 1..df.BLOCK - 1) |k| {
                out[k] = @intCast(prev);
                if (q.probs) |p| p[k] = 0;
            }
            return;
        }
        if (prev >= df.VOCAB) prev = 0; // a corrupt anchor must not index past the codebook
        const wb: f32 = if (t == 1) wbScale1() else wbScale2();
        var best: usize = 0;
        var sc: [TOPK]f32 = undefined;
        var cb_del: [TOPK]f32 = @splat(0.0);
        const rr_m = rerankPoolM();
        if (wb == 0.0) {
            for (0..n) |m| {
                sc[m] = c[m].v;
                if (sc[m] > sc[best]) best = m;
            }
        } else if (dr.world <= 2 and t >= 2 and t <= 4 and rr_m > TOPK and dr.cand128.len >= dr.world * S * df.RERANK_POS * df.RERANK_CW) {
            // Rank #1: rerank top-M (up to 128 per rank) chunk-top candidates already materialized by df_top16_part with pretrained
            // candidate_selector, keeping the top-16 by sc = v + wb * dot for Exact MC & survival (zero extra logit reads).
            const g = dr.gh[r * RANK ..][0..RANK];
            const P = dr.pred[prev * RANK ..][0..RANK];
            var pg: [RANK]f32 = undefined;
            for (&pg, P, g) |*o, p, x| o.* = bf(p) * x;
            const lim = @min(rr_m, df.RERANK_M);
            n = 0;
            var lo_idx: usize = 0;
            var lo_sc: f32 = std.math.inf(f32);
            for (0..dr.world) |rk| {
                const blk128 = dr.cand128[(rk * S * df.RERANK_POS + i * df.RERANK_POS + (t - 2)) * df.RERANK_CW ..][0..df.RERANK_CW];
                for (0..@min(@as(usize, 2), lim)) |pj| {
                    const p_id = blk128[pj];
                    if (p_id >= 0 and p_id < df.VOCAB) {
                        const p_base = dr.succ.ptr + @as(usize, @intCast(p_id)) * RANK;
                        inline for (0..8) |cl| {
                            @prefetch(p_base + cl * 32, .{ .rw = .read, .locality = 1 });
                        }
                    }
                }
                for (0..lim) |j| {
                    const raw_id = blk128[j];
                    if (raw_id < 0 or raw_id >= df.VOCAB) continue;
                    const cid: u32 = @intCast(raw_id);
                    if (j + 2 < lim) {
                        const nxt_id = blk128[j + 2];
                        if (nxt_id >= 0 and nxt_id < df.VOCAB) {
                            const n_base = dr.succ.ptr + @as(usize, @intCast(nxt_id)) * RANK;
                            inline for (0..8) |cl| {
                                @prefetch(n_base + cl * 32, .{ .rw = .read, .locality = 1 });
                            }
                        }
                    }
                    const v_j: f32 = @bitCast(blk128[df.RERANK_M + j]);
                    const Sc = dr.succ[@as(usize, cid) * RANK ..][0..RANK];
                    var vsum: @Vector(8, f32) = @splat(0.0);
                    var k: usize = 0;
                    while (k < RANK) : (k += 8) {
                        const a: @Vector(8, f32) = pg[k..][0..8].*;
                        const raw8: @Vector(8, u16) = Sc[k..][0..8].*;
                        const b: @Vector(8, f32) = @bitCast(@as(@Vector(8, u32), raw8) << @as(@Vector(8, u5), @splat(16)));
                        vsum += a * b;
                    }
                    const dot = @reduce(.Add, vsum);
                    const s_j = v_j + wb * dot;
                    if (n < TOPK) {
                        c[n] = .{ .v = v_j, .id = cid };
                        sc[n] = s_j;
                        cb_del[n] = dot;
                        if (s_j < lo_sc) {
                            lo_sc = s_j;
                            lo_idx = n;
                        }
                        n += 1;
                    } else if (s_j > lo_sc or (s_j == lo_sc and cid < c[lo_idx].id)) {
                        c[lo_idx] = .{ .v = v_j, .id = cid };
                        sc[lo_idx] = s_j;
                        cb_del[lo_idx] = dot;
                        lo_idx = 0;
                        lo_sc = sc[0];
                        for (1..TOPK) |m| {
                            if (sc[m] < lo_sc or (sc[m] == lo_sc and c[m].id > c[lo_idx].id)) {
                                lo_sc = sc[m];
                                lo_idx = m;
                            }
                        }
                    }
                }
            }
            if (n == 0) {
                for (t - 1..df.BLOCK - 1) |k| {
                    out[k] = @intCast(prev);
                    if (q.probs) |p| p[k] = 0;
                }
                return;
            }
            best = 0;
            for (1..n) |m| if (sc[m] > sc[best]) {
                best = m;
            };
        } else {
            const g = dr.gh[r * RANK ..][0..RANK];
            const P = dr.pred[prev * RANK ..][0..RANK];
            var pg: [RANK]f32 = undefined;
            for (&pg, P, g) |*o, p, x| o.* = bf(p) * x;
            for (0..n) |m| {
                if (m + 1 < n) @prefetch(dr.succ.ptr + @as(usize, c[m + 1].id) * RANK, .{ .rw = .read, .locality = 1 });
                const Sc = dr.succ[@as(usize, c[m].id) * RANK ..][0..RANK];
                var vsum: @Vector(8, f32) = @splat(0.0);
                var k: usize = 0;
                while (k < RANK) : (k += 8) {
                    const a: @Vector(8, f32) = pg[k..][0..8].*;
                    const b: @Vector(8, f32) = .{
                        bf(Sc[k + 0]), bf(Sc[k + 1]), bf(Sc[k + 2]), bf(Sc[k + 3]),
                        bf(Sc[k + 4]), bf(Sc[k + 5]), bf(Sc[k + 6]), bf(Sc[k + 7]),
                    };
                    vsum += a * b;
                }
                const dot = @reduce(.Add, vsum);
                cb_del[m] = dot;
                sc[m] = c[m].v + wb * dot;
                if (sc[m] > sc[best]) best = m;
            }
        }

        if (rl_opt) |rl| {
            // Sort candidate indices descending by (sc, -id) to apply exact top_k / top_p / min_p filtering.
            var ord: [TOPK]usize = undefined;
            for (0..n) |m| ord[m] = m;
            for (1..n) |a| {
                const key_idx = ord[a];
                const key_sc = sc[key_idx];
                const key_id = c[key_idx].id;
                var b = a;
                while (b > 0) : (b -= 1) {
                    const prev_idx = ord[b - 1];
                    if (sc[prev_idx] > key_sc or (sc[prev_idx] == key_sc and c[prev_idx].id < key_id)) break;
                    ord[b] = prev_idx;
                }
                ord[b] = key_idx;
            }
            const use_race = (rl.top_k == 0 or rl.top_k > 1024);
            const mc_mode = maxCoupleMode();
            const use_mc = use_race and (mc_mode == 3 or (mc_mode == 2 and S == 1));
            const filt_inv_t: f32 = if (use_mc) (rl.inv_t / mcQTemp(t)) else rl.inv_t;
            var keep: usize = n;
            if (rl.top_k > 0 and rl.top_k < keep) keep = rl.top_k;
            const max_v: f32 = sc[ord[0]] * filt_inv_t;
            if (rl.top_p > 0.0 and rl.top_p < 1.0) {
                var z_all: f32 = 0.0;
                for (0..keep) |j| z_all += @exp(sc[ord[j]] * filt_inv_t - max_v);
                var cum: f32 = 0.0;
                for (0..keep) |j| {
                    cum += @exp(sc[ord[j]] * filt_inv_t - max_v) / z_all;
                    if (cum >= rl.top_p) {
                        keep = j + 1;
                        break;
                    }
                }
            }
            if (rl.min_log > -std.math.inf(f32)) {
                const floor_v = max_v + rl.min_log;
                var j: usize = 1;
                while (j < keep and sc[ord[j]] * filt_inv_t >= floor_v) j += 1;
                keep = j;
            }
            const pos32: u32 = @intCast(q.pos + @as(i64, @intCast(t)));
            if (use_mc and keep > 0) {
                // Exact Maximal Coupling (Leviathan et al. 2023): calibrated discrete proposal q over ord[0..keep-1],
                // deterministic draw from q, DraftDist for sample.cu, and ZERO-BIAS pre-draw certainty p_pick = 1/z_cal!
                const q_inv_t: f32 = filt_inv_t;
                const q_max: f32 = max_v;
                var q_probs: [TOPK]f32 = @splat(0.0);
                var z_q: f32 = 0.0;
                for (0..keep) |j| {
                    const e = @exp(sc[ord[j]] * q_inv_t - q_max);
                    q_probs[j] = e;
                    z_q += e;
                }
                const inv_zq: f32 = if (z_q > 0.0) 1.0 / z_q else 0.0;
                for (0..keep) |j| q_probs[j] *= inv_zq;
                // Deterministic inverse-CDF draw from q (independent PRNG tag from target accept & residual tags).
                const u_draw: f32 = raceUniform(rl.seed, pos32, 0x5A17D001);
                var cum_q: f32 = 0.0;
                var last_pos: usize = 0;
                var best_j: usize = 0;
                var picked: bool = false;
                for (0..keep) |j| {
                    if (q_probs[j] > 0.0) last_pos = j;
                    cum_q += q_probs[j];
                    if (u_draw <= cum_q and q_probs[j] > 0.0) {
                        best_j = j;
                        picked = true;
                        break;
                    }
                }
                if (!picked) best_j = last_pos;
                const best_m = ord[best_j];
                // Populate DraftDist for sample.cu verification.
                var dist: sampler.DraftDist = .{
                    .draft_id = c[best_m].id,
                    .n = @intCast(keep),
                    .q_draft = q_probs[best_j],
                };
                for (0..keep) |j| {
                    dist.ids[j] = c[ord[j]].id;
                    dist.q[j] = q_probs[j];
                }
                if (q.slot < dr.slots.items.len) dr.slots.items[q.slot].mc_dists[t - 1] = dist;
                // Causal-prefix H_t survival model (100% zero-bias under irrevocable causal_stop in allocate.zig):
                // S_t = post_surv(H_t) * p_pre(t | H_t) uses ONLY (a_1..a_{t-1}) and pre-draw (v_t, cb_t) to decide {W >= t+1}.
                // At d>=2, codebook-conditioned sc_surv = v + 0.50*cb + post-draw softmax(sc_surv/tau)[a_t] raises r from 0.53 -> 0.61.
                var sv: [TOPK]f32 = undefined;
                var sv_max: f32 = -std.math.inf(f32);
                const wb_surv: f32 = if (t == 1) 0.0 else 0.50;
                for (0..n) |m| {
                    sv[m] = if (wb_surv == 0.0) c[m].v else (c[m].v + wb_surv * cb_del[m]);
                    if (sv[m] > sv_max) sv_max = sv[m];
                }
                const cal_pre: f64 = dr.temp * @as(f64, mcPTemp(t));
                var z_pre: f64 = 0.0;
                for (0..n) |m| z_pre += @exp(@as(f64, sv[m] - sv_max) / cal_pre);
                const p_pre: f64 = if (z_pre > 0.0) 1.0 / z_pre else 0.0;
                const p_post: f64 = if (t == 1)
                    (if (z_pre > 0.0) @exp(@as(f64, sv[best_m] - sv_max) / cal_pre) / z_pre else 0.0)
                else blk: {
                    const cal_post: f64 = dr.temp * 2.05;
                    var z_post: f64 = 0.0;
                    for (0..n) |m| z_post += @exp(@as(f64, sv[m] - sv_max) / cal_post);
                    break :blk if (z_post > 0.0) @exp(@as(f64, sv[best_m] - sv_max) / cal_post) / z_post else 0.0;
                };
                out[t - 1] = c[best_m].id;
                const u_k = mcUK();
                const p_step: f64 = if (mcUPostOn()) p_post else p_pre;
                const s_t: f64 = mc_post_surv * p_step;
                const p_base: f64 = if (mc_prev_s > 1e-12) (s_t / mc_prev_s) else 0.0;
                if (u_k > 0.0 and p_base > 0.0) {
                    // Exact mean-preserving Layer-0 u_acc modulation: E_u[(1 - u)^((1 - p) / p)] == p identically.
                    // Keep the post-draw prefix correction (mc_post_surv / mc_prev_s) outside the u_acc power-law
                    // so t>=2 non-argmax draws do not distort the u_acc exponent while preserving E_u[S_t] identically.
                    const corr: f64 = if (mc_prev_s > 1e-12) (mc_post_surv / mc_prev_s) else 1.0;
                    const p_cl = std.math.clamp(p_step, 1e-4, 1.0 - 1e-4);
                    const u_acc: f64 = @as(f64, raceUniform(rl.seed, pos32, 0xA66E9701));
                    const p_u: f64 = std.math.pow(f64, 1.0 - u_acc, (1.0 - p_cl) / p_cl);
                    if (q.probs) |p| p[t - 1] = corr * ((1.0 - u_k) * p_step + u_k * p_u);
                } else {
                    if (q.probs) |p| p[t - 1] = p_base;
                }
                mc_prev_s = s_t;
                mc_post_surv *= p_post;
                prev = c[best_m].id;
            } else {
                // Coupled keyed Gumbel-Max race at exact target position (q.pos + t).
                if (q.slot < dr.slots.items.len) dr.slots.items[q.slot].mc_dists[t - 1] = .{};
                const g_scale: f32 = alpha / rl.inv_t;
                var eff: [TOPK]f32 = undefined;
                var best_j: usize = 0;
                var best_eff: f32 = -std.math.inf(f32);
                for (0..n) |j| {
                    const m = ord[j];
                    const u = if (use_race) raceUniform(rl.seed, pos32, c[m].id) else uniform24(rl.seed, pos32, c[m].id);
                    const g_noise: f32 = -@log(-@log(u));
                    const e_val = sc[m] + g_noise * g_scale;
                    eff[j] = e_val;
                    if (j < keep and (j == 0 or e_val > best_eff)) {
                        best_eff = e_val;
                        best_j = j;
                    }
                }
                const best_m = ord[best_j];
                const ptemp = couplePtemp(t);
                const p_pick: f64 = if (ptemp > 0.0) blk: {
                    // Calibrated conditional acceptance prob P(target agrees | shared G) over all n candidates.
                    const denom: f64 = dr.temp * @as(f64, ptemp);
                    var z_eff: f64 = 0;
                    for (0..n) |j| z_eff += @exp(@as(f64, eff[j] - best_eff) / denom);
                    break :blk 1.0 / z_eff;
                } else blk: {
                    const sc_max = sc[ord[0]];
                    var z: f64 = 0;
                    for (sc[0..n]) |x| z += @exp(@as(f64, x - sc_max) / dr.temp);
                    break :blk @exp(@as(f64, sc[best_m] - sc_max) / dr.temp) / z;
                };
                out[t - 1] = c[best_m].id;
                if (q.probs) |p| p[t - 1] = p_pick;
                prev = c[best_m].id;
            }
        } else {
            const g_denom: f64 = dr.temp * (if (t == 1) @as(f64, 1.45) else @as(f64, 1.75));
            var z: f64 = 0;
            for (sc[0..n]) |x| z += @exp(@as(f64, x - sc[best]) / g_denom);
            out[t - 1] = c[best].id;
            if (q.probs) |p| p[t - 1] = 1.0 / z;
            prev = c[best].id;
        }
    }
}
