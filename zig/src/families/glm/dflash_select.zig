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

/// Stream `i`'s 7 drafts: each row's best of every rank's 16 by logit plus codebook score; coupled Gumbel-Max when sampled.
pub fn select(dr: *const df.Drafter, i: usize, M: usize, q: df.Req) void {
    const out = q.out.?;
    const alpha = coupleScale();
    const rl_opt: ?sampler.Rule = if (alpha > 0.0) q.rule else null;
    var prev: usize = q.anchor;
    for (1..df.BLOCK) |t| {
        const r = if (dr.world == 1) i * (df.BLOCK - 1) + (t - 1) else i * df.BLOCK + t;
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
        if (wb == 0.0) {
            for (0..n) |m| {
                sc[m] = c[m].v;
                if (sc[m] > sc[best]) best = m;
            }
        } else {
            const g = dr.gh[r * RANK ..][0..RANK];
            const P = dr.pred[prev * RANK ..][0..RANK];
            var pg: [RANK]f32 = undefined;
            for (&pg, P, g) |*o, p, x| o.* = bf(p) * x;
            for (0..n) |m| {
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
                sc[m] = c[m].v + wb * @reduce(.Add, vsum);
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
            var keep: usize = n;
            if (rl.top_k > 0 and rl.top_k < keep) keep = rl.top_k;
            const max_v: f32 = sc[ord[0]] * rl.inv_t;
            if (rl.top_p > 0.0 and rl.top_p < 1.0) {
                var z_all: f32 = 0.0;
                for (0..keep) |j| z_all += @exp(sc[ord[j]] * rl.inv_t - max_v);
                var cum: f32 = 0.0;
                for (0..keep) |j| {
                    cum += @exp(sc[ord[j]] * rl.inv_t - max_v) / z_all;
                    if (cum >= rl.top_p) {
                        keep = j + 1;
                        break;
                    }
                }
            }
            if (rl.min_log > -std.math.inf(f32)) {
                const floor_v = max_v + rl.min_log;
                var j: usize = 1;
                while (j < keep and sc[ord[j]] * rl.inv_t >= floor_v) j += 1;
                keep = j;
            }
            // Coupled keyed Gumbel-Max race at exact target position (q.pos + t).
            const pos32: u32 = @intCast(q.pos + @as(i64, @intCast(t)));
            const use_race = (rl.top_k == 0 or rl.top_k > 1024);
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
