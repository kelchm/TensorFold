//! GLM's opt-in copy facts; acceptance estimates and cost allocation stay in the shared lane core.
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");

/// With DFlash2: a window's ms by rows on two GB10s (EXL3, TF_GLM_PROF: 86 to 107 ms at 5 to 8), shared as glm_cuda's.
pub const window_costs = costTable(@import("cuda_forward.zig").window_rows, 52.0, 6.8);
pub const shared_costs = costTable(engine.shared_rows, 76.0, 4.1);
/// On one GB10 (TP=1, EXL3 2.33bpw mcg + mm8 dense, v9): measured ~55.5 ms at 1 row, +6.50 ms/row.
pub const window_costs_tp1 = costTable(@import("cuda_forward.zig").window_rows, 55.5, 6.50);
/// Shared TP=1 verify tables for mcg (v11, per-concurrency linear tables — no concave knee under irrevocable causal_stop):
/// S=2: 5.65 ms/row, S=3: 5.15 ms/row, S>=4: 4.70 ms/row flat across all w>=4.
pub const shared_costs_tp1 = piecewiseCostTable(engine.shared_rows, 55.5, 8, 5.45, 4.70);
pub const shared_costs_tp1_s2 = costTable(engine.shared_rows, 55.5, 5.65);
pub const shared_costs_tp1_s3 = costTable(engine.shared_rows, 55.5, 5.15);
pub const shared_costs_tp1_s4 = costTable(engine.shared_rows, 55.5, 4.70);
/// On one GB10 (TP=1, EXL3 2.5bpw mul1 + native 5/6-bit EXL3 dense, patches 0059-0072):
/// C=1: 43.4 + 6.87*(w-1); measured post-0072 shared curves (1,919 forwards):
/// S=2: 47.7 + 6.65*(R-1), S=3: 53.7 + 6.22*(R-1), S>=4: 58.7 + 6.04*(R-1).
pub const window_costs_tp1_mul1 = costTable(@import("cuda_forward.zig").window_rows, 43.4, 6.87);
pub const shared_costs_tp1_mul1 = piecewiseCostTable(engine.shared_rows, 58.7, 8, 6.22, 6.04);
pub const shared_costs_tp1_mul1_s2 = costTable(engine.shared_rows, 47.7, 6.65);
pub const shared_costs_tp1_mul1_s3 = costTable(engine.shared_rows, 53.7, 6.22);
pub const shared_costs_tp1_mul1_s4 = costTable(engine.shared_rows, 58.7, 6.04);
/// On two GB10s (TP=2, EXL3 2.5bpw mul1 + sharded native 5/6-bit EXL3 dense/head, post-0088 + g_sk=4):
/// Measured TF_GLM_PROF=1 (verify 2 = 29.41 ms, verify 3 = 33.37 ms, verify 4 = 36.86 ms) + DFlash2 (3.40/3.70/4.25 ms):
/// C=1: 29.3 + 3.60*(w-1); shared: S=2 32.5 + 3.05*(R-1), S=3 35.0 + 2.95*(R-1), S>=4 39.0 + 2.85*(R-1).
pub const window_costs_tp2_mul1 = costTable(@import("cuda_forward.zig").window_rows, 29.3, 3.60);
pub const shared_costs_tp2_mul1 = piecewiseCostTable(engine.shared_rows, 39.0, 8, 2.95, 2.85);
pub const shared_costs_tp2_mul1_s2 = costTable(engine.shared_rows, 32.5, 3.05);
pub const shared_costs_tp2_mul1_s3 = costTable(engine.shared_rows, 35.0, 2.95);
pub const shared_costs_tp2_mul1_s4 = costTable(engine.shared_rows, 39.0, 2.85);
/// On two GB10s (TP=2, EXL3 4.0bpw mul1 K2=8 + sharded native 5/6-bit EXL3 dense/head, ~81.9 GiB/rank):
/// Scaled for 4bpw routed weight bandwidth while keeping 2.5bpw (K2=5) tables untouched.
pub const window_costs_tp2_mul1_k8 = costTable(@import("cuda_forward.zig").window_rows, 36.0, 4.40);
pub const shared_costs_tp2_mul1_k8 = piecewiseCostTable(engine.shared_rows, 47.0, 8, 3.65, 3.50);
pub const shared_costs_tp2_mul1_k8_s2 = costTable(engine.shared_rows, 40.0, 3.80);
pub const shared_costs_tp2_mul1_k8_s3 = costTable(engine.shared_rows, 43.0, 3.65);
pub const shared_costs_tp2_mul1_k8_s4 = costTable(engine.shared_rows, 47.0, 3.50);

fn costTable(comptime n: usize, comptime one: f64, comptime row: f64) [n]lanes.config.Cost {
    var c: [n]lanes.config.Cost = undefined;
    for (&c, 0..) |*x, i| x.* = .{ .width = i + 1, .ms = one + row * @as(f64, @floatFromInt(i)) };
    return c;
}

fn piecewiseCostTable(comptime n: usize, comptime one: f64, comptime knee: usize, comptime row_lo: f64, comptime row_hi: f64) [n]lanes.config.Cost {
    var c: [n]lanes.config.Cost = undefined;
    const at_knee = one + row_lo * @as(f64, @floatFromInt(knee - 1));
    for (&c, 0..) |*x, i| {
        const w = i + 1;
        const ms = if (w <= knee) one + row_lo * @as(f64, @floatFromInt(i)) else at_knee + row_hi * @as(f64, @floatFromInt(w - knee));
        x.* = .{ .width = w, .ms = ms };
    }
    return c;
}

/// The serving drafts switch wins; unset keeps the family's facts. `measured`: timed prices, so no seed tables.
pub fn apply(base: lanes.Model, enabled: bool, measured: bool) lanes.Model {
    if (!enabled or !base.mtp) return base;
    var m = base;
    m.root_copies = true;
    m.context_copies = true;
    m.copy_match = 4;
    m.own_copy_rates = true;
    m.plain_guard = true;
    if (!measured and m.window_costs.len == 0) m.window_costs = &window_costs;
    if (!measured and m.shared_costs.len == 0) m.shared_costs = &shared_costs;
    m.window_costs_lone = false; // every copy pays for its rows, in shared rounds too
    m.shared_drafts = 0;
    // Keep head confidence in the backend's probabilities so every copy still pays its target-window cost.
    m.draft_confidence = null;
    return m;
}

/// The same shared confidence prefix, encoded as zero tail probabilities for the ordinary cost allocator.
pub fn confidence(floor: ?f64, chances: []f64) void {
    if (floor == null) return;
    const kept = (lanes.mtp_policy.Controls{ .floor = floor }).prefix(chances);
    @memset(chances[kept..], 0);
}

/// Publish the explicit head prefix as the held count, so even a cheaper wider tile cannot cross the cap.
pub fn held(ptr: *anyopaque, s: *lanes.Stream, _: @import("std").mem.Allocator) !?lanes.stream.Held {
    const self: *@import("cuda_lanes.zig").Lanes = @ptrCast(@alignCast(ptr));
    if (self.mtp_confidence == null or !self.copy_confidence or self.x.e.drafter != null) return null;
    const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
    if (l.held_n > engine.max_drafts) return error.NoHeldDrafts;
    var chances: [engine.max_drafts]f64 = undefined;
    const out = chances[0..l.held_n];
    const b = self.backend();
    if (!try b.vtable.probabilities.?(ptr, s, out)) return error.NoDraftProbabilities;
    return .{ .count = @intCast((lanes.mtp_policy.Controls{ .floor = self.mtp_confidence }).prefix(out)) };
}
