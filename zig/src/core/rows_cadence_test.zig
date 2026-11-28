//! Imprint write cadence (TF_LEARN_MIN_NEW_TOKENS, TF_LEARN_MIN_TURNS): coalescing, shutdown flush, env checks.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Fake = @import("rows_fake.zig").Fake;
const fixture = @import("rows_async_fixture.zig");
const waits = @import("rows_test_wait.zig");
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;
const a = t.allocator;

const Opened = struct { root: []u8, f: *Fake, s: *pc.Store, r: *rows.Rows };

fn openStoreOpts(tag: []const u8, sync_writes: bool, min_new_tokens: ?u32, min_turns: ?u32, planned: bool, mark_starts: bool, grid: u32) !Opened {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    const root = try std.fmt.allocPrint(a, "{s}/tf-cadence-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
    errdefer a.free(root);
    rmTree(root);
    const f = try a.create(Fake);
    errdefer a.destroy(f);
    f.* = .{ .gpa = a, .planned = planned };
    const s = try a.create(pc.Store);
    errdefer a.destroy(s);
    s.* = pc.Store.init(a, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = planned, .grid = grid }, 1 << 30);
    errdefer s.deinit();
    const r = try rows.attach(a, s, .{ .root = root, .identity = 19, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .planned = planned, .grid = grid, .mark_starts = mark_starts, .sync_writes = sync_writes, .staging_bytes = 1 << 30, .min_new_tokens = min_new_tokens, .min_turns = min_turns });
    return .{ .root = root, .f = f, .s = s, .r = r };
}

fn openStore(tag: []const u8, sync_writes: bool, min_new_tokens: ?u32, min_turns: ?u32) !Opened {
    return openStoreOpts(tag, sync_writes, min_new_tokens, min_turns, false, false, 0);
}

fn closeStore(x: anytype, keep_files: bool) void {
    x.s.deinit();
    x.r.deinit();
    if (!keep_files) rmTree(x.root);
    a.destroy(x.s);
    a.destroy(x.f);
    a.free(x.root);
}

fn keep(x: anytype, tok: []const u32, at: u32) !void {
    return keepStarts(x, tok, at, &.{});
}

fn keepStarts(x: anytype, tok: []const u32, at: u32, starts: []const u32) !void {
    x.f.prompt = tok;
    x.f.at = at;
    x.f.starts = starts;
    try t.expect(x.s.keep(tok, at, null, starts, &.{}));
}

fn settleAll(r: *rows.Rows) !void {
    const end = waits.deadline();
    while (rows.write.pending(r)) {
        if (rows.write.nowNs() >= end) return error.WriterTimedOut;
        if (!rows.write.step(r)) rows.write.io.nap();
    }
    rows.write.reap(r);
}

fn makePrompt(len: usize, seed: u32) ![]u32 {
    const p = try a.alloc(u32, len);
    for (p, 0..) |*x, i| x.* = @as(u32, @intCast(i)) *% 7919 +% seed;
    return p;
}

test "imprint cadence: default 0/0 keeps per-turn persistence unchanged" {
    const x = try openStore("default", true, 0, 0);
    defer closeStore(x, false);
    const p = try makePrompt(2000, 11);
    defer a.free(p);
    for ([_]u32{ 300, 450, 600, 750 }, 1..) |at, want| {
        try keep(x, p, at);
        try settleAll(x.r);
        try t.expectEqual(want, x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    }
}

test "imprint cadence: cold seed persists, small deltas coalesce without skips, min_new_tokens triggers save" {
    const x = try openStore("tokens", false, 500, 0);
    defer closeStore(x, false);
    const p = try makePrompt(2000, 23);
    defer a.free(p);

    // Cold seed at 300 persists immediately.
    try keep(x, p[0..350], 300);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

    // Small deltas (+100, +250, +499) stay hot in RAM and coalesce without warnings or failure counts.
    for ([_]u32{ 400, 550, 799 }) |at| {
        try keep(x, p[0 .. at + 10], at);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expectEqual(@as(u64, 0), x.r.counts.failed);
        try t.expectEqual(@as(u64, 0), x.r.failures.count);
    }
    try t.expectEqual(@as(usize, 4), x.s.entries.items.len);
    try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);

    // Crossing delta >= 500 (800 - 300 = 500) triggers NVMe persistence; strict prefixes stay until covered at flush.
    try keep(x, p[0..850], 800);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

    // Next small delta (+150) coalesces again relative to the new 800 anchor; flush queues only 950 (+1 write).
    try keep(x, p[0..1000], 950);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}

test "imprint cadence: min_turns triggers save per independent chain even under a shared system prefix" {
    const x = try openStore("turns", true, 8192, 4);
    defer closeStore(x, false);
    const sys = try makePrompt(1600, 31);
    defer a.free(sys);
    const agent_a = try a.dupe(u32, sys);
    defer a.free(agent_a);
    const agent_b = try a.dupe(u32, sys);
    defer a.free(agent_b);
    for (agent_a[400..], 0..) |*tok, i| tok.* = 100_000 +% @as(u32, @intCast(i));
    for (agent_b[400..], 0..) |*tok, i| tok.* = 200_000 +% @as(u32, @intCast(i));

    // Shared system prefix cold seed persists immediately.
    try keep(x, sys[0..380], 350);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Interleave 3 short turns on Agent A and 2 short turns on Agent B: neither hits min_turns=4 yet.
    for ([_]u32{ 500, 650, 800 }) |at| {
        try keep(x, agent_a[0 .. at + 10], at);
        try settleAll(x.r);
    }
    for ([_]u32{ 520, 670 }) |at| {
        try keep(x, agent_b[0 .. at + 10], at);
        try settleAll(x.r);
    }
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

    // Agent A's 4th turn hits min_turns=4 and persists; Agent B's 2 deferred turns remain isolated.
    try keep(x, agent_a[0..960], 950);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);

    // Agent B needs 2 more turns (turns 3 and 4) to persist independently; shutdown flush writes 0 covered prefixes.
    try keep(x, agent_b[0..830], 820);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try keep(x, agent_b[0..980], 970);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
    try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}

test "imprint cadence: in-flight async seed prevents double-seeding and eviction drops deferred without gather" {
    const x = try openStore("inflight", false, 8192, 4);
    defer closeStore(x, false);
    var gate: fixture.Gate = .{};
    defer gate.release.store(true, .release);
    x.r.file_io = gate.io();
    const p = try makePrompt(2000, 41);
    defer a.free(p);

    // Stage cold seed at 300 on async worker and hold it in flight.
    try keep(x, p, 300);
    try t.expect(rows.write.step(x.r));
    while (!gate.entered.load(.acquire)) rows.write.io.nap();
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);

    // Turn 2 arrives while Turn 1 is still in flight: sees in-flight 300 anchor and coalesces cleanly!
    try keep(x, p, 450);
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);

    // Evicting the deferred RAM entry removes it from deferred without gathering (spill == .off).
    const e_idx = for (x.s.entries.items, 0..) |e, i| {
        if (e.at == 450) break i;
    } else return error.MissingEntry;
    x.s.remove(e_idx);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

    gate.release.store(true, .release);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
}

test "imprint cadence: clean shutdown drain flushes only the longest unpersisted tip per chain across restart" {
    const x = try openStore("shutdown", false, 8192, 4);
    const root_copy = try a.dupe(u8, x.root);
    defer {
        rmTree(root_copy);
        a.free(root_copy);
    }
    const p_a = try makePrompt(2000, 51);
    defer a.free(p_a);
    const p_b = try makePrompt(2000, 99);
    defer a.free(p_b);

    // Cold seeds for A (300) and B (320) persist; subsequent short turns coalesce in RAM.
    try keep(x, p_a, 300);
    try keep(x, p_b, 320);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);

    try keep(x, p_a, 450);
    try keep(x, p_a, 600);
    try keep(x, p_a, 750);
    try keep(x, p_b, 500);
    try keep(x, p_b, 680);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 5), x.r.cadence.deferred.items.len);

    // Simulated SIGTERM clean shutdown: rows.write.drain flushes ONLY A@750 and B@680 (+2 writes, not +5!).
    try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
    try t.expectEqual(@as(u64, 4), x.r.counts.writes);
    try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    closeStore(x, true);

    // Reopen from disk after simulated restart: both conversation tips (A@750 and B@680) are durable!
    var f2: Fake = .{ .gpa = a, .planned = false };
    var s2 = pc.Store.init(a, f2.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = false }, 1 << 30);
    const r2 = try rows.attach(a, &s2, .{ .root = root_copy, .identity = 19, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .min_new_tokens = 8192, .min_turns = 4 });
    defer r2.deinit();
    defer s2.deinit();
    try t.expectEqual(@as(usize, 4), r2.states.items.len);
    const best_a = r2.best(p_a, &.{}, &.{}, 0) orelse return error.DiskStateMissing;
    const best_b = r2.best(p_b, &.{}, &.{}, 0) orelse return error.DiskStateMissing;
    try t.expectEqual(@as(u32, 750), r2.states.items[best_a].at);
    try t.expectEqual(@as(u32, 680), r2.states.items[best_b].at);
}

test "imprint cadence: TF_LEARN_MIN_NEW_TOKENS and TF_LEARN_MIN_TURNS env parsing and startup refusal" {
    defer {
        _ = platform.env.unsetenv("TF_LEARN_MIN_NEW_TOKENS");
        _ = platform.env.unsetenv("TF_LEARN_MIN_TURNS");
    }
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_NEW_TOKENS", "8192", 1));
    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_TURNS", "4", 1));
    const ok = try rows.Cadence.resolve(0, null, null);
    try t.expectEqual(@as(u32, 8192), ok.min_new_tokens);
    try t.expectEqual(@as(u32, 4), ok.min_turns);

    // Invalid values fail fast with error.InvalidEnvironment and startup refusal names the variable.
    for ([_][:0]const u8{ "-1", "+4", "abc", " 8192", "8192 ", "4294967296" }) |bad| {
        try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_NEW_TOKENS", bad, 1));
        try t.expectError(error.InvalidEnvironment, rows.Cadence.resolve(0, null, 0));
        const why = (try platform.environment.refusal(a, platform.environment.Process{}, .{})).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_LEARN_MIN_NEW_TOKENS") != null);
    }
    _ = platform.env.unsetenv("TF_LEARN_MIN_NEW_TOKENS");
    for ([_][:0]const u8{ "-1", "+1", "four", " 4", "4294967296" }) |bad| {
        try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_TURNS", bad, 1));
        try t.expectError(error.InvalidEnvironment, rows.Cadence.resolve(0, 0, null));
        const why = (try platform.environment.refusal(a, platform.environment.Process{}, .{})).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_LEARN_MIN_TURNS") != null);
    }
}

test "imprint cadence: forgetAll clears deferred tips so shutdown drain cannot resurrect deleted imprints" {
    const x = try openStore("forget", false, 8192, 4);
    defer closeStore(x, false);
    const p = try makePrompt(1600, 61);
    defer a.free(p);

    try keep(x, p[0..350], 300);
    try settleAll(x.r);
    try keep(x, p[0..500], 450);
    try keep(x, p[0..650], 600);
    try t.expectEqual(@as(usize, 1), x.r.states.items.len);
    try t.expectEqual(@as(usize, 2), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 1), x.r.cadence.saved_len);

    _ = x.r.forgetAll();
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 0), x.r.cadence.saved_len);
    try t.expectEqual(@as(usize, 0), x.r.cadence.saved_next);

    try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
    try t.expectEqual(@as(usize, 0), x.r.states.items.len);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
}

test "imprint cadence: flushToQueue handles out-of-order planned deferred tips without UAF and counts enqueue OOM" {
    const x = try openStoreOpts("ooflush", true, 8192, 8, true, false, 2048);
    defer closeStore(x, false);
    const p = try makePrompt(1600, 71);
    defer a.free(p);
    const starts = [_]u32{ 200, 400, 600, 800 };

    try keepStarts(x, p[0..250], 200, &starts);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Out-of-order deferred keeps [600, 400, 800] all carry heap-allocated `starts`; Pass 1 must not UAF `600`.
    try keepStarts(x, p[0..650], 600, &starts);
    try keepStarts(x, p[0..450], 400, &starts);
    try keepStarts(x, p[0..850], 800, &starts);
    try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);
    for (x.r.cadence.deferred.items) |d| try t.expect(d.starts.len > 0);

    x.r.cadence.flushToQueue(x.r);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try t.expectEqual(@as(u32, 800), x.r.queue.items[0].entry.at);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);

    // Enqueue OOM during flushToQueue frees starts, increments skipped, and leaves zero leaks.
    const starts2 = [_]u32{ 200, 400, 600, 800, 1000 };
    try keepStarts(x, p[0..1050], 1000, &starts2);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
    x.r.queue.shrinkAndFree(a, 0);
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    x.r.gpa = failing.allocator();
    x.r.cadence.flushToQueue(x.r);
    x.r.gpa = a;
    try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(u64, 1), x.r.counts.skipped);
}

test "imprint cadence: multiple marks in one request count as one turn and sibling forks keep ancestor turn counts" {
    const x = try openStore("turns-branch", true, 8192, 3);
    defer closeStore(x, false);
    const base = try makePrompt(1600, 83);
    defer a.free(base);
    const branch_a = try a.dupe(u32, base);
    defer a.free(branch_a);
    const branch_b = try a.dupe(u32, base);
    defer a.free(branch_b);
    for (branch_a[860..], 0..) |*tok, i| tok.* = 300_000 +% @as(u32, @intCast(i));
    for (branch_b[860..], 0..) |*tok, i| tok.* = 400_000 +% @as(u32, @intCast(i));

    // Seed at 300 persists.
    try keep(x, base[0..350], 300);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Single request emitting two marks (fork@500 and history@650) with the same prompt counts as 1 turn, not 2.
    try keep(x, base[0..700], 500);
    try keep(x, base[0..700], 650);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u32, 1), x.r.cadence.deferred.items[0].turns);
    try t.expectEqual(@as(u32, 1), x.r.cadence.deferred.items[1].turns);

    // Turn 2 on shared trunk reaches turns=2 (< 3) and stays deferred.
    try keep(x, base[0..850], 800);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Turn 3 on branch A hits turns=3 and persists; turn 4 on branch A resets to turns=1 relative to A@1000.
    try keep(x, branch_a[0..1050], 1000);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try keep(x, branch_a[0..1250], 1200);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);

    // Sibling branch B forking from deferred 800 retains its turns=2 counter and persists immediately on turn 3.
    try keep(x, branch_b[0..1060], 1010);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}

test "imprint cadence: unstaged queued cold seed evicted before staging does not suppress continuation" {
    const x = try openStore("evict-seed", false, 8192, 4);
    defer closeStore(x, false);
    const p = try makePrompt(1600, 97);
    defer a.free(p);

    // Cold seed at 300 is queued but NOT staged yet: a continuation arriving before staging must NOT coalesce under it.
    try keep(x, p[0..350], 300);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try keep(x, p[0..500], 450);
    try t.expectEqual(@as(usize, 2), x.r.queue.items.len);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);

    // Evicting the un-staged 300 seed from RAM (spill == .off) drops 300; 450 still persists as a cold seed!
    x.s.remove(0);
    try t.expectEqual(@as(usize, 1), x.r.queue.items.len);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(u32, 450), x.r.states.items[0].at);
}

test "imprint cadence: mark_starts ignores persisted ancestors rejected by chain.marksMatch even if in own_starts" {
    const Hook = struct {
        var executed: []const u32 = &.{};
        fn starts(_: *anyopaque, _: pc.Saved) ?[]const u32 {
            return executed;
        }
    };
    const x = try openStoreOpts("marks-cut", true, 8192, 4, true, true, 2048);
    defer closeStore(x, false);
    var img = x.r.img.*;
    img.starts = Hook.starts;
    x.r.img = &img;
    const p = try makePrompt(1600, 107);
    defer a.free(p);

    // Persist an off-grid state at 500 (req_starts={500}).
    Hook.executed = &.{};
    try keepStarts(x, p[0..550], 500, &.{500});
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Next keep at 900 with req_starts={900}: 500 fails marksMatch even though own_starts={500}; must not suppress 900.
    Hook.executed = &.{500};
    try keepStarts(x, p[0..950], 900, &.{900});
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);

    // Continuation at 1200 with req_starts={900, 1200}: 900 satisfies marksMatch and coalesces cleanly.
    Hook.executed = &.{900};
    try keepStarts(x, p[0..1250], 1200, &.{ 900, 1200 });
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
}

test "imprint cadence: same-length edited request resuming deferred ancestor increments turns despite mutated entry.last" {
    const x = try openStore("same-len-resume", true, 8192, 2);
    defer closeStore(x, false);
    const req1 = try makePrompt(700, 123);
    defer a.free(req1);
    const req2 = try a.dupe(u32, req1);
    defer a.free(req2);
    for (req2[510..], 0..) |*tok, i| tok.* = 500_000 +% @as(u32, @intCast(i)); // same length 700, edited suffix

    // Cold seed at 300 persists.
    try keep(x, req1[0..350], 300);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // 700-token request 1 defers mark at 500 (turn 1 < min_turns=2).
    try keep(x, req1, 500);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);

    // Request 2 resumes ancestor@500 (mutating last & used), then keeps 650: must hit turn 2 and persist.
    const anc = x.s.find(req2, &.{}, &.{}).?;
    try t.expectEqual(@as(u32, 500), anc.at);
    x.s.resumed(anc, req2, true);
    try t.expectEqualSlices(u32, req2, anc.last);
    try keep(x, req2, 650);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
}

test "imprint cadence: multi-mark cold turn leaves turns=0 across active worker and states (min_turns 4 and 1)" {
    const p = try makePrompt(3200, 131);
    defer a.free(p);

    // min_turns=4: Turn 0 keeps 4 marks; mark 1 stays in-flight in worker for mark 2, settles for marks 3-4.
    {
        const x = try openStore("multimark-4", false, 8192, 4);
        defer closeStore(x, false);
        var gate: fixture.Gate = .{};
        defer gate.release.store(true, .release);
        x.r.file_io = gate.io();

        try keep(x, p[0..2600], 2000);
        try t.expect(rows.write.step(x.r));
        while (!gate.entered.load(.acquire)) rows.write.io.nap();
        try keep(x, p[0..2600], 2200); // mark 2 against active worker job -> turns=0
        try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u32, 0), x.r.cadence.deferred.items[0].turns);

        gate.release.store(true, .release);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try keep(x, p[0..2600], 2400); // marks 3-4 against settled states -> turns=0
        try keep(x, p[0..2600], 2550);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);
        for (x.r.cadence.deferred.items) |d| try t.expectEqual(@as(u32, 0), d.turns);

        // Turns 1-3 get turns=1,2,3 and coalesce; Turn 4 hits turns=4 and persists.
        for ([_]u32{ 2650, 2750, 2850 }, 1..) |at, want_turns| {
            try keep(x, p[0 .. at + 20], at);
            try settleAll(x.r);
            try t.expectEqual(@as(u64, 1), x.r.counts.writes);
            try t.expectEqual(@as(u32, @intCast(want_turns)), x.r.cadence.deferred.items[x.r.cadence.deferred.items.len - 1].turns);
        }
        try keep(x, p[0..2970], 2950);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    }

    // min_turns=1: marks 2..4 of cold Turn 0 stay turns=0 (1 write total, not 4); Turn 1 persists immediately.
    {
        const x = try openStore("multimark-1", true, 8192, 1);
        defer closeStore(x, false);
        for ([_]u32{ 2000, 2200, 2400, 2550 }) |at| {
            try keep(x, p[0..2600], at);
            try settleAll(x.r);
        }
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(usize, 3), x.r.cadence.deferred.items.len);
        for (x.r.cadence.deferred.items) |d| try t.expectEqual(@as(u32, 0), d.turns);
        try keep(x, p[0..2670], 2650);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    }
}

test "imprint cadence: mid-prefill min_new_tokens save leaves later marks of the same turn at turns=0" {
    const x = try openStore("midprefill-tok", true, 500, 4);
    defer closeStore(x, false);
    const p = try makePrompt(2200, 149);
    defer a.free(p);

    // Turn 0 cold seed at 300 persists.
    try keep(x, p[0..350], 300);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);

    // Large Turn 1: mark 1 (850, delta=550 >= 500) persists; marks 2-3 (1000, 1150) of Turn 1 stay at turns=0.
    try keep(x, p[0..1200], 850);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try keep(x, p[0..1200], 1000);
    try keep(x, p[0..1200], 1150);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 2), x.r.cadence.deferred.items.len);
    for (x.r.cadence.deferred.items) |d| try t.expectEqual(@as(u32, 0), d.turns);

    // Turns 2, 3, 4 keep delta < 500 and stay deferred (turns=1, 2, 3); Turn 5 (delta=490 < 500) hits turns=4.
    for ([_]u32{ 1200, 1250, 1300 }, 1..) |at, want_turns| {
        try keep(x, p[0 .. at + 20], at);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 2), x.r.counts.writes);
        try t.expectEqual(@as(u32, @intCast(want_turns)), x.r.cadence.deferred.items[x.r.cadence.deferred.items.len - 1].turns);
    }
    try keep(x, p[0..1360], 1340);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}

test "imprint cadence: spill promote preserves request fingerprint for later marks of the same turn" {
    const x = try openStore("spill-promote", true, 8192, 1);
    defer closeStore(x, false);
    x.r.spill = .finish;
    const p = try makePrompt(900, 163);
    defer a.free(p);

    try keep(x, p[0..700], 300);
    try settleAll(x.r);
    try keep(x, p[0..700], 450); // deferred mark 2 of Turn 0 (turns=0)
    try t.expectEqual(@as(u64, 1), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);

    // Spill-evict 450 into durable state before mark 3 of Turn 0 arrives.
    const idx = for (x.s.entries.items, 0..) |e, i| {
        if (e.at == 450) break i;
    } else return error.MissingEntry;
    rows.write.evicted(x.r, x.s.entries.items[idx]);
    x.s.remove(idx);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);

    // Mark 3 (600) of Turn 0 selects spilled 450 and stays deferred at turns=0; Turn 1 persists at turns=1.
    try keep(x, p[0..700], 600);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 2), x.r.counts.writes);
    try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
    try t.expectEqual(@as(u32, 0), x.r.cadence.deferred.items[0].turns);
    try keep(x, p[0..760], 700);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 3), x.r.counts.writes);
}
