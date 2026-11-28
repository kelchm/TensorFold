//! Imprint token floor (TF_LEARN_MIN_TOKENS): RAM-only skip live/drain/spill, cold-seed crossing, standalone mode.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Fake = @import("rows_fake.zig").Fake;
const waits = @import("rows_test_wait.zig");
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const t = std.testing;
const a = t.allocator;

const Opened = struct { root: []u8, f: *Fake, s: *pc.Store, r: *rows.Rows };

fn openFloor(tag: []const u8, sync_writes: bool, min_tokens: ?u32, min_new_tokens: ?u32, min_turns: ?u32) !Opened {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    const root = try std.fmt.allocPrint(a, "{s}/tf-cadence-floor-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
    errdefer a.free(root);
    rmTree(root);
    const f = try a.create(Fake);
    errdefer a.destroy(f);
    f.* = .{ .gpa = a, .planned = false };
    const s = try a.create(pc.Store);
    errdefer a.destroy(s);
    s.* = pc.Store.init(a, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1, .planned = false }, 1 << 30);
    errdefer s.deinit();
    const r = try rows.attach(a, s, .{ .root = root, .identity = 29, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .sync_writes = sync_writes, .staging_bytes = 1 << 30, .min_tokens = min_tokens, .min_new_tokens = min_new_tokens, .min_turns = min_turns });
    return .{ .root = root, .f = f, .s = s, .r = r };
}

fn closeFloor(x: Opened) void {
    x.s.deinit();
    x.r.deinit();
    rmTree(x.root);
    a.destroy(x.s);
    a.destroy(x.f);
    a.free(x.root);
}

fn keep(x: Opened, tok: []const u32, at: u32) !void {
    x.f.prompt = tok;
    x.f.at = at;
    x.f.starts = &.{};
    try t.expect(x.s.keep(tok, at, null, &.{}, &.{}));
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

test "imprint floor: prompts below min_tokens stay RAM-only across live, spill eviction, and SIGTERM drain" {
    const p = try makePrompt(2000, 173);
    defer a.free(p);

    // 1) Below floor: 0 live writes, 0 deferred, 0 spill writes, 0 SIGTERM drain writes, 0 skipped.
    {
        const x = try openFloor("below", false, 1000, 8192, 4);
        defer closeFloor(x);
        x.r.spill = .finish;
        for ([_]u32{ 300, 600, 999 }) |at| {
            try keep(x, p[0 .. at + 10], at);
            try settleAll(x.r);
        }
        try t.expectEqual(@as(usize, 3), x.s.entries.items.len);
        try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 0), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

        // Spill eviction on a below-floor RAM entry writes 0 bytes and bumps 0 skips.
        rows.write.evicted(x.r, x.s.entries.items[0]);
        x.s.remove(0);
        try t.expectEqual(@as(u64, 0), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

        // Clean shutdown drain writes 0 bytes for below-floor RAM entries.
        try t.expectEqual(@as(usize, 0), rows.write.drain(x.r, waits.deadline()));
        try t.expectEqual(@as(u64, 0), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    }

    // 2) Growing from < min_tokens to >= min_tokens persists immediately as a cold seed, then cadence applies.
    {
        const x = try openFloor("cross", true, 1000, 8192, 4);
        defer closeFloor(x);
        try keep(x, p[0..450], 400);
        try keep(x, p[0..950], 900);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 0), x.r.counts.writes);
        try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);

        // First state >= 1000 sees no persisted ancestor and persists immediately as a cold seed.
        try keep(x, p[0..1050], 1000);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);

        // Subsequent short turns coalesce under min_new_tokens=8192 / min_turns=4.
        try keep(x, p[0..1250], 1200);
        try settleAll(x.r);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(usize, 1), x.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u32, 1), x.r.cadence.deferred.items[0].turns);
    }
}

test "imprint floor: min_tokens alone (min_new_tokens=0, min_turns=0) persists every turn >= min_tokens" {
    const x = try openFloor("alone", true, 1000, 0, 0);
    defer closeFloor(x);
    const p = try makePrompt(2200, 191);
    defer a.free(p);

    try keep(x, p[0..550], 500);
    try keep(x, p[0..1010], 999);
    try settleAll(x.r);
    try t.expectEqual(@as(u64, 0), x.r.counts.writes);
    try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);

    // Every keep >= 1000 persists immediately instead of deferring forever.
    for ([_]u32{ 1000, 1200, 1450, 1700 }, 1..) |at, want| {
        try keep(x, p[0 .. at + 10], at);
        try settleAll(x.r);
        try t.expectEqual(want, x.r.counts.writes);
        try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    }
}

test "imprint floor: TF_LEARN_MIN_TOKENS env parsing and startup refusal" {
    defer _ = platform.env.unsetenv("TF_LEARN_MIN_TOKENS");
    _ = platform.env.unsetenv("TF_LEARN_MIN_TOKENS");
    try t.expectEqual(@as(u32, 0), (try rows.Cadence.resolve(null, 0, 0)).min_tokens);

    try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_TOKENS", "8192", 1));
    const ok = try rows.Cadence.resolve(null, 0, 0);
    try t.expectEqual(@as(u32, 8192), ok.min_tokens);
    try t.expect(ok.enabled());

    for ([_][:0]const u8{ "-1", "+8192", "abc", " 8192", "8192 ", "4294967296" }) |bad| {
        try t.expectEqual(@as(c_int, 0), platform.env.setenv("TF_LEARN_MIN_TOKENS", bad, 1));
        try t.expectError(error.InvalidEnvironment, rows.Cadence.resolve(null, 0, 0));
        const why = (try platform.environment.refusal(a, platform.environment.Process{}, .{})).?;
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_LEARN_MIN_TOKENS") != null);
    }
}

test "imprint floor: mutable transient entries below min_tokens skip before preserve and startsFor" {
    const sync_write = @import("rows_write_sync.zig");
    const H = struct {
        var transient_calls: usize = 0;
        fn alwaysMutable(_: *anyopaque, _: pc.Saved) bool {
            transient_calls += 1;
            return true;
        }
    };
    const p = try makePrompt(1500, 211);
    defer a.free(p);

    for ([_]bool{ false, true }) |sync_writes| {
        const tag = if (sync_writes) "mut-sync" else "mut-async";
        const x = try openFloor(tag, sync_writes, 1000, 8192, 4);
        defer closeFloor(x);
        var mut_img = x.r.img.*;
        mut_img.transient = H.alwaysMutable;
        x.r.img = &mut_img;
        H.transient_calls = 0;

        // Mutable keeps below min_tokens return at entry of queued: never call transient/preserve/gather or queue.
        for ([_]u32{ 500, 999 }) |at| try keep(x, p[0 .. at + 10], at);
        // Direct sync.queued also exits before startsFor/mutable when below min_tokens.
        sync_write.queued(x.r, x.s.entries.items[0], &.{});
        try t.expectEqual(@as(usize, 0), H.transient_calls);
        try t.expectEqual(@as(usize, 0), x.f.gathered);
        try t.expectEqual(@as(usize, 0), x.r.queue.items.len);
        try t.expectEqual(@as(usize, 0), x.r.cadence.deferred.items.len);
        try t.expectEqual(@as(u64, 0), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
        try t.expect(!rows.write.pending(x.r));

        // Once at >= min_tokens, a mutable entry preserves immediately through the normal transient path.
        try keep(x, p[0..1050], 1000);
        try settleAll(x.r);
        try t.expect(H.transient_calls > 0);
        try t.expect(x.f.gathered > 0);
        try t.expectEqual(@as(u64, 1), x.r.counts.writes);
        try t.expectEqual(@as(u64, 0), x.r.counts.skipped);
    }
}
