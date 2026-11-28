//! GLM-5.3-Flash's CUDA kept states on disk (--learn-conversations): every rank's part in rank 0's files.
const std = @import("std");
const cuda = @import("cuda");
const api = @import("engine_api");
const lanes = @import("lanes");
const glm = @import("glm_cuda");
const cuda_disk = @import("cuda_disk.zig");
const img = glm.disk_image;
const ranks = glm.disk_ranks;
const rows = api.prompt_cache.rows;
const Engine = glm.engine.Engine;
const Kept = glm.engine.Kept;
const Allocator = std.mem.Allocator;

pub const image: rows.Image = .{ .parts = parts, .gather = gather, .blank = blank, .blank_bytes = blankBytes, .scatter = scatter, .whole = whole, .starts = startsOf, .set_starts = setStarts };

/// Every rank's prefix bytes, read at attach (the process serves one model; rank 0 alone serves).
pub var prefix_buf: [8]u64 = undefined;
pub var prefixes: []const u64 = &.{};
/// Where each rank's verify window rows begin in its prefix (the probe's hash leaves them out).
pub var window_buf: [prefix_buf.len]u64 = undefined;

fn engineOf(ptr: *anyopaque) *Engine {
    return @ptrCast(@alignCast(ptr));
}

fn blankBytes(ptr: *anyopaque, at: u32) u64 {
    return glm.snapshots.targetBytes(engineOf(ptr), at);
}

fn parts(ptr: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: Allocator) anyerror!void {
    var list: std.ArrayList(img.Part) = .empty;
    defer list.deinit(a);
    try img.storeParts(try ranks.shape(engineOf(ptr)), prefixes, at, &list, a);
    for (list.items) |p| try out.append(a, .{ .bytes = p.bytes, .row = p.row, .per = p.per });
}

/// The other ranks asleep before a disk call go back to sleep after it (their lines, not NCCL, wait meanwhile).
const Rest = struct {
    e: *Engine,
    asleep: bool,

    fn of(e: *Engine) Rest {
        return .{ .e = e, .asleep = ranks.asleep(e) };
    }

    fn done(r: Rest) void {
        if (r.asleep) ranks.rest(r.e) catch |err| std.log.warn("glm: the ranks did not sleep after a disk step ({s})", .{@errorName(err)});
    }
};

fn gather(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, out: []u8) anyerror!void {
    const e = engineOf(ptr);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const rest = Rest.of(e);
    defer rest.done();
    try ranks.agreeWords(e, k.id);
    var pieces: std.ArrayList(img.Piece) = .empty;
    defer pieces.deinit(e.gpa);
    const sh = try ranks.shape(e);
    var loose: std.ArrayList(img.Span) = .empty;
    defer loose.deinit(e.gpa);
    try img.unwritten(sh, prefixes, window_buf[0..prefixes.len], k.at, (try ranks.wordsOf(e, k.id)).mtp_len, &loose, e.gpa);
    var o: usize = 0;
    for (ranges) |g| {
        pieces.clearRetainingCapacity();
        try img.route(sh, prefixes, k.at, g.off, g.len, &pieces, e.gpa);
        const start = o;
        for (pieces.items) |p| {
            const n: usize = @intCast(p.len);
            try ranks.take(e, p.rank, k.id, p.off, out[o..][0..n]);
            o += n;
        }
        img.clear(loose.items, g.off, out[start..o]);
    }
}

/// A new id leased at `at` on every rank, filled by `scatter` and sealed by the words in its last one.
fn blank(ptr: *anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
    const e = engineOf(ptr);
    const rest = Rest.of(e);
    defer rest.done();
    const k = try e.gpa.create(Kept);
    errdefer e.gpa.destroy(k);
    k.* = .{ .id = try ranks.blank(e, at), .at = at };
    return @ptrCast(k);
}

/// The last scatter brings the state's own file, words first: every rank seals it then (the words place the head).
fn scatter(ptr: *anyopaque, saved: api.prompt_cache.Saved, ranges: []const rows.image.Range, in: []const u8) anyerror!void {
    const e = engineOf(ptr);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const rest = Rest.of(e);
    defer rest.done();
    if (ranges.len > 0 and ranges[0].off == 0) {
        if (ranges[0].len < img.Words.bytes or in.len < img.Words.bytes) return error.DiskWords;
        var x: [img.Words.count]u64 = undefined;
        @memcpy(std.mem.sliceAsBytes(&x), in[0..img.Words.bytes]);
        const w = try ranks.decode(e, x, k.at);
        try ranks.seal(e, k.id, w);
        k.below = w.below;
    }
    var pieces: std.ArrayList(img.Piece) = .empty;
    defer pieces.deinit(e.gpa);
    var out: std.ArrayList(ranks.Piece) = .empty; // at TP: the other ranks' bytes and the shared ones, in few steps
    defer out.deinit(e.gpa);
    const sh = try ranks.shape(e);
    var o: usize = 0;
    for (ranges) |g| {
        pieces.clearRetainingCapacity();
        try img.route(sh, prefixes, k.at, g.off, g.len, &pieces, e.gpa);
        for (pieces.items) |p| {
            const n: usize = @intCast(p.len);
            const bytes = in[o..][0..n];
            o += n;
            if (p.rank == 0 and p.off < img.Words.bytes) continue; // the words went with the seal
            if (prefixes.len == 1 or (p.rank == 0 and !p.shared)) {
                try ranks.copy(e, k.id, p.off, @constCast(bytes), false);
            } else try out.append(e.gpa, .{ .to = if (p.shared) ranks.every else p.rank, .off = if (p.shared) p.off - prefixes[0] else p.off, .bytes = bytes });
        }
    }
    if (out.items.len > 0) try ranks.rows(e, k.id, out.items);
}

fn whole(ptr: *anyopaque, saved: api.prompt_cache.Saved) bool {
    const k: *Kept = @ptrCast(@alignCast(saved));
    const s = engineOf(ptr).snaps.get(k.id) orelse return false;
    return s.len != 0;
}

fn startsOf(_: *anyopaque, saved: api.prompt_cache.Saved) ?[]const u32 {
    const k: *const Kept = @ptrCast(@alignCast(saved));
    return if (k.has_executed) k.executed else null;
}

fn setStarts(ptr: *anyopaque, saved: api.prompt_cache.Saved, executed: []const u32) anyerror!void {
    const e = engineOf(ptr);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const dup = try e.gpa.dupe(u32, executed);
    e.gpa.free(k.executed);
    k.executed = dup;
    k.has_executed = true;
}

/// A fixed prompt's store image hashed, other ranks' shared bytes checked equal: both but the bytes it never writes.
fn probe(a: Allocator, io: std.Io, backend: lanes.backend.Backend, e: *Engine) !struct { hash: u64, rate: f64 } {
    const mark: u32 = glm.native.prompt_rows;
    var toks: [glm.native.prompt_rows + 40]u32 = undefined;
    for (&toks, 0..) |*x, i| x.* = @intCast(1000 + i * 7919 % 50000);
    const Hook = struct {
        e: *Engine,
        saved: ?*anyopaque = null,
        failed: ?anyerror = null,
        fn at(p: *anyopaque, _: *lanes.Stream, m: u32) void {
            const h: *@This() = @ptrCast(@alignCast(p));
            h.saved = glm.native.snap_save(h.e, null, m) catch |err| {
                h.failed = err;
                return;
            };
        }
    };
    var hook: Hook = .{ .e = e };
    const marks = [_]u32{mark};
    var s = try lanes.Stream.init(a, .{ .id = "probe", .prompt = &toks, .max_new = 1, .drafts = e.mtp, .reuse = .{ .marks = &marks, .hook = .{ .ptr = &hook, .at = Hook.at } } });
    defer s.deinit(a);
    const t0 = std.Io.Clock.awake.now(io).toNanoseconds();
    backend.vtable.prefill(backend.ptr, &s) catch |err| {
        backend.vtable.release(backend.ptr, &s);
        return err;
    };
    const ns = std.Io.Clock.awake.now(io).toNanoseconds() - t0;
    backend.vtable.release(backend.ptr, &s);
    const saved = hook.saved orelse return hook.failed orelse error.ProbeUnmarked;
    defer glm.native.snap_drop(e, saved);
    const k: *Kept = @ptrCast(@alignCast(saved));
    const sh = try ranks.shape(e);
    const own = img.imageBytes(sh, mark);
    var total = own;
    for (prefixes[1..]) |p| total += p;
    const bytes = try a.alloc(u8, @intCast(total));
    try gather(e, saved, &.{.{ .off = 0, .len = total }}, bytes);
    var loose: std.ArrayList(img.Span) = .empty;
    try img.unwritten(sh, prefixes, window_buf[0..prefixes.len], mark, (try ranks.wordsOf(e, k.id)).mtp_len, &loose, a);
    img.clear(loose.items, 0, bytes);
    const from = img.Words.bytes + sh.prefix;
    const shared = bytes[@intCast(from)..@intCast(own)];
    var past: std.ArrayList(img.Span) = .empty; // the spans past rank 0's prefix, as spans of `shared`
    for (loose.items) |x| if (x.off >= from) try past.append(a, .{ .off = x.off - from, .len = x.len });
    try ranks.same(e, k.id, prefixes, shared, past.items, try a.alloc(u8, shared.len));
    try ranks.rest(e);
    return .{ .hash = std.hash.Wyhash.hash(0x676c6d, bytes), .rate = @as(f64, @floatFromInt(toks.len)) / (@as(f64, @floatFromInt(@max(ns, 1))) / 1e9) };
}

/// What --learn-conversations refuses before it reads a rank: full DSA, TF_KV_SHARE, or too many ranks.
pub fn refusal(e: *const Engine) !void {
    if (e.c.dsa) return error.UnsupportedModel;
    // TF_KV_SHARE leaves a kept state's prefix pages in the pool's prompt cache, outside the lease the image reads
    if (e.share_pages) return error.KvShareWithLearnConversations;
    if (e.share.world > prefix_buf.len) return error.TooManyRanks;
}

/// Identity facts hashed for a GLM disk store (distinct per world, shape, drafter, live-half mode and rank prefixes).
pub fn attachFacts(a: Allocator, world: u64, sh: img.Shape, has_drafter: bool, rank_prefixes: []const u64) ![]u64 {
    var facts: std.ArrayList(u64) = .empty;
    errdefer facts.deinit(a);
    try facts.appendSlice(a, &.{ world, sh.capacity, sh.pool, sh.tail, @intFromBool(sh.head), @intFromBool(sh.scales), @intFromBool(has_drafter) });
    if (sh.live_half) try facts.append(a, 1);
    try facts.appendSlice(a, rank_prefixes);
    return facts.toOwnedSlice(a);
}

/// --learn-conversations: every rank's prefix read, the identity probed on this thread, the store attached.
pub fn attach(a: Allocator, io: std.Io, ctx: *const cuda.Context, o: api.Open, root: []const u8, kernels: ?[]const u8, loaded: anytype, store: *api.prompt_cache.Store) !void {
    const e: *Engine = loaded.target;
    refusal(e) catch |err| {
        if (err == error.KvShareWithLearnConversations) std.log.err("--learn-conversations: GLM-5.3-Flash's disk images read a kept state's whole lease, and TF_KV_SHARE leaves its prefix pages out of it; serve without one of them", .{});
        return err;
    };
    try ranks.prefixes(e, prefix_buf[0..e.share.world], window_buf[0..e.share.world]);
    prefixes = prefix_buf[0..e.share.world];
    const sh = try ranks.shape(e);
    const facts = try attachFacts(a, e.share.world, sh, e.drafter != null, prefixes);
    defer a.free(facts);
    const p = try probe(a, io, loaded.backend, e);
    const id = try cuda_disk.identityOf(a, io, ctx, o.dir, kernels, facts, p.hash, .{ .family = o.model_type, .backend = "cuda" });
    const r = try open(store, o, root, id, img.longest(sh));
    r.prefill_rate = p.rate;
    std.log.info("glm: conversation states on disk in {s} ({d} states, {d} MiB of {d} MiB; {d} ranks' parts; a save stages up to {d} MiB)", .{ r.dir, r.states.items.len, r.held() >> 20, r.cap >> 20, prefixes.len, r.staging_bytes >> 20 });
}

/// The store for `id` through the shared attach, whose staging floor covers the longest RAM-fitting state whole.
pub fn open(store: *api.prompt_cache.Store, o: api.Open, root: []const u8, id: u64, longest: u32) !*rows.Rows {
    return openWithFloor(store, o, root, id, longest, 1 << 30, glm.env.requestStarts() == .marks);
}

/// Internal open allowing tests to bound the base staging floor and `mark_starts` without mutating process env.
pub fn openWithFloor(store: *api.prompt_cache.Store, o: api.Open, root: []const u8, id: u64, longest: u32, staging_floor: u64, mark_starts: bool) !*rows.Rows {
    const gib: f64 = 1 << 30;
    // spill stays off: an eviction would gather on rank 0 mid-pass while the other ranks wait in the gate's all-reduce
    const r = try rows.attach(store.gpa, store, .{ .root = root, .identity = id, .cap = @intFromFloat(o.learn_gib * gib), .floor = @intFromFloat(o.learn_min_free_gib * gib), .daily = @intFromFloat(o.learn_daily_gib * gib), .lookahead = store.rules.lookahead, .planned = store.rules.planned, .grid = store.rules.grid, .staging_bytes = staging_floor, .longest = longest, .mark_starts = mark_starts });
    for (0..4) |rem| if (maxFittingResidue(store, longest, @intCast(rem))) |fit| {
        r.staging_bytes = @max(r.staging_bytes, rows.write.coldCharge(r, fit) catch 0);
    };
    return r;
}

/// Longest `at <= longest` with `at % 4 == rem` whose per-rank RAM snapshot fits `store.budget`.
fn maxFittingResidue(store: *const api.prompt_cache.Store, longest: u32, rem: u32) ?u32 {
    const min_at: u32 = if (rem == 0) 4 else rem;
    if (store.budget == 0 or min_at > longest) return null;
    const max_k = (longest - min_at) / 4;
    const max_bytes = store.family.vtable.bytes(store.family.ptr, min_at + max_k * 4);
    if (max_bytes == 0 or max_bytes <= store.budget) return if (max_bytes == 0) null else min_at + max_k * 4;
    const min_bytes = store.family.vtable.bytes(store.family.ptr, min_at);
    if (min_bytes == 0 or min_bytes > store.budget) return null;
    var lo: u32 = 0;
    var hi: u32 = max_k;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if (store.family.vtable.bytes(store.family.ptr, min_at + mid * 4) <= store.budget) lo = mid else hi = mid;
    }
    return min_at + lo * 4;
}

test "GLM disk attach: TF_KV_SHARE and more ranks than the prefixes hold are refused by name" {
    const e = try std.testing.allocator.create(Engine);
    defer std.testing.allocator.destroy(e);
    e.c = .{};
    e.share_pages = false;
    e.share.world = prefix_buf.len;
    try refusal(e);
    e.share.world = prefix_buf.len + 1;
    try std.testing.expectError(error.TooManyRanks, refusal(e));
    e.share.world = 2;
    e.share_pages = true;
    try std.testing.expectError(error.KvShareWithLearnConversations, refusal(e));
}

test "CUDA disk open: GLM gather zeros unwritten pooled-key tail and scratch spans for BF16 and paged FP8" {
    const gpa = std.testing.allocator;
    const Host = struct {
        var held: [16]struct { ptr: u64 = 0, len: usize = 0 } = @splat(.{});
        fn bytes(p: u64, n: usize) []u8 {
            return @as([*]u8, @ptrFromInt(p))[0..n];
        }
        fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
            const m = std.heap.page_allocator.alloc(u8, n) catch return 2;
            for (&held) |*h| if (h.ptr == 0) {
                h.* = .{ .ptr = @intFromPtr(m.ptr), .len = n };
                out.* = h.ptr;
                return 0;
            };
            std.heap.page_allocator.free(m);
            return 2;
        }
        fn free(p: u64) callconv(.c) cuda.abi.Result {
            for (&held) |*h| if (h.ptr == p) {
                std.heap.page_allocator.free(bytes(h.ptr, h.len));
                h.* = .{};
                return 0;
            };
            return 1;
        }
        fn set(p: u64, v: u8, n: usize) callconv(.c) cuda.abi.Result {
            @memset(bytes(p, n), v);
            return 0;
        }
        fn dtoh(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], bytes(src, n));
            return 0;
        }
        fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn ctxDev(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn devAttr(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn driver() cuda.Driver {
            var d: cuda.Driver = undefined;
            d.api.cuMemAlloc_v2 = alloc;
            d.api.cuMemFree_v2 = free;
            d.api.cuMemsetD8_v2 = set;
            d.api.cuMemcpyDtoH_v2 = dtoh;
            d.api.cuMemcpyHtoD_v2 = htod;
            d.api.cuCtxGetDevice = ctxDev;
            d.api.cuDeviceGetAttribute = devAttr;
            return d;
        }
    };
    const saved_prefixes = prefixes;
    const saved_link = ranks.link;
    defer {
        prefixes = saved_prefixes;
        ranks.link = saved_link;
    }
    ranks.link = null;
    var layers: [4]glm.weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    var w: glm.weights.Weights = undefined;
    w.config = .{};
    w.share = try glm.shard.Share.of(&w.config, 0, 1);
    w.layers = &layers;
    var d = Host.driver();
    const cap: usize = 2048;
    const at: u32 = 1024;
    const table_len = (cap + glm.state.page_rows - 1) / glm.state.page_rows;
    for ([_]bool{ false, true }) |kv8| for ([_]bool{ false, true }) |head| {
        const page = glm.state.pageBytesOf(&w, kv8, head);
        var kv = try cuda.DeviceBuffer.alloc(&d, table_len * page);
        defer kv.free();
        const layout: glm.state.Paged = .{ .kv = kv.ptr, .pages = table_len, .page_bytes = page };
        const Seq = @typeInfo(@FieldType(Engine, "cur")).pointer.child;
        var seq: Seq = .{ .st = try glm.state.State.initPagedFormat(gpa, &d, &w, cap, layout, kv8, head) };
        defer seq.st.deinit();
        const e = try gpa.create(Engine);
        defer gpa.destroy(e);
        e.gpa = gpa;
        e.d = &d;
        e.c = w.config;
        e.share = w.share;
        e.capacity = cap;
        e.mtp = head;
        e.settings = .{};
        e.drafter = null;
        e.cur = &seq;
        e.share_pages = false;
        e.announce = 0;
        e.dropped = .empty;
        e.snaps = .empty;
        try e.snaps.ensureTotalCapacity(gpa, 4);
        defer e.snaps.deinit(gpa);
        e.next_snap = 1;
        e.snap_pages = try glm.snapshots.pages.Pool.init(gpa, &d, 128 << 20, false);
        defer e.snap_pages.?.deinit();
        const sh = try ranks.shape(e);
        try std.testing.expectEqual(kv8, sh.scales);
        prefix_buf[0] = sh.prefix;
        window_buf[0] = sh.window;
        prefixes = prefix_buf[0..1];
        const mtp: u64 = if (head) at else 0;
        const id_a = try ranks.blank(e, at);
        defer glm.snapshots.drop(e, id_a);
        const id_b = try ranks.blank(e, at);
        defer glm.snapshots.drop(e, id_b);
        const words: img.Words = .{ .at = at, .mtp_len = mtp, .base = at / 4 * 4, .mtp_base = mtp / 4 * 4, .cur = 0b10, .world = 1 };
        try ranks.seal(e, id_a, words);
        try ranks.seal(e, id_b, words);
        const total = img.imageBytes(sh, at);
        const seed_a = try gpa.alloc(u8, @intCast(total));
        defer gpa.free(seed_a);
        for (seed_a, 0..) |*b, i| b.* = @intCast(1 + i % 251);
        const seed_b = try gpa.dupe(u8, seed_a);
        defer gpa.free(seed_b);
        var loose: std.ArrayList(img.Span) = .empty;
        defer loose.deinit(gpa);
        try img.unwritten(sh, prefixes, window_buf[0..1], at, mtp, &loose, gpa);
        try std.testing.expectEqual(@as(usize, sh.layers + @intFromBool(head) + 1), loose.items.len);
        for (loose.items) |sp| {
            @memset(seed_a[@intCast(sp.off)..][0..@intCast(sp.len)], 0xaa);
            @memset(seed_b[@intCast(sp.off)..][0..@intCast(sp.len)], 0x55);
        }
        try ranks.copy(e, id_a, img.Words.bytes, seed_a[img.Words.bytes..], false);
        try ranks.copy(e, id_b, img.Words.bytes, seed_b[img.Words.bytes..], false);
        var ka: Kept = .{ .id = id_a, .at = at };
        var kb: Kept = .{ .id = id_b, .at = at };
        const out_a = try gpa.alloc(u8, @intCast(total));
        defer gpa.free(out_a);
        const out_b = try gpa.alloc(u8, @intCast(total));
        defer gpa.free(out_b);
        const mid = total / 2 + 13;
        const ranges = [_]rows.image.Range{ .{ .off = 0, .len = mid }, .{ .off = mid, .len = total - mid } };
        try gather(e, @ptrCast(&ka), &ranges, out_a);
        try gather(e, @ptrCast(&kb), &ranges, out_b);
        try std.testing.expectEqualSlices(u8, out_a, out_b);
        for (loose.items) |sp| for (out_a[@intCast(sp.off)..][0..@intCast(sp.len)]) |b| try std.testing.expectEqual(@as(u8, 0), b);
        try std.testing.expectEqualSlices(u8, seed_a[img.Words.bytes .. img.Words.bytes + sh.window], out_a[img.Words.bytes .. img.Words.bytes + sh.window]);
        var dr: glm.dflash.Drafter = undefined;
        e.drafter = &dr;
        e.settings.dflash_snap_context = true;
        try std.testing.expectEqual(glm.snapshots.targetBytes(e, at), image.blank_bytes.?(e, at));
        try std.testing.expect(image.blank_bytes.?(e, at) < glm.snapshots.bytes(e, at));
    };
}

test "CUDA disk open: off-grid TF_GLM_REQUEST_STARTS state round-trips via rows store with cut digest intact" {
    const gpa = std.testing.allocator;
    const Host = struct {
        var held: [16]struct { ptr: u64 = 0, len: usize = 0 } = @splat(.{});
        fn bytes(p: u64, n: usize) []u8 {
            return @as([*]u8, @ptrFromInt(p))[0..n];
        }
        fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
            const m = std.heap.page_allocator.alloc(u8, n) catch return 2;
            for (&held) |*h| if (h.ptr == 0) {
                h.* = .{ .ptr = @intFromPtr(m.ptr), .len = n };
                out.* = h.ptr;
                return 0;
            };
            std.heap.page_allocator.free(m);
            return 2;
        }
        fn free(p: u64) callconv(.c) cuda.abi.Result {
            for (&held) |*h| if (h.ptr == p) {
                std.heap.page_allocator.free(bytes(h.ptr, h.len));
                h.* = .{};
                return 0;
            };
            return 1;
        }
        fn set(p: u64, v: u8, n: usize) callconv(.c) cuda.abi.Result {
            @memset(bytes(p, n), v);
            return 0;
        }
        fn dtod(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            @memcpy(bytes(dst, n), bytes(src, n));
            return 0;
        }
        fn dtoh(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], bytes(src, n));
            return 0;
        }
        fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
            @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn ctxDev(out: *cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn devAttr(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) cuda.abi.Result {
            out.* = 0;
            return 0;
        }
        fn driver() cuda.Driver {
            var d: cuda.Driver = undefined;
            d.api.cuMemAlloc_v2 = alloc;
            d.api.cuMemFree_v2 = free;
            d.api.cuMemsetD8_v2 = set;
            d.api.cuMemcpyDtoDAsync_v2 = dtod;
            d.api.cuMemcpyDtoH_v2 = dtoh;
            d.api.cuMemcpyHtoD_v2 = htod;
            d.api.cuStreamSynchronize = sync;
            d.api.cuCtxGetDevice = ctxDev;
            d.api.cuDeviceGetAttribute = devAttr;
            return d;
        }
    };
    const saved_prefixes = prefixes;
    const saved_link = ranks.link;
    defer {
        prefixes = saved_prefixes;
        ranks.link = saved_link;
    }
    ranks.link = null;
    var layers: [4]glm.weights.Layer = undefined;
    for (&layers, [_]bool{ false, true, false, true }) |*l, mla| l.mixer = if (mla) .{ .mla = undefined } else .{ .kda = undefined };
    var w: glm.weights.Weights = undefined;
    w.config = .{};
    w.share = try glm.shard.Share.of(&w.config, 0, 1);
    w.layers = &layers;
    var d = Host.driver();
    const cap: usize = 2048;
    const at: u32 = 1027;
    const Seq = @typeInfo(@FieldType(Engine, "cur")).pointer.child;
    var seq: Seq = .{ .st = try glm.state.State.initFormat(gpa, &d, &w, cap, true) };
    defer {
        seq.cuts.deinit(gpa);
        seq.st.deinit();
    }
    for (Host.bytes(seq.st.arena.buf.ptr, seq.st.arena.buf.len), 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    const cuts = [_]u32{ 300, at };
    try seq.cuts.appendSlice(gpa, &cuts);
    seq.st.pos = at;
    seq.st.mtp_len = 0;
    seq.st.pending = 0;
    const e = try gpa.create(Engine);
    defer gpa.destroy(e);
    e.gpa = gpa;
    e.d = &d;
    e.stream = .{ .d = &d, .handle = null };
    e.c = w.config;
    e.share = w.share;
    e.capacity = cap;
    e.mtp = false;
    e.settings = .{};
    e.drafter = null;
    e.slot = 0;
    e.cur = &seq;
    e.share_pages = false;
    e.announce = 0;
    e.dropped = .empty;
    e.prompt_profs = @splat(null);
    e.snaps = .empty;
    try e.snaps.ensureTotalCapacity(gpa, 8);
    defer e.snaps.deinit(gpa);
    e.next_snap = 1;
    e.snap_pages = try glm.snapshots.pages.Pool.init(gpa, &d, 128 << 20, false);
    defer e.snap_pages.?.deinit();
    const sh = try ranks.shape(e);
    prefix_buf[0] = sh.prefix;
    window_buf[0] = sh.window;
    prefixes = prefix_buf[0..1];
    const saved = try glm.native.snap_save(e, null, at);
    defer glm.native.snap_drop(e, saved);
    const orig: *Kept = @ptrCast(@alignCast(saved));
    const expected_below = glm.engine.prompt_cuts.below(&cuts, at);
    try std.testing.expect(expected_below != 0);
    try std.testing.expectEqual(expected_below, orig.below);
    try std.testing.expectEqual(expected_below, e.snaps.get(orig.id).?.below);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", gpa);
    defer gpa.free(root);
    const vt: api.prompt_cache.Snapshots.VTable = .{ .bytes = glm.native.snap_bytes, .save = glm.native.snap_save, .restore = glm.native.snap_restore, .drop = glm.native.snap_drop, .rows = &image };
    const r = try rows.Rows.open(gpa, .{ .ptr = e, .vtable = &vt }, .{ .root = root, .identity = 99, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = 1, .planned = true, .grid = 2048, .sync_writes = true });
    defer r.deinit();
    var prompt: [1600]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(100 + i);
    var entry: api.prompt_cache.Entry = .{ .tokens = prompt[0 .. at + 1], .at = at, .saved = saved, .bytes = 1, .born = 1600, .used = 1, .last = &prompt };
    rows.write.queued(r, &entry, &.{ 300, at, 1500 });
    while (rows.write.pending(r)) _ = rows.write.step(r);
    try std.testing.expectEqual(@as(usize, 1), r.states.items.len);
    try std.testing.expect(r.best(&prompt, &.{ 700, at, 1500 }, &.{}, 0) == null);
    try std.testing.expect(r.best(&prompt, &.{}, &.{}, 0) == null);
    const idx = r.best(&prompt, &.{ 300, at, 1500 }, &.{}, 0) orelse return error.DiskStateMissing;
    const restored_saved = try rows.read.read(r, idx);
    defer glm.native.snap_drop(e, restored_saved);
    const restored: *Kept = @ptrCast(@alignCast(restored_saved));
    try std.testing.expectEqual(at, restored.at);
    try std.testing.expectEqual(expected_below, restored.below);
    try std.testing.expectEqual(expected_below, e.snaps.get(restored.id).?.below);
    try std.testing.expect(glm.engine.prompt_cuts.resumes(prompt.len, &.{ 300, at, 1500 }, restored.at, restored.below));
    try std.testing.expect(!glm.engine.prompt_cuts.resumes(prompt.len, &.{ 700, at, 1500 }, restored.at, restored.below));
    const total = img.imageBytes(sh, at);
    const orig_img = try gpa.alloc(u8, @intCast(total));
    defer gpa.free(orig_img);
    const rest_img = try gpa.alloc(u8, @intCast(total));
    defer gpa.free(rest_img);
    try gather(e, saved, &.{.{ .off = 0, .len = total }}, orig_img);
    try gather(e, restored_saved, &.{.{ .off = 0, .len = total }}, rest_img);
    try std.testing.expectEqualSlices(u8, orig_img, rest_img);
}

test {
    _ = @import("cuda_glm_disk_test.zig");
    _ = @import("cuda_glm_disk_marks_test.zig");
    _ = @import("cuda_glm_disk_live_half_test.zig");
    std.testing.refAllDecls(@This());
}
