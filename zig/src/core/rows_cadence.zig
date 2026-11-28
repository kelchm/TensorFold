//! Opt-in imprint write cadence (TF_LEARN_MIN_TOKENS, TF_LEARN_MIN_NEW_TOKENS, TF_LEARN_MIN_TURNS) and tip flush.
const std = @import("std");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const chain = @import("rows_chain.zig");
const store = @import("rows_store.zig");
const write = @import("rows_write.zig");
const Rows = store.Rows;
const Allocator = std.mem.Allocator;

/// A RAM-resident entry coalesced from immediate disk write, retained until superseded, evicted, or flushed on stop.
pub const Deferred = struct {
    entry: *pc.Entry,
    starts: []u32,
    turns: u32,
    req_hash: u64 = 0, // immutable request fingerprint at admit (survives entry.last mutation on resume)
    admit_used: u64 = 0, // entry.used at admit; a later resume mutates entry.used
    has_req: bool = false,
    covered: bool = false,
};

const SavedReq = struct { name: chain.Name, req_hash: u64 };
const Persisted = struct { at: u32, name: chain.Name };

pub const Cadence = struct {
    min_tokens: u32 = 0,
    min_new_tokens: u32 = 0,
    min_turns: u32 = 0,
    deferred: std.ArrayList(Deferred) = .empty,
    saved_reqs: [256]SavedReq = undefined,
    saved_next: usize = 0,
    saved_len: usize = 0,

    /// Read process env when Options omits a threshold; malformed text fails fast with InvalidEnvironment.
    pub fn resolve(min_tokens: ?u32, min_new_tokens: ?u32, min_turns: ?u32) platform.environment.Error!Cadence {
        return .{
            .min_tokens = min_tokens orelse try platform.environment.read(u32, "TF_LEARN_MIN_TOKENS", 0),
            .min_new_tokens = min_new_tokens orelse try platform.environment.read(u32, "TF_LEARN_MIN_NEW_TOKENS", 0),
            .min_turns = min_turns orelse try platform.environment.read(u32, "TF_LEARN_MIN_TURNS", 0),
        };
    }

    pub fn enabled(c: *const Cadence) bool {
        return c.min_tokens > 0 or c.min_new_tokens > 0 or c.min_turns > 0;
    }

    pub fn belowFloor(c: *const Cadence, at: u32) bool {
        return c.min_tokens > 0 and at < c.min_tokens;
    }

    pub fn clear(c: *Cadence, gpa: Allocator) void {
        for (c.deferred.items) |d| gpa.free(d.starts);
        c.deferred.clearRetainingCapacity();
        c.saved_next = 0;
        c.saved_len = 0;
    }

    fn noteSavedHash(c: *Cadence, name: chain.Name, req_hash: u64) void {
        for (c.saved_reqs[0..c.saved_len]) |*s| if (std.mem.eql(u8, &s.name, &name)) {
            s.req_hash = req_hash;
            return;
        };
        c.saved_reqs[c.saved_next] = .{ .name = name, .req_hash = req_hash };
        c.saved_next = (c.saved_next + 1) % c.saved_reqs.len;
        if (c.saved_len < c.saved_reqs.len) c.saved_len += 1;
    }

    fn noteSaved(c: *Cadence, name: chain.Name, e: *const pc.Entry, req_hash: u64) void {
        if (e.last.len == 0) return;
        c.noteSavedHash(name, req_hash);
    }

    fn savedByRequest(c: *const Cadence, name: chain.Name, req_hash: u64) bool {
        for (c.saved_reqs[0..c.saved_len]) |s| {
            if (s.req_hash == req_hash and std.mem.eql(u8, &s.name, &name)) return true;
        }
        return false;
    }

    pub fn deinit(c: *Cadence, gpa: Allocator) void {
        c.clear(gpa);
        c.deferred.deinit(gpa);
    }

    /// Remove an evicted or freed RAM entry without gathering or bumping failure counters.
    pub fn dropped(c: *Cadence, gpa: Allocator, e: *pc.Entry) void {
        var i: usize = 0;
        while (i < c.deferred.items.len) {
            if (c.deferred.items[i].entry == e) {
                gpa.free(c.deferred.items[i].starts);
                _ = c.deferred.orderedRemove(i);
            } else i += 1;
        }
    }

    /// Promote a single deferred entry into `r.queue` (used only by spill-enabled families on RAM eviction).
    pub fn promote(c: *Cadence, r: *Rows, e: *pc.Entry) void {
        for (c.deferred.items, 0..) |d, i| if (d.entry == e) {
            _ = c.deferred.orderedRemove(i);
            r.queue.append(r.gpa, .{ .entry = d.entry, .starts = d.starts }) catch |err| {
                r.gpa.free(d.starts);
                r.counts.skipped += 1;
                pc.note("imprint: saving {d} tokens skipped ({s})", .{ d.entry.at, @errorName(err) });
                return;
            };
            if (d.has_req and d.admit_used == d.entry.used) {
                const name = chain.stateImages(r.keying, d.entry.tokens, d.entry.decode_spans, d.starts, d.entry.images, d.entry.image_frame, d.entry.at);
                c.noteSavedHash(name, d.req_hash);
            }
            return;
        };
    }

    /// Decide whether `e` queues to disk now (true) or coalesces into `deferred` (false, owning `own_starts`).
    pub fn admit(c: *Cadence, r: *Rows, e: *pc.Entry, own_starts: []u32, req_starts: []const u32) bool {
        if (!c.enabled()) return true;
        if (c.belowFloor(e.at)) {
            r.gpa.free(own_starts);
            return false; // below floor: RAM-only, omitted from deferred, drain, and spill
        }
        if (c.min_new_tokens == 0 and c.min_turns == 0) return true;
        const name = chain.stateImages(r.keying, e.tokens, e.decode_spans, own_starts, e.images, e.image_frame, e.at);
        if (alreadyPersistedOrQueued(r, name)) {
            r.gpa.free(own_starts);
            return false;
        }
        const has_req = e.last.len > 0;
        const req_hash = if (has_req) requestHash(e) else 0;
        const best = bestPersistedPrefix(c, r, e, req_starts, has_req, req_hash) orelse {
            c.dropped(r.gpa, e);
            c.noteSaved(name, e, req_hash);
            return true; // cold seed: always persist immediately
        };
        const delta = e.at - best.at;
        var prev_turns: u32 = 0;
        var best_def_at: u32 = best.at;
        var same_req = has_req and c.savedByRequest(best.name, req_hash);
        for (c.deferred.items) |d| {
            if (d.entry == e) {
                r.gpa.free(own_starts);
                return false;
            }
            if (d.entry.at > best_def_at and matchesPrefix(r, e, req_starts, d.entry.at, d.entry.tokens, d.entry.decode_spans, d.starts, d.entry.images, d.entry.image_frame)) {
                best_def_at = d.entry.at;
                prev_turns = d.turns;
                same_req = sameRequest(d, has_req, req_hash);
            }
        }
        const turns = if (same_req) prev_turns else prev_turns +| 1;
        const due = (c.min_new_tokens > 0 and delta >= c.min_new_tokens) or
            (c.min_turns > 0 and turns >= c.min_turns);
        if (due) {
            // Keep strict-prefix deferred entries in RAM so sibling branches retain their turn counts.
            c.dropped(r.gpa, e);
            c.noteSaved(name, e, req_hash);
            return true;
        }
        c.deferred.append(r.gpa, .{
            .entry = e,
            .starts = own_starts,
            .turns = turns,
            .req_hash = req_hash,
            .admit_used = e.used,
            .has_req = has_req,
        }) catch {
            c.noteSaved(name, e, req_hash);
            return true;
        };
        return false;
    }

    /// On clean shutdown, queue only the longest unpersisted RAM tip per chain so planned restarts lose zero turns.
    pub fn flushToQueue(c: *Cadence, r: *Rows) void {
        if (c.deferred.items.len == 0) return;
        const items = c.deferred.items;
        // Pass 1: classify coverage while every deferred entry's `starts` slice stays live.
        for (items, 0..) |*d, i| {
            const name = chain.stateImages(r.keying, d.entry.tokens, d.entry.decode_spans, d.starts, d.entry.images, d.entry.image_frame, d.entry.at);
            d.covered = alreadyPersistedOrQueued(r, name) or coveredByPersisted(r, d.*);
            if (d.covered) continue;
            for (items, 0..) |other, j| {
                if (i == j or other.entry.at < d.entry.at) continue;
                if (other.entry.at == d.entry.at and j < i) continue;
                if (supersedes(r, d.*, other.entry.at, other.entry.tokens, other.entry.decode_spans, other.starts, other.entry.images, other.entry.image_frame)) {
                    d.covered = true;
                    break;
                }
            }
        }
        // Pass 2: free covered prefixes and queue uncovered chain tips.
        for (items) |d| {
            if (d.covered) {
                r.gpa.free(d.starts);
            } else {
                r.queue.append(r.gpa, .{ .entry = d.entry, .starts = d.starts }) catch |err| {
                    r.gpa.free(d.starts);
                    r.counts.skipped += 1;
                    pc.note("imprint: saving {d} tokens skipped ({s})", .{ d.entry.at, @errorName(err) });
                };
            }
        }
        c.deferred.clearRetainingCapacity();
    }
};

fn requestHash(e: *const pc.Entry) u64 {
    var h = std.hash.Wyhash.init(0x7265_715f_6861_7368);
    const meta = [4]u64{ @intFromBool(e.salt != null), e.salt orelse 0, e.born, e.image_frame };
    h.update(std.mem.sliceAsBytes(&meta));
    h.update(std.mem.sliceAsBytes(e.last));
    return h.final();
}

fn sameRequest(d: Deferred, has_req: bool, req_hash: u64) bool {
    return d.has_req and has_req and d.admit_used == d.entry.used and d.req_hash == req_hash;
}

fn alreadyPersistedOrQueued(r: *const Rows, name: chain.Name) bool {
    if (r.find(name) != null) return true;
    for (r.queue.items) |q| {
        const qn = chain.stateImages(r.keying, q.entry.tokens, q.entry.decode_spans, q.starts, q.entry.images, q.entry.image_frame, q.entry.at);
        if (std.mem.eql(u8, &qn, &name)) return true;
    }
    if (r.job) |j| if (std.mem.eql(u8, &j.name, &name)) return true;
    if (r.worker) |w| {
        var jobs: [write.io.max_jobs]?*const write.io.Job = @splat(null);
        w.active(&jobs);
        for (jobs) |maybe| if (maybe) |j| if (std.mem.eql(u8, &j.name, &name)) return true;
    }
    return false;
}

/// Longest durable or already-staged matching ancestor (ignores cancellable un-staged queue and abortable sync jobs).
fn bestPersistedPrefix(c: *const Cadence, r: *const Rows, e: *const pc.Entry, req_starts: []const u32, has_req: bool, req_hash: u64) ?Persisted {
    var best: ?Persisted = null;
    var best_same = false;
    for (r.states.items) |s| {
        if (best != null and s.at < best.?.at) continue;
        if (best != null and s.at == best.?.at and (best_same or !has_req or !c.savedByRequest(s.name, req_hash))) continue;
        if (matchesPrefix(r, e, req_starts, s.at, s.tokens, s.spans, s.starts, s.images, s.image_frame)) {
            best = .{ .at = s.at, .name = s.name };
            best_same = has_req and c.savedByRequest(s.name, req_hash);
        }
    }
    if (r.worker) |w| {
        var jobs: [write.io.max_jobs]?*const write.io.Job = @splat(null);
        w.active(&jobs);
        for (jobs) |maybe| if (maybe) |j| {
            if (best != null and j.at < best.?.at) continue;
            if (best != null and j.at == best.?.at and (best_same or !has_req or !c.savedByRequest(j.name, req_hash))) continue;
            if (matchesPrefix(r, e, req_starts, j.at, j.tokens, j.spans, j.starts, j.images, j.image_frame)) {
                best = .{ .at = j.at, .name = j.name };
                best_same = has_req and c.savedByRequest(j.name, req_hash);
            }
        };
    }
    return best;
}

fn coveredByPersisted(r: *const Rows, d: Deferred) bool {
    for (r.states.items) |s| {
        if (s.at >= d.entry.at and supersedes(r, d, s.at, s.tokens, s.spans, s.starts, s.images, s.image_frame)) return true;
    }
    for (r.queue.items) |q| {
        if (q.entry.at >= d.entry.at and supersedes(r, d, q.entry.at, q.entry.tokens, q.entry.decode_spans, q.starts, q.entry.images, q.entry.image_frame)) return true;
    }
    if (r.job) |j| {
        if (j.entry.at >= d.entry.at and supersedes(r, d, j.entry.at, j.entry.tokens, j.entry.decode_spans, j.starts, j.entry.images, j.entry.image_frame)) return true;
    }
    if (r.worker) |w| {
        var jobs: [write.io.max_jobs]?*const write.io.Job = @splat(null);
        w.active(&jobs);
        for (jobs) |maybe| if (maybe) |j| {
            if (j.at >= d.entry.at and supersedes(r, d, j.at, j.tokens, j.spans, j.starts, j.images, j.image_frame)) return true;
        };
    }
    return false;
}

fn matchesPrefix(r: *const Rows, e: *const pc.Entry, req_starts: []const u32, s_at: u32, s_tokens: []const u32, s_spans: []const modes.Span, s_starts: []const u32, s_images: []const store.images.Identity, s_frame: u32) bool {
    if (s_at == 0 or s_at >= e.at) return false;
    if (s_tokens.len > e.tokens.len or !std.mem.eql(u32, e.tokens[0..s_tokens.len], s_tokens)) return false;
    if (!modes.equal(s_spans, e.decode_spans, s_at)) return false;
    if (s_frame != e.image_frame or !sameImagesPrefix(s_images, e.images, @intCast(s_tokens.len))) return false;
    if (r.mark_starts) return chain.marksMatch(req_starts, s_at, r.grid);
    if (!r.keying.planned) return true;
    if (req_starts.len == 0 and r.grid > 0) return s_at % r.grid == 0 and chain.onGrid(s_starts, s_at, r.grid);
    return chain.sameBelow(req_starts, s_starts, s_at);
}

fn supersedes(r: *const Rows, d: Deferred, o_at: u32, o_tokens: []const u32, o_spans: []const modes.Span, o_starts: []const u32, o_images: []const store.images.Identity, o_frame: u32) bool {
    if (o_at < d.entry.at) return false;
    if (d.entry.tokens.len > o_tokens.len or !std.mem.eql(u32, o_tokens[0..d.entry.tokens.len], d.entry.tokens)) return false;
    if (!modes.equal(d.entry.decode_spans, o_spans, d.entry.at)) return false;
    if (d.entry.image_frame != o_frame or !sameImagesPrefix(d.entry.images, o_images, @intCast(d.entry.tokens.len))) return false;
    if (!r.keying.planned or r.mark_starts) return true;
    if (o_at == d.entry.at) return std.mem.eql(u32, o_starts, d.starts);
    return chain.sameBelow(o_starts, d.starts, d.entry.at);
}

fn sameImagesPrefix(prefix: []const store.images.Identity, full: []const store.images.Identity, limit: u32) bool {
    var n: usize = 0;
    for (full) |img| if (img.at < limit) {
        if (n == prefix.len or !std.meta.eql(prefix[n], img)) return false;
        n += 1;
    };
    return n == prefix.len;
}
