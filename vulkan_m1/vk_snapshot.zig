const std = @import("std");
const vk_prefix_plan = @import("vk_prefix_plan.zig");

// Host-side checkpoint of recurrent bytes plus the token prefix that produced them.
pub const Snapshot = struct {
    ids: []u32,
    pos: u32,
    cur_bank: u32,
    mtp_pos: u32,
    ple_tail_toks: [2]u32,
    gdn: []u8,
    kv: []u8,
    ple_tail: []u8,
    mtp: []u8,
    pinned: bool = false,

    pub fn bytes(s: *const Snapshot) usize {
        return s.ids.len * @sizeOf(u32) + s.gdn.len + s.kv.len + s.ple_tail.len + s.mtp.len;
    }

    pub fn deinit(s: *Snapshot, a: std.mem.Allocator) void {
        a.free(s.ids);
        a.free(s.gdn);
        a.free(s.kv);
        a.free(s.ple_tail);
        a.free(s.mtp);
        s.* = undefined;
    }
};

pub const max_slots: usize = 32;

pub const Ring = struct {
    a: std.mem.Allocator,
    slots: std.ArrayList(Snapshot) = .empty,
    budget: usize,
    used: usize = 0,

    pub fn init(a: std.mem.Allocator, budget: usize) Ring {
        return .{ .a = a, .budget = budget };
    }

    pub fn deinit(r: *Ring) void {
        for (r.slots.items) |*s| s.deinit(r.a);
        r.slots.deinit(r.a);
        r.* = undefined;
    }

    pub fn views(r: *const Ring, buf: []vk_prefix_plan.CheckpointView) []vk_prefix_plan.CheckpointView {
        const n = @min(buf.len, r.slots.items.len);
        for (r.slots.items[0..n], 0..) |s, i| buf[i] = .{ .ids = s.ids, .pinned = s.pinned };
        return buf[0..n];
    }

    // Takes ownership of `snap`. Success stores it. Failure frees it. Callers must not deinit after put.
    pub fn put(r: *Ring, snap: Snapshot) !void {
        var owned = snap;
        errdefer owned.deinit(r.a);
        if (r.slots.items.len >= max_slots) try r.evictOneUnpinned();
        try r.evictFor(owned.bytes(), owned.pinned);
        try r.slots.append(r.a, owned);
        r.used += owned.bytes();
    }

    // Drops unpinned slots in place so OOM cannot discard a pinned prefix or leak `used`.
    pub fn clear(r: *Ring) void {
        var w: usize = 0;
        var kept_used: usize = 0;
        for (r.slots.items) |s| {
            if (s.pinned) {
                r.slots.items[w] = s;
                kept_used += s.bytes();
                w += 1;
            } else {
                var tmp = s;
                tmp.deinit(r.a);
            }
        }
        r.slots.items.len = w;
        r.used = kept_used;
    }

    fn evictOneUnpinned(r: *Ring) !void {
        for (r.slots.items, 0..) |s, i| {
            if (!s.pinned) {
                r.used -= s.bytes();
                var gone = r.slots.orderedRemove(i);
                gone.deinit(r.a);
                return;
            }
        }
        return error.SnapshotBudget;
    }

    fn evictFor(r: *Ring, need: usize, pin_new: bool) !void {
        _ = pin_new;
        while (r.slots.items.len > 0 and (r.used + need > r.budget or r.slots.items.len >= max_slots)) {
            var victim: ?usize = null;
            for (r.slots.items, 0..) |s, i| {
                if (!s.pinned) {
                    victim = i;
                    break;
                }
            }
            const i = victim orelse break;
            r.used -= r.slots.items[i].bytes();
            var gone = r.slots.orderedRemove(i);
            gone.deinit(r.a);
        }
        if (r.slots.items.len >= max_slots) return error.SnapshotBudget;
        if (r.used + need > r.budget and r.slots.items.len > 0) return error.SnapshotBudget;
    }
};

// Host-testable bound used by checkpoint capture before indexing stepped_ids.
pub fn steppedCopyLen(stepped_len: u32, stepped_cap: usize) !usize {
    if (stepped_len > stepped_cap) return error.SteppedLenOverflow;
    return stepped_len;
}

pub fn copyBytes(dst: []u8, src: []const u8) void {
    const n = @min(dst.len, src.len);
    @memcpy(dst[0..n], src[0..n]);
}

// Mock recurrent engine: GDN is a rolling hash that cannot be truncated, only restored.
pub const MockEngine = struct {
    a: std.mem.Allocator,
    ids: std.ArrayList(u32) = .empty,
    gdn: u64 = 0x9e3779b97f4a7c15,
    kv: std.ArrayList(u32) = .empty,
    pos: u32 = 0,

    pub fn deinit(m: *MockEngine) void {
        m.ids.deinit(m.a);
        m.kv.deinit(m.a);
    }

    pub fn reset(m: *MockEngine) void {
        m.ids.clearRetainingCapacity();
        m.kv.clearRetainingCapacity();
        m.gdn = 0x9e3779b97f4a7c15;
        m.pos = 0;
    }

    pub fn feed(m: *MockEngine, tok: u32) !void {
        try m.ids.append(m.a, tok);
        try m.kv.append(m.a, tok);
        m.gdn = m.gdn *% 0x100000001b3 ^ tok;
        m.pos += 1;
    }

    pub fn feedSlice(m: *MockEngine, toks: []const u32) !void {
        for (toks) |t| try m.feed(t);
    }

    pub fn capture(m: *MockEngine, pinned: bool) !Snapshot {
        const ids = try m.a.dupe(u32, m.ids.items);
        errdefer m.a.free(ids);
        const gdn = try m.a.alloc(u8, 8);
        errdefer m.a.free(gdn);
        std.mem.writeInt(u64, gdn[0..8], m.gdn, .little);
        const kv = try m.a.alloc(u8, m.kv.items.len * 4);
        errdefer m.a.free(kv);
        for (m.kv.items, 0..) |t, i| std.mem.writeInt(u32, kv[i * 4 ..][0..4], t, .little);
        return .{
            .ids = ids,
            .pos = m.pos,
            .cur_bank = 0,
            .mtp_pos = 0,
            .ple_tail_toks = .{ 0, 0 },
            .gdn = gdn,
            .kv = kv,
            .ple_tail = try m.a.alloc(u8, 0),
            .mtp = try m.a.alloc(u8, 0),
            .pinned = pinned,
        };
    }

    pub fn restore(m: *MockEngine, s: *const Snapshot) !void {
        m.reset();
        try m.ids.appendSlice(m.a, s.ids);
        try m.kv.ensureTotalCapacity(m.a, s.ids.len);
        for (s.ids) |t| try m.kv.append(m.a, t);
        m.gdn = std.mem.readInt(u64, s.gdn[0..8], .little);
        m.pos = s.pos;
    }
};

test "restore rewinds GDN so a suffix replay matches a fresh run" {
    const a = std.testing.allocator;
    var live = MockEngine{ .a = a };
    defer live.deinit();
    try live.feedSlice(&.{ 1, 2, 3, 4 });
    var snap = try live.capture(false);
    defer snap.deinit(a);
    try live.feedSlice(&.{ 5, 6 });
    try live.restore(&snap);
    try live.feedSlice(&.{ 7, 8 });

    var fresh = MockEngine{ .a = a };
    defer fresh.deinit();
    try fresh.feedSlice(&.{ 1, 2, 3, 4, 7, 8 });
    try std.testing.expectEqual(fresh.gdn, live.gdn);
    try std.testing.expectEqualSlices(u32, fresh.ids.items, live.ids.items);
}

test "ring evicts unpinned snapshots and keeps a pinned prefix" {
    const a = std.testing.allocator;
    var ring = Ring.init(a, 64);
    defer ring.deinit();
    var m = MockEngine{ .a = a };
    defer m.deinit();
    try m.feedSlice(&.{1});
    try ring.put(try m.capture(true));
    try m.feed(2);
    try ring.put(try m.capture(false));
    try m.feed(3);
    const pinned_bytes = ring.slots.items[0].bytes();
    var newest = try m.capture(false);
    ring.budget = pinned_bytes + newest.bytes();
    try ring.put(newest);
    try std.testing.expectEqual(@as(usize, 2), ring.slots.items.len);
    try std.testing.expect(ring.slots.items[0].pinned);
    try std.testing.expect(!ring.slots.items[1].pinned);
}

test "put consumes the snapshot on SnapshotBudget failure" {
    const a = std.testing.allocator;
    var ring = Ring.init(a, 1);
    defer ring.deinit();
    var m = MockEngine{ .a = a };
    defer m.deinit();
    try m.feedSlice(&.{1});
    try ring.put(try m.capture(true));
    try m.feed(2);
    const snap = try m.capture(false);
    try std.testing.expectError(error.SnapshotBudget, ring.put(snap));
    try std.testing.expectEqual(@as(usize, 1), ring.slots.items.len);
    try std.testing.expect(ring.slots.items[0].pinned);
}

test "put consumes the snapshot on OOM" {
    const a = std.testing.allocator;
    var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var ring = Ring.init(failing.allocator(), 1 << 20);
    defer ring.deinit();
    var m = MockEngine{ .a = a };
    defer m.deinit();
    try m.feed(1);
    const snap = try m.capture(false);
    try std.testing.expectError(error.OutOfMemory, ring.put(snap));
    try std.testing.expectEqual(@as(usize, 0), ring.slots.items.len);
}

test "clear keeps pinned snapshots without allocating" {
    const a = std.testing.allocator;
    var ring = Ring.init(a, 1 << 20);
    defer ring.deinit();
    var m = MockEngine{ .a = a };
    defer m.deinit();
    try m.feed(1);
    try ring.put(try m.capture(true));
    try m.feed(2);
    try ring.put(try m.capture(false));
    ring.clear();
    try std.testing.expectEqual(@as(usize, 1), ring.slots.items.len);
    try std.testing.expect(ring.slots.items[0].pinned);
    try std.testing.expectEqual(ring.slots.items[0].bytes(), ring.used);
}

test "ring refuses a 33rd pinned snapshot" {
    const a = std.testing.allocator;
    var ring = Ring.init(a, 1 << 20);
    defer ring.deinit();
    var m = MockEngine{ .a = a };
    defer m.deinit();
    var i: u32 = 0;
    while (i < max_slots) : (i += 1) {
        try m.feed(i + 1);
        try ring.put(try m.capture(true));
    }
    try m.feed(99);
    try std.testing.expectError(error.SnapshotBudget, ring.put(try m.capture(true)));
    try std.testing.expectEqual(max_slots, ring.slots.items.len);
}

test "steppedCopyLen rejects a length past the stepped_ids capacity" {
    try std.testing.expectEqual(@as(usize, 8), try steppedCopyLen(8, 4096));
    try std.testing.expectError(error.SteppedLenOverflow, steppedCopyLen(4097, 4096));
}
