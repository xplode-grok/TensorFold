const std = @import("std");
const prefix = @import("vk_prefix_match.zig");

// How the next prompt meets the live stream and the checkpoint ring.
pub const Action = enum {
    reuse_live,
    restore,
    rebuild,

    pub fn name(a: Action) []const u8 {
        return switch (a) {
            .reuse_live => "live",
            .restore => "snapshot",
            .rebuild => "none",
        };
    }
};

pub const Plan = struct {
    action: Action,
    resume_pos: usize,
    checkpoint_index: ?usize = null,
    lcp: usize = 0,
};

pub const CheckpointView = struct {
    ids: []const u32,
    pinned: bool = false,
};

// Live reuse when the new ids strictly extend the live stream. Otherwise restore the
// longest checkpoint whose ids are a prefix of the new prompt and of length <= LCP.
pub fn plan(live: []const u32, new_ids: []const u32, checkpoints: []const CheckpointView, disable: bool) Plan {
    const lcp = prefix.commonPrefix(live, new_ids);
    if (disable or new_ids.len == 0) return .{ .action = .rebuild, .resume_pos = 0, .lcp = lcp };
    if (live.len > 0 and new_ids.len > live.len and lcp == live.len) {
        return .{ .action = .reuse_live, .resume_pos = live.len, .lcp = lcp };
    }
    var best: ?usize = null;
    var best_pos: usize = 0;
    for (checkpoints, 0..) |ck, i| {
        if (ck.ids.len == 0 or ck.ids.len > new_ids.len or ck.ids.len > lcp) continue;
        if (!std.mem.eql(u32, ck.ids, new_ids[0..ck.ids.len])) continue;
        if (best == null or ck.ids.len > best_pos or (ck.ids.len == best_pos and ck.pinned)) {
            best = i;
            best_pos = ck.ids.len;
        }
    }
    if (best) |i| {
        if (best_pos == live.len and new_ids.len > live.len and lcp == live.len) {
            return .{ .action = .reuse_live, .resume_pos = live.len, .lcp = lcp };
        }
        return .{ .action = .restore, .resume_pos = best_pos, .checkpoint_index = i, .lcp = lcp };
    }
    return .{ .action = .rebuild, .resume_pos = 0, .lcp = lcp };
}

// Session splice: keep sampled ids and append only the newly rendered suffix.
pub fn splice(a: std.mem.Allocator, stream: []const u32, suffix: []const u32) ![]u32 {
    const out = try a.alloc(u32, stream.len + suffix.len);
    @memcpy(out[0..stream.len], stream);
    @memcpy(out[stream.len..], suffix);
    return out;
}

pub fn isPrefix(prefix_ids: []const u32, ids: []const u32) bool {
    return prefix_ids.len <= ids.len and std.mem.eql(u32, prefix_ids, ids[0..prefix_ids.len]);
}

test "live extension reuses the cached prefix" {
    const live = [_]u32{ 1, 2, 3 };
    const next = [_]u32{ 1, 2, 3, 4, 5 };
    const p = plan(&live, &next, &.{}, false);
    try std.testing.expectEqual(Action.reuse_live, p.action);
    try std.testing.expectEqual(@as(usize, 3), p.resume_pos);
}

test "mismatch restores the longest matching checkpoint" {
    const live = [_]u32{ 1, 2, 3, 9, 9 };
    const next = [_]u32{ 1, 2, 3, 4, 5 };
    const ck0 = [_]u32{ 1, 2 };
    const ck1 = [_]u32{ 1, 2, 3 };
    const views = [_]CheckpointView{ .{ .ids = &ck0 }, .{ .ids = &ck1 } };
    const p = plan(&live, &next, &views, false);
    try std.testing.expectEqual(Action.restore, p.action);
    try std.testing.expectEqual(@as(usize, 3), p.resume_pos);
    try std.testing.expectEqual(@as(?usize, 1), p.checkpoint_index);
}

test "no checkpoint rebuilds from zero" {
    const live = [_]u32{ 1, 2, 3 };
    const next = [_]u32{ 8, 9 };
    const p = plan(&live, &next, &.{}, false);
    try std.testing.expectEqual(Action.rebuild, p.action);
    try std.testing.expectEqual(@as(usize, 0), p.resume_pos);
}

test "disabled reuse always rebuilds" {
    const live = [_]u32{ 1, 2 };
    const next = [_]u32{ 1, 2, 3 };
    const p = plan(&live, &next, &.{}, true);
    try std.testing.expectEqual(Action.rebuild, p.action);
}

test "splice appends the suffix to the kept stream" {
    const a = std.testing.allocator;
    const out = try splice(a, &.{ 1, 2 }, &.{ 3, 4 });
    defer a.free(out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, out);
}
