const std = @import("std");
const plan = @import("vk_prefix_plan.zig");
const snap = @import("vk_snapshot.zig");

// Host model of the five P0 miss classes and the P1 recovery that keeps a prefix.
pub const Outcome = struct {
    action: plan.Action,
    reused: usize,
    prefilled: usize,
    gdn_match: bool,
};

fn replay(a: std.mem.Allocator, target: []const u32, live: *snap.MockEngine, ring: *snap.Ring) !Outcome {
    var views_buf: [16]plan.CheckpointView = undefined;
    const views = ring.views(&views_buf);
    const p = plan.plan(live.ids.items, target, views, false);
    switch (p.action) {
        .reuse_live => try live.feedSlice(target[p.resume_pos..]),
        .restore => {
            const ck = ring.slots.items[p.checkpoint_index.?];
            try live.restore(&ck);
            try live.feedSlice(target[p.resume_pos..]);
        },
        .rebuild => {
            live.reset();
            try live.feedSlice(target);
        },
    }
    var fresh = snap.MockEngine{ .a = a };
    defer fresh.deinit();
    try fresh.feedSlice(target);
    return .{
        .action = p.action,
        .reused = p.resume_pos,
        .prefilled = target.len - p.resume_pos,
        .gdn_match = fresh.gdn == live.gdn and std.mem.eql(u32, fresh.ids.items, live.ids.items),
    };
}

fn checkpointLive(live: *snap.MockEngine, ring: *snap.Ring, pinned: bool) !void {
    try ring.put(try live.capture(pinned));
}

test "whitespace_lead keeps sampled ids so the next turn extends the live prefix" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const prompt = [_]u32{ 10, 11, 12 };
    const sampled = [_]u32{ 99, 20, 21 }; // 99 is the leading-space token the template later trims
    try live.feedSlice(&prompt);
    try checkpointLive(&live, &ring, false);
    try live.feedSlice(sampled[0 .. sampled.len - 1]);
    const stream = try plan.splice(a, &prompt, &sampled);
    defer a.free(stream);
    const next = try plan.splice(a, stream, &.{ 30, 31 });
    defer a.free(next);
    try live.feed(sampled[sampled.len - 1]);
    const out = try replay(a, next, &live, &ring);
    try std.testing.expectEqual(plan.Action.reuse_live, out.action);
    try std.testing.expect(out.gdn_match);
    try std.testing.expect(out.reused >= stream.len);
}

test "dropped think id stays in the session stream" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const prompt = [_]u32{ 10, 11 };
    const sampled = [_]u32{ 77, 20 }; // 77 is <think>, skipped by decode
    try live.feedSlice(&prompt);
    try live.feedSlice(sampled[0 .. sampled.len - 1]);
    const stream = try plan.splice(a, &prompt, &sampled);
    defer a.free(stream);
    const next = try plan.splice(a, stream, &.{40});
    defer a.free(next);
    try live.feed(sampled[sampled.len - 1]);
    const out = try replay(a, next, &live, &ring);
    try std.testing.expectEqual(plan.Action.reuse_live, out.action);
    try std.testing.expect(out.gdn_match);
}

test "noncanonical split keeps the original token ids" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    const sampled = [_]u32{ 50, 51, 52 }; // per-character ids, not the merged code token
    try live.feedSlice(&prompt);
    try live.feedSlice(sampled[0 .. sampled.len - 1]);
    const stream = try plan.splice(a, &prompt, &sampled);
    defer a.free(stream);
    const next = try plan.splice(a, stream, &.{60});
    defer a.free(next);
    try live.feed(sampled[sampled.len - 1]);
    const out = try replay(a, next, &live, &ring);
    try std.testing.expectEqual(plan.Action.reuse_live, out.action);
    try std.testing.expect(out.gdn_match);
}

test "tool_reorder restores the assistant checkpoint and prefills the canonical tail" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const after_assistant = [_]u32{ 1, 2, 3, 4 };
    try live.feedSlice(&after_assistant);
    try checkpointLive(&live, &ring, false);
    const cached = [_]u32{ 1, 2, 3, 4, 22 }; // tool c2 fed first
    try live.feed(22);
    const canonical = [_]u32{ 1, 2, 3, 4, 21, 22, 30 }; // template emits c1 then c2
    const out = try replay(a, &canonical, &live, &ring);
    try std.testing.expectEqual(plan.Action.restore, out.action);
    try std.testing.expectEqual(@as(usize, 4), out.reused);
    try std.testing.expect(out.prefilled < canonical.len);
    try std.testing.expect(out.gdn_match);
    _ = cached;
}

test "trim_budget restores the pinned system prefix instead of resetting to zero" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const c0 = [_]u32{ 1, 2, 3 };
    try live.feedSlice(&c0);
    try checkpointLive(&live, &ring, true);
    var tok: u32 = 10;
    while (tok < 40) : (tok += 1) try live.feed(tok);
    const trimmed = [_]u32{ 1, 2, 3, 30, 31, 32, 50 };
    const out = try replay(a, &trimmed, &live, &ring);
    try std.testing.expectEqual(plan.Action.restore, out.action);
    try std.testing.expectEqual(@as(usize, 3), out.reused);
    try std.testing.expect(out.gdn_match);
}

test "re-encoded trimmed reply without splice still recovers from the prompt checkpoint" {
    const a = std.testing.allocator;
    var live = snap.MockEngine{ .a = a };
    defer live.deinit();
    var ring = snap.Ring.init(a, 1 << 20);
    defer ring.deinit();
    const prompt = [_]u32{ 10, 11, 12 };
    try live.feedSlice(&prompt);
    try checkpointLive(&live, &ring, false);
    try live.feedSlice(&.{ 99, 20 }); // leading space stepped
    const rerender = [_]u32{ 10, 11, 12, 20, 21, 40 }; // trim dropped 99
    const out = try replay(a, &rerender, &live, &ring);
    try std.testing.expectEqual(plan.Action.restore, out.action);
    try std.testing.expectEqual(@as(usize, 3), out.reused);
    try std.testing.expect(out.gdn_match);
}
