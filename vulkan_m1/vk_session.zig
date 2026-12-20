const std = @import("std");
const plan = @import("vk_prefix_plan.zig");
const snap = @import("vk_snapshot.zig");
const overflow = @import("vk_overflow.zig");

pub const Role = enum { system, user, assistant, tool };

pub const Message = struct {
    role: Role,
    content: []u8,
    tool_call_id: []u8 = &.{},
};

pub const Stats = struct {
    ttft_ms: f64 = 0,
    prompt_tokens: u32 = 0,
    reused_tokens: u32 = 0,
    context_tokens: u32 = 0,
    prefill_tps: f64 = 0,
    decode_tps: f64 = 0,
    cache_hit: plan.Action = .rebuild,
    snapshot_count: u32 = 0,
    snapshot_bytes: u64 = 0,
    expert_hits: u64 = 0,
    expert_misses: u64 = 0,
    peak_rss_kb: u64 = 0,
    error_name: ?[:0]const u8 = null,
};

pub const TurnPlan = struct {
    ids: []u32,
    action: plan.Action,
    resume_pos: usize,
    checkpoint_index: ?usize,
};

// Text prefix plus token LCP. `stream` is the sampled id history, not a re-encode of trimmed text.
pub fn planTurn(a: std.mem.Allocator, said: []const u8, rendered: []const u8, stream: []const u32, rendered_ids: []const u32, suffix_ids: []const u32, live: []const u32, ring: *const snap.Ring, disable: bool) !TurnPlan {
    const ids = if (said.len > 0 and std.mem.startsWith(u8, rendered, said) and stream.len > 0)
        try plan.splice(a, stream, suffix_ids)
    else
        try a.dupe(u32, rendered_ids);
    errdefer a.free(ids);
    var views_buf: [32]plan.CheckpointView = undefined;
    const views = ring.views(&views_buf);
    const p = plan.plan(live, ids, views, disable);
    return .{ .ids = ids, .action = p.action, .resume_pos = p.resume_pos, .checkpoint_index = p.checkpoint_index };
}

pub fn applyPlan(live: *snap.MockEngine, ring: *snap.Ring, turn: TurnPlan) !void {
    switch (turn.action) {
        .reuse_live => try live.feedSlice(turn.ids[turn.resume_pos..]),
        .restore => {
            try live.restore(&ring.slots.items[turn.checkpoint_index.?]);
            try live.feedSlice(turn.ids[turn.resume_pos..]);
        },
        .rebuild => {
            live.reset();
            try live.feedSlice(turn.ids);
        },
    }
}

pub const Session = struct {
    a: std.mem.Allocator,
    history: std.ArrayList(Message) = .empty,
    said: std.ArrayList(u8) = .empty,
    stream: std.ArrayList(u32) = .empty,
    pending: std.ArrayList(u32) = .empty,
    ring: snap.Ring,
    live: snap.MockEngine,
    max_ctx: u32 = 2048,
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    mutex: std.Io.Mutex = .init,

    pub fn init(a: std.mem.Allocator, budget: usize) Session {
        return .{
            .a = a,
            .ring = snap.Ring.init(a, budget),
            .live = .{ .a = a },
        };
    }

    pub fn deinit(s: *Session) void {
        for (s.history.items) |m| {
            s.a.free(m.content);
            if (m.tool_call_id.len != 0) s.a.free(m.tool_call_id);
        }
        s.history.deinit(s.a);
        s.said.deinit(s.a);
        s.stream.deinit(s.a);
        s.pending.deinit(s.a);
        s.ring.deinit();
        s.live.deinit();
    }

    pub fn reset(s: *Session) void {
        s.live.reset();
        s.stream.clearRetainingCapacity();
        s.pending.clearRetainingCapacity();
        s.said.clearRetainingCapacity();
        s.ring.clear();
        for (s.history.items) |m| {
            s.a.free(m.content);
            if (m.tool_call_id.len != 0) s.a.free(m.tool_call_id);
        }
        s.history.clearRetainingCapacity();
    }

    pub fn append(s: *Session, role: Role, content: []const u8) !void {
        try s.history.append(s.a, .{ .role = role, .content = try s.a.dupe(u8, content) });
    }
};

test "incremental prefill feeds only the suffix when the stream is a prefix" {
    const a = std.testing.allocator;
    var s = Session.init(a, 1 << 20);
    defer s.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    try s.live.feedSlice(&prompt);
    try s.ring.put(try s.live.capture(false));
    try s.stream.appendSlice(a, &prompt);
    try s.said.appendSlice(a, "PROMPT");
    const turn = try planTurn(a, s.said.items, "PROMPTUSER", s.stream.items, &.{ 1, 2, 3, 4, 5 }, &.{ 4, 5 }, s.live.ids.items, &s.ring, false);
    defer a.free(turn.ids);
    try std.testing.expectEqual(plan.Action.reuse_live, turn.action);
    try std.testing.expectEqual(@as(usize, 3), turn.resume_pos);
    try applyPlan(&s.live, &s.ring, turn);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 5 }, s.live.ids.items);
}

test "text mismatch falls back to rendered ids and restores a checkpoint" {
    const a = std.testing.allocator;
    var s = Session.init(a, 1 << 20);
    defer s.deinit();
    try s.live.feedSlice(&.{ 1, 2, 3 });
    try s.ring.put(try s.live.capture(false));
    try s.live.feedSlice(&.{ 9, 9 });
    try s.stream.appendSlice(a, &.{ 1, 2, 3, 9, 9 });
    try s.said.appendSlice(a, "OLD");
    const rendered_ids = [_]u32{ 1, 2, 3, 4 };
    const turn = try planTurn(a, s.said.items, "NEW", s.stream.items, &rendered_ids, &.{}, s.live.ids.items, &s.ring, false);
    defer a.free(turn.ids);
    try std.testing.expectEqual(plan.Action.restore, turn.action);
    try applyPlan(&s.live, &s.ring, turn);
    try std.testing.expectEqualSlices(u32, &rendered_ids, s.live.ids.items);
}

test "overflow trim drops oldest turns and keeps the system pin" {
    var buf = [_]overflow.Msg{
        .{ .role = "system", .content = "s" },
        .{ .role = "user", .content = "u1" },
        .{ .role = "assistant", .content = "a1" },
        .{ .role = "user", .content = "u2" },
    };
    var n: usize = buf.len;
    _ = overflow.trimOldest(&buf, &n, overflow.dropCount(n, 1, 4));
    try std.testing.expectEqualStrings("system", buf[0].role);
    try std.testing.expect(n < buf.len);
}

test "cancel flag is per session" {
    const a = std.testing.allocator;
    var s = Session.init(a, 1024);
    defer s.deinit();
    s.stop.store(true, .release);
    try std.testing.expect(s.stop.load(.acquire));
    s.stop.store(false, .release);
    try std.testing.expect(!s.stop.load(.acquire));
}
