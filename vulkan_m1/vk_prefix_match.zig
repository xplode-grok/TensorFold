const std = @import("std");

// Why reset() runs. "none" means the strict extension matched and reset() does not run.
pub const Reason = enum {
    none,
    cold,
    disabled,
    settings_change,
    extension_failure,
    mismatch,
    overflow,
    failed,

    pub fn name(r: Reason) []const u8 {
        return switch (r) {
            .none => "none",
            .cold => "cold",
            .disabled => "disabled",
            .settings_change => "settings_change",
            .extension_failure => "extension_failure",
            .mismatch => "mismatch",
            .overflow => "overflow",
            .failed => "error",
        };
    }
};

// Which extension check failed. "none" when the reason is not extension_failure.
pub const Extension = enum {
    none,
    not_longer,
    mtp_pos,

    pub fn name(e: Extension) ?[]const u8 {
        return switch (e) {
            .none => null,
            .not_longer => "not_longer",
            .mtp_pos => "mtp_pos",
        };
    }
};

pub const Decision = struct {
    reuse: bool,
    reset: bool,
    reason: Reason,
    extension: Extension = .none,
    mismatch_pos: ?usize = null,
    lcp: usize = 0,
};

pub const Gate = struct {
    disable_reuse: bool,
    prev_len: usize,
    ids: []const u32,
    stepped: []const u32,
    has_mtp: bool,
    mtp_pos: u32,
    settings_changed: bool,
};

pub fn commonPrefix(a: []const u32, b: []const u32) usize {
    const n = @min(a.len, b.len);
    var i: usize = 0;
    while (i < n and a[i] == b[i]) i += 1;
    return i;
}

// The boolean is the chat gate: longer, equal on [0, prev_len), and the MTP cursor lines up.
pub fn gateReuse(g: Gate) bool {
    const stepped_ok = g.prev_len <= g.stepped.len and g.prev_len <= g.ids.len and
        std.mem.eql(u32, g.ids[0..g.prev_len], g.stepped[0..g.prev_len]);
    return !g.disable_reuse and g.prev_len > 0 and g.ids.len > g.prev_len and stepped_ok and
        (!g.has_mtp or @as(usize, g.mtp_pos) + 1 == g.prev_len);
}

pub fn decide(g: Gate) Decision {
    const lcp = commonPrefix(g.ids, g.stepped[0..@min(g.stepped.len, g.prev_len)]);
    if (g.disable_reuse) return .{ .reuse = false, .reset = true, .reason = .disabled, .lcp = lcp };
    if (g.prev_len == 0) {
        if (g.settings_changed) return .{ .reuse = false, .reset = true, .reason = .settings_change, .lcp = lcp };
        return .{ .reuse = false, .reset = true, .reason = .cold, .lcp = lcp };
    }
    if (g.ids.len <= g.prev_len) return .{
        .reuse = false,
        .reset = true,
        .reason = .extension_failure,
        .extension = .not_longer,
        .mismatch_pos = if (lcp < g.ids.len) lcp else null,
        .lcp = lcp,
    };
    if (g.prev_len > g.stepped.len or !std.mem.eql(u32, g.ids[0..g.prev_len], g.stepped[0..g.prev_len])) {
        const pos = commonPrefix(g.ids, g.stepped[0..@min(g.stepped.len, g.prev_len)]);
        return .{ .reuse = false, .reset = true, .reason = .mismatch, .mismatch_pos = pos, .lcp = pos };
    }
    if (g.has_mtp and @as(usize, g.mtp_pos) + 1 != g.prev_len) return .{
        .reuse = false,
        .reset = true,
        .reason = .extension_failure,
        .extension = .mtp_pos,
        .lcp = g.prev_len,
    };
    return .{ .reuse = true, .reset = false, .reason = .none, .lcp = g.prev_len };
}

fn gate(ids: []const u32, stepped: []const u32, prev: usize, mtp: bool, mtp_pos: u32, off: bool, settings: bool) Gate {
    return .{
        .disable_reuse = off,
        .prev_len = prev,
        .ids = ids,
        .stepped = stepped,
        .has_mtp = mtp,
        .mtp_pos = mtp_pos,
        .settings_changed = settings,
    };
}

test "decide matches the inline reuse gate" {
    const stepped = [_]u32{ 1, 2, 3, 4 };
    const longer = [_]u32{ 1, 2, 3, 4, 5 };
    const mismatch = [_]u32{ 1, 9, 3, 4, 5 };
    const shorter = [_]u32{ 1, 2 };
    const cases = [_]Gate{
        gate(&longer, &stepped, 0, false, 0, false, false),
        gate(&longer, &stepped, 0, false, 0, false, true),
        gate(&longer, &stepped, 4, false, 0, true, false),
        gate(&longer, &stepped, 4, false, 0, false, false),
        gate(&shorter, &stepped, 4, false, 0, false, false),
        gate(&stepped, &stepped, 4, false, 0, false, false),
        gate(&mismatch, &stepped, 4, false, 0, false, false),
        gate(&longer, &stepped, 4, true, 3, false, false),
        gate(&longer, &stepped, 4, true, 2, false, false),
        gate(&longer, &stepped, 4, true, 0, false, false),
    };
    for (cases) |g| {
        const d = decide(g);
        try std.testing.expectEqual(gateReuse(g), d.reuse);
        try std.testing.expectEqual(!d.reuse, d.reset);
    }
}

test "mismatch position is the first differing index" {
    const stepped = [_]u32{ 10, 11, 12, 13 };
    const ids = [_]u32{ 10, 11, 99, 13, 14 };
    const d = decide(gate(&ids, &stepped, 4, false, 0, false, false));
    try std.testing.expect(!d.reuse);
    try std.testing.expectEqual(Reason.mismatch, d.reason);
    try std.testing.expectEqual(@as(?usize, 2), d.mismatch_pos);
    try std.testing.expectEqual(@as(usize, 2), d.lcp);
}

test "extension failure when the new prompt is not strictly longer" {
    const ids = [_]u32{ 1, 2, 3 };
    const same = decide(gate(&ids, &ids, 3, false, 0, false, false));
    try std.testing.expectEqual(Reason.extension_failure, same.reason);
    try std.testing.expectEqual(Extension.not_longer, same.extension);
    try std.testing.expectEqual(@as(?usize, null), same.mismatch_pos);
    const cache = [_]u32{ 1, 2, 3, 4 };
    const shorter = [_]u32{ 1, 9 };
    const diverged = decide(gate(&shorter, &cache, 4, false, 0, false, false));
    try std.testing.expectEqual(Extension.not_longer, diverged.extension);
    try std.testing.expectEqual(@as(?usize, 1), diverged.mismatch_pos);
}

test "mtp cursor mismatch is an extension failure" {
    const stepped = [_]u32{ 1, 2, 3 };
    const ids = [_]u32{ 1, 2, 3, 4 };
    const d = decide(gate(&ids, &stepped, 3, true, 1, false, false));
    try std.testing.expectEqual(Reason.extension_failure, d.reason);
    try std.testing.expectEqual(Extension.mtp_pos, d.extension);
    try std.testing.expect(gateReuse(gate(&ids, &stepped, 3, true, 2, false, false)));
}

test "cold start and a settings change both reset" {
    const ids = [_]u32{1};
    const cold = decide(gate(&ids, &.{}, 0, false, 0, false, false));
    try std.testing.expectEqual(Reason.cold, cold.reason);
    try std.testing.expect(cold.reset);
    const changed = decide(gate(&ids, &.{}, 0, false, 0, false, true));
    try std.testing.expectEqual(Reason.settings_change, changed.reason);
    const off = decide(gate(&ids, &ids, 1, false, 0, true, false));
    try std.testing.expectEqual(Reason.disabled, off.reason);
}

test "a matching extension reuses and does not reset" {
    const stepped = [_]u32{ 7, 8 };
    const ids = [_]u32{ 7, 8, 9 };
    const d = decide(gate(&ids, &stepped, 2, false, 0, false, false));
    try std.testing.expect(d.reuse);
    try std.testing.expect(!d.reset);
    try std.testing.expectEqual(Reason.none, d.reason);
    try std.testing.expectEqual(@as(usize, 2), d.lcp);
}
