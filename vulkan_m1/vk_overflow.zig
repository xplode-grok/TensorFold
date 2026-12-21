const std = @import("std");

// Default overflow policy: pin the system prefix and drop oldest turns, then rebuild once.
pub const Policy = enum { pin_rebuild };

pub const default_policy: Policy = .pin_rebuild;

pub const Msg = struct {
    role: []const u8,
    content: []const u8,
};

pub fn dropCount(n_msgs: usize, drop_fraction_num: usize, drop_fraction_den: usize) usize {
    if (n_msgs <= 2) return 0;
    const raw = (n_msgs * drop_fraction_num) / drop_fraction_den;
    return @max(@as(usize, 1), raw);
}

// Keep a leading system message. Drop oldest non-system messages in one chunk.
pub fn trimOldest(msgs: []Msg, n: *usize, drop_n: usize) usize {
    if (n.* < 2 or drop_n == 0) return 0;
    var dropped: usize = 0;
    const keep_system = std.mem.eql(u8, msgs[0].role, "system");
    while (dropped < drop_n and n.* > 1) {
        const i: usize = if (keep_system and n.* > 2) 1 else 0;
        if (i >= n.* - 1) break;
        var j = i;
        while (j + 1 < n.*) : (j += 1) msgs[j] = msgs[j + 1];
        n.* -= 1;
        dropped += 1;
    }
    return dropped;
}

pub fn fits(ids_len: usize, max_ctx: u32) bool {
    const cap: usize = @as(usize, max_ctx) -| 256;
    return ids_len > 0 and ids_len <= cap;
}

test "pin rebuild is the only default overflow policy" {
    try std.testing.expectEqual(Policy.pin_rebuild, default_policy);
}

test "trim keeps the system message and the last turn" {
    var buf = [_]Msg{
        .{ .role = "system", .content = "s" },
        .{ .role = "user", .content = "u1" },
        .{ .role = "assistant", .content = "a1" },
        .{ .role = "user", .content = "u2" },
        .{ .role = "assistant", .content = "a2" },
        .{ .role = "user", .content = "u3" },
    };
    var n: usize = buf.len;
    const dropped = trimOldest(&buf, &n, 2);
    try std.testing.expectEqual(@as(usize, 2), dropped);
    try std.testing.expectEqual(@as(usize, 4), n);
    try std.testing.expectEqualStrings("system", buf[0].role);
    try std.testing.expectEqualStrings("u2", buf[1].content);
    try std.testing.expectEqualStrings("u3", buf[3].content);
}

test "prompt cap is max_ctx minus 256" {
    try std.testing.expect(fits(1792, 2048));
    try std.testing.expect(!fits(1793, 2048));
    try std.testing.expect(!fits(0, 2048));
}
