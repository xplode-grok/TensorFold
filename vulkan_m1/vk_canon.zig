const std = @import("std");

// Canonicalize a messages array so tool results follow tool_call_id order.
pub fn canonicalizeMessages(a: std.mem.Allocator, json: []const u8) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{ .allocate = .alloc_always });
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidChatMessages;
    try sortToolRuns(a, parsed.value.array.items);
    return std.json.Stringify.valueAlloc(a, parsed.value, .{});
}

fn sortToolRuns(a: std.mem.Allocator, items: []std.json.Value) !void {
    var i: usize = 0;
    while (i < items.len) {
        if (!isTool(items[i])) {
            i += 1;
            continue;
        }
        var j = i + 1;
        while (j < items.len and isTool(items[j])) j += 1;
        if (j - i > 1) try sortRange(a, items[i..j]);
        i = j;
    }
}

fn isTool(v: std.json.Value) bool {
    if (v != .object) return false;
    const role = v.object.get("role") orelse return false;
    return role == .string and std.mem.eql(u8, role.string, "tool");
}

fn toolId(v: std.json.Value) []const u8 {
    if (v != .object) return "";
    const id = v.object.get("tool_call_id") orelse return "";
    return if (id == .string) id.string else "";
}

fn sortRange(a: std.mem.Allocator, items: []std.json.Value) !void {
    const idx = try a.alloc(usize, items.len);
    defer a.free(idx);
    for (idx, 0..) |*p, i| p.* = i;
    const Ctx = struct {
        items: []std.json.Value,
        fn less(ctx: @This(), x: usize, y: usize) bool {
            return std.mem.lessThan(u8, toolId(ctx.items[x]), toolId(ctx.items[y]));
        }
    };
    std.mem.sort(usize, idx, Ctx{ .items = items }, Ctx.less);
    const copy = try a.dupe(std.json.Value, items);
    defer a.free(copy);
    for (idx, 0..) |src, dst| items[dst] = copy[src];
}

test "tool results sort by tool_call_id inside a contiguous run" {
    const a = std.testing.allocator;
    const src =
        \\[{"role":"user","content":"q"},{"role":"assistant","content":"c"},{"role":"tool","content":"t2","tool_call_id":"c2"},{"role":"tool","content":"t1","tool_call_id":"c1"}]
    ;
    const out = try canonicalizeMessages(a, src);
    defer a.free(out);
    const c1 = std.mem.indexOf(u8, out, "\"c1\"") orelse return error.MissingC1;
    const c2 = std.mem.indexOf(u8, out, "\"c2\"") orelse return error.MissingC2;
    try std.testing.expect(c1 < c2);
}

test "non-tool messages keep their order" {
    const a = std.testing.allocator;
    const src =
        \\[{"role":"system","content":"s"},{"role":"user","content":"u"}]
    ;
    const out = try canonicalizeMessages(a, src);
    defer a.free(out);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"system\"").? < std.mem.indexOf(u8, out, "\"user\"").?);
}
