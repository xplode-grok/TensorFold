const std = @import("std");
const template = @import("template");

// Whole-chat render used by the Android ABI: thinking off, tools unset, generation prompt on.
pub const RenderedPrompt = struct {
    s: []u8,
    spans: []template.Span,
    pub fn deinit(p: *RenderedPrompt, a: std.mem.Allocator) void {
        a.free(p.s);
        a.free(p.spans);
    }
};

pub fn renderMessages(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    return renderMessagesGen(a, io, dir, json, true);
}

// `add_generation_prompt` false is only for the host study's assistant-body slice.
pub fn renderHistory(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    return renderMessagesGen(a, io, dir, json, false);
}

fn renderMessagesGen(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8, add_generation_prompt: bool) !RenderedPrompt {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const messages = try std.json.parseFromSlice(std.json.Value, temp, json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    const text = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(temp, &.{ dir, name });
            if (std.Io.Dir.cwd().readFileAlloc(io, path, temp, .limited(16 << 20))) |v| break :blk v else |_| {}
        }
        return error.NoChatTemplate;
    };
    const config_path = try std.fs.path.join(temp, &.{ dir, "tokenizer_config.json" });
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, temp, .limited(16 << 20));
    const specials = try std.json.parseFromSlice(std.json.Value, temp, config, .{ .allocate = .alloc_always });
    var compiled = try template.compile(temp, text, null);
    defer compiled.deinit();
    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    try context.put(temp, "enable_thinking", .{ .bool = false });
    const result = try template.renderMarked(temp, &compiled, messages.value, .null, .{ .object = context }, specials.value, add_generation_prompt, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{ .s = own, .spans = try a.dupe(template.Span, result.spans) };
}
