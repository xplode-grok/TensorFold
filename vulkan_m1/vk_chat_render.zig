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

pub const Loaded = struct {
    compiled: template.Compiled,
    specials_text: []u8,
    specials: std.json.Parsed(std.json.Value),

    pub fn deinit(l: *Loaded, a: std.mem.Allocator) void {
        l.compiled.deinit();
        l.specials.deinit();
        a.free(l.specials_text);
    }
};

pub fn renderMessages(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    return renderMessagesGen(a, io, dir, json, true);
}

// `add_generation_prompt` false is only for the host study's assistant-body slice.
pub fn renderHistory(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8) !RenderedPrompt {
    return renderMessagesGen(a, io, dir, json, false);
}

pub fn load(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Loaded {
    const text = blk: {
        for ([_][]const u8{ "chat_template.jinja", "tokenizer-compat/chat_template.jinja" }) |name| {
            const path = try std.fs.path.join(a, &.{ dir, name });
            defer a.free(path);
            if (std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20))) |v| break :blk v else |_| {}
        }
        return error.NoChatTemplate;
    };
    defer a.free(text);
    const config_path = try std.fs.path.join(a, &.{ dir, "tokenizer_config.json" });
    defer a.free(config_path);
    const config = try std.Io.Dir.cwd().readFileAlloc(io, config_path, a, .limited(16 << 20));
    errdefer a.free(config);
    var compiled = try template.compile(a, text, null);
    errdefer compiled.deinit();
    const specials = try std.json.parseFromSlice(std.json.Value, a, config, .{ .allocate = .alloc_always });
    return .{ .compiled = compiled, .specials_text = config, .specials = specials };
}

pub fn renderLoaded(a: std.mem.Allocator, loaded: *Loaded, json: []const u8, add_generation_prompt: bool) !RenderedPrompt {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const temp = arena.allocator();
    const messages = try std.json.parseFromSlice(std.json.Value, temp, json, .{ .allocate = .alloc_always });
    if (messages.value != .array) return error.InvalidChatMessages;
    var context: std.json.ObjectMap = .empty;
    defer context.deinit(temp);
    try context.put(temp, "enable_thinking", .{ .bool = false });
    const result = try template.renderMarked(temp, &loaded.compiled, messages.value, .null, .{ .object = context }, loaded.specials.value, add_generation_prompt, null, null);
    const own = try a.dupe(u8, result.s);
    errdefer a.free(own);
    return .{ .s = own, .spans = try a.dupe(template.Span, result.spans) };
}

fn renderMessagesGen(a: std.mem.Allocator, io: std.Io, dir: []const u8, json: []const u8, add_generation_prompt: bool) !RenderedPrompt {
    var loaded = try load(a, io, dir);
    defer loaded.deinit(a);
    return renderLoaded(a, &loaded, json, add_generation_prompt);
}
