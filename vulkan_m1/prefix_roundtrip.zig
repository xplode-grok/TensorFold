const std = @import("std");
const tokmod = @import("tokenizer");
const chat_render = @import("vk_chat_render.zig");
const prefix = @import("vk_prefix_match.zig");

const budget: usize = 1792;

const Mode = enum { in_context, isolated, split, leading_space, think_special };

const Msg = struct {
    role: []const u8,
    content: []const u8,
    extra: []const u8 = "",
};

const Row = struct {
    scenario: []const u8,
    turn: usize,
    prompt_tokens: usize,
    reused: usize,
    prefilled: usize,
    reset: bool,
    reason: []const u8,
    mismatch_pos: ?usize,
    lcp: usize,
    note: []const u8,
};

const Chat = struct {
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    tok: *tokmod.Tokenizer,
    im_end: u32,
    think: ?u32,
    msgs: std.ArrayList(Msg) = .empty,
    stepped: std.ArrayList(u32) = .empty,
    rows: *std.ArrayList(Row),
    scenario: []const u8,
    turn: usize = 0,

    fn deinit(c: *Chat) void {
        c.msgs.deinit(c.gpa);
        c.stepped.deinit(c.gpa);
    }
};

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len < 2) {
        std.debug.print("usage: prefix_roundtrip <model_dir>\n", .{});
        return error.Usage;
    }
    var tokenizer = try tokmod.loadTokenizer(init.io, init.gpa, args[1]);
    defer tokenizer.deinit();
    const im_end = tokenizer.specialTokenId("<|im_end|>") orelse return error.NoImEnd;
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(init.gpa);
    var study = Study{
        .gpa = init.gpa,
        .io = init.io,
        .dir = args[1],
        .tok = &tokenizer,
        .im_end = im_end,
        .think = tokenizer.specialTokenId("<think>"),
        .rows = &rows,
    };
    try study.runAll();
    try printReport(rows.items);
}

const Study = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: []const u8,
    tok: *tokmod.Tokenizer,
    im_end: u32,
    think: ?u32,
    rows: *std.ArrayList(Row),

    fn open(s: *Study, scenario: []const u8) !Chat {
        return .{
            .gpa = s.gpa,
            .arena = s.gpa,
            .io = s.io,
            .dir = s.dir,
            .tok = s.tok,
            .im_end = s.im_end,
            .think = s.think,
            .rows = s.rows,
            .scenario = scenario,
        };
    }

    fn runAll(s: *Study) !void {
        try s.loop("chat12_canonical", &chat12, .in_context);
        try s.loop("one_token", &one_tok, .in_context);
        try s.loop("whitespace_trail", &trail_ws, .isolated);
        try s.loop("whitespace_lead", &lead_ws, .leading_space);
        try s.loop("code_canonical", &code_turns, .in_context);
        try s.loop("code_isolated", &code_turns, .isolated);
        try s.loop("thai_canonical", &thai_turns, .in_context);
        try s.loop("thai_isolated", &thai_turns, .isolated);
        try s.loop("emoji_canonical", &emoji_turns, .in_context);
        try s.loop("emoji_isolated", &emoji_turns, .isolated);
        try s.loop("thinking_text", &think_turns, .in_context);
        try s.loop("think_special", &plain_short, .think_special);
        try s.loop("noncanonical_split", &code_turns, .split);
        try s.tools();
        try s.reorder();
        try s.trim();
    }

    fn loop(s: *Study, name: []const u8, turns: []const [2][]const u8, mode: Mode) !void {
        var chat = try s.open(name);
        defer chat.deinit();
        for (turns) |pair| try userReply(&chat, pair[0], pair[1], mode);
    }

    fn tools(s: *Study) !void {
        var raw = try s.open("tool_raw");
        defer raw.deinit();
        try userReply(&raw, "What is the weather in Bangkok?", tool_markup, .in_context);
        try add(&raw, .{ .role = "tool", .content = "32 C and humid", .extra = "\"tool_call_id\":\"c1\"" });
        try scoreFeed(&raw, "tool result");
        try commit(&raw, "It is 32 C and humid.", .in_context, "");
        try userReply(&raw, "Thanks. One word.", "Okay", .in_context);

        var structured = try s.open("tool_structured");
        defer structured.deinit();
        try add(&structured, .{ .role = "user", .content = "Weather and local time, please." });
        try scoreFeed(&structured, "user");
        try commit(&structured, "Checking.", .in_context, tool_calls_extra);
        try add(&structured, .{ .role = "tool", .content = "32 C", .extra = "\"tool_call_id\":\"c1\"" });
        try add(&structured, .{ .role = "tool", .content = "14:05", .extra = "\"tool_call_id\":\"c2\"" });
        try scoreFeed(&structured, "both tools");
        try commit(&structured, "It is 32 C at 14:05.", .in_context, "");
    }

    fn reorder(s: *Study) !void {
        var chat = try s.open("tool_reorder");
        defer chat.deinit();
        try add(&chat, .{ .role = "user", .content = "Weather and local time, please." });
        try scoreFeed(&chat, "user");
        try commit(&chat, "Checking.", .in_context, tool_calls_extra);
        try add(&chat, .{ .role = "tool", .content = "14:05", .extra = "\"tool_call_id\":\"c2\"" });
        try scoreFeed(&chat, "tool c2 only");
        try add(&chat, .{ .role = "tool", .content = "32 C", .extra = "\"tool_call_id\":\"c1\"" });
        try scoreFeed(&chat, "c1 inserted; template sorts by tool_call_id");
    }

    fn trim(s: *Study) !void {
        var chat = try s.open("trim_budget");
        defer chat.deinit();
        const long = try repeat(s.gpa, "The quick brown fox jumps over the lazy dog near the river. ", 40);
        defer s.gpa.free(long);
        try add(&chat, .{ .role = "system", .content = "You are a terse assistant." });
        var n: usize = 0;
        while (n < 6) : (n += 1) {
            try add(&chat, .{ .role = "user", .content = long });
            const ids = renderIds(&chat) catch |err| {
                try recordErr(&chat, err, "render during fill");
                return;
            };
            defer chat.gpa.free(ids);
            if (ids.len > budget) break;
            try record(&chat, ids, "fill");
            try feedPrompt(&chat, ids);
            try commit(&chat, long, .in_context, "");
        }
        try add(&chat, .{ .role = "user", .content = "Summarize in one word." });
        var dropped: usize = 0;
        while (true) {
            const ids = renderIds(&chat) catch |err| {
                try recordErr(&chat, err, "render during fit");
                return;
            };
            defer chat.gpa.free(ids);
            if (ids.len <= budget) break;
            if (!dropOldest(&chat)) {
                try chat.rows.append(chat.gpa, .{
                    .scenario = chat.scenario,
                    .turn = chat.turn + 1,
                    .prompt_tokens = ids.len,
                    .reused = 0,
                    .prefilled = ids.len,
                    .reset = true,
                    .reason = "overflow",
                    .mismatch_pos = null,
                    .lcp = prefix.commonPrefix(ids, chat.stepped.items),
                    .note = "still over 1792 after dropping oldest turns",
                });
                chat.stepped.clearRetainingCapacity();
                return;
            }
            dropped += 1;
        }
        var note_buf: [64]u8 = undefined;
        const note_tmp = std.fmt.bufPrint(&note_buf, "dropped {d} oldest messages", .{dropped}) catch "dropped";
        const note = try chat.gpa.dupe(u8, note_tmp);
        const ids = try renderIds(&chat);
        defer chat.gpa.free(ids);
        try record(&chat, ids, note);
    }
};

fn userReply(chat: *Chat, user: []const u8, reply: []const u8, mode: Mode) !void {
    try add(chat, .{ .role = "user", .content = user });
    try scoreFeed(chat, "user");
    try commit(chat, reply, mode, "");
}

fn add(chat: *Chat, msg: Msg) !void {
    try chat.msgs.append(chat.gpa, msg);
}

fn scoreFeed(chat: *Chat, note: []const u8) !void {
    const ids = renderIds(chat) catch |err| {
        try recordErr(chat, err, note);
        chat.stepped.clearRetainingCapacity();
        return;
    };
    defer chat.gpa.free(ids);
    try record(chat, ids, note);
    try feedPrompt(chat, ids);
}

fn renderIds(chat: *Chat) ![]u32 {
    const json = try messagesJson(chat.gpa, chat.msgs.items, null);
    defer chat.gpa.free(json);
    var rendered = try chat_render.renderMessages(chat.gpa, chat.io, chat.dir, json);
    defer rendered.deinit(chat.gpa);
    if (rendered.spans.len == 0) return chat.tok.encode(chat.gpa, rendered.s);
    return chat.tok.encodeMasked(chat.gpa, rendered.s, rendered.spans);
}

fn record(chat: *Chat, ids: []const u32, note: []const u8) !void {
    const g = prefix.Gate{
        .disable_reuse = false,
        .prev_len = chat.stepped.items.len,
        .ids = ids,
        .stepped = chat.stepped.items,
        .has_mtp = false,
        .mtp_pos = 0,
        .settings_changed = false,
    };
    const d = prefix.decide(g);
    chat.turn += 1;
    try chat.rows.append(chat.gpa, .{
        .scenario = chat.scenario,
        .turn = chat.turn,
        .prompt_tokens = ids.len,
        .reused = if (d.reuse) chat.stepped.items.len else 0,
        .prefilled = if (d.reuse) ids.len - chat.stepped.items.len else ids.len,
        .reset = d.reset,
        .reason = d.reason.name(),
        .mismatch_pos = d.mismatch_pos,
        .lcp = d.lcp,
        .note = note,
    });
}

fn recordErr(chat: *Chat, err: anyerror, note: []const u8) !void {
    chat.turn += 1;
    try chat.rows.append(chat.gpa, .{
        .scenario = chat.scenario,
        .turn = chat.turn,
        .prompt_tokens = 0,
        .reused = 0,
        .prefilled = 0,
        .reset = true,
        .reason = "error",
        .mismatch_pos = null,
        .lcp = 0,
        .note = note,
    });
    std.debug.print("ROUNDTRIP_ERROR {s} turn {d} {s} ({s})\n", .{ chat.scenario, chat.turn, @errorName(err), note });
}

fn feedPrompt(chat: *Chat, ids: []const u32) !void {
    chat.stepped.clearRetainingCapacity();
    try chat.stepped.appendSlice(chat.gpa, ids);
}

fn commit(chat: *Chat, reply: []const u8, mode: Mode, extra: []const u8) !void {
    const sampled = try sample(chat, reply, mode);
    defer chat.gpa.free(sampled);
    if (sampled.len > 1) try chat.stepped.appendSlice(chat.gpa, sampled[0 .. sampled.len - 1]);
    const stored = try chat.tok.decode(chat.gpa, sampled, true);
    try chat.msgs.append(chat.gpa, .{ .role = "assistant", .content = stored, .extra = extra });
}

fn sample(chat: *Chat, reply: []const u8, mode: Mode) ![]u32 {
    const base = switch (mode) {
        .isolated, .leading_space => try chat.tok.encode(chat.gpa, reply),
        .in_context, .split, .think_special => blk: {
            if (try inContext(chat, reply)) |ids| break :blk ids;
            std.debug.print("ROUNDTRIP_FALLBACK {s} isolated encode\n", .{chat.scenario});
            break :blk try chat.tok.encode(chat.gpa, reply);
        },
    };
    errdefer chat.gpa.free(base);
    switch (mode) {
        .isolated, .in_context => return base,
        .leading_space => {
            const sp = try chat.tok.encode(chat.gpa, " ");
            defer chat.gpa.free(sp);
            const out = try chat.gpa.alloc(u32, sp.len + base.len);
            @memcpy(out[0..sp.len], sp);
            @memcpy(out[sp.len..], base);
            chat.gpa.free(base);
            return out;
        },
        .think_special => {
            const id = chat.think orelse return base;
            if (base.len == 0) return base;
            const out = try chat.gpa.alloc(u32, base.len + 1);
            out[0] = id;
            @memcpy(out[1..], base);
            chat.gpa.free(base);
            return out;
        },
        .split => {
            if (try splitOne(chat, base)) |out| {
                chat.gpa.free(base);
                return out;
            }
            return base;
        },
    }
}

fn inContext(chat: *Chat, reply: []const u8) !?[]u32 {
    const before = try messagesJson(chat.gpa, chat.msgs.items, null);
    defer chat.gpa.free(before);
    var prompt = try chat_render.renderMessages(chat.gpa, chat.io, chat.dir, before);
    defer prompt.deinit(chat.gpa);
    const prompt_ids = try chat.tok.encodeMasked(chat.gpa, prompt.s, prompt.spans);
    defer chat.gpa.free(prompt_ids);
    const tail = Msg{ .role = "assistant", .content = reply };
    const after = try messagesJson(chat.gpa, chat.msgs.items, tail);
    defer chat.gpa.free(after);
    var hist = try chat_render.renderHistory(chat.gpa, chat.io, chat.dir, after);
    defer hist.deinit(chat.gpa);
    if (!std.mem.startsWith(u8, hist.s, prompt.s)) return null;
    const hist_ids = chat.tok.encodeMasked(chat.gpa, hist.s, hist.spans) catch return null;
    defer chat.gpa.free(hist_ids);
    if (hist_ids.len < prompt_ids.len or !std.mem.eql(u32, hist_ids[0..prompt_ids.len], prompt_ids)) return null;
    var end = prompt_ids.len;
    while (end < hist_ids.len and hist_ids[end] != chat.im_end) end += 1;
    return try chat.gpa.dupe(u32, hist_ids[prompt_ids.len..end]);
}

fn splitOne(chat: *Chat, ids: []const u32) !?[]u32 {
    for (ids, 0..) |id, idx| {
        const bytes = (try chat.tok.tokenBytes(chat.gpa, id)) orelse continue;
        defer chat.gpa.free(bytes);
        if (bytes.len < 2) continue;
        var parts: std.ArrayList(u32) = .empty;
        defer parts.deinit(chat.gpa);
        var i: usize = 0;
        var ok = true;
        while (i < bytes.len) {
            const len = std.unicode.utf8ByteSequenceLength(bytes[i]) catch {
                ok = false;
                break;
            };
            if (i + len > bytes.len) {
                ok = false;
                break;
            }
            const enc = chat.tok.encode(chat.gpa, bytes[i .. i + len]) catch {
                ok = false;
                break;
            };
            defer chat.gpa.free(enc);
            try parts.appendSlice(chat.gpa, enc);
            i += len;
        }
        if (!ok or parts.items.len <= 1) continue;
        const one = try chat.tok.decode(chat.gpa, &.{id}, true);
        defer chat.gpa.free(one);
        const many = try chat.tok.decode(chat.gpa, parts.items, true);
        defer chat.gpa.free(many);
        if (!std.mem.eql(u8, one, many)) continue;
        const out = try chat.gpa.alloc(u32, ids.len - 1 + parts.items.len);
        @memcpy(out[0..idx], ids[0..idx]);
        @memcpy(out[idx..][0..parts.items.len], parts.items);
        @memcpy(out[idx + parts.items.len ..], ids[idx + 1 ..]);
        return out;
    }
    return null;
}

fn dropOldest(chat: *Chat) bool {
    if (chat.msgs.items.len < 2) return false;
    var i: usize = 0;
    if (std.mem.eql(u8, chat.msgs.items[0].role, "system") and chat.msgs.items.len > 2) i = 1;
    if (i >= chat.msgs.items.len - 1) return false;
    _ = chat.msgs.orderedRemove(i);
    return true;
}

fn messagesJson(a: std.mem.Allocator, msgs: []const Msg, tail: ?Msg) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.append(a, '[');
    for (msgs, 0..) |m, i| {
        if (i != 0) try buf.append(a, ',');
        try writeMsg(&buf, a, m);
    }
    if (tail) |m| {
        if (msgs.len != 0) try buf.append(a, ',');
        try writeMsg(&buf, a, m);
    }
    try buf.append(a, ']');
    return buf.toOwnedSlice(a);
}

fn writeMsg(buf: *std.ArrayList(u8), a: std.mem.Allocator, m: Msg) !void {
    try buf.appendSlice(a, "{\"role\":");
    try writeStr(buf, a, m.role);
    try buf.appendSlice(a, ",\"content\":");
    try writeStr(buf, a, m.content);
    if (m.extra.len != 0) {
        try buf.append(a, ',');
        try buf.appendSlice(a, m.extra);
    }
    try buf.append(a, '}');
}

fn writeStr(buf: *std.ArrayList(u8), a: std.mem.Allocator, s: []const u8) !void {
    try buf.append(a, '"');
    for (s) |c| switch (c) {
        '"' => try buf.appendSlice(a, "\\\""),
        '\\' => try buf.appendSlice(a, "\\\\"),
        '\n' => try buf.appendSlice(a, "\\n"),
        '\r' => try buf.appendSlice(a, "\\r"),
        '\t' => try buf.appendSlice(a, "\\t"),
        else => if (c < 0x20) {
            var hex: [8]u8 = undefined;
            const h = try std.fmt.bufPrint(&hex, "\\u{x:0>4}", .{c});
            try buf.appendSlice(a, h);
        } else try buf.append(a, c),
    };
    try buf.append(a, '"');
}

fn repeat(a: std.mem.Allocator, s: []const u8, n: usize) ![]u8 {
    const out = try a.alloc(u8, s.len * n);
    for (0..n) |i| @memcpy(out[i * s.len ..][0..s.len], s);
    return out;
}

fn printReport(rows: []const Row) !void {
    std.debug.print("scenario\tturns\tmisses\tmiss_rate\tfirst_mismatch_pos\tlcp_on_miss\n", .{});
    var i: usize = 0;
    while (i < rows.len) {
        const name = rows[i].scenario;
        var n: usize = 0;
        var misses: usize = 0;
        var pos: ?usize = null;
        var lcp: ?usize = null;
        while (i + n < rows.len and std.mem.eql(u8, rows[i + n].scenario, name)) : (n += 1) {
            const r = rows[i + n];
            if (r.reset and !std.mem.eql(u8, r.reason, "cold")) {
                misses += 1;
                if (pos == null) {
                    pos = r.mismatch_pos;
                    lcp = r.lcp;
                }
            }
        }
        const rate: f64 = if (n == 0) 0 else @as(f64, @floatFromInt(misses)) / @as(f64, @floatFromInt(n));
        std.debug.print("{s}\t{d}\t{d}\t{d:.3}\t{?}\t{?}\n", .{ name, n, misses, rate, pos, lcp });
        i += n;
    }
    std.debug.print("BEGIN_DETAIL\n", .{});
    std.debug.print("scenario\tturn\tprompt\treused\tprefilled\treset\treason\tmismatch_pos\tlcp\tnote\n", .{});
    for (rows) |r| {
        std.debug.print("{s}\t{d}\t{d}\t{d}\t{d}\t{s}\t{s}\t{?}\t{d}\t{s}\n", .{
            r.scenario,                   r.turn,   r.prompt_tokens, r.reused, r.prefilled,
            if (r.reset) "yes" else "no", r.reason, r.mismatch_pos,  r.lcp,    r.note,
        });
    }
    std.debug.print("END_DETAIL\n", .{});
}

const tool_markup = "<tool_call>\n<function=get_weather>\n<parameter=city>\nBangkok\n</parameter>\n</function>\n</tool_call>";
const tool_calls_extra =
    "\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Bangkok\"}}},{\"id\":\"c2\",\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"arguments\":{\"tz\":\"Asia/Bangkok\"}}}]";

const chat12 = [_][2][]const u8{
    .{ "What is the capital of Finland? One short sentence.", "The capital of Finland is Helsinki." },
    .{ "What country is it in?", "Helsinki is in Finland." },
    .{ "Name one neighboring country in one word.", "Sweden" },
    .{ "Write a one-line Python function that adds two integers.", "def add(a, b):\n    return a + b" },
    .{ "Say that again with a trailing newline in the source.", "def add(a, b):\n    return a + b\n" },
    .{ "Reply with only a thumbs up emoji.", "👍" },
    .{ "Translate 'good morning' into Thai.", "สวัสดีตอนเช้า" },
    .{ "Give two bullet points about rain.", "- Rain is water.\n- It falls from clouds." },
    .{ "What is 17 times 3?", "51" },
    .{ "Quote this exactly:  a  b  c", "a  b  c" },
    .{ "Continue with one sentence about the sea.", "The sea was calm and grey." },
    .{ "Stop. Reply with the single word done.", "done" },
};

const one_tok = [_][2][]const u8{
    .{ "Answer yes or no: is 2 even?", "Yes" },
    .{ "Again, one word.", "Yes" },
    .{ "One word: the color of the sky on a clear day.", "Blue" },
};

const trail_ws = [_][2][]const u8{
    .{ "Name the capital of Finland.", "Helsinki\n" },
    .{ "Repeat the answer with spaces after it.", "Helsinki   " },
    .{ "One more, with a trailing tab in your head.", "Helsinki\t" },
};

const lead_ws = [_][2][]const u8{
    .{ "Indent your answer.", "  Helsinki" },
    .{ "Again, with a leading newline.", "\nHelsinki" },
};

const code_turns = [_][2][]const u8{
    .{ "Show a Zig function that swaps two u32 values.", "fn swap(a: *u32, b: *u32) void {\n    const t = a.*;\n    a.* = b.*;\n    b.* = t;\n}" },
    .{ "Add a comment above the assignment.", "fn swap(a: *u32, b: *u32) void {\n    // keep both values\n    const t = a.*;\n    a.* = b.*;\n    b.* = t;\n}" },
};

const thai_turns = [_][2][]const u8{
    .{ "ตอบเป็นภาษาไทยสั้นๆ ว่าวันนี้อากาศเป็นอย่างไร", "วันนี้อากาศร้อนและมีแดดจัดครับ" },
    .{ "แล้วฝนล่ะ", "ช่วงเย็นอาจมีฝนตกเล็กน้อยในกรุงเทพฯ" },
};

const emoji_turns = [_][2][]const u8{
    .{ "React with three emojis.", "👍🔥✨" },
    .{ "Mix a word and an emoji.", "ship it 🚀" },
    .{ "Use a family emoji.", "👨‍👩‍👧‍👦" },
};

const think_turns = [_][2][]const u8{
    .{ "What is 2+2? You may think first.", "<think>\n2+2 is four.\n</think>\n\n4" },
    .{ "And 3+3?", "6" },
};

const plain_short = [_][2][]const u8{
    .{ "Name a city.", "Helsinki is the capital." },
    .{ "Name a river.", "The Neva is a river." },
};
