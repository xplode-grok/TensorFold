const std = @import("std");
const tok = @import("tokenizer");
const engine_mod = @import("vk_engine.zig");
const chat_render = @import("vk_chat_render.zig");
const plan = @import("vk_prefix_plan.zig");
const snap = @import("vk_snapshot.zig");
const ckpt = @import("vk_engine_ckpt.zig");
const prefill = @import("vk_prefill.zig");
const overflow = @import("vk_overflow.zig");
const session = @import("vk_session.zig");

pub const PieceFn = *const fn (?*anyopaque, [*]const u8, usize) callconv(.c) c_int;

pub const Runtime = struct {
    a: std.mem.Allocator,
    io: std.Io,
    model_dir: []u8,
    tokenizer: tok.Tokenizer,
    loaded: chat_render.Loaded,
    eng: *engine_mod.VkQwen4Engine,
    history_json: std.ArrayList(u8) = .empty,
    said: std.ArrayList(u8) = .empty,
    stream: std.ArrayList(u32) = .empty,
    ring: snap.Ring,
    max_ctx: u32,
    max_new_default: usize = 256,
    stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    mutex: std.Io.Mutex = .init,
    threaded: std.Io.Threaded,

    pub fn open(a: std.mem.Allocator, model_dir: []const u8, max_ctx: u32, budget: usize) !*Runtime {
        const ctx = session.clampContext(max_ctx);
        const rt = try a.create(Runtime);
        errdefer a.destroy(rt);
        rt.threaded = std.Io.Threaded.init(a, .{});
        errdefer rt.threaded.deinit();
        rt.io = rt.threaded.io();
        rt.a = a;
        var tokenizer = try tok.loadTokenizer(rt.io, a, model_dir);
        errdefer tokenizer.deinit();
        var loaded = try chat_render.load(a, rt.io, model_dir);
        errdefer loaded.deinit(a);
        const eng = try engine_mod.VkQwen4Engine.open(a, rt.io, model_dir, ctx);
        errdefer eng.deinit();
        rt.model_dir = try a.dupe(u8, model_dir);
        rt.tokenizer = tokenizer;
        rt.loaded = loaded;
        rt.eng = eng;
        rt.ring = snap.Ring.init(a, budget);
        rt.max_ctx = ctx;
        rt.max_new_default = 256;
        rt.stop = std.atomic.Value(bool).init(false);
        rt.mutex = .init;
        rt.history_json = .empty;
        rt.said = .empty;
        rt.stream = .empty;
        try rt.history_json.appendSlice(a, "[]");
        return rt;
    }

    pub fn close(rt: *Runtime) void {
        rt.mutex.lockUncancelable(rt.io);
        const a = rt.a;
        rt.ring.deinit();
        rt.eng.deinit();
        rt.loaded.deinit(a);
        rt.tokenizer.deinit();
        rt.history_json.deinit(a);
        rt.said.deinit(a);
        rt.stream.deinit(a);
        a.free(rt.model_dir);
        rt.mutex.unlock(rt.io);
        rt.threaded.deinit();
        a.destroy(rt);
    }

    pub fn reset(rt: *Runtime) void {
        rt.mutex.lockUncancelable(rt.io);
        defer rt.mutex.unlock(rt.io);
        rt.eng.reset();
        rt.stream.clearRetainingCapacity();
        rt.said.clearRetainingCapacity();
        rt.ring.clear();
        rt.history_json.clearRetainingCapacity();
        rt.history_json.appendSlice(rt.a, "[]") catch {};
        rt.stop.store(false, .release);
    }
};

fn appendUser(rt: *Runtime, text: []const u8) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, rt.a, rt.history_json.items, .{ .allocate = .alloc_always });
    defer parsed.deinit();
    if (parsed.value != .array) return error.InvalidChatMessages;
    var obj: std.json.ObjectMap = .empty;
    try obj.put(rt.a, "role", .{ .string = "user" });
    try obj.put(rt.a, "content", .{ .string = text });
    try parsed.value.array.append(.{ .object = obj });
    return std.json.Stringify.valueAlloc(rt.a, parsed.value, .{});
}

fn appendAssistant(rt: *Runtime, json_with_user: []const u8, reply: []const u8) !void {
    var parsed = try std.json.parseFromSlice(std.json.Value, rt.a, json_with_user, .{ .allocate = .alloc_always });
    defer parsed.deinit();
    var obj: std.json.ObjectMap = .empty;
    try obj.put(rt.a, "role", .{ .string = "assistant" });
    try obj.put(rt.a, "content", .{ .string = reply });
    try parsed.value.array.append(.{ .object = obj });
    const out = try std.json.Stringify.valueAlloc(rt.a, parsed.value, .{});
    rt.history_json.clearRetainingCapacity();
    try rt.history_json.appendSlice(rt.a, out);
    rt.a.free(out);
}

fn encodeRendered(rt: *Runtime, rendered: chat_render.RenderedPrompt) ![]u32 {
    if (rendered.spans.len == 0) return rt.tokenizer.encode(rt.a, rendered.s);
    return rt.tokenizer.encodeMasked(rt.a, rendered.s, rendered.spans);
}

fn capture(rt: *Runtime, pinned: bool) void {
    const captured = ckpt.capture(rt.a, rt.eng, pinned) catch return;
    rt.ring.put(captured) catch {};
}

fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn invalidateTurn(rt: *Runtime) void {
    ckpt.invalidate(rt.eng);
    rt.stream.clearRetainingCapacity();
    rt.said.clearRetainingCapacity();
    rt.ring.clear();
}

pub fn chat(rt: *Runtime, text: []const u8, max_new_in: i32, temperature: f32, cb: ?PieceFn, user: ?*anyopaque, stats: *session.Stats) !void {
    rt.mutex.lockUncancelable(rt.io);
    defer rt.mutex.unlock(rt.io);
    rt.stop.store(false, .release);
    const t0 = nowNs();
    if (temperature != 0) return error.UnsupportedTemperature;
    const max_new: usize = if (max_new_in <= 0) rt.max_new_default else @intCast(max_new_in);
    if (max_new == 0 or max_new > 2048) return error.InvalidSteps;

    const user_json = try appendUser(rt, text);
    defer rt.a.free(user_json);
    var rendered = try chat_render.renderLoaded(rt.a, &rt.loaded, user_json, true);
    defer rendered.deinit(rt.a);
    const rendered_ids = try encodeRendered(rt, rendered);
    defer rt.a.free(rendered_ids);

    var suffix_ids: []u32 = &.{};
    defer if (suffix_ids.len != 0) rt.a.free(suffix_ids);
    var closed: ?chat_render.RenderedPrompt = null;
    defer if (closed) |*c| c.deinit(rt.a);
    if (rt.said.items.len > 0 and std.mem.startsWith(u8, rendered.s, rt.said.items)) {
        closed = try chat_render.renderLoaded(rt.a, &rt.loaded, rt.history_json.items, false);
        if (std.mem.startsWith(u8, rendered.s, closed.?.s)) {
            suffix_ids = try rt.tokenizer.encode(rt.a, rendered.s[closed.?.s.len..]);
        }
    }

    const live_n = snap.steppedCopyLen(rt.eng.stepped_len, rt.eng.stepped_ids.len) catch {
        invalidateTurn(rt);
        return error.SteppedLenOverflow;
    };
    const turn = try session.planTurn(rt.a, rt.said.items, rendered.s, rt.stream.items, rendered_ids, suffix_ids, rt.eng.stepped_ids[0..live_n], &rt.ring, false);
    defer rt.a.free(turn.ids);
    const cap: usize = @as(usize, rt.max_ctx) -| 256;
    if (turn.ids.len == 0 or turn.ids.len > cap) return error.PromptTooLong;

    switch (turn.action) {
        .reuse_live => {},
        .restore => ckpt.restore(rt.eng, &rt.ring.slots.items[turn.checkpoint_index.?]) catch {
            invalidateTurn(rt);
            return error.SnapshotRestoreFailed;
        },
        .rebuild => rt.eng.reset(),
    }
    errdefer invalidateTurn(rt);
    const start = if (turn.action == .rebuild) 0 else turn.resume_pos;
    stats.prompt_tokens = @intCast(turn.ids.len);
    stats.reused_tokens = @intCast(start);
    stats.cache_hit = turn.action;
    const t_prefill0 = nowNs();
    var next_tok = try prefill.feed(rt.eng, turn.ids, start, &rt.stop);
    const t_prefilled = nowNs();
    capture(rt, false);

    const eos_im_end = rt.tokenizer.specialTokenId("<|im_end|>");
    const eos_eot = rt.tokenizer.specialTokenId("<|endoftext|>");
    var generated: std.ArrayList(u32) = .empty;
    defer generated.deinit(rt.a);
    var emitted: usize = 0;
    var steps: usize = 0;
    while (steps < max_new) : (steps += 1) {
        if (rt.stop.load(.acquire)) break;
        if (eos_im_end) |e| if (next_tok == e) break;
        if (eos_eot) |e| if (next_tok == e) break;
        try generated.append(rt.a, next_tok);
        const decoded = try rt.tokenizer.decode(rt.a, generated.items, true);
        defer rt.a.free(decoded);
        if (stats.ttft_ms == 0) stats.ttft_ms = @as(f64, @floatFromInt(nowNs() - t0)) / 1_000_000.0;
        if (cb) |piece| {
            if (decoded.len > emitted) {
                if (piece(user, decoded[emitted..].ptr, decoded.len - emitted) != 0) {
                    rt.stop.store(true, .release);
                    break;
                }
                emitted = decoded.len;
            }
        }
        if (steps + 1 == max_new) break;
        if (rt.eng.pos + 1 >= rt.eng.MAX_CTX) break;
        next_tok = try rt.eng.step(next_tok, true);
    }

    const reply = try rt.tokenizer.decode(rt.a, generated.items, true);
    defer rt.a.free(reply);
    try appendAssistant(rt, user_json, reply);
    var closed_hist = try chat_render.renderLoaded(rt.a, &rt.loaded, rt.history_json.items, false);
    defer closed_hist.deinit(rt.a);
    rt.said.clearRetainingCapacity();
    try rt.said.appendSlice(rt.a, closed_hist.s);
    rt.stream.clearRetainingCapacity();
    try rt.stream.appendSlice(rt.a, turn.ids);
    try rt.stream.appendSlice(rt.a, generated.items);
    if (rt.eng.stepped_len < rt.stream.items.len) {
        const rest = rt.stream.items[rt.eng.stepped_len..];
        if (rest.len > 1) try prefill.feedNoLogits(rt.eng, rest[0 .. rest.len - 1], &rt.stop);
        if (rest.len > 0) _ = try rt.eng.step(rest[rest.len - 1], false);
    }
    var close_ids: []u32 = &.{};
    defer if (close_ids.len != 0) rt.a.free(close_ids);
    if (closed_hist.s.len > 0) {
        const tail = try rt.tokenizer.encode(rt.a, "<|im_end|>\n");
        close_ids = tail;
        try prefill.feedNoLogits(rt.eng, close_ids, &rt.stop);
        try rt.stream.appendSlice(rt.a, close_ids);
    }
    capture(rt, false);
    const t_done = nowNs();
    const prefill_ms = (t_prefilled - t_prefill0) / 1_000_000;
    const fed = turn.ids.len - start;
    stats.prefill_tps = if (prefill_ms > 0) @as(f64, @floatFromInt(fed)) * 1000.0 / @as(f64, @floatFromInt(prefill_ms)) else 0;
    const dec_ms = (t_done - t_prefilled) / 1_000_000;
    stats.decode_tps = if (generated.items.len > 1 and dec_ms > 0) @as(f64, @floatFromInt(generated.items.len - 1)) * 1000.0 / @as(f64, @floatFromInt(dec_ms)) else 0;
    stats.context_tokens = rt.eng.stepped_len;
    stats.snapshot_count = @intCast(rt.ring.slots.items.len);
    stats.snapshot_bytes = rt.ring.used;
    stats.expert_hits = rt.eng.ec.hits;
    stats.expert_misses = rt.eng.ec.misses;
    _ = overflow.default_policy;
}
