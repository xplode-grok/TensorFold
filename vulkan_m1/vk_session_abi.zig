const std = @import("std");
const rtmod = @import("vk_session_rt.zig");
const session = @import("vk_session.zig");
const plan = @import("vk_prefix_plan.zig");

const StatsC = extern struct {
    ttft_ms: f64,
    prompt_tokens: u32,
    reused_tokens: u32,
    context_tokens: u32,
    prefill_tps: f64,
    decode_tps: f64,
    cache_hit: ?[*:0]const u8,
    snapshot_count: u32,
    snapshot_bytes: u64,
    expert_hits: u64,
    expert_misses: u64,
    peak_rss_kb: u64,
    error_name: ?[*:0]const u8,
};

fn fill(dst: ?*StatsC, src: session.Stats) void {
    const d = dst orelse return;
    d.ttft_ms = src.ttft_ms;
    d.prompt_tokens = src.prompt_tokens;
    d.reused_tokens = src.reused_tokens;
    d.context_tokens = src.context_tokens;
    d.prefill_tps = src.prefill_tps;
    d.decode_tps = src.decode_tps;
    d.cache_hit = switch (src.cache_hit) {
        .reuse_live => "live",
        .restore => "snapshot",
        .rebuild => "none",
    };
    d.snapshot_count = src.snapshot_count;
    d.snapshot_bytes = src.snapshot_bytes;
    d.expert_hits = src.expert_hits;
    d.expert_misses = src.expert_misses;
    d.peak_rss_kb = src.peak_rss_kb;
    d.error_name = if (src.error_name) |n| n.ptr else null;
}

fn parseCtx(opts_json: ?[*:0]const u8, fallback: u32) u32 {
    const raw = opts_json orelse return session.clampContext(fallback);
    const s = std.mem.span(raw);
    const key = "\"max_ctx\"";
    const at = std.mem.indexOf(u8, s, key) orelse return session.clampContext(fallback);
    var i = at + key.len;
    while (i < s.len and (s[i] == ' ' or s[i] == ':')) i += 1;
    const v = std.fmt.parseInt(u32, s[i..@min(s.len, i + 8)], 10) catch return session.clampContext(fallback);
    return session.clampContext(v);
}

export fn tf_vk_open(model_dir: ?[*:0]const u8, context: u32, opts_json: ?[*:0]const u8, stats: ?*StatsC) ?*rtmod.Runtime {
    const dir = model_dir orelse {
        fill(stats, .{ .error_name = "InvalidModelDir" });
        return null;
    };
    const a = std.heap.c_allocator;
    const ctx = parseCtx(opts_json, context);
    const rt = rtmod.Runtime.open(a, std.mem.span(dir), ctx, 768 << 20) catch |err| {
        var st = session.Stats{ .error_name = @errorName(err) };
        fill(stats, st);
        _ = &st;
        return null;
    };
    fill(stats, .{});
    return rt;
}

export fn tf_vk_chat(sess: ?*rtmod.Runtime, text: [*]const u8, len: usize, max_new: c_int, temperature: f32, piece_cb: ?rtmod.PieceFn, user: ?*anyopaque, stats: ?*StatsC) c_int {
    const rt = sess orelse return 1;
    var st = session.Stats{};
    rtmod.chat(rt, text[0..len], max_new, temperature, piece_cb, user, &st) catch |err| {
        st.error_name = @errorName(err);
        fill(stats, st);
        return 1;
    };
    fill(stats, st);
    return 0;
}

export fn tf_vk_reset(sess: ?*rtmod.Runtime) c_int {
    const rt = sess orelse return 1;
    rt.reset();
    return 0;
}

export fn tf_vk_close(sess: ?*rtmod.Runtime) void {
    const rt = sess orelse return;
    rt.close();
}

export fn tf_vk_session_stop(sess: ?*rtmod.Runtime) void {
    const rt = sess orelse return;
    rt.stop.store(true, .release);
}

comptime {
    _ = plan.Action;
}
