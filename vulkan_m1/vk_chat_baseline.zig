const std = @import("std");
const prefix = @import("vk_prefix_match.zig");
const baseline_options = @import("baseline_options");

// Opt-in per-turn record. Release builds omit it unless the build sets allow.
pub const Sample = struct {
    turn: u32,
    prompt_tokens: usize,
    tokens_reused: usize,
    tokens_prefilled: usize,
    reset: bool,
    reason: prefix.Reason,
    extension: prefix.Extension = .none,
    mismatch_pos: ?usize = null,
    lcp: usize = 0,
    ttft_ms: ?f64 = null,
    prefill_tps: ?f64 = null,
    decode_tps: ?f64 = null,
    expert_hits: ?u64 = null,
    expert_misses: ?u64 = null,
    expert_loads: ?u64 = null,
    peak_rss_kb: ?u64 = null,
    err_name: ?[]const u8 = null,
    gate_disagrees: bool = false,
};

const State = struct {
    on: bool = false,
    emitted: bool = false,
    t_req: u64 = 0,
    turn: u32 = 0,
    settings_changed: bool = false,
    prompt_tokens: usize = 0,
    decision: prefix.Decision = .{ .reuse = false, .reset = false, .reason = .cold },
    saw_gate: bool = false,
    hits0: u64 = 0,
    misses0: u64 = 0,
    loads0: u64 = 0,
    early_err: ?[]const u8 = null,
};

// Process-wide and not thread-safe. The chat ABI runs one call at a time.
var depth: u32 = 0;
var st: State = .{};

pub fn enabled() bool {
    if (!baseline_options.allow) return false;
    const v = std.c.getenv("TF_VK_BASELINE") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub fn active() bool {
    return st.on;
}

pub fn enter() void {
    if (depth == 0) {
        const on = enabled();
        const turn = st.turn;
        st = .{ .on = on, .turn = turn };
        if (on) st.t_req = nowNs();
    }
    depth += 1;
}

pub fn leave() void {
    if (depth == 0) return;
    depth -= 1;
    if (depth == 0) {
        const turn = st.turn;
        st = .{ .turn = turn };
    }
}

pub fn noteSettingsChanged() void {
    if (st.on) st.settings_changed = true;
}

pub fn notePrompt(n: usize) void {
    if (st.on) st.prompt_tokens = n;
}

pub fn observeGate(g: prefix.Gate, hits: u64, misses: u64, loads: u64) void {
    if (!st.on) return;
    st.prompt_tokens = g.ids.len;
    st.decision = prefix.decide(g);
    st.saw_gate = true;
    st.hits0 = hits;
    st.misses0 = misses;
    st.loads0 = loads;
}

pub fn finish(reused: usize, prefilled: usize, took_reuse: bool, t_first: u64, prefill_tps: f64, decode_tps: f64, hits: u64, misses: u64, loads: u64) void {
    if (!st.on or st.emitted) return;
    var sample = baseSample();
    sample.tokens_reused = reused;
    sample.tokens_prefilled = prefilled;
    sample.reset = !took_reuse;
    if (st.saw_gate) {
        sample.reason = st.decision.reason;
        sample.extension = st.decision.extension;
        sample.mismatch_pos = st.decision.mismatch_pos;
        sample.lcp = st.decision.lcp;
        sample.gate_disagrees = st.decision.reuse != took_reuse;
    }
    if (t_first != 0 and t_first >= st.t_req) sample.ttft_ms = nsToMs(t_first - st.t_req);
    sample.prefill_tps = prefill_tps;
    sample.decode_tps = decode_tps;
    sample.expert_hits = hits -| st.hits0;
    sample.expert_misses = misses -| st.misses0;
    sample.expert_loads = loads -| st.loads0;
    sample.peak_rss_kb = peakRssKb();
    emit(sample);
}

pub fn fail(err_name: []const u8, did_reset: bool) void {
    if (!st.on or st.emitted) return;
    var sample = baseSample();
    sample.reset = did_reset;
    sample.err_name = err_name;
    if (std.mem.eql(u8, err_name, "PromptTooLong") or std.mem.eql(u8, err_name, "ContextOverflow")) {
        sample.reason = .overflow;
    } else if (st.saw_gate) {
        sample.reason = st.decision.reason;
        sample.extension = st.decision.extension;
        sample.mismatch_pos = st.decision.mismatch_pos;
        sample.lcp = st.decision.lcp;
    } else {
        sample.reason = .failed;
    }
    sample.peak_rss_kb = peakRssKb();
    emit(sample);
}

fn baseSample() Sample {
    return .{
        .turn = st.turn + 1,
        .prompt_tokens = st.prompt_tokens,
        .tokens_reused = 0,
        .tokens_prefilled = 0,
        .reset = false,
        .reason = .cold,
    };
}

fn baselineFdOk(fd: std.c.fd_t) bool {
    var stx: std.os.linux.Statx = std.mem.zeroes(std.os.linux.Statx);
    const rc = std.os.linux.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true }, &stx);
    const signed: isize = @bitCast(rc);
    if (signed < 0 or !stx.mask.TYPE) return false;
    if (!std.os.linux.S.ISREG(@as(std.os.linux.mode_t, stx.mode))) return false;
    return std.c.fchmod(fd, @as(std.c.mode_t, 0o600)) == 0;
}

fn emit(sample: Sample) void {
    var buf: [1536]u8 = undefined;
    const line = formatSample(&buf, sample) orelse {
        std.debug.print("VK_BASELINE_JSON_ERROR format\n", .{});
        st.emitted = true;
        return;
    };
    st.turn += 1;
    st.emitted = true;
    const path_c = std.c.getenv("TF_VK_BASELINE_JSONL") orelse {
        std.debug.print("VK_BASELINE_JSON {s}\n", .{line});
        return;
    };
    const path = std.mem.span(path_c);
    if (path.len == 0) {
        std.debug.print("VK_BASELINE_JSON {s}\n", .{line});
        return;
    }
    if (path[0] != '/') {
        std.debug.print("VK_BASELINE_JSON_ERROR path\n", .{});
        return;
    }
    // O_NOFOLLOW only covers the final component; a symlink in a parent directory is still followed.
    const fd = std.c.open(path_c, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .APPEND = true,
        .NOFOLLOW = true,
        .CLOEXEC = true,
    }, @as(std.c.mode_t, 0o600));
    if (fd < 0) {
        std.debug.print("VK_BASELINE_JSON_ERROR open\n", .{});
        return;
    }
    defer _ = std.c.close(fd);
    if (!baselineFdOk(fd)) {
        std.debug.print("VK_BASELINE_JSON_ERROR file\n", .{});
        return;
    }
    var off: usize = 0;
    var payload: [1600]u8 = undefined;
    if (line.len + 1 > payload.len) {
        std.debug.print("VK_BASELINE_JSON {s}\n", .{line});
        return;
    }
    @memcpy(payload[0..line.len], line);
    payload[line.len] = '\n';
    const bytes = payload[0 .. line.len + 1];
    while (off < bytes.len) {
        const n = std.c.write(fd, bytes[off..].ptr, bytes.len - off);
        if (n <= 0) {
            std.debug.print("VK_BASELINE_JSON {s}\n", .{line});
            return;
        }
        off += @intCast(n);
    }
}

pub fn formatSample(buf: []u8, s: Sample) ?[]const u8 {
    var w: std.Io.Writer = .fixed(buf);
    w.print("{{\"turn\":{d},\"prompt_tokens\":{d},\"tokens_reused\":{d},\"tokens_prefilled\":{d},\"reset\":{s},\"reset_reason\":\"{s}\",\"extension\":", .{
        s.turn,
        s.prompt_tokens,
        s.tokens_reused,
        s.tokens_prefilled,
        if (s.reset) "true" else "false",
        s.reason.name(),
    }) catch return null;
    if (s.extension.name()) |n| {
        w.print("\"{s}\"", .{n}) catch return null;
    } else {
        w.writeAll("null") catch return null;
    }
    w.writeAll(",\"mismatch_pos\":") catch return null;
    if (s.mismatch_pos) |p| {
        w.print("{d}", .{p}) catch return null;
    } else w.writeAll("null") catch return null;
    w.print(",\"lcp\":{d},\"ttft_ms\":", .{s.lcp}) catch return null;
    writeOptF(&w, s.ttft_ms) catch return null;
    w.writeAll(",\"prefill_tps\":") catch return null;
    writeOptF(&w, s.prefill_tps) catch return null;
    w.writeAll(",\"decode_tps\":") catch return null;
    writeOptF(&w, s.decode_tps) catch return null;
    w.writeAll(",\"expert_hits\":") catch return null;
    writeOptU(&w, s.expert_hits) catch return null;
    w.writeAll(",\"expert_misses\":") catch return null;
    writeOptU(&w, s.expert_misses) catch return null;
    w.writeAll(",\"expert_loads\":") catch return null;
    writeOptU(&w, s.expert_loads) catch return null;
    w.writeAll(",\"flash_bytes\":null,\"peak_rss_kb\":") catch return null;
    writeOptU(&w, s.peak_rss_kb) catch return null;
    w.writeAll(",\"error\":") catch return null;
    if (s.err_name) |name| {
        w.writeAll("\"") catch return null;
        for (name) |c| {
            if ((c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '_') {
                w.writeByte(c) catch return null;
            }
        }
        w.writeAll("\"") catch return null;
    } else w.writeAll("null") catch return null;
    w.print(",\"gate_disagrees\":{s}}}", .{if (s.gate_disagrees) "true" else "false"}) catch return null;
    return w.buffered();
}

fn writeOptF(w: *std.Io.Writer, v: ?f64) !void {
    if (v) |x| try w.print("{d:.3}", .{x}) else try w.writeAll("null");
}

fn writeOptU(w: *std.Io.Writer, v: ?u64) !void {
    if (v) |x| try w.print("{d}", .{x}) else try w.writeAll("null");
}

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1_000_000.0;
}

pub fn parseVmHwmKb(text: []const u8) ?u64 {
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line| {
        if (!std.mem.startsWith(u8, line, "VmHWM:")) continue;
        var n: u64 = 0;
        var saw = false;
        for (line) |c| {
            if (c >= '0' and c <= '9') {
                saw = true;
                n = n * 10 + (c - '0');
            } else if (saw) break;
        }
        return if (saw) n else null;
    }
    return null;
}

pub fn peakRssKb() ?u64 {
    const fd = std.c.open("/proc/self/status", .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return null;
    return parseVmHwmKb(buf[0..@intCast(n)]);
}

test "json line carries the per-turn fields" {
    var buf: [1536]u8 = undefined;
    const line = formatSample(&buf, .{
        .turn = 3,
        .prompt_tokens = 40,
        .tokens_reused = 12,
        .tokens_prefilled = 28,
        .reset = true,
        .reason = .mismatch,
        .mismatch_pos = 12,
        .lcp = 12,
        .ttft_ms = 15.5,
        .prefill_tps = 9.25,
        .decode_tps = 21,
        .expert_hits = 4,
        .expert_misses = 1,
        .expert_loads = 1,
        .peak_rss_kb = 99,
        .err_name = null,
    }) orelse return error.Format;
    const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line, .{});
    defer parsed.deinit();
    const o = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 3), o.get("turn").?.integer);
    try std.testing.expectEqual(@as(i64, 40), o.get("prompt_tokens").?.integer);
    try std.testing.expectEqual(@as(i64, 12), o.get("tokens_reused").?.integer);
    try std.testing.expectEqual(@as(i64, 28), o.get("tokens_prefilled").?.integer);
    try std.testing.expect(o.get("reset").?.bool);
    try std.testing.expectEqualStrings("mismatch", o.get("reset_reason").?.string);
    try std.testing.expectEqual(@as(i64, 12), o.get("mismatch_pos").?.integer);
    try std.testing.expect(o.get("flash_bytes").? == .null);
    try std.testing.expectEqual(@as(i64, 99), o.get("peak_rss_kb").?.integer);
    try std.testing.expect(o.get("error").? == .null);
    try std.testing.expect(o.get("extension").? == .null);
}

test "baseline jsonl fd must be a regular file forced to 0600" {
    const path = "/tmp/tf-baseline-jsonl-reg";
    _ = std.c.unlink(path);
    const fd = std.c.open(path, .{
        .ACCMODE = .WRONLY,
        .CREAT = true,
        .TRUNC = true,
        .CLOEXEC = true,
        .NOFOLLOW = true,
    }, @as(std.c.mode_t, 0o644));
    try std.testing.expect(fd >= 0);
    defer _ = std.c.close(fd);
    defer _ = std.c.unlink(path);
    try std.testing.expect(baselineFdOk(fd));
    var stx: std.os.linux.Statx = std.mem.zeroes(std.os.linux.Statx);
    const rc = std.os.linux.statx(fd, "", std.os.linux.AT.EMPTY_PATH, .{ .TYPE = true, .MODE = true }, &stx);
    try std.testing.expect(@as(isize, @bitCast(rc)) >= 0);
    try std.testing.expectEqual(@as(u16, 0o600), stx.mode & 0o777);
    const dir = std.c.open("/tmp", .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    try std.testing.expect(dir >= 0);
    defer _ = std.c.close(dir);
    try std.testing.expect(!baselineFdOk(dir));
}

test "vmhwm parser reads the kilobyte field" {
    const text = "Name:\tzig\nVmRSS:\t  100 kB\nVmHWM:\t  43210 kB\nVmData:\t  1 kB\n";
    try std.testing.expectEqual(@as(?u64, 43210), parseVmHwmKb(text));
    try std.testing.expectEqual(@as(?u64, null), parseVmHwmKb("VmRSS:\t 1 kB\n"));
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

test "baseline env is exactly 1 and release builds ignore it" {
    _ = unsetenv("TF_VK_BASELINE");
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "0", 1));
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "", 1));
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "10", 1));
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "12", 1));
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "1 ", 1));
    try std.testing.expect(!enabled());
    try std.testing.expectEqual(@as(c_int, 0), setenv("TF_VK_BASELINE", "1", 1));
    try std.testing.expectEqual(baseline_options.allow, enabled());
    _ = unsetenv("TF_VK_BASELINE");
    try std.testing.expect(!enabled());
}
