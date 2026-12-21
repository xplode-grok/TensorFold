const std = @import("std");
const engine_mod = @import("vk_engine.zig");
const plan = @import("vk_prefix_plan.zig");
const snap = @import("vk_snapshot.zig");
const ckpt = @import("vk_engine_ckpt.zig");
const canon = @import("vk_canon.zig");

pub const State = struct {
    ring: snap.Ring,
    c0_ids: []u32 = &.{},

    pub fn init(a: std.mem.Allocator) State {
        return .{ .ring = snap.Ring.init(a, 768 << 20) };
    }

    pub fn deinit(s: *State, a: std.mem.Allocator) void {
        s.ring.deinit();
        if (s.c0_ids.len != 0) a.free(s.c0_ids);
    }

    pub fn clearLive(s: *State) void {
        s.ring.clear();
    }
};

pub const Decision = struct {
    prefill_start: usize,
    action: plan.Action,
};

pub fn canonicalJson(a: std.mem.Allocator, json: []const u8) ![]u8 {
    return canon.canonicalizeMessages(a, json);
}

pub fn decide(state: *State, eng: *engine_mod.VkQwen4Engine, ids: []const u32, disable: bool) !Decision {
    var views_buf: [32]plan.CheckpointView = undefined;
    const views = state.ring.views(&views_buf);
    const live_n = snap.steppedCopyLen(eng.stepped_len, eng.stepped_ids.len) catch {
        ckpt.invalidate(eng);
        return .{ .prefill_start = 0, .action = .rebuild };
    };
    const live = eng.stepped_ids[0..live_n];
    const p = plan.plan(live, ids, views, disable);
    switch (p.action) {
        .reuse_live => {
            if (eng.has_mtp and eng.mtp_pos + 1 != eng.stepped_len) {
                ckpt.invalidate(eng);
                return .{ .prefill_start = 0, .action = .rebuild };
            }
            return .{ .prefill_start = p.resume_pos, .action = .reuse_live };
        },
        .restore => {
            const slot = p.checkpoint_index.?;
            ckpt.restore(eng, &state.ring.slots.items[slot]) catch {
                ckpt.invalidate(eng);
                return .{ .prefill_start = 0, .action = .rebuild };
            };
            return .{ .prefill_start = p.resume_pos, .action = .restore };
        },
        .rebuild => {
            eng.reset();
            return .{ .prefill_start = 0, .action = .rebuild };
        },
    }
}

pub fn remember(a: std.mem.Allocator, state: *State, eng: *engine_mod.VkQwen4Engine, pinned: bool) void {
    if (eng.stepped_len == 0) return;
    const captured = ckpt.capture(a, eng, pinned) catch return;
    state.ring.put(captured) catch {};
}
