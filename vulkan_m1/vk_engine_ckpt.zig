const std = @import("std");
const engine_mod = @import("vk_engine.zig");
const snap = @import("vk_snapshot.zig");

const c_wait = struct {
    extern "c" fn tf_vk_l0_wait(ctx: *anyopaque) c_int;
};

fn kvRowBytes(eng: *const engine_mod.VkQwen4Engine) usize {
    return @as(usize, eng.NKV) * @as(usize, eng.HD) * 2;
}

fn gdnBytes(eng: *const engine_mod.VkQwen4Engine) usize {
    var n: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_conv) |b| n += b.len;
        if (ls.b_state) |b| n += b.len;
    }
    return n;
}

fn kvBytes(eng: *const engine_mod.VkQwen4Engine, pos: u32) usize {
    const row = kvRowBytes(eng);
    var layers: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_kc != null) layers += 1;
    }
    return layers * 2 * @as(usize, pos) * row;
}

fn mtpBytes(eng: *const engine_mod.VkQwen4Engine) usize {
    const ms = eng.mtp orelse return 0;
    const rows = @as(usize, eng.mtp_pos) * kvRowBytes(eng) * 2;
    return rows + ms.b_saved_h.len;
}

pub fn capture(a: std.mem.Allocator, eng: *engine_mod.VkQwen4Engine, pinned: bool) !snap.Snapshot {
    if (c_wait.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
    const n = try snap.steppedCopyLen(eng.stepped_len, eng.stepped_ids.len);
    const ids = try a.alloc(u32, n);
    errdefer a.free(ids);
    @memcpy(ids, eng.stepped_ids[0..n]);

    const gdn = try a.alloc(u8, gdnBytes(eng));
    errdefer a.free(gdn);
    var go: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_conv) |b| {
            @memcpy(gdn[go..][0..b.len], b.ptr[0..b.len]);
            go += b.len;
        }
        if (ls.b_state) |b| {
            @memcpy(gdn[go..][0..b.len], b.ptr[0..b.len]);
            go += b.len;
        }
    }

    const kv = try a.alloc(u8, kvBytes(eng, @intCast(n)));
    errdefer a.free(kv);
    const row = kvRowBytes(eng);
    const take = @as(usize, n) * row;
    var ko: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_kc) |b| {
            if (take > b.len) return error.BadSnapshot;
            @memcpy(kv[ko..][0..take], b.ptr[0..take]);
            ko += take;
        }
        if (ls.b_vc) |b| {
            if (take > b.len) return error.BadSnapshot;
            @memcpy(kv[ko..][0..take], b.ptr[0..take]);
            ko += take;
        }
    }

    const ple = try a.dupe(u8, eng.b_ple_tail.ptr[0..eng.b_ple_tail.len]);
    errdefer a.free(ple);

    const mtp_n = mtpBytes(eng);
    const mtp = try a.alloc(u8, mtp_n);
    errdefer a.free(mtp);
    if (eng.mtp) |ms| {
        const mt = @as(usize, eng.mtp_pos) * row;
        if (mt > ms.b_kc.len or mt > ms.b_vc.len) return error.BadSnapshot;
        @memcpy(mtp[0..mt], ms.b_kc.ptr[0..mt]);
        @memcpy(mtp[mt..][0..mt], ms.b_vc.ptr[0..mt]);
        @memcpy(mtp[mt * 2 ..][0..ms.b_saved_h.len], ms.b_saved_h.ptr[0..ms.b_saved_h.len]);
    }

    return .{
        .ids = ids,
        .pos = eng.pos,
        .cur_bank = eng.cur_bank,
        .mtp_pos = eng.mtp_pos,
        .ple_tail_toks = eng.ple_tail_toks,
        .gdn = gdn,
        .kv = kv,
        .ple_tail = ple,
        .mtp = mtp,
        .pinned = pinned,
    };
}

pub fn restore(eng: *engine_mod.VkQwen4Engine, s: *const snap.Snapshot) !void {
    if (c_wait.tf_vk_l0_wait(eng.vk) != 0) return error.VkSubmitFailed;
    if (s.ids.len > eng.stepped_ids.len or s.pos != s.ids.len) return error.BadSnapshot;
    var go: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_conv) |b| {
            if (go + b.len > s.gdn.len) return error.BadSnapshot;
            @memcpy(b.ptr[0..b.len], s.gdn[go..][0..b.len]);
            go += b.len;
        }
        if (ls.b_state) |b| {
            if (go + b.len > s.gdn.len) return error.BadSnapshot;
            @memcpy(b.ptr[0..b.len], s.gdn[go..][0..b.len]);
            go += b.len;
        }
    }
    const row = kvRowBytes(eng);
    const take = @as(usize, s.pos) * row;
    var ko: usize = 0;
    for (eng.layers) |ls| {
        if (ls.b_kc) |b| {
            if (ko + take > s.kv.len or take > b.len) return error.BadSnapshot;
            @memcpy(b.ptr[0..take], s.kv[ko..][0..take]);
            ko += take;
        }
        if (ls.b_vc) |b| {
            if (ko + take > s.kv.len or take > b.len) return error.BadSnapshot;
            @memcpy(b.ptr[0..take], s.kv[ko..][0..take]);
            ko += take;
        }
    }
    if (s.ple_tail.len != eng.b_ple_tail.len) return error.BadSnapshot;
    @memcpy(eng.b_ple_tail.ptr[0..eng.b_ple_tail.len], s.ple_tail);
    if (eng.mtp) |ms| {
        const mt = @as(usize, s.mtp_pos) * row;
        if (s.mtp.len < mt * 2 + ms.b_saved_h.len) return error.BadSnapshot;
        if (mt > ms.b_kc.len or mt > ms.b_vc.len) return error.BadSnapshot;
        @memcpy(ms.b_kc.ptr[0..mt], s.mtp[0..mt]);
        @memcpy(ms.b_vc.ptr[0..mt], s.mtp[mt..][0..mt]);
        @memcpy(ms.b_saved_h.ptr[0..ms.b_saved_h.len], s.mtp[mt * 2 ..][0..ms.b_saved_h.len]);
    }
    @memcpy(eng.stepped_ids[0..s.ids.len], s.ids);
    eng.stepped_len = @intCast(s.ids.len);
    eng.pos = s.pos;
    eng.cur_bank = s.cur_bank;
    eng.mtp_pos = s.mtp_pos;
    eng.ple_tail_toks = s.ple_tail_toks;
}

pub fn invalidate(eng: *engine_mod.VkQwen4Engine) void {
    eng.stepped_len = 0;
    eng.reset();
}
