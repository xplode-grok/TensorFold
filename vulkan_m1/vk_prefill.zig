const std = @import("std");
const engine_mod = @import("vk_engine.zig");

pub fn feed(eng: *engine_mod.VkQwen4Engine, ids: []const u32, start: usize, stop: *const std.atomic.Value(bool)) !u32 {
    if (start >= ids.len) return error.EmptySuffix;
    if (eng.has_mtp and start > 0) try eng.mtpAbsorbSaved(ids[start]);
    var next_tok: u32 = 0;
    var last_stream_idx: u32 = 0;
    const chunk_max: usize = eng.prefillChunkTokens();
    var ck_i: usize = start;
    if (chunk_max > 0 and ids.len > start) {
        const n_new = ids.len - start;
        const body = if (eng.has_mtp) 2 * ((n_new - 1) / 2) else n_new - 1;
        const body_end = start + body;
        while (ck_i < body_end) {
            if (stop.load(.acquire)) return error.Stopped;
            const n = @min(chunk_max, body_end - ck_i);
            try eng.prefillChunk(ids[ck_i .. ck_i + n], ids[ck_i + n]);
            ck_i += n;
        }
    }
    if (eng.has_mtp) {
        var i: usize = ck_i;
        while (i < ids.len) {
            if (stop.load(.acquire)) return error.Stopped;
            if (i + 1 < ids.len) {
                const is_last = (i + 2 == ids.len);
                const pr = try eng.stepPair(ids[i], ids[i + 1], true, is_last);
                try eng.mtpAbsorb(0, ids[i + 1]);
                if (is_last) {
                    next_tok = pr.id1;
                    last_stream_idx = 1;
                } else try eng.mtpAbsorb(1, ids[i + 2]);
                i += 2;
            } else {
                const pr = try eng.stepPair(ids[i], ids[i], false, true);
                next_tok = pr.id0;
                last_stream_idx = 0;
                i += 1;
            }
        }
        eng.mtpSaveLastStreams(last_stream_idx);
    } else {
        for (ids[ck_i..], ck_i..) |pid, i| {
            if (stop.load(.acquire)) return error.Stopped;
            next_tok = try eng.step(pid, i + 1 == ids.len);
        }
    }
    return next_tok;
}

pub fn feedNoLogits(eng: *engine_mod.VkQwen4Engine, ids: []const u32, stop: *const std.atomic.Value(bool)) !void {
    for (ids) |pid| {
        if (stop.load(.acquire)) return error.Stopped;
        _ = try eng.step(pid, false);
    }
}
