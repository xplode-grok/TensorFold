const builtin = @import("builtin");

// Debug and ReleaseSafe keep the env switch. ReleaseFast and ReleaseSmall leave it out.
pub const allow: bool = switch (builtin.mode) {
    .Debug, .ReleaseSafe => true,
    .ReleaseFast, .ReleaseSmall => false,
};
