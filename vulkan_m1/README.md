# Qwen4-35B on Android with Vulkan compute

A Vulkan compute engine for the Qwen4-35B-A3B NVFP4 checkpoint on Android phones. The dense weights of all 40
layers stay on the GPU; the routed experts are read from flash into a GPU cache as the router asks for them. It
builds into `libtensorfold_vulkan.so`, a C ABI library an app loads through JNI, and into three command-line
binaries for `adb shell`.

## Devices

Tested on the Samsung Galaxy Z Fold8 (Adreno 840, Vulkan 1.4). The Galaxy S26 Ultra is being measured. The
shaders were written for that GPU; others are untested.

## Files

| File | What it is |
|---|---|
| `vk_layer0.c`, `vk_layer0.h` | The Vulkan device, buffers, pipelines and submits, in C |
| `shaders/*.comp` | The GLSL compute shaders (`*_m2` run two token positions in one pass, `*q4*` read 4-bit dense weights) |
| `vk_engine.zig` | The model: loading, the expert cache and its reader threads, prefill, decode and the draft head |
| `vk_android_chat.zig` | The exported C ABI: chat template, tokenizer, prefix reuse between turns, token callback |
| `vk_session.zig`, `vk_session_rt.zig`, `vk_session_abi.zig` | Stateful session ABI (`tf_vk_open` / `tf_vk_chat`) with incremental prefill |
| `vk_snapshot.zig`, `vk_engine_ckpt.zig`, `vk_prefix_plan.zig` | Checkpoints, restore, and live/LCP reuse planning |
| `vk_chat_render.zig` | The chat-template render that ABI uses |
| `vk_chat_baseline.zig` | Optional per-turn JSONL (`TF_VK_BASELINE=1`) |
| `prefix_roundtrip.zig`, `baseline_bench.py` | Host prefix study and the on-device multi-turn driver. See [docs/android-baseline/BASELINE.md](../docs/android-baseline/BASELINE.md) |
| `tensor_bytes.zig` | Byte ranges of checkpoint tensors for the loaders |
| `model40_main.zig`, `layer0_main.zig` | Command-line test binaries: the whole model, and layer 0 against a CPU reference |
| `requant_mtp_nvfp4.py` | Makes the draft-head file (below) |
| `verify_gpu_refs.sh`, `gpu_reference_chats.json` | A three-turn chat whose logits must hash to the stored values |
| `verify_teacher.sh` | Per-step logits against a CPU reference run of the same token ids |
| `verify_prefill_chunk.sh` | Chunked (layer-major) prefill against the default prefill: same ids and logits hash, prefill speed |
| `power_ablation.sh` | Battery power while decoding, split into GPU work and flash reads |

The checkpoint is admitted by the repository's own Qwen4 reader (`zig/src/families/qwen4`), the prompt is built by
its chat template and tokenizer modules (`zig/src/core/template`, `zig/src/core/tokenizer`).

## Build

Zig 0.17.0 and an Android NDK with `glslc` (27.2 is the tested one). Every script takes its locations from the
environment and stops with a message when one is missing:

| Variable | Meaning |
|---|---|
| `ANDROID_NDK_HOME` | The NDK directory |
| `ZIG` | The Zig 0.17.0 executable |
| `VK_OUT_DIR` | Where the built files go |
| `NDK_HOST_TAG` | The NDK's host folder name, `darwin-x86_64` unless set (`linux-x86_64` on Linux) |

```sh
sh vulkan_m1/build_android_lib.sh   # libtensorfold_vulkan.so and fold8-vk-chat (API 28)
sh vulkan_m1/build_model40.sh       # fold8-vk-model40 (API 35)
sh vulkan_m1/build_layer0.sh        # fold8-vk-layer0 (API 35)
```

The compiled shaders are written to `vulkan_m1/shaders/spv/`, because the Zig sources embed them from there; Git
ignores that folder.

## The library

```c
typedef void (*tf_token_fn)(void *ctx, const uint8_t *utf8, size_t len);
int  tf_vk_chat_generate_messages(const char *model_dir, const uint8_t *messages_json, size_t len, tf_token_fn, void *ctx);
void tf_vk_chat_stop(void);
tf_vk_session *tf_vk_open(const char *model_dir, uint32_t context, const char *opts_json, tf_vk_stats *stats);
int  tf_vk_chat(tf_vk_session *, const uint8_t *text, size_t len, int max_new, float temperature, tf_vk_piece_fn, void *, tf_vk_stats *);
```

See [docs/android-session/P1.md](../docs/android-session/P1.md) for the session ABI. The four older exports are unchanged.

`messages_json` is a JSON array of `{"role", "content"}` objects. The callback receives the whole reply so far
each time, not the new piece. The call returns 0 when the reply is complete, -2 when Vulkan could not be opened or
its memory could not be allocated (so a caller can fall back to another engine) and 1 on any other error. The
library also exports `tf_chat_generate_messages`, `tf_chat_generate` and `tf_chat_stop`, which report every
error through the callback and never return -2.

The model folder holds the checkpoint's `config.json`, its safetensors shards, `tokenizer.json`,
`tokenizer_config.json` and `chat_template.jinja` (or `tokenizer-compat/chat_template.jinja`).

## The draft-head file

The checkpoint's draft head (`mtp.*`) stores its 256 experts in BF16. The engine reads them in the same 4-bit
NVFP4 packing as the model's own experts, from a file `requant_mtp_nvfp4.py` writes once on a computer (Python 3
with NumPy):

```sh
python3 vulkan_m1/requant_mtp_nvfp4.py <checkpoint_dir> [out.safetensors]
```

Without the second argument it writes `mtp_experts_nvfp4.safetensors` into the checkpoint folder. Copy it into
the model folder on the phone. When the file is there the engine drafts one token ahead and verifies two
positions a pass; when it is not, or with `TF_VK_MTP=0`, it decodes one token a pass.

## Environment variables

Read by the library (`vk_engine.zig`, `vk_android_chat.zig`):

| Variable | Meaning |
|---|---|
| `TF_VK_Q4` | 4-bit dense weights, on unless `0`. **A speed setting that changes the results**: `TF_VK_Q4=0` keeps the checkpoint's 8-bit dense weights |
| `TF_VK_Q4_LM` | `0` or `1`: 4-bit weights for the output head alone; follows `TF_VK_Q4` when unset |
| `TF_VK_MTP` | `0` turns the draft head off even when its file is present |
| `TF_VK_CACHE_MB` | Expert cache size in MB (256 to 4608); unset, it is sized from `/proc/meminfo` |
| `TF_VK_EVICT` | `lru` evicts the least recently used expert; the default weighs how often each was used |
| `TF_VK_IO_MODE` | `pread` reads experts through the page cache; the default is `O_DIRECT` |
| `TF_VK_IO_THREADS` | Expert reader threads, 1 to 16 (default 8) |
| `TF_VK_IO_CHUNKS` | Pieces each expert projection is read in, 1 or 2 (default 2) |
| `TF_VK_PF_MAX` | Two-position passes: limit of the next layer's read-ahead, 0 (off) to 8 (default 2) |
| `TF_VK_SPEC_TOPK` | One-position passes: router candidates the read-ahead looks at, up to 12 (default 8, 0 turns it off); it pauses while the phone reports thermal throttling |
| `TF_VK_SPEC_MAX` | One-position passes: experts read ahead a layer, up to 4 (default 2) |
| `TF_VK_SPEC_MARGIN` | One-position passes: the read-ahead's score margin (default 0.10) |
| `TF_VK_CHAT_MAX_TOKENS` | Longest reply in tokens, 1 to 1024 (default 256); `TF_CPU_CHAT_MAX_TOKENS` is read when it is unset |
| `TF_VK_DISABLE_PREFIX_REUSE` | `1` computes the whole conversation again each turn |
| `TF_VK_LOGITS_SHA` | `1` prints a hash of each turn's logits (`verify_gpu_refs.sh`) |
| `TF_VK_PREFILL_CHUNK` | Prompt tokens per layer-major prefill chunk, 2 to 512 (off when unset or 0); see below |
| `TF_VK_PRINT_IDS` | `1` prints each turn's generated token ids |
| `TF_VK_BASELINE` | Exactly `1` records one JSON object per chat turn. Any other text is off. ReleaseFast and ReleaseSmall omit the recorder unless the build sets `TF_VK_BUILD_BASELINE=1` |
| `TF_VK_BASELINE_JSONL` | Absolute path. Opened without following the final symlink, refused unless it is a regular file, then forced to mode 0600. `O_NOFOLLOW` does not cover a parent symlink. Use the app's private directory. Unset or empty prints `VK_BASELINE_JSON` (logcat). Conversation-shape metadata; do not upload or back it up |

Read by the command-line binaries alone (`model40_main.zig`):

| Variable | Meaning |
|---|---|
| `TF_VK_PROFILE` | `1` prints GPU timestamps per stage |
| `TF_VK_GDN_BD` | `1` adds a breakdown of the linear-attention layers to the profile |
| `TF_VK_TEACHER_IDS` | Comma-separated token ids to feed instead of the model's own choices (`verify_teacher.sh`) |
| `TF_VK_ROUTER_DUMP` | A file path that receives the router's choices of every step |
| `TF_VK_NO_SHA` | Set, it skips the hash of the logits |
| `TF_VK_M2` | `1` runs two positions a pass without the draft head |
| `TF_VK_M2_REJECT_EVERY` | Rejects every n-th two-position pass, to exercise the rollback |
| `TF_VK_PROBE_MTP2` | `1` adds a probe of a second drafted token to the two-position run |
| `TF_VK_PF_RECALL` | `1` counts how many read-ahead experts were then used |
| `TF_VK_PF_SHARED_ONLY` | `1` limits the two-position read-ahead to the experts predicted for both positions |
| `TF_VK_GPU_ONLY`, `TF_VK_IO_ONLY`, `TF_VK_IO_ONLY_MISSES`, `TF_VK_CADENCE_MS` | Run the GPU work or the flash reads alone at a fixed pace (`power_ablation.sh`) |
| `TF_VK_SIGTEST` | `1` installs an empty SIGUSR1 handler and reports the signals and retried reads at the end |

## Chunked prefill

By default the prompt is prefilled the way replies are decoded: one pass through all 40 layers per token (per
token pair with the draft head), and each pass reads the routed experts it picks from flash. With
`TF_VK_PREFILL_CHUNK=N` the prompt goes through the model a layer at a time, N tokens together:

1. The attention / linear-attention half of layer L runs for every token of the chunk in order (the recurrent
   state, the KV cache and the convolution banks advance token by token, as before), and each token's router picks
   and MLP inputs are kept.
2. The union of the chunk's picks for layer L is read once and pinned in the expert cache.
3. The expert MLP half of layer L runs for every token from its kept inputs.

Each token, or token pair with the draft head, runs the same kernels on the same inputs as the default path, so
the logits are bit-identical; only the expert reads change. The last prompt token (or pair) still goes through the
default path for its logits, and the draft head gets the same per-token updates. The chunk adds about 80 KB of
GPU buffers per token pair (about 2.7 MB at N=64) and needs an expert cache of at least 320 slots, else it stays off.

## Checks on a phone

The verify scripts need `adb`, and `ADB_SERIAL` plus either `MODEL_DIR` (the model folder on the phone) or
`ANDROID_PACKAGE` (then the folder is `/sdcard/Android/data/$ANDROID_PACKAGE/files/model`). Push the built
binaries and the library to `/data/local/tmp` first.

```sh
sh vulkan_m1/verify_gpu_refs.sh                      # three chat turns, TF_VK_Q4=0, against gpu_reference_chats.json
sh vulkan_m1/verify_teacher.sh <cpu_logits.bin> 192  # per-step logits against a CPU reference
sh vulkan_m1/verify_prefill_chunk.sh                 # TF_VK_PREFILL_CHUNK=64 against the default prefill
```

The stored hashes were taken on a Galaxy Z Fold8 with 8-bit dense weights. Another GPU or driver may round
differently and need its own reference.
