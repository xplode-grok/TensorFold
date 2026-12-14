# Android prefix-reuse baseline

This is a measurement harness for the Vulkan chat path on `android-0.4.3`. It does not change when `reset()` runs, which tokens are prefilled, or which tokens are decoded. A later phase would add a session API; this one only records the current behavior and measures, on the host, how often the strict token-prefix check would fail.

## What the engine does today

Each call to `tf_vk_chat_generate_messages` renders the whole messages JSON and tokenizes it again. The process keeps one engine. The new token ids are reused only when all of the following hold:

- `TF_VK_DISABLE_PREFIX_REUSE` is not `1`
- the engine already stepped at least one token
- the new id list is strictly longer
- the new ids match `stepped_ids` on that prefix
- if the MTP head is on, `mtp_pos + 1` equals that prefix length

Otherwise `reset()` runs and the turn prefills from the first token. The check is in `vulkan_m1/vk_android_chat.zig`. It is the same boolean as before this harness. The harness reads it; it does not replace it.

`stepped_ids` receives every prompt token and every generated token except the last one. `<|im_end|>` stops the loop before it is appended, so it is not stepped. The next turn's assistant text is `decode` of the generated ids with special tokens skipped, then the template trims that text.

## Default path

`TF_VK_BASELINE` is off unless the value is exactly `1`. `10`, `12`, and `1 ` do not enable it. ReleaseFast and ReleaseSmall compile the recorder out, so a release library cannot turn it on with the environment variable. `build_android_lib.sh` writes that option: the default is off, and `TF_VK_BUILD_BASELINE=1` compiles it in for a measurement build. Debug and ReleaseSafe host tests keep the env switch. Unset or any other value does not open a file, does not print `VK_BASELINE_JSON`, and does not read expert-cache counters.

The reuse branch is still this statement:

```zig
if (!disable_reuse and prev_len > 0 and ids.len > prev_len and std.mem.eql(u32, ids[0..prev_len], eng.stepped_ids[0..prev_len]) and (!eng.has_mtp or eng.mtp_pos + 1 == prev_len)) {
```

`reset()` is still the `else` branch. `vk_prefix_match.decide` is called only when the flag is on, to name the reason. A unit test checks that `decide().reuse` matches that boolean. When the flag is on, the JSON field `gate_disagrees` is true if the two ever differ.

One `getenv` of `TF_VK_BASELINE` runs on entry either way. It does not change token ids.

## JSONL fields

One object per turn, when the flag is on and the build includes the recorder. `TF_VK_BASELINE_JSONL` must be an absolute path. The file is opened with `O_NOFOLLOW` and `O_CLOEXEC`. `O_NOFOLLOW` applies only to the final path component: a symlink in a parent directory is still followed, so the parents must already be the app's own directories. After the open, the fd is checked with `statx` and refused unless it is a regular file, then `fchmod` forces mode 0600 even if the file already existed. Put it in the app's private directory, not on shared storage. A relative path, a non-regular file, or a failed open prints `VK_BASELINE_JSON_ERROR` and does not write the record. If the variable is unset or empty, the line is printed as `VK_BASELINE_JSON` followed by the object, which is what logcat shows for a device process.

The JSONL is conversation-shape metadata: turn length, how much of the prompt was reused, and where a prefix diverged. Keep it out of uploads, bug reports, and backups.

| Field | Meaning |
|---|---|
| `turn` | 1-based count of recorded turns in this process |
| `prompt_tokens` | Token ids in this turn's rendered prompt |
| `tokens_reused` | Prefix length that skipped prefill (`prefix_reused` in `VK_CHAT_PROFILE`) |
| `tokens_prefilled` | `prompt_tokens - tokens_reused` |
| `reset` | True when `reset()` ran for this turn |
| `reset_reason` | `none`, `cold`, `disabled`, `settings_change`, `extension_failure`, `mismatch`, `overflow`, or `error` |
| `extension` | `not_longer` or `mtp_pos` when the reason is `extension_failure`; otherwise null |
| `mismatch_pos` | First index that differs, when there is one |
| `lcp` | Length of the shared id prefix |
| `ttft_ms` | Request entry to the first callback, milliseconds |
| `prefill_tps`, `decode_tps` | Same formulas as `VK_CHAT_PROFILE` and `VK_CHAT_DONE` |
| `expert_hits`, `expert_misses`, `expert_loads` | Deltas of `ExpertCache` for the turn. `loads` counts expert reads from flash |
| `flash_bytes` | Always null. The cache counts reads, not bytes |
| `peak_rss_kb` | `VmHWM` from `/proc/self/status`, or null if that file cannot be read |
| `error` | Zig error name when the turn failed |
| `gate_disagrees` | True only if the recorder and the live branch disagreed |

`cold` is the first turn, or any turn whose engine has `stepped_len == 0`. `settings_change` is a rebuild of the engine (model directory, `TF_VK_MAX_CTX`, expert bits, HMX, prefill chunk, or cache size). `overflow` is `PromptTooLong` or `ContextOverflow`, which also `reset()` when an engine is already cached. `disabled` is `TF_VK_DISABLE_PREFIX_REUSE=1`.

## Host round-trip study

No GPU and no checkpoint. The study loads the real tokenizer and chat template, renders with the same function as the ABI (`enable_thinking` false, tools argument null), and applies `decide` with MTP off.

Sampled reply ids are modeled three ways:

- **in-context**: the token ids of that reply inside a render of the assistant message, which is what a re-encode of the stored text produces when the text round-trips
- **isolated**: `encode` of the reply text on its own
- **adversarial**: a leading space token, an inserted `<think>` special id, or one token split into per-character ids that decode to the same text

The last sampled id is not stepped. Stored assistant text is `decode` with specials skipped. The next turn renders the whole chat again.

The trim scenario keeps a leading system message, drops the oldest other message, and never drops the last message, repeating until the rendered prompt is at most 1792 tokens. 1792 is the default prompt cap (`TF_VK_MAX_CTX` 2048 minus 256). That is the shape of the app's oldest-turn trim, not a copy of the app. MTP's `mtp_pos + 1 == prev_len` clause is not executed here; a device with the MTP file can still reset on a prefix that this study would accept.

### Run

Zig 0.17.0 (`ZIG` if `zig` is not that version). The script downloads the Apache-2.0 tokenizer from `RadixArk/Qwen4-35B-A3B-NVFP4` at `b5e5f103d0413640b83981af5b9cb932fd0e6d53` into `vulkan_m1/out/qwen4-tokenizer` (gitignored) over HTTPS only, then checks sha256 and stops if a file does not match: `tokenizer_config.json` `905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15`, `chat_template.jinja` `33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0`, `tokenizer.json` `acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e`. The model repo stores `tokenizer.json` under `tokenizer-compat/`; the script also copies it to the directory root, which is where `loadTokenizer` reads it. The template used is `tokenizer-compat/chat_template.jinja`.

```sh
sh vulkan_m1/prefix_roundtrip.sh
```

The script runs those tests, then the study.

### Results

Recorded by that script on this tree. A "miss" is a reset whose reason is not `cold`. Every scenario's first turn is cold. The rate is misses divided by all turns in the scenario, so one failed continuation in a two-turn chat is 0.500. Across scenarios: 51 turns, 17 cold, 34 continuations, 5 continuation misses.

| Scenario | Turns | Misses | Rate | First mismatch | What failed |
|---|---:|---:|---:|---:|---|
| chat12_canonical | 12 | 0 | 0.000 | | In-context replies: prose, code, Thai, emoji, a quoted double-space string |
| one_token | 3 | 0 | 0.000 | | One-token replies step nothing of the reply; the prompt prefix still matched |
| whitespace_trail | 3 | 0 | 0.000 | | Trailing newline, spaces, or tab were the unstepped last token; trim removed them |
| whitespace_lead | 2 | 1 | 0.500 | 27 | A leading space token was stepped; the template trims it, so the next ids differ at the reply |
| code_canonical | 2 | 0 | 0.000 | | |
| code_isolated | 2 | 0 | 0.000 | | `encode(reply)` matched the in-template continuation |
| thai_canonical | 2 | 0 | 0.000 | | |
| thai_isolated | 2 | 0 | 0.000 | | |
| emoji_canonical | 3 | 0 | 0.000 | | Including a family emoji |
| emoji_isolated | 3 | 0 | 0.000 | | |
| thinking_text | 2 | 0 | 0.000 | | Reply text contained `<think>...</think>` while `enable_thinking` is false |
| think_special | 2 | 1 | 0.500 | 27 | A `<think>` special id in the sampled stream is skipped by `decode`, so the next render lacks it |
| noncanonical_split | 2 | 1 | 0.500 | 35 | One code token was replaced by per-character ids with the same decoded text |
| tool_raw | 3 | 0 | 0.000 | | `<tool_call>` markup stored as assistant text, then a tool message, then the next user |
| tool_structured | 2 | 0 | 0.000 | | Structured `tool_calls` and both tool results in one later turn |
| tool_reorder | 3 | 1 | 0.333 | 90 | The next request inserts tool `c1`; the template sorts it before the already cached `c2` |
| trim_budget | 3 | 1 | 0.333 | 1604 | After dropping 2 oldest messages the prompt is not strictly longer. The ids still share 1604 tokens, then differ. The whole cache is reset |

Canonical in-context replies in this set did not break the check, including code, Thai, emoji, and think tags in the text. Isolated `encode` of those replies matched too: `</think>` is a special token, so the reply is its own segment. The check failed when the sampled ids were not that encoding (leading whitespace that was stepped, an inserted special, a character split), when tool results were reordered under a live cache, and when oldest turns were dropped. The trim miss is the one that matters for a long chat: the shared prefix was 1604 tokens, and the turn still refilled all 1620.

## Device benchmark

`vulkan_m1/baseline_bench.py` pushes `libtensorfold_vulkan.so` and `fold8-vk-baseline`, runs the fixed 12-turn workload in `vulkan_m1/baseline_workload.json` inside one process, pulls the JSONL, and prints median TTFT and reuse by turn index. `--model-dir` and `--remote-dir` must be absolute device paths. The script quotes every value it places in the remote shell. It does not delete fixed names in `/data/local/tmp`. It creates one directory, `/data/local/tmp/tf_baseline_<pid>_<random>` by default, pushes only into that directory, and after a push has succeeded removes that directory with `rm -rf`. `--keep` leaves it. `/data/local/tmp` is shared with other processes; do not leave the JSONL there.

`fold8-vk-baseline` is built by `vulkan_m1/build_android_lib.sh` next to `fold8-vk-chat`. It calls `tf_vk_chat_generate_messages` once per turn with the whole history, and appends the callback text as the assistant message. That is the same ABI the app uses. Replies are argmax; the chat ABI has no temperature argument.

One build, repeated:

```sh
python3 vulkan_m1/baseline_bench.py \
  --model-dir /path/on/device/model \
  --lib "$VK_OUT_DIR/libtensorfold_vulkan.so" \
  --bin "$VK_OUT_DIR/fold8-vk-baseline" \
  --reps 3 \
  --out vulkan_m1/out/baseline-device
```

Two builds use the mirrored ABBA order from `tools/perf_receipt.py` (`base`, `head`, `head`, `base`, repeated `--pairs` times). Each round is a new process, so turn 1 is cold every round. `--cooldown-s 300` is the pause to use when comparing speeds on a phone; the default is 0. This driver does not hash tokens or plant a seed control: the chat ABI does not take a seed, and the receipt script's server harness does not apply. The order is the part that applies.

```sh
python3 vulkan_m1/baseline_bench.py \
  --model-dir /path/on/device/model \
  --base-lib /path/base/libtensorfold_vulkan.so --base-bin /path/base/fold8-vk-baseline \
  --head-lib /path/head/libtensorfold_vulkan.so --head-bin /path/head/fold8-vk-baseline \
  --pairs 1 --cooldown-s 300
```

Host check, no device:

```sh
python3 vulkan_m1/baseline_bench.py --self-check
```

### What a device run needs

- `adb` and a phone with USB debugging. The engine was written for an Adreno 840 (Galaxy Z Fold8 class). Another GPU is untested.
- The Qwen4-35B-A3B NVFP4 checkpoint on the device, including `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja` or `tokenizer-compat/chat_template.jinja`.
- `libtensorfold_vulkan.so` and `fold8-vk-baseline` from `build_android_lib.sh` (Zig 0.17.0, NDK 27.2, `NDK_HOST_TAG=linux-x86_64` on Linux).
- Environment the run should measure, set in the shell the script already exports only `TF_VK_BASELINE`, `TF_VK_BASELINE_JSONL`, and `TF_VK_CHAT_MAX_TOKENS` (default 128). Add `TF_VK_CACHE_MB`, `TF_VK_MAX_CTX`, `TF_VK_MTP`, and `TF_VK_PREFILL_CHUNK` in the script's shell string if the run should match a phone profile. The script does not set them.
- Free space for the model. There is no phone and no checkpoint here, so this file has no device timings.

The Android library does link on a Linux host. `build_android_lib.sh` with Zig 0.17.0, NDK r27c (`NDK_HOST_TAG=linux-x86_64`), and API 28 produced `libtensorfold_vulkan.so`, `fold8-vk-chat`, and `fold8-vk-baseline` for aarch64. That build was not installed on a device and was not run.

`VK_CHAT_PROFILE` and `VK_CHAT_DONE` still print when the flag is off. The JSONL is the per-turn record to keep, and it must stay out of uploads and backups.

`TF_VK_PRINT_IDS` prints generated token ids and `TF_VK_LOGITS_SHA` prints a logits hash. Those flags are unchanged here. A later phase should gate them the same way as this recorder: exact `1`, and off in release builds unless the build opts in.
