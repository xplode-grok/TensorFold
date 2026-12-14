#!/bin/sh
# Host prefix study: fetch the Qwen4 tokenizer (Apache-2.0) and replay the Android render.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ZIG=${ZIG:-zig}
REV=b5e5f103d0413640b83981af5b9cb932fd0e6d53
REPO=https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/$REV
DEST=${TF_VK_TOKENIZER_DIR:-$ROOT/vulkan_m1/out/qwen4-tokenizer}
mkdir -p "$DEST/tokenizer-compat"
if [ ! -s "$DEST/tokenizer.json" ] || [ ! -s "$DEST/tokenizer-compat/chat_template.jinja" ] || [ ! -s "$DEST/tokenizer_config.json" ]; then
  echo "fetch RadixArk/Qwen4-35B-A3B-NVFP4@$REV"
  curl -fsSL -o "$DEST/tokenizer_config.json" "$REPO/tokenizer_config.json"
  curl -fsSL -o "$DEST/tokenizer-compat/chat_template.jinja" "$REPO/tokenizer-compat/chat_template.jinja"
  curl -fsSL -o "$DEST/tokenizer-compat/tokenizer.json" "$REPO/tokenizer-compat/tokenizer.json"
  cp -f "$DEST/tokenizer-compat/tokenizer.json" "$DEST/tokenizer.json"
fi
ver=$("$ZIG" version)
if [ "$ver" != "0.17.0" ]; then
  echo "ZIG reports $ver; this tree pins 0.17.0" >&2
  exit 1
fi
"$ZIG" test "$ROOT/vulkan_m1/vk_prefix_match.zig"
"$ZIG" test -lc "$ROOT/vulkan_m1/vk_chat_baseline.zig"
mkdir -p "$ROOT/vulkan_m1/out"
"$ZIG" build-exe -O ReleaseSafe \
  --dep tokenizer --dep template \
  -Mroot="$ROOT/vulkan_m1/prefix_roundtrip.zig" \
  --dep checkpoint_eos \
  -Mtokenizer="$ROOT/zig/src/core/tokenizer/tokenizer.zig" \
  -Mcheckpoint_eos="$ROOT/zig/src/core/tokenizer/eos.zig" \
  -Mtemplate="$ROOT/zig/src/core/template/template.zig" \
  -femit-bin="$ROOT/vulkan_m1/out/prefix_roundtrip"
"$ROOT/vulkan_m1/out/prefix_roundtrip" "$DEST"
