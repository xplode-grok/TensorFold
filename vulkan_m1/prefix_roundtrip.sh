#!/bin/sh
# Host prefix study: fetch the Qwen4 tokenizer (Apache-2.0) and replay the Android render.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
ZIG=${ZIG:-zig}
REV=b5e5f103d0413640b83981af5b9cb932fd0e6d53
REPO=https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/resolve/$REV
SHA_CONFIG=905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15
SHA_TEMPLATE=33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
SHA_TOK=acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
DEST=${TF_VK_TOKENIZER_DIR:-$ROOT/vulkan_m1/out/qwen4-tokenizer}
mkdir -p "$DEST/tokenizer-compat"
fetch() {
  curl --proto '=https' --proto-redir '=https' -fsSL -o "$2" "$1"
}
verify() {
  got=$(sha256sum "$1" | awk '{print $1}')
  if [ "$got" != "$2" ]; then
    echo "sha256 mismatch for $1" >&2
    echo "expected $2" >&2
    echo "got      $got" >&2
    exit 1
  fi
}
ensure() {
  if [ ! -s "$2" ]; then
    echo "fetch $1"
    fetch "$1" "$2"
  fi
  verify "$2" "$3"
}
ensure "$REPO/tokenizer_config.json" "$DEST/tokenizer_config.json" "$SHA_CONFIG"
ensure "$REPO/tokenizer-compat/chat_template.jinja" "$DEST/tokenizer-compat/chat_template.jinja" "$SHA_TEMPLATE"
ensure "$REPO/tokenizer-compat/tokenizer.json" "$DEST/tokenizer-compat/tokenizer.json" "$SHA_TOK"
if [ ! -s "$DEST/tokenizer.json" ]; then
  cp -f "$DEST/tokenizer-compat/tokenizer.json" "$DEST/tokenizer.json"
fi
verify "$DEST/tokenizer.json" "$SHA_TOK"
ver=$("$ZIG" version)
if [ "$ver" != "0.17.0" ]; then
  echo "ZIG reports $ver; this tree pins 0.17.0" >&2
  exit 1
fi
"$ZIG" test "$ROOT/vulkan_m1/vk_prefix_match.zig"
"$ZIG" test -lc \
  --dep baseline_options \
  -Mroot="$ROOT/vulkan_m1/vk_chat_baseline.zig" \
  -Mbaseline_options="$ROOT/vulkan_m1/baseline_options.zig"
"$ZIG" test -lc -O ReleaseFast \
  --dep baseline_options \
  -Mroot="$ROOT/vulkan_m1/vk_chat_baseline.zig" \
  -Mbaseline_options="$ROOT/vulkan_m1/baseline_options.zig"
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
