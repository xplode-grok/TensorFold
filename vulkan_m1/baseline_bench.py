#!/usr/bin/env python3
"""Run the 12-turn Android baseline on a device and summarize reuse and TTFT."""

import argparse
import json
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path


def abba_order(pairs):
    """Mirrored ABBA rounds, the same order tools/perf_receipt.py builds."""
    order = []
    for _ in range(pairs):
        order.extend(["base", "head", "head", "base"])
    return order


def write_turns(workload, dest):
    """Length-prefixed turns file: system blob, count, then each user blob."""
    data = json.loads(Path(workload).read_text(encoding="utf-8"))
    system = data.get("system") or ""
    turns = data["turns"]
    if not turns:
        raise SystemExit("workload has no turns")
    buf = bytearray()
    raw = system.encode("utf-8")
    buf += struct.pack("<I", len(raw))
    buf += raw
    buf += struct.pack("<I", len(turns))
    for text in turns:
        raw = text.encode("utf-8")
        buf += struct.pack("<I", len(raw))
        buf += raw
    Path(dest).write_bytes(buf)
    return len(turns)


def adb(serial, args, check=True):
    cmd = ["adb"]
    if serial:
        cmd += ["-s", serial]
    cmd += args
    return subprocess.run(cmd, check=check, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def median(values):
    nums = [v for v in values if isinstance(v, (int, float))]
    if not nums:
        return None
    return statistics.median(nums)


def summarize(paths):
    """Median TTFT and reuse for each arm and turn index."""
    grouped = {}
    for arm, path in paths:
        rows = []
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            line = line.strip()
            if not line or line[0] != "{":
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        for row in rows:
            key = (arm, int(row.get("turn", 0)))
            grouped.setdefault(key, []).append(row)
    lines = ["arm\tturn\tn\tttft_ms\treused\tprefilled\treset_reasons"]
    summary = []
    for (arm, turn) in sorted(grouped):
        rows = grouped[(arm, turn)]
        reasons = {}
        for row in rows:
            name = row.get("reset_reason") or ""
            reasons[name] = reasons.get(name, 0) + 1
        item = {
            "arm": arm,
            "turn": turn,
            "n": len(rows),
            "ttft_ms": median([row.get("ttft_ms") for row in rows]),
            "tokens_reused": median([row.get("tokens_reused") for row in rows]),
            "tokens_prefilled": median([row.get("tokens_prefilled") for row in rows]),
            "reset_reasons": reasons,
        }
        summary.append(item)
        reason_txt = ",".join(f"{k}:{v}" for k, v in sorted(reasons.items()))
        lines.append(
            f"{arm}\t{turn}\t{item['n']}\t{item['ttft_ms']}\t{item['tokens_reused']}\t{item['tokens_prefilled']}\t{reason_txt}"
        )
    return "\n".join(lines) + "\n", summary


def self_check():
    """Round-trip the turns file and summarize a two-round fixture. Exits nonzero on failure."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        workload = root / "w.json"
        workload.write_text(json.dumps({"system": "s", "turns": ["one", "two"]}), encoding="utf-8")
        blob = root / "t.bin"
        if write_turns(workload, blob) != 2:
            raise SystemExit("turn count")
        raw = blob.read_bytes()
        n, = struct.unpack_from("<I", raw, 0)
        if raw[4:4 + n] != b"s":
            raise SystemExit("system blob")
        count, = struct.unpack_from("<I", raw, 4 + n)
        if count != 2:
            raise SystemExit("count")
        if abba_order(2) != ["base", "head", "head", "base", "base", "head", "head", "base"]:
            raise SystemExit("abba")
        a = root / "a.jsonl"
        b = root / "b.jsonl"
        a.write_text('{"turn":1,"ttft_ms":10,"tokens_reused":0,"tokens_prefilled":30,"reset_reason":"cold"}\n{"turn":2,"ttft_ms":4,"tokens_reused":20,"tokens_prefilled":8,"reset_reason":"none"}\n', encoding="utf-8")
        b.write_text('{"turn":1,"ttft_ms":30,"tokens_reused":0,"tokens_prefilled":30,"reset_reason":"cold"}\n{"turn":2,"ttft_ms":6,"tokens_reused":20,"tokens_prefilled":8,"reset_reason":"none"}\n', encoding="utf-8")
        text, summary = summarize([("run", a), ("run", b)])
        by_turn = {item["turn"]: item for item in summary}
        if by_turn[1]["ttft_ms"] != 20 or by_turn[2]["tokens_reused"] != 20:
            raise SystemExit(text)
    print("baseline_bench self-check ok")


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="On-device multi-turn baseline (ABBA when two builds are given).")
    parser.add_argument("--self-check", action="store_true", help="Check the turns file and the summary on this host")
    parser.add_argument("--model-dir", default="", help="Checkpoint directory on the device")
    parser.add_argument("--serial", default="", help="adb serial; empty uses the default device")
    parser.add_argument("--workload", type=Path, default=here / "baseline_workload.json")
    parser.add_argument("--remote-dir", default="/data/local/tmp")
    parser.add_argument("--out", type=Path, default=Path("vulkan_m1/out/baseline-device"))
    parser.add_argument("--lib", type=Path, help="Single build's libtensorfold_vulkan.so")
    parser.add_argument("--bin", type=Path, help="Single build's fold8-vk-baseline")
    parser.add_argument("--base-lib", type=Path)
    parser.add_argument("--base-bin", type=Path)
    parser.add_argument("--head-lib", type=Path)
    parser.add_argument("--head-bin", type=Path)
    parser.add_argument("--reps", type=int, default=1, help="Repeats when only one build is given")
    parser.add_argument("--pairs", type=int, default=1, help="ABBA blocks when both builds are given")
    parser.add_argument("--cooldown-s", type=float, default=0, help="Sleep between rounds. Use 300 for a thermal A/B.")
    parser.add_argument("--max-tokens", default="128")
    parser.add_argument("--dry-run", action="store_true", help="Write the turns file and print commands; do not call adb")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not args.model_dir:
        raise SystemExit("--model-dir is required")

    two = args.base_lib or args.head_lib or args.base_bin or args.head_bin
    if two:
        if not (args.base_lib and args.base_bin and args.head_lib and args.head_bin):
            raise SystemExit("ABBA needs --base-lib, --base-bin, --head-lib and --head-bin")
        rounds = [(name, args.base_lib if name == "base" else args.head_lib,
                   args.base_bin if name == "base" else args.head_bin) for name in abba_order(args.pairs)]
    else:
        if not (args.lib and args.bin):
            raise SystemExit("pass --lib and --bin, or both base and head builds")
        rounds = [("run", args.lib, args.bin) for _ in range(args.reps)]

    args.out.mkdir(parents=True, exist_ok=True)
    turns_path = args.out / "baseline_turns.bin"
    nturns = write_turns(args.workload, turns_path)
    remote = args.remote_dir.rstrip("/")
    pulled = []
    for index, (arm, lib, binary) in enumerate(rounds):
        jsonl = f"{remote}/vk_baseline_{index}_{arm}.jsonl"
        shell = (
            f"cd {remote} && rm -f {jsonl} && chmod 755 fold8-vk-baseline && "
            f"LD_LIBRARY_PATH={remote} TF_VK_BASELINE=1 TF_VK_BASELINE_JSONL={jsonl} "
            f"TF_VK_CHAT_MAX_TOKENS={args.max_tokens} "
            f"./fold8-vk-baseline {args.model_dir} {remote}/baseline_turns.bin"
        )
        plan = [
            ["push", str(lib), f"{remote}/libtensorfold_vulkan.so"],
            ["push", str(binary), f"{remote}/fold8-vk-baseline"],
            ["push", str(turns_path), f"{remote}/baseline_turns.bin"],
            ["shell", shell],
            ["pull", jsonl, str(args.out / f"round_{index}_{arm}.jsonl")],
        ]
        print(f"round {index} arm {arm} turns {nturns}")
        for part in plan:
            print(" ", " ".join(part))
        if args.dry_run:
            continue
        for part in plan[:-1]:
            done = adb(args.serial, part)
            if done.stdout:
                print(done.stdout, end="" if done.stdout.endswith("\n") else "\n")
        host_jsonl = args.out / f"round_{index}_{arm}.jsonl"
        done = adb(args.serial, ["pull", jsonl, str(host_jsonl)], check=False)
        if done.returncode != 0:
            print(done.stdout)
            raise SystemExit(f"adb pull failed for round {index}")
        pulled.append((arm, host_jsonl))
        if args.cooldown_s and index + 1 < len(rounds):
            time.sleep(args.cooldown_s)

    if args.dry_run:
        print(f"wrote {turns_path} ({nturns} turns)")
        return
    text, summary = summarize(pulled)
    (args.out / "summary.txt").write_text(text, encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
