"""Retention of bf16 recall per KV format, by context length.

    python tools/retention.py [DIR]

DIR (default results/kv-length-sweep) holds b/B_<length>.json from tools/pod_length_sweep.sh.
For each length, of the lookups bf16 answers fully correct, prints how many each other
format also answers fully correct (count and share), plus how many a format answers
that bf16 misses. Writes the same text to DIR/retention.txt. Standard library only.
"""

import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent.parent


def correct(fmt):
    return {x["lookup"] for x in fmt["lookups"] if x["fully_correct"]}


def table(path):
    recall = json.loads(path.read_text())["recall"]
    base = correct(recall["bf16"])
    length = int(path.stem.split("_")[1])
    lines = [f"{length // 1024}k: bf16 fully correct on {len(base)} of {len(recall['bf16']['lookups'])}"]
    lines.append(f"  {'format':<18} {'kept':>12} {'share':>7} {'bf16 misses':>12}")
    for name, fmt in recall.items():
        if name == "bf16":
            continue
        ok = correct(fmt)
        kept = len(ok & base)
        share = f"{100 * kept / len(base):.0f}%" if base else "n/a"
        lines.append(f"  {name:<18} {f'{kept} of {len(base)}':>12} {share:>7} {len(ok - base):>12}")
    return lines


def main():
    root = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "kv-length-sweep"
    paths = sorted((root / "b").glob("B_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    blocks = ["\n".join(table(p)) for p in paths]
    text = "\n\n".join(blocks) + "\n"
    print(text, end="")
    (root / "retention.txt").write_text(text)


if __name__ == "__main__":
    main()
