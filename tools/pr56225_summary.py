"""Before and after tables for SGLang PR 56225 (fp4_mx_block16 per block scale choice).

    python tools/pr56225_summary.py OUT_DIR [RECORDED_DIR]

OUT_DIR holds what tools/pod_56225.sh (or the Mac run) wrote:
    server/<case>/recall_<length>.jsonl    SGLang server recall (pod only)
    B_*.json                               harness recall, quality.kv_quality --recall
    A_*.json                               harness loss by position on PG19
    sgmx_check/check.json                  tools/pod_sgmx_check.py, real K and V RMS error
RECORDED_DIR (default results/sglang-recall) holds the earlier server run at the same
SGLang main; its bf16, fp8_e4m3 and fp4_mx_block16 rows are the before. When OUT_DIR/server
has its own fp4_mx_block16 (BASE=1), that same pod rerun is shown too.
Writes OUT_DIR/summary.txt. Standard library only.
"""

import glob
import json
import math
import pathlib
import statistics
import sys

QUARTERS = ("0 to 25%", "25 to 50%", "50 to 75%", "75 to 100%")
MX = ("sg-mx", "sg-mx-56225")


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def server(out, recorded, p):
    rows = [("bf16", recorded / "bf16", "main + 55549, recorded"),
            ("fp8_e4m3", recorded / "fp8_e4m3", "main + 55549, recorded"),
            ("fp4_mx_block16", recorded / "fp4_mx_block16", "main + 55549, recorded (before)"),
            ("fp4_mx_block16", out / "server" / "fp4_mx_block16", "main + 55549, this pod (before)"),
            ("fp4_mx_block16", out / "server" / "fp4_mx_block16_56225", "main + 55549 + 56225 (after)")]
    p("1. SGLang server exact recall, Qwen/Qwen3-4B, triton backend; fully correct of 32, by depth quarter")
    p(f"   {'kv-cache-dtype':16s} {'tree':34s} {'8192':>18s} {'32768':>18s}")
    for dtype, d, label in rows:
        if not d.exists():
            continue
        cells = []
        for length in (8192, 32768):
            f = d / f"recall_{length}.jsonl"
            if not f.exists():
                cells.append(f"{'-':>18s}")
                continue
            r = load_rows(f)
            n = sum(x["fully_correct"] for x in r)
            q = " ".join(str(sum(x["fully_correct"] for x in r if x["quarter"] == qq)) for qq in QUARTERS)
            cells.append(f"{n:>2d}/{len(r):<2d} ({q:>7s})")
        p(f"   {dtype:16s} {label:34s} " + " ".join(cells))
    after = out / "server" / "fp4_mx_block16_56225" / "recall_32768.jsonl"
    if after.exists():
        wrong = [x for x in load_rows(after) if not x["fully_correct"]][:3]
        if wrong:
            p("   after, 32768, first wrong answers: "
              + ", ".join(f"{x['expected']}->{x.get('generated', x.get('error', ''))[:12]!r}" for x in wrong))
    fails = out / "server" / "failures.txt"
    if fails.exists() and fails.read_text().strip():
        p("   failures:")
        for line in fails.read_text().splitlines():
            p(f"     {line}")
    p("")


def harness_recall(out, p):
    runs = sorted((json.loads(pathlib.Path(f).read_text()) for f in glob.glob(str(out / "B_*.json"))),
                  key=lambda d: d["length"])
    if not runs:
        return
    p(f"2. Harness exact recall, {runs[0]['model']}: fully correct of 32 lookups (by depth quarter), "
      "mean answer NLL")
    fmts = list(runs[0]["recall"])
    p(f"   {'format':12s} " + " ".join(f"{d['length']:>26d}" for d in runs))
    for fmt in fmts:
        cells = []
        for d in runs:
            r = d["recall"].get(fmt)
            if r is None:
                cells.append(f"{'n/a':>26s}")
                continue
            lk = r["lookups"]
            n = sum(x["fully_correct"] for x in lk)
            q = " ".join(str(sum(x["fully_correct"] for x in lk if min(3, 4 * x["lookup"] // len(lk)) == k))
                         for k in range(4))
            cells.append(f"{n:>2d}/{len(lk):<2d} ({q:>11s}) {r['overall']['mean_answer_nll']:6.3f}")
        p(f"   {fmt:12s} " + " ".join(cells))
    p("")


def loss_by_position(out, p):
    runs = [json.loads(pathlib.Path(f).read_text()) for f in sorted(glob.glob(str(out / "A_*.json")))]
    for d in runs:
        bp, labels = d["by_position"], d["buckets"]["labels"]
        nw = len(bp["bf16"]["tokens"])
        p(f"3. Loss by position, {d['model']} on PG19 at {d['length']}, {nw} windows: NLL per token minus "
          "bf16, paired by window, mean ± standard error (nats); positive loses")
        cols = [f for f in bp if f != "bf16"]
        pairs = [(f, "bf16") for f in cols]
        if all(f in bp for f in MX):
            pairs.append(("sg-mx-56225", "sg-mx"))
        p(f"   {'bucket':>11s} {'win':>3s} {'bf16 NLL':>8s} " + " ".join(f"{a + ' - ' + b:>21s}" for a, b in pairs))
        for b, label in enumerate(labels):
            wins = [w for w, c in enumerate(bp["bf16"]["tokens"]) if c[b]]
            if not wins:
                continue
            nll = lambda f, w: bp[f]["nll_sum"][w][b] / bp[f]["tokens"][w][b]
            cells = []
            for a, ref in pairs:
                diff = [nll(a, w) - nll(ref, w) for w in wins]
                se = statistics.stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
                cells.append(f"{statistics.mean(diff):+10.4f} ± {se:8.4f}")
            bf = sum(bp["bf16"]["nll_sum"][w][b] for w in wins) / sum(bp["bf16"]["tokens"][w][b] for w in wins)
            p(f"   {label:>11s} {len(wins):>3d} {bf:8.4f} " + " ".join(cells))
        p("   whole window perplexity: " + "  ".join(f"{k} {v:.3f}" for k, v in d["ppl"].items()))
        p("")


def rms(out, p):
    f = out / "sgmx_check" / "check.json"
    if not f.exists():
        return
    res = json.loads(f.read_text())
    layers, inputs = res["layers"], res["inputs"]
    fmts = [k for k in res["b"][inputs[0]][str(layers[0])] if k != "pr56225_scale"]
    p(f"4. Real K and V, {res['model']} at {res['length']} tokens, layers {layers}: "
      "RMS(rounded - original) / RMS(original)")
    p(f"   {'format':12s} " + " ".join(f"{inp + ' ' + s:>12s}" for inp in inputs for s in ("keys", "values")))
    for fmt in fmts:
        cells = []
        for inp in inputs:
            for s in ("k", "v"):
                cells.append(sum(res["b"][inp][str(i)][fmt][s] for i in layers) / len(layers))
        p(f"   {fmt:12s} " + " ".join(f"{c:12.4f}" for c in cells))
    p("   PR 56225 picks the exponent below the ceiling on this share of blocks (other changes):")
    for inp in inputs:
        for s, name in (("k", "keys"), ("v", "values")):
            c = [res["b"][inp][str(i)]["pr56225_scale"][s] for i in layers]
            tot, low, other = (sum(x[k] for x in c) for k in ("blocks", "lower", "other"))
            per = " ".join(f"L{i} {x['lower'] / x['blocks']:.3f}" for i, x in zip(layers, c))
            p(f"   {inp:6s} {name:6s} {low / tot:.4f} of {tot} ({other}) | {per}")
    p("   keys by layer, " + inputs[0] + ":")
    for fmt in fmts:
        p(f"   {fmt:12s} " + " ".join(f"L{i} {res['b'][inputs[0]][str(i)][fmt]['k']:.4f}" for i in layers))
    p("")


def main():
    if len(sys.argv) not in (2, 3):
        raise SystemExit(__doc__)
    out = pathlib.Path(sys.argv[1])
    recorded = pathlib.Path(sys.argv[2] if len(sys.argv) == 3 else "results/sglang-recall")
    lines = []
    p = lines.append
    p("SGLang PR 56225 (fp4_mx_block16: choose per-block scale minimizing round-trip error)")
    p("before: sg-mx / fp4_mx_block16 at SGLang main; after: sg-mx-56225 / main + PR 56225")
    p("")
    if (out / "server").exists():
        server(out, recorded, p)
    harness_recall(out, p)
    loss_by_position(out, p)
    rms(out, p)
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
