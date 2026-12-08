#!/usr/bin/env bash
# Length sweep for Phi-4-mini on one H100: where the model itself stops recalling, then where
# each 4.5 bit KV recipe stops before it. Run from the repo root (system python, no SGLang):
#
#   bash tools/pod_length_sweep.sh a        setup, then stage a; stop here if you like
#   bash tools/pod_length_sweep.sh b        stage b (needs stage a's cutoff.txt), then summary
#   bash tools/pod_length_sweep.sh all      a, then b, then summary
#   bash tools/pod_length_sweep.sh summary  rewrite summary.txt from whatever exists
#
# Stage a: BF16 only, exact recall with 64 lookups at 8k, 16k, 32k, 64k, 96k and 128k (131072,
#          the model's max_position_embeddings). cutoff.txt gets the largest length where BF16
#          gets at least 60 of 64 fully correct.
# Stage b: the six formats below at every length up to the cutoff: recall with 64 lookups.
#          At the cutoff only: PG19 loss by position (16 windows from book starts, so its
#          buckets cover every shorter length) and tools/pod_sgmx_check.py, whose check (b) is
#          the real key and value RMS error table.
# Every harness run uses --flash-only: an SDPA fallback raises instead of passing silently.
# Setup ends with a preflight: the fp4_e4m3_block16 tests, including the bit for bit check
# against SGLang PR 55684's Triton store kernel. Outputs: results/kv-length-sweep/.
set -uo pipefail

export HF_HOME=${HF_HOME:-/root/hf} PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
OUT=${OUT:-results/kv-length-sweep}
MODEL=microsoft/Phi-4-mini-instruct
LENGTHS=(8192 16384 32768 65536 98304 131072)
LOOKUPS=64
PASS=60
FORMATS=bf16,sg-mx,sg-mx-56225,sg-nvfp4,fp4_e4m3_block16,k8v4
LAYERS=0,8,16,24,31
T0=$SECONDS

[ -f quality/kv_quality.py ] && [ -f tools/pod_sgmx_check.py ] || { echo "run from the repo root"; exit 1; }
mkdir -p "$OUT/a" "$OUT/b" "$HF_HOME"
[ "${1:-}" = summary ] || : > "$OUT/failures.txt"

# stage NAME LOG CMD...: run CMD with its output in LOG, print the lines that matter and the
# elapsed time; a failure is recorded in failures.txt and returns 1.
stage() {
  local name=$1 log=$2; shift 2
  local t=$SECONDS
  echo "== $name"
  if "$@" > "$log" 2>&1; then
    grep -E "fully correct|windows of|recall,|perplexity|passed|failed|\(b\)|^    [a-z0-9_-]+ +[0-9.]+ +[0-9.]+ \|" "$log" \
      | grep -v "depth" | head -24
  else
    echo "$name: FAILED" | tee -a "$OUT/failures.txt"
    tail -15 "$log" | sed 's/^/   /'
    echo "   $name: $((SECONDS - t)) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"
    return 1
  fi
  echo "   $name: $((SECONDS - t)) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"
}

kvq() { python -m quality.kv_quality --device cuda --model "$MODEL" --flash-only "$@"; }

setup() {
  stage setup "$OUT/setup.log" pip install -q transformers==5.25.0 datasets==5.2.0 pytest || return 1
  {
    nvidia-smi
    python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
    python -c "import triton; print('triton', triton.__version__)" || echo "triton missing: torch.compile and the PR 55684 kernel check cannot run"
    git rev-parse HEAD 2>/dev/null || echo "git unavailable"
    sha256sum quality/kv_quality.py quality/sg_formats.py quality/sglang_ref/*.py tools/pod_sgmx_check.py tools/pod_length_sweep.sh
  } > "$OUT/env.txt" 2>&1
  stage download "$OUT/download.log" python -c "
from huggingface_hub import snapshot_download
from datasets import load_dataset
from quality.kv_quality import PG19
print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*', '*.py']))
print(load_dataset(PG19[0], split='test', revision=PG19[1]))
" || return 1
  # The Triton check must run, not skip: -rs lists skips, and a skip counts as a failure here.
  stage preflight "$OUT/preflight.log" python -m pytest -q -rs tests/test_kv_quality_formats.py -k e4m3 || return 1
  if grep -q "SKIPPED" "$OUT/preflight.log"; then
    echo "preflight: a test was skipped (no CUDA or no Triton); refusing to go on" | tee -a "$OUT/failures.txt"
    return 1
  fi
}

stage_a() {
  local len
  for len in "${LENGTHS[@]}"; do
    stage "a_$len" "$OUT/a/B_$len.log" kvq --formats bf16 --recall --recall-lookups "$LOOKUPS" --length "$len" \
      --out "$OUT/a/B_$len.json"
  done
  python - "$OUT" "$PASS" <<'EOF'
import json, sys
from pathlib import Path
out, need = Path(sys.argv[1]), int(sys.argv[2])
rows, ok = [], []
for f in sorted((out / "a").glob("B_*.json"), key=lambda f: int(f.stem[2:])):
    d = json.load(open(f))
    r = d["recall"]["bf16"]
    n = sum(x["fully_correct"] for x in r["lookups"])
    rows.append(f"  {d['length']:>6d}: bf16 {n}/{len(r['lookups'])}")
    if n >= need:
        ok.append(d["length"])
print("stage a, BF16 recall with 64 lookups:\n" + "\n".join(rows))
(out / "cutoff.txt").write_text(f"{max(ok)}\n" if ok else "none\n")
print(f"cutoff (largest length with bf16 >= {need}): {max(ok) if ok else 'none'}")
EOF
}

stage_b() {
  local cutoff len
  cutoff=$(cat "$OUT/cutoff.txt" 2>/dev/null) || { echo "no $OUT/cutoff.txt: run stage a first"; return 1; }
  [[ "$cutoff" =~ ^[0-9]+$ ]] || { echo "BF16 reached $PASS of $LOOKUPS at no length; nothing for stage b"; return 1; }
  echo "stage b up to $cutoff tokens"
  for len in "${LENGTHS[@]}"; do
    [ "$len" -le "$cutoff" ] || continue
    stage "b_recall_$len" "$OUT/b/B_$len.log" kvq --formats "$FORMATS" --recall --recall-lookups "$LOOKUPS" \
      --length "$len" --out "$OUT/b/B_$len.json"
  done
  stage "b_pg19_$cutoff" "$OUT/b/A_$cutoff.log" kvq --formats "$FORMATS" --data pg19 --length "$cutoff" \
    --windows 16 --no-probe --out "$OUT/b/A_$cutoff.json"
  stage "b_rms_$cutoff" "$OUT/b/rms.log" python tools/pod_sgmx_check.py --model "$MODEL" --length "$cutoff" \
    --device cuda --layers "$LAYERS" --out "$OUT/b/rms"
}

summary() {
  python - "$OUT" "$PASS" <<'EOF'
import glob, json, math, statistics, sys
from pathlib import Path

out, need = Path(sys.argv[1]), int(sys.argv[2])
lines = []
p = lines.append
k = lambda L: f"{L // 1024}k"


def load(pattern):
    runs = [json.load(open(f)) for f in glob.glob(str(out / pattern))]
    return sorted(runs, key=lambda d: d["length"])


def correct(r):
    return sum(x["fully_correct"] for x in r["lookups"]), len(r["lookups"])


a = load("a/B_*.json")
cutoff = (out / "cutoff.txt").read_text().strip() if (out / "cutoff.txt").exists() else "not run"
p(f"Phi-4-mini length sweep. Fully correct = every answer token is the top prediction (greedy would")
p(f"reproduce it), out of 64 lookups spread evenly through the context; depth quarters of 16.")
p("")
p("Stage a: BF16 alone")
p(f"{'length':>7s} {'fully':>6s} | by depth quarter      | {'pass s':>6s} {'peak GiB':>8s}")
for d in a:
    r = d["recall"]["bf16"]
    n, m = correct(r)
    q = " ".join(f"{round(v['fully_correct'] * v['lookups']):>2d}" for v in r["by_depth"].values())
    p(f"{k(d['length']):>7s} {n:>3d}/{m:<2d} | {q:21s} | {r.get('seconds', float('nan')):6.1f} "
      f"{r.get('peak_gib', float('nan')):8.1f}")
p(f"cutoff, the largest length where BF16 gets at least {need} of 64: {cutoff}")

b = load("b/B_*.json")
if b:
    fmts = list(dict.fromkeys(f for d in b for f in d["recall"]))
    p("")
    p("Stage b: recall, fully correct of 64")
    p(f"{'format':17s} " + " ".join(f"{k(d['length']):>7s}" for d in b))
    for f in fmts:
        cells = []
        for d in b:
            if f in d["recall"]:
                n, m = correct(d["recall"][f])
                cells.append(f"{n:>4d}/{m:<2d}")
            else:
                cells.append(f"{'n/a':>7s}")
        p(f"{f:17s} " + " ".join(cells))
    p("")
    p(f"First length where recall drops below {need} of 64 (lengths up to the cutoff only):")
    for f in fmts:
        first = next((d["length"] for d in b if f in d["recall"] and correct(d["recall"][f])[0] < need), None)
        p(f"  {f:17s} {k(first) if first else 'none up to ' + k(b[-1]['length'])}")
    last = b[-1]
    p("")
    p(f"Fully correct by depth quarter at {k(last['length'])} (of 16 each):")
    for f, r in last["recall"].items():
        q = " ".join(f"{round(v['fully_correct'] * v['lookups']):>2d}" for v in r["by_depth"].values())
        p(f"  {f:17s} {q}")
    p("")
    p("Pass time in s and peak GiB per format, recall:")
    for d in b:
        p(f"  {k(d['length']):>5s} " + "  ".join(
            f"{f} {r.get('seconds', float('nan')):.1f} s {r.get('peak_gib', float('nan')):.1f} GiB"
            for f, r in d["recall"].items()))

for d in load("b/A_*.json"):
    bp, labels = d["by_position"], d["buckets"]["labels"]
    cols = [f for f in bp if f != "bf16"]
    p("")
    p(f"PG19 at {k(d['length'])}, {d['windows']} windows from book starts ({d['data'].get('books_long_enough')} "
      f"books long enough): NLL per token against bf16, paired by window, in nats; mean and standard error")
    p(f"{'bucket':>11s} {'win':>3s} {'tokens':>9s} {'bf16 NLL':>8s} " + " ".join(f"{f:>19s}" for f in cols))
    for i, label in enumerate(labels):
        wins = [w for w, c in enumerate(bp["bf16"]["tokens"]) if c[i]]
        if not wins:
            continue
        mean_nll = lambda f, w: bp[f]["nll_sum"][w][i] / bp[f]["tokens"][w][i]
        cells = []
        for f in cols:
            diff = [mean_nll(f, w) - mean_nll("bf16", w) for w in wins]
            se = statistics.stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
            cells.append(f"{statistics.mean(diff):+9.4f} ± {se:7.4f}")
        tokens = sum(bp["bf16"]["tokens"][w][i] for w in wins)
        bf = sum(bp["bf16"]["nll_sum"][w][i] for w in wins) / tokens
        p(f"{label:>11s} {len(wins):>3d} {tokens:>9d} {bf:>8.4f} " + " ".join(cells))
    p("whole window perplexity: " + "  ".join(f"{f} {v:.3f}" for f, v in d["ppl"].items()))
    p("pass time per window and peak: " + "  ".join(
        f"{f} {d['seconds'][f] / d['windows']:.1f} s {d['peak_gib'][f]:.1f} GiB" for f in d.get("seconds", {})))

rms = out / "b" / "rms" / "summary.txt"
if rms.exists():
    text = rms.read_text().splitlines()
    start = next((i for i, l in enumerate(text) if l.startswith("(b)")), None)
    end = next((i for i, l in enumerate(text) if l.startswith("(c)")), len(text))
    if start is not None:
        p("")
        p(f"Real keys and values, {text[0]}")
        lines.extend(l for l in text[start:end] if l.strip())

(out / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
EOF
}

case "${1:-}" in
  a) setup && stage_a ;;
  b) stage_b; summary ;;
  all) setup && stage_a && stage_b; summary ;;
  summary) summary ;;
  *) echo "usage: bash tools/pod_length_sweep.sh a|b|all|summary"; exit 1 ;;
esac
rc=$?
echo "total: $((SECONDS - T0)) s" | tee -a "$OUT/timing.txt"
[ -s "$OUT/failures.txt" ] && { echo "FAILED:"; cat "$OUT/failures.txt"; exit 1; }
exit $rc
