#!/usr/bin/env bash
# Loss against context length and exact recall, for bf16, kv4, k8v4, sg-mx and sg-nvfp4
# KV rounding, on an H100. Run from the repo root (no CUDA extension needed, quality/ is plain PyTorch):
#     bash tools/pod_kv_length.sh
# Weights and datasets go to /root/hf; everything else to results/kv-length/.
#
# Test A: per position loss on PG19 books, 16 books per model (one window from the start
#         of each book): Qwen3-0.6B and Qwen3-4B at 32k, Phi-4-mini at 64k.
# Test B: exact recall at 8k and 32k for the same three models.
# The recall runs go first: they take seconds and surface environment problems early.
set -uo pipefail

export HF_HOME=/root/hf PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
OUT=results/kv-length
mkdir -p "$OUT" "$HF_HOME"
FORMATS=bf16,kv4,k8v4,sg-mx,sg-nvfp4
FAILED=()
T0=$SECONDS

# stage NAME CMD...: run CMD with its output in $OUT/NAME.log, print the lines that
# matter and the elapsed time, and record a failure without stopping.
stage() {
  local name=$1; shift
  local t=$SECONDS
  echo "== $name"
  if "$@" > "$OUT/$name.log" 2>&1; then
    grep -E "perplexity|fully correct|windows of|recall,|depth" "$OUT/$name.log"
  else
    FAILED+=("$name")
    echo "   FAILED, last lines of $OUT/$name.log:"
    tail -5 "$OUT/$name.log" | sed 's/^/   /'
  fi
  echo "   $name: $((SECONDS - t)) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"
}

kvq() { python -m quality.kv_quality --device cuda --formats "$FORMATS" "$@"; }

# Setup: the versions the Phase 1 pod used, then models and PG19 into /root/hf.
stage setup pip install -q transformers==5.25.0 datasets==5.2.0
{
  nvidia-smi
  python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
  git rev-parse HEAD 2>/dev/null || echo "git unavailable"
  sha256sum quality/kv_quality.py
} > "$OUT/env.txt" 2>&1
stage download python -c "
from huggingface_hub import snapshot_download
from datasets import load_dataset
from quality.kv_quality import PG19
for m in ('Qwen/Qwen3-0.6B', 'Qwen/Qwen3-4B', 'microsoft/Phi-4-mini-instruct'):
    print(snapshot_download(m, allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))
print(load_dataset(PG19[0], split='test', revision=PG19[1]))
"

MODELS=("Qwen/Qwen3-0.6B qwen3_0.6b 32768" "Qwen/Qwen3-4B qwen3_4b 32768" "microsoft/Phi-4-mini-instruct phi4_mini 65536")

# Test B: exact recall, one teacher forced pass per format.
for spec in "${MODELS[@]}"; do
  read -r model tag _ <<< "$spec"
  for len in 8192 32768; do
    stage "B_${tag}_${len}" kvq --model "$model" --recall --length "$len" --out "$OUT/B_${tag}_${len}.json"
  done
done

# Test A: loss by position on PG19.
for spec in "${MODELS[@]}"; do
  read -r model tag len <<< "$spec"
  stage "A_${tag}_${len}" kvq --model "$model" --data pg19 --length "$len" --windows 16 --no-probe \
    --out "$OUT/A_${tag}_${len}.json"
done

# Summary: paired NLL differences per bucket, and the recall table. The step writes
# summary.txt and prints nothing, so stage's grep echoes no stray lines; cat prints it once.
stage summary python - "$OUT" <<'EOF'
import glob, json, math, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
lines = []
p = lines.append

p("Test A: NLL per token against bf16, paired by window (same tokens), in nats")
p("mean and standard error over windows; positive means the format loses")
runs_a = [json.load(open(f)) for f in sorted(glob.glob(str(out / "A_*.json")))]
cols = list(dict.fromkeys(k for d in runs_a for k in d["by_position"] if k != "bf16"))
p(f"{'model':30s} {'bucket':>11s} {'win':>3s} {'tokens':>9s} {'bf16 NLL':>8s} "
  + " ".join(f"{fmt + ' minus bf16':>20s}" for fmt in cols))
for d in runs_a:
    bp, labels = d["by_position"], d["buckets"]["labels"]
    name = f"{d['model']} @ {d['length']}"
    for b, label in enumerate(labels):
        wins = [w for w, c in enumerate(bp["bf16"]["tokens"]) if c[b]]
        if not wins:
            continue
        mean_nll = lambda fmt, w: bp[fmt]["nll_sum"][w][b] / bp[fmt]["tokens"][w][b]
        cells = []
        for fmt in cols:
            if fmt not in bp:
                cells.append(f"{'n/a':>20s}")
                continue
            diff = [mean_nll(fmt, w) - mean_nll("bf16", w) for w in wins]
            se = statistics.stdev(diff) / math.sqrt(len(diff)) if len(diff) > 1 else float("nan")
            cells.append(f"{statistics.mean(diff):+9.4f} ± {se:8.4f}")
        tokens = sum(bp["bf16"]["tokens"][w][b] for w in wins)
        bf = sum(bp["bf16"]["nll_sum"][w][b] for w in wins) / tokens
        p(f"{name:30s} {label:>11s} {len(wins):>3d} {tokens:>9d} {bf:>8.4f} " + " ".join(cells))
    ppl = "  ".join(f"{k} {v:.3f}" for k, v in d["ppl"].items())
    p(f"{'':30s} whole window perplexity: {ppl}")
p("")
p("Test B: exact recall, 32 lookups per context; fully correct = every answer token is the top prediction")
p("token accuracy is per answer token: Qwen3 spends 8 tokens per answer, Phi-4-mini 3, so compare it within a model")
p(f"{'model':30s} {'length':>6s} {'format':6s} {'fully':>5s} {'tokens':>6s} {'NLL':>7s} | fully correct by depth quarter")
runs = [json.load(open(f)) for f in glob.glob(str(out / "B_*.json"))]
for d in sorted(runs, key=lambda d: (d["model"], d["length"])):
    for fmt, r in d["recall"].items():
        o = r["overall"]
        q = " ".join(f"{v['fully_correct']:.2f}" for v in r["by_depth"].values())
        p(f"{d['model']:30s} {d['length']:>6d} {fmt:6s} {o['fully_correct']:>5.2f} {o['token_accuracy']:>6.3f} "
          f"{o['mean_answer_nll']:>7.3f} | {q}")
p("")
p("NLL in Test B is the sum over an answer's tokens, averaged over the 32 answers.")
(out / "summary.txt").write_text("\n".join(lines) + "\n")
EOF
cat "$OUT/summary.txt" 2>/dev/null

echo "total: $((SECONDS - T0)) s" | tee -a "$OUT/timing.txt"
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "all stages ran; results in $OUT"
