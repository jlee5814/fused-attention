#!/usr/bin/env bash
# Three checks on sg-mx on an H100, Qwen3-4B, one PG19 window and the recall context at 32k
# (see tools/pod_sgmx_check.py). Run from the repo root (no CUDA extension needed):
#     bash tools/pod_sgmx_check.sh
# Weights and datasets go to /root/hf; everything else to results/sgmx-check/.
set -uo pipefail

export HF_HOME=/root/hf PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
OUT=results/sgmx-check
mkdir -p "$OUT" "$HF_HOME"
T0=$SECONDS

step() {
  local name=$1; shift
  local t=$SECONDS
  echo "== $name"
  "$@" > "$OUT/$name.log" 2>&1
  local rc=$?
  echo "   $name: exit $rc, $((SECONDS - t)) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"
  if [ $rc -ne 0 ]; then
    echo "   FAILED, last lines of $OUT/$name.log:"
    tail -20 "$OUT/$name.log" | sed 's/^/   /'
    exit 1
  fi
}

# The versions the earlier pod runs used.
step setup pip install -q transformers==5.25.0 datasets==5.2.0
{
  nvidia-smi
  python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
  python -c "import triton; print('triton', triton.__version__)" || echo "triton missing: torch.compile cannot build CUDA kernels"
  git rev-parse HEAD 2>/dev/null || echo "git unavailable"
  sha256sum quality/kv_quality.py quality/sg_formats.py quality/sglang_ref/kvfp4_tensor.py tools/pod_sgmx_check.py
} > "$OUT/env.txt" 2>&1
step download python -c "
from huggingface_hub import snapshot_download
from datasets import load_dataset
from quality.kv_quality import PG19
print(snapshot_download('Qwen/Qwen3-4B', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))
print(load_dataset(PG19[0], split='test', revision=PG19[1]))
"
step check python tools/pod_sgmx_check.py --model Qwen/Qwen3-4B --length 32768 --device cuda \
  --layers 0,9,18,27,35 --out "$OUT"

cat "$OUT/summary.txt"
echo "total: $((SECONDS - T0)) s" | tee -a "$OUT/timing.txt"
echo "results in $OUT"
