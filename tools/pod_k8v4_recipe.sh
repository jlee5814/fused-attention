#!/usr/bin/env bash
# One H100 run of SGLang branch k8v4-recipe (FP8 E4M3 keys, fp4_mx_block16 values): the
# unit tests on CPU and GPU hosts alike, then test_kv_cache_recall_long_context.py with the
# new k8v4_mx_block16 class. Run from the repo root:
#
#   bash tools/pod_k8v4_recipe.sh all      setup, unit tests, recall test file
#   bash tools/pod_k8v4_recipe.sh setup    one time, safe to rerun
#   bash tools/pod_k8v4_recipe.sh unit     unit tests only (after setup)
#   bash tools/pod_k8v4_recipe.sh run      recall test file only (after setup)
#
# The branch arrives as a git archive tarball (see the report for the command), not from
# GitHub: k8v4-recipe is local only. The recall file runs the way CI runs it, python3 <file>
# -f from test/, but without SGLANG_IS_IN_CI, so a failing method is not retried.
# Outputs: results/k8v4-recipe/.
set -uo pipefail
REPO=$(pwd)
WORK=${WORK:-/workspace/k8v4}
MODEL=Qwen/Qwen3-4B
TARBALL=${TARBALL:-$REPO/tools/sglang_k8v4/sglang-k8v4-recipe.tar.gz}
BRANCH_SHA_FILE="$REPO/tools/sglang_k8v4/BRANCH_SHA"
TEST_FILE=registered/e2e/quantization/test_kv_cache_recall_long_context.py
UNIT_QUANT=registered/unit/layers/quantization/test_fp4_kv_cache_quant_method.py
UNIT_ARGS=registered/unit/server_args/test_server_args.py
TREE="$WORK/sg"
OUT="$REPO/results/k8v4-recipe"
export HF_HOME=${HF_HOME:-/root/hf}
T0=$SECONDS
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"

[ -f "$TARBALL" ] || { echo "no tarball at $TARBALL; run from the repo root"; exit 1; }
mkdir -p "$OUT" "$WORK" "$HF_HOME"

timing() { echo "$1: $((SECONDS - ${2:-$T0})) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"; }

libpath() {
  local d="$WORK/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
  if [ -d "$d" ]; then export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
}
enter() { source "$WORK/venv/bin/activate" && libpath; }

setup() {
  local t=$SECONDS
  nvidia-smi --query-gpu=index,name,memory.total --format=csv || return 1
  if [ ! -f "$TREE/python/pyproject.toml" ]; then
    mkdir -p "$TREE" && tar -xzf "$TARBALL" -C "$TREE" || return 1
  fi
  [ -f "$TREE/test/$TEST_FILE" ] || { echo "tarball lacks $TEST_FILE"; return 1; }
  grep -q k8v4_mx_block16 "$TREE/python/sglang/srt/arg_groups/choices.py" \
    || { echo "tarball is not the k8v4-recipe branch"; return 1; }
  if ! command -v cargo >/dev/null; then
    curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal || return 1
    source "$HOME/.cargo/env"
  fi
  command -v uv >/dev/null || pip install --quiet uv || return 1
  cd "$WORK" || return 1
  [ -d venv ] || uv venv venv --python 3.12 || return 1
  enter || return 1
  echo "installing sglang from source (compiles Rust extensions; several minutes)"
  uv pip install --prerelease=allow -e "$TREE/python" 2>&1 | tail -3
  uv pip install pytest 2>&1 | tail -1
  python -c "import sglang; print('import ok:', sglang.__file__)" || return 1
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))" || return 1
  cd "$REPO" || return 1
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "repo: $(git rev-parse HEAD 2>/dev/null || echo 'git unavailable')"
    echo "sglang: branch k8v4-recipe at $(cat "$BRANCH_SHA_FILE" 2>/dev/null || echo unknown)"
    echo "tarball sha256: $(sha256sum "$TARBALL" | cut -d' ' -f1)"
    echo "gpus: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
    echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')  triton: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null)"
    echo "transformers: $(python -c 'import transformers; print(transformers.__version__)')"
    echo "model: $MODEL"
  } | tee "$OUT/env.txt"
  python -m sglang.check_env > "$OUT/check_env.txt" 2>&1 || true
  timing setup "$t"
}

unit() {
  local t=$SECONDS rc
  enter || { echo "no venv at $WORK/venv; run setup first"; return 1; }
  echo "== pytest $UNIT_QUANT and $UNIT_ARGS -k k8v4 (cwd $TREE/test)"
  (
    cd "$TREE/test" \
      && python -m pytest -q "$UNIT_QUANT" \
      && python -m pytest -q "$UNIT_ARGS" -k "k8v4 or kv4 or fp4 or prefill_only"
  ) > "$OUT/unit.log" 2>&1
  rc=$?
  timing unit_tests "$t"
  { echo "unit exit code: $rc"; grep -a -E "passed|failed|error" "$OUT/unit.log" | sed 's/^/  /'; } \
    | tee "$OUT/unit_summary.txt"
  return $rc
}

run() {
  local t=$SECONDS rc
  enter || { echo "no venv at $WORK/venv; run setup first"; return 1; }
  pkill -9 -f "[s]glang.launch_server" 2>/dev/null
  unset SGLANG_IS_IN_CI
  echo "== python3 $TEST_FILE -f (cwd $TREE/test)"
  ( cd "$TREE/test" && python3 "$TEST_FILE" -f ) > "$OUT/test.log" 2>&1
  rc=$?
  timing test_file "$t"
  {
    echo "exit code: $rc"
    echo "file time: $((SECONDS - t)) s"
    echo "per case (dtype, length: correct of 32, generation wall time):"
    grep -a -E "^(auto|fp4_mx_block16|k8v4_mx_block16) (8192|32768): " "$OUT/test.log" | sed 's/^/  /'
    echo "unittest:"
    grep -a -E "^(Ran |OK|FAILED|.*expected failure|.*unexpected success)" "$OUT/test.log" | sed 's/^/  /'
  } | tee "$OUT/summary.txt"
  return $rc
}

case "${1:-}" in
  setup) setup 2>&1 | tee "$OUT/setup.log" ;;
  unit) unit ;;
  run) run ;;
  all) { setup 2>&1 | tee "$OUT/setup.log"; [ "${PIPESTATUS[0]}" -eq 0 ]; } && { unit; run; } ;;
  *) echo "usage: bash tools/pod_k8v4_recipe.sh all|setup|unit|run"; exit 1 ;;
esac
