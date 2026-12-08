#!/usr/bin/env bash
# One H100 run of the proposed SGLang test test_kv_cache_recall_long_context.py on plain
# upstream main (no PR 55549), to measure est_time and record recall counts for the PR.
# Run from the repo root:
#
#   bash tools/pod_recall_test.sh all      setup, then the test file
#   bash tools/pod_recall_test.sh setup    one time, safe to rerun
#   bash tools/pod_recall_test.sh run      the test file only (after setup)
#
# Setup follows tools/pod_sglang_recall.sh: SGLang from source at SGLANG_SHA, the test
# applied from tools/sglang_recall/kv_recall_test.patch. The file runs the way CI runs it,
# python3 <file> -f from test/, but without SGLANG_IS_IN_CI, so a failing method is not
# retried. Outputs: results/kv-recall-test/.
set -uo pipefail
REPO=$(pwd)
WORK=${WORK:-/workspace/kvrt}
MODEL=Qwen/Qwen3-4B
SGLANG_SHA=3d4f0658d19e0db14c20b03f120ba74be814f361
PATCH="$REPO/tools/sglang_recall/kv_recall_test.patch"
PATCH_SHA256=f82595c0126a713d96410bcc1347bc260f997d9f4a72f01bb7163b54428041e7
TEST_FILE=registered/e2e/quantization/test_kv_cache_recall_long_context.py
UPSTREAM=https://github.com/sgl-project/sglang.git
TREE="$WORK/sg"
OUT="$REPO/results/kv-recall-test"
export HF_HOME=${HF_HOME:-/root/hf}
T0=$SECONDS
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"

[ -f "$PATCH" ] || { echo "run from the repo root"; exit 1; }
mkdir -p "$OUT" "$WORK" "$HF_HOME"

timing() { echo "$1: $((SECONDS - ${2:-$T0})) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"; }

libpath() {
  local d="$WORK/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
  if [ -d "$d" ]; then export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
}
enter() { source "$WORK/venv/bin/activate" && libpath; }

check_patch() {
  local got
  got=$(sha256sum "$PATCH" | cut -d' ' -f1)
  [ "$got" = "$PATCH_SHA256" ] || { echo "kv_recall_test.patch sha256 $got, expected $PATCH_SHA256"; return 1; }
}

setup() {
  local t=$SECONDS
  check_patch || return 1
  nvidia-smi --query-gpu=index,name,memory.total --format=csv || return 1
  cd "$WORK" || return 1
  if [ ! -d repo/.git ]; then
    git init -q repo && git -C repo remote add origin "$UPSTREAM"
  fi
  git -C repo cat-file -e "$SGLANG_SHA" 2>/dev/null || git -C repo fetch -q --depth 1 origin "$SGLANG_SHA" || return 1
  [ -d "$TREE" ] || git -C repo worktree add --detach "$TREE" "$SGLANG_SHA" || return 1
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$SGLANG_SHA" ] || { echo "tree is not at $SGLANG_SHA"; return 1; }
  if [ ! -f "$TREE/test/$TEST_FILE" ]; then
    git -C "$TREE" apply --check "$PATCH" || { echo "patch does not apply to $SGLANG_SHA"; return 1; }
    git -C "$TREE" apply "$PATCH" || return 1
  fi
  if ! command -v cargo >/dev/null; then
    curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal || return 1
    source "$HOME/.cargo/env"
  fi
  command -v uv >/dev/null || pip install --quiet uv || return 1
  [ -d venv ] || uv venv venv --python 3.12 || return 1
  enter || return 1
  echo "installing sglang from source (compiles Rust extensions; several minutes)"
  uv pip install --prerelease=allow -e "$TREE/python" 2>&1 | tail -3
  python -c "import sglang; print('import ok:', sglang.__file__)" || return 1
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))" || return 1
  cd "$REPO" || return 1
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "repo: $(git rev-parse HEAD 2>/dev/null || echo 'git unavailable')"
    echo "sglang: $SGLANG_SHA plus kv_recall_test.patch (sha256 $PATCH_SHA256)"
    echo "gpus: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
    echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')  triton: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null)"
    echo "transformers: $(python -c 'import transformers; print(transformers.__version__)')"
    echo "model: $MODEL"
  } | tee "$OUT/env.txt"
  python -m sglang.check_env > "$OUT/check_env.txt" 2>&1 || true
  timing setup "$t"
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
    grep -a -E "^(auto|fp4_mx_block16) (8192|32768): " "$OUT/test.log" | sed 's/^/  /'
    echo "unittest:"
    grep -a -E "^(Ran |OK|FAILED|.*expected failure|.*unexpected success)" "$OUT/test.log" | sed 's/^/  /'
  } | tee "$OUT/summary.txt"
  return $rc
}

case "${1:-}" in
  setup) setup 2>&1 | tee "$OUT/setup.log" ;;
  run) run ;;
  all) { setup 2>&1 | tee "$OUT/setup.log"; [ "${PIPESTATUS[0]}" -eq 0 ]; } && run ;;
  *) echo "usage: bash tools/pod_recall_test.sh all|setup|run"; exit 1 ;;
esac
