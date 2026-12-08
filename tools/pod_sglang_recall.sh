#!/usr/bin/env bash
# Exact recall on a real SGLang server, Qwen/Qwen3-4B on one H100, to check what the
# harness showed: fp4_mx_block16 KV loses exact recall at 32k. Run from the repo root:
#
#   bash tools/pod_sglang_recall.sh all      setup, then every case, then the summary
#   bash tools/pod_sglang_recall.sh setup    one time, safe to rerun
#   bash tools/pod_sglang_recall.sh run      every case and the summary (after setup)
#   bash tools/pod_sglang_recall.sh stop     kill servers
#
# SGLang from source at upstream main MAIN_SHA, with PR 55549 (inline fp4_mx_block16
# dequant in the Triton kernels) applied from tools/sglang_recall/pr55549.diff, Python
# files only, as in notes/sglang/issues/45866-fp4-kv-scales-pd/pod/fp4_pd_v3.sh.
# Every server uses --attention-backend triton, so only --kv-cache-dtype differs.
#
# Cases, one server each, default radix cache, nothing else changed:
#   control_fp4_main  main without 55549, fp4_mx_block16, 8k only (CONTROL=0 skips it)
#   bf16              main + 55549, --kv-cache-dtype auto, 8k and 32k
#   fp8_e4m3          main + 55549, 8k and 32k
#   fp4_mx_block16    main + 55549, 8k and 32k
# Prompts: results/sglang-recall/prompts/ (tools/export_recall.py). Outputs: results/sglang-recall/.
set -uo pipefail
REPO=$(pwd)
WORK=${WORK:-/workspace/sgr}
MODEL=Qwen/Qwen3-4B
CONTROL=${CONTROL:-1}
MAIN_SHA=214cdae83982fe33e402600694b26685a360bb21
PR549_HEAD=f0614b171d22b72ebb81097f268729b22714e2f3
PR549_SHA256=6ad01047b3d513fbff6549e67cc1ea55b69bb69c365ac775d97379459688aa45
DIFF="$REPO/tools/sglang_recall/pr55549.diff"
CLIENT="$REPO/tools/sglang_recall.py"
UPSTREAM=https://github.com/sgl-project/sglang.git
TREE="$WORK/sg"
OUT="$REPO/results/sglang-recall"
PROMPTS="$OUT/prompts"
PORT=30000
URL=http://127.0.0.1:$PORT
export HF_HOME=${HF_HOME:-/root/hf}
T0=$SECONDS
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"

[ -f quality/kv_quality.py ] && [ -f "$CLIENT" ] || { echo "run from the repo root"; exit 1; }
mkdir -p "$OUT" "$WORK" "$HF_HOME"

timing() { echo "$1: $((SECONDS - ${2:-$T0})) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"; }
fail() { echo "$*" | tee -a "$OUT/failures.txt"; }

libpath() {
  local d="$WORK/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
  if [ -d "$d" ]; then export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
}
enter() { source "$WORK/venv/bin/activate" && libpath; }

check_diff() {
  local got
  got=$(sha256sum "$DIFF" | cut -d' ' -f1)
  [ "$got" = "$PR549_SHA256" ] || { echo "pr55549.diff sha256 $got, expected $PR549_SHA256"; return 1; }
}

set_tree() {  # main | pr
  git -C "$TREE" checkout -q -- python || return 1
  case "$1" in
    main) ;;
    pr) check_diff && git -C "$TREE" apply --include='python/*' "$DIFF" || return 1 ;;
    *) echo "set_tree: unknown tree $1"; return 1 ;;
  esac
  echo "tree: $1 ($(git -C "$TREE" status --porcelain -- python | wc -l) changed files)"
}

setup() {
  local t=$SECONDS
  for f in qwen3_4b_8192.json qwen3_4b_32768.json; do
    [ -f "$PROMPTS/$f" ] || { echo "missing $PROMPTS/$f"; return 1; }
  done
  check_diff || return 1
  nvidia-smi --query-gpu=index,name,memory.total --format=csv || return 1
  cd "$WORK" || return 1
  if [ ! -d repo/.git ]; then
    git init -q repo && git -C repo remote add origin "$UPSTREAM"
  fi
  git -C repo cat-file -e "$MAIN_SHA" 2>/dev/null || git -C repo fetch -q --depth 1 origin "$MAIN_SHA" || return 1
  [ -d "$TREE" ] || git -C repo worktree add --detach "$TREE" "$MAIN_SHA" || return 1
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$MAIN_SHA" ] || { echo "tree is not at $MAIN_SHA"; return 1; }
  git -C "$TREE" apply --check --include='python/*' "$DIFF" || { echo "pr55549.diff does not apply to $MAIN_SHA"; return 1; }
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
  set_tree pr >/dev/null || { echo "pr55549.diff does not apply"; return 1; }
  python -c "import sglang.srt.layers.attention.triton_backend" || { echo "tree with 55549 does not import"; set_tree main; return 1; }
  set_tree main >/dev/null
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))" || return 1
  cd "$REPO" || return 1
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "repo: $(git rev-parse HEAD 2>/dev/null || echo 'git unavailable')"
    echo "kv_quality.py: $(sha256sum quality/kv_quality.py | cut -d' ' -f1)"
    echo "prompts: $(sha256sum "$PROMPTS"/*.json | awk '{print $1, $2}' | paste -sd';')"
    echo "sglang main: $MAIN_SHA"
    echo "PR 55549 head: $PR549_HEAD, diff sha256 $PR549_SHA256 (python files only)"
    echo "gpus: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
    echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')  triton: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null)"
    echo "sglang: $(python -c 'import sglang; print(sglang.__version__)' 2>/dev/null)  sgl_kernel: $(python -c 'import sgl_kernel; print(sgl_kernel.__version__)' 2>/dev/null)"
    echo "model: $MODEL"
  } | tee "$OUT/env.txt"
  nvidia-smi >> "$OUT/env.txt" 2>&1
  python -m sglang.check_env > "$OUT/check_env.txt" 2>&1 || true
  timing setup "$t"
}

stop() {
  pkill -f "[s]glang.launch_server" 2>/dev/null
  sleep 6
  pkill -9 -f "[s]glang.launch_server" 2>/dev/null
  pkill -9 -f "[s]glang::" 2>/dev/null
  sleep 2
}

wait_up() {  # pid [tries]
  local _
  for _ in $(seq 1 "${2:-150}"); do
    curl -sf "$URL/health" >/dev/null 2>&1 && return 0
    kill -0 "$1" 2>/dev/null || return 2
    sleep 4
  done
  return 3
}

run_case() {  # case tree kv_dtype lengths...
  local name=$1 tree=$2 dt=$3; shift 3
  local dir="$OUT/$name" t=$SECONDS rc len
  echo; echo "== $name: tree $tree, --kv-cache-dtype $dt, lengths $*"
  rm -rf "$dir"; mkdir -p "$dir"
  set_tree "$tree" || { fail "$name: tree $tree did not apply"; return 1; }
  stop
  local cmd=(python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT"
             --attention-backend triton --kv-cache-dtype "$dt" --context-length 40960 --max-total-tokens 80000)
  printf '%q ' "${cmd[@]}" > "$dir/launch_cmd.txt"; echo >> "$dir/launch_cmd.txt"
  echo "tree: $tree ($(git -C "$TREE" rev-parse HEAD), $(git -C "$TREE" status --porcelain -- python | wc -l) changed files)" >> "$dir/launch_cmd.txt"
  "${cmd[@]}" > "$dir/server.log" 2>&1 &
  wait_up $!; rc=$?
  grep -a -i -E "kv_cache_dtype|kv cache is allocated|max_total_num_tokens|chunked_prefill_size|memorypool|token_to_kv_pool|dtype=|fp4|fp8" "$dir/server.log" \
    | grep -v -E "^\s*$" | head -60 > "$dir/startup.txt"
  if [ $rc -ne 0 ]; then
    local why; case $rc in 2) why="server exited";; 3) why="no health after 600 s";; *) why="rc $rc";; esac
    fail "$name: server did not start ($why); last lines of $dir/server.log:"
    tail -15 "$dir/server.log" | sed 's/^/    /' | tee -a "$OUT/failures.txt"
    stop; timing "$name" "$t"; return 1
  fi
  for len in "$@"; do
    python "$CLIENT" ask "$URL" "results/sglang-recall/prompts/qwen3_4b_$len.json" "$dir" || fail "$name: client failed at $len"
  done
  # Generation speed as the server logged it, for the record.
  grep -a "Decode batch" "$dir/server.log" | tail -3 > "$dir/decode_lines.txt"
  stop
  timing "$name" "$t"
}

run() {
  enter || { echo "no venv at $WORK/venv; run setup first"; return 1; }
  : > "$OUT/failures.txt"
  [ "$CONTROL" = 1 ] && run_case control_fp4_main main fp4_mx_block16 8192
  run_case bf16 pr auto 8192 32768
  run_case fp8_e4m3 pr fp8_e4m3 8192 32768
  run_case fp4_mx_block16 pr fp4_mx_block16 8192 32768
  set_tree main >/dev/null
  echo; echo "==== summary"
  python "$CLIENT" summary "$OUT" results/kv-length-sg || true
  echo; cat "$OUT/timing.txt"
}

case "${1:-}" in
  setup) setup 2>&1 | tee "$OUT/setup.log" ;;
  run) run ;;
  all) { setup 2>&1 | tee "$OUT/setup.log"; [ "${PIPESTATUS[0]}" -eq 0 ]; } && run ;;
  stop) stop ;;
  *) echo "usage: bash tools/pod_sglang_recall.sh all|setup|run|stop"; exit 1 ;;
esac
