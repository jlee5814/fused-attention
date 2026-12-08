#!/usr/bin/env bash
# Validation of SGLang PR 56225 (fp4_mx_block16: per block scale exponent chosen by round trip
# error) on one H100, Qwen/Qwen3-4B. Run from the repo root:
#
#   bash tools/pod_56225.sh all        harness, then server setup, the server case, the summary
#   bash tools/pod_56225.sh harness    harness only (system python, no SGLang install)
#   bash tools/pod_56225.sh setup      server setup only, safe to rerun
#   bash tools/pod_56225.sh server     server case(s) after setup
#   bash tools/pod_56225.sh summary    rewrite results/pr56225/summary.txt
#   bash tools/pod_56225.sh stop       kill servers
#
# Harness (quality/kv_quality.py, formats bf16, sg-mx, sg-mx-56225, sg-nvfp4, k8v4): exact recall
# at 8k and 32k, PG19 loss by position at 32k over 16 windows, and tools/pod_sgmx_check.py at 32k
# for the real key and value RMS table and the share of blocks where the PR lowers the exponent.
#
# Server: as tools/pod_sglang_recall.sh, at the same main MAIN_SHA with PR 55549 (Triton
# fp4_mx_block16 dequant) and then PR 56225 applied, Python files only. One case,
# fp4_mx_block16_56225, at 8k and 32k with the prompts in results/sglang-recall/prompts. The
# recorded results/sglang-recall rows (bf16, fp8_e4m3, fp4_mx_block16) ran at this same main and
# serve as the before. BASE=1 also reruns fp4_mx_block16 without 56225 on this pod (~2 min).
# Outputs: results/pr56225/.
set -uo pipefail
REPO=$(pwd)
WORK=${WORK:-/workspace/sgr}
MODEL=Qwen/Qwen3-4B
BASE=${BASE:-0}
MAIN_SHA=214cdae83982fe33e402600694b26685a360bb21
PR549_HEAD=f0614b171d22b72ebb81097f268729b22714e2f3
PR549_SHA256=6ad01047b3d513fbff6549e67cc1ea55b69bb69c365ac775d97379459688aa45
PR56_HEAD=28124eba46d6aa97fbd430c08f3cb56cc1277489
PR56_SHA256=d1d7bd0b2772dac7b2649bd01648fc0aed44ca8958209b3c7e5fb93ff06962e3
DIFF549="$REPO/tools/sglang_recall/pr55549.diff"
DIFF56="$REPO/tools/sglang_recall/pr56225.diff"
CLIENT="$REPO/tools/sglang_recall.py"
UPSTREAM=https://github.com/sgl-project/sglang.git
TREE="$WORK/sg"
OUT="$REPO/results/pr56225"
SOUT="$OUT/server"
PROMPTS=results/sglang-recall/prompts
FORMATS=bf16,sg-mx,sg-mx-56225,sg-nvfp4,k8v4
PORT=30000
URL=http://127.0.0.1:$PORT
export HF_HOME=${HF_HOME:-/root/hf} PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
T0=$SECONDS
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"

[ -f quality/kv_quality.py ] && [ -f "$CLIENT" ] || { echo "run from the repo root"; exit 1; }
mkdir -p "$OUT" "$SOUT" "$HF_HOME"

timing() { echo "$1: $((SECONDS - ${2:-$T0})) s (total $((SECONDS - T0)) s)" | tee -a "$OUT/timing.txt"; }
fail() { echo "$*" | tee -a "$SOUT/failures.txt"; }

# ---------------------------------------------------------------- harness (system python)

hstage() {  # name cmd...: output in $OUT/name.log; a failure is recorded, the run goes on
  local name=$1; shift
  local t=$SECONDS
  echo "== $name"
  if "$@" > "$OUT/$name.log" 2>&1; then
    grep -E "fully correct|windows of|recall,|depth|perplexity" "$OUT/$name.log" | head -20
  else
    echo "$name: FAILED" | tee -a "$OUT/harness_failures.txt"
    tail -15 "$OUT/$name.log" | sed 's/^/   /'
  fi
  timing "$name" "$t"
}

kvq() { python -m quality.kv_quality --device cuda --model "$MODEL" --formats "$FORMATS" "$@"; }

harness() {
  : > "$OUT/harness_failures.txt"
  hstage h_setup pip install -q transformers==5.25.0 datasets==5.2.0
  {
    nvidia-smi
    python -c "import torch, transformers, datasets; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0)); print('transformers', transformers.__version__, 'datasets', datasets.__version__)"
    python -c "import triton; print('triton', triton.__version__)" || echo "triton missing: torch.compile cannot build CUDA kernels"
    git rev-parse HEAD 2>/dev/null || echo "git unavailable"
    sha256sum quality/kv_quality.py quality/sg_formats.py quality/sglang_ref/*.py tools/pod_sgmx_check.py
  } > "$OUT/harness_env.txt" 2>&1
  hstage h_download python -c "
from huggingface_hub import snapshot_download
from datasets import load_dataset
from quality.kv_quality import PG19
print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))
print(load_dataset(PG19[0], split='test', revision=PG19[1]))
"
  for len in 8192 32768; do
    hstage "B_qwen3_4b_$len" kvq --recall --length "$len" --out "$OUT/B_qwen3_4b_$len.json"
  done
  hstage A_qwen3_4b_32768 kvq --data pg19 --length 32768 --windows 16 --no-probe --out "$OUT/A_qwen3_4b_32768.json"
  hstage sgmx_check python tools/pod_sgmx_check.py --model "$MODEL" --length 32768 --device cuda \
    --layers 0,9,18,27,35 --out "$OUT/sgmx_check"
}

# ---------------------------------------------------------------- server (venv in $WORK)

libpath() {
  local d="$WORK/venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
  if [ -d "$d" ]; then export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"; fi
}
enter() { source "$WORK/venv/bin/activate" && libpath; }

check_diffs() {
  local got
  got=$(sha256sum "$DIFF549" | cut -d' ' -f1)
  [ "$got" = "$PR549_SHA256" ] || { echo "pr55549.diff sha256 $got, expected $PR549_SHA256"; return 1; }
  got=$(sha256sum "$DIFF56" | cut -d' ' -f1)
  [ "$got" = "$PR56_SHA256" ] || { echo "pr56225.diff sha256 $got, expected $PR56_SHA256"; return 1; }
}

set_tree() {  # pr (55549) | pr56 (55549 + 56225)
  git -C "$TREE" checkout -q -- python || return 1
  check_diffs || return 1
  case "$1" in
    pr) git -C "$TREE" apply --include='python/*' "$DIFF549" || return 1 ;;
    pr56) git -C "$TREE" apply --include='python/*' "$DIFF549" \
            && git -C "$TREE" apply --include='python/*' "$DIFF56" || return 1 ;;
    main) ;;
    *) echo "set_tree: unknown tree $1"; return 1 ;;
  esac
  echo "tree: $1 ($(git -C "$TREE" status --porcelain -- python | wc -l) changed files)"
}

setup() {
  local t=$SECONDS
  for f in qwen3_4b_8192.json qwen3_4b_32768.json; do
    [ -f "$PROMPTS/$f" ] || { echo "missing $PROMPTS/$f"; return 1; }
  done
  check_diffs || return 1
  nvidia-smi --query-gpu=index,name,memory.total --format=csv || return 1
  mkdir -p "$WORK" && cd "$WORK" || return 1
  if [ ! -d repo/.git ]; then
    git init -q repo && git -C repo remote add origin "$UPSTREAM"
  fi
  git -C repo cat-file -e "$MAIN_SHA" 2>/dev/null || git -C repo fetch -q --depth 1 origin "$MAIN_SHA" || return 1
  [ -d "$TREE" ] || git -C repo worktree add --detach "$TREE" "$MAIN_SHA" || return 1
  [ "$(git -C "$TREE" rev-parse HEAD)" = "$MAIN_SHA" ] || { echo "tree is not at $MAIN_SHA"; return 1; }
  set_tree pr56 || { echo "pr55549.diff and pr56225.diff do not apply together to $MAIN_SHA"; return 1; }
  set_tree main >/dev/null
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
  set_tree pr56 >/dev/null || return 1
  python -c "import sglang.srt.layers.attention.triton_backend, sglang.srt.layers.quantization.kvfp4_tensor" \
    || { echo "tree with 55549 and 56225 does not import"; set_tree main; return 1; }
  set_tree main >/dev/null
  python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$MODEL', allow_patterns=['*.json', '*.safetensors', '*.txt', 'tokenizer*']))" || return 1
  cd "$REPO" || return 1
  {
    echo "date: $(date -u +%FT%TZ)"
    echo "repo: $(git rev-parse HEAD 2>/dev/null || echo 'git unavailable')"
    echo "prompts: $(sha256sum "$PROMPTS"/*.json | awk '{print $1, $2}' | paste -sd';')"
    echo "sglang main: $MAIN_SHA"
    echo "PR 55549 head: $PR549_HEAD, diff sha256 $PR549_SHA256 (python files only)"
    echo "PR 56225 head: $PR56_HEAD, diff sha256 $PR56_SHA256 (python files only)"
    echo "gpus: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | paste -sd';')"
    echo "torch: $(python -c 'import torch; print(torch.__version__, torch.version.cuda)')  triton: $(python -c 'import triton; print(triton.__version__)' 2>/dev/null)"
    echo "sglang: $(python -c 'import sglang; print(sglang.__version__)' 2>/dev/null)  sgl_kernel: $(python -c 'import sgl_kernel; print(sgl_kernel.__version__)' 2>/dev/null)"
    echo "model: $MODEL"
  } | tee "$SOUT/env.txt"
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
  local dir="$SOUT/$name" t=$SECONDS rc len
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
    tail -15 "$dir/server.log" | sed 's/^/    /' | tee -a "$SOUT/failures.txt"
    stop; timing "$name" "$t"; return 1
  fi
  for len in "$@"; do
    python "$CLIENT" ask "$URL" "$PROMPTS/qwen3_4b_$len.json" "$dir" || fail "$name: client failed at $len"
  done
  grep -a "Decode batch" "$dir/server.log" | tail -3 > "$dir/decode_lines.txt"
  stop
  timing "$name" "$t"
}

server() {
  enter || { echo "no venv at $WORK/venv; run setup first"; return 1; }
  : > "$SOUT/failures.txt"
  run_case fp4_mx_block16_56225 pr56 fp4_mx_block16 8192 32768
  [ "$BASE" = 1 ] && run_case fp4_mx_block16 pr fp4_mx_block16 8192 32768
  set_tree main >/dev/null
  deactivate 2>/dev/null || true
}

summary() { python tools/pr56225_summary.py "$OUT" results/sglang-recall; }

case "${1:-}" in
  harness) harness ;;
  setup) setup 2>&1 | tee "$SOUT/setup.log" ;;
  server) server ;;
  summary) summary ;;
  all)
    harness
    { setup 2>&1 | tee "$SOUT/setup.log"; [ "${PIPESTATUS[0]}" -eq 0 ]; } && server
    echo; echo "==== summary"; summary
    echo; cat "$OUT/timing.txt" ;;
  stop) stop ;;
  *) echo "usage: bash tools/pod_56225.sh all|harness|setup|server|summary|stop"; exit 1 ;;
esac
