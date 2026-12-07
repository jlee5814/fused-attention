#!/usr/bin/env bash
# Confirm the k8v4 kernel on an A100: environment, tests, three timing repeats and one
# stub run, all under results/k8v4-confirm/. Run from the repo root after
#     export FA_K8V4=1; source pod_setup.sh
#     bash tools/pod_k8v4_confirm.sh
#
# bench.sweep_kv4 --k8v4 writes results/k8v4_unpack{0,1}_unroll8.csv, the same paths as
# the committed first sweep. Each run's CSVs move into results/k8v4-confirm/, and the
# committed files come back from git at the end.
set -uo pipefail

OUT=results/k8v4-confirm
mkdir -p "$OUT"
FAILED=()

# Defaults only: 8 keys per pass, the built in split count, the sweep sets the decoder.
unset DECODE_NUM_SPLITS DECODE_K8_UNPACK
export DECODE_UNROLL=8

if [ "${FA_K8V4:-}" != "1" ]; then
  echo "FA_K8V4 is not 1; run: export FA_K8V4=1; source pod_setup.sh" >&2
  exit 1
fi
python -c "from fused_attention import k8v4_built; assert k8v4_built()" \
  || { echo "k8v4 kernel not built; rerun source pod_setup.sh with FA_K8V4=1" >&2; exit 1; }

# 1. Environment.
{
  echo "== nvidia-smi";   nvidia-smi
  echo "== git HEAD";     git rev-parse HEAD; git status --short
  echo "== torch";        python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
  echo "== nvcc";         nvcc --version
  echo "== env";          env | grep -E '^(FA_|DECODE_|CUDA_HOME)' | sort
} > "$OUT/env.txt" 2>&1

# 2. Tests.
python -m pytest tests/test_k8v4.py -v -rf > "$OUT/tests.log" 2>&1 || FAILED+=("tests")
tail -1 "$OUT/tests.log"
T=test_both_key_decoders_give_identical_output
if grep -q "::$T PASSED" "$OUT/tests.log"; then
  echo "$T: PASSED"
else
  echo "$T: NOT PASSED"
  grep -E "::$T (FAILED|SKIPPED|ERROR)" "$OUT/tests.log"
  grep -E "^FAILED .*::$T" "$OUT/tests.log"
fi

# Registers, spills and stack of every kernel in the built extension. Non fatal: a
# missing cuobjdump or a rejected flag is recorded in resusage.txt and the run goes on.
CUOBJDUMP=""
for c in "$(command -v cuobjdump 2>/dev/null)" /usr/local/cuda-12.9/bin/cuobjdump /usr/local/cuda/bin/cuobjdump; do
  if [ -n "$c" ] && [ -x "$c" ]; then CUOBJDUMP=$c; break; fi
done
SO=$(python -c "import fused_attention._C as m; print(m.__file__)" 2>/dev/null)
if [ -z "$CUOBJDUMP" ]; then
  echo "cuobjdump not found on PATH, in /usr/local/cuda-12.9/bin or /usr/local/cuda/bin" > "$OUT/resusage.txt"
elif [ -z "$SO" ]; then
  echo "could not locate fused_attention._C" > "$OUT/resusage.txt"
elif ! "$CUOBJDUMP" -res-usage "$SO" > "$OUT/resusage_full.txt" 2>&1; then
  { echo "$CUOBJDUMP -res-usage $SO failed; output in resusage_full.txt"; tail -5 "$OUT/resusage_full.txt"; } > "$OUT/resusage.txt"
else
  { echo "$CUOBJDUMP -res-usage $SO, k8v4 kernels only"; grep -A1 k8v4 "$OUT/resusage_full.txt"; } > "$OUT/resusage.txt"
fi
echo "resusage: $(head -1 "$OUT/resusage.txt")"

# Move the two CSVs a sweep just wrote to $OUT/<prefix>_unpack{0,1}.csv.
keep_csvs() {
  for u in 0 1; do
    if [ -f "results/k8v4_unpack${u}_unroll8.csv" ]; then
      mv "results/k8v4_unpack${u}_unroll8.csv" "$OUT/$1_unpack${u}.csv"
    else
      echo "missing results/k8v4_unpack${u}_unroll8.csv after $1" >&2
      FAILED+=("$1 csv $u")
    fi
  done
}

# 3. Three repeats of A, C, E per decoder.
for r in 1 2 3; do
  echo "sweep run $r"
  python -m bench.sweep_kv4 --k8v4 > "$OUT/sweep_run$r.log" 2>&1 || FAILED+=("sweep run $r")
  keep_csvs "run$r"
done

# 4. One run with the stub builds B, D, G.
echo "sweep with stubs"
python -m bench.sweep_kv4 --k8v4 --stubs > "$OUT/sweep_stubs.log" 2>&1 || FAILED+=("sweep stubs")
keep_csvs stubs

git checkout -- results/k8v4_unpack0_unroll8.csv results/k8v4_unpack1_unroll8.csv

# 5. Summary: build E at d = 128, Skv >= 2048, over the three repeats.
python - "$OUT" > "$OUT/summary.txt" <<'EOF'
import csv, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
# us[(unpack, build, Skv)] -> list of run times, one per repeat
us = {}
for r in (1, 2, 3):
    for u in (0, 1):
        p = out / f"run{r}_unpack{u}.csv"
        if not p.exists():
            print(f"missing {p.name}")
            continue
        for row in csv.DictReader(p.open()):
            if int(row["d"]) != 128 or int(row["S_kv"]) < 2048:
                continue
            us.setdefault((u, row["build"], int(row["S_kv"])), []).append(float(row["us"]))

med = lambda k: statistics.median(us[k]) if k in us else float("nan")
skvs = sorted({k[2] for k in us})
name = {0: "table", 1: "bit"}

print("Build E, d = 128, us over three repeats (min / median / max)")
print(f"{'Skv':>6} | {'decoder':>7} | {'n':>1} | {'min':>8} {'median':>8} {'max':>8} | {'E/A':>5} {'E/C':>5}")
for s in skvs:
    for u in (0, 1):
        t = us.get((u, "E", s), [])
        if not t:
            print(f"{s:>6} | {name[u]:>7} | 0 | no data")
            continue
        e = statistics.median(t)
        print(f"{s:>6} | {name[u]:>7} | {len(t)} | {min(t):>8.1f} {e:>8.1f} {max(t):>8.1f} | "
              f"{e / med((u, 'A', s)):>5.2f} {e / med((u, 'C', s)):>5.2f}")
print()
print("table/bit: median E with DECODE_K8_UNPACK=0 over median E with =1")
for s in skvs:
    print(f"{s:>6} | {med((0, 'E', s)) / med((1, 'E', s)):.3f}")
print()
print("E/A and E/C divide by the median A and C of the same decoder's sweep.")
print("E/A below 1: k8v4 beats BF16. E/C above 1: k8v4 trails kv4.")
EOF
cat "$OUT/summary.txt"

if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED: ${FAILED[*]}"
  exit 1
fi
echo "all steps ran; results in $OUT"
