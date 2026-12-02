"""The 4 bit KV decode table: every decode shape by every build, then a split sweep.

    python -m bench.sweep_kv4                 # shapes x builds -> results/kv4_decode.csv
    python -m bench.sweep_kv4 --splits        # split count sweep -> results/kv4_splits.csv
    python -m bench.sweep_kv4 --k8v4          # A, C, E per DECODE_K8_UNPACK
                                              #   -> results/k8v4_unpack{0,1}_unroll{U}.csv
    python -m bench.sweep_kv4 --k8v4 --stubs  # adds B, D, G for the cost split

A build whose kernel is not written yet is reported as "n/a" and skipped.
"""

import argparse
import csv
import os

import torch

from bench.kv4_common import (
    BUILDS, kernel, make_inputs, not_implemented, stored_bytes, time_min,
)
from bench.shapes import BATCH, HEADS, KV4_DECODE_SHAPES

SPLIT_COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)
KV4_BUILDS = ("A", "B", "C", "D")


def measure(build, Skv, d, batch, heads):
    fmt, _ = BUILDS[build]
    q, k, v = make_inputs(Skv, d, batch, heads, fmt)
    try:
        sec = time_min(kernel(build), q, k, v)
    except RuntimeError as e:
        if not_implemented(e):
            return None
        raise
    finally:
        del q, k, v
        torch.cuda.empty_cache()
    return sec


def shapes_by_builds(batch, heads):
    rows = []
    print(f"{'Skv':>6} {'d':>4} | " + " | ".join(f"{b + ' us':>10} {'TB/s':>5}" for b in KV4_BUILDS) + " | C/A   D/B")
    for (_, Skv, d) in KV4_DECODE_SHAPES:
        us, cells = {}, []
        for build in KV4_BUILDS:
            fmt, softmax = BUILDS[build]
            sec = measure(build, Skv, d, batch, heads)
            if sec is None:
                cells.append(f"{'n/a':>10} {'':>5}")
                continue
            us[build] = sec * 1e6
            nbytes = stored_bytes(Skv, d, batch, heads, fmt)
            keys = Skv * batch * heads
            cells.append(f"{sec * 1e6:>10.1f} {nbytes / sec / 1e12:>5.2f}")
            rows.append([build, fmt, int(softmax), Skv, d, batch * heads, sec * 1e6,
                         keys / sec, nbytes, nbytes / sec / 1e12])
        ratio = lambda a, b: f"{us[a] / us[b]:.2f}" if a in us and b in us else " n/a"
        print(f"{Skv:>6} {d:>4} | " + " | ".join(cells) + f" | {ratio('C', 'A')}  {ratio('D', 'B')}")
    with open("results/kv4_decode.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "format", "softmax", "S_kv", "d", "BH", "us", "keys_per_s",
                    "stored_bytes", "TB_s_stored"])
        w.writerows(rows)
    print("\nC/A below 1 means the 4 bit kernel is faster than the baseline."
          "\nwrote results/kv4_decode.csv")


def split_sweep(batch, heads):
    rows = []
    shapes = [(Skv, d) for (_, Skv, d) in KV4_DECODE_SHAPES if d == 128]
    print(f"{'Skv':>6} {'build':>5} | " + " ".join(f"{n:>8}" for n in SPLIT_COUNTS) + "   (us; * marks the best)")
    for Skv, d in shapes:
        for build in ("A", "C"):
            times = {}
            for n in SPLIT_COUNTS:
                if n > max(1, Skv // 32):
                    continue
                os.environ["DECODE_NUM_SPLITS"] = str(n)
                sec = measure(build, Skv, d, batch, heads)
                if sec is not None:
                    times[n] = sec * 1e6
                    rows.append([build, Skv, d, n, sec * 1e6])
            os.environ.pop("DECODE_NUM_SPLITS", None)
            if not times:
                print(f"{Skv:>6} {build:>5} | n/a")
                continue
            best = min(times, key=times.get)
            print(f"{Skv:>6} {build:>5} | " + " ".join(
                (f"{times[n]:>7.1f}" + ("*" if n == best else " ")) if n in times else f"{'':>8}"
                for n in SPLIT_COUNTS))
    with open("results/kv4_splits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["build", "S_kv", "d", "num_splits", "us"])
        w.writerows(rows)
    print("\nwrote results/kv4_splits.csv")


def k8v4_by_builds(batch, heads, unpacks, stubs):
    """Builds A, C and E (and B, D, G with stubs) over every shape, once per key decoder.
    DECODE_UNROLL and DECODE_NUM_SPLITS are read from the environment as for every build."""
    builds = ("A", "B", "C", "D", "E", "G") if stubs else ("A", "C", "E")
    unroll = os.environ.get("DECODE_UNROLL", "8")
    header = ["build", "format", "softmax", "k8_unpack", "unroll", "S_kv", "d", "BH", "us",
              "keys_per_s", "stored_bytes", "TB_s_stored"]
    for unpack in unpacks:
        os.environ["DECODE_K8_UNPACK"] = str(unpack)
        rows = []
        print(f"\nDECODE_K8_UNPACK={unpack}, DECODE_UNROLL={unroll}")
        print(f"{'Skv':>6} {'d':>4} | " + " | ".join(f"{b + ' us':>10} {'TB/s':>5}" for b in builds)
              + " |  E/A   E/C")
        for (_, Skv, d) in KV4_DECODE_SHAPES:
            us, cells = {}, []
            for build in builds:
                fmt, softmax = BUILDS[build]
                sec = measure(build, Skv, d, batch, heads)
                if sec is None:
                    cells.append(f"{'n/a':>10} {'':>5}")
                    continue
                us[build] = sec * 1e6
                nbytes = stored_bytes(Skv, d, batch, heads, fmt)
                keys = Skv * batch * heads
                cells.append(f"{sec * 1e6:>10.1f} {nbytes / sec / 1e12:>5.2f}")
                rows.append([build, fmt, int(softmax), unpack, unroll, Skv, d, batch * heads,
                             sec * 1e6, keys / sec, nbytes, nbytes / sec / 1e12])
            ratio = lambda a, b: f"{us[a] / us[b]:.2f}" if a in us and b in us else " n/a"
            print(f"{Skv:>6} {d:>4} | " + " | ".join(cells) + f" | {ratio('E', 'A'):>5} {ratio('E', 'C'):>5}")
        path = f"results/k8v4_unpack{unpack}_unroll{unroll}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        print(f"wrote {path}")
    os.environ.pop("DECODE_K8_UNPACK", None)
    print("\nE/A below 1 means k8v4 is faster than BF16; E/C above 1 means it trails kv4.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", action="store_true", help="sweep the split count for builds A and C")
    p.add_argument("--k8v4", action="store_true", help="builds A, C and E, once per DECODE_K8_UNPACK")
    p.add_argument("--stubs", action="store_true", help="with --k8v4, add the stub builds B, D and G")
    p.add_argument("--k8-unpack", type=int, nargs="+", default=[0, 1], choices=[0, 1])
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--heads", type=int, default=HEADS)
    args = p.parse_args()
    assert torch.cuda.is_available(), "no CUDA device"
    os.makedirs("results", exist_ok=True)
    print(f"{torch.cuda.get_device_name(0)}, batch={args.batch}, heads={args.heads}\n")
    if args.k8v4:
        k8v4_by_builds(args.batch, args.heads, args.k8_unpack, args.stubs)
    else:
        (split_sweep if args.splits else shapes_by_builds)(args.batch, args.heads)


if __name__ == "__main__":
    main()
