"""Run one decode shape and one build in a loop. The target for `ncu`.

    python -m bench.one_shape --skv 4096 --d 128 --build A
    ncu --set full -k regex:decode_partials --launch-skip 20 --launch-count 1 \\
        -o decode_A python -m bench.one_shape --skv 4096 --d 128 --build A --iters 30

Builds are described in docs/kv4-decode.md. DECODE_NUM_SPLITS overrides the split count.
"""

import argparse

import torch

from bench.kv4_common import BUILDS, kernel, make_inputs, stored_bytes, time_min
from bench.shapes import BATCH, HEADS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skv", type=int, required=True)
    p.add_argument("--d", type=int, default=128, choices=(64, 128))
    p.add_argument("--build", default="A", choices=sorted(BUILDS))
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--heads", type=int, default=HEADS)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=300)
    args = p.parse_args()

    assert torch.cuda.is_available(), "no CUDA device"
    fmt, softmax = BUILDS[args.build]
    q, k, v = make_inputs(args.skv, args.d, args.batch, args.heads, fmt)
    sec = time_min(kernel(args.build), q, k, v, warmup=args.warmup, iters=args.iters)
    nbytes = stored_bytes(args.skv, args.d, args.batch, args.heads, fmt)
    keys = args.skv * args.batch * args.heads
    print(
        f"build {args.build} ({fmt}, softmax={'yes' if softmax else 'stub'})  "
        f"Skv={args.skv} d={args.d} BH={args.batch * args.heads}  "
        f"{sec * 1e6:9.1f} us  {keys / sec / 1e9:6.2f} Gkeys/s  "
        f"{nbytes / sec / 1e12:5.2f} TB/s stored  ({nbytes / 2**20:.0f} MB of K and V)"
    )


if __name__ == "__main__":
    main()
