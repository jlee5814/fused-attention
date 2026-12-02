"""Shared pieces of the 4 bit KV decode benchmarks (docs/kv4-decode.md)."""

import torch

from fused_attention import (
    fused_attention, fused_attention_decode_stub, fused_attention_k8v4, fused_attention_kv4,
)
from fused_attention import k8v4, kv4

# Build -> (format, softmax). A: baseline. B: BF16 loads only. C: the variant. D: 4 bit loads and unpack only.
# E: FP8 keys with 4 bit values. G: E with the softmax removed (loads and unpack only).
BUILDS = {
    "A": ("bf16", True),
    "B": ("bf16", False),
    "C": ("kv4", True),
    "D": ("kv4", False),
    "E": ("k8v4", True),
    "G": ("k8v4", False),
}


def make_inputs(Skv, d, batch, heads, fmt, device="cuda", seed=0):
    """q, k, v for one shape. K and V are generated in BF16 and, for kv4 and k8v4,
    packed from the same values, so every build attends over the same cache."""
    torch.manual_seed(seed)
    q = torch.randn(batch, heads, 1, d, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch, heads, Skv, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(batch, heads, Skv, d, device=device, dtype=torch.bfloat16)
    if fmt == "kv4":
        k, v = kv4.pack(k), kv4.pack(v)
    elif fmt == "k8v4":
        k, v = k8v4.pack_fp8(k), kv4.pack(v)
    return q, k, v


def kernel(build):
    fmt, softmax = BUILDS[build]
    if fmt == "bf16":
        return fused_attention if softmax else fused_attention_decode_stub
    if fmt == "k8v4":
        return lambda q, k, v: fused_attention_k8v4(q, k, v, stub=not softmax)
    return lambda q, k, v: fused_attention_kv4(q, k, v, stub=not softmax)


def stored_bytes(Skv, d, batch, heads, fmt):
    """Bytes of K and V the kernel must read for one call."""
    if fmt == "k8v4":
        return k8v4.record_bytes_k8v4(d) * Skv * batch * heads
    per_vector = 2 * d if fmt == "bf16" else kv4.record_bytes(d)
    return 2 * per_vector * Skv * batch * heads


def time_min(fn, q, k, v, warmup=300, iters=50):
    """Seconds, minimum over `iters`, timed with CUDA events as bench/benchmark.py does.

    The A100 needs a few hundred calls to reach full clocks: with 10 warm-up calls the
    4096 key shape read 465.8 us, with 300 or more it reads 397 us."""
    for _ in range(warmup):
        fn(q, k, v)
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn(q, k, v)
        end.record()
        torch.cuda.synchronize()
        best = min(best, start.elapsed_time(end) / 1e3)
    return best


def not_implemented(error):
    text = str(error)
    return "not implemented" in text or "not built" in text
