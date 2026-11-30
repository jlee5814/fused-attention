"""What a quantized KV cache does to a real model's output.

    python -m quality.kv_quality --model Qwen/Qwen3-0.6B --windows 32

Every attention layer's keys and values are rounded through a cache format before
attention reads them, the way a quantized KV cache would store them, then the model's
perplexity on WikiText-2 (test split) is measured. Formats:

    bf16      the model as is (the reference)
    fp8       each element cast to E4M3, no scale (SGLang's fp8_e4m3 KV cache default)
    kv4       the 4.5 bit record in fused_attention/kv4.py (E2M1, E4M3 scale per 16)
    kv4-k     kv4 on keys only, values left as they are
    kv4-v     kv4 on values only
    k8v4      fp8 keys, kv4 values (200 bytes per token and head at d = 128, against 512 in BF16)
    kv4h      kv4 on both, with keys rotated by a normalized Hadamard matrix before rounding and
              rotated back after. Rotating the query by the same matrix instead gives the same
              scores, so a kernel would rotate keys once when writing and the query once per step.

Keys are rounded after RoPE (and Qwen3's key norm), which is what a cache stores.
Within one window every query also reads its own rounded key, so this slightly
overstates the error of decode, where only past keys come from the cache.

A second pass measures each layer's attention output error on real K and V (relative
L2 against the unrounded output), the metric the random data figure in the write-up
used, and the keys' largest magnitude against their RMS per layer.
"""

import argparse
import json
import math
import time

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from fused_attention import kv4

FORMATS = ("bf16", "fp8", "kv4", "kv4-k", "kv4-v", "k8v4", "kv4h")
STATE = {"fmt": "bf16", "probe": None}


def _fp8_round(x):
    """Nearest E4M3 value, element by element, no scale; |x| above 448 saturates."""
    table = kv4.e4m3_table(x.device)[0:127]            # +0 .. 448, ascending
    a = x.float().abs().clamp(max=448.0).contiguous()
    hi = torch.searchsorted(table, a).clamp(1, table.numel() - 1)
    lo = hi - 1
    pick_hi = (table[hi] - a) < (a - table[lo])
    mag = torch.where(pick_hi, table[hi], table[lo])
    return torch.where(x < 0, -mag, mag).to(x.dtype)


def _kv4_round(x):
    return kv4.unpack(kv4.pack(x), x.shape[-1]).to(x.dtype)


_HADAMARD = {}


def _hadamard(d, device):
    """Normalized Sylvester Hadamard matrix of size d (a power of two): orthogonal and symmetric."""
    if (d, device) not in _HADAMARD:
        h = torch.ones(1, 1)
        while h.shape[0] < d:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HADAMARD[(d, device)] = (h / d ** 0.5).to(device)
    return _HADAMARD[(d, device)]


def _kv4h_round(x):
    h = _hadamard(x.shape[-1], x.device)
    return (_kv4_round((x.float() @ h)).float() @ h).to(x.dtype)


def round_kv(key, value, fmt):
    if fmt == "fp8":
        return _fp8_round(key), _fp8_round(value)
    if fmt == "kv4":
        return _kv4_round(key), _kv4_round(value)
    if fmt == "kv4-k":
        return _kv4_round(key), value
    if fmt == "kv4-v":
        return key, _kv4_round(value)
    if fmt == "k8v4":
        return _fp8_round(key), _kv4_round(value)
    if fmt == "kv4h":
        return _kv4h_round(key), _kv4_round(value)
    return key, value


def rounded_attention(module, query, key, value, attention_mask, **kwargs):
    probe = STATE["probe"]
    if probe is not None:
        ref, _ = sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        kf = key.float()
        layer = probe.setdefault(module.layer_idx, {"amax_over_rms": [], **{f: [] for f in FORMATS[1:]}})
        layer["amax_over_rms"].append((kf.abs().amax() / kf.pow(2).mean().sqrt()).item())
        for fmt in FORMATS[1:]:
            k, v = round_kv(key, value, fmt)
            out, _ = sdpa_attention_forward(module, query, k, v, attention_mask, **kwargs)
            layer[fmt].append(((out.float() - ref.float()).norm() / ref.float().norm()).item())
        return ref, None
    k, v = round_kv(key, value, STATE["fmt"])
    return sdpa_attention_forward(module, query, k, v, attention_mask, **kwargs)


AttentionInterface.register("rounded_kv", rounded_attention)


def wikitext_windows(tok, length, count):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = min(count, ids.numel() // length)
    return [ids[i * length:(i + 1) * length] for i in range(n)], ids.numel()


@torch.no_grad()
def perplexity(model, windows, device):
    nll, n = 0.0, 0
    for w in windows:
        x = w[None].to(device)
        out = model(x, labels=x)
        nll += out.loss.item() * (x.shape[1] - 1)
        n += x.shape[1] - 1
    return math.exp(nll / n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--windows", type=int, default=32)
    p.add_argument("--probe-windows", type=int, default=4)
    p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default="results/quality_qwen3_0.6b.json")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="rounded_kv").to(args.device).eval()
    windows, total = wikitext_windows(tok, args.length, args.windows)
    print(f"{args.model} on {args.device}: {len(windows)} windows of {args.length} tokens "
          f"(of {total} in WikiText-2 test)")

    result = {"model": args.model, "length": args.length, "windows": len(windows), "ppl": {}}
    for fmt in FORMATS:
        STATE["fmt"] = fmt
        t = time.time()
        result["ppl"][fmt] = perplexity(model, windows, args.device)
        base = result["ppl"]["bf16"]
        print(f"  {fmt:6s} perplexity {result['ppl'][fmt]:8.3f}  ({result['ppl'][fmt] / base - 1:+.2%})"
              f"  {time.time() - t:5.1f} s")

    STATE["fmt"], STATE["probe"] = "bf16", {}
    with torch.no_grad():
        for w in windows[:args.probe_windows]:
            model(w[None].to(args.device))
    probe, STATE["probe"] = STATE["probe"], None
    mean = lambda xs: sum(xs) / len(xs)
    layers = sorted(probe)
    result["attn_rel_err"] = {f: [mean(probe[i][f]) for i in layers] for f in FORMATS[1:]}
    result["key_amax_over_rms"] = [mean(probe[i]["amax_over_rms"]) for i in layers]
    print("  attention output relative L2 error, mean over layers (worst layer):")
    for f in FORMATS[1:]:
        e = result["attn_rel_err"][f]
        print(f"    {f:6s} {mean(e):.3f}  (layer {e.index(max(e))}: {max(e):.3f})")
    r = result["key_amax_over_rms"]
    print(f"  key max |k| / RMS per layer: median {sorted(r)[len(r) // 2]:.1f}, "
          f"max {max(r):.1f} (layer {r.index(max(r))})")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
