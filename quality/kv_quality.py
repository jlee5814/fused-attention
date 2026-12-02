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
    kv4h-k    rotated kv4 keys, values left as they are
    rot-id    keys rotated and rotated back with no rounding: must equal bf16
    sg-nvfp4  SGLang NVFP4KVQuantizeUtil (global scale 1.0) on K and V; -k, -v one side only.
              Needs SM100 or SM120: FlashInfer refuses fp4_quantize on SM90.
    k8-sgv4   fp8 keys, sg-nvfp4 values
    nvfp4-port, nvfp4-port-k, nvfp4-port-v, k8-nvfp4-port: the same four with the
              quantize kernel ported to PyTorch and SGLang's own dequantize (see sg_formats)
    sg-mx     SGLang FP4MXBlock16KVQuantizeUtil on K and V; -k, -v one side only
    k8-sgmxv4 fp8 keys, sg-mx values
    kv4c      keys centered, then kv4; values kv4. Centering subtracts one fixed vector per
              layer and KV head from every key and never adds it back: each query's scores
              all shift by the same amount, which softmax ignores. The vector is the mean
              key of the window itself (oracle).
    kv4ch     keys centered, then rotated as in kv4h, then kv4; values kv4
    cent-id   keys centered with no rounding: must equal bf16
    kv4c-cal, kv4ch-cal, cent-id-cal: the same three with the mean taken once from a
              calibration window (the first --length tokens of WikiText-2 train) and reused

--decode-faithful: every query reads its own key and value unrounded and only
earlier positions rounded, as in decode, where the current token's K and V come
from the projection and only the past comes from the cache.

Keys are rounded after RoPE (and Qwen3's key norm), which is what a cache stores.
Within one window every query also reads its own rounded key, so this slightly
overstates the error of decode, where only past keys come from the cache.

A second pass measures each layer's attention output error on real K and V (relative
L2 against the unrounded output), the metric the random data figure in the write-up
used, and the keys' and values' largest magnitude against their RMS per layer, over
the whole layer and inside each block of 16 (the unit a block scale covers).
"""

import argparse
import hashlib
import json
import math
import pathlib
import time

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from fused_attention import kv4

ORIGINAL = ("bf16", "fp8", "kv4", "kv4-k", "kv4-v", "k8v4", "kv4h")
SG = ("sg-nvfp4", "sg-nvfp4-k", "sg-nvfp4-v", "k8-sgv4", "sg-mx", "sg-mx-k", "sg-mx-v", "k8-sgmxv4",
      "nvfp4-port", "nvfp4-port-k", "nvfp4-port-v", "k8-nvfp4-port")
CENTERED = ("cent-id", "kv4c", "kv4ch", "cent-id-cal", "kv4c-cal", "kv4ch-cal")
ALL_FORMATS = ORIGINAL + ("kv4h-k", "rot-id") + SG + CENTERED
FORMATS = ORIGINAL
STATE = {"fmt": "bf16", "probe": None, "faithful": False, "layer": None, "calib": None}
CAL_MEAN = {}  # layer index -> mean key over the calibration window, [1, Hkv, 1, d] FP32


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


def _rot_id(x):
    h = _hadamard(x.shape[-1], x.device)
    return ((x.float() @ h) @ h).to(x.dtype)


def _key_mean(x, calibrated):
    if calibrated:
        return CAL_MEAN[STATE["layer"]].to(x.device)
    return x.float().mean(dim=2, keepdim=True)


def _centered(inner, calibrated):
    """Subtract a fixed vector per KV head from every key, round the rest, and do not add it back."""
    def f(x):
        return inner((x.float() - _key_mean(x, calibrated)).to(x.dtype))
    return f


def _sg(name):
    from quality import sg_formats
    return getattr(sg_formats, name)


def _none(x):
    return x


# format -> (key rounding, value rounding), each a function name resolved at call time
_SPEC = {
    "bf16": ("none", "none"),
    "fp8": ("fp8", "fp8"),
    "kv4": ("kv4", "kv4"),
    "kv4-k": ("kv4", "none"),
    "kv4-v": ("none", "kv4"),
    "k8v4": ("fp8", "kv4"),
    "kv4h": ("kv4h", "kv4"),
    "kv4h-k": ("kv4h", "none"),
    "rot-id": ("rot", "none"),
    "sg-nvfp4": ("sgnv", "sgnv"),
    "sg-nvfp4-k": ("sgnv", "none"),
    "sg-nvfp4-v": ("none", "sgnv"),
    "k8-sgv4": ("fp8", "sgnv"),
    "sg-mx": ("sgmx", "sgmx"),
    "sg-mx-k": ("sgmx", "none"),
    "sg-mx-v": ("none", "sgmx"),
    "k8-sgmxv4": ("fp8", "sgmx"),
    "nvfp4-port": ("nvport", "nvport"),
    "nvfp4-port-k": ("nvport", "none"),
    "nvfp4-port-v": ("none", "nvport"),
    "k8-nvfp4-port": ("fp8", "nvport"),
    "cent-id": ("cid", "none"),
    "kv4c": ("kv4c", "kv4"),
    "kv4ch": ("kv4ch", "kv4"),
    "cent-id-cal": ("cid-cal", "none"),
    "kv4c-cal": ("kv4c-cal", "kv4"),
    "kv4ch-cal": ("kv4ch-cal", "kv4"),
}
_ROUNDERS = {
    "none": lambda: _none, "fp8": lambda: _fp8_round, "kv4": lambda: _kv4_round,
    "kv4h": lambda: _kv4h_round, "rot": lambda: _rot_id,
    "sgnv": lambda: _sg("sg_nvfp4_round"), "sgmx": lambda: _sg("sg_mx_round"),
    "nvport": lambda: _sg("nvfp4_port_round"),
    "cid": lambda: _centered(_none, False), "cid-cal": lambda: _centered(_none, True),
    "kv4c": lambda: _centered(_kv4_round, False), "kv4c-cal": lambda: _centered(_kv4_round, True),
    "kv4ch": lambda: _centered(_kv4h_round, False), "kv4ch-cal": lambda: _centered(_kv4h_round, True),
}
# bytes per token and head for one side at d = 128
# (the centered arms add one d vector per layer and KV head, shared by every token: not counted)
SIDE_BYTES = {"none": 256, "rot": 256, "fp8": 128, "kv4": 72, "kv4h": 72, "sgnv": 72, "sgmx": 72, "nvport": 72,
              "cid": 256, "cid-cal": 256, "kv4c": 72, "kv4c-cal": 72, "kv4ch": 72, "kv4ch-cal": 72}
SIDE_BITS = {"none": 16, "rot": 16, "fp8": 8, "kv4": 4.5, "kv4h": 4.5, "sgnv": 4.5, "sgmx": 4.5, "nvport": 4.5,
             "cid": 16, "cid-cal": 16, "kv4c": 4.5, "kv4c-cal": 4.5, "kv4ch": 4.5, "kv4ch-cal": 4.5}


def round_kv(key, value, fmt):
    kr, vr = _SPEC[fmt]
    return _ROUNDERS[kr]()(key), _ROUNDERS[vr]()(value)


def decode_faithful_attention(module, query, key, value, k_hat, v_hat, scaling, correct_diag=True):
    """Causal attention in FP32 where query i reads rounded K and V at j < i and its own
    unrounded K and V at j = i. With correct_diag=False it reads rounded K and V everywhere,
    which is what the default path computes. Returns [B, S, H, d] like sdpa_attention_forward."""
    n_rep = query.shape[1] // key.shape[1]
    rep = lambda t: t.float().repeat_interleave(n_rep, dim=1)
    q, k, v, kh, vh = query.float(), rep(key), rep(value), rep(k_hat), rep(v_hat)
    s = query.shape[2]
    scores = torch.matmul(q, kh.transpose(-2, -1)) * scaling
    idx = torch.arange(s, device=query.device)
    if correct_diag:
        scores[..., idx, idx] = (q * k).sum(-1) * scaling
    causal = torch.ones(s, s, dtype=torch.bool, device=query.device).triu(1)
    p = torch.softmax(scores.masked_fill(causal, float("-inf")), dim=-1)
    out = torch.matmul(p, vh)
    if correct_diag:
        out = out + p[..., idx, idx].unsqueeze(-1) * (v - vh)
    return out.to(query.dtype).transpose(1, 2).contiguous()


def _block_crest(x):
    b = x.float().unflatten(-1, (x.shape[-1] // 16, 16))
    return (b.abs().amax(-1) / b.pow(2).mean(-1).sqrt().clamp(min=1e-12)).mean().item()


def rounded_attention(module, query, key, value, attention_mask, **kwargs):
    STATE["layer"] = module.layer_idx
    if STATE["calib"] is not None:
        STATE["calib"].setdefault(module.layer_idx, []).append(key.float().mean(dim=2, keepdim=True))
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    probe = STATE["probe"]
    if probe is not None:
        ref, _ = sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        kf = key.float()
        vf = value.float()
        stats = ("amax_over_rms", "v_amax_over_rms", "k_block_crest", "v_block_crest")
        layer = probe.setdefault(module.layer_idx, {**{x: [] for x in stats}, **{f: [] for f in FORMATS[1:]}})
        layer["amax_over_rms"].append((kf.abs().amax() / kf.pow(2).mean().sqrt()).item())
        layer["v_amax_over_rms"].append((vf.abs().amax() / vf.pow(2).mean().sqrt()).item())
        layer["k_block_crest"].append(_block_crest(key))
        layer["v_block_crest"].append(_block_crest(value))
        for fmt in FORMATS[1:]:
            k, v = round_kv(key, value, fmt)
            out, _ = sdpa_attention_forward(module, query, k, v, attention_mask, **kwargs)
            layer[fmt].append(((out.float() - ref.float()).norm() / ref.float().norm()).item())
        return ref, None
    k, v = round_kv(key, value, STATE["fmt"])
    if STATE["faithful"]:
        scaling = kwargs.get("scaling") or module.scaling
        return decode_faithful_attention(module, query, key, value, k, v, scaling), None
    return sdpa_attention_forward(module, query, k, v, attention_mask, **kwargs)


AttentionInterface.register("rounded_kv", rounded_attention)


def wikitext_windows(tok, length, count):
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = tok(text, return_tensors="pt").input_ids[0]
    n = min(count, ids.numel() // length)
    return [ids[i * length:(i + 1) * length] for i in range(n)], ids.numel()


@torch.no_grad()
def calibrate(model, tok, length, device):
    """Mean key per layer and KV head over the first `length` tokens of WikiText-2 train,
    which shares no text with the test windows."""
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"][:2000])
    ids = tok(text, return_tensors="pt").input_ids[0][:length]
    assert ids.numel() == length
    STATE["calib"] = {}
    model(ids[None].to(device))
    got, STATE["calib"] = STATE["calib"], None
    CAL_MEAN.clear()
    CAL_MEAN.update({i: torch.stack(v).mean(0) for i, v in got.items()})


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
    p.add_argument("--formats", default=",".join(ORIGINAL),
                   help=f"comma list from {','.join(ALL_FORMATS)}; bf16 first")
    p.add_argument("--decode-faithful", action="store_true")
    p.add_argument("--no-probe", action="store_true")
    args = p.parse_args()
    global FORMATS
    FORMATS = tuple(args.formats.split(","))
    assert FORMATS[0] == "bf16" and all(f in _SPEC for f in FORMATS), FORMATS
    STATE["faithful"] = args.decode_faithful

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="rounded_kv").to(args.device).eval()
    windows, total = wikitext_windows(tok, args.length, args.windows)
    print(f"{args.model} on {args.device}: {len(windows)} windows of {args.length} tokens "
          f"(of {total} in WikiText-2 test)")

    import transformers
    here = pathlib.Path(__file__).parent
    sha = lambda f: hashlib.sha256((here / f).read_bytes()).hexdigest()
    result = {"model": args.model, "length": args.length, "windows": len(windows),
              "decode_faithful": args.decode_faithful,
              "env": {"torch": torch.__version__, "cuda": torch.version.cuda,
                      "transformers": transformers.__version__,
                      "device": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
                      "kv_quality_sha256": sha("kv_quality.py")},
              "formats": {f: {"k": _SPEC[f][0], "v": _SPEC[f][1],
                              "k_bits": SIDE_BITS[_SPEC[f][0]], "v_bits": SIDE_BITS[_SPEC[f][1]],
                              "bytes_d128": SIDE_BYTES[_SPEC[f][0]] + SIDE_BYTES[_SPEC[f][1]]}
                          for f in FORMATS},
              "ppl": {}}
    if any(f in SG for f in FORMATS):
        from quality import sg_formats
        result["env"]["sglang_sha"] = sg_formats.SGLANG_SHA
        result["env"]["sglang_ref_sha256"] = sg_formats.REF_SHA256
        result["env"]["sglang_platform"] = sg_formats.PLATFORM_SOURCE
        try:
            import flashinfer
            result["env"]["flashinfer"] = flashinfer.__version__
        except ImportError:
            pass
    if any(f.endswith("-cal") for f in FORMATS):
        calibrate(model, tok, args.length, args.device)
        result["calibration"] = {"source": "wikitext-2-raw-v1 train, first tokens", "tokens": args.length}
    for fmt in FORMATS:
        STATE["fmt"] = fmt
        t = time.time()
        result["ppl"][fmt] = perplexity(model, windows, args.device)
        base = result["ppl"]["bf16"]
        print(f"  {fmt:6s} perplexity {result['ppl'][fmt]:8.3f}  ({result['ppl'][fmt] / base - 1:+.2%})"
              f"  {time.time() - t:5.1f} s", flush=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)

    if args.no_probe:
        print(f"wrote {args.out}")
        return
    STATE["fmt"], STATE["probe"], STATE["faithful"] = "bf16", {}, False
    with torch.no_grad():
        for w in windows[:args.probe_windows]:
            model(w[None].to(args.device))
    probe, STATE["probe"] = STATE["probe"], None
    mean = lambda xs: sum(xs) / len(xs)
    layers = sorted(probe)
    result["attn_rel_err"] = {f: [mean(probe[i][f]) for i in layers] for f in FORMATS[1:]}
    result["key_amax_over_rms"] = [mean(probe[i]["amax_over_rms"]) for i in layers]
    result["value_amax_over_rms"] = [mean(probe[i]["v_amax_over_rms"]) for i in layers]
    result["key_block16_crest"] = [mean(probe[i]["k_block_crest"]) for i in layers]
    result["value_block16_crest"] = [mean(probe[i]["v_block_crest"]) for i in layers]
    print("  attention output relative L2 error, mean over layers (worst layer):")
    for f in FORMATS[1:]:
        e = result["attn_rel_err"][f]
        print(f"    {f:6s} {mean(e):.3f}  (layer {e.index(max(e))}: {max(e):.3f})")
    r = result["key_amax_over_rms"]
    print(f"  key max |k| / RMS per layer: median {sorted(r)[len(r) // 2]:.1f}, "
          f"max {max(r):.1f} (layer {r.index(max(r))})")
    r = result["value_amax_over_rms"]
    print(f"  value max |v| / RMS per layer: median {sorted(r)[len(r) // 2]:.1f}, "
          f"max {max(r):.1f} (layer {r.index(max(r))})")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
