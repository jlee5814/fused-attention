"""Three checks on sg-mx, SGLang's FP4MXBlock16 KV rounding, on real keys and values.

    python tools/pod_sgmx_check.py --model Qwen/Qwen3-4B --length 32768 --device cuda --out results/sgmx-check
    python tools/pod_sgmx_check.py --model Qwen/Qwen3-0.6B --length 2048 --device mps \
        --layers 0,7,14,20,27 --out <dir>

Inputs: one PG19 window of --length tokens (the first book long enough, as the harness
picks it) and the exact recall context of --length tokens. The model runs through the
harness's attention function, rounded_attention in quality/kv_quality.py; a wrapper
registered under the same name copies the keys and values it receives at --layers
(post RoPE, post key norm) and then calls it unchanged.

(a) Equality. For each captured tensor, sg_mx_round (quality/sg_formats.py, SGLang's
    @torch.compile batched_quantize and batched_dequantize, called as the harness calls
    it) against eager_mx_round below, an FP32 transcription of the same two functions.
    Pass means no element of the rounded tensor differs numerically (a != b, so -0.0
    equals +0.0) and no packed code byte or scale byte differs. Bitwise differences in
    the rounded tensor are reported too, split into signed zeros (both zero, signs
    differ: information only) and any others. The torch._dynamo counters, the compiled cache entries per function, and the
    shapes the harness passed show whether compiled code ran at every shape. SGLang's
    own functions run eager on BF16 input differ from both on a small share of blocks
    (their division and log2 round to BF16); that count shows the check could tell a
    silent eager fallback from compiled code.
(b) Rounding error. RMS(rounded minus original) / RMS(original), keys and values apart,
    for sg-mx, sg-mx-56225 (SGLang PR 56225's batched_quantize), sg-nvfp4, fp4_e4m3_block16
    (SGLang PR 55684), kv4 and k8v4,
    on the same captured tensors. Also the share of blocks where PR 56225 stores a scale
    byte one lower than main (the exponent below the ceiling); any other change of scale
    byte is counted apart and should be zero.
(c) Where the damage starts. On the PG19 window, the harness probe (STATE["probe"]) runs
    at every layer; the wrapper also splits each format's attention output error by
    query position: relative L2 against the bf16 output over queries 0 to 2k, 2k to 8k,
    8k to 32k. Each layer reads the bf16 model's own inputs, so the error is local to
    the layer, not accumulated. The whole layer number must match the probe's.
"""

import argparse
import json
import logging
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer

from quality import kv_quality as kq
from quality import sg_formats as sg

ERR_FORMATS = ("sg-mx", "sg-mx-56225", "sg-nvfp4", "fp4_e4m3_block16", "kv4", "k8v4")  # check (b)
PROBE_FORMATS = ("bf16", "sg-mx", "sg-nvfp4", "k8v4")     # check (c)
QUERY_BUCKETS = ((0, 2048, "0-2k"), (2048, 8192, "2k-8k"), (8192, 32768, "8k-32k"),
                 (32768, 65536, "32k-64k"), (65536, 131072, "64k-128k"))
E2M1_MAX = 6.0
E2M1_BOUNDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
E2M1_MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

CAP = {"layers": set(), "kv": {}, "buckets": None, "split": {}}
CALLS = {"count": 0, "shapes": {}}


def eager_mx_quantize(t):
    """FP32 transcription of FP4MXBlock16KVQuantizeUtil.batched_quantize, eager.
    [B, M, N] -> (uint8 [B, M, N/2], uint8 [B, M*N/16])."""
    b, m, n = t.shape
    blocks = t.float().reshape(b, m * n // 16, 16)
    block_max = blocks.abs().amax(-1, keepdim=True)
    scale_exp = torch.ceil(torch.log2(torch.clamp(block_max / E2M1_MAX, min=1e-10)))
    scale_bytes = (scale_exp + 127).squeeze(-1).to(torch.uint8)
    scaled = blocks / torch.exp2(scale_exp)
    sign = (scaled < 0).to(torch.uint8) << 3
    bounds = torch.tensor(E2M1_BOUNDS, dtype=torch.float32, device=t.device)
    mag = (scaled.abs().unsqueeze(-1) >= bounds).sum(-1).to(torch.uint8)
    codes = (sign + mag).reshape(b, m, n)
    packed = (codes[..., 1::2] << 4) + codes[..., 0::2]
    return packed, scale_bytes


def eager_mx_dequantize(packed, scale_bytes, dtype):
    """FP32 transcription of batched_dequantize, eager."""
    b, m, n_half = packed.shape
    n = n_half * 2
    codes = torch.empty(b, m, n, dtype=torch.uint8, device=packed.device)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = (packed >> 4) & 0x0F
    values = torch.tensor(E2M1_MAG, dtype=torch.float32, device=packed.device)[(codes & 0x07).long()]
    values = torch.where((codes & 0x08) != 0, -values, values).reshape(b, m * n // 16, 16)
    out = values * torch.exp2(scale_bytes.float() - 127).unsqueeze(-1)
    return out.reshape(b, m, n).to(dtype)


def eager_mx_round(x):
    packed, scales = eager_mx_quantize(sg._flat(x))
    return eager_mx_dequantize(packed, scales, x.dtype).reshape(x.shape)


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t


def n_diff(a, b):
    return int((_bits(a) != _bits(b)).sum().item())


def value_diff(a, b):
    """Numeric and bitwise comparison of two float tensors of one dtype."""
    bitwise = _bits(a) != _bits(b)
    both_zero = (a == 0) & (b == 0)
    signed_zero = both_zero & (torch.signbit(a) != torch.signbit(b))
    return {"bitwise": int(bitwise.sum().item()),
            "numeric": int((a != b).sum().item()),
            "max_abs": (a.float() - b.float()).abs().max().item(),
            "signed_zero": int(signed_zero.sum().item()),
            "other_bitwise": int((bitwise & ~signed_zero).sum().item())}


def rel_rms(rounded, x):
    xf = x.float()
    return ((rounded.float() - xf).pow(2).mean().sqrt() / xf.pow(2).mean().sqrt()).item()


def rel_l2(out, ref):
    return ((out.float() - ref.float()).norm() / ref.float().norm()).item()


def counted_sg_mx_round(fn):
    def f(x):
        CALLS["count"] += 1
        key = str(tuple(x.shape))
        CALLS["shapes"][key] = CALLS["shapes"].get(key, 0) + 1
        return fn(x)
    return f


def capture_attention(module, query, key, value, attention_mask, **kwargs):
    """Copy what rounded_attention receives, split the probe's error by query bucket,
    then hand over to rounded_attention unchanged."""
    i = module.layer_idx
    if i in CAP["layers"]:
        CAP["kv"][i] = (key.detach().clone(), value.detach().clone())
    if CAP["buckets"] is not None:
        ref, _ = kq.sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
        row = CAP["split"].setdefault(i, {})
        for fmt in PROBE_FORMATS[1:]:
            k, v = kq.round_kv(key, value, fmt)
            out, _ = kq.sdpa_attention_forward(module, query, k, v, attention_mask, **kwargs)
            cells = {"whole": rel_l2(out, ref)}
            for lo, hi, label in CAP["buckets"]:          # out is [B, S, H, d]
                cells[label] = rel_l2(out[:, lo:hi], ref[:, lo:hi])
            row[fmt] = cells
        del ref, out
    return kq.rounded_attention(module, query, key, value, attention_mask, **kwargs)


def check_a(x, name):
    """sg_mx_round as the harness calls it, against the eager FP32 transcription."""
    flat = sg._flat(x)
    compiled = kq._ROUNDERS["sgmx"]()(x)
    eager = eager_mx_round(x)
    c_packed, c_scales = sg.MX16.batched_quantize(flat)
    e_packed, e_scales = eager_mx_quantize(flat)
    orig_q = sg.MX16.batched_quantize._torchdynamo_orig_callable
    orig_d = sg.MX16.batched_dequantize._torchdynamo_orig_callable
    bf_packed, bf_scales = orig_q(flat)
    eager_bf16 = orig_d(bf_packed, bf_scales, dtype=x.dtype).reshape(x.shape)
    blocks = flat.numel() // 16
    d = value_diff(compiled, eager)
    return {"tensor": name, "shape": list(x.shape), "elements": x.numel(), "blocks": blocks,
            "diff_elements": d["bitwise"], "diff_numeric": d["numeric"], "max_abs_diff": d["max_abs"],
            "diff_signed_zero": d["signed_zero"], "diff_other": d["other_bitwise"],
            "diff_codes": n_diff(c_packed, e_packed), "diff_scale_bytes": n_diff(c_scales, e_scales),
            "codes_negative_zero": int(((e_packed & 0x0F) == 0x8).sum().item() + ((e_packed >> 4) == 0x8).sum().item()),
            "nan_compiled": int(torch.isnan(compiled).sum().item()),
            "eager_bf16_diff_elements": value_diff(eager_bf16, eager)["numeric"],
            "eager_bf16_diff_scale_bytes": n_diff(bf_scales, e_scales)}


def check_b(key, value):
    row = {}
    for fmt in ERR_FORMATS:
        k, v = kq.round_kv(key, value, fmt)
        row[fmt] = {"k": rel_rms(k, key), "v": rel_rms(v, value)}
    row["pr56225_scale"] = {}
    for side, x in (("k", key), ("v", value)):
        main = sg.mx_scale_bytes(x, "sg-mx").int()
        pr = sg.mx_scale_bytes(x, "sg-mx-56225").int()
        row["pr56225_scale"][side] = {"blocks": main.numel(), "lower": int((pr == main - 1).sum().item()),
                                      "other": int(((pr != main) & (pr != main - 1)).sum().item())}
    return row


def dynamo_report(limit_warnings):
    from torch._dynamo.eval_frame import _debug_get_cache_entry_list
    from torch._dynamo.utils import counters
    cfg = torch._dynamo.config
    limit = getattr(cfg, "recompile_limit", None) or getattr(cfg, "cache_size_limit", None)
    entries = {name: len(_debug_get_cache_entry_list(
        getattr(sg.MX16, name)._torchdynamo_orig_callable.__code__))
        for name in ("batched_quantize", "batched_dequantize")}
    frames = dict(counters.get("frames", {}))
    return {"counters": {k: dict(v) for k, v in counters.items()},
            "cache_entries": entries, "recompile_limit": limit,
            "recompiles": frames.get("total", 0) - len(entries),
            "frames_failed": frames.get("total", 0) - frames.get("ok", 0),
            "graph_breaks": sum(counters.get("graph_break", {}).values()),
            "unimplemented": sum(counters.get("unimplemented", {}).values()),
            "limit_warnings": limit_warnings,
            "harness_calls": CALLS["count"], "harness_shapes": CALLS["shapes"]}


class _LimitWatch(logging.Handler):
    """Dynamo logs a warning and falls back to eager when a function exceeds its recompile limit."""
    def __init__(self):
        super().__init__(logging.WARNING)
        self.hits = []

    def emit(self, record):
        msg = record.getMessage()
        if "limit" in msg and ("recompile" in msg or "cache_size" in msg):
            self.hits.append(msg.splitlines()[0])


def summarize(res):
    lines = []
    p = lines.append
    a, dyn = res["a"], res["dynamo"]
    diff = sum(r["diff_numeric"] + r["diff_codes"] + r["diff_scale_bytes"] for r in a)
    compiled_everywhere = (dyn["frames_failed"] == 0 and dyn["graph_breaks"] == 0 and not dyn["limit_warnings"]
                           and all(0 < n <= dyn["recompile_limit"] for n in dyn["cache_entries"].values()))
    ok = diff == 0 and compiled_everywhere
    p(f"{res['model']} on {res['device']}, {res['length']} tokens; layers {res['layers']}; "
      f"inputs {', '.join(res['inputs'])}")
    p("")
    p(f"(a) sg_mx_round (compiled, as the harness calls it) against the eager FP32 transcription: "
      f"{'PASS' if ok else 'FAIL'}")
    elements = sum(r["elements"] for r in a)
    blocks = sum(r["blocks"] for r in a)
    p(f"    {len(a)} tensors, {elements} elements, {blocks} blocks of 16")
    p(f"    rounded elements differing numerically {sum(r['diff_numeric'] for r in a)}, max |difference| "
      f"{max(r['max_abs_diff'] for r in a):.3g}; packed code bytes {sum(r['diff_codes'] for r in a)}, "
      f"scale bytes {sum(r['diff_scale_bytes'] for r in a)}; NaN {sum(r['nan_compiled'] for r in a)}")
    p(f"    rounded elements differing bitwise {sum(r['diff_elements'] for r in a)}: signed zeros "
      f"{sum(r['diff_signed_zero'] for r in a)} (information only), other {sum(r['diff_other'] for r in a)}; "
      f"code 0x8 (negative zero) stored {sum(r['codes_negative_zero'] for r in a)} times")
    p(f"    SGLang eager on BF16 input differs from the transcription numerically in "
      f"{sum(r['eager_bf16_diff_elements'] for r in a)} elements and {sum(r['eager_bf16_diff_scale_bytes'] for r in a)} scale bytes (an eager fallback would show here)")
    p(f"    dynamo: frames {dyn['counters'].get('frames', {})}, unique graphs "
      f"{dyn['counters'].get('stats', {}).get('unique_graphs')}, recompiles {dyn['recompiles']}, "
      f"failed frames {dyn['frames_failed']}, graph breaks {dyn['graph_breaks']}, "
      f"limit warnings {len(dyn['limit_warnings'])}")
    p(f"    cache entries {dyn['cache_entries']} (limit {dyn['recompile_limit']}); harness called sg_mx_round "
      f"{dyn['harness_calls']} times at shapes {dyn['harness_shapes']}")
    if not compiled_everywhere:
        p("    compiled code did not run at every shape: see the dynamo block in check.json")
    if any(r["diff_other"] for r in a):
        p("    some bitwise differences are not signed zeros: see diff_other in check.json")
    p("")
    p("(b) RMS(rounded - original) / RMS(original), mean over the captured layers and inputs")
    p(f"    {'format':16s} {'keys':>8s} {'values':>8s} | keys by layer ({res['inputs'][0]})")
    for fmt in ERR_FORMATS:
        cells = [res["b"][inp][str(i)][fmt] for inp in res["inputs"] for i in res["layers"]]
        mk = sum(c["k"] for c in cells) / len(cells)
        mv = sum(c["v"] for c in cells) / len(cells)
        per = " ".join(f"L{i} {res['b'][res['inputs'][0]][str(i)][fmt]['k']:.4f}" for i in res["layers"])
        p(f"    {fmt:16s} {mk:8.4f} {mv:8.4f} | {per}")
    p("    values by layer:")
    for fmt in ERR_FORMATS:
        per = " ".join(f"L{i} {res['b'][res['inputs'][0]][str(i)][fmt]['v']:.4f}" for i in res["layers"])
        p(f"    {fmt:16s} {per}")
    for inp in res["inputs"][1:]:
        p(f"    {inp}: " + "  ".join(
            f"{fmt} k {sum(res['b'][inp][str(i)][fmt]['k'] for i in res['layers']) / len(res['layers']):.4f} "
            f"v {sum(res['b'][inp][str(i)][fmt]['v'] for i in res['layers']) / len(res['layers']):.4f}"
            for fmt in ERR_FORMATS))
    p("    PR 56225 scale byte one lower than main (exponent below the ceiling), share of blocks:")
    for inp in res["inputs"]:
        for side in ("k", "v"):
            cells = {i: res["b"][inp][str(i)]["pr56225_scale"][side] for i in res["layers"]}
            tot = sum(c["blocks"] for c in cells.values())
            low = sum(c["lower"] for c in cells.values())
            other = sum(c["other"] for c in cells.values())
            per = " ".join(f"L{i} {c['lower'] / c['blocks']:.4f}" for i, c in cells.items())
            p(f"    {inp:6s} {'keys' if side == 'k' else 'values':6s} {low / tot:.4f} of {tot} blocks "
              f"(other changes {other}) | {per}")
    p("")
    c = res["c"]
    labels = [b[2] for b in res["buckets"]]
    rank = labels[-1]
    p(f"(c) attention output relative L2 against bf16 on the PG19 window, by query position; each layer "
      f"reads bf16 inputs. Five layers with the largest sg-mx error in the {rank} bucket:")
    fmts = PROBE_FORMATS[1:]
    p(f"    {'layer':>5s} " + " ".join(f"{f:>9s}" for f in fmts) + "   | sg-mx " + " ".join(labels))
    top = sorted(c, key=lambda i: -c[i]["sg-mx"][rank])[:5]
    for i in top:
        p(f"    {i:>5s} " + " ".join(f"{c[i][f][rank]:9.4f}" for f in fmts)
          + "   | " + " ".join(f"{c[i]['sg-mx'][b]:.4f}" for b in labels))
    mean = lambda f, b: sum(c[i][f][b] for i in c) / len(c)
    p(f"    {'mean':>5s} " + " ".join(f"{mean(f, rank):9.4f}" for f in fmts)
      + "   | " + " ".join(f"{mean('sg-mx', b):.4f}" for b in labels))
    p(f"    whole layer numbers match the harness probe: max difference {res['probe_match']:.2e}")
    if len(labels) < len(QUERY_BUCKETS):
        p(f"    the window has {res['length']} tokens, so only {', '.join(labels)} exist")
    return "\n".join(lines) + "\n"


def layer_table(res):
    labels = [b[2] for b in res["buckets"]]
    fmts = PROBE_FORMATS[1:]
    head = f"{'layer':>5s} " + " ".join(f"{f + ' ' + b:>16s}" for f in fmts for b in labels + ['whole'])
    rows = [head]
    for i in sorted(res["c"], key=int):
        rows.append(f"{i:>5s} " + " ".join(f"{res['c'][i][f][b]:16.4f}" for f in fmts for b in labels + ["whole"]))
    return "\n".join(rows) + "\n"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--length", type=int, default=32768)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--layers", default="0,9,18,27,35")
    ap.add_argument("--out", default="results/sgmx-check")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]
    watch = _LimitWatch()
    logging.getLogger("torch._dynamo").addHandler(watch)
    sg.sg_mx_round = counted_sg_mx_round(sg.sg_mx_round)  # kq resolves it by name at call time
    AttentionInterface.register("rounded_kv", capture_attention)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="rounded_kv").to(args.device).eval()
    n_layers = model.config.num_hidden_layers
    assert all(0 <= i < n_layers for i in layers), f"--layers outside 0..{n_layers - 1}"
    windows, data = kq.load_windows(tok, "pg19", args.length, 1)
    assert windows, f"no PG19 window of {args.length} tokens"
    recall_ids, _, recall_info = kq.recall_prompt(tok, args.length)
    inputs = {"pg19": windows[0], "recall": recall_ids}
    buckets = [b for b in QUERY_BUCKETS if b[0] < args.length]
    kq.FORMATS = PROBE_FORMATS
    kq.STATE["fmt"] = "bf16"
    res = {"model": args.model, "device": args.device, "length": args.length, "layers": layers,
           "inputs": list(inputs), "data": data, "recall": recall_info, "buckets": buckets,
           "env": {"torch": torch.__version__, "cuda": torch.version.cuda,
                   "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device,
                   "sglang_sha": sg.SGLANG_SHA, "sglang_ref_sha256": sg.REF_SHA256,
                   "sglang_platform": sg.PLATFORM_SOURCE,
                   "pr56225_head": sg.PR56225_HEAD, "pr56225_ref_sha256": sg.REF_56225_SHA256},
           "a": [], "b": {}, "timing": {}}
    print(f"{args.model} on {args.device}: {n_layers} layers, inputs "
          + ", ".join(f"{k} {v.numel()} tokens" for k, v in inputs.items()), flush=True)

    for name, ids in inputs.items():
        t = time.time()
        CAP["layers"], CAP["kv"] = set(layers), {}
        probe = name == "pg19"
        CAP["buckets"] = buckets if probe else None
        kq.STATE["probe"] = {} if probe else None
        model.model(input_ids=ids[None].to(args.device), use_cache=False)
        if probe:
            harness = kq.STATE["probe"]
            res["c"] = {str(i): v for i, v in CAP["split"].items()}
            res["probe_match"] = max(abs(harness[i][f][0] - CAP["split"][i][f]["whole"])
                                     for i in harness for f in PROBE_FORMATS[1:])
            kq.STATE["probe"], CAP["buckets"] = None, None
        res["timing"][f"forward_{name}"] = time.time() - t
        t = time.time()
        res["b"][name] = {}
        for i in layers:
            key, value = CAP["kv"][i]
            for side, x in (("k", key), ("v", value)):
                row = check_a(x, f"{name} layer {i} {side}")
                res["a"].append(row)
                print(f"  (a) {row['tensor']:24s} numeric {row['diff_numeric']} bitwise {row['diff_elements']} "
                      f"signed zero {row['diff_signed_zero']} other {row['diff_other']} codes {row['diff_codes']} "
                      f"scales {row['diff_scale_bytes']}  eager bf16 diff {row['eager_bf16_diff_elements']}",
                      flush=True)
            res["b"][name][str(i)] = check_b(key, value)
        CAP["kv"] = {}
        res["timing"][f"checks_{name}"] = time.time() - t
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    res["dynamo"] = dynamo_report(watch.hits)
    (out / "check.json").write_text(json.dumps(res, indent=1))
    (out / "c_by_layer.txt").write_text(layer_table(res))
    text = summarize(res)
    (out / "summary.txt").write_text(text)
    print(text, end="")
    print(f"wrote {out}/check.json, summary.txt, c_by_layer.txt")


if __name__ == "__main__":
    main()
