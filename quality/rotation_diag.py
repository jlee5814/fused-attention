"""Why rotated 4 bit keys lose or win, per layer, on real keys and queries.

    python -m quality.rotation_diag --model Qwen/Qwen3-0.6B --windows 2

For each attention layer, on the first windows of WikiText-2 test:
    key_rel_err      ||k_hat - k|| / ||k||, for kv4 and kv4h
    logit_rel_err    ||q (k_hat - k)^T|| / ||q k^T|| over causal pairs, for kv4 and kv4h
    rot_id_max_err   max |rot_back(rot(k)) - k| / max |k|: rotation alone must be exact
    crest            max |k| / RMS(k) before and after rotation, over the layer
    mean_key_frac    ||mean over tokens of k||^2 / mean over tokens of ||k||^2, per head,
                     averaged: the share of key energy common to every token. That part
                     adds the same logit to every key, so softmax ignores it, but it still
                     sets block scales. Rotation spreads it into every block.
    varying_rel_err  error on k minus its token mean, relative to that varying part
    kv4c, kv4ch      the same errors with the window's mean key subtracted before rounding
                     (and before rotating, for kv4ch); errors stay relative to ||k||
"""

import argparse
import json

import torch
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from quality import kv_quality as kq

ROWS = {}


def _logit_err(q, k, kh):
    n_rep = q.shape[1] // k.shape[1]
    k = k.float().repeat_interleave(n_rep, 1)
    kh = kh.float().repeat_interleave(n_rep, 1)
    q = q.float()
    s = q.shape[2]
    mask = torch.ones(s, s, dtype=torch.bool, device=q.device).tril()
    ref = (q @ k.transpose(-2, -1))[..., mask]
    err = (q @ (kh - k).transpose(-2, -1))[..., mask]
    return (err.norm() / ref.norm()).item()


def diag_attention(module, query, key, value, attention_mask, **kwargs):
    row = ROWS.setdefault(module.layer_idx, {})
    kf = key.float()
    h = kq._hadamard(key.shape[-1], key.device)
    kr = kf @ h
    stats = {
        "rot_id_max_err": ((kr @ h - kf).abs().max() / kf.abs().max()).item(),
        "crest": (kf.abs().amax() / kf.pow(2).mean().sqrt()).item(),
        "crest_rotated": (kr.abs().amax() / kr.pow(2).mean().sqrt()).item(),
        "block_crest": kq._block_crest(kf),
        "block_crest_rotated": kq._block_crest(kr),
    }
    mu = kf.mean(dim=2, keepdim=True)
    stats["mean_key_frac"] = (mu.pow(2).sum(-1).squeeze(-1) / kf.pow(2).sum(-1).mean(-1)).mean().item()
    var = kf - mu
    stats["block_crest_centered"] = kq._block_crest(var)
    kc = var.to(key.dtype)
    # centered arms round k - mu and are scored against k - mu: the dropped mean costs nothing
    for name, fn, target in (("kv4", kq._kv4_round, key), ("kv4h", kq._kv4h_round, key),
                             ("kv4c", kq._kv4_round, kc), ("kv4ch", kq._kv4h_round, kc)):
        tf = target.float()
        kh = fn(target)
        stats[f"key_rel_err_{name}"] = ((kh.float() - tf).norm() / kf.norm()).item()
        stats[f"logit_rel_err_{name}"] = _logit_err(query, key, kh.float() - tf + kf)
        stats[f"varying_rel_err_{name}"] = ((kh.float() - tf).norm() / var.norm()).item()
    for k, v in stats.items():
        row.setdefault(k, []).append(v)
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


AttentionInterface.register("rotation_diag", diag_attention)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--length", type=int, default=2048)
    p.add_argument("--windows", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="rotation_diag").to(args.device).eval()
    windows, _ = kq.wikitext_windows(tok, args.length, args.windows)
    with torch.no_grad():
        for w in windows:
            model(w[None].to(args.device))
    mean = lambda xs: sum(xs) / len(xs)
    layers = sorted(ROWS)
    out = {"model": args.model, "windows": len(windows),
           "per_layer": {k: [mean(ROWS[i][k]) for i in layers] for k in ROWS[layers[0]]}}
    for k, v in out["per_layer"].items():
        print(f"{k:24s} mean {mean(v):.4f}  max {max(v):.4f} (layer {v.index(max(v))})")
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
