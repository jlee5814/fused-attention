"""What a quantized KV cache does to a real model's output.

    python -m quality.kv_quality --model Qwen/Qwen3-0.6B --windows 32
    python -m quality.kv_quality --data pg19 --length 32768 --windows 16 --formats bf16,kv4,k8v4 --no-probe
    python -m quality.kv_quality --recall --length 8192 --formats bf16,kv4,k8v4

Every attention layer's keys and values are rounded through a cache format before
attention reads them, the way a quantized KV cache would store them, then the model's
perplexity is measured on one of two text sources (--data):

    wikitext  WikiText-2 test, all articles joined and cut into windows of --length tokens
    pg19      PG19 test books (emozilla/pg19-test, pinned revision), each tokenized on its own;
              one window from the start of every book at least --length tokens long, so every
              position has real preceding context from the same book

Loss is computed per token (the LM head runs on 4096 positions at a time) and also
saved per window as NLL sums and token counts by position bucket (BUCKET_EDGES: 0 to 2k,
2k to 8k, 8k to 32k, 32k to 64k, 64k to 96k, 96k up; results before
the 96k edge have one bucket, 64k up). A token's position is the number of tokens
before it. The whole window perplexity is exp(total NLL / tokens), as before.

--recall replaces perplexity with an exact recall test: a context of records
"k<5 hex>: <8 digits>" filling --length tokens (fixed seed), then 32 lookup lines that
repeat the keys of records spread evenly from start to end, each followed by its value.
One teacher forced pass per format scores every answer token: its top prediction matches
or not, and its NLL. An answer is fully correct when all its tokens match, which is when
greedy decoding would reproduce it.

Formats:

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
    sg-nvfp4  SGLang's NVFP4 recipe (E4M3 scale per 16, global scale 1.0) on K and V; -k, -v
              one side only. SGLang's kernel arithmetic with an exact reciprocal in place of
              rcp.approx, which SGLang measures as changing about 0.1% of nibbles (see
              sg_formats). Runs on any device.
    k8-sgv4   fp8 keys, sg-nvfp4 values
    nvfp4-port, nvfp4-port-k, nvfp4-port-v, k8-nvfp4-port: the same four with the
              quantize kernel ported to PyTorch and SGLang's own dequantize (see sg_formats)
    sg-mx     SGLang FP4MXBlock16KVQuantizeUtil on K and V, through its torch.compile (FP32
              intermediates); -k, -v one side only
    k8-sgmxv4 fp8 keys, sg-mx values
    sg-mx-56225 sg-mx with SGLang PR 56225's batched_quantize (per block, the scale exponent
              with the smaller round trip error of the ceiling one and the one below)
    fp4_e4m3_block16 SGLang PR 55684's FP4 KV cache: E2M1 values, one E4M3 scale per 16, no
              global scale; the same layout as kv4, rounded by the PR's arithmetic (see sg_formats)
    kv4c      keys centered, then kv4; values kv4. Centering subtracts one fixed vector per
              layer and KV head from every key and never adds it back: each query's scores
              all shift by the same amount, which softmax ignores. The vector is the mean
              key of the window itself (oracle).
    kv4ch     keys centered, then rotated as in kv4h, then kv4; values kv4
    cent-id   keys centered with no rounding: must equal bf16
    kv4c-cal, kv4ch-cal, cent-id-cal: the same three with the mean taken once from a
              calibration window (the first --length tokens of WikiText-2 train) and reused

--recall-lookups sets the lookup count (default 32; the earlier prompts used 32).
--flash-only runs every attention call under SDPBackend.FLASH_ATTENTION, so a fallback to
another SDPA kernel raises instead of passing silently. On CUDA each format's peak memory
(torch.cuda.max_memory_allocated) is printed and saved as peak_gib.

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
import random
import time

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from fused_attention import kv4

ORIGINAL = ("bf16", "fp8", "kv4", "kv4-k", "kv4-v", "k8v4", "kv4h")
SG = ("sg-nvfp4", "sg-nvfp4-k", "sg-nvfp4-v", "k8-sgv4", "sg-mx", "sg-mx-k", "sg-mx-v", "k8-sgmxv4", "sg-mx-56225",
      "fp4_e4m3_block16",
      "nvfp4-port", "nvfp4-port-k", "nvfp4-port-v", "k8-nvfp4-port")
CENTERED = ("cent-id", "kv4c", "kv4ch", "cent-id-cal", "kv4c-cal", "kv4ch-cal")
ALL_FORMATS = ORIGINAL + ("kv4h-k", "rot-id") + SG + CENTERED
FORMATS = ORIGINAL
STATE = {"fmt": "bf16", "probe": None, "faithful": False, "layer": None, "calib": None, "causal_checked": False}
CAL_MEAN = {}  # layer index -> mean key over the calibration window, [1, Hkv, 1, d] FP32

BUCKET_EDGES = (0, 2048, 8192, 32768, 65536, 98304)   # tokens before the predicted token
BUCKET_LABELS = ("0 to 2k", "2k to 8k", "8k to 32k", "32k to 64k", "64k to 96k", "96k up")
LM_HEAD_CHUNK = 4096
PG19 = ("emozilla/pg19-test", "c5e39bf32e33f9111323aa68d7d9000d22722035")  # repo, pinned revision
RECALL_SEED = 0
RECALL_LOOKUPS = 32
RECALL_QUARTERS = ("0 to 25%", "25 to 50%", "50 to 75%", "75 to 100%")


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
    "sg-mx-56225": ("sgmx56", "sgmx56"),
    "fp4_e4m3_block16": ("e4m3b16", "e4m3b16"),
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
    "sgmx56": lambda: _sg("sg_mx_56225_round"),
    "e4m3b16": lambda: _sg("fp4_e4m3_block16_round"),
    "nvport": lambda: _sg("nvfp4_port_round"),
    "cid": lambda: _centered(_none, False), "cid-cal": lambda: _centered(_none, True),
    "kv4c": lambda: _centered(_kv4_round, False), "kv4c-cal": lambda: _centered(_kv4_round, True),
    "kv4ch": lambda: _centered(_kv4h_round, False), "kv4ch-cal": lambda: _centered(_kv4h_round, True),
}
# bytes per token and head for one side at d = 128
# (the centered arms add one d vector per layer and KV head, shared by every token: not counted)
SIDE_BYTES = {"none": 256, "rot": 256, "fp8": 128, "kv4": 72, "kv4h": 72, "sgnv": 72, "sgmx": 72, "sgmx56": 72, "e4m3b16": 72, "nvport": 72,
              "cid": 256, "cid-cal": 256, "kv4c": 72, "kv4c-cal": 72, "kv4ch": 72, "kv4ch-cal": 72}
SIDE_BITS = {"none": 16, "rot": 16, "fp8": 8, "kv4": 4.5, "kv4h": 4.5, "sgnv": 4.5, "sgmx": 4.5, "sgmx56": 4.5, "e4m3b16": 4.5, "nvport": 4.5,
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


def _check_causal(module, attention_mask, kwargs):
    """Once per run: SDPA must get no mask and is_causal, so it can use its own causal
    kernels. A dense mask at 64k tokens would be T x T and rule out the flash kernel."""
    causal = kwargs.get("is_causal")
    causal = getattr(module, "is_causal", True) if causal is None else causal
    if attention_mask is not None or not causal:
        shape = None if attention_mask is None else tuple(attention_mask.shape)
        raise SystemExit(f"attention guard: layer {module.layer_idx} was called with attention_mask "
                         f"{shape} and is_causal {causal}. This script expects attention_mask None and "
                         f"is_causal True; a dense mask would cost T x T memory at long windows.")
    STATE["causal_checked"] = True


def rounded_attention(module, query, key, value, attention_mask, **kwargs):
    if not STATE["causal_checked"]:
        _check_causal(module, attention_mask, kwargs)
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


def pg19_windows(tok, length, count):
    """One window from the start of each PG19 test book at least `length` tokens long, in
    dataset order, up to `count`. Each book is tokenized on its own."""
    from datasets import load_dataset
    ds = load_dataset(PG19[0], split="test", revision=PG19[1])
    out, eligible = [], 0
    for text in ds["text"]:
        ids = tok(text, return_tensors="pt").input_ids[0]
        if ids.numel() >= length:
            eligible += 1
            if len(out) < count:
                out.append(ids[:length])
    return out, {"books": len(ds), "books_long_enough": eligible}


def load_windows(tok, data, length, count):
    if data == "pg19":
        windows, info = pg19_windows(tok, length, count)
        return windows, {"source": "pg19", "repo": PG19[0], "revision": PG19[1], **info}
    windows, total = wikitext_windows(tok, length, count)
    return windows, {"source": "wikitext", "repo": "Salesforce/wikitext wikitext-2-raw-v1 test",
                     "tokens_total": total}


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
def token_nll(model, x):
    """Per token NLL and top 1 prediction for x [1, L]: element i scores token i + 1 given
    tokens 0..i. The LM head runs on LM_HEAD_CHUNK positions at a time, so logits for the
    whole window never exist at once, and no KV cache is kept."""
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    nll, top = [], []
    for s in range(0, x.shape[1] - 1, LM_HEAD_CHUNK):
        e = min(s + LM_HEAD_CHUNK, x.shape[1] - 1)
        logits = model.lm_head(h[:, s:e]).float()[0]
        nll.append(F.cross_entropy(logits, x[0, s + 1:e + 1], reduction="none"))
        top.append(logits.argmax(-1))
    return torch.cat(nll), torch.cat(top)


@torch.no_grad()
def perplexity(model, windows, device):
    """Whole window perplexity, exp(total NLL / tokens), and per window NLL sums and token
    counts by position bucket."""
    edges = torch.tensor(BUCKET_EDGES[1:])
    nll_total, n_total, sums, counts = 0.0, 0, [], []
    for w in windows:
        nll = token_nll(model, w[None].to(device))[0].cpu().double()   # MPS has no float64
        pos = torch.arange(1, nll.numel() + 1)          # tokens before each predicted token
        b = torch.bucketize(pos, edges, right=True)
        s = torch.zeros(len(BUCKET_LABELS), dtype=torch.float64).index_add_(0, b, nll)
        c = torch.bincount(b, minlength=len(BUCKET_LABELS))
        sums.append(s.tolist())
        counts.append(c.tolist())
        nll_total += nll.sum().item()
        n_total += nll.numel()
    return math.exp(nll_total / n_total), {"nll_sum": sums, "tokens": counts}


def recall_prompt(tok, length, seed=RECALL_SEED, lookups=RECALL_LOOKUPS):
    """Records "k<5 hex>: <8 digits>" filling `length` tokens with the lookup section, then
    `lookups` lines repeating the keys of records spread evenly from first to last, in a
    fixed shuffled order, each followed by its value. Returns the token ids and, per lookup,
    the record index, the record's first token, and the token indices of the answer."""
    rng = random.Random(seed)
    pool = max(length // 4, lookups)
    keys = [f"k{x:05x}" for x in rng.sample(range(16 ** 5), pool)]
    values = [f"{rng.randrange(10 ** 8):08d}" for _ in range(pool)]
    records = [f"{k}: {v}\n" for k, v in zip(keys, values)]

    def build(n):
        picks = [round(i * (n - 1) / (lookups - 1)) for i in range(lookups)]
        order = list(range(lookups))
        random.Random(seed + 1).shuffle(order)
        context = "".join(records[:n])
        text, spans = context + "\n", {}
        for i in order:
            j = picks[i]
            text += f"{keys[j]}: "
            spans[i] = (len(text), len(text) + 8)
            text += f"{values[j]}\n"
        return text, len(context), picks, spans

    def n_tokens(n):
        return len(tok(build(n)[0]).input_ids)

    lo, hi = lookups, pool                               # largest n whose text fits in `length`
    assert n_tokens(lo) <= length, "window too short for the lookups"
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if n_tokens(mid) <= length else (lo, mid - 1)
    text, context_chars, picks, spans = build(lo)
    enc = tok(text, return_offsets_mapping=True)
    ids, offsets = enc.input_ids, enc.offset_mapping
    record_start = [sum(len(r) for r in records[:j]) for j in picks]
    first_token = lambda c: next(t for t, (a, b) in enumerate(offsets) if b > c)
    items = []
    for i in range(lookups):
        a, b = spans[i]
        answer = [t for t, (s, e) in enumerate(offsets) if e > a and s < b and e > s]
        assert answer and answer[0] > 0
        items.append({"lookup": i, "record": picks[i], "record_token": first_token(record_start[i]),
                      "answer_tokens": answer})
    context_tokens = first_token(context_chars)
    return torch.tensor(ids), items, {"records": lo, "tokens": len(ids), "context_tokens": context_tokens}


@torch.no_grad()
def recall(model, ids, items, device):
    """Score every answer token of every lookup from one teacher forced pass."""
    nll, top = (t.cpu() for t in token_nll(model, ids[None].to(device)))
    out = []
    for it in items:
        t = torch.tensor(it["answer_tokens"])
        hit = (top[t - 1] == ids[t])
        out.append({**it, "tokens": len(t), "correct_tokens": int(hit.sum()),
                    "fully_correct": bool(hit.all()), "nll": float(nll[t - 1].double().sum())})
    by_quarter = {}
    for q, label in enumerate(RECALL_QUARTERS):
        rows = [r for r in out if min(3, 4 * r["lookup"] // len(out)) == q]
        by_quarter[label] = {
            "lookups": len(rows),
            "token_accuracy": sum(r["correct_tokens"] for r in rows) / sum(r["tokens"] for r in rows),
            "fully_correct": sum(r["fully_correct"] for r in rows) / len(rows),
            "mean_answer_nll": sum(r["nll"] for r in rows) / len(rows)}
    overall = {"token_accuracy": sum(r["correct_tokens"] for r in out) / sum(r["tokens"] for r in out),
               "fully_correct": sum(r["fully_correct"] for r in out) / len(out),
               "mean_answer_nll": sum(r["nll"] for r in out) / len(out)}
    return {"overall": overall, "by_depth": by_quarter, "lookups": out}


def _start(device):
    """Reset the CUDA peak memory counter (synchronized) and return the start time."""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return time.time()


def _peak_gib(device):
    """Peak memory allocated since _start, in GiB; NaN off CUDA."""
    if not device.startswith("cuda"):
        return float("nan")
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2**30


def _peak_text(gib):
    return "" if math.isnan(gib) else f"  peak {gib:.1f} GiB"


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
    p.add_argument("--data", choices=("wikitext", "pg19"), default="wikitext")
    p.add_argument("--recall", action="store_true", help="run the exact recall test instead of perplexity")
    p.add_argument("--recall-lookups", type=int, default=RECALL_LOOKUPS, help="lookups per recall context")
    p.add_argument("--flash-only", action="store_true", help="allow only the flash SDPA kernel")
    args = p.parse_args()
    global FORMATS
    FORMATS = tuple(args.formats.split(","))
    assert FORMATS[0] == "bf16" and all(f in _SPEC for f in FORMATS), FORMATS
    STATE["faithful"] = args.decode_faithful
    if args.flash_only:
        assert args.device.startswith("cuda"), "--flash-only needs CUDA"
        from torch.nn.attention import SDPBackend, sdpa_kernel
        STATE["sdpa_kernel"] = sdpa_kernel([SDPBackend.FLASH_ATTENTION])  # held for the whole run
        STATE["sdpa_kernel"].__enter__()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="rounded_kv").to(args.device).eval()
    # token_nll applies lm_head itself, so the model must not transform logits after it.
    scaled = [a for a in ("final_logit_softcapping", "logit_scale", "logits_scaling")
              if getattr(model.config, a, None) not in (None, 1, 1.0)]
    if scaled:
        raise SystemExit(f"{args.model} transforms its logits ({', '.join(scaled)}); token_nll does not")

    if args.recall:
        assert args.recall_lookups >= 4, "--recall-lookups needs at least one lookup per depth quarter"
        ids, items, info = recall_prompt(tok, args.length, lookups=args.recall_lookups)
        windows, data = [], {"source": "recall", "seed": RECALL_SEED, "lookups": args.recall_lookups, **info}
        print(f"{args.model} on {args.device}: recall, {info['records']} records, {info['tokens']} tokens, "
              f"{args.recall_lookups} lookups")
    else:
        windows, data = load_windows(tok, args.data, args.length, args.windows)
        if not windows:
            raise SystemExit(f"no {args.data} window of {args.length} tokens")
        print(f"{args.model} on {args.device}: {len(windows)} windows of {args.length} tokens ({data})")

    import transformers
    here = pathlib.Path(__file__).parent
    sha = lambda f: hashlib.sha256((here / f).read_bytes()).hexdigest()
    result = {"model": args.model, "length": args.length, "windows": len(windows), "data": data,
              "decode_faithful": args.decode_faithful, "flash_only": args.flash_only,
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
        if "fp4_e4m3_block16" in FORMATS:
            result["env"]["pr55684_head"] = sg_formats.PR55684_HEAD
            result["env"]["pr55684_ref_sha256"] = sg_formats.REF_55684_SHA256
            result["env"]["pr55684_fake_quant_sha256"] = sg_formats.FAKE_55684_SHA256
        if "sg-mx-56225" in FORMATS:
            result["env"]["pr56225_head"] = sg_formats.PR56225_HEAD
            result["env"]["pr56225_ref_sha256"] = sg_formats.REF_56225_SHA256
        result["env"]["sglang_platform"] = sg_formats.PLATFORM_SOURCE
        try:
            import flashinfer
            result["env"]["flashinfer"] = flashinfer.__version__
        except ImportError:
            pass
    if any(f.endswith("-cal") for f in FORMATS):
        calibrate(model, tok, args.length, args.device)
        result["calibration"] = {"source": "wikitext-2-raw-v1 train, first tokens", "tokens": args.length}
    if args.recall:
        result.pop("ppl")
        result["recall"] = {}
        for fmt in FORMATS:
            STATE["fmt"] = fmt
            t = _start(args.device)
            r = result["recall"][fmt] = recall(model, ids, items, args.device)
            r["seconds"], r["peak_gib"] = time.time() - t, _peak_gib(args.device)
            o = r["overall"]
            print(f"  {fmt:6s} fully correct {o['fully_correct']:.3f}  token accuracy {o['token_accuracy']:.3f}"
                  f"  mean answer NLL {o['mean_answer_nll']:.3f}  {r['seconds']:5.1f} s"
                  f"{_peak_text(r['peak_gib'])}", flush=True)
            for label, q in r["by_depth"].items():
                print(f"         depth {label:10s} fully correct {q['fully_correct']:.3f}"
                      f"  token accuracy {q['token_accuracy']:.3f}  NLL {q['mean_answer_nll']:.3f}")
            with open(args.out, "w") as f:
                json.dump(result, f, indent=1)
        print(f"wrote {args.out}")
        return

    result["buckets"] = {"edges": BUCKET_EDGES, "labels": BUCKET_LABELS,
                         "position": "tokens before the predicted token"}
    result["by_position"] = {}
    result["peak_gib"], result["seconds"] = {}, {}
    for fmt in FORMATS:
        STATE["fmt"] = fmt
        t = _start(args.device)
        result["ppl"][fmt], result["by_position"][fmt] = perplexity(model, windows, args.device)
        result["seconds"][fmt], result["peak_gib"][fmt] = time.time() - t, _peak_gib(args.device)
        base = result["ppl"]["bf16"]
        bp = result["by_position"][fmt]
        tok_b = [sum(c[i] for c in bp["tokens"]) for i in range(len(BUCKET_LABELS))]
        nll_b = [sum(s[i] for s in bp["nll_sum"]) for i in range(len(BUCKET_LABELS))]
        buckets = "  ".join(f"{BUCKET_LABELS[i]}: {math.exp(nll_b[i] / tok_b[i]):.3f}"
                            for i in range(len(BUCKET_LABELS)) if tok_b[i])
        print(f"  {fmt:6s} perplexity {result['ppl'][fmt]:8.3f}  ({result['ppl'][fmt] / base - 1:+.2%})"
              f"  {result['seconds'][fmt]:5.1f} s{_peak_text(result['peak_gib'][fmt])}  [{buckets}]", flush=True)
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
