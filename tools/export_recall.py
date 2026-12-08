"""Export the harness recall prompt as plain text, for a run against a real server.

    python -m tools.export_recall --model Qwen/Qwen3-4B --length 8192 32768 \\
        --check results/kv-length/B_qwen3_4b_{L}.json results/kv-length-sg/B_qwen3_4b_{L}.json

Builds the context with quality.kv_quality.recall_prompt (unchanged, same seed and
lookup count) and writes, per length, the context text and the 32 lookups: key,
expected 8 digits, and the prompt suffix the server should continue. Only the tokenizer
loads, never the model.

The harness scores all 32 lookups in one teacher forced pass over
context + every lookup line. A server prompt is context + one lookup line, so the
tool asserts, per lookup, that the server prompt tokenizes to exactly the harness
tokens for the context followed by that lookup's own line up to its answer.

--check takes harness result files ({L} is replaced by the length) and asserts the
record count, token counts, and every lookup's record, record token and answer
token indices match them.
"""

import argparse
import hashlib
import json
import pathlib

import transformers
from transformers import AutoTokenizer

from quality.kv_quality import RECALL_LOOKUPS, RECALL_QUARTERS, RECALL_SEED, recall_prompt

HERE = pathlib.Path(__file__).resolve().parent.parent


def sha256(b):
    return hashlib.sha256(b).hexdigest()


def export(tok, model, length):
    ids, items, info = recall_prompt(tok, length)
    ids = ids.tolist()
    text = tok.decode(ids)
    enc = tok(text, return_offsets_mapping=True)
    assert enc.input_ids == ids, "decoded text does not tokenize back to the same ids"
    offsets = enc.offset_mapping

    # The lookup section starts at the first lookup line; everything before it is the
    # context (the records, then one blank line).
    lines = text.split("\n")
    n_rec = info["records"]
    records = lines[:n_rec]
    assert lines[n_rec] == "", "expected a blank line after the records"
    context = "\n".join(records) + "\n\n"
    assert text.startswith(context)
    ctx_chars = len(context)
    l0 = next(t for t, (a, b) in enumerate(offsets) if a >= ctx_chars)  # first token of the lookup section
    assert tok(context).input_ids == ids[:l0], "context does not tokenize to the harness prefix"

    order = {}  # lookup index -> position in the harness lookup section
    pos = 0
    for line in lines[n_rec + 1:]:
        if line:
            order[line.split(":")[0]] = pos
            pos += 1

    lookups = []
    for it in items:
        i = it["lookup"]
        key, value = records[it["record"]].split(": ")
        expected = tok.decode([ids[t] for t in it["answer_tokens"]])
        assert expected == value and len(expected) == 8 and expected.isdigit(), (i, expected, value)
        a0 = it["answer_tokens"][0]
        line_start = next(t for t in range(a0, -1, -1)
                          if text[offsets[t][0]:offsets[t][0] + len(key)] == key)
        assert text[offsets[line_start][0]:offsets[a0][0]] == f"{key}: "
        suffix = f"{key}: "
        p_ids = tok(context + suffix).input_ids
        want = ids[:l0] + ids[line_start:a0]
        assert p_ids == want, f"lookup {i}: server prompt tokens differ from the harness tokens"
        lookups.append({"lookup": i, "quarter": RECALL_QUARTERS[min(3, 4 * i // len(items))],
                        "harness_order": order[key], "record": it["record"],
                        "record_token": it["record_token"], "answer_tokens": it["answer_tokens"],
                        "key": key, "expected": expected, "prompt_suffix": suffix,
                        "prompt_tokens": len(p_ids)})
    return {
        "model": model, "length": length, "seed": RECALL_SEED, "lookups_count": RECALL_LOOKUPS,
        "records": info["records"], "tokens": info["tokens"], "context_tokens": info["context_tokens"],
        "lookup_section_token": l0,
        "kv_quality_sha256": sha256((HERE / "quality" / "kv_quality.py").read_bytes()),
        "transformers": transformers.__version__,
        "ids_sha256": sha256(json.dumps(ids).encode()),
        "context_sha256": sha256(context.encode()),
        "context": context,
        "lookups": lookups,
    }


def check(ex, path):
    h = json.loads(pathlib.Path(path).read_text())
    assert h["model"] == ex["model"] and h["length"] == ex["length"], path
    d = h["data"]
    assert (d["seed"], d["lookups"]) == (ex["seed"], ex["lookups_count"]), path
    for k in ("records", "tokens", "context_tokens"):
        assert d[k] == ex[k], f"{path}: {k} {d[k]} != {ex[k]}"
    n = 0
    for fmt, r in h["recall"].items():
        for hl, el in zip(r["lookups"], ex["lookups"], strict=True):
            for k in ("lookup", "record", "record_token", "answer_tokens"):
                assert hl[k] == el[k], f"{path} {fmt} lookup {el['lookup']}: {k}"
        n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--length", type=int, nargs="+", default=[8192, 32768])
    p.add_argument("--out-dir", default="results/sglang-recall/prompts")
    p.add_argument("--check", nargs="*", default=[], help="harness result files; {L} becomes the length")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(args.model)
    tag = args.model.split("/")[-1].lower().replace("-", "_")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for length in args.length:
        ex = export(tok, args.model, length)
        print(f"{args.model} {length}: {ex['records']} records, {ex['tokens']} tokens, "
              f"context {ex['context_tokens']} tokens, prompts {min(lk['prompt_tokens'] for lk in ex['lookups'])}"
              f" to {max(lk['prompt_tokens'] for lk in ex['lookups'])} tokens; "
              f"all {len(ex['lookups'])} prompts tokenize as the harness did")
        for c in args.check:
            path = c.replace("{L}", str(length))
            n = check(ex, path)
            print(f"  matches {path} ({n} formats)")
        out = out_dir / f"{tag}_{length}.json"
        out.write_text(json.dumps(ex, indent=1) + "\n")
        print(f"  wrote {out} (context sha256 {ex['context_sha256'][:16]})")


if __name__ == "__main__":
    main()
