"""Ask an SGLang server the harness recall lookups, one request per lookup, and summarize.

    python tools/sglang_recall.py ask URL PROMPTS.json CASE_DIR
    python tools/sglang_recall.py summary RESULTS_DIR HARNESS_DIR

ask: POST /generate with raw text (no chat template) = the exported context + one
lookup line, temperature 0, 16 new tokens. An answer is fully correct when the
generated text starts with the expected 8 digits. Every request and response goes to
CASE_DIR/recall_<length>.jsonl; the request's text is stored as its sha256 and suffix,
since the full context sits once in PROMPTS.json. The server's info goes to
CASE_DIR/server_info.json.

summary: per case and length, fully correct out of 32 and by depth quarter, next to
the harness numbers for the same model and length. Writes RESULTS_DIR/summary.txt.

Standard library only, so it runs in any Python next to the server.
"""

import hashlib
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

QUARTERS = ("0 to 25%", "25 to 50%", "50 to 75%", "75 to 100%")
CASES = ("bf16", "fp8_e4m3", "fp4_mx_block16", "control_fp4_main")
HARNESS = {"bf16": "bf16", "fp4_mx_block16": "sg-mx"}  # server case -> harness format
SAMPLING = {"temperature": 0, "max_new_tokens": 16}


def sha256(s):
    return hashlib.sha256(s.encode()).hexdigest()


def http(url, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read().decode()
    return json.loads(raw) if raw.strip() else None


def wait_health(url, tries=150, delay=4):
    for _ in range(tries):
        try:
            urllib.request.urlopen(url + "/health", timeout=10)
            return True
        except (urllib.error.URLError, OSError):
            time.sleep(delay)
    return False


def matched_digits(text, expected):
    n = 0
    for a, b in zip(text, expected):
        if a != b:
            break
        n += 1
    return n


def ask(url, prompts_path, case_dir):
    url = url.rstrip("/")
    ex = json.loads(pathlib.Path(prompts_path).read_text())
    case_dir = pathlib.Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    if not wait_health(url):
        raise SystemExit(f"{url} is not healthy")
    info_path = case_dir / "server_info.json"
    if not info_path.exists():
        for ep in ("/get_server_info", "/server_info"):
            try:
                info_path.write_text(json.dumps(http(url + ep), indent=1) + "\n")
                break
            except (urllib.error.URLError, OSError, ValueError):
                continue
    context = ex["context"]
    assert sha256(context) == ex["context_sha256"], "prompts file context does not match its sha256"
    out = case_dir / f"recall_{ex['length']}.jsonl"
    correct = 0
    with out.open("w") as f:
        for lk in sorted(ex["lookups"], key=lambda r: r["harness_order"]):
            text = context + lk["prompt_suffix"]
            body = {"text": text, "sampling_params": SAMPLING}
            row = {"case": case_dir.name, "model": ex["model"], "length": ex["length"],
                   "lookup": lk["lookup"], "quarter": lk["quarter"], "harness_order": lk["harness_order"],
                   "key": lk["key"], "expected": lk["expected"],
                   "request": {"url": url + "/generate", "sampling_params": SAMPLING,
                               "text": {"prompts_file": str(prompts_path), "context_sha256": ex["context_sha256"],
                                        "suffix": lk["prompt_suffix"], "text_sha256": sha256(text)}},
                   "expected_prompt_tokens": lk["prompt_tokens"]}
            t = time.time()
            try:
                resp = http(url + "/generate", body)
                row["response"] = resp
                gen = resp.get("text", "") if isinstance(resp, dict) else ""
                meta = resp.get("meta_info", {}) if isinstance(resp, dict) else {}
                row["generated"] = gen
                row["fully_correct"] = gen.startswith(lk["expected"])
                row["matched_digits"] = matched_digits(gen, lk["expected"])
                row["prompt_tokens"] = meta.get("prompt_tokens")
                row["prompt_tokens_match"] = meta.get("prompt_tokens") == lk["prompt_tokens"]
                row["cached_tokens"] = meta.get("cached_tokens")
            except (urllib.error.URLError, OSError, ValueError) as e:
                body_txt = e.read().decode(errors="replace") if isinstance(e, urllib.error.HTTPError) else ""
                row["error"] = f"{type(e).__name__}: {e} {body_txt}".strip()
                row["generated"], row["fully_correct"], row["matched_digits"] = None, False, 0
            row["seconds"] = round(time.time() - t, 3)
            correct += row["fully_correct"]
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"{case_dir.name} {ex['length']}: {correct}/{len(ex['lookups'])} fully correct -> {out}")
    return correct


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def by_quarter(rows):
    return [sum(r["fully_correct"] for r in rows if r["quarter"] == q) for q in QUARTERS]


def harness_row(harness_dir, length, fmt):
    p = pathlib.Path(harness_dir) / f"B_qwen3_4b_{length}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())["recall"].get(fmt)
    if r is None:
        return None
    lk = r["lookups"]
    return (sum(x["fully_correct"] for x in lk), len(lk),
            [sum(x["fully_correct"] for x in lk if min(3, 4 * x["lookup"] // len(lk)) == q) for q in range(4)])


def summary(results_dir, harness_dir):
    res = pathlib.Path(results_dir)
    lines = []
    p = lines.append
    p("SGLang server exact recall, Qwen/Qwen3-4B, triton attention backend; only the KV format differs")
    p("fully correct = the generated text starts with the expected 8 digits; depth quarters of 8 lookups each")
    p("")
    p("How the two tests ask differ: the harness asked all 32 lookups in one teacher forced pass over")
    p("context + every lookup line (each lookup sees the earlier lookup lines and their answers), and every")
    p("query read its own rounded K and V. The server answers each lookup separately by greedy generation,")
    p("with the lookup line right after the context and no other lookup lines; it prefills in chunks, attends")
    p("to the current chunk unrounded, and reads the radix cached context from the quantized KV pool.")
    p("")
    p(f"{'case':18s} {'length':>6s} {'fully':>6s} | by depth quarter | harness ({harness_dir})")
    failures = (res / "failures.txt").read_text().splitlines() if (res / "failures.txt").exists() else []
    notes = []
    for case in CASES:
        for length in (8192, 32768):
            f = res / case / f"recall_{length}.jsonl"
            hfmt = HARNESS.get(case.replace("control_fp4_main", "fp4_mx_block16"))
            h = harness_row(harness_dir, length, hfmt) if hfmt else None
            hs = f"{hfmt} {h[0]}/{h[1]} | {' '.join(map(str, h[2]))}" if h else "n/a"
            if not f.exists():
                if case != "control_fp4_main" or length == 8192:
                    p(f"{case:18s} {length:6d} {'-':>6s} | not run          | {hs}")
                continue
            rows = load_rows(f)
            n = sum(r["fully_correct"] for r in rows)
            q = by_quarter(rows)
            p(f"{case:18s} {length:6d} {n:3d}/{len(rows):<2d} | {' '.join(f'{x}/8' for x in q)} | {hs}")
            errs = [r for r in rows if r.get("error")]
            mism = [r for r in rows if not r.get("error") and not r.get("prompt_tokens_match")]
            ctx = json.loads((res / "prompts" / f"qwen3_4b_{length}.json").read_text())["context_tokens"] \
                if (res / "prompts" / f"qwen3_4b_{length}.json").exists() else None
            uncached = [r for r in rows if ctx and isinstance(r.get("cached_tokens"), int)
                        and r["cached_tokens"] < ctx and r["harness_order"] > 0]
            if errs:
                notes.append(f"{case} {length}: {len(errs)} requests failed, first: {errs[0]['error'][:200]}")
            if mism:
                notes.append(f"{case} {length}: {len(mism)} prompts tokenized differently from the export "
                             f"(server {mism[0].get('prompt_tokens')}, export {mism[0]['expected_prompt_tokens']})")
            if uncached:
                notes.append(f"{case} {length}: {len(uncached)} lookups after the first read fewer cached tokens "
                             f"than the {ctx} token context")
            wrong = [r for r in rows if not r["fully_correct"] and not r.get("error")]
            if wrong:
                ex = ", ".join(f"{r['expected']}->{r['generated'][:12]!r}" for r in wrong[:3])
                notes.append(f"{case} {length}: wrong answers, first three: {ex}")
    a, b = res / "control_fp4_main" / "recall_8192.jsonl", res / "fp4_mx_block16" / "recall_8192.jsonl"
    if a.exists() and b.exists():
        ga = {r["lookup"]: r["generated"] for r in load_rows(a)}
        gb = {r["lookup"]: r["generated"] for r in load_rows(b)}
        same = sum(ga.get(k) == gb.get(k) for k in gb)
        p("")
        p(f"control: fp4_mx_block16 at 8k on main against main + PR 55549: {same}/{len(gb)} generated texts identical")
    p("")
    p("harness: fp8_e4m3 was not among the harness formats for this model; n/a")
    if failures:
        p("")
        p("cases that did not run:")
        lines.extend(f"  {x}" for x in failures)
    if notes:
        p("")
        p("notes:")
        lines.extend(f"  {x}" for x in notes)
    text = "\n".join(lines) + "\n"
    (res / "summary.txt").write_text(text)
    print(text, end="")
    return text


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    if cmd == "ask" and len(rest) == 3:
        ask(*rest)
    elif cmd == "summary" and len(rest) == 2:
        summary(*rest)
    else:
        raise SystemExit(__doc__)
