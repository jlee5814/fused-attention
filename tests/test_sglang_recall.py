"""The SGLang recall client against a fake server: scoring, records and the summary."""

import json
import pathlib
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools import sglang_recall as sr

ROOT = pathlib.Path(__file__).resolve().parent.parent
PROMPTS = ROOT / "results" / "sglang-recall" / "prompts" / "qwen3_4b_8192.json"
HARNESS = ROOT / "results" / "kv-length-sg"


def fake_server(answer):
    """answer(lookup_suffix, expected) -> generated text, or None for an HTTP 500."""
    ex = json.loads(PROMPTS.read_text())
    by_suffix = {lk["prompt_suffix"]: lk for lk in ex["lookups"]}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            raw = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {})
            elif self.path == "/get_server_info":
                self._send(200, {"kv_cache_dtype": "fake"})
            else:
                self._send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["sampling_params"] == {"temperature": 0, "max_new_tokens": 16}
            text = body["text"]
            assert text.startswith(ex["context"])
            lk = by_suffix[text[len(ex["context"]):]]
            gen = answer(lk)
            if gen is None:
                self._send(500, {"error": "boom"})
                return
            toks = lk["prompt_tokens"] + (1 if lk["lookup"] == 31 else 0)  # one tokenization mismatch
            self._send(200, {"text": gen, "meta_info": {"prompt_tokens": toks, "cached_tokens": ex["context_tokens"],
                                                         "completion_tokens": 16}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def answer(lk):
    i, e = lk["lookup"], lk["expected"]
    if i in (0, 1, 2, 3, 4, 5, 6, 7):          # quarter 1: all right, with the newline and more tokens after
        return e + "\nk00000: 1"
    if i in (8, 9):                              # leading space: wrong by the rule
        return " " + e
    if i == 10:                                  # seven digits
        return e[:7]
    if i == 11:
        return None                              # server error
    if i in range(16, 24):                       # quarter 3: last digit wrong
        return e[:7] + str((int(e[7]) + 1) % 10)
    return e                                     # the rest right


@pytest.fixture
def results(tmp_path):
    (tmp_path / "prompts").mkdir()
    shutil.copy(PROMPTS, tmp_path / "prompts" / PROMPTS.name)
    return tmp_path


def test_ask_scores_and_records(results):
    srv, url = fake_server(answer)
    try:
        n = sr.ask(url, str(results / "prompts" / PROMPTS.name), str(results / "fp4_mx_block16"))
    finally:
        srv.shutdown()
    rows = sr.load_rows(results / "fp4_mx_block16" / "recall_8192.jsonl")
    assert len(rows) == 32 and n == 32 - 2 - 1 - 1 - 8
    assert [r["harness_order"] for r in rows] == list(range(32))
    assert sr.by_quarter(rows) == [8, 4, 0, 8]
    r10 = next(r for r in rows if r["lookup"] == 10)
    assert not r10["fully_correct"] and r10["matched_digits"] == 7
    r11 = next(r for r in rows if r["lookup"] == 11)
    assert "500" in r11["error"] and not r11["fully_correct"]
    r0 = next(r for r in rows if r["lookup"] == 0)
    assert r0["request"]["text"]["text_sha256"] and "context_sha256" in r0["request"]["text"]
    assert r0["response"]["meta_info"]["completion_tokens"] == 16 and r0["prompt_tokens_match"]
    assert not next(r for r in rows if r["lookup"] == 31)["prompt_tokens_match"]
    assert json.loads((results / "fp4_mx_block16" / "server_info.json").read_text())["kv_cache_dtype"] == "fake"


def test_summary(results):
    srv, url = fake_server(answer)
    srv2, url2 = fake_server(lambda lk: lk["expected"])
    try:
        sr.ask(url, str(results / "prompts" / PROMPTS.name), str(results / "fp4_mx_block16"))
        sr.ask(url2, str(results / "prompts" / PROMPTS.name), str(results / "bf16"))
        sr.ask(url2, str(results / "prompts" / PROMPTS.name), str(results / "control_fp4_main"))
    finally:
        srv.shutdown()
        srv2.shutdown()
    (results / "failures.txt").write_text("fp8_e4m3: server did not start (rc 2)\n")
    text = sr.summary(str(results), str(HARNESS))
    assert "fp4_mx_block16       8192  20/32 | 8/8 4/8 0/8 8/8 | sg-mx 32/32 | 8 8 8 8" in text
    assert "bf16                 8192  32/32 | 8/8 8/8 8/8 8/8 | bf16 32/32 | 8 8 8 8" in text
    assert "bf16                32768      - | not run          | bf16 32/32 | 8 8 8 8" in text
    assert "fp4_mx_block16      32768      - | not run          | sg-mx 0/32 | 0 0 0 0" in text
    assert "one teacher forced pass" in text and "separately by greedy generation" in text
    assert "12/32 generated texts identical" in text
    assert "fp8_e4m3: server did not start (rc 2)" in text
    assert "1 requests failed" in text and "1 prompts tokenized differently" in text
    assert (results / "summary.txt").read_text() == text
