import pytest
import torch

from fused_attention import attention_reference, fused_attention
from bench.shapes import BATCH, HEADS


# DECODE_UNROLL picks the decode partials kernel (csrc/decode.cuh): 0 is the original,
# 1, 2, 4 and 8 (unset means 8) are the templated kernel with that many keys per pass. The key counts leave a remainder for every unroll factor
# and every split, so the one key tail loop runs too.
@pytest.mark.parametrize("unroll", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("Skv", [33, 500, 2049, 4096])
@pytest.mark.parametrize("d", [64, 128])
def test_unrolled_decode_matches_reference(monkeypatch, unroll, Skv, d):
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    monkeypatch.setenv("DECODE_UNROLL", str(unroll))
    torch.manual_seed(0)
    q = torch.randn(BATCH, HEADS, 1, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(BATCH, HEADS, Skv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(BATCH, HEADS, Skv, d, device="cuda", dtype=torch.bfloat16)
    ref = attention_reference(q, k, v)
    out = fused_attention(q, k, v)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)
