import pytest
import torch

from fused_attention import (
    attention_reference, attention_reference_kv4, fused_attention_decode_stub, fused_attention_kv4,
)
from fused_attention import kv4
from bench.shapes import DECODE_SHAPES, BATCH, HEADS


# ---- the record itself: runs on CPU ----

@pytest.mark.parametrize("d", [64, 128])
def test_record_width_and_value_round_trip(d):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 50, d)
    rec = kv4.pack(x)
    assert rec.dtype == torch.uint8 and rec.shape == (2, 3, 50, d // 2 + d // 16)
    y = kv4.unpack(rec, d)
    # Unpacked values are a fixed point. The bytes need not be: a small negative
    # input keeps its sign bit on magnitude 0 (code 8).
    assert torch.equal(kv4.unpack(kv4.pack(y), d), y)


def test_exact_on_the_e2m1_grid():
    torch.manual_seed(0)
    grid = torch.tensor(kv4.E2M1)
    idx = torch.randint(0, 8, (64, 8, 16))
    idx[..., 0] = 7  # each block holds its maximum, so its scale is exact
    sign = torch.where(torch.rand(idx.shape) < 0.5, -1.0, 1.0)
    scale = 2.0 ** torch.randint(-6, 6, (64, 8, 1)).float()
    x = (grid[idx] * sign * scale).reshape(64, 128)
    assert torch.equal(kv4.unpack(kv4.pack(x), 128), x)


def test_byte_layout_the_kernel_relies_on():
    x = torch.zeros(1, 128)
    x[0, 22] = -6.0   # lane 5 at d = 128 owns elements 20..23; element 22 is its nibble 2
    x[0, 16] = 6.0    # block 1 maximum, so its scale is exactly 1
    rec = kv4.pack(x)
    lane5 = int(rec[0, 10]) | (int(rec[0, 11]) << 8)
    assert (lane5 >> 8) & 0xF == (8 | 7)          # sign bit and magnitude index 7
    assert kv4.e4m3_table()[int(rec[0, 64 + 1])] == 1.0   # scale byte of block 1 = lane 5 // 4
    assert kv4.kernel_scale_table("cpu")[int(rec[0, 64 + 1])] == 0.5


def test_edges():
    x = torch.zeros(3, 128)
    x[1, 5] = 1000.0                # one large outlier in block 0
    x[2, :16] = -1e-6               # tiny negatives: stored as "-0"
    y = kv4.unpack(kv4.pack(x), 128)
    assert (y[0] == 0).all()        # all zero block: scale floors, values stay zero
    assert y[1, 5] == 960.0 and (y[1, :5] == 0).all()   # saturates at 6 x the nearest scale
    assert (y[2, :16] == 0).all() and torch.signbit(y[2, :16]).all()
    assert torch.isfinite(y).all()


# ---- the kernel: needs CUDA and the kv4 kernel to be written ----

def _run(q, k_rec, v_rec, **kw):
    try:
        return fused_attention_kv4(q, k_rec, v_rec, **kw)
    except RuntimeError as e:
        if "not implemented" in str(e) or "not built" in str(e):
            pytest.skip(str(e).splitlines()[0])
        raise


def _inputs(Skv, d, seed=0, B=BATCH, H=HEADS):
    torch.manual_seed(seed)
    q = torch.randn(B, H, 1, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, Skv, d, device="cuda")
    v = torch.randn(B, H, Skv, d, device="cuda")
    return q, k, v


needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")


@needs_cuda
@pytest.mark.parametrize("Sq,Skv,d", DECODE_SHAPES)
def test_kernel_matches_packed_reference(Sq, Skv, d):
    q, k, v = _inputs(Skv, d)
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec)
    ref = attention_reference_kv4(q, k_rec, v_rec)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)


@needs_cuda
@pytest.mark.parametrize("Skv", [33, 500, 2049, 4095])
@pytest.mark.parametrize("d", [64, 128])
def test_key_counts_that_do_not_divide_the_splits(Skv, d):
    q, k, v = _inputs(Skv, d, seed=1, B=2, H=3)
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec)
    ref = attention_reference_kv4(q, k_rec, v_rec)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)


@needs_cuda
@pytest.mark.parametrize("unpack", ["0", "1", "2"])
@pytest.mark.parametrize("d", [64, 128])
def test_each_element_position_is_read_from_the_right_place(monkeypatch, unpack, d):
    """One hot values at every element position: a lane mapping or nibble order
    slip moves the 1 to another position, which random data would hide."""
    monkeypatch.setenv("DECODE_KV4_UNPACK", unpack)
    B, H, Skv = 1, 1, d
    q = torch.zeros(B, H, 1, d, device="cuda", dtype=torch.bfloat16)   # equal weights
    k = torch.zeros(B, H, Skv, d, device="cuda")
    v = torch.zeros(B, H, Skv, d, device="cuda")
    v[0, 0, torch.arange(Skv), torch.arange(d)] = 6.0                  # key j carries 6 at element j
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec).float()
    torch.testing.assert_close(out, torch.full_like(out, 6.0 / Skv), atol=1e-3, rtol=0)

    # And for K: only key j0 matches q, so the output must be that key's value.
    j0 = d // 3
    q = torch.zeros(B, H, 1, d, device="cuda", dtype=torch.bfloat16)
    q[..., j0] = 40.0
    k[0, 0, torch.arange(Skv), torch.arange(d)] = 6.0
    v = torch.randn(B, H, Skv, d, device="cuda")
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec).float()
    want = kv4.unpack(v_rec, d)[0, 0, j0]
    torch.testing.assert_close(out[0, 0, 0], want.to(torch.bfloat16).float(), atol=2e-2, rtol=0)


@needs_cuda
@pytest.mark.parametrize("unpack", ["0", "1", "2"])
def test_edge_blocks_on_the_kernel(monkeypatch, unpack):
    monkeypatch.setenv("DECODE_KV4_UNPACK", unpack)
    d, Skv = 128, 64
    q, k, v = _inputs(Skv, d, seed=2, B=1, H=2)
    k[:, :, 3] = 0.0                 # an all zero key
    v[:, :, 5, :16] = -1e-6          # a block of "-0"
    v[:, :, 7, 40] = 1000.0          # an outlier that saturates its block
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec)
    ref = attention_reference_kv4(q, k_rec, v_rec)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=2e-2)


@needs_cuda
def test_error_against_the_unquantised_reference_is_reported_not_gated():
    """The format's cost on random data, for the write up. Random data says
    nothing about a model; this only guards against a gross kernel error."""
    q, k, v = _inputs(2048, 128, seed=3, B=2, H=4)
    out = _run(q, kv4.pack(k), kv4.pack(v)).float()
    exact = attention_reference(q, k.bfloat16(), v.bfloat16()).float()
    rel = ((out - exact).norm() / exact.norm()).item()
    print(f"\nkv4 vs BF16 attention output, relative L2 error on random data: {rel:.3f}")
    assert rel < 0.5


# ---- build B: the BF16 stub. Its output is not attention, but it is defined ----

@needs_cuda
@pytest.mark.parametrize("unroll", ["1", "2", "4", "8"])
@pytest.mark.parametrize("Skv", [33, 2049])
@pytest.mark.parametrize("d", [64, 128])
def test_bf16_stub_still_reads_every_key_and_value(monkeypatch, unroll, Skv, d):
    # Build B returns sum_j(s_j v_j) / sum_j(s_j) with s_j = q.k_j / sqrt(d). A build
    # whose K or V loads were optimised away could not match it. q and k are positive
    # so the denominator is far from zero.
    monkeypatch.setenv("DECODE_UNROLL", unroll)
    torch.manual_seed(0)
    q = torch.rand(2, 3, 1, d, device="cuda").add(0.5).to(torch.bfloat16)
    k = torch.rand(2, 3, Skv, d, device="cuda").add(0.5).to(torch.bfloat16)
    v = torch.randn(2, 3, Skv, d, device="cuda", dtype=torch.bfloat16)
    try:
        out = fused_attention_decode_stub(q, k, v)
    except RuntimeError as e:
        if "not implemented" in str(e) or "not built" in str(e):
            pytest.skip(str(e).splitlines()[0])
        raise
    s = (q.float() @ k.float().transpose(-1, -2)) / d ** 0.5          # (B, H, 1, Skv)
    ref = (s @ v.float()) / s.sum(-1, keepdim=True)
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-3)


@needs_cuda
@pytest.mark.parametrize("unpack", ["0", "1", "2"])
@pytest.mark.parametrize("unroll", ["1", "8"])
@pytest.mark.parametrize("Skv", [33, 2049])
@pytest.mark.parametrize("d", [64, 128])
def test_kv4_stub_still_reads_every_key_and_value(monkeypatch, unpack, unroll, Skv, d):
    # Build D, like build B, returns sum_j(s_j v_j) / sum_j(s_j), here over the
    # unpacked records. Dropped K or V loads, or a wrong scale, would not match.
    monkeypatch.setenv("DECODE_UNROLL", unroll)
    monkeypatch.setenv("DECODE_KV4_UNPACK", unpack)
    torch.manual_seed(0)
    q = torch.rand(2, 3, 1, d, device="cuda").add(0.5).to(torch.bfloat16)
    k_rec = kv4.pack(torch.rand(2, 3, Skv, d, device="cuda").add(0.5))
    v_rec = kv4.pack(torch.randn(2, 3, Skv, d, device="cuda"))
    out = _run(q, k_rec, v_rec, stub=True)
    s = (q.float() @ kv4.unpack(k_rec, d).transpose(-1, -2)) / d ** 0.5
    ref = (s @ kv4.unpack(v_rec, d)) / s.sum(-1, keepdim=True)
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-3)


@needs_cuda
@pytest.mark.parametrize("unpack", ["0", "1", "2"])
@pytest.mark.parametrize("unroll", ["1", "2", "4", "8"])
@pytest.mark.parametrize("d", [64, 128])
def test_kv4_every_unroll_matches_packed_reference(monkeypatch, unpack, unroll, d):
    monkeypatch.setenv("DECODE_UNROLL", unroll)
    monkeypatch.setenv("DECODE_KV4_UNPACK", unpack)
    q, k, v = _inputs(2049, d, seed=4, B=2, H=3)
    k_rec, v_rec = kv4.pack(k), kv4.pack(v)
    out = _run(q, k_rec, v_rec)
    ref = attention_reference_kv4(q, k_rec, v_rec)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)

