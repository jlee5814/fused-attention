"""Round trip tests for every rounding the quality script uses, plus the rotation
identity and the decode faithful attention path."""

import types

import pytest
import torch

from quality import kv_quality as kq

CUDA = torch.cuda.is_available()
DEV = "cuda" if CUDA else "cpu"
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")
needs_sm90 = pytest.mark.skipif(
    not CUDA or torch.cuda.get_device_capability()[0] < 9, reason="SGLang NVFP4 dequantize needs SM90+")
needs_sm100 = pytest.mark.skipif(
    not CUDA or torch.cuda.get_device_capability()[0] < 10,
    reason="FlashInfer fp4_quantize needs SM100+ (it refuses SM90)")


def _kv(seed=0, b=1, h=4, s=64, d=128, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, h, s, d, generator=g) * 2.0
    x[..., 7] *= 20.0  # one outlier channel, as real keys have
    return x.to(DEV, dtype)


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def _round_trip(fn, bound):
    x = _kv()
    y = fn(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.equal(fn(y), y), "rounding twice must equal rounding once"
    assert _rel(y, x) < bound


def test_kv4_round_trip():
    _round_trip(kq._kv4_round, 0.2)


def test_fp8_round_trip():
    _round_trip(kq._fp8_round, 0.05)


def test_kv4h_round_trip():
    y = kq._kv4h_round(_kv())
    assert _rel(y, _kv()) < 0.2


def test_rotation_without_rounding_is_identity():
    x = _kv()
    h = kq._hadamard(128, x.device)
    assert torch.allclose(h @ h, torch.eye(128, device=x.device), atol=1e-6)
    y = (x.float() @ h) @ h
    assert (y - x.float()).abs().max().item() < 1e-4 * x.float().abs().max().item()
    assert torch.equal(kq._rot_id(x), x) or _rel(kq._rot_id(x), x) < 1e-3


def test_centering_keys_leaves_attention_unchanged():
    """Subtracting one vector from every key in a head shifts each query's scores by a
    constant, which softmax ignores; the centered arms rely on this."""
    hq, hkv, s, d = 8, 2, 64, 128
    q, k, v = (_kv(i, h=h, s=s).float() for i, h in ((1, hq), (2, hkv), (3, hkv)))
    m = _module(hq, hkv, d)
    ref, _ = kq.sdpa_attention_forward(m, q, k, v, None, scaling=m.scaling)
    for calibrated in (False, True):
        kq.CAL_MEAN[0] = _kv(4, h=hkv, s=1).float()
        kq.STATE["layer"] = 0
        kc = kq._centered(kq._none, calibrated)(k)
        assert _rel(kc, k) > 0.05
        out, _ = kq.sdpa_attention_forward(m, q, kc, v, None, scaling=m.scaling)
        assert _rel(out, ref) < 1e-4


@needs_cuda
def test_sg_mx_round_trip():
    from quality import sg_formats
    _round_trip(sg_formats.sg_mx_round, 0.3)


@needs_sm100
def test_sg_nvfp4_round_trip_and_port_is_bit_exact():
    from quality import sg_formats
    _round_trip(sg_formats.sg_nvfp4_round, 0.2)
    x = _kv()
    real = sg_formats.NVFP4.quantize(sg_formats._flat(x), sg_formats._global_scale(x.device))
    port = sg_formats.nvfp4_port_quantize(sg_formats._flat(x))
    assert torch.equal(real[0], port[0]) and torch.equal(real[1].view(torch.uint8), port[1].view(torch.uint8))


@needs_sm90
def test_nvfp4_port_round_trip_and_match_kv4():
    from quality import sg_formats
    _round_trip(sg_formats.nvfp4_port_round, 0.2)
    x = _kv()
    a, b = sg_formats.nvfp4_port_round(x), kq._kv4_round(x)
    match = (a == b).float().mean().item()
    print(f"nvfp4-port equals kv4 on {match:.4%} of elements; rel diff {_rel(a, b):.2e}")
    assert match > 0.95


def test_e2m1_codes_match_kv4():
    from quality import sg_formats
    v = torch.linspace(-8, 8, 4001)
    assert torch.equal(sg_formats._e2m1_code(v), kq.kv4._codes(v).to(torch.uint8))


def _module(hq, hkv, d):
    return types.SimpleNamespace(num_key_value_groups=hq // hkv, scaling=d ** -0.5,
                                 is_causal=True, training=False, layer_idx=0)


@needs_cuda
@pytest.mark.parametrize("correct_diag", [True, False])
def test_decode_faithful_matches_sdpa_when_nothing_is_rounded(correct_diag):
    hq, hkv, s, d = 8, 2, 128, 128
    q, k, v = _kv(1, h=hq, s=s), _kv(2, h=hkv, s=s), _kv(3, h=hkv, s=s)
    m = _module(hq, hkv, d)
    ref, _ = kq.sdpa_attention_forward(m, q, k, v, None, scaling=m.scaling)
    out = kq.decode_faithful_attention(m, q, k, v, k, v, m.scaling, correct_diag)
    assert _rel(out, ref) < 1e-2


@needs_cuda
def test_decode_faithful_without_diag_equals_rounded_sdpa():
    hq, hkv, s, d = 8, 2, 128, 128
    q, k, v = _kv(1, h=hq, s=s), _kv(2, h=hkv, s=s), _kv(3, h=hkv, s=s)
    kh, vh = kq._kv4_round(k), kq._kv4_round(v)
    m = _module(hq, hkv, d)
    ref, _ = kq.sdpa_attention_forward(m, q, kh, vh, None, scaling=m.scaling)
    out = kq.decode_faithful_attention(m, q, k, v, kh, vh, m.scaling, correct_diag=False)
    assert _rel(out, ref) < 1e-2
    # the diagonal correction must change the result, and only toward the unrounded one
    full, _ = kq.sdpa_attention_forward(m, q, k, v, None, scaling=m.scaling)
    faithful = kq.decode_faithful_attention(m, q, k, v, kh, vh, m.scaling, correct_diag=True)
    assert _rel(faithful, full) < _rel(out, full)
    # the first query has only itself to read, so its output is exact
    assert _rel(faithful[:, :1], full[:, :1]) < 1e-2
