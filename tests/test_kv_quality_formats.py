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
def test_sg_nvfp4_round_trip_and_port_matches_kernel():
    """The port against FlashInfer's nvfp4_kv_quantize, the kernel SGLang calls on SM100.
    The port uses an exact reciprocal where the kernel uses rcp.approx.ftz. SGLang measures
    that substitution as changing about 0.1% of output nibbles on random BF16 input
    (nvfp4_store_kv_index.cuh, rcp_approx), so up to 0.5% of nibbles, and of scale bytes,
    may differ."""
    from quality import sg_formats
    _round_trip(sg_formats.sg_nvfp4_round, 0.2)
    x = _kv()
    real = sg_formats.NVFP4.quantize(sg_formats._flat(x), sg_formats._global_scale(x.device))
    port = sg_formats.nvfp4_port_quantize(sg_formats._flat(x))
    nibbles = lambda b: torch.stack((b & 0x0F, b >> 4), -1)
    nibble_diff = (nibbles(real[0].view(torch.uint8)) != nibbles(port[0])).float().mean().item()
    scale_diff = (real[1].view(torch.uint8) != port[1].view(torch.uint8)).float().mean().item()
    print(f"port against kernel: {nibble_diff:.4%} of nibbles, {scale_diff:.4%} of scales differ")
    assert nibble_diff <= 0.005 and scale_diff <= 0.005


@needs_sm90
def test_nvfp4_port_round_trip_and_match_kv4():
    from quality import sg_formats
    _round_trip(sg_formats.nvfp4_port_round, 0.2)
    x = _kv()
    a, b = sg_formats.nvfp4_port_round(x), kq._kv4_round(x)
    match = (a == b).float().mean().item()
    print(f"nvfp4-port equals kv4 on {match:.4%} of elements; rel diff {_rel(a, b):.2e}")
    assert match > 0.95



def _fp4_test_tensor(seed=0):
    """[B, H, S, d] BF16 over a wide range of block magnitudes, with an outlier channel,
    zero blocks, blocks small enough to underflow an E4M3 scale, and block maxima just
    above 6 * 2^k, where FP4 MX's exponent depends on intermediate precision."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, 4, 64, 128, generator=g)
    x = x * torch.exp2(torch.randint(-12, 10, (2, 4, 64, 1), generator=g).float())
    x[..., 7] *= 20.0
    x[0, 0, 0, :16] = 0.0
    x[0, 1, 3, :] = 0.0
    x[0, 2, 5, 16:32] = 1e-3                          # amax / 6 below 2^-10: scale 0
    for i, m in enumerate((96.5, 1544.0, 0.1884765625, 0.0942382812, 6.03125, 300.0)):
        x[1, 0, i, :16] = 0.1
        x[1, 0, i, 3] = m
    return x.bfloat16()


def test_sg_mx_equals_sglang_compiled_on_cpu():
    """sg-mx is SGLang's own compiled function: exact equality with a direct call, with
    eager FP32 arithmetic (decision A), and a difference from eager BF16 on the boundary
    blocks, which shows the compiled semantics are in force."""
    from quality import sg_formats as sg
    q, dq = sg.MX16.batched_quantize, sg.MX16.batched_dequantize
    q_eager, dq_eager = q._torchdynamo_orig_callable, dq._torchdynamo_orig_callable
    for seed in range(3):
        x = _fp4_test_tensor(seed)
        y = sg.sg_mx_round(x)
        direct = dq(*q(sg._flat(x)), dtype=x.dtype).reshape(x.shape)
        fp32 = dq_eager(*q_eager(sg._flat(x).float()), dtype=x.dtype).reshape(x.shape)
        bf16 = dq_eager(*q_eager(sg._flat(x)), dtype=x.dtype).reshape(x.shape)
        assert torch.equal(y, direct)
        assert torch.equal(y, fp32)
        assert not torch.equal(y, bf16)
        assert torch.equal(y[0, 0, 0, :16], torch.zeros(16, dtype=x.dtype))
        assert torch.equal(y[0, 1, 3], torch.zeros(128, dtype=x.dtype))
    # amax 96.5: exponent 5 (scale 32), so 96.5 / 32 = 3.02 rounds to 3, not clipped to 6 * 16
    assert y[1, 0, 0, 3].item() == 96.0


def _key_like(seed=0):
    """PR 56225's own test input as [B, H, S, d]: per channel scales with outliers every
    17th channel, as in real keys (sglang#56197)."""
    g = torch.Generator().manual_seed(seed)
    channel_scale = torch.exp(torch.randn(128, generator=g))
    channel_scale[::17] *= 8.0
    return (torch.randn(2, 4, 32, 128, generator=g) * channel_scale).bfloat16()


def test_sg_mx_56225_equals_a_direct_call_on_cpu():
    """The harness format is PR 56225's compiled batched_quantize and the unchanged
    batched_dequantize, bit for bit, on [B, H, S, d] as attention passes it."""
    from quality import sg_formats as sg
    q, dq = sg.MX16_56225.batched_quantize, sg.MX16_56225.batched_dequantize
    for x in (_key_like(0), _key_like(1), _fp4_test_tensor(0)):
        k_hat, v_hat = kq.round_kv(x, x, "sg-mx-56225")
        direct = dq(*q(sg._flat(x)), dtype=x.dtype).reshape(x.shape)
        assert torch.equal(k_hat, direct) and torch.equal(v_hat, direct)


def test_sg_mx_56225_differs_from_sg_mx_only_by_a_lower_exponent():
    """On key like input the PR picks the exponent below the ceiling on some blocks. There
    the scale byte is exactly one lower; every other block rounds as on main."""
    from quality import sg_formats as sg
    x = _key_like(0)
    s_main, s_pr = sg.mx_scale_bytes(x, "sg-mx").int(), sg.mx_scale_bytes(x, "sg-mx-56225").int()
    lower = s_pr == s_main - 1
    assert lower.any() and ((s_pr == s_main) | lower).all()
    y_main, y_pr = sg.sg_mx_round(x), sg.sg_mx_56225_round(x)
    blocks = lambda t: sg._flat(t).reshape(*s_main.shape, 16)
    same = (blocks(y_main) == blocks(y_pr)).all(-1)
    assert (~same).any()
    assert same[~lower].all()
    err = lambda y: ((y.float() - x.float()) ** 2).sum().item()
    assert err(y_pr) < err(y_main)
    print(f"PR 56225 lowers the exponent on {lower.float().mean().item():.2%} of blocks")


def test_sg_mx_56225_scale_choice_matches_the_pr_test():
    """The PR's two block vector: block A takes exponent 0 (byte 127), block B exponent 1 (128)."""
    from quality import sg_formats as sg
    block_a = [6.2] + [0.3] * 7 + [-0.3] * 8
    block_b = [11.9, -11.5] + [0.3] * 14
    x = torch.tensor([block_a + block_b], dtype=torch.float32).view(1, 1, 1, 32)
    assert sg.mx_scale_bytes(x, "sg-mx-56225").flatten().tolist() == [127, 128]
    assert sg.mx_scale_bytes(x, "sg-mx").flatten().tolist() == [128, 128]


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e4m3_positive():
    """All finite non negative E4M3 values by code: subnormals m/8 * 2^-6, then (1 + m/8) * 2^(e - 7)."""
    import numpy as np
    out = []
    for code in range(0x7F):
        e, m = code >> 3, code & 7
        out.append(np.float32(m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)))
    return out


def _rn_even(v, table):
    """Index of the nearest table value to v >= 0, ties to the even code, saturating at the top."""
    return min(range(len(table)), key=lambda i: (abs(float(table[i]) - float(v)), i & 1))


def _quantize_block_transcription(block, global_scale=1.0):
    """A transcription of quantize_block in SGLang's
    python/sglang/kernels/jit/csrc/minimax/nvfp4_store_kv_index.cuh, scalar by scalar in
    FP32, with rcp.approx.ftz replaced by an exact reciprocal (decision B):
        sf  = rcp(gs) * (amax * rcp(6)), to E4M3 (rn, satfinite) and read back
        osc = sf != 0 ? rcp(sf * gs) : 0
        cvt.rn.satfinite.e2m1 of v * osc
    Returns (scale code, 16 E2M1 codes)."""
    import numpy as np
    f32 = np.float32
    rcp = lambda a: f32(1.0) / f32(a)
    v = [f32(t) for t in block]
    amax = f32(0.0)
    for t in v:
        amax = abs(t) if abs(t) > amax else amax  # noqa: FURB136  the kernel's a > amax ? a : amax
    e4m3 = _e4m3_positive()
    sf = f32(rcp(global_scale) * f32(amax * rcp(6.0)))
    sf_code = _rn_even(min(sf, f32(448.0)), e4m3)
    sf = e4m3[sf_code]
    osc = rcp(f32(sf * f32(global_scale))) if sf != 0 else f32(0.0)
    codes = []
    for t in v:
        s = f32(t * osc)
        c = _rn_even(min(abs(s), f32(6.0)), _E2M1)
        codes.append(c | 8 if np.signbit(s) else c)
    return sf_code, codes


def test_sg_nvfp4_matches_quantize_block_transcription():
    """sg-nvfp4 against a transcription of SGLang's quantize_block (not SGLang's own code
    running: its quantize needs FlashInfer on SM100 or SM120). The kernel writes -0 (code 8)
    where a negative value rounds to zero; the port writes +0. Codes are compared with
    that sign dropped, and the round trip values (where -0 == +0) compared exactly."""
    from quality import sg_formats as sg
    x = _fp4_test_tensor(0)[:, :, :16]                 # 2 * 4 * 16 * 8 = 1024 blocks
    flat = sg._flat(x)
    fp4, sf8 = sg.nvfp4_port_quantize(flat)
    codes = torch.empty(*flat.shape, dtype=torch.uint8)
    codes[..., 0::2], codes[..., 1::2] = fp4 & 0x0F, fp4 >> 4
    blocks = flat.float().reshape(-1, 16)
    want_sf, want_codes = zip(*(_quantize_block_transcription(b.tolist()) for b in blocks))
    want_sf = torch.tensor(want_sf, dtype=torch.uint8)
    want_codes = torch.tensor(want_codes, dtype=torch.uint8)
    assert torch.equal(sf8.view(torch.uint8).reshape(-1), want_sf)
    zero_sign = lambda c: torch.where(c == 8, torch.zeros_like(c), c)
    assert torch.equal(zero_sign(codes.reshape(-1, 16)), zero_sign(want_codes))
    assert (want_sf == 0).any() and (want_codes == 7).any()   # underflow and saturation were hit
    e4m3 = torch.tensor(_e4m3_positive())[want_sf.long()]
    e2m1 = torch.tensor(_E2M1 + tuple(-v for v in _E2M1))[want_codes.long()]
    want = (e2m1 * e4m3[:, None]).reshape(x.shape).to(x.dtype)
    assert torch.equal(sg.sg_nvfp4_round(x), want)


def test_nvfp4_dequantize_matches_sglang_pytorch_path():
    """nvfp4_dequantize against SGLang's own NVFP4KVQuantizeUtil.dequantize PyTorch path,
    run on the CPU with the platform reported as SM90. SGLang's path broadcasts per block
    scales correctly only when they come flattened to [B, M*N/16], as nvfp4_port_round
    passes them."""
    from quality import sg_formats as sg
    flat = sg._flat(_fp4_test_tensor(1))
    fp4, sf8 = sg.nvfp4_port_quantize(flat)
    real_platform = sg._REF.get_platform
    sg._REF.get_platform = lambda: types.SimpleNamespace(is_sm90=True, is_sm100=False, is_sm120=False)
    try:
        ref = sg.NVFP4.dequantize(fp4, sf8.reshape(sf8.shape[0], -1), 1.0, dtype=torch.bfloat16)
    finally:
        sg._REF.get_platform = real_platform
    assert torch.equal(sg.nvfp4_dequantize(fp4, sf8, 1.0, dtype=torch.bfloat16), ref)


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


def _e4m3_tie_tensor():
    """_fp4_test_tensor plus blocks whose amax / 6 is exactly halfway between two E4M3
    values: amax 7.125 (1.1875, between 1.125 and 1.25: round to even goes up) and amax
    6.375 (1.0625, between 1.0 and 1.125: round to even goes down), at several scales."""
    x = _fp4_test_tensor(1).float()
    for i, amax in enumerate((7.125, 6.375, 7.125 * 2**-6, 6.375 * 2**4, 0.75 * 6 * 1.0625)):
        x[1, 1, i, :16] = torch.linspace(-0.5, 0.5, 16) * amax
        x[1, 1, i, 5] = -amax
    return x.bfloat16()


def _nibbles(b):
    return torch.stack((b & 0x0F, b >> 4), -1).flatten(-2)


def test_fp4_e4m3_block16_equals_pr55684_on_cpu():
    """fp4_e4m3_block16 against SGLang PR 55684's own PyTorch code, bit for bit:
    rounding equals the PR's dequantize_compressed_kv_fp4 on the harness's code and scale
    bytes (the PR function, run from the vendored file), and equals the PR's reference
    fake_quant_compressed_kv numerically, with every bitwise difference a signed zero:
    the kernel stores +0 (code 0) where fake_quant_compressed_kv returns -0."""
    from quality import sg_formats as sg
    for x in (*(_fp4_test_tensor(s) for s in range(3)), _e4m3_tie_tensor()):
        codes, scales = sg.fp4_e4m3_block16_quantize(x)
        assert codes.shape == (*x.shape[:-1], 64) and scales.shape == (*x.shape[:-1], 8)
        assert codes.dtype == scales.dtype == torch.uint8
        y = sg.fp4_e4m3_block16_round(x)
        assert y.dtype == x.dtype and y.shape == x.shape
        assert torch.equal(y.view(torch.int16), sg.PR55684_DEQUANTIZE(codes, scales, x.dtype).view(torch.int16))
        ref = sg.FAKE_55684_MOD.fake_quant_compressed_kv(x)
        assert torch.equal(y, ref), "numeric difference from the PR's fake_quant_compressed_kv"
        bitwise = y.view(torch.int16) != ref.view(torch.int16)
        assert bool(((y == 0) & (ref == 0))[bitwise].all()), "a bitwise difference that is not a signed zero"
        assert not bool((_nibbles(codes) == 8).any()), "the PR kernel never stores code 8 (-0)"
        assert not bool(torch.signbit(y[y == 0]).any())
    _round_trip(sg.fp4_e4m3_block16_round, 0.2)


def test_fp4_e4m3_block16_against_kv4():
    """Same layout as kv4; values differ only in blocks whose amax / 6 is an exact E4M3 tie
    (kv4 takes the lower value, the PR rounds to even), plus signed zeros."""
    from fused_attention import kv4
    from quality import sg_formats as sg
    x = _e4m3_tie_tensor()
    codes, scales = sg.fp4_e4m3_block16_quantize(x)
    rec = kv4.pack(x)
    assert rec.shape[-1] == codes.shape[-1] + scales.shape[-1] == 72
    kv4_scales = rec[..., 64:]
    y, k = sg.fp4_e4m3_block16_round(x).float(), kq._kv4_round(x).float()
    blocks_differ = (y.unflatten(-1, (8, 16)) != k.unflatten(-1, (8, 16))).any(-1)
    scale_differ = scales != kv4_scales
    assert torch.equal(blocks_differ, scale_differ), "values differ only where the scale byte differs"
    amax6 = x.float().unflatten(-1, (8, 16)).abs().amax(-1) / 6.0
    table = kv4.e4m3_table()
    lo, hi = table[kv4_scales[scale_differ].long()], table[scales[scale_differ].long()]
    assert bool((hi > lo).all()) and torch.equal(amax6[scale_differ], (lo + hi) / 2), "a non tie difference"
    print(f"fp4_e4m3_block16 vs kv4: {int(scale_differ.sum())} of {scale_differ.numel()} blocks differ, all E4M3 ties")
    assert int(scale_differ.sum()) >= 2                   # the crafted round up ties


@needs_cuda
def test_fp4_e4m3_block16_equals_pr55684_triton_kernel():
    """The harness quantize against PR 55684's Triton store kernel itself, run from the
    vendored file: code bytes, scale bytes and dequantized output equal bit for bit."""
    import importlib.util

    from quality import sg_formats as sg
    spec = importlib.util.spec_from_file_location("fp4_compressed_kv_pr55684", sg.REF_55684)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for x in (*(_fp4_test_tensor(s) for s in range(3)), _e4m3_tie_tensor()):
        x = x.to("cuda")
        t = x.reshape(-1, x.shape[-1])[:, None, :].contiguous()      # [tokens, 1 head, d]
        slots = t.shape[0] + 5
        loc = torch.randperm(slots, device="cuda")[: t.shape[0]]
        codes = torch.zeros(slots, 1, 64, dtype=torch.uint8, device="cuda")
        scales = torch.zeros(slots, 1, 8, dtype=torch.uint8, device="cuda")
        mod.store_compressed_kv_fp4(t, loc, codes, scales)
        k_codes, k_scales = codes[loc], scales[loc]
        h_codes, h_scales = sg.fp4_e4m3_block16_quantize(t)
        assert torch.equal(k_codes, h_codes) and torch.equal(k_scales, h_scales)
        kernel = mod.dequantize_compressed_kv_fp4(k_codes, k_scales, x.dtype).reshape(x.shape)
        assert torch.equal(kernel.view(torch.int16), sg.fp4_e4m3_block16_round(x).view(torch.int16))
