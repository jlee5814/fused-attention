import struct

import pytest
import torch

from fused_attention import (
    attention_reference, attention_reference_k8v4, fused_attention_k8v4, k8v4_built,
)
from fused_attention import k8v4, kv4
from bench.shapes import DECODE_SHAPES, BATCH, HEADS


# Frozen copy of _fp8_round from quality/kv_quality.py at bf105ad (branch
# kv-recipes-accuracy), the fp8 arm the accuracy runs used. Do not edit it.
# tools/check_fp8_round_frozen.py confirms it still matches that commit.
def _fp8_round(x):
    """Nearest E4M3 value, element by element, no scale; |x| above 448 saturates."""
    table = kv4.e4m3_table(x.device)[0:127]            # +0 .. 448, ascending
    a = x.float().abs().clamp(max=448.0).contiguous()
    hi = torch.searchsorted(table, a).clamp(1, table.numel() - 1)
    lo = hi - 1
    pick_hi = (table[hi] - a) < (a - table[lo])
    mag = torch.where(pick_hi, table[hi], table[lo])
    return torch.where(x < 0, -mag, mag).to(x.dtype)


NAN_BYTES = (0x7F, 0xFF)


def _all_bf16():
    """Every BF16 bit pattern that is not NaN, as BF16."""
    bits = torch.arange(-(2**15), 2**15, dtype=torch.int32).to(torch.int16)
    x = bits.view(torch.bfloat16)
    return x[~torch.isnan(x)]


def _grid_midpoints():
    """Every tie: the midpoint of each pair of adjacent E4M3 magnitudes, both signs."""
    t = kv4.e4m3_table()[0:127].double()
    mid = ((t[1:] + t[:-1]) / 2).float()
    assert torch.equal(mid.double(), (t[1:] + t[:-1]) / 2)   # exact in float32
    return torch.cat([mid, -mid])


def _wide_float32(n=200_000, seed=0):
    g = torch.Generator().manual_seed(seed)
    mag = torch.exp2(torch.empty(n).uniform_(-14, 12, generator=g))
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    edges = torch.tensor([0.0, -0.0, 448.0, -448.0, 464.0, -464.0, 480.0, 1e30, -1e30,
                          float("inf"), float("-inf"), 2.0**-9, 2.0**-10, -(2.0**-10)])
    near_max = torch.nextafter(torch.tensor([448.0, 448.0]), torch.tensor([0.0, 1e9]))
    return torch.cat([mag * sign, edges, near_max, -near_max])


# ---- the record itself: runs on CPU ----

@pytest.mark.parametrize("d", [64, 128])
def test_record_width_round_trip_and_idempotence(d):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 50, d) * 20
    k = k8v4.pack_fp8(x)
    assert k.dtype == torch.uint8 and k.shape == (2, 3, 50, d)
    assert k8v4.record_bytes_k8v4(d) == d + d // 2 + d // 16
    y = k8v4.unpack_fp8(k)
    assert y.dtype == torch.float32 and y.shape == x.shape
    # Decoded values are a fixed point, compared by value. The bytes are too, except a
    # negative value that rounded to zero: 0x80 decodes to -0.0, which packs to 0x00.
    assert torch.equal(k8v4.unpack_fp8(k8v4.pack_fp8(y)), y)
    nonzero = y != 0
    assert torch.equal(k8v4.pack_fp8(y)[nonzero], k[nonzero])


def test_record_bytes_at_d_128():
    assert k8v4.record_bytes_k8v4(128) == 200
    assert k8v4.record_bytes_k8v4(64) == 100


def test_exact_on_the_e4m3_grid():
    byte = torch.tensor([b for b in range(256) if b not in NAN_BYTES], dtype=torch.uint8)
    val = k8v4.unpack_fp8(byte)
    assert torch.isfinite(val).all()
    back = k8v4.pack_fp8(val)
    want = torch.where(byte == 0x80, torch.zeros_like(byte), byte)   # -0.0 packs to 0x00
    assert torch.equal(back, want)
    # Grid values in a [..., d] tensor, BF16 input included.
    torch.manual_seed(0)
    x = val[torch.randint(0, val.numel(), (64, 128))]
    assert torch.equal(k8v4.unpack_fp8(k8v4.pack_fp8(x)), x)
    assert torch.equal(k8v4.unpack_fp8(k8v4.pack_fp8(x.bfloat16())), x)


@pytest.mark.parametrize("x,byte", [
    (0.0, 0x00),
    (-0.0, 0x00),               # ruling 2: an input of -0.0 packs to 0x00
    (-1e-6, 0x80),              # ruling 2: a negative value that rounds to zero packs to 0x80
    (-(2.0**-10), 0x80),        # a tie between -0 and -2^-9 keeps the smaller magnitude
    (2.0**-10, 0x00),           # the same tie, positive
    (2.0**-10 * 1.001, 0x01),
    (2.0**-9, 0x01),            # the smallest subnormal
    (-(2.0**-9), 0x81),
    (7 * 2.0**-9, 0x07),        # the largest subnormal
    (2.0**-6, 0x08),            # the smallest normal
    (1.0, 0x38),
    (-1.0, 0xB8),
    (1.1875, 0x39),             # ruling 1: a tie goes to the smaller magnitude (torch's cast gives 0x3A)
    (448.0, 0x7E),              # the largest
    (-448.0, 0xFE),
    (464.0, 0x7E),              # saturation on both signs
    (-464.0, 0xFE),
    (1e30, 0x7E),
    (-1e30, 0xFE),
    (float("inf"), 0x7E),
    (float("-inf"), 0xFE),
])
def test_edges(x, byte):
    for dtype in (torch.float32, torch.bfloat16):
        t = torch.tensor([x], dtype=dtype)
        if dtype == torch.bfloat16 and t.float().item() != x:
            continue                                    # not representable in BF16
        got = int(k8v4.pack_fp8(t)[0])
        assert got == byte, f"{x} as {dtype}: 0x{got:02X}, want 0x{byte:02X}"


def test_decoded_zeros_compare_by_value():
    z = k8v4.unpack_fp8(torch.tensor([0x00, 0x80], dtype=torch.uint8))
    assert (z == 0).all()


def test_never_writes_the_nan_bytes():
    for x in (_all_bf16(), _all_bf16().float(), _wide_float32(), _grid_midpoints(),
              torch.randn(100_000) * 1e4):
        b = k8v4.pack_fp8(x)
        for nan in NAN_BYTES:
            assert not (b == nan).any(), f"wrote 0x{nan:02X}"


@pytest.mark.parametrize("name,make", [
    ("every BF16 value", _all_bf16),
    ("every BF16 value as float32", lambda: _all_bf16().float()),
    ("float32 from 2^-14 to 2^12 and edges", _wide_float32),
    ("every tie", _grid_midpoints),
])
def test_matches_the_accuracy_script_rounding(name, make):
    """unpack_fp8(pack_fp8(x)) equals the frozen _fp8_round(x), compared by value."""
    x = make()
    got = k8v4.unpack_fp8(k8v4.pack_fp8(x))
    want = _fp8_round(x).float()
    bad = got != want
    assert not bad.any(), (
        f"{name}: {int(bad.sum())} mismatches, first x={x[bad][0].item()!r} "
        f"got {got[bad][0].item()} want {want[bad][0].item()}"
    )


def test_reference_is_two_pass_attention_over_the_unpacked_record():
    torch.manual_seed(0)
    d, Skv = 128, 40
    q = torch.randn(2, 3, 1, d, dtype=torch.bfloat16)
    k_fp8 = k8v4.pack_fp8(torch.randn(2, 3, Skv, d))
    v_rec = kv4.pack(torch.randn(2, 3, Skv, d))
    out = attention_reference_k8v4(q, k_fp8, v_rec)
    kf, vf = k8v4.unpack_fp8(k_fp8).double(), kv4.unpack(v_rec, d).double()
    p = torch.softmax(q.double() @ kf.transpose(-1, -2) / d**0.5, dim=-1)
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    torch.testing.assert_close(out.float(), (p @ vf).float(), atol=1e-2, rtol=0)


def _gap3_decode(b):
    """GAP 3 of csrc/decode_k8v4.cuh, k8_decode<1>, transcribed line for line."""
    sign = (b & 0x80) << 24
    mag = b & 0x7F
    if mag < 8:
        sub = mag * 2.0**-9
        return -sub if sign else sub
    return struct.unpack("<f", struct.pack("<I", sign | ((mag << 20) + 0x3C000000)))[0]


# Checks the GAP 3 formula as transcribed here, not the compiled kernel. Skips 0x7F and
# 0xFF: the table holds NaN there, and the decoder does not special case them.
def test_bit_decode_formula_matches_table():
    table = kv4.e4m3_table().tolist()
    half = kv4.kernel_scale_table("cpu").tolist()
    bad = []
    for b in range(256):
        if b in NAN_BYTES:
            continue
        got = _gap3_decode(b)
        if not (got == table[b] and got == 2 * half[b]):
            bad.append((b, table[b], 2 * half[b], got))
    assert not bad, "first mismatches (byte, table, 2*scale, decoded): " + ", ".join(
        f"0x{b:02X}: {t!r}, {s!r}, {g!r}" for b, t, s, g in bad[:5])


# ---- the kernel: needs CUDA and an extension built with FA_K8V4=1 ----

needs_kernel = pytest.mark.skipif(
    not (torch.cuda.is_available() and k8v4_built()),
    reason="needs CUDA and the k8v4 kernel (build with FA_K8V4=1)",
)
UNPACKS = ["0", "1"]


def _inputs(Skv, d, seed=0, B=BATCH, H=HEADS):
    torch.manual_seed(seed)
    q = torch.randn(B, H, 1, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(B, H, Skv, d, device="cuda")
    v = torch.randn(B, H, Skv, d, device="cuda")
    return q, k, v


def _packed(k, v):
    return k8v4.pack_fp8(k), kv4.pack(v)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("Sq,Skv,d", DECODE_SHAPES)
def test_kernel_matches_packed_reference(monkeypatch, Sq, Skv, d, unpack):
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    q, k, v = _inputs(Skv, d)
    k8, v4 = _packed(k, v)
    out = fused_attention_k8v4(q, k8, v4)
    ref = attention_reference_k8v4(q, k8, v4)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)


@needs_kernel
def test_both_key_decoders_give_identical_output(monkeypatch):
    """Decoder 0 reads half the value from the table and doubles the score; decoder 1
    builds the full value. Both are exact in float32, so the outputs must match bit for bit."""
    for Sq, Skv, d in DECODE_SHAPES:
        q, k, v = _inputs(Skv, d)
        k8, v4 = _packed(k, v)
        out = {}
        for unpack in UNPACKS:
            monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
            out[unpack] = fused_attention_k8v4(q, k8, v4)
        if not torch.equal(out["0"], out["1"]):
            diff = (out["0"].float() - out["1"].float()).abs()
            pytest.fail(f"Skv={Skv}, d={d}: max abs diff {diff.max().item()}, "
                        f"{int((diff != 0).sum())} of {diff.numel()} elements differ")


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("Skv", [33, 500, 2049, 4095])
@pytest.mark.parametrize("d", [64, 128])
def test_key_counts_that_do_not_divide_the_splits(monkeypatch, Skv, d, unpack):
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    q, k, v = _inputs(Skv, d, seed=1, B=2, H=3)
    k8, v4 = _packed(k, v)
    out = fused_attention_k8v4(q, k8, v4)
    ref = attention_reference_k8v4(q, k8, v4)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("d", [64, 128])
def test_each_element_position_is_read_from_the_right_place(monkeypatch, unpack, d):
    """One hot values at every element position: a lane mapping or byte order slip
    moves the one to another position, which random data would hide."""
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    B, H, Skv = 1, 1, d
    q = torch.zeros(B, H, 1, d, device="cuda", dtype=torch.bfloat16)   # equal weights
    k = torch.zeros(B, H, Skv, d, device="cuda")
    v = torch.zeros(B, H, Skv, d, device="cuda")
    v[0, 0, torch.arange(Skv), torch.arange(d)] = 6.0                  # key j carries 6 at element j
    out = fused_attention_k8v4(q, *_packed(k, v)).float()
    torch.testing.assert_close(out, torch.full_like(out, 6.0 / Skv), atol=1e-3, rtol=0)

    # And for K: only key j0 matches q, so the output must be that key's value.
    for j0 in (0, d // 3, d - 1):
        q = torch.zeros(B, H, 1, d, device="cuda", dtype=torch.bfloat16)
        q[..., j0] = 40.0
        k = torch.zeros(B, H, Skv, d, device="cuda")
        k[0, 0, torch.arange(Skv), torch.arange(d)] = 6.0
        v = torch.randn(B, H, Skv, d, device="cuda")
        k8, v4 = _packed(k, v)
        out = fused_attention_k8v4(q, k8, v4).float()
        want = kv4.unpack(v4, d)[0, 0, j0]
        torch.testing.assert_close(out[0, 0, 0], want.to(torch.bfloat16).float(), atol=2e-2, rtol=0)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("unroll", ["1", "2", "4", "8"])
@pytest.mark.parametrize("d", [64, 128])
def test_every_unroll_matches_packed_reference(monkeypatch, unpack, unroll, d):
    monkeypatch.setenv("DECODE_UNROLL", unroll)
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    q, k, v = _inputs(2049, d, seed=4, B=2, H=3)
    k8, v4 = _packed(k, v)
    out = fused_attention_k8v4(q, k8, v4)
    ref = attention_reference_k8v4(q, k8, v4)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=0)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("unroll", ["1", "8"])
@pytest.mark.parametrize("Skv", [33, 2049])
@pytest.mark.parametrize("d", [64, 128])
def test_k8v4_stub_still_reads_every_key_and_value(monkeypatch, unpack, unroll, Skv, d):
    # Build G, like builds B and D, returns sum_j(s_j v_j) / sum_j(s_j) over the unpacked
    # records. Dropped K or V loads, or a wrong key decode or scale, would not match.
    monkeypatch.setenv("DECODE_UNROLL", unroll)
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    torch.manual_seed(0)
    q = torch.rand(2, 3, 1, d, device="cuda").add(0.5).to(torch.bfloat16)
    k8 = k8v4.pack_fp8(torch.rand(2, 3, Skv, d, device="cuda").add(0.5))
    v4 = kv4.pack(torch.randn(2, 3, Skv, d, device="cuda"))
    out = fused_attention_k8v4(q, k8, v4, stub=True)
    s = (q.float() @ k8v4.unpack_fp8(k8).transpose(-1, -2)) / d ** 0.5
    ref = (s @ kv4.unpack(v4, d)) / s.sum(-1, keepdim=True)
    assert torch.allclose(out.float(), ref, rtol=2e-2, atol=2e-3)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("sign", ["positive", "negative"])
def test_every_e4m3_byte_decodes_to_its_value_in_the_kernel(monkeypatch, unpack, sign):
    """Extra test 1. Key j holds one byte at element j and zeros elsewhere; q is all
    ones, so its score is that byte's value / sqrt(d). Value j is 6 at element j only, so
    build G writes 6 s_j / sum(s) to element j: every byte, subnormals and 448 included,
    is checked on its own, at a different lane and byte position each."""
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    d = 128
    byte = torch.arange(0, 127, dtype=torch.uint8)                    # 0x00 .. 0x7E
    if sign == "negative":
        byte = byte | 0x80                                            # 0x80 .. 0xFE
    Skv = byte.numel()
    k8 = torch.zeros(1, 1, Skv, d, dtype=torch.uint8)
    k8[0, 0, torch.arange(Skv), torch.arange(Skv)] = byte
    v = torch.zeros(1, 1, Skv, d)
    v[0, 0, torch.arange(Skv), torch.arange(Skv)] = 6.0
    q = torch.ones(1, 1, 1, d, dtype=torch.bfloat16, device="cuda")
    k8, v4 = k8.cuda(), kv4.pack(v).cuda()
    out = fused_attention_k8v4(q, k8, v4, stub=True).float()[0, 0, 0]
    s = k8v4.unpack_fp8(byte).double().cuda() / d ** 0.5
    want = torch.zeros(d, dtype=torch.float64, device="cuda")
    want[:Skv] = 6.0 * s / s.sum()
    bad = ~torch.isclose(out.double(), want, rtol=1e-2, atol=0)
    if bad.any():
        j = int(bad.nonzero()[0])
        b = f"byte 0x{int(byte[j]):02X}" if j < Skv else "no byte"
        pytest.fail(f"element {j} ({b}): kernel {out[j].item()}, want {want[j].item()}")


def _score_probe(d, seed=0):
    """Inputs for test_score_e_reads_key_element_e, on CPU. Head e has q one hot at
    element e. Key 0 holds a distinct byte at each element; key 1 is 448 everywhere.
    Value 0 is 6 everywhere, value 1 is zero. Returns q, k8, v4, the bytes of key 0 and
    the build G output each head must give, 6 s0 / (s0 + s1), in float64."""
    g = torch.Generator().manual_seed(seed)
    pool = torch.tensor(list(range(0x01, 0x7F)) + list(range(0x81, 0xFE)), dtype=torch.uint8)
    byte = pool[torch.randperm(pool.numel(), generator=g)[:d]]      # d distinct, nonzero, not -448
    q = torch.zeros(1, d, 1, d, dtype=torch.bfloat16)
    q[0, torch.arange(d), 0, torch.arange(d)] = 1.0
    k8 = torch.empty(1, d, 2, d, dtype=torch.uint8)
    k8[:, :, 0] = byte
    k8[:, :, 1] = 0x7E
    v = torch.zeros(1, d, 2, d)
    v[:, :, 0] = 6.0
    s0 = k8v4.unpack_fp8(byte).double() / d ** 0.5
    s1 = 448.0 / d ** 0.5
    want = (6.0 * s0 / (s0 + s1))[:, None].expand(d, d)
    return q, k8, kv4.pack(v), byte, want


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
@pytest.mark.parametrize("d", [64, 128])
def test_score_e_reads_key_element_e(monkeypatch, unpack, d):
    """Extra test 3. One call, one head per query row: row e is one hot at element e, so
    its score on key 0 is key[e] / sqrt(d). Every element of key 0 holds a distinct byte,
    so a lane or byte position slip changes the score. Build G makes the output linear in
    the score: 6 s0 / (s0 + s1), with key 1 fixed at 448 to keep the sum far from zero."""
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    q, k8, v4, byte, want = _score_probe(d)
    out = fused_attention_k8v4(q.cuda(), k8.cuda(), v4.cuda(), stub=True).float()[0, :, 0].cpu()
    bad = ~torch.isclose(out.double(), want, rtol=1e-2, atol=0)
    if bad.any():
        e = int(bad.nonzero()[0, 0])
        pytest.fail(f"head e={e}, key byte 0x{int(byte[e]):02X}: kernel {out[e, 0].item()}, "
                    f"want {want[e, 0].item()}")


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
def test_edge_keys_on_the_kernel(monkeypatch, unpack):
    """Extra test 2: zero, negative zero, subnormal and saturated keys."""
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    d, Skv = 128, 64
    q, k, v = _inputs(Skv, d, seed=2, B=1, H=2)
    q = q * 0.05                       # keeps the softmax from collapsing onto one key
    k[:, :, 3] = 0.0                   # an all zero key: 0x00
    k[:, :, 5] = -1e-6                 # negative values that round to zero: 0x80
    k[:, :, 7] = 2.0**-9               # the smallest subnormal: 0x01
    k[:, :, 9, ::2] = 1000.0           # saturates to 448: 0x7E
    k[:, :, 9, 1::2] = -1000.0         # and to -448: 0xFE
    k8, v4 = _packed(k, v)
    assert (k8[:, :, 5] == 0x80).all() and (k8[:, :, 9, ::2] == 0x7E).all()
    out = fused_attention_k8v4(q, k8, v4)
    ref = attention_reference_k8v4(q, k8, v4)
    assert torch.isfinite(out.float()).all()
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=2e-2)


@needs_kernel
@pytest.mark.parametrize("unpack", UNPACKS)
def test_error_against_the_unquantised_reference_is_reported_not_gated(monkeypatch, unpack):
    """The format's cost on random data, for the write up. Random data says
    nothing about a model; this only guards against a gross kernel error."""
    monkeypatch.setenv("DECODE_K8_UNPACK", unpack)
    q, k, v = _inputs(2048, 128, seed=3, B=2, H=4)
    out = fused_attention_k8v4(q, *_packed(k, v)).float()
    exact = attention_reference(q, k.bfloat16(), v.bfloat16()).float()
    rel = ((out - exact).norm() / exact.norm()).item()
    print(f"\nk8v4 (unpack {unpack}) vs BF16 attention output, relative L2 error on random data: {rel:.3f}")
    assert rel < 0.5
