"""FP8 keys with 4 bit values: the record and the reference the k8v4 decode kernel is tested against.

Per key vector of d elements (d = 64 or 128):

    key     d bytes, one unscaled E4M3 byte per element, element e at byte e
    value   the kv4 record (fused_attention/kv4.py), d/2 + d/16 bytes, unchanged

d = 128 gives 128 + 72 = 200 bytes per key, against 512 for BF16 and 144 for kv4.

The key rounding is the fp8 arm of quality/kv_quality.py at bf105ad (_fp8_round), the one
the accuracy runs used: nearest E4M3 value, ties to the smaller magnitude, |x| above 448
saturates, and the bytes 0x7F and 0xFF (NaN) are never written. Sign follows x < 0, so an
input of -0.0 packs to 0x00 and a negative value that rounds to zero packs to 0x80.

torch's own FP8 cast rounds ties to even, so it differs on ties: 1.1875 casts to 0x3A and
packs here to 0x39. This module never casts to an FP8 dtype; it uses the E4M3 table.
"""

import torch

from . import kv4

E4M3_MAX = 448.0


def key_bytes(d: int) -> int:
    assert d % 32 == 0, "d must be a multiple of 32"
    return d


def value_bytes(d: int) -> int:
    return kv4.record_bytes(d)


def record_bytes_k8v4(d: int) -> int:
    """Stored bytes per key: d key bytes plus the kv4 value record."""
    return key_bytes(d) + value_bytes(d)


def _pack_fp8(x: torch.Tensor) -> torch.Tensor:
    table = kv4.e4m3_table(x.device)[0:127]              # bytes 0..126: +0 .. 448, ascending
    a = x.float().abs().clamp(max=E4M3_MAX).contiguous()
    hi = torch.searchsorted(table, a).clamp(1, table.numel() - 1)
    lo = hi - 1
    pick_hi = (table[hi] - a) < (a - table[lo])          # strict: a tie keeps the smaller
    byte = torch.where(pick_hi, hi, lo)
    return torch.where(x < 0, byte | 0x80, byte).to(torch.uint8)


def pack_fp8(x: torch.Tensor) -> torch.Tensor:
    """[..., d] float or BF16 -> [..., d] uint8 E4M3 bytes. Packs one leading slice at a
    time, as kv4.pack does, so a long cache needs no full size int64 index tensor."""
    if x.dim() < 2 or x.shape[0] == 1:
        return _pack_fp8(x)
    return torch.stack([_pack_fp8(row) for row in x])


def unpack_fp8(rec: torch.Tensor) -> torch.Tensor:
    """[..., d] uint8 -> [..., d] float32: the E4M3 value of each byte."""
    return kv4.e4m3_table(rec.device)[rec.long()]


def attention_reference_k8v4(q, k_fp8, v_rec):
    """Two pass attention over FP8 keys and kv4 values. q: (B, H, 1, d) BF16;
    k_fp8: (B, H, S_kv, d) uint8; v_rec: (B, H, S_kv, d/2 + d/16) uint8.
    Returns (B, H, 1, d) BF16."""
    d = q.shape[-1]
    kf, vf, qf = unpack_fp8(k_fp8), kv4.unpack(v_rec, d), q.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / d**0.5
    return torch.matmul(torch.softmax(scores, dim=-1), vf).to(q.dtype)
