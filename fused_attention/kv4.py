"""Pack and unpack a 4 bit KV record. The reference the kv4 decode kernel is tested against.

Record for one key (or value) vector of d elements, d a multiple of 32:

    [0, d/2)            d E2M1 codes, two per byte, even element in the low nibble
    [d/2, d/2 + d/16)   one E4M3 scale byte per block of 16 consecutive elements

d = 128 gives 64 + 8 = 72 bytes against 256 bytes of BF16: 4.5 bits per value.

A code is sign (bit 3) and magnitude index (bits 0 to 2) into
{0, 0.5, 1, 1.5, 2, 3, 4, 6}; the element is that value times its block scale.
The scale is the E4M3 value nearest max(amax / 6, 2^-9).

Runs on CPU or CUDA. It uses a 256 entry table for E4M3 and never casts tensors
to an FP8 dtype, so it does not depend on FP8 support on the device.
"""

import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
BLOCK = 16
MIN_SCALE = 2.0**-9


def record_bytes(d: int) -> int:
    assert d % 32 == 0, "d must be a multiple of 32"
    return d // 2 + d // BLOCK


def e4m3_table(device="cpu") -> torch.Tensor:
    """float32[256]: the value each E4M3 byte decodes to (0x7F and 0xFF are NaN)."""
    table = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    return table.to(device)


def kernel_scale_table(device) -> torch.Tensor:
    """float32[256] the kernel indexes by scale byte: half the E4M3 value, because
    the kernel decodes a code to twice its magnitude."""
    return (e4m3_table() * 0.5).to(device).contiguous()


def _scale_bytes(target: torch.Tensor) -> torch.Tensor:
    """Byte of the positive E4M3 value nearest `target` (lower value on a tie)."""
    positive = e4m3_table(target.device)[1:127]  # bytes 1..126, ascending, 2^-9 .. 448
    hi = torch.searchsorted(positive, target.contiguous()).clamp(1, positive.numel() - 1)
    lo = hi - 1
    pick_hi = (positive[hi] - target) < (target - positive[lo])
    return (torch.where(pick_hi, hi, lo) + 1).to(torch.uint8)


def _codes(v: torch.Tensor) -> torch.Tensor:
    """Round to nearest E2M1 magnitude, ties to even; |v| > 6 saturates."""
    a = v.abs()
    code = (
        (a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
        + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int()
    )
    return torch.where(v < 0, code | 8, code)


def _pack(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    blocks = x.float().unflatten(-1, (d // BLOCK, BLOCK))
    target = (blocks.abs().amax(-1) / 6.0).clamp(MIN_SCALE, 448.0)
    scale_byte = _scale_bytes(target)
    scale = e4m3_table(x.device)[scale_byte.long()]
    code = _codes(blocks / scale[..., None]).flatten(-2).unflatten(-1, (d // 2, 2))
    nibbles = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    return torch.cat([nibbles, scale_byte], dim=-1)


def pack(x: torch.Tensor) -> torch.Tensor:
    """[..., d] float or BF16 -> [..., record_bytes(d)] uint8. Packs one leading
    slice at a time so a long cache does not need several float copies at once."""
    if x.dim() < 2 or x.shape[0] == 1:
        return _pack(x)
    return torch.stack([_pack(row) for row in x])


def unpack(rec: torch.Tensor, d: int) -> torch.Tensor:
    """[..., record_bytes(d)] uint8 -> [..., d] float32: exactly what the kernel computes."""
    nib, scale_byte = rec[..., : d // 2], rec[..., d // 2 :]
    code = torch.stack((nib & 15, nib >> 4), dim=-1).flatten(-2)
    mag = torch.tensor(E2M1, device=rec.device)[(code & 7).long()]
    val = torch.where((code & 8) != 0, -mag, mag)
    scale = e4m3_table(rec.device)[scale_byte.long()]
    return (val.unflatten(-1, (d // BLOCK, BLOCK)) * scale[..., None]).flatten(-2)


def attention_reference_kv4(q, k_rec, v_rec):
    """Two pass attention over packed K and V. q: (B, H, 1, d) BF16;
    k_rec, v_rec: (B, H, S_kv, record_bytes(d)) uint8. Returns (B, H, 1, d) BF16."""
    d = q.shape[-1]
    kf, vf, qf = unpack(k_rec, d), unpack(v_rec, d), q.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) / d**0.5
    return torch.matmul(torch.softmax(scores, dim=-1), vf).to(q.dtype)
