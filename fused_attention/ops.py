import torch

from .kv4 import kernel_scale_table, record_bytes

try:
    from . import _C
    _HAS_EXT = True

except ImportError:
    _C = None
    _HAS_EXT = False

def fused_attention(q, k, v):
    """
    q: (B, H, S_q, d), k/v: (B, H, S_kv, d), BF16 on CUDA. Returns (B, H, S_q, d) BF16.
    """
    if not _HAS_EXT:
        raise RuntimeError("CUDA extension not built.")
    return _C.fused_attention(q, k, v)


_SCALE_TABLES = {}


def _scale_table(device):
    if device not in _SCALE_TABLES:
        _SCALE_TABLES[device] = kernel_scale_table(device)
    return _SCALE_TABLES[device]


def fused_attention_kv4(q, k_rec, v_rec, stub=False):
    """
    Decode attention over a 4 bit KV cache (see fused_attention/kv4.py for the record).

    q: (B, H, 1, d) BF16; k_rec/v_rec: (B, H, S_kv, d/2 + d/16) uint8, all on CUDA.
    Returns (B, H, 1, d) BF16. stub=True runs the build with the softmax removed
    (build D in docs/kv4-decode.md); its output is not attention.
    """
    if not _HAS_EXT:
        raise RuntimeError("CUDA extension not built.")
    d = q.shape[-1]
    assert q.shape[2] == 1, "kv4 covers the decode path only (S_q == 1)"
    assert k_rec.dtype == torch.uint8 and v_rec.dtype == torch.uint8
    assert k_rec.shape[-1] == record_bytes(d) and v_rec.shape == k_rec.shape
    return _C.fused_attention_kv4(
        q, k_rec.contiguous(), v_rec.contiguous(), _scale_table(q.device), stub
    )


def fused_attention_decode_stub(q, k, v):
    """BF16 decode with the softmax removed (build B in docs/kv4-decode.md):
    the cost of streaming K and V alone. Its output is not attention."""
    if not _HAS_EXT:
        raise RuntimeError("CUDA extension not built.")
    return _C.fused_attention_decode_stub(q, k, v)
