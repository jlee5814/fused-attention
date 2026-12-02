"""SGLang's own KV cache rounding, called on bare key or value tensors.

quality/sglang_ref/kvfp4_tensor.py is a byte for byte copy of
python/sglang/srt/layers/quantization/kvfp4_tensor.py at SGLang 063b1e1
(sha256 below). It imports only torch and sglang.srt.runtime_context.get_platform.
When SGLang is not installed, a stub module supplies get_platform from the
device's compute capability, and the copied file is loaded unchanged.

    sg_nvfp4_round   NVFP4KVQuantizeUtil.quantize then dequantize, global scale 1.0
                     (what SGLang uses when the checkpoint has no k_scale or v_scale)
    sg_mx_round      FP4MXBlock16KVQuantizeUtil.batched_quantize then batched_dequantize
    nvfp4_port_round a PyTorch port of the quantize kernel SGLang's NVFP4 path calls,
                     then SGLang's own NVFP4KVQuantizeUtil.dequantize (its SM90 PyTorch path)

Why the port: on SM90, NVFP4KVQuantizeUtil.quantize calls FlashInfer fp4_quantize,
and FlashInfer 0.7.6 (and 0.7.5.post1, the version SGLang 063b1e1 pins) raises
"fp4_quantize requires SM100 or newer; got SM90". The port follows FlashInfer
0.7.6 csrc/fp4_kv_quantization.cu, quantize_fp16_to_e2m1_with_scaling, the
nvfp4_kv_quantize kernel SGLang calls on SM100 and SM120:

    sf    = e4m3_rn_satfinite(rcp(global_scale) * (amax16 * rcp(6)))
    scale = sf != 0 ? rcp(sf * global_scale) : 0
    code  = e2m1_rn_satfinite(x * scale)

rcp.approx.ftz is replaced by an exact reciprocal (within 1 ulp; the kernel's
result is not bit checked here because no SM100 GPU was available).

Both take [B, H, S, d] as attention receives K and V and return the same shape
and dtype. SGLang calls them on [tokens, heads, d]; blocks of 16 lie along d in
both layouts, so the rounding of each vector is the same.
"""

import hashlib
import importlib.util
import pathlib
import sys
import types

import torch

REF = pathlib.Path(__file__).parent / "sglang_ref" / "kvfp4_tensor.py"
SGLANG_SHA = "063b1e1688358d467db17f20170ba4f0dd9c299b"
REF_SHA256 = "e98b485f3fe92340599f60059d77b0d2bd7b42545a6851b15ec4333aca49c108"


class _Platform:
    def __init__(self):
        cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
        self.device_sm = cap[0] * 10 + cap[1]
        self.is_sm90 = cap == (9, 0)
        self.is_sm100 = cap[0] == 10
        self.is_sm120 = cap[0] == 12


def _install_stub():
    try:
        import sglang.srt.runtime_context  # noqa: F401  real SGLang wins if present
        return "sglang"
    except ImportError:
        pass
    platform = _Platform()
    names = ("sglang", "sglang.srt", "sglang.srt.runtime_context")
    for name in names:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["sglang.srt.runtime_context"].get_platform = lambda: platform
    return "stub"


def _load():
    digest = hashlib.sha256(REF.read_bytes()).hexdigest()
    assert digest == REF_SHA256, f"{REF} changed: {digest}"
    source = _install_stub()
    spec = importlib.util.spec_from_file_location("sglang_kvfp4_tensor_ref", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, source


_REF, PLATFORM_SOURCE = _load()
NVFP4 = _REF.NVFP4KVQuantizeUtil
MX16 = _REF.FP4MXBlock16KVQuantizeUtil
_SCALE = {}


def _flat(x):
    b, h, s, d = x.shape
    return x.reshape(b * h, s, d).contiguous()


def _global_scale(device):
    if device not in _SCALE:
        _SCALE[device] = torch.ones(1, dtype=torch.float32, device=device)
    return _SCALE[device]


def sg_nvfp4_round(x):
    fp4, block_scales, g = NVFP4.quantize(_flat(x), _global_scale(x.device))
    y = NVFP4.dequantize(fp4, block_scales, g, dtype=x.dtype)
    return y.reshape(x.shape)


def _e2m1_code(v):
    """Nearest E2M1 code, ties to even, |v| > 6 saturates (cvt.rn.satfinite.e2m1x2.f32)."""
    a = v.abs()
    code = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
            + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int())
    return torch.where(v < 0, code | 8, code).to(torch.uint8)


def nvfp4_port_quantize(t, global_scale=1.0):
    """[B, M, N] -> (uint8 [B, M, N/2], float8_e4m3fn [B, M, N/16]), the layout
    NVFP4KVQuantizeUtil.quantize returns."""
    b, m, n = t.shape
    x = t.float().reshape(b, m, n // 16, 16)
    amax = x.abs().amax(-1)
    rcp6 = torch.tensor(1.0 / 6.0, dtype=torch.float32).item()
    sf = ((1.0 / global_scale) * (amax * rcp6)).clamp(max=448.0)  # satfinite
    sf8 = sf.to(torch.float8_e4m3fn)                                # round to nearest even
    sf = sf8.float()
    scale = torch.where(sf != 0, 1.0 / (sf * global_scale), torch.zeros_like(sf))
    code = _e2m1_code(x * scale[..., None]).reshape(b, m, n)
    packed = (code[..., 1::2] << 4) | code[..., 0::2]
    return packed, sf8


def nvfp4_port_round(x):
    fp4, block_scales = nvfp4_port_quantize(_flat(x))
    # SGLang's SM90 dequantize (kvfp4_tensor.py:278-280) views values as [B, M*N/16, 16]
    # but multiplies by block_scales.unsqueeze(-1); with the documented [B, M, N/16]
    # scales that only broadcasts when M == 1. Flattening the scales to [B, M*N/16]
    # gives the same scale for every block, in the order the view expects.
    b = block_scales.shape[0]
    y = NVFP4.dequantize(fp4, block_scales.reshape(b, -1), _global_scale(x.device), dtype=x.dtype)
    return y.reshape(x.shape)


def sg_mx_round(x):
    fp4, scales = MX16.batched_quantize(_flat(x))
    y = MX16.batched_dequantize(fp4, scales, dtype=x.dtype)
    return y.reshape(x.shape)
