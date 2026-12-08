"""SGLang's own KV cache rounding, called on bare key or value tensors.

quality/sglang_ref/kvfp4_tensor.py is a byte for byte copy of
python/sglang/srt/layers/quantization/kvfp4_tensor.py at SGLang 063b1e1
(sha256 below). It imports only torch and sglang.srt.runtime_context.get_platform.
When SGLang is not installed, a stub module supplies get_platform from the
device's compute capability, and the copied file is loaded unchanged.

    sg_nvfp4_round   SGLang's NVFP4 recipe at global scale 1.0 (what SGLang uses when the
                     checkpoint has no k_scale or v_scale): nvfp4_port_quantize, then
                     nvfp4_dequantize. Runs on any device; no FlashInfer, no platform check.
    sg_mx_56225_round the same two calls on quality/sglang_ref/kvfp4_tensor_pr56225.py, a byte
                     for byte copy of kvfp4_tensor.py at SGLang PR 56225 head 28124eb (git blob
                     5274ea1b; the 063b1e1 copy with the PR's hunk applied). Its batched_quantize
                     tries the ceiling scale exponent and the one below and keeps whichever has
                     the smaller round trip squared error per block; batched_dequantize is unchanged.
    sg_mx_round      FP4MXBlock16KVQuantizeUtil.batched_quantize then batched_dequantize,
                     called through SGLang's @torch.compile, so the scale exponent comes from
                     FP32 intermediates (compiled BF16 input equals eager FP32 input exactly;
                     eager BF16 rounds amax / 6 and its log2 to BF16 and picks a smaller
                     exponent for about 0.7% of blocks)
    nvfp4_port_round a PyTorch port of the quantize kernel SGLang's NVFP4 path calls,
                     then SGLang's own NVFP4KVQuantizeUtil.dequantize (its SM90 PyTorch path)
    fp4_e4m3_block16_round
                     SGLang PR 55684's --kv-cache-dtype fp4_e4m3_block16 (head c3faf96): E2M1
                     values, one E4M3 scale per 16, no global scale. Quantize is a line by line
                     transcription of the PR's Triton store kernel (fp4_quant_blocks with
                     COMPRESSED_KV, then _store_fp4_row); dequantize is the PR's own
                     dequantize_compressed_kv_fp4, executed from the vendored file.

fp4_e4m3_block16 has the same layout as our kv4 (fused_attention/kv4.py): E2M1 codes, even
element in the low nibble, one E4M3 scale byte per 16, 72 bytes per vector at d = 128.
kv4 keeps codes and scales in one record per vector; SGLang keeps them in two buffers.
Values differ from kv4 in two cases only. When amax / 6 is exactly halfway between two
E4M3 values, kv4 takes the lower and the PR rounds to even. When a negative element rounds
to zero, kv4 stores -0 (code 8) and the PR stores +0 (code 0). The PR multiplies amax by
fp32(1/6) where kv4 divides by 6; on BF16 input both give the same E4M3 scale.

The vendored files: quality/sglang_ref/fp4_compressed_kv_pr55684.py (the PR's new
python/sglang/kernels/ops/quantization/fp4_compressed_kv.py, git blob 208447b) and
quality/sglang_ref/fp4_fake_quant_pr55684.py (fp4_fake_quant.py at the PR head, git blob
9db02a5, the pure PyTorch reference the PR's tests check the kernel against). The first
imports triton, so on a Mac only its dequantize is extracted and run.

Why the port: on SM90, NVFP4KVQuantizeUtil.quantize calls FlashInfer fp4_quantize,
and FlashInfer 0.7.6 (and 0.7.5.post1, the version SGLang 063b1e1 pins) raises
"fp4_quantize requires SM100 or newer; got SM90". The port follows FlashInfer
0.7.6 csrc/fp4_kv_quantization.cu, quantize_fp16_to_e2m1_with_scaling, the
nvfp4_kv_quantize kernel SGLang calls on SM100 and SM120:

    sf    = e4m3_rn_satfinite(rcp(global_scale) * (amax16 * rcp(6)))
    scale = sf != 0 ? rcp(sf * global_scale) : 0
    code  = e2m1_rn_satfinite(x * scale)

SGLang's own copy of this arithmetic is quantize_block in
python/sglang/kernels/jit/csrc/minimax/nvfp4_store_kv_index.cuh (SGLang 354bb54a12).
rcp.approx.ftz is replaced by an exact reciprocal. SGLang measured the cost of that
substitution (nvfp4_store_kv_index.cuh, rcp_approx): the reciprocal's ~1 ulp error
crosses E2M1 ties, and an exact divide changes about 0.1% of output nibbles on
random BF16 input. Treat sg-nvfp4 as deviating from SGLang's kernel by that much.
Not bit checked against the kernel: no SM100 GPU was available.

Both take [B, H, S, d] as attention receives K and V and return the same shape
and dtype. SGLang calls them on [tokens, heads, d]; blocks of 16 lie along d in
both layouts, so the rounding of each vector is the same.
"""

import ast
import hashlib
import importlib.util
import pathlib
import sys
import types

import torch

REF = pathlib.Path(__file__).parent / "sglang_ref" / "kvfp4_tensor.py"
SGLANG_SHA = "063b1e1688358d467db17f20170ba4f0dd9c299b"
REF_SHA256 = "e98b485f3fe92340599f60059d77b0d2bd7b42545a6851b15ec4333aca49c108"
REF_56225 = pathlib.Path(__file__).parent / "sglang_ref" / "kvfp4_tensor_pr56225.py"
PR56225_HEAD = "28124eba46d6aa97fbd430c08f3cb56cc1277489"
REF_56225_SHA256 = "c38b6ae400971b14f9211ff563cda351c0bd34472b14d339c8c607ac83f63aed"
REF_55684 = pathlib.Path(__file__).parent / "sglang_ref" / "fp4_compressed_kv_pr55684.py"
FAKE_55684 = pathlib.Path(__file__).parent / "sglang_ref" / "fp4_fake_quant_pr55684.py"
PR55684_HEAD = "c3faf966ea0211568812bf50747f6ee01c2cdcde"
REF_55684_SHA256 = "19d666ac2469c90a02cc207a03ea2d1fdcc7566f41d23c3c703fd2b0ea6802f4"
FAKE_55684_SHA256 = "72770fc6635768f49d8c7dc53a053829a6a5e5acead41e555d22cbd385a4cdef"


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


def _load(path=REF, sha256=REF_SHA256, name="sglang_kvfp4_tensor_ref"):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sha256, f"{path} changed: {digest}"
    source = _install_stub()
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, source


_REF, PLATFORM_SOURCE = _load()
NVFP4 = _REF.NVFP4KVQuantizeUtil
MX16 = _REF.FP4MXBlock16KVQuantizeUtil
_REF_56225, _ = _load(REF_56225, REF_56225_SHA256, "sglang_kvfp4_tensor_pr56225")
MX16_56225 = _REF_56225.FP4MXBlock16KVQuantizeUtil
_SCALE = {}


def _flat(x):
    b, h, s, d = x.shape
    return x.reshape(b * h, s, d).contiguous()


def _global_scale(device):
    if device not in _SCALE:
        _SCALE[device] = torch.ones(1, dtype=torch.float32, device=device)
    return _SCALE[device]


def sg_nvfp4_round(x):
    fp4, block_scales = nvfp4_port_quantize(_flat(x))
    return nvfp4_dequantize(fp4, block_scales, 1.0, dtype=x.dtype).reshape(x.shape)


def _e2m1_code(v):
    """Nearest E2M1 code, ties to even, |v| > 6 saturates (cvt.rn.satfinite.e2m1x2.f32)."""
    a = v.abs()
    code = ((a > 0.25).int() + (a >= 0.75).int() + (a > 1.25).int() + (a >= 1.75).int()
            + (a > 2.5).int() + (a >= 3.5).int() + (a > 5.0).int())
    return torch.where(v < 0, code | 8, code).to(torch.uint8)


def _to_e4m3(v):
    """FP32 -> float8_e4m3fn, round to nearest even. MPS has no float8 dtype, so there
    the cast runs on the CPU and the result stays on the CPU."""
    if v.device.type == "mps":
        return v.cpu().to(torch.float8_e4m3fn)
    return v.to(torch.float8_e4m3fn)


def nvfp4_dequantize(fp4, block_scales, global_scale=1.0, dtype=torch.bfloat16):
    """The arithmetic of NVFP4KVQuantizeUtil.dequantize's PyTorch path:
    E2M1 value * block scale, then * global scale, in FP32, cast to dtype. Takes the
    [B, M, N/16] scales the quantizer returns; every product is exact in BF16."""
    b, m, n_half = fp4.shape
    n = n_half * 2
    codes = torch.empty(b, m, n, dtype=torch.uint8, device=fp4.device)
    codes[..., 0::2] = fp4 & 0x0F
    codes[..., 1::2] = (fp4 >> 4) & 0x0F
    values = torch.tensor(_REF.E2M1_VALUES, dtype=torch.float32, device=fp4.device)[codes.long()]
    scales = block_scales.float().to(fp4.device).unsqueeze(-1)
    y = values.view(b, m, n // 16, 16) * scales
    return (y.view(b, m, n) * global_scale).to(dtype)


def nvfp4_port_quantize(t, global_scale=1.0):
    """[B, M, N] -> (uint8 [B, M, N/2], float8_e4m3fn [B, M, N/16]), the layout
    NVFP4KVQuantizeUtil.quantize returns."""
    b, m, n = t.shape
    x = t.float().reshape(b, m, n // 16, 16)
    amax = x.abs().amax(-1)
    rcp6 = torch.tensor(1.0 / 6.0, dtype=torch.float32).item()
    sf = ((1.0 / global_scale) * (amax * rcp6)).clamp(max=448.0)  # satfinite
    sf8 = _to_e4m3(sf)                                              # round to nearest even
    sf = sf8.float().to(t.device)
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


def sg_mx_56225_round(x):
    fp4, scales = MX16_56225.batched_quantize(_flat(x))
    y = MX16_56225.batched_dequantize(fp4, scales, dtype=x.dtype)
    return y.reshape(x.shape)


def mx_scale_bytes(x, which="sg-mx"):
    """The uint8 scale bytes (exponent + 127) batched_quantize stores for x [B, H, S, d],
    one per block of 16: from SGLang main (sg-mx) or from PR 56225 (sg-mx-56225)."""
    util = {"sg-mx": MX16, "sg-mx-56225": MX16_56225}[which]
    return util.batched_quantize(_flat(x))[1]


def _check_sha(path, sha256):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == sha256, f"{path} changed: {digest}"


def _pr55684_dequantize():
    """dequantize_compressed_kv_fp4 from the vendored PR file, run without importing triton:
    the module level _E2M1_VALUES and the function are taken out with ast and executed
    with only torch in scope. The code that runs is the PR's own."""
    _check_sha(REF_55684, REF_55684_SHA256)
    tree = ast.parse(REF_55684.read_text())
    keep = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "_E2M1_VALUES" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "dequantize_compressed_kv_fp4")]
    assert len(keep) == 2, "vendored PR 55684 file lacks _E2M1_VALUES or dequantize_compressed_kv_fp4"
    scope = {"torch": torch}
    exec(compile(ast.Module(body=keep, type_ignores=[]), str(REF_55684), "exec"), scope)  # noqa: S102  pinned file
    return scope["dequantize_compressed_kv_fp4"]


def _load_fake_55684():
    _check_sha(FAKE_55684, FAKE_55684_SHA256)
    spec = importlib.util.spec_from_file_location("sglang_fp4_fake_quant_pr55684", FAKE_55684)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PR55684_DEQUANTIZE = _pr55684_dequantize()
FAKE_55684_MOD = _load_fake_55684()   # fake_quant_compressed_kv: the PR's PyTorch reference


def fp4_e4m3_block16_quantize(t):
    """[..., d] -> (codes uint8 [..., d/2], scale bytes uint8 [..., d/16]), the two buffers
    PR 55684's _store_fp4_row writes. Line by line from fp4_quant_blocks (COMPRESSED_KV):

        scale = min(max(amax * (1/6), 2^-9), 448) -> float8e4nv (round to nearest even)
        s     = clamp(v / scale, -6, 6)                      (tl.div_rn: IEEE division)
        q     = rint(|s| / step) * step * sign(s), step 0.5 below 2, 1 below 4, else 2
        code  = magnitude index of q, | 8 when q < 0         (so -0 is stored as code 0)
    """
    d = t.shape[-1]
    vb = t.float().unflatten(-1, (d // 16, 16))
    amax = vb.abs().amax(-1)
    scale = (amax * (1.0 / 6.0)).clamp(min=2.0**-9).clamp(max=448.0)
    scale8 = _to_e4m3(scale)
    scale = scale8.float().to(t.device)
    s = (vb / scale[..., None]).clamp(min=-6.0).clamp(max=6.0)
    mag = s.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    sgn = torch.where(s > 0, 1.0, torch.where(s < 0, -1.0, 0.0))
    q = torch.round(mag / step) * step * sgn
    a = q.abs()
    m = torch.where(a < 2.0, a * 2.0, torch.where(a < 4.0, a + 2.0, a * 0.5 + 4.0))
    code = (m.to(torch.int32) | torch.where(q < 0, 8, 0)).flatten(-2)
    packed = (code[..., 0::2] | (code[..., 1::2] << 4)).to(torch.uint8)
    return packed, scale8.view(torch.uint8).to(t.device)


def fp4_e4m3_block16_round(x):
    """Quantize, then the PR's dequantize. MPS has no float8 dtype, which the PR's
    dequantize views the scales as, so on MPS both steps run on the CPU."""
    if x.device.type == "mps":
        return fp4_e4m3_block16_round(x.cpu()).to(x.device)
    codes, scales = fp4_e4m3_block16_quantize(x)
    return PR55684_DEQUANTIZE(codes, scales, x.dtype)
