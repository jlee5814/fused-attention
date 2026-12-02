import os

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# FA_K8V4=1 compiles the FP8 key, 4 bit value decode kernel (csrc/decode_k8v4.cuh) and its
# binding. Off by default, so builds A to D compile exactly as before.
K8V4 = ["-DFA_K8V4_IMPLEMENTED"] if os.environ.get("FA_K8V4") == "1" else []

setup(
    name="fused_attention",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="fused_attention._C",
            sources=["csrc/bindings.cpp", "csrc/attention.cu"],
            extra_compile_args={
                "cxx": ["-O3"] + K8V4,
                # FA_LINEINFO=1 adds line tables so ncu source counters map to
                # lines of the .cuh files. It does not change generated code.
                "nvcc": ["-O3", "-gencode", "arch=compute_80,code=sm_80"]
                + (["-lineinfo"] if os.environ.get("FA_LINEINFO") == "1" else [])
                + K8V4,
            },
            
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
