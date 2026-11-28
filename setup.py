import os

from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fused_attention",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            name="fused_attention._C",
            sources=["csrc/bindings.cpp", "csrc/attention.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                # FA_LINEINFO=1 adds line tables so ncu source counters map to
                # lines of the .cuh files. It does not change generated code.
                "nvcc": ["-O3", "-gencode", "arch=compute_80,code=sm_80"]
                + (["-lineinfo"] if os.environ.get("FA_LINEINFO") == "1" else []),
            },
            
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
