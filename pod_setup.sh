# Set up a fresh RunPod A100 pod for this repo. Run from the repo root with
#     source pod_setup.sh
# (source, not bash, so the CUDA paths stay set in your shell).
#
# The PyTorch 2.8 template ships nvcc 13.2 but a torch built for CUDA 12.9, and torch
# refuses to build extensions across that gap. This installs nvcc 12.9 beside it.

# The template sets these for its own shells; an SSH login does not inherit them,
# and without the first pip refuses to install into the system Python (PEP 668).
export PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore

if [ ! -x /usr/local/cuda-12.9/bin/nvcc ]; then
  apt-get update -qq && apt-get install -y -qq cuda-nvcc-12-9 cuda-libraries-dev-12-9 > /dev/null
fi
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=/usr/local/cuda-12.9/bin:$PATH
pip install -q pytest ninja

nvcc --version | tail -1
FA_LINEINFO=1 pip install -e . --no-build-isolation 2>&1 | tail -1
pytest tests/ -q 2>&1 | tail -1
