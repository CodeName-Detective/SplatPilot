#!/usr/bin/env bash
# Install the CUDA-dependent packages of SplatPilot into the ACTIVE Python 3.11 environment, pinned to the versions
# SplatPilot was validated with (PyTorch 2.4.1 + CUDA 12.4, NVIDIA A40).  Requirements: CUDA toolkit 12.4 (nvcc), a C++
# compiler supported by that toolkit (GCC 11 was used), git, and an NVIDIA GPU.  Run from the repository root:
#
#   export CUDA_HOME=/usr/local/cuda-12.4            # your CUDA 12.4 toolkit
#   export TORCH_CUDA_ARCH_LIST="8.6"                # compute capability of your GPU (A40/RTX 30xx = 8.6)
#   export CC=gcc-11 CXX=g++-11                      # a host compiler supported by CUDA 12.4
#   bash scripts/install_cuda_dependencies.sh
#
# Optional: SPLATPILOT_SRC_DIR (default ./.deps) is where the HUGSIM repository is cloned to build simple-knn.
set -euo pipefail

python - <<'PY'
import sys
if sys.version_info[:2] != (3, 11):
    sys.exit(f"SplatPilot is validated with Python 3.11, found {sys.version.split()[0]}")
PY
: "${CUDA_HOME:?set CUDA_HOME to your CUDA 12.4 toolkit}"
export PATH="$CUDA_HOME/bin:$PATH"
command -v nvcc >/dev/null || { echo "nvcc not found under CUDA_HOME=$CUDA_HOME" >&2; exit 1; }
: "${TORCH_CUDA_ARCH_LIST:?set TORCH_CUDA_ARCH_LIST, e.g. 8.6 for an A40}"
export TCNN_CUDA_ARCHITECTURES="${TCNN_CUDA_ARCHITECTURES:-${TORCH_CUDA_ARCH_LIST//./}}"
SRC="${SPLATPILOT_SRC_DIR:-$PWD/.deps}"

# 1. PyTorch built for CUDA 12.4
python -m pip install "torch==2.4.1" "torchvision==0.19.1" --index-url https://download.pytorch.org/whl/cu124
# tiny-cuda-nn's setup.py imports pkg_resources, which recent setuptools no longer provides
python -m pip install "setuptools>=68,<80" wheel ninja "numpy>=1.26,<2"

# 2. HUGSIM's gsplat fork (adds the semantic / depth / flow render modes used by the HUGSIM+EMD renderer), Apache-2.0
python -m pip install --no-build-isolation \
  "gsplat @ git+https://github.com/hyzhou404/HUGSIM_splat.git@88f2a40c4e2f6bafde2beeaba6c43bbb0ccb1f5f"

# 3. tiny-cuda-nn PyTorch bindings (BSD-3-Clause)
python -m pip install --no-build-isolation \
  "tinycudann @ git+https://github.com/NVlabs/tiny-cuda-nn.git@48d6989c95def307a40baf176b2d6015dada19f9#subdirectory=bindings/torch"

# 4. simple-knn (Inria Gaussian-Splatting License, non-commercial; needed for training only), from HUGSIM's vendored copy
mkdir -p "$SRC"
if [ ! -d "$SRC/HUGSIM/.git" ]; then
  git clone --filter=blob:none https://github.com/hyzhou404/HUGSIM.git "$SRC/HUGSIM"
fi
python -m pip install --no-build-isolation "$SRC/HUGSIM/submodules/simple-knn"

python - <<'PY'
import torch, gsplat, tinycudann  # noqa: F401
from simple_knn._C import distCUDA2  # noqa: F401
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), gsplat {gsplat.__version__}: CUDA dependencies OK")
PY
