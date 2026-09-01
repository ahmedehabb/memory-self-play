#!/usr/bin/env bash
# Create the pinned SSP runtime in the workspace and install the verified veRL
# revision. Re-running is safe: existing environments and matching clones are
# reused, while a wrong/dirty veRL checkout is rejected rather than overwritten.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/ssp_runtime.sh"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SSP_CACHE_ROOT/pip}

CONDA_EXE=${CONDA_EXE:-$(command -v conda || true)}
if [[ -z "$CONDA_EXE" ]]; then
    echo "FATAL: conda is not available; set CONDA_EXE to its executable." >&2
    exit 2
fi

# Alibaba-Quark/SSP's verified commit.  Later veRL commits changed the SGLang
# weight-sync API and require SGLang >=0.4.9/Torch 2.7; that is a different
# runtime stack from SSP's SGLang 0.4.6.post5/Torch 2.6 image.  The local
# actor override therefore uses this revision's DP_COMPUTE_PROTO dispatch.
VERL_COMMIT=a970718ea525b161e1c5c4285e5f8e7ea7663813
# The upstream README's flash-attn==2.5.8 was source-built in Alibaba's
# internal image.  This cluster has no nvcc in the runtime allocation, so use
# the official binary wheel whose build tags exactly match our Python 3.10,
# CUDA-12 Torch 2.6, and Torch's cxx11abi=FALSE setting.  Installing the
# untagged PyPI wheel can appear successful but then fail at import time with
# an undefined c10::Error symbol.  The similarly tagged 2.8.3.post1 asset was
# also inspected and found to require the ABI-TRUE c10::Error symbol despite
# its filename; 2.7.4.post1 is the newest wheel verified against this stack.
FLASH_ATTN_VERSION=2.7.4.post1
FLASH_ATTN_WHEEL_URL=${FLASH_ATTN_WHEEL_URL:-https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl}
FLASHINFER_VERSION=0.2.5
FLASHINFER_WHEEL_URL=${FLASHINFER_WHEEL_URL:-https://github.com/flashinfer-ai/flashinfer/releases/download/v0.2.5/flashinfer_python-0.2.5+cu124torch2.6-cp38-abi3-linux_x86_64.whl}
mkdir -p "$SSP_WORKSPACE_ROOT" "$SSP_CACHE_ROOT" "$SSP_HF_HOME"

if [[ ! -x "$SSP_CONDA_ENV/bin/python" ]]; then
    "$CONDA_EXE" create --prefix "$SSP_CONDA_ENV" python=3.10 pip -y
fi

if [[ ! -d "$SSP_VERL_ROOT/.git" ]]; then
    git clone https://github.com/volcengine/verl.git "$SSP_VERL_ROOT"
fi
if [[ -n "$(git -C "$SSP_VERL_ROOT" status --short)" ]]; then
    echo "FATAL: veRL checkout is dirty: $SSP_VERL_ROOT" >&2
    exit 2
fi
if ! git -C "$SSP_VERL_ROOT" cat-file -e "${VERL_COMMIT}^{commit}" 2>/dev/null; then
    git -C "$SSP_VERL_ROOT" fetch origin "$VERL_COMMIT"
fi
git -C "$SSP_VERL_ROOT" checkout --detach "$VERL_COMMIT"

PY="$SSP_CONDA_ENV/bin/python"
"$PY" -m pip install --upgrade pip

# Alibaba-Quark/SSP exported these versions from the image used for its
# experiments. vLLM supplies the inference runtime; the second command restores
# the upstream SSP pins where its broad constraints differ.
"$PY" -m pip install \
    numpy==1.26.4 torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    vllm==0.8.5
"$PY" -m pip install \
    ray==2.43.0 transformers==4.55.0 PyYAML==6.0.1 \
    fastapi==0.115.7 uvicorn==0.34.0 openai==1.60.1 \
    tensorboardX==2.6.2.2 qwen_vl_utils==0.0.11 einops==0.8.0 \
    sglang==0.4.6.post5 sgl_kernel==0.1.5 \
    cuda-python==12.4.0 cuda-bindings==12.9.0 \
    torch_memory_saver==0.0.6 torchao==0.11.0 \
    pyarrow==20.0.0 optree==0.16.0 torchdata==0.11.0 \
    math_verify==0.8.0 flashinfer-python==0.2.5 \
    pandas==2.2.1 sentence-transformers==3.4.1 rank-bm25==0.2.2 \
    pytest==8.1.1 \
    accelerate==1.3.0 codetiming==1.4.0 datasets==3.2.0 \
    hydra-core==1.3.2 peft==0.15.0 pybind11==2.12.0 \
    pylatexenc==2.10 tensorboard==2.9.0 tensordict==0.6.2 \
    wandb==0.19.8 prometheus-fastapi-instrumentator==7.0.2

# Do not trust distribution metadata alone here: the previously installed
# wheel reported 2.8.3.post1 but its extension had the wrong C++ ABI.  A real
# extension import is the idempotency gate.
if ! "$PY" -c "
from importlib.metadata import version
assert version('flash-attn').split('+', 1)[0] == '${FLASH_ATTN_VERSION}'
import torch
assert torch._C._GLIBCXX_USE_CXX11_ABI is False
import flash_attn
from flash_attn.bert_padding import unpad_input
"; then
    "$PY" -m pip install --force-reinstall --no-deps "$FLASH_ATTN_WHEEL_URL"
fi

# The generic FlashInfer wheel contains sources only and falls back to nvcc JIT
# on first sampling.  SSP's SGLang path selects FlashInfer sampling by default,
# so require the official cu124/Torch-2.6 wheel with embedded kernels instead
# of relying on a pre-existing ~/.cache artifact.
if ! "$PY" -c "
from importlib.metadata import version
assert version('flashinfer-python').split('+', 1)[0] == '${FLASHINFER_VERSION}'
from flashinfer.jit import has_prebuilt_ops
assert has_prebuilt_ops
"; then
    "$PY" -m pip install --force-reinstall --no-deps "$FLASHINFER_WHEEL_URL"
fi

# Upstream deliberately uses PYTHONPATH for this verified veRL checkout; do
# not install it editable and let its metadata perturb the image pins.

"$PY" -m pip check
"$PY" "$SCRIPT_DIR/verify_ssp_env.py"
