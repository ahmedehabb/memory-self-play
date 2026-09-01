#!/usr/bin/env bash
# Shared runtime discovery for SSP launchers. This file is sourced, not run.

if [[ -z "${SSP_REPO_ROOT:-}" ]]; then
    _ssp_runtime_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
    SSP_REPO_ROOT=$(cd "${_ssp_runtime_dir}/.." && pwd -P)
    unset _ssp_runtime_dir
fi

SSP_WORKSPACE_ROOT=${SSP_WORKSPACE_ROOT:-$(cd "${SSP_REPO_ROOT}/.." && pwd -P)}
SSP_CONDA_ENV=${SSP_CONDA_ENV:-${SSP_WORKSPACE_ROOT}/conda_env/ssp_upstream}
SSP_VERL_ROOT=${SSP_VERL_ROOT:-${SSP_WORKSPACE_ROOT}/verl}
SSP_HF_HOME=${SSP_HF_HOME:-${SSP_WORKSPACE_ROOT}/hf_home}
SSP_CACHE_ROOT=${SSP_CACHE_ROOT:-${SSP_WORKSPACE_ROOT}/cache}
SSP_MODEL_ROOT=${SSP_MODEL_ROOT:-${SSP_WORKSPACE_ROOT}/models}

export SSP_REPO_ROOT SSP_WORKSPACE_ROOT SSP_CONDA_ENV SSP_VERL_ROOT
export SSP_HF_HOME SSP_CACHE_ROOT SSP_MODEL_ROOT
# Conda on this cluster otherwise inherits ~/.local/lib/python3.10 packages.
# That makes dependency resolution non-reproducible and can let pip mutate the
# account-wide user site while building this project-local environment.
export PYTHONNOUSERSITE=1
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SSP_CACHE_ROOT/pip}
# FlashInfer 0.2.5 ignores XDG_CACHE_HOME and otherwise writes JIT logs below
# ~/.cache at import time.  Keep every Ray worker on the shared, writable SSP
# cache root instead of depending on the login-node home mount.
export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-$SSP_CACHE_ROOT/flashinfer}
# Console entry points such as pytest use their own bin directory as sys.path[0]
# and do not reliably add a checkout reached through the old-cluster symlink.
# Make both source trees explicit for every launcher and diagnostic command.
export PYTHONPATH="$SSP_REPO_ROOT:$SSP_VERL_ROOT${PYTHONPATH:+:$PYTHONPATH}"

ssp_activate() {
    if [[ ! -x "${SSP_CONDA_ENV}/bin/python" ]]; then
        echo "FATAL: SSP Conda environment is missing: ${SSP_CONDA_ENV}" >&2
        echo "Run ${SSP_REPO_ROOT}/scripts/setup_ssp_env.sh first." >&2
        return 2
    fi

    local conda_exe=${CONDA_EXE:-}
    if [[ -z "$conda_exe" ]]; then
        conda_exe=$(command -v conda || true)
    fi
    if [[ -z "$conda_exe" ]]; then
        echo "FATAL: conda is not available; set CONDA_EXE to its executable." >&2
        return 2
    fi

    local conda_root
    conda_root=$(cd "$(dirname "$conda_exe")/.." && pwd -P)
    if [[ ! -f "${conda_root}/etc/profile.d/conda.sh" ]]; then
        echo "FATAL: cannot locate conda.sh below ${conda_root}" >&2
        return 2
    fi
    # shellcheck disable=SC1091
    source "${conda_root}/etc/profile.d/conda.sh"
    conda activate "${SSP_CONDA_ENV}"
    export PYTHONNOUSERSITE=1
}
