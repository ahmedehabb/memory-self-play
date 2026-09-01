#!/usr/bin/env python3
"""Fail-fast package/version check for the SSP training environment."""

import sys
import importlib
from importlib.metadata import PackageNotFoundError, version


EXPECTED = {
    "torch": "2.6.0",
    "torchvision": "0.21.0",
    "flash-attn": "2.7.4.post1",
    "flashinfer-python": "0.2.5",
    "torchao": "0.11.0",
    "torch-memory-saver": "0.0.6",
    "ray": "2.43.0",
    "transformers": "4.55.0",
    "sglang": "0.4.6.post5",
    "sgl-kernel": "0.1.5",
    "vllm": "0.8.5",
    "math-verify": "0.8.0",
    "openai": "1.60.1",
    "fastapi": "0.115.7",
    "uvicorn": "0.34.0",
}
REQUIRED = (
    "pyarrow",
    "sentence-transformers",
    "rank-bm25",
    "pytest",
)


def main() -> None:
    if sys.version_info[:2] != (3, 10):
        raise SystemExit(f"expected Python 3.10, found {sys.version.split()[0]}")
    found = {}
    for package in (*EXPECTED, *REQUIRED):
        try:
            found[package] = version(package)
        except PackageNotFoundError as exc:
            raise SystemExit(f"missing required package: {package}") from exc
    for package, expected in EXPECTED.items():
        # CUDA wheel filenames may carry a local build suffix (``+cu12...``),
        # while the package version itself is the pinned public component.
        if found[package].split("+", 1)[0] != expected:
            raise SystemExit(
                f"{package} version mismatch: expected {expected}, found {found[package]}"
            )
    for module in (
        "torch",
        "torchao",
        "transformers",
        "ray",
        "verl",
        "flashinfer",
        "flash_attn",
        "flash_attn.bert_padding",
    ):
        importlib.import_module(module)
    from flashinfer.jit import has_prebuilt_ops
    if not has_prebuilt_ops:
        raise SystemExit(
            "FlashInfer prebuilt kernels are missing; its nvcc JIT fallback is "
            "not usable in the SSP runtime allocation"
        )
    import torch
    if torch._C._GLIBCXX_USE_CXX11_ABI is not False:
        raise SystemExit(
            "expected Torch cxx11abi=FALSE for the pinned FlashAttention wheel"
        )
    from verl.single_controller.base.decorator import Dispatch
    if not hasattr(Dispatch, "DP_COMPUTE_PROTO"):
        raise SystemExit("veRL DP_COMPUTE_PROTO dispatch is unavailable")
    print(f"SSP environment OK: Python {sys.version.split()[0]}")
    for package in (*EXPECTED, *REQUIRED):
        print(f"{package}=={found[package]}")


if __name__ == "__main__":
    main()
