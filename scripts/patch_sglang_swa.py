#!/usr/bin/env python3
"""Idempotent patch for SGLang 0.4.6.post5 FlashInfer sliding-window attention (SWA).

In SGLang 0.4.6.post5, `flashinfer_backend.py` leaves `use_ragged=True` for SWA
prefill (whose ragged path omits `window_left`) and omits `window_left` /
`causal=True` from `wrapper_paged.begin_forward(...)` (`plan()`), causing
FlashInfer to select `use_swa_False` and corrupt Gemma-3 outputs on prompts
longer than its 1024-token sliding window.

Non-SWA models (Qwen3, Llama-3.2, SmolLM3) have `dispatch_reason != SLIDING_WINDOW`
and `window_left == -1`, so this patch is a no-op for them.
"""
import importlib.util
from pathlib import Path


def patch_file(path: Path) -> bool:
    src = path.read_text(encoding="utf-8")
    orig = src

    old_ragged = (
        "            if self.is_multimodal:\n"
        "                use_ragged = False\n"
        "                extend_no_prefix = False"
    )
    new_ragged = (
        "            if self.is_multimodal or self.dispatch_reason == WrapperDispatch.SLIDING_WINDOW:\n"
        "                use_ragged = False\n"
        "                extend_no_prefix = False"
    )
    if old_ragged in src:
        src = src.replace(old_ragged, new_ragged, 1)

    old_call = (
        "                self.qo_indptr[wrapper_id],\n"
        "                use_ragged,\n"
        "                spec_info,\n"
        "            )"
    )
    new_call = (
        "                self.qo_indptr[wrapper_id],\n"
        "                use_ragged,\n"
        "                spec_info,\n"
        "                window_left=(self.sliding_window_size if wrapper_id == 0 else -1),\n"
        "            )"
    )
    if "window_left=(self.sliding_window_size if wrapper_id == 0 else -1)" not in src and old_call in src:
        src = src.replace(old_call, new_call, 1)

    old_sig = (
        "        use_ragged: bool,\n"
        "        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],\n"
        "    ):"
    )
    new_sig = (
        "        use_ragged: bool,\n"
        "        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],\n"
        "        window_left: int = -1,\n"
        "    ):"
    )
    if "window_left: int = -1," not in src and old_sig in src:
        src = src.replace(old_sig, new_sig)

    old_begin = (
        "            self.head_dim,\n"
        "            1,\n"
        "            q_data_type=self.q_data_type,"
    )
    new_begin = (
        "            self.head_dim,\n"
        "            1,\n"
        "            causal=True,\n"
        "            window_left=window_left,\n"
        "            q_data_type=self.q_data_type,"
    )
    if "window_left=window_left," not in src and old_begin in src:
        src = src.replace(old_begin, new_begin, 1)

    if src != orig:
        path.write_text(src, encoding="utf-8")
        return True
    return False


def main() -> None:
    spec = importlib.util.find_spec("sglang.srt.layers.attention.flashinfer_backend")
    if spec is None or spec.origin is None:
        raise SystemExit("sglang.srt.layers.attention.flashinfer_backend not found")
    target = Path(spec.origin)
    changed = patch_file(target)
    print(f"{'Patched' if changed else 'Already patched'}: {target}")


if __name__ == "__main__":
    main()
