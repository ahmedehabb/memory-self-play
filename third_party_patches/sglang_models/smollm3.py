"""Inference-only SmolLM3 for SGLang 0.4.6.

SmolLM3 is a Llama-style decoder in which some layers apply no rotary position
embedding (config.no_rope_layers[i] == 0). Everything else is LlamaForCausalLM.
Install: copy this file into site-packages/sglang/srt/models/.
"""

from typing import Optional

from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models.llama import LlamaForCausalLM


class _NoRope:
    """Stands in for the rotary embedding on layers that use none."""

    def __call__(self, positions, q, k):
        return q, k


class SmolLM3ForCausalLM(LlamaForCausalLM):
    def __init__(
        self,
        config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        no_rope_layers = list(getattr(config, "no_rope_layers", None) or [])
        for idx, layer in enumerate(self.model.layers):
            if idx < len(no_rope_layers) and not no_rope_layers[idx]:
                # plain attribute, not a module: rotary_emb holds no weights
                del layer.self_attn.rotary_emb
                object.__setattr__(layer.self_attn, "rotary_emb", _NoRope())


EntryClass = [SmolLM3ForCausalLM]
