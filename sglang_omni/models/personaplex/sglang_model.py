# SPDX-License-Identifier: Apache-2.0
"""The PersonaPlex language model as an SGLang model.

The temporal transformer is SGLang's Llama with paged KV; what is Moshi's
alone lives around it: the 17 summed input embeddings, the depformer that
spells out each frame's agent codes, and the buffers through which the model
runner hands a decode step its fused input row and takes the hidden state
back.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.llama import LlamaForCausalLM, LlamaModel
from sglang.srt.runtime_context import get_schedule
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.personaplex.architecture import (
    AUDIO_CARD,
    DEPFORMER,
    NUM_AUDIO_STREAMS,
    NUM_STREAMS,
    TEMPORAL_TRANSFORMER,
    TEXT_CARD,
)
from sglang_omni.models.personaplex.components.depformer import Depformer
from sglang_omni.models.weight_loader import quantize_weight_int8
from sglang_omni.platforms import current_platform

BACKBONE_LAYER_PREFIX = "transformer.layers."


def backbone_weight(
    name: str, tensor: torch.Tensor
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield the Llama names for one temporal-transformer tensor."""
    index, _, tail = name[len(BACKBONE_LAYER_PREFIX) :].partition(".")
    base = f"model.layers.{index}."
    if tail == "self_attn.in_proj_weight":
        for proj, shard in zip(
            ("q_proj", "k_proj", "v_proj"), tensor.chunk(3, dim=0), strict=True
        ):
            yield base + f"self_attn.{proj}.weight", shard
    elif tail == "self_attn.out_proj.weight":
        yield base + "self_attn.o_proj.weight", tensor
    elif tail == "norm1.alpha":
        yield base + "input_layernorm.weight", tensor.reshape(-1)
    elif tail == "norm2.alpha":
        yield base + "post_attention_layernorm.weight", tensor.reshape(-1)
    elif tail == "gating.linear_in.weight":
        # Note (wilsonzheng0327): Gate first: the reference activates the first half.
        gate, up = tensor.chunk(2, dim=0)
        yield base + "mlp.gate_proj.weight", gate
        yield base + "mlp.up_proj.weight", up
    elif tail == "gating.linear_out.weight":
        yield base + "mlp.down_proj.weight", tensor
    else:
        raise KeyError(f"unexpected temporal transformer tensor {name!r}")


def int8_backbone_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Replace each projection weight with its INT8 rows and their scales."""
    for name, weight in weights:
        if name.endswith("_proj.weight"):
            weight, scale = quantize_weight_int8(weight)
            yield name + "_scale", scale
        else:
            pass
        yield name, weight


class PersonaPlexForCausalLM(nn.Module):
    def __init__(
        self,
        *,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.temporal = TEMPORAL_TRANSFORMER
        self.quantizes_int8 = isinstance(quant_config, W8A8Int8Config)
        self.llm = LlamaForCausalLM(
            config=config, quant_config=quant_config, prefix=add_prefix("llm", prefix)
        )
        for layer in self.llm.model.layers:
            layer.self_attn.attn.sliding_window_size = (
                self.get_attention_sliding_window_size()
            )

        dim = self.temporal.dim
        self.audio_emb = nn.ModuleList(
            nn.Embedding(AUDIO_CARD + 1, dim) for _ in range(NUM_AUDIO_STREAMS)
        )
        self.text_emb = nn.Embedding(TEXT_CARD + 1, dim)
        self.depformer = Depformer(DEPFORMER)

        max_batch = get_schedule().max_running_requests
        dtype = torch.get_default_dtype()
        device = self.text_emb.weight.device
        self.fusion_buffer = torch.zeros(max_batch, dim, dtype=dtype, device=device)
        self.hidden_out = torch.zeros(max_batch, dim, dtype=dtype, device=device)

    @property
    def model(self) -> LlamaModel:
        """Expose the temporal backbone to SGLang's prefill graph runner."""
        return self.llm.model

    def get_attention_sliding_window_size(self) -> int:
        # note (LinzeShi): The full ring masks its oldest slot; the left window
        # excludes the current key, leaving context - 1 visible keys in total.
        return self.temporal.context - 2

    def embed_rows(self, rows_NK: torch.Tensor) -> torch.Tensor:
        """Sum the 17 stream embeddings of each row, in the reference's order
        (agent codebooks, user codebooks, then text) so bf16 rounding matches."""
        assert rows_NK.shape[-1] == NUM_STREAMS, rows_NK.shape
        summed = self.audio_emb[0](rows_NK[:, 1])
        for k in range(1, NUM_AUDIO_STREAMS):
            summed = summed + self.audio_emb[k](rows_NK[:, 1 + k])
        return summed + self.text_emb(rows_NK[:, 0])

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        **_,
    ) -> LogitsProcessorOutput:
        if input_embeds is None:
            input_embeds = self.fusion_buffer[: input_ids.shape[0]]
        else:
            pass
        hidden = self.llm.model(input_ids, positions, forward_batch, input_embeds)
        if forward_batch.forward_mode.is_decode():
            self.hidden_out[: hidden.shape[0]] = hidden
        else:
            last_rows = torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
            self.hidden_out[: last_rows.shape[0]] = hidden[last_rows]
        return self.llm.logits_processor(
            input_ids, hidden, self.llm.lm_head, forward_batch
        )

    @property
    def weight_update_blocked_reason(self) -> str | None:
        if current_platform.is_cpu():
            return "PersonaPlex weight updates are disabled on CPU because AMX packs the backbone after the load and cannot restore it; restart the worker with new weights"
        else:
            return None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        backbone: list[tuple[str, torch.Tensor]] = []
        depformer: dict[str, torch.Tensor] = {}
        embeddings: dict[str, torch.Tensor] = {}
        required_weights = {"out_norm.alpha", "text_linear.weight", "text_emb.weight"}
        required_weights.update(
            f"{BACKBONE_LAYER_PREFIX}{layer}.{suffix}"
            for layer in range(self.temporal.num_layers)
            for suffix in (
                "self_attn.in_proj_weight",
                "self_attn.out_proj.weight",
                "norm1.alpha",
                "norm2.alpha",
                "gating.linear_in.weight",
                "gating.linear_out.weight",
            )
        )
        for name, tensor in weights:
            required_weights.discard(name)
            if name.startswith(BACKBONE_LAYER_PREFIX):
                backbone.extend(backbone_weight(name, tensor))
            elif name == "out_norm.alpha":
                backbone.append(("model.norm.weight", tensor.reshape(-1)))
            elif name == "text_linear.weight":
                backbone.append(("lm_head.weight", tensor))
            elif name == "text_emb.weight":
                embeddings["text_emb.weight"] = tensor
                # Note (wilsonzheng0327): Never read (rows arrive pre-embedded); filled
                # so no parameter is left uninitialised.
                backbone.append(("model.embed_tokens.weight", tensor[:TEXT_CARD]))
            elif name.startswith("emb."):
                embeddings["audio_" + name] = tensor
            elif name.startswith(("depformer", "linears.")):
                depformer[name] = tensor
            else:
                raise KeyError(f"unexpected PersonaPlex tensor {name!r}")
        if required_weights:
            raise ValueError(
                f"missing PersonaPlex backbone weights: {sorted(required_weights)}"
            )
        else:
            pass
        self.llm.load_weights(
            int8_backbone_weights(backbone) if self.quantizes_int8 else backbone
        )
        missing, unexpected = self.audio_emb.load_state_dict(
            {
                k[len("audio_emb.") :]: v
                for k, v in embeddings.items()
                if k != "text_emb.weight"
            },
            strict=False,
        )
        assert not missing and not unexpected, (missing, unexpected)
        self.text_emb.load_state_dict({"weight": embeddings["text_emb.weight"]})
        self.depformer.load_reference_weights(depformer)


EntryClass = PersonaPlexForCausalLM
