# SPDX-License-Identifier: Apache-2.0
"""SGLang Qwen2 backbone with the dots.tts continuous-latent head."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from torch import nn

from sglang_omni.models.dots_tts.flow_head import DotsTTSFlowHead
from sglang_omni.models.dots_tts.hf_config import (
    EMBED_TOKENS_WEIGHT_NAME,
    DotsTTSConfig,
)
from sglang_omni.models.weight_loader import default_weight_loader


class DotsTTSSGLangModel(nn.Module):
    """Keep AR execution in SGLang; add only dots-specific model operators."""

    allow_short_embed_padding: bool = False
    graph_feedback_buffer: torch.Tensor | None = None

    def __init__(
        self,
        config: DotsTTSConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        llm_config = config.llm_config
        dots_config = config.dots_tts_config
        checkpoint = config.name_or_path
        if llm_config is None or not isinstance(dots_config, dict) or not checkpoint:
            raise ValueError(
                "dots.tts requires its top-level config and checkpoint path"
            )
        else:
            pass
        self.qwen2 = Qwen2ForCausalLM(
            llm_config,
            quant_config=quant_config,
            prefix=f"{prefix}.qwen2" if prefix else "qwen2",
        )
        self.flow = DotsTTSFlowHead(
            dots_config,
            llm_hidden_size=int(llm_config.hidden_size),
            latent_stats_path=str(Path(checkpoint) / "latent_stats.pt"),
            optimize=False,
        )
        self.allow_short_embed_padding = config.allow_short_embed_padding

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.qwen2.get_input_embeddings()

    def enable_graph_feedback(self, max_batch_size: int) -> None:
        """Use the same persistent feedback address for eager decode and graph replay."""
        if max_batch_size <= 0:
            raise ValueError("dots.tts graph feedback buffer needs a positive size")
        else:
            pass
        parameter = next(self.qwen2.parameters())
        self.graph_feedback_buffer = torch.zeros(
            (int(max_batch_size), int(self.qwen2.config.hidden_size)),
            device=parameter.device,
            dtype=parameter.dtype,
        )

    @property
    def language_model(self) -> Qwen2ForCausalLM:
        """Expose Qwen2 layers to the prefill graph runner without registering them twice."""
        return self.qwen2

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        qwen_weights: list[tuple[str, torch.Tensor]] = []
        flow_params = dict(self.flow.named_parameters())
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "llm.lm_head.weight":
                # note (yutong): forward() stops at qwen2.model and the LM head is tied.
                continue
            else:
                pass
            if name == EMBED_TOKENS_WEIGHT_NAME:
                org_vocab_size = int(
                    getattr(self.config, "org_vocab_size", 0)
                    or self.qwen2.config.vocab_size
                )
                missing_rows = org_vocab_size - tensor.shape[0]
                if missing_rows > 0 and not self.allow_short_embed_padding:
                    raise ValueError(
                        f"Embedding has {tensor.shape[0]} rows; expected {org_vocab_size}"
                    )
                elif missing_rows > 0:
                    tensor = torch.cat(
                        (tensor, tensor.new_zeros((missing_rows, *tensor.shape[1:])))
                    )
                else:
                    pass
            else:
                pass
            if name.startswith("llm."):
                qwen_weights.append((name.removeprefix("llm."), tensor))
                continue
            else:
                pass
            if name.startswith(
                (
                    "audio_encoder.",
                    "dec_mi_layer.",
                    "decoder.",
                    "enc_mi_layer.",
                    "model.",
                    "post_proj.",
                    "pre_proj.",
                    "resample.",
                )
            ):
                continue
            else:
                pass
            parameter = flow_params.get(name)
            assert parameter is not None, (
                f"Unexpected dots.tts checkpoint weight {name!r}; expected an "
                "llm weight, a separately loaded codec weight, or a flow parameter"
            )
            loader = getattr(parameter, "weight_loader", default_weight_loader)
            loader(parameter, tensor)
            loaded.add(f"flow.{name}")
        self.qwen2.load_weights(qwen_weights)
        return loaded

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        # SGLModelRunner passes both keywords even when the backbone only consumes embeddings.
        input_embeds_are_projected: bool | None = None,
        omni_prefill_rids: list[str] | None = None,
    ) -> LogitsProcessorOutput:
        if (
            self.graph_feedback_buffer is not None
            and forward_batch.forward_mode.is_decode()
        ):
            input_embeds = self.graph_feedback_buffer[: input_ids.shape[0]]
        elif input_embeds is None:
            input_embeds = forward_batch.input_embeds
        else:
            pass
        hidden_states = self.qwen2.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        # note (db-ol): dots consumes hidden states only and the runner
        # overwrites next_token_ids, dummy logits just satisfy the contract.
        if forward_batch.forward_mode.is_extend():
            extend_seq_lens = forward_batch.extend_seq_lens
            request_count = (
                int(extend_seq_lens.numel()) if extend_seq_lens is not None else 1
            )
        else:
            request_count = int(hidden_states.shape[0])
        return LogitsProcessorOutput(
            next_token_logits=hidden_states.new_empty((request_count, 1)),
            hidden_states=hidden_states,
        )


EntryClass = DotsTTSSGLangModel

__all__ = ["DotsTTSSGLangModel", "EntryClass"]
