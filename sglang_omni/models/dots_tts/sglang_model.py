# SPDX-License-Identifier: Apache-2.0
"""SGLang Qwen2 backbone with the dots.tts continuous-latent head."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen2 import Qwen2ForCausalLM
from torch import nn
from transformers import PretrainedConfig

from sglang_omni.models.dots_tts.flow_head import DotsTTSFlowHead
from sglang_omni.models.weight_loader import default_weight_loader


class DotsTTSSGLangModel(nn.Module):
    """Keep AR execution in SGLang; add only dots-specific model operators."""

    # note (luojiaxuan): class-level default so partially-constructed instances (tests build via
    # __new__) resolve the graph-feedback probe to "disabled".
    _graph_feedback_buffer: torch.Tensor | None = None

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        llm_config = getattr(config, "llm_config", None)
        dots_config = getattr(config, "dots_tts_config", None)
        checkpoint = str(getattr(config, "name_or_path", ""))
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
        self._graph_feedback_buffer: torch.Tensor | None = (
            None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        )

    def get_input_embeddings(self):
        return self.qwen2.get_input_embeddings()

    @property
    def graph_feedback_buffer(self) -> torch.Tensor | None:
        return (
            self._graph_feedback_buffer
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def enable_graph_feedback(self, max_batch_size: int) -> None:
        """Route decode feedback embeddings through a persistent buffer.

        SGLang's decode CUDA graph only stages ``forward_batch
        .input_embeds`` into a static buffer for dFlash draft workers, so a
        graph replay would silently ignore the per-step latent feedback and
        decode from the control-token embeddings instead. Owning the static
        buffer model-side makes capture bake this address into the graph;
        ``before_decode`` copies each step's feedback into it, and the same
        read path serves eager decode, so graph and eager stay equivalent.
        """
        if max_batch_size <= 0:
            raise ValueError("dots.tts graph feedback buffer needs a positive size")
        else:
            pass
        parameter = next(self.qwen2.parameters())
        self._graph_feedback_buffer = torch.zeros(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            (int(max_batch_size), int(self.qwen2.config.hidden_size)),
            device=parameter.device,
            dtype=parameter.dtype,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        qwen_weights: list[tuple[str, torch.Tensor]] = []
        flow_params = dict(self.flow.named_parameters())
        loaded: set[str] = set()
        embed_tokens = getattr(getattr(self.qwen2, "model", None), "embed_tokens", None)
        target_vocab_size = getattr(embed_tokens, "org_vocab_size", None)
        if target_vocab_size is None:
            embed_weight = getattr(embed_tokens, "weight", None)
            if isinstance(embed_weight, torch.Tensor):
                target_vocab_size = int(embed_weight.shape[0])
            else:
                target_vocab_size = None
        else:
            target_vocab_size = int(target_vocab_size)
        for name, tensor in weights:
            if name == "llm.lm_head.weight":
                # note (yutong): forward() stops at qwen2.model and the LM head is tied.
                continue
            else:
                pass
            if (
                name == "llm.model.embed_tokens.weight"
                and target_vocab_size is not None
            ):
                # note (yutong): a split checkpoint's base table has fewer rows than
                # the logical core vocabulary (org_vocab_size); storage padding stays internal.
                pad_rows = target_vocab_size - tensor.shape[0]
                if pad_rows > 0:
                    tensor = torch.cat(
                        [tensor, tensor.new_zeros((pad_rows, *tensor.shape[1:]))], dim=0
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
        **kwargs: object,
    ) -> LogitsProcessorOutput:
        del kwargs
        if (
            self._graph_feedback_buffer
            is not None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            and forward_batch.forward_mode.is_decode()
        ):
            # note (luojiaxuan): same source for capture, replay, and eager decode; rows beyond
            # the live batch are padding and their outputs are discarded.
            input_embeds = self._graph_feedback_buffer[
                : input_ids.shape[0]
            ]  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        elif input_embeds is None:
            input_embeds = forward_batch.input_embeds
        else:
            pass
        hidden_states = self.qwen2.model(
            input_ids=input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )
        # note (db-ol): dots consumes hidden states only and the runner
        # overwrites next_token_ids, dummy logits just satisfy the contract.
        if forward_batch.forward_mode.is_extend():
            extend_seq_lens = getattr(forward_batch, "extend_seq_lens", None)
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
