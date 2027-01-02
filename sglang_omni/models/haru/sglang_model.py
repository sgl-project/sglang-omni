# SPDX-License-Identifier: Apache-2.0
# AudioProjector and the stream embedding are adapted from https://github.com/higurashi-ai/Haru (Apache-2.0), haru/haru/models/haru.py in haru-speech 0.1.1.
"""Haru speech components on the SGLang Qwen3.5 backbone."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from functools import partial

import torch
import torch.nn.functional as F
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5MoeForCausalLM
from sglang.srt.runtime_context import get_schedule
from torch import nn

from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.gdn_norm import (
    enable_single_row_gated_norm,
    single_row_gdn_decode,
)
from sglang_omni.models.haru.meanflow_head import MeanFlowHead
from sglang_omni.models.haru.model_config import HaruConfig


class Float32RouterGate(nn.Module):
    """Router projection that computes logits in float32."""

    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        self.weight: nn.Parameter = nn.Parameter(
            torch.zeros((num_experts, hidden_size), dtype=torch.float32),
            requires_grad=False,
        )

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return F.linear(hidden_states.float(), self.weight), None


def biased_topk(
    mlp: Qwen2MoeSparseMoeBlock,
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Note (Junnan Li): The bias only picks the experts and their weights come from the unbiased logits. SGLang's custom_routing_function contract passes hidden_states and renormalize, which bias routing ignores.
    assert (
        gating_output.dtype == torch.float32
    ), f"Haru router logits must be float32, got {gating_output.dtype}"
    experts = torch.topk(
        gating_output + mlp.expert_bias, topk, dim=-1, sorted=False
    ).indices
    return gating_output.gather(-1, experts).softmax(-1), experts.int()


class AudioProjector(nn.Module):
    """Project a normalized audio latent into the LM embedding space."""

    def __init__(self, latent_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_size)
        self.norm = nn.RMSNorm(hidden_size, eps=1e-6)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.norm(self.fc1(latents)))


class HaruSGLangModel(nn.Module):
    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        haru_config = HaruConfig.model_validate(config.haru_config)
        self.config: HaruConfig = haru_config
        lm_config = config.haru_config["lm"]
        if lm_config["model_type"] == "qwen3_5_moe_text":
            backbone = Qwen3_5MoeForCausalLM
        else:
            backbone = Qwen3_5ForCausalLM
        self.lm: Qwen3_5ForCausalLM = backbone(
            config,
            quant_config=quant_config,
            prefix=add_prefix("lm", prefix),
        )
        if config.haru_config.get("router_bias") is not None:
            for layer in self.lm.layers:
                mlp = layer.mlp
                # Note (Junnan Li): SGLang builds modules in the checkpoint dtype, and its Qwen3.5 loader skips "_bias" names that are not parameters.
                mlp.expert_bias = nn.Parameter(
                    torch.zeros(mlp.num_experts, dtype=torch.float32),
                    requires_grad=False,
                )
                # note (330205812): bfloat16 router logits flip close expert picks, so the router runs in float32.
                mlp.gate = Float32RouterGate(config.hidden_size, mlp.num_experts)
                mlp.topk = TopK(
                    top_k=config.num_experts_per_tok,
                    layer_id=mlp.layer_id,
                    custom_routing_function=partial(biased_topk, mlp),
                )
                mlp.topk.bind_runner_backend(
                    mlp.experts.runner_backend,
                    routing_method_type=mlp.experts.routing_method_type,
                )
                if mlp.topk.topk_config.output_format != TopKOutputFormat.STANDARD:
                    raise ValueError(
                        "Haru routes experts in the model, but this MoE runner "
                        "backend routes them itself"
                    )
                else:
                    pass
        else:
            pass
        if lm_config["tie_word_embeddings"]:
            self.lm_head: ParallelLMHead | None = None
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
            )
        self.model_audio_proj: AudioProjector = AudioProjector(
            haru_config.latent_dim, config.hidden_size
        )
        self.user_audio_proj: AudioProjector = AudioProjector(
            haru_config.latent_dim, config.hidden_size
        )
        self.head: MeanFlowHead = MeanFlowHead(haru_config.head)
        self.codec: VibeVoiceCodec = VibeVoiceCodec(haru_config.codec)
        self.register_buffer("latent_scale", torch.ones((), dtype=torch.float32))
        self.register_buffer("latent_bias", torch.zeros((), dtype=torch.float32))
        # Note (Junnan Li): A tensor-parallel rank holds only a slice of the output embedding, so every rank keeps its PAD and EOP rows.
        self.register_buffer(
            "stream_weight",
            torch.zeros((2, config.hidden_size), dtype=torch.float32),
            persistent=False,
        )
        # Note (Junnan Li): The decode CUDA graph reads the input embeddings of a frame step from here.
        self.register_buffer(
            "frame_embeddings",
            torch.zeros((get_schedule().max_running_requests, config.hidden_size)),
            persistent=False,
        )
        self.logits_processor: LogitsProcessor = LogitsProcessor(config)
        self.gdn_single_row_decode_norm: bool = False

    def enable_single_row_gdn_decode_norm(self) -> None:
        for layer in self.lm.layers:
            linear_attention = getattr(layer, "linear_attn", None)
            if linear_attention is not None:
                enable_single_row_gated_norm(linear_attention.norm)
            else:
                pass
        self.gdn_single_row_decode_norm = True

    @property
    def model(self) -> Qwen3_5ForCausalLM:
        # Note (Junnan Li): SGLang captures the prefill CUDA graph over the decoder it finds under this name.
        return self.lm

    @property
    def device(self) -> torch.device:
        return self.latent_scale.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model_audio_proj.fc1.weight.dtype

    def unscale_latents(self, normalized_latents: torch.Tensor) -> torch.Tensor:
        """Codec latents of the head's normalized ones."""
        return normalized_latents.float() / self.latent_scale - self.latent_bias

    def embed(
        self,
        tokens: torch.Tensor,
        model_latents: torch.Tensor,
        user_latents: torch.Tensor,
        model_mask: torch.Tensor | None = None,
        user_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sum the text tokens [B, T] and both codec latent streams [B, T, latent_dim]; a mask [B, T] drops a stream where it has no audio."""
        embeddings = self.lm.embed_tokens(tokens)
        for projector, latents, mask in (
            (self.model_audio_proj, model_latents, model_mask),
            (self.user_audio_proj, user_latents, user_mask),
        ):
            normalized_latents = (
                latents.float() + self.latent_bias
            ) * self.latent_scale
            stream_embeddings = projector(normalized_latents.to(embeddings.dtype))
            if mask is not None:
                stream_embeddings = stream_embeddings * mask[..., None]
            else:
                pass
            embeddings = embeddings + stream_embeddings
        return embeddings

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.lm.get_input_embeddings()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput:
        # note (BeiningWu): Omni forwards request IDs with fused prefill inputs. This model carries no per-request state.
        is_decode = forward_batch.forward_mode.is_decode()
        with (
            single_row_gdn_decode()
            if self.gdn_single_row_decode_norm and is_decode
            else nullcontext()
        ):
            hidden_states = self.lm(
                input_ids,
                positions,
                forward_batch,
                input_embeds=(
                    self.frame_embeddings[: input_ids.shape[0]]
                    if is_decode
                    else input_embeds
                ),
            )
        assert isinstance(hidden_states, torch.Tensor)
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.get_input_embeddings() if self.lm_head is None else self.lm_head,
            forward_batch,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        speech_weights: dict[str, torch.Tensor] = {}
        loaded_head: set[str] = set()
        output_embedding = (
            "lm.embed_tokens.weight" if self.lm_head is None else "lm_head.weight"
        )
        stream_ids = [self.config.pad_token_id, self.config.eop_token_id]

        def backbone_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if name == output_embedding:
                    self.stream_weight.copy_(weight[stream_ids])
                else:
                    pass
                if name.startswith("lm."):
                    yield name.removeprefix("lm."), weight
                elif name == "lm_head.weight" and self.lm_head is not None:
                    self.lm_head.weight_loader(self.lm_head.weight, weight)
                    loaded_head.add(name)
                else:
                    speech_weights[name] = weight

        loaded_backbone = self.lm.load_weights(backbone_weights())
        unmatched = self.load_state_dict(speech_weights, strict=False)
        # note (BeiningWu): Gated DeltaNet exposes its parameter objects through both the layer and its attention module.
        expected_backbone = {name for name, _ in self.lm.named_parameters()}
        unloaded = {
            *(
                name
                for name in unmatched.missing_keys
                if not name.startswith("lm.") and name not in loaded_head
            ),
            *(f"lm.{name}" for name in expected_backbone - loaded_backbone),
        }
        # Note (Junnan Li): The SGLang loader also reports the names it found no parameter for.
        unexpected = [
            *unmatched.unexpected_keys,
            *(
                f"lm.{name}"
                for name in loaded_backbone
                - {name for name, _ in self.lm.named_parameters(remove_duplicate=False)}
            ),
        ]
        if unloaded or unexpected:
            raise ValueError(
                f"Unexpected Haru checkpoint weights {unexpected}; "
                f"missing weights {sorted(unloaded)}"
            )
        else:
            pass
        return {
            *loaded_head,
            *speech_weights,
            *(f"lm.{name}" for name in loaded_backbone),
        }
