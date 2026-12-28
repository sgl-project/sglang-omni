# SPDX-License-Identifier: Apache-2.0
"""SGLang text-only thinker wrapper for Qwen3-Omni.

The upstream SGLang Qwen3-Omni class builds thinker.audio_tower and
thinker.visual inside the thinker process. Our pipeline already owns those
encoders as standalone stages and injects their embeddings before thinker
prefill, so this wrapper keeps only the text model and LM head.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_dtype_str,
    try_get_optimal_moe_config,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKOutput
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeSparseMoeBlock
from sglang.srt.models.qwen3_vl_moe import Qwen3MoeLLMModel, load_fused_expert_weights
from sglang.srt.runtime_context import get_exec, max_prefill_buffer_tokens
from transformers import PretrainedConfig

from sglang_omni.models.qwen3_omni.components.thinker_fused_rope import (
    install_thinker_fused_rope,
)
from sglang_omni.quantization import get_weight_preprocessor
from sglang_omni.sampling.sampler_compile import (
    SamplerCompileForms,
    compile_sampler_functions,
)
from sglang_omni.utils.misc import add_prefix

logger = logging.getLogger(__name__)


def is_moe_block_device_resident(moe: Qwen3MoeSparseMoeBlock) -> bool:
    """Return whether all MoE block tensors reside on a single non-CPU device."""
    experts = moe.experts
    target_device = experts.w13_weight.device
    if target_device.type in ("cpu", "meta"):
        return False
    else:
        pass
    if experts.w2_weight.device != target_device:
        return False
    else:
        pass
    if hasattr(moe, "gate") and hasattr(moe.gate, "weight"):
        if moe.gate.weight.device != target_device:
            return False
        else:
            pass
    else:
        pass
    for tensor in moe.parameters():
        if tensor.device != target_device:
            return False
        else:
            pass
    for tensor in moe.buffers():
        if tensor.device != target_device:
            return False
        else:
            pass
    return True


def config_uses_mrope(config: PretrainedConfig) -> bool:
    """Return whether the exact Qwen text config declares M-RoPE."""
    for field in ("rope_parameters", "rope_scaling"):
        value = getattr(config, field, None)
        if isinstance(value, Mapping) and value.get("mrope_section") is not None:
            return True
        else:
            pass
    return False


@dataclass(kw_only=True)
class DecodeLiveRows:
    """The real rows of the current decode forward, shared by every MoE top-k."""

    is_live_row: torch.Tensor | None = None


class PaddedRowsTopK(nn.Module):
    """Top-k that gives a padded decode row the experts of row 0, so padding adds
    no experts to the fused MoE."""

    def __init__(self, topk: TopK, live_rows: DecodeLiveRows) -> None:
        super().__init__()
        self.topk = topk
        self.live_rows = live_rows

    def forward(
        self, hidden_states: torch.Tensor, router_logits: torch.Tensor
    ) -> TopKOutput:
        topk_output = self.topk(hidden_states, router_logits)
        is_live_row = self.live_rows.is_live_row
        # note (ratish): runners that route inside the expert kernel return no ids.
        if is_live_row is None or not isinstance(topk_output, StandardTopKOutput):
            return topk_output
        else:
            pass
        return StandardTopKOutput(
            topk_weights=topk_output.topk_weights,
            topk_ids=torch.where(
                is_live_row.unsqueeze(1), topk_output.topk_ids, topk_output.topk_ids[:1]
            ),
            router_logits=topk_output.router_logits,
        )

    def empty_topk_output(
        self, device: torch.device, *, layer_id: int | None = None
    ) -> TopKOutput:
        return self.topk.empty_topk_output(device, layer_id=layer_id)


class Qwen3OmniThinkerForCausalLM(nn.Module):
    """Qwen3-Omni thinker text model without duplicated audio/vision towers."""

    # Set by a speculative draft that reads the target's intermediate hidden states.
    capture_aux_hidden_states: bool = False
    # The layer inputs each reader captures; the model captures their union, in layer order.
    talker_capture_layer_ids: tuple[int, ...] = ()
    draft_capture_layer_ids: tuple[int, ...] = ()
    is_talker_reading_final_layer: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.root_config = config
        self.thinker_config = getattr(config, "thinker_config", config)
        self.config = getattr(self.thinker_config, "text_config", self.thinker_config)
        self.is_mrope_enabled = config_uses_mrope(self.config)

        self.model = Qwen3MoeLLMModel(
            config=self.config,
            quant_config=quant_config,
            prefix=add_prefix("model", prefix),
        )
        # note (ratish): the default deepstack addition order lowers image and video
        # accuracy; drop this once the default passes the visual checks.
        self.model.use_hf_deepstack_order = True
        if getattr(self.config, "tie_word_embeddings", False):
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
        self.logits_processor = LogitsProcessor(self.config)
        install_thinker_fused_rope(self.model)
        # note (ratish): a quantized MoE can share one activation scale across rows,
        # so a padded row's experts could change the live rows' rounding.
        self.decode_live_rows: DecodeLiveRows | None = None
        if quant_config is None:
            live_rows = DecodeLiveRows()
            for layer in self.model.layers:
                if isinstance(layer, Qwen3MoeDecoderLayer) and isinstance(
                    layer.mlp, Qwen3MoeSparseMoeBlock
                ):
                    layer.mlp.topk = PaddedRowsTopK(layer.mlp.topk, live_rows)
                    self.decode_live_rows = live_rows
                else:
                    pass
        else:
            pass

    @property
    def thinker(self) -> "Qwen3OmniThinkerForCausalLM":
        # Existing Qwen thinker runner/hook code expects model.thinker.model.
        return self

    def set_talker_layers_to_capture(self) -> None:
        """Capture, in every forward and every graph, the hidden state HF hands the talker: the
        residual entering its accept layer. Called before graph capture."""
        accept_hidden_layer = self.root_config.talker_config.accept_hidden_layer
        if not 0 <= accept_hidden_layer <= self.config.num_hidden_layers:
            raise ValueError(
                f"Talker accept_hidden_layer {accept_hidden_layer} is outside "
                f"[0, {self.config.num_hidden_layers}]"
            )
        else:
            pass
        # Note (wenyao): the final layer uses normalized output; auxiliary states hold layer inputs.
        self.is_talker_reading_final_layer = (
            accept_hidden_layer == self.config.num_hidden_layers
        )
        self.talker_capture_layer_ids = (
            () if self.is_talker_reading_final_layer else (accept_hidden_layer,)
        )
        self.capture_layers()

    def capture_layers(self) -> None:
        """Capture the layers the talker and the draft read, each once."""
        if self.is_talker_reading_final_layer and self.draft_capture_layer_ids:
            # note (wenchen76): a draft's captures replace the normalized output in the
            # captured hidden states, so the talker could not read its final layer.
            raise ValueError(
                "a speculative draft cannot serve a talker that accepts the "
                "thinker's final layer"
            )
        else:
            pass
        self.model.layers_to_capture = sorted(
            {*self.talker_capture_layer_ids, *self.draft_capture_layer_ids}
        )

    def select_captured_hidden_states(
        self, hidden_states: torch.Tensor, layer_ids: tuple[int, ...]
    ) -> torch.Tensor:
        """The columns of a capture that hold layer_ids, in layer order."""
        captured_layer_ids = self.model.layers_to_capture
        if list(layer_ids) == captured_layer_ids:
            return hidden_states
        else:
            hidden_size = self.config.hidden_size
            columns = [captured_layer_ids.index(layer_id) for layer_id in layer_ids]
            return torch.cat(
                [
                    hidden_states[
                        ..., column * hidden_size : (column + 1) * hidden_size
                    ]
                    for column in columns
                ],
                dim=-1,
            )

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.model.embed_tokens

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None) -> None:
        """Capture the residual stream after each named layer for an EAGLE3 draft."""
        self.capture_aux_hidden_states = True
        if layer_ids is None:
            # A draft that names no layers reads the early, middle and late stream.
            num_layers = self.config.num_hidden_layers
            self.draft_capture_layer_ids = tuple(
                sorted({2, num_layers // 2, num_layers - 3})
            )
        else:
            self.draft_capture_layer_ids = tuple(
                sorted({layer_id + 1 for layer_id in layer_ids})
            )
        self.capture_layers()

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the residual stream after each named layer for a DFlash draft."""
        self.capture_aux_hidden_states = True
        self.draft_capture_layer_ids = tuple(
            sorted({layer_id + 1 for layer_id in layer_ids})
        )
        self.capture_layers()

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        get_embedding: bool = False,
        pp_proxy_tensors: PPProxyTensors | None = None,
        input_embeds: torch.Tensor | None = None,
        input_deepstack_embeds: torch.Tensor | None = None,
        omni_prefill_rids: list[str] | tuple[str, ...] | None = None,
    ) -> LogitsProcessorOutput:
        del get_embedding, omni_prefill_rids
        if forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        # note (ratish): padded decode-graph rows write KV slot 0, which the allocator
        # never hands out; one row pads nothing, and other paths run self.model unmasked.
        marked_live_rows = self.decode_live_rows
        if (
            marked_live_rows is not None
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and forward_batch.out_cache_loc.shape[0] > 1
        ):
            marked_live_rows.is_live_row = forward_batch.out_cache_loc != 0
        else:
            marked_live_rows = None
        try:
            hidden_states = self.model(
                input_ids=input_ids,
                positions=positions,
                forward_batch=forward_batch,
                input_embeds=input_embeds,
                pp_proxy_tensors=pp_proxy_tensors,
                input_deepstack_embeds=input_deepstack_embeds,
            )
        finally:
            if marked_live_rows is not None:
                marked_live_rows.is_live_row = None
            else:
                pass
        aux_hidden_states = None
        if isinstance(hidden_states, tuple):
            hidden_states, aux_hidden_states = hidden_states
        else:
            pass
        return self.logits_processor(
            input_ids,
            hidden_states,
            self.lm_head,
            forward_batch,
            aux_hidden_states=aux_hidden_states,
        )

    @torch.no_grad()
    def precompile_kernels_after_loading(self) -> None:
        """Load FlashInfer's sampling module when it draws the unseeded requests, and run
        one MoE layer on zero rows once per fused MoE kernel variant that a forward up to
        the prefill ceiling reaches, so no request waits for either."""
        compile_sampler_functions(
            SamplerCompileForms(
                device=self.lm_head.weight.device,
                vocab_size=self.config.vocab_size,
                should_load_flashinfer_sampling=(
                    get_exec().kernel.sampling_backend == "flashinfer"
                    and self.lm_head.weight.device.type == "cuda"
                ),
            )
        )
        saw_triton_moe = False
        moe: Qwen3MoeSparseMoeBlock | None = None
        for layer in self.model.layers:
            if not (
                isinstance(layer, Qwen3MoeDecoderLayer)
                and isinstance(layer.mlp, Qwen3MoeSparseMoeBlock)
            ):
                continue
            else:
                pass
            candidate = layer.mlp
            candidate_experts = candidate.experts
            if not (
                isinstance(candidate_experts.quant_method, UnquantizedFusedMoEMethod)
                and candidate_experts.quant_method.runner.runner_backend.is_triton()
            ):
                continue
            else:
                pass
            saw_triton_moe = True
            if is_moe_block_device_resident(candidate):
                moe = candidate
                break
            else:
                pass
        if not saw_triton_moe:
            return
        else:
            pass
        if moe is None:
            logger.info(
                "Skipping thinker MoE kernel precompilation because no Triton MoE "
                "layer has all weights resident on an accelerator device"
            )
            return
        else:
            pass
        experts = moe.experts
        num_experts = experts.w13_weight.shape[0]
        top_k = self.config.num_experts_per_tok
        variant_token_counts: dict[tuple, int] = {}
        for num_tokens in range(1, max_prefill_buffer_tokens() + 1):
            config, (down_config, _) = try_get_optimal_moe_config(
                experts.w13_weight.shape,
                experts.w2_weight.shape,
                top_k,
                get_config_dtype_str(experts.w13_weight.dtype),
                num_tokens,
                return_down_config=True,
            )
            routed_rows = top_k * num_tokens
            block_rows = config["BLOCK_SIZE_M"]
            if routed_rows < num_experts + 1:
                aligned_rows = routed_rows * block_rows
            else:
                aligned_rows = routed_rows + (num_experts + 1) * (block_rows - 1)
            # note (ratish): besides its config, each GEMM's kernel compiles per early
            # release of its dependents (at most 512 input rows) and per divisibility by 16
            # of the routed rows and of the expert-aligned routing length.
            variant = (
                tuple(sorted(config.items())),
                None if down_config is None else tuple(sorted(down_config.items())),
                num_tokens <= 512,
                routed_rows <= 512,
                routed_rows % 16 == 0,
                aligned_rows % 16 == 0,
            )
            variant_token_counts.setdefault(variant, num_tokens)
        start = time.perf_counter()
        for num_tokens in variant_token_counts.values():
            moe.forward_normal(
                torch.zeros(
                    num_tokens,
                    self.config.hidden_size,
                    device=experts.w13_weight.device,
                    dtype=experts.w13_weight.dtype,
                )
            )
        logger.info(
            f"Compiled the thinker MoE kernels for {len(variant_token_counts)} token "
            f"counts in {time.perf_counter() - start:.1f} s"
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Load only thinker text/LM-head weights from the Omni checkpoint."""
        stacked_params_mapping = [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            ("gate_up_proj", "up_proj", 1),
            ("gate_up_proj", "gate_proj", 0),
        ]
        split_expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )
        fused_expert_params_mapping = [
            ("experts.w13_weight", "experts.gate_up_proj", 0, "w1"),
            ("experts.w2_weight", "experts.down_proj", 0, "w2"),
        ]
        ignore_suffixes = (
            ".bias",
            "_bias",
            ".k_scale",
            "_k_scale",
            ".v_scale",
            "_v_scale",
            ".weight_scale",
            "_weight_scale",
            ".input_scale",
            "_input_scale",
        )

        params_dict = dict(self.named_parameters())
        num_experts = self.config.num_experts

        preprocess_weight = get_weight_preprocessor(
            self.root_config, fp8_scale_inverted=True
        )

        for name, loaded_weight in weights:
            name = name.replace("model.language_model.", "model.")
            if name.startswith("thinker."):
                name = name[len("thinker.") :]
            elif name.startswith(("talker.", "code2wav.")):
                continue
            else:
                pass

            if name.startswith(("audio_tower.", "visual.")):
                continue
            else:
                pass

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                else:
                    pass
                if "mlp.experts" in name:
                    continue
                else:
                    pass

                mapped = name.replace(weight_name, param_name)
                param = params_dict.get(mapped)
                if param is None:
                    continue
                else:
                    pass
                loaded_weight = preprocess_weight(mapped, loaded_weight)
                weight_loader = getattr(param, "weight_loader", None)
                if (
                    not callable(weight_loader)
                    or weight_loader is default_weight_loader
                ):
                    raise ValueError(
                        f"Thinker tensor {name} needs a shard-aware loader for {mapped}"
                    )
                else:
                    weight_loader(param, loaded_weight, shard_id)
                break
            else:
                is_fused_expert = (
                    "experts.gate_up_proj" in name or "experts.down_proj" in name
                )
                expert_params_mapping = (
                    fused_expert_params_mapping
                    if is_fused_expert
                    else split_expert_params_mapping
                )
                is_expert_weight = False
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    else:
                        pass
                    is_expert_weight = True
                    mapped = name.replace(weight_name, param_name)
                    if is_fused_expert:
                        loaded = loaded_weight.transpose(-1, -2)
                        if "experts.gate_up_proj" in name:
                            gate_weight, up_weight = loaded.chunk(2, dim=-2)
                            load_fused_expert_weights(
                                mapped, params_dict, gate_weight, "w1", num_experts
                            )
                            load_fused_expert_weights(
                                mapped, params_dict, up_weight, "w3", num_experts
                            )
                        else:
                            load_fused_expert_weights(
                                mapped,
                                params_dict,
                                loaded,
                                shard_id,
                                num_experts,
                            )
                    else:
                        param = params_dict.get(mapped)
                        if param is None and mapped.endswith("_weight_packed"):
                            fused_name = mapped[: -len("_packed")]
                            fused_param = params_dict.get(fused_name)
                            if fused_param is None:
                                pass
                            elif fused_param.dtype != torch.uint8:
                                raise ValueError(
                                    f"Packed thinker expert tensor {name} needs a uint8 "
                                    f"parameter, but {fused_name} is {fused_param.dtype}"
                                )
                            else:
                                mapped = fused_name
                                param = fused_param
                        else:
                            pass
                        is_byte_scale = (
                            name.endswith(".weight_scale")
                            and loaded_weight.dtype == torch.uint8
                        )
                        if param is None and (
                            name.endswith(".weight_packed") or is_byte_scale
                        ):
                            raise ValueError(
                                f"Packed thinker expert tensor {name} has no parameter "
                                f"{mapped}; check the checkpoint's quantization scheme"
                            )
                        elif param is None:
                            continue
                        elif name.endswith(".weight_packed") and (
                            loaded_weight.is_floating_point()
                            or (loaded_weight.dtype == torch.uint8)
                            != (param.dtype == torch.uint8)
                        ):
                            raise ValueError(
                                f"Packed thinker expert tensor {name} ({loaded_weight.dtype}) "
                                f"does not match parameter {mapped} ({param.dtype}); "
                                "MXFP4 packs FP4 into uint8 on both sides"
                            )
                        elif is_byte_scale and param.dtype != torch.uint8:
                            raise ValueError(
                                f"Thinker expert scale {name} needs a uint8 parameter, "
                                f"but {mapped} is {param.dtype}"
                            )
                        elif (
                            name.endswith(".weight_scale")
                            and param.dtype == torch.uint8
                            and not is_byte_scale
                        ):
                            raise ValueError(
                                f"Thinker expert scale {name} must be uint8 E8M0 bytes "
                                f"for {mapped}, got {loaded_weight.dtype}"
                            )
                        else:
                            pass
                        loaded_weight = preprocess_weight(mapped, loaded_weight)
                        weight_loader = getattr(param, "weight_loader", None)
                        if (
                            not callable(weight_loader)
                            or weight_loader is default_weight_loader
                        ):
                            raise ValueError(
                                f"Thinker expert tensor {name} needs a shard-aware loader for {mapped}"
                            )
                        else:
                            weight_loader(
                                param,
                                loaded_weight,
                                mapped,
                                shard_id=shard_id,
                                expert_id=expert_id,
                            )
                    break
                else:
                    if is_expert_weight:
                        continue
                    else:
                        pass
                    if "mlp.experts." in name and (
                        name.endswith(".weight_packed")
                        or (
                            name.endswith(".weight_scale")
                            and loaded_weight.dtype == torch.uint8
                        )
                    ):
                        raise ValueError(
                            f"Packed thinker expert tensor {name} does not match any "
                            f"configured expert (num_experts={num_experts})"
                        )
                    else:
                        pass
                    if name.endswith(ignore_suffixes) and name not in params_dict:
                        continue
                    else:
                        pass
                    param = params_dict.get(name)
                    if param is not None:
                        loaded_weight = preprocess_weight(name, loaded_weight)
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    elif name.startswith(("model.", "lm_head.")):
                        logger.warning(
                            f"Loaded thinker weight {name} not found in text-only params"
                        )
                    else:
                        pass


EntryClass = Qwen3OmniThinkerForCausalLM
