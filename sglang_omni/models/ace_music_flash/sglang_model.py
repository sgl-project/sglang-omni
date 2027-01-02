# SPDX-License-Identifier: Apache-2.0
"""SGLang Qwen3.5 backbone with ACE's recurrent loop and boundary injection."""

import json
import math
import re
from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as functional
from safetensors.torch import load_file
from sglang.srt.configs.qwen3_5 import Qwen3_5Config, Qwen3_5TextConfig
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5LinearDecoderLayer,
)
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.runtime_context import get_model

from sglang_omni.models.ace_music_flash.constants import MODEL_ARCHITECTURE
from sglang_omni.models.ace_music_flash.loop import (
    LOOP_CORE_LAYERS,
    LOOP_PHYSICAL_LAYERS,
    LOOP_PRELUDE_LAYERS,
    expand_layer_types,
    logical_layer_layout,
)

LAYER_WEIGHT_PATTERN = re.compile(
    r"^(?P<prefix>model\.language_model\.layers\.)(?P<index>\d+)(?P<suffix>\..+)$"
)
EXPECTED_LOOP_LAYOUT = [8, 8, 8]


class AceMusicFlashTextForCausalLM(Qwen3_5ForCausalLM):
    """Qwen3.5 text model that shares physical weights across logical loop visits."""

    def __init__(
        self,
        config: Qwen3_5TextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, quant_config, prefix)
        model_path = Path(get_model().model_path)
        loop_config_path = model_path / "loop" / "config.json"
        loop_weights_path = model_path / "loop" / "weights.safetensors"
        if not loop_config_path.is_file() or not loop_weights_path.is_file():
            raise FileNotFoundError(
                f"ACE loop files are required under {model_path / 'loop'}"
            )
        else:
            pass
        loop_config = json.loads(loop_config_path.read_text(encoding="utf-8"))
        if loop_config.get("layout") != EXPECTED_LOOP_LAYOUT:
            raise ValueError(
                f"ACE checkpoint loop layout must be {EXPECTED_LOOP_LAYOUT}, "
                f"got {loop_config.get('layout')}"
            )
        else:
            pass
        self.loop_depth = int(loop_config["depth"])
        self.logical_layout = logical_layer_layout(self.loop_depth)
        self.first_occurrence = {
            physical: self.logical_layout.index(physical)
            for physical in range(LOOP_PHYSICAL_LAYERS)
        }
        if len(self.layers) != len(self.logical_layout):
            raise ValueError(
                f"ACE expanded config has {len(self.layers)} layers, expected "
                f"{len(self.logical_layout)} for depth {self.loop_depth}"
            )
        else:
            pass
        for logical_index, physical_index in enumerate(self.logical_layout):
            canonical_index = self.first_occurrence[physical_index]
            if logical_index == canonical_index:
                pass
            else:
                source_layer = self.layers[canonical_index]
                target_layer = self.layers[logical_index]
                for parameter_name, parameter in source_layer.named_parameters(
                    remove_duplicate=False
                ):
                    parent_name, _, attribute_name = parameter_name.rpartition(".")
                    parent = (
                        target_layer.get_submodule(parent_name)
                        if parent_name
                        else target_layer
                    )
                    parent.register_parameter(attribute_name, parameter)
                # GDN caches a view of the convolution weight at construction.
                if isinstance(target_layer, Qwen3_5LinearDecoderLayer):
                    linear_attention = target_layer.linear_attn
                    linear_attention.attn.refresh_conv_weights(
                        linear_attention.conv1d.weight
                    )
                else:
                    pass
                for module_name, source_module in source_layer.named_modules():
                    if isinstance(source_module, GemmaRMSNorm):
                        target_module = target_layer.get_submodule(module_name)
                        target_module.gemma_weight = source_module.gemma_weight
                    else:
                        pass

        embedding_weight = self.embed_tokens.weight
        device = embedding_weight.device
        dtype = embedding_weight.dtype
        hidden_size = int(config.hidden_size)
        loop_weights = load_file(str(loop_weights_path), device="cpu")
        expected_keys = {"projection.weight", "log_a", "dt_bias"}
        if set(loop_weights) != expected_keys:
            raise ValueError(
                f"ACE loop checkpoint keys must be {sorted(expected_keys)}, "
                f"got {sorted(loop_weights)}"
            )
        else:
            pass
        projection_weight = loop_weights["projection.weight"]
        log_a = loop_weights["log_a"]
        dt_bias = loop_weights["dt_bias"]
        if (
            tuple(projection_weight.shape) != (hidden_size, hidden_size)
            or tuple(log_a.shape) != (hidden_size,)
            or tuple(dt_bias.shape) != (hidden_size,)
        ):
            raise ValueError(
                f"ACE loop tensor shapes do not match hidden_size={hidden_size}: "
                f"projection={tuple(projection_weight.shape)}, log_a={tuple(log_a.shape)}, "
                f"dt_bias={tuple(dt_bias.shape)}"
            )
        else:
            pass
        if not all(
            bool(torch.isfinite(value).all()) for value in loop_weights.values()
        ):
            raise ValueError(
                f"ACE loop checkpoint contains non-finite values: {loop_weights_path}"
            )
        else:
            pass
        step = functional.softplus(dt_bias.float())
        decay = torch.exp(-step * log_a.float().exp()).to(device=device, dtype=dtype)
        projection = projection_weight.to(device=device, dtype=dtype)
        scaled_projection = (projection.float() * step.to(device=device)[:, None]).to(
            dtype=dtype
        )
        context_length = int(get_model().context_length)
        generator = torch.Generator(device=device).manual_seed(42)
        initial_state = torch.randn(
            (context_length, hidden_size),
            dtype=dtype,
            device=device,
            generator=generator,
        ) / math.sqrt(hidden_size)
        epsilon_value = loop_config.get("ortho_eps")
        self.loop_epsilon = (
            float(epsilon_value) if loop_config.get("injection") == "orthoinj" else None
        )
        decayed_initial_state = (initial_state.float() * decay.float()).to(dtype=dtype)
        self.register_buffer("loop_projection", scaled_projection, persistent=False)
        self.register_buffer("loop_decay", decay, persistent=False)
        self.register_buffer(
            "decayed_initial_state", decayed_initial_state, persistent=False
        )
        self.loop_write: torch.Tensor | None = None
        self.loop_anchor: torch.Tensor | None = None
        self.loop_denominator: torch.Tensor | None = None
        first_boundary = self.layers[LOOP_PRELUDE_LAYERS]
        first_boundary.register_forward_pre_hook(
            self.inject_initial_boundary, with_kwargs=True
        )
        for visit in range(1, self.loop_depth):
            layer_index = LOOP_PRELUDE_LAYERS + visit * LOOP_CORE_LAYERS
            self.layers[layer_index].register_forward_pre_hook(
                self.inject_recurrent_boundary, with_kwargs=True
            )

    def inject_initial_boundary(
        self,
        layer: torch.nn.Module,
        arguments: tuple[torch.Tensor, ...],
        keyword_arguments: dict[str, torch.Tensor | ForwardBatch | None],
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor | ForwardBatch | None]]:
        if layer is not self.layers[LOOP_PRELUDE_LAYERS]:
            raise RuntimeError(
                "ACE initial loop hook was attached to an unexpected layer"
            )
        else:
            pass
        if arguments:
            raise RuntimeError(
                "ACE loop hooks require keyword-only SGLang layer inputs"
            )
        else:
            pass
        positions = keyword_arguments["positions"]
        hidden_states = keyword_arguments["hidden_states"]
        forward_batch = keyword_arguments["forward_batch"]
        if (
            not isinstance(positions, torch.Tensor)
            or not isinstance(hidden_states, torch.Tensor)
            or not isinstance(forward_batch, ForwardBatch)
        ):
            raise TypeError("ACE loop hook received invalid SGLang layer inputs")
        else:
            pass
        token_positions = positions[0] if positions.ndim == 2 else positions
        complete_hidden_states = residual_batch.fold(hidden_states, forward_batch)
        write = functional.linear(complete_hidden_states, self.loop_projection)
        self.loop_write = write
        if self.loop_epsilon is None:
            self.loop_anchor = None
            self.loop_denominator = None
            injected = self.decayed_initial_state[token_positions] + write
        else:
            anchor = write.float()
            denominator = anchor.square().sum(dim=-1, keepdim=True) + self.loop_epsilon
            retained = self.decayed_initial_state[token_positions].float()
            coefficient = (retained * anchor).sum(dim=-1, keepdim=True) / denominator
            injected = (retained - coefficient * anchor).to(write.dtype) + write
            self.loop_anchor = anchor
            self.loop_denominator = denominator
        keyword_arguments["hidden_states"] = residual_batch.set_written(
            injected, forward_batch
        )
        if self.loop_depth == 1:
            self.clear_loop_state()
        else:
            pass
        return arguments, keyword_arguments

    def inject_recurrent_boundary(
        self,
        layer: torch.nn.Module,
        arguments: tuple[torch.Tensor, ...],
        keyword_arguments: dict[str, torch.Tensor | ForwardBatch | None],
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, torch.Tensor | ForwardBatch | None]]:
        if arguments:
            raise RuntimeError(
                "ACE loop hooks require keyword-only SGLang layer inputs"
            )
        else:
            pass
        positions = keyword_arguments["positions"]
        hidden_states = keyword_arguments["hidden_states"]
        forward_batch = keyword_arguments["forward_batch"]
        if (
            not isinstance(positions, torch.Tensor)
            or not isinstance(hidden_states, torch.Tensor)
            or not isinstance(forward_batch, ForwardBatch)
        ):
            raise TypeError("ACE loop hook received invalid SGLang layer inputs")
        else:
            pass
        complete_hidden_states = residual_batch.fold(hidden_states, forward_batch)
        if self.loop_write is None:
            raise RuntimeError("ACE recurrent loop state was not initialized")
        elif self.loop_epsilon is not None and (
            self.loop_anchor is None or self.loop_denominator is None
        ):
            raise RuntimeError("ACE orthogonal loop state was not initialized")
        else:
            pass
        if self.loop_epsilon is None:
            injected = complete_hidden_states * self.loop_decay + self.loop_write
        else:
            anchor = self.loop_anchor
            denominator = self.loop_denominator
            if anchor is None or denominator is None:
                raise RuntimeError("ACE orthogonal loop state was not initialized")
            else:
                pass
            retained = (complete_hidden_states * self.loop_decay).float()
            coefficient = (retained * anchor).sum(dim=-1, keepdim=True) / denominator
            injected = (retained - coefficient * anchor).to(
                complete_hidden_states.dtype
            )
            injected = injected + self.loop_write
        keyword_arguments["hidden_states"] = residual_batch.set_written(
            injected, forward_batch
        )
        final_boundary = LOOP_PRELUDE_LAYERS + (self.loop_depth - 1) * LOOP_CORE_LAYERS
        if layer.layer_id == final_boundary:
            self.clear_loop_state()
        else:
            pass
        return arguments, keyword_arguments

    def clear_loop_state(self) -> None:
        self.loop_write = None
        self.loop_anchor = None
        self.loop_denominator = None


class AceMusicFlashForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """ACE-Music-V1-Flash Qwen3.5 model with its learned repeated-layer loop."""

    def __init__(
        self,
        config: Qwen3_5Config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        config.language_model_only = True
        text_config = config.text_config
        loop_config_path = Path(get_model().model_path) / "loop" / "config.json"
        if not loop_config_path.is_file():
            raise FileNotFoundError(
                f"ACE loop configuration does not exist: {loop_config_path}"
            )
        else:
            pass
        loop_config = json.loads(loop_config_path.read_text(encoding="utf-8"))
        if loop_config.get("layout") != EXPECTED_LOOP_LAYOUT:
            raise ValueError(
                f"ACE checkpoint loop layout must be {EXPECTED_LOOP_LAYOUT}, "
                f"got {loop_config.get('layout')}"
            )
        else:
            pass
        depth = int(loop_config["depth"])
        layout = logical_layer_layout(depth)
        if text_config.num_hidden_layers not in (
            LOOP_PHYSICAL_LAYERS,
            len(layout),
        ):
            raise ValueError(
                f"ACE model requires {LOOP_PHYSICAL_LAYERS} physical or "
                f"{len(layout)} expanded Qwen3.5 layers, "
                f"got {text_config.num_hidden_layers}"
            )
        else:
            pass
        configured_layer_types = tuple(text_config.layers_block_type)
        if len(configured_layer_types) == LOOP_PHYSICAL_LAYERS:
            physical_layer_types = configured_layer_types
        elif len(configured_layer_types) == len(layout):
            physical_layer_types = tuple(
                configured_layer_types[layout.index(index)]
                for index in range(LOOP_PHYSICAL_LAYERS)
            )
        else:
            raise ValueError(
                f"ACE model requires {LOOP_PHYSICAL_LAYERS} physical or "
                f"{len(layout)} expanded layer types, got {len(configured_layer_types)}"
            )
        logical_layer_types = expand_layer_types(list(physical_layer_types), depth)
        if (
            len(configured_layer_types) == len(layout)
            and list(configured_layer_types) != logical_layer_types
        ):
            raise ValueError(
                "ACE expanded Qwen3.5 layer types do not match the loop layout"
            )
        else:
            pass
        text_config.num_hidden_layers = len(layout)
        text_config.layer_types = logical_layer_types
        super().__init__(
            config,
            quant_config,
            prefix,
            language_model_cls=AceMusicFlashTextForCausalLM,
        )
        self.loop_depth = depth
        self.logical_layout = layout

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        first_occurrence = {
            physical: self.logical_layout.index(physical)
            for physical in range(LOOP_PHYSICAL_LAYERS)
        }

        def remap_physical_layers() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                match = LAYER_WEIGHT_PATTERN.fullmatch(name)
                if match is None:
                    yield name, tensor
                else:
                    physical_index = int(match.group("index"))
                    yield (
                        f"{match.group('prefix')}{first_occurrence[physical_index]}"
                        f"{match.group('suffix')}",
                        tensor,
                    )

        return super().load_weights(remap_physical_layers())


EntryClass = AceMusicFlashForConditionalGeneration


def register_ace_music_flash_model() -> None:
    ModelRegistry.models[MODEL_ARCHITECTURE] = AceMusicFlashForConditionalGeneration
