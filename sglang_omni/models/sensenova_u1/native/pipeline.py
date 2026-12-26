# SPDX-License-Identifier: Apache-2.0
"""Compose the SenseNova generation and editing pipeline."""
from __future__ import annotations

import logging
import os
from contextlib import ExitStack

import torch
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed import get_tp_group
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import maybe_download_lora
from sglang.srt.utils import is_xpu
from torch.distributed import collective_utils
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.sensenova_u1.native.cache_dit import check_compute_blocks
from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.image_edit import SenseNovaU1InputStage
from sglang_omni.models.sensenova_u1.native.loader import (
    ColumnParallelProjection,
    RowParallelProjection,
    load_model_and_tokenizer,
)
from sglang_omni.models.sensenova_u1.native.pipeline_config import check_lora_support

logger = logging.getLogger(__name__)
TENSOR_PARALLEL_PROJECTIONS = (ColumnParallelProjection, RowParallelProjection)


def tensor_parallel_lora_output(
    module: BaseLayerWithLoRA,
    inputs: tuple[torch.Tensor],
    output: torch.Tensor | tuple[torch.Tensor, torch.Tensor | None],
) -> torch.Tensor:
    """Keep SenseNova's tensor return contract in a PyTorch forward hook."""
    return output[0] if isinstance(output, tuple) else output


class SenseNovaU1Pipeline(LoRAPipeline):
    pipeline_name: str = "SenseNovaU1Pipeline"
    _required_config_modules: list[str] = []

    def load_modules(
        self,
        server_args: ServerArgs,
        loaded_modules: (
            dict[str, torch.nn.Module | PreTrainedTokenizerBase] | None
        ) = None,
    ) -> dict[str, torch.nn.Module | PreTrainedTokenizerBase]:
        # Expandable segments lose the XPU device once a spanned backbone is resident.
        if (
            not {"PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"} & os.environ.keys()
            and not is_xpu()
            and not current_platform.is_npu()
        ):
            # note (Richard Wang): Edit prefix attention buffers change size per query and fragment fixed segments.
            torch._C._accelerator_setAllocatorSettings(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
                "expandable_segments:True"
            )
        else:
            pass
        if loaded_modules is not None and {"model", "tokenizer"} <= set(loaded_modules):
            return loaded_modules
        else:
            pass

        modules = load_model_and_tokenizer(self.model_path, server_args)
        logger.info(f"Loaded SenseNova-U1 model from {self.model_path}")
        check_compute_blocks(
            envs.SGLANG_CACHE_DIT_FN,
            envs.SGLANG_CACHE_DIT_BN,
            modules["model"].config.llm_config.num_hidden_layers,
        )
        return modules

    def is_target_layer(self, module_name: str) -> bool:
        # note (Wes): A short filter like q_proj must leave the edit prefix projections unwrapped for memory estimation.
        return "_mot_gen" in module_name and super().is_target_layer(module_name)

    def convert_to_lora_layers(self, snapshot_base: bool = True) -> None:
        check_lora_support(self.server_args)
        if self.lora_initialized:
            return
        else:
            # note (Wes): Stages already hold the model, so rename it for LoRAPipeline without registering it twice.
            self.modules = self.modules.copy()
            self.modules["transformer"] = self.modules.pop("model")
            super().convert_to_lora_layers(snapshot_base=snapshot_base)
        for layer in self.lora_layers.values():
            if isinstance(layer.base_layer, TENSOR_PARALLEL_PROJECTIONS):
                # note (Wes): Dynamic TP LoRA returns (output, None) because these projections use skip_bias_add=False.
                layer.register_forward_hook(tensor_parallel_lora_output)
            else:
                pass

    def load_lora_adapter(
        self,
        lora_path: str,
        lora_nickname: str,
        rank: int,
        weight_name: str | None = None,
        lora_alpha: int | None = None,
    ) -> None:
        cpu_group = get_tp_group().cpu_group if self.server_args.tp_size > 1 else None
        if cpu_group is None:
            local_path = lora_path
            loader_rank = rank
        else:

            def resolve_path() -> str:
                if weight_name is None and lora_path == self.server_args.lora_path:
                    filename = self.server_args.lora_weight_name
                else:
                    filename = weight_name
                try:
                    return maybe_download_lora(lora_path, weight_name=filename)
                except Exception as error:
                    # note (Wes): Download exceptions can carry objects that cannot be broadcast.
                    raise RuntimeError(
                        f"Cannot resolve SenseNova LoRA {lora_path}: {error}"
                    ) from error

            local_path = collective_utils.broadcast(resolve_path, pg=cpu_group)
            weight_name = None
            # note (Wes): Use the 1.0.0 nonzero-rank path so a missing file can only fail after the barrier.
            loader_rank = max(rank, 1)

        # note (Wes): LoRAPipeline caches the adapter before we can check its normalized projections.
        with ExitStack() as rollback:
            for cache in (
                self.lora_adapters,
                self.loaded_adapter_paths,
                self.loaded_adapter_files,
                self.loaded_adapter_configs,
                self.loaded_adapter_fingerprints,
                self.loaded_adapter_alphas,
            ):
                if lora_nickname in cache:
                    rollback.callback(
                        cache.update, {lora_nickname: cache[lora_nickname]}
                    )
                else:
                    rollback.callback(cache.pop, lora_nickname, None)

            failure = None
            try:
                super().load_lora_adapter(
                    local_path, lora_nickname, loader_rank, weight_name, lora_alpha
                )
                self.validate_lora_adapter(lora_path, lora_nickname)
            except Exception as error:
                if cpu_group is None:
                    raise
                else:
                    failure = error

            if cpu_group is not None:
                # note (Wes): Share only text so a worker-local exception cannot break the collective.
                local_error = f"rank {rank}: {failure}" if failure is not None else None
                errors = collective_utils.all_gather(local_error, pg=cpu_group)
                if message := next(filter(None, errors), None):
                    raise RuntimeError(
                        f"SenseNova LoRA load failed on {message}"
                    ) from failure
                else:
                    self.loaded_adapter_paths[lora_nickname] = lora_path
            else:
                pass
            rollback.pop_all()

    def validate_lora_adapter(self, lora_path: str, lora_nickname: str) -> None:
        adapter = self.lora_adapters[lora_nickname]
        projections = {name.rpartition(".")[0] for name in adapter}
        selected = {name for name in projections if self.is_target_layer(name)}
        if selected.isdisjoint(self.lora_layers):
            raise ValueError(
                f"SenseNova LoRA {lora_path} matched no selected projection. "
                "Check the adapter checkpoint and lora_target_modules."
            )
        elif unknown := selected.difference(self.lora_layers):
            raise ValueError(
                f"SenseNova LoRA {lora_path} targets an unknown generation projection {min(unknown)}."
            )
        elif ignored := {name for name in projections if "_mot_gen" not in name}:
            logger.warning(
                f"SenseNova LoRA {lora_path} ignores {len(ignored)} non-generation projections such as {min(ignored)}."
            )
        else:
            pass
        for module_path in sorted(selected):
            # note (Wes): Validate full dimensions before TP slicing can discard extra rows or columns.
            layer = self.lora_layers[module_path].base_layer
            if isinstance(layer, TENSOR_PARALLEL_PROJECTIONS):
                input_size, output_size = layer.input_size, layer.output_size
            else:
                assert isinstance(layer, torch.nn.Linear)
                input_size, output_size = layer.in_features, layer.out_features

            lora_a = adapter.get(f"{module_path}.lora_A")
            lora_b = adapter.get(f"{module_path}.lora_B")
            alpha = adapter.get(f"{module_path}.alpha")
            output_offset = adapter.get(f"{module_path}.lora_output_offset")
            if lora_a is None or lora_b is None:
                reason = "requires both A and B"
            elif alpha is not None and alpha.numel() != 1:
                reason = "requires a scalar alpha"
            elif (
                lora_a.ndim != 2
                or lora_a.shape[0] == 0
                or lora_a.shape[1] != input_size
                or lora_b.shape != (output_size, lora_a.shape[0])
            ):
                reason = (
                    f"has incompatible shapes A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}. "
                    f"Expected A=(rank, {input_size}), B=({output_size}, rank) with rank > 0"
                )
            elif not lora_a.is_floating_point() or lora_a.dtype != lora_b.dtype:
                reason = f"requires floating-point A and B of one dtype, got {lora_a.dtype} and {lora_b.dtype}"
            elif output_offset is not None and output_offset.shape != (output_size,):
                reason = f"has output offset shape {tuple(output_offset.shape)}, expected ({output_size},)"
            else:
                continue
            raise ValueError(f"SenseNova LoRA {lora_path} at {module_path} {reason}.")

    def create_pipeline_stages(self, server_args: ServerArgs) -> None:
        self.add_stage(SenseNovaU1InputStage())
        self.add_stage(
            SenseNovaU1GenerationStage(
                model=self.get_module("model"),
                tokenizer=self.get_module("tokenizer"),
                tp_group=get_tp_group() if server_args.tp_size > 1 else None,
            ),
            "sensenova_u1_generation_stage",
        )
