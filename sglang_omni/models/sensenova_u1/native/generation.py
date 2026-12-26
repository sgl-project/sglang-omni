# SPDX-License-Identifier: Apache-2.0
"""Execute native SenseNova image generation."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.distributed.group_coordinator import GroupCoordinator
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency import (
    LAYERWISE_OFFLOAD,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    LayerwiseOffloadManager,
    is_layerwise_offloaded_module,
    is_offload_placeholder,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload_components import (
    RESIDENCY_LIFETIME_FORWARD,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.sensenova_u1.native.cache_dit import (
    SenseNovaCacheDit,
    guidance_branch_count,
    spans_multiple_devices,
)
from sglang_omni.models.sensenova_u1.native.generation_graph import (
    GraphGenerationBlocks,
)
from sglang_omni.models.sensenova_u1.native.options import (
    DEFAULT_CFG_INTERVAL,
    DEFAULT_CFG_NORM,
    DEFAULT_ENABLE_TIMESTEP_SHIFT,
    DEFAULT_T_EPS,
    DEFAULT_THINK_MODE,
    DEFAULT_TIMESTEP_SHIFT,
    SENSENOVA_U1_REQUEST_EXTRA_KEY,
    ClassifierFreeGuidanceNormalization,
)
from sglang_omni.vendor.sensenova_u1.image_edit import it2i_generate
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import Qwen3Model


def estimate_additional_layer_weight_bytes(
    offload_manager: LayerwiseOffloadManager,
) -> int:
    """Bound the decoder weights still to be loaded after the budget snapshot."""
    layer_weight_bytes = [0] * offload_manager.num_layers
    loaded_weight_bytes = 0
    layer_path_length = len(offload_manager.layers_attr_str) + 1
    for weight_name, host_weight in offload_manager.iter_cpu_weights():
        layer_index = int(weight_name[layer_path_length:].partition(".")[0])
        layer_weight_bytes[layer_index] += host_weight.nbytes
        if not is_offload_placeholder(
            offload_manager.get_target_with_name(weight_name)
        ):
            loaded_weight_bytes += host_weight.nbytes
        else:
            pass

    # note (Wes): The current group and the next prefetched group can overlap.
    max_live_layers = 2 * offload_manager.prefetch_size
    if offload_manager.residency_lifetime == RESIDENCY_LIFETIME_FORWARD:
        max_live_layers += offload_manager.resident_layers
    else:
        pass
    peak_weight_bytes = sum(sorted(layer_weight_bytes, reverse=True)[:max_live_layers])
    return max(0, peak_weight_bytes - loaded_weight_bytes)


@dataclass(frozen=True)
class SenseNovaU1GenerationOptions:
    cfg_norm: ClassifierFreeGuidanceNormalization
    timestep_shift: float
    enable_timestep_shift: bool
    cfg_interval: tuple[float, float]
    t_eps: float
    think_mode: bool

    @classmethod
    def from_batch(cls, batch: Req) -> SenseNovaU1GenerationOptions:
        generation_extra = batch.extra.get(SENSENOVA_U1_REQUEST_EXTRA_KEY, {})
        return cls(
            cfg_norm=generation_extra.get("cfg_norm", DEFAULT_CFG_NORM),
            timestep_shift=float(
                generation_extra.get("timestep_shift", DEFAULT_TIMESTEP_SHIFT)
            ),
            enable_timestep_shift=bool(
                generation_extra.get(
                    "enable_timestep_shift", DEFAULT_ENABLE_TIMESTEP_SHIFT
                )
            ),
            cfg_interval=tuple(
                generation_extra.get("cfg_interval", DEFAULT_CFG_INTERVAL)
            ),
            t_eps=float(generation_extra.get("t_eps", DEFAULT_T_EPS)),
            think_mode=bool(generation_extra.get("think_mode", DEFAULT_THINK_MODE)),
        )


class SenseNovaU1GenerationStage(PipelineStage):
    def __init__(
        self,
        model: NEOChatModel,
        tokenizer: PreTrainedTokenizerBase,
        *,
        tp_group: GroupCoordinator | None = None,
        enable_breakable_cuda_graph: bool = False,
    ) -> None:
        super().__init__()
        self.model: NEOChatModel = model
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.tp_group: GroupCoordinator | None = tp_group
        self.cache_dit: SenseNovaCacheDit = SenseNovaCacheDit(
            tp_group=tp_group.device_group if tp_group is not None else None
        )
        self.enable_breakable_cuda_graph: bool = enable_breakable_cuda_graph
        self.graph_blocks: GraphGenerationBlocks | None = None

    @property
    def role_affinity(self) -> RoleType:
        return RoleType.DENOISER

    def component_uses(
        self, server_args: ServerArgs, stage_name: str | None = None
    ) -> list[ComponentUse]:
        if server_args.residency_mode("model") == LAYERWISE_OFFLOAD:
            return [
                ComponentUse(self._component_stage_name(stage_name), "model")
            ]  # noqa: leading-underscore  # upstream spelling
        else:
            return []

    @contextmanager
    def use_generation_graph(self, batch: Req) -> Iterator[None]:
        """Bind the graph view only for the current text-to-image request."""
        decoder = self.model.language_model.model
        if (
            not self.enable_breakable_cuda_graph
            or (self.graph_blocks is None and not batch.is_warmup)
            or not current_platform.is_cuda()
            or self.tp_group is not None
            or self.cache_dit.active_key is not None
            or type(decoder) is not Qwen3Model
            or is_layerwise_offloaded_module(self.model)
            or spans_multiple_devices(decoder)
        ):
            yield
        else:
            if self.graph_blocks is None:
                self.graph_blocks = GraphGenerationBlocks(decoder)
                decoder.release_cuda_graphs = self.graph_blocks.release_cuda_graphs
            else:
                pass
            self.graph_blocks.should_capture = batch.is_warmup
            decoder.set_generation_blocks(self.graph_blocks)
            try:
                yield
            finally:
                decoder.set_generation_blocks(None)

    def drop_breakable_cuda_graphs(self, reason: str) -> None:
        if self.graph_blocks is None:
            pass
        else:
            self.graph_blocks.release_cuda_graphs(reason)

    def forward(self, batch: Req, server_args: ServerArgs) -> OutputBatch:
        generation_options = SenseNovaU1GenerationOptions.from_batch(batch)
        if int(batch.num_outputs_per_prompt) != 1:
            raise ValueError(
                "SenseNova-U1 expects output expansion before generation; "
                f"got num_outputs_per_prompt={batch.num_outputs_per_prompt}."
            )
        else:
            pass
        prompt_list = batch.prompt if isinstance(batch.prompt, list) else [batch.prompt]
        prompt_count = len(prompt_list)
        if prompt_count == 0:
            raise ValueError(
                "SenseNova-U1 dynamic batch must contain at least one prompt"
            )
        else:
            pass
        if prompt_count > 1 and generation_options.think_mode:
            raise ValueError(
                "SenseNova-U1 dynamic batching does not support think_mode"
            )
        else:
            pass

        dynamic_seeds = batch.extra.get("dynamic_batch_seeds")
        if dynamic_seeds is None:
            dynamic_seeds = batch.seed if isinstance(batch.seed, list) else [batch.seed]
        elif not isinstance(dynamic_seeds, list):
            dynamic_seeds = [dynamic_seeds]
        else:
            pass
        seeds = []
        for seed in dynamic_seeds:
            if isinstance(seed, list):
                if len(seed) != 1:
                    raise ValueError(
                        "SenseNova-U1 dynamic batching requires one seed per request"
                    )
                else:
                    pass
                seed = seed[0]
            else:
                pass
            seeds.append(int(seed))
        if len(seeds) != prompt_count:
            raise ValueError(
                "SenseNova-U1 dynamic batch requires one seed per prompt; "
                f"got {len(seeds)} seeds for {prompt_count} prompts"
            )
        else:
            pass
        seed = seeds[0] if prompt_count == 1 else seeds

        edit_options = (
            batch.extra[SENSENOVA_U1_REQUEST_EXTRA_KEY] if batch.image_path else None
        )
        self.cache_dit.prepare(
            self.model.language_model.model,
            batch,
            branch_count=guidance_branch_count(
                is_edit=edit_options is not None,
                cfg_scale=float(batch.guidance_scale),
                img_cfg_scale=(
                    1.0 if edit_options is None else edit_options["img_cfg_scale"]
                ),
            ),
            cfg_interval=generation_options.cfg_interval,
        )
        if edit_options is not None:
            model_device = self.model.device
            device_module = torch.get_device_module(model_device)
            free_memory_bytes, _ = device_module.mem_get_info(model_device)
            reusable_memory_bytes = device_module.memory_reserved(
                model_device
            ) - device_module.memory_allocated(model_device)
            memory_budget_bytes = free_memory_bytes + reusable_memory_bytes
            if self.tp_group is not None:
                # note (Wes): If one rank rejects the edit alone, its peers block in the decoder's all-reduce.
                group_budget_bytes = torch.tensor(
                    memory_budget_bytes, dtype=torch.int64, device="cpu"
                )
                torch.distributed.all_reduce(
                    group_budget_bytes,
                    op=torch.distributed.ReduceOp.MIN,
                    group=self.tp_group.cpu_group,
                )
                memory_budget_bytes = int(group_budget_bytes.item())
            elif is_layerwise_offloaded_module(self.model):
                (offload_manager,) = self.model.layerwise_offload_managers
                memory_budget_bytes -= estimate_additional_layer_weight_bytes(
                    offload_manager
                )
            else:
                pass
            with self.progress_bar(
                range(int(batch.num_inference_steps)), batch=batch
            ) as steps:
                generation_result = it2i_generate(
                    self.model,
                    self.tokenizer,
                    batch.prompt,
                    batch.condition_image,
                    image_size=(int(batch.width), int(batch.height)),
                    num_steps=int(batch.num_inference_steps),
                    steps=steps,
                    cfg_scale=float(batch.guidance_scale),
                    img_cfg_scale=edit_options["img_cfg_scale"],
                    seed=seeds[0],
                    timestep_shift=generation_options.timestep_shift,
                    t_eps=generation_options.t_eps,
                    memory_budget_bytes=memory_budget_bytes,
                )
        else:
            with self.use_generation_graph(batch):
                generation_result = self.model.t2i_generate(
                    self.tokenizer,
                    batch.prompt,
                    image_size=(int(batch.width), int(batch.height)),
                    cfg_scale=float(batch.guidance_scale),
                    cfg_norm=generation_options.cfg_norm,
                    timestep_shift=generation_options.timestep_shift,
                    enable_timestep_shift=generation_options.enable_timestep_shift,
                    cfg_interval=generation_options.cfg_interval,
                    num_steps=int(batch.num_inference_steps),
                    batch_size=prompt_count,
                    t_eps=generation_options.t_eps,
                    think_mode=generation_options.think_mode,
                    seed=seed,
                )
        think_text = None
        if generation_options.think_mode:
            image_tensors, think_text = generation_result
        else:
            image_tensors = generation_result

        image_tensors = ((image_tensors.float() + 1.0) * 0.5).clamp(0, 1)
        output_images = [image.contiguous() for image in image_tensors]
        usage = {"think_text": think_text} if think_text is not None else None
        return OutputBatch(
            output=output_images,
            metrics=batch.metrics,
            usage=usage,
        )
