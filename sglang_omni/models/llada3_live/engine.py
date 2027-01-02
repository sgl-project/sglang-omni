# SPDX-License-Identifier: Apache-2.0
"""SGLang AR inference over a retained streaming session."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.models.bailing_moe_v3 import BailingMoeV3ForCausalLM
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from torch import nn
from transformers import AutoConfig

from sglang_omni.admission import REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.model_runner.sglang_model_runner import filter_weights_by_prefix
from sglang_omni.models.llada3_live.adapter import LiveAdapter
from sglang_omni.models.llada3_live.config import (
    CONTEXT_LENGTH,
    PREFILL_CUDA_GRAPH_TOKEN_COUNTS,
    component_path,
)
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import GenerationDefaults, TtsEngineBuilder
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import (
    SGLangARRequestData,
    session_prefill_rows,
)
from sglang_omni.scheduling.types import SchedulerRequest


class LiveConfig(BailingHybridConfig):
    model_type = "llada3_live"

    def __init__(
        self,
        thinker_config: dict[str, dict[str, object]] | None = None,
        **kwargs: object,
    ) -> None:
        text = dict(thinker_config["text_config"]) if thinker_config else {}
        for name in ("auto_map", "architectures", "model_type", "self_spec_config"):
            text.pop(name, None)
        kwargs.pop("auto_map", None)
        kwargs.update(text)
        # note (SolarisAdams): SRT chooses the MLA cache layout before Omni applies the stage override.
        kwargs["architectures"] = ["BailingMoeV3ForCausalLM"]
        super().__init__(**kwargs)
        self.text_config = BailingHybridConfig(**text)

    def get_text_config(self, **kwargs: bool) -> BailingHybridConfig:
        return getattr(self, "text_config", self)


class LiveBackbone(BailingMoeV3ForCausalLM):
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors: PPProxyTensors | None = None,
        omni_prefill_rids: list[str] | None = None,
    ) -> LogitsProcessorOutput | PPProxyTensors | torch.Tensor:
        return super().forward(
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]], is_nextn: bool = False
    ) -> set[str]:
        loaded = super().load_weights(
            filter_weights_by_prefix(weights, "thinker.language_model."),
            is_nextn=is_nextn,
        )
        if not loaded:
            raise ValueError("No Thinker language backbone in the checkpoint")
        else:
            return loaded


class LiveRunner(ModelRunner):
    def __init__(
        self,
        worker: ModelWorker,
        processor: SGLangOutputProcessor,
        adapter: LiveAdapter,
    ) -> None:
        super().__init__(worker, processor)
        self.adapter = adapter

    def before_prefill(
        self,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        rows = [
            session_prefill_rows(
                request.omni_data,
                self.model.get_input_embeddings(),
                forward_batch.input_ids.device,
                prefix_len=forward_batch.extend_prefix_lens_cpu[i],
                extend_len=schedule_batch.extend_lens[i],
            )
            for i, request in enumerate(schedule_batch.reqs)
        ]
        attach_omni_prefill_inputs(forward_batch, OmniPrefillInputs(torch.cat(rows)))

    def process_sampling_logits(
        self, logits: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        scores = logits.next_token_logits
        scores[:, self.adapter.valid_tokens :] = -torch.inf
        scores[:, self.adapter.mask_token] = -torch.inf
        for i, request in enumerate(requests):
            forced = request.data.model_inputs["forced"]
            if forced is not None:
                scores[i].fill_(-torch.inf)
                scores[i, forced] = 0
                continue
            else:
                call = self.adapter.calls[request.data.model_inputs["owner"]]
            if "speak_probability" not in request.data.model_inputs:
                state_logits = scores[i].index_select(0, self.adapter.state_ids).float()
                request.data.model_inputs["speak_probability"] = state_logits.softmax(
                    0
                )[:2].sum()
            else:
                pass
            generated = request.data.req.output_ids
            if self.adapter.protocol.close_block(
                scores[i], generated, bool(call.tags.depth)
            ):
                continue
            elif call.penalty != 1 or call.sampling["temperature"] > 0:
                self.adapter.protocol.sample_speech(
                    scores[i],
                    self.adapter.control_mask[: scores.shape[1]],
                    generated,
                    call.recent_words,
                    bool(call.tags.depth),
                    call.penalty,
                )
            else:
                pass


class ThinkerBuilder(TtsEngineBuilder[SGLangARRequestData]):
    model_name = "LLaDA3.0-Live"
    model_arch_override = "BailingMoeV3ForCausalLM"
    context_length = CONTEXT_LENGTH
    supports_breakable_prefill_cuda_graph = True

    def __init__(self, max_sessions: int, tp_rank: int, nccl_port: int | None) -> None:
        self.max_sessions = max_sessions
        self.tp_rank = tp_rank
        self.nccl_port = nccl_port

    def resolve_checkpoint(self, model_path: str) -> str:
        return str(component_path(model_path, "thinker"))

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        AutoConfig.register(LiveConfig.model_type, LiveConfig, exist_ok=True)

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return dict(
            dtype=dtype,
            enable_torch_compile=False,
            attention_backend="triton",
            # note (SolarisAdams): Avoid compiling a sampling kernel on the first non-greedy call.
            sampling_backend="pytorch",
            moe_runner_backend="triton",
            enable_streaming_session=True,
            disable_radix_cache=True,
            disable_overlap_schedule=True,
            enable_priority_scheduling=True,
            disable_priority_preemption=True,
            schedule_low_priority_values_first=True,
            prefill_decode_interval=2,
            chunked_prefill_size=512,
            max_prefill_tokens=1024,
            max_running_requests=self.max_sessions
            + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV,
            max_total_tokens=self.max_sessions * CONTEXT_LENGTH,
            cuda_graph_bs_prefill=list(PREFILL_CUDA_GRAPH_TOKEN_COUNTS),
            trust_remote_code=False,
        )

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        config = resolved_view(server_args)
        if not (
            config.enable_streaming_session
            and config.disable_radix_cache
            and config.disable_overlap_schedule
        ):
            raise ValueError(
                "Duplex sessions require retained KV with radix caching and scheduling overlap disabled"
            )
        elif (
            config.max_running_requests
            < self.max_sessions + REQUEST_TO_TOKEN_SLOTS_RESERVED_FOR_RETAINED_KV
        ):
            raise ValueError(
                "Leave a request slot free in addition to the retained sessions"
            )
        else:
            pass

    def infra_kwargs(self) -> InfrastructureOptions:
        return dict(
            tp_rank=self.tp_rank,
            nccl_port=self.nccl_port,
            weight_prefix="thinker.language_model.",
            enable_prefill_input_embeds=True,
        )

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        self.adapter = LiveAdapter(
            Path(checkpoint_dir),
            device,
            not resolved_view(server_args).disable_cuda_graph,
        )

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        """Audio buffers are allocated before the KV pool."""

    def make_adapters(self, model: nn.Module) -> tuple[None, None]:
        return None, None

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> LiveRunner:
        return LiveRunner(model_worker, output_proc, self.adapter)

    def extra_scheduler_kwargs(self) -> dict[str, LiveAdapter]:
        return {"session_adapter": self.adapter}


def create_thinker(
    model_path: str,
    *,
    max_sessions: int,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    nccl_port: int | None = None,
    dtype: str = "bfloat16",
    server_args_overrides: Mapping[str, object] | None = None,
    total_gpu_memory_fraction: float | None = None,
) -> OmniScheduler:
    # note (SolarisAdams): Only model construction needs the multimodal weight filter. Do not change how later Bailing stages resolve their backbone in this process.
    architecture = ThinkerBuilder.model_arch_override
    previous = ModelRegistry.models[architecture]
    ModelRegistry.models[architecture] = LiveBackbone
    try:
        return ThinkerBuilder(max_sessions, tp_rank, nccl_port).build(
            model_path,
            device=device,
            gpu_id=gpu_id,
            dtype=dtype,
            server_args_overrides=server_args_overrides,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
        )
    finally:
        ModelRegistry.models[architecture] = previous
