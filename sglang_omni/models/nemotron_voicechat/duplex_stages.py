# SPDX-License-Identifier: Apache-2.0
"""Native linear pipeline; session lifecycle comes from the shared framework."""

from __future__ import annotations

import json
from typing import Protocol

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.server_args import ServerArgs
from transformers import AutoTokenizer

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nemotron_voicechat.ascend_backend import (
    VoiceChatAscendStreamingSession,
)
from sglang_omni.models.nemotron_voicechat.code2wav_stream import DECODE_WINDOW_FRAMES
from sglang_omni.models.nemotron_voicechat.conformer import AudioPerception
from sglang_omni.models.nemotron_voicechat.cuda_graph import GRAPH_DEVICE_TYPES
from sglang_omni.models.nemotron_voicechat.duplex_ar import (
    DuplexTalkerRunner,
    DuplexThinkerRunner,
    TalkerAdapter,
    ThinkerAdapter,
)
from sglang_omni.models.nemotron_voicechat.duplex_hooks import (
    CodecHooks,
    PerceptionHooks,
)
from sglang_omni.models.nemotron_voicechat.engine_builder import (
    NemotronVoiceChatEngineBuilder,
    NemotronVoiceChatTalkerEngineBuilder,
)
from sglang_omni.models.nemotron_voicechat.request_builders import SYSTEM_PROMPT
from sglang_omni.models.nemotron_voicechat.stages import (
    PERCEPTION_PREFIX,
    create_code2wav_executor,
    perception_config,
)
from sglang_omni.models.nemotron_voicechat.tools import (
    ToolDefinition,
    tool_system_prompt,
)
from sglang_omni.models.weight_loader import load_module, resolve_dtype
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.generation_batch_policy import CudaGraphBackend
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionAdapter
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.utils.device import resolve_concrete_device

# Retained session KV and the incoming request need separate request slots.
MAX_RUNNING_REQUESTS = 2
SESSION_KV_TOKEN_BUDGET = 16_384
REQUEST_BUILD_WORKERS = 1

EngineOverrideValue = str | int | float | bool | list[int] | list[str] | None


class OfflineRequestBuilder(Protocol):
    def __call__(self, payload: StagePayload, /) -> SGLangARRequestData: ...


class OfflineResultAdapter(Protocol):
    def __call__(self, request_data: SGLangARRequestData, /) -> StagePayload: ...


class DuplexSessionBuilderMixin:
    adapter: ARSessionAdapter
    scheduler_class = OmniScheduler
    # note (Junnan Li): an eager thinker unit leaves no room in the 80 ms frame for a second session.
    disable_cuda_graph = False

    def generation_defaults(self, *, dtype: str) -> dict[str, str | int | bool]:
        if current_platform.is_npu():
            # Ascend attention reads paged KV in the validated 128-token configuration.
            attention_backend, page_size_tokens = "ascend", 128
        else:
            # Triton supports the single-token KV pages used by streaming sessions.
            attention_backend, page_size_tokens = "triton", 1
        return {
            **super().generation_defaults(dtype=dtype),
            "enable_streaming_session": True,
            "max_running_requests": MAX_RUNNING_REQUESTS,
            "max_total_tokens": SESSION_KV_TOKEN_BUDGET,
            "attention_backend": attention_backend,
            "page_size": page_size_tokens,
            "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        super().validate_before_infrastructure(server_args)
        if current_platform.is_npu() and resolved_view(server_args).page_size == 1:
            raise ValueError(
                "VoiceChat Ascend attention requires paged KV. Set page_size to 128."
            )
        else:
            pass

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler[SGLangARRequestData],
        model_runner: DuplexThinkerRunner | DuplexTalkerRunner,
    ) -> None:
        super().post_scheduler_setup(scheduler, model_runner)
        if current_platform.is_npu():
            tree_cache = scheduler.tree_cache
            assert isinstance(tree_cache, UnifiedRadixCache)
            tree_cache.session = VoiceChatAscendStreamingSession(tree_cache)
        else:
            pass

    def extra_scheduler_kwargs(self) -> dict[str, ARSessionAdapter | int]:
        return {
            "session_adapter": self.adapter,
            "request_build_max_workers": REQUEST_BUILD_WORKERS,
        }


class ThinkerBuilder(DuplexSessionBuilderMixin, NemotronVoiceChatEngineBuilder):
    runner: DuplexThinkerRunner
    adapter: ThinkerAdapter

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> DuplexThinkerRunner:
        self.runner = DuplexThinkerRunner(model_worker, output_proc)
        return self.runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[OfflineRequestBuilder, OfflineResultAdapter]:
        request_builder, result_adapter = super().make_adapters(model)
        prompt_token_ids, pad_token_id = self.prompt_tokens()
        speech_to_text_config = json.loads((self.source / "config.json").read_text())[
            "model"
        ]["stt"]["model"]
        tokenizer = AutoTokenizer.from_pretrained(
            speech_to_text_config["pretrained_llm"]
        )
        self.adapter = ThinkerAdapter(
            self.runner,
            prompt_token_ids=prompt_token_ids,
            pad_token_id=pad_token_id,
            tokenizer=tokenizer,
            context_length=self.context_length,
        )
        return request_builder, result_adapter


class TalkerBuilder(DuplexSessionBuilderMixin, NemotronVoiceChatTalkerEngineBuilder):
    runner: DuplexTalkerRunner
    adapter: TalkerAdapter

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> DuplexTalkerRunner:
        self.runner = DuplexTalkerRunner(model_worker, output_proc)
        return self.runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[OfflineRequestBuilder, OfflineResultAdapter]:
        request_builder, result_adapter = super().make_adapters(model)
        self.adapter = TalkerAdapter(self.runner, context_length=self.context_length)
        return request_builder, result_adapter


def create_thinker(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    tool_definitions: list[ToolDefinition] | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    **overrides: EngineOverrideValue,
) -> OmniScheduler:
    """tool_definitions switches the system prompt to the checkpoint's tool-calling prompt."""
    system_prompt = (
        tool_system_prompt(tool_definitions) if tool_definitions else SYSTEM_PROMPT
    )
    return ThinkerBuilder(system_prompt=system_prompt).build(
        model_path,
        dtype=dtype,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides={**overrides, **(server_args_overrides or {})},
    )


def create_talker(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    **overrides: EngineOverrideValue,
) -> OmniScheduler:
    return TalkerBuilder().build(
        model_path,
        dtype=dtype,
        device=device,
        gpu_id=gpu_id,
        server_args_overrides={**overrides, **(server_args_overrides or {})},
    )


def create_perception(
    model_path: str,
    *,
    max_open_sessions: int,
    dtype: str = "float32",
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    concrete_device = resolve_concrete_device(device, gpu_id)
    model = AudioPerception(perception_config(model_path))
    load_module(
        model,
        model_path,
        prefix=PERCEPTION_PREFIX,
        dtype=resolve_dtype(dtype),
        device=concrete_device,
        strict=True,
    )
    hooks = PerceptionHooks(model.eval(), max_open_sessions=max_open_sessions)
    hooks.warm_up()
    return SessionScheduler(
        hooks, max_open_sessions=max_open_sessions, max_concurrency=1
    )


def create_codec(
    model_path: str,
    *,
    max_open_sessions: int,
    dtype: str = "float32",
    device: str | None = None,
    gpu_id: int | None = None,
) -> SessionScheduler:
    # note (Xinhao Tan): CodecHooks captures its own graph around the eager decoder.
    codec_executor = create_code2wav_executor(
        model_path, dtype=dtype, device=device, gpu_id=gpu_id, enable_cuda_graph=False
    )
    hooks = CodecHooks(
        codec_executor.decoder,
        codec_executor.device,
        capture_graph=current_platform.supports_graph_captured_fft(
            codec_executor.decoder.decoder.n_fft
        ),
    )
    # Capture, and decode every shorter window a session grows through, before serving to keep their first-call cost (about 0.5 s per window on XPU) off live audio processing.
    if torch.device(codec_executor.device).type in GRAPH_DEVICE_TYPES:
        for window_frames in range(1, DECODE_WINDOW_FRAMES + 1):
            hooks.decode(
                torch.zeros(
                    window_frames,
                    codec_executor.decoder.silence_codes.numel(),
                    dtype=torch.long,
                    device=codec_executor.device,
                )
            )
    else:
        pass
    return SessionScheduler(
        hooks,
        max_open_sessions=max_open_sessions,
        max_concurrency=1,
    )
