# SPDX-License-Identifier: Apache-2.0
"""Native linear pipeline; session lifecycle comes from the shared framework."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import torch
from transformers import AutoTokenizer

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nemotron_voicechat.code2wav_stream import DECODE_WINDOW_FRAMES
from sglang_omni.models.nemotron_voicechat.conformer import AudioPerception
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
    enable_session_partial_page_append = False
    # note (Junnan Li): an eager thinker unit leaves no room in the 80 ms frame for a second session.
    disable_cuda_graph = False

    def generation_defaults(self, *, dtype: str) -> dict[str, str | int | bool]:
        return {
            **super().generation_defaults(dtype=dtype),
            "enable_streaming_session": True,
            "max_running_requests": MAX_RUNNING_REQUESTS,
            "max_total_tokens": SESSION_KV_TOKEN_BUDGET,
            # Triton supports the single-token KV pages used by streaming sessions.
            "attention_backend": "triton",
            "page_size": 1,
            "cuda_graph_backend_prefill": CudaGraphBackend.DISABLED,
        }

    def post_scheduler_setup(
        self,
        scheduler: OmniScheduler,
        model_runner: DuplexThinkerRunner | DuplexTalkerRunner,
    ) -> None:
        super().post_scheduler_setup(scheduler, model_runner)
        if self.enable_session_partial_page_append:
            scheduler.tree_cache.enable_session_partial_page_append()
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

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if (
            not self.enable_session_partial_page_append
            or self.device.split(":")[0] != "npu"
        ):
            return
        else:
            config = json.loads((Path(self.checkpoint_dir) / "config.json").read_text())
        window = config["sliding_window"]
        if not isinstance(window, int) or self.context_length > window:
            raise ValueError(
                f"Talker partial-page append requires a context no longer than "
                f"the attention window ({self.context_length} vs {window}). "
                "Disable partial-page append for longer contexts."
            )
        elif overrides.get("disable_hybrid_swa_memory") is False:
            raise ValueError("Talker partial-page append requires a single KV pool")
        else:
            pass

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
    enable_session_partial_page_append: bool = False,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    **overrides: EngineOverrideValue,
) -> OmniScheduler:
    """tool_definitions switches the system prompt to the checkpoint's tool-calling prompt."""
    system_prompt = (
        tool_system_prompt(tool_definitions) if tool_definitions else SYSTEM_PROMPT
    )
    builder = ThinkerBuilder(system_prompt=system_prompt)
    builder.enable_session_partial_page_append = enable_session_partial_page_append
    return builder.build(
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
    enable_session_partial_page_append: bool = False,
    server_args_overrides: dict[str, EngineOverrideValue] | None = None,
    **overrides: EngineOverrideValue,
) -> OmniScheduler:
    builder = TalkerBuilder()
    builder.enable_session_partial_page_append = enable_session_partial_page_append
    return builder.build(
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
    hooks = CodecHooks(codec_executor.decoder, codec_executor.device)
    # Capture before serving to keep its startup cost off live audio processing.
    if torch.device(codec_executor.device).type in ("cuda", "npu"):
        hooks.decode(
            torch.zeros(
                DECODE_WINDOW_FRAMES,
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
