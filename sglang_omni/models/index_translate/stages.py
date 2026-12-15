# SPDX-License-Identifier: Apache-2.0
"""Build a single shared SGLang decoder for translation and transcription."""

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

import torch
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.models.registry import ModelRegistry
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.index_translate.package import OmniPackage
from sglang_omni.models.index_translate.requests import (
    SpeechTranscript,
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import TranslationRunner
from sglang_omni.models.index_translate.sglang_model import (
    IndexTranslateDense,
    IndexTranslateMoe,
)
from sglang_omni.models.index_translate.subtitles import (
    SubtitleWindows,
    TextOutputScheduler,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.bootstrap import InfrastructureOptions
from sglang_omni.scheduling.engine_factory import (
    AsrEngineBuilder,
    GenerationDefaults,
    SchedulerExtras,
)
from sglang_omni.scheduling.exact_text_streaming import ExactTextStreamState
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import RequestOutput
from sglang_omni.serve.transcription_chunking import join_transcript_parts
from sglang_omni.utils.checkpoint import resolve_checkpoint


def next_stage(request_id: str, payload: StagePayload) -> str:
    return "translate" if isinstance(payload.data, SpeechTranscript) else "text"


def stream_done_targets(request_id: str, payload: StagePayload) -> list[str]:
    return [] if isinstance(payload.data, SpeechTranscript) else ["text"]


def create_text_output() -> TextOutputScheduler:
    return TextOutputScheduler(lambda payload: payload)


class ResultBuilder(Protocol):
    def __call__(self, request: TranslationRequest) -> StagePayload: ...


class TranslationEngine(AsrEngineBuilder[TranslationRequest]):
    model_name = "Index-Translate"
    supports_context_length_override = True
    supports_breakable_prefill_cuda_graph = True
    uses_draft = False

    def resolve_checkpoint(self, model_path: str) -> str:
        self.root = Path(resolve_checkpoint(model_path))
        self.package = OmniPackage.read(self.root)
        return str(self.package.language if self.package else self.root / "llm")

    def pre_infra_setup(self, checkpoint_dir: str) -> None:
        config = json.loads((Path(checkpoint_dir) / "config.json").read_text())
        if config["model_type"] == "qwen3_5":
            self.model_arch_override = "IndexTranslateDense"
            ModelRegistry.models[self.model_arch_override] = IndexTranslateDense
        elif config["model_type"] in ("qwen3_5_moe_text", "qwen3_5_moe"):
            self.model_arch_override = "IndexTranslateMoe"
            ModelRegistry.models[self.model_arch_override] = IndexTranslateMoe
        else:
            self.model_arch_override = None

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        return {
            "max_running_requests": self.server_args_overrides["max_running_requests"],
            "disable_cuda_graph": False,
            "enable_torch_compile": False,
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_mixed_chunk": False,
            "chunked_prefill_size": -1,
            "max_prefill_tokens": self.context_length,
            # Prefills above the cap run eagerly.
            "cuda_graph_backend_prefill": CudaGraphBackend.BREAKABLE,
            "cuda_graph_max_bs_prefill": 2048,
            "trust_remote_code": False,
            "dtype": dtype,
        }

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        algorithm = SpeculativeAlgorithm.from_string(
            overrides.get("speculative_algorithm")
        )
        if algorithm.is_none():
            return
        elif algorithm != SpeculativeAlgorithm.EAGLE:
            raise ValueError(
                "Index-Translate drafts with the checkpoint's own MTP layer. Set speculative_algorithm to NEXTN"
            )
        else:
            index = Path(self.checkpoint_dir) / "model.safetensors.index.json"
        if not index.is_file() or not any(
            name.startswith("mtp.")
            for name in json.loads(index.read_text())["weight_map"]
        ):
            raise ValueError(
                f"{self.checkpoint_dir} has no MTP layer. Turn off speculative decoding"
            )
        else:
            steps = overrides.get("speculative_num_steps") or 3
        overrides.update(
            speculative_draft_model_path=self.checkpoint_dir,
            speculative_draft_model_revision=None,
            speculative_num_steps=steps,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=steps + 1,
        )
        self.uses_draft = True

    def infra_kwargs(self) -> InfrastructureOptions:
        return {
            "supports_speculative_decoding": self.uses_draft,
            "enable_async_decode": self.uses_draft,
        }

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        super().validate_before_infrastructure(server_args)
        if not server_args.disable_radix_cache or server_args.chunked_prefill_size > 0:
            raise ValueError(
                "Index-Translate requires a full, uncached multimodal prefill"
            )
        else:
            pass

    def before_memory_pool(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        self.frontend = IndexFrontend(self.root, device)

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> TranslationRunner:
        runner = TranslationRunner(model_worker, output_proc)
        runner.frontend = self.frontend
        return runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[TranslationProcessor, ResultBuilder]:
        processor = TranslationProcessor(
            Path(self.checkpoint_dir), self.context_length, self.package
        )
        processor.uses_draft = self.uses_draft
        self.result = TranslationResult(processor)
        return processor, self.result.complete

    def extra_scheduler_kwargs(self) -> SchedulerExtras[TranslationRequest]:
        return {
            "stream_output_builder": self.result,
            "enable_async_decode": True,
            "async_prefill": True,
            "request_build_max_workers": 4,
            "prefill_coalesce_requests": 16,
            # Omni sends a second prefill for translation. Group returning
            # requests during decode without delaying Echo subtitle windows.
            "prefill_coalesce_wait_ms": 24.0 if self.package else 8.0,
            "prefill_coalesce_when_idle": True,
            "prefill_coalesce_requires_pending_builds": True,
            "prefill_coalesce_after_builds_during_decode": self.package is not None,
        }


class TranslationResult:
    def __init__(self, processor: TranslationProcessor) -> None:
        self.tokenizer = processor.tokenizer

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(
            token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

    def __call__(
        self, request_id: str, request: TranslationRequest, output: RequestOutput
    ) -> list[OutgoingMessage]:
        assert request.stage_payload is not None
        if request.transcribing_for_translation:
            return []
        elif not request.stage_payload.request.params.get("stream"):
            return []
        elif isinstance(request.stage_payload.data, SubtitleWindows):
            if output.data is not None:
                return []
            else:
                windows = request.stage_payload.data
                lines = windows.render(self.decode(request.output_ids))
                delta = ("\n" if windows.lines and lines else "") + "\n".join(lines)
        else:
            if request.stream_state is None:
                request.stream_state = ExactTextStreamState(
                    decoder=self.decode, interval_seconds=0
                )
            else:
                pass
            first = not request.stream_state.emitted_text
            delta = request.stream_state.step(
                output.data,
                terminal=output.finished,
                now_seconds=time.perf_counter(),
            )
            prior = request.stage_payload.data
            if (
                first
                and delta
                and request.is_default_asr
                and isinstance(prior, SpeechTranscript)
            ):
                delta = join_transcript_parts((prior.text, delta))[len(prior.text) :]
            else:
                pass
        if not delta:
            return []
        else:
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    data={"text": delta, "modality": "text", "stage_name": "translate"},
                    metadata={"token_id": output.data, "modality": "text"},
                )
            ]

    def flush(
        self, request_id: str, request: TranslationRequest
    ) -> list[OutgoingMessage]:
        # Final token ids are authoritative only after scheduler completion.
        return self(
            request_id,
            request,
            RequestOutput(request_id=request_id, data=None, finished=True),
        )

    def complete(self, request: TranslationRequest) -> StagePayload:
        payload = request.stage_payload
        assert payload is not None and request.input_ids is not None
        text = self.decode(request.output_ids).strip()
        prompt_tokens = len(request.input_ids)
        completion_tokens = len(request.output_ids)
        prior = payload.data
        if isinstance(prior, SpeechTranscript):
            prompt_tokens += prior.prompt_tokens
            completion_tokens += prior.completion_tokens
            if request.is_default_asr:
                text = join_transcript_parts((prior.text, text))
                request.duration_s = prior.duration_s
            else:
                pass
            if prior.truncated:
                request.finish_reason = "length"
            else:
                pass
        else:
            pass
        if request.transcribing_for_translation or (
            request.remaining_audio and request.finish_reason != "length"
        ):
            assert request.language is not None
            if not text and not request.remaining_audio:
                raise ValueError("The recognizer did not produce a transcript")
            else:
                payload.data = SpeechTranscript(
                    text=text,
                    target=request.language,
                    duration_s=request.duration_s,
                    start_time=request.start_time,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    truncated=request.finish_reason == "length",
                    remaining_audio=request.remaining_audio,
                )
                return payload
        elif isinstance(payload.data, SubtitleWindows):
            windows = payload.data
            windows.append(text)
            windows.prompt_tokens += len(request.input_ids)
            windows.completion_tokens += len(request.output_ids)
            if request.finish_reason == "length":
                windows.finish_reason = "length"
            else:
                pass
            return payload
        else:
            pass
        elapsed = time.perf_counter() - request.start_time
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "modality": "text",
                "text": text,
                "language": request.language,
                "duration_s": request.duration_s,
                "token_ids": (
                    self.tokenizer.encode(text, add_special_tokens=False)
                    if request.is_default_asr and isinstance(prior, SpeechTranscript)
                    else request.output_ids
                ),
                "finish_reason": request.finish_reason,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "engine_time_s": elapsed,
                },
            },
        )


def create_executor(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[TranslationRequest]:
    revision = (server_args_overrides or {}).get("revision")
    if revision is not None:
        model_path = str(resolve_model_path(model_path, revision=str(revision)))
    else:
        pass
    return TranslationEngine().build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
