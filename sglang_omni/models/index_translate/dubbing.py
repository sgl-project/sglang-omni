# SPDX-License-Identifier: Apache-2.0
"""Echo dubbing uses one speech translator for generation and target alignment."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.index_translate import IndexRequestError
from sglang_omni.models.index_translate.media import audio_source, dubbing_clip
from sglang_omni.models.index_translate.projection import Span, SpeechProjection
from sglang_omni.models.index_translate.requests import (
    TranslationOptions,
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import TranslationRunner
from sglang_omni.models.index_translate.stages import ResultBuilder, TranslationEngine
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.engine_factory import SchedulerExtras
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest
from sglang_omni.utils.checkpoint import resolve_checkpoint


@dataclass(kw_only=True)
class DubTarget:
    reference: bytes
    transcript: str
    translation: str
    normalized: str
    language: str
    input_ids: list[int]
    audio_start: int
    audio_embeddings: torch.Tensor
    spans: list[Span]
    hidden: torch.Tensor | None = None


def next_stage(request_id: str, output: StagePayload) -> str:
    return "translate" if isinstance(output.data, DubTarget) else "preprocessing"


class DubbingRunner(TranslationRunner):
    def requested_capture_hidden_mode_prefill(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> CaptureHiddenMode | None:
        if any(request.is_prefill_only for request in schedule_batch.reqs):
            return CaptureHiddenMode.FULL
        else:
            return None

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        assert forward_batch is not None
        end = 0
        for request, count in zip(
            requests, forward_batch.extend_seq_lens_cpu, strict=True
        ):
            end += count
            translation = request.data
            assert (
                isinstance(translation, TranslationRequest)
                and translation.stage_payload is not None
            )
            target = translation.stage_payload.data
            if isinstance(target, DubTarget):
                hidden = result.logits_output.hidden_states
                assert hidden is not None and len(hidden) == len(
                    forward_batch.input_ids
                )
                target.hidden = hidden[end - len(target.spans) : end].clone()
            else:
                pass


class DubbingProcessor(TranslationProcessor):
    audio_limit_seconds = 30

    def __init__(self, root: Path, context_length: int, device: str) -> None:
        super().__init__(root / "stlm_llm", context_length)
        self.instructions: dict[str, str] = json.loads(
            (root / "config.json").read_text()
        )["instruction"]
        self.projection = SpeechProjection(root, device)

    def __call__(self, payload: StagePayload) -> TranslationRequest:
        request = TranslationRequest(stage_payload=payload)
        if isinstance(payload.data, DubTarget):
            target = payload.data
            request.audio_embeddings = [target.audio_embeddings]
            request.audio_starts = [target.audio_start]
            input_ids = target.input_ids
            budget = 0
        else:
            parameters = payload.request.params
            options = TranslationOptions.from_payload(payload)
            language = options.target_language or "en"
            if language not in self.projection.mapper.languages:
                raise IndexRequestError(
                    f"Unsupported Index-Echo dubbing language {language!r}"
                )
            else:
                request.language = language
            instruction = "<audio>\n" + self.instructions[language]
            payload.data, waveform = dubbing_clip(
                audio_source(payload), self.audio_limit_seconds
            )
            input_ids = self.encode_audio(
                request, instruction, [torch.from_numpy(waveform)]
            )
            budget = int(parameters.get("max_new_tokens", 1024))
            if budget < 1:
                raise IndexRequestError("Dubbing requires at least one output token")
            else:
                pass
        sampling = SamplingParams(
            max_new_tokens=budget, temperature=0.0, stop_token_ids=self.stop_ids
        )
        return self.finish(request, input_ids, sampling)

    def result(self, request: TranslationRequest) -> StagePayload:
        payload = request.stage_payload
        assert payload is not None
        if isinstance(payload.data, DubTarget):
            target = payload.data
            assert target.hidden is not None
            embeddings = self.projection.project(
                target.normalized, target.language, target.hidden, target.spans
            )
            synthesis = OmniRequest(
                metadata={"audio_transcript": target.translation},
                inputs={
                    "text": target.translation,
                    "ref_audio": target.reference,
                    "ref_text": target.transcript,
                },
                params={
                    "language": target.language,
                    "seed": payload.request.params.get("seed", 42),
                    "stream": payload.request.params.get("stream", False),
                    "temperature": 1.0,
                    "top_k": 25,
                    "top_p": 0.8,
                    # Echo uses CosyVoice3's ten-token RAS redraw alone.
                    "repetition_penalty": 1.0,
                    "max_new_tokens": min(20 * len(embeddings), 1500),
                },
            )
            return StagePayload(
                request_id=payload.request_id,
                request=synthesis,
                data={"target_embeddings": embeddings},
            )
        else:
            assert request.language is not None and request.input_ids is not None
            text = self.tokenizer.decode(request.output_ids, skip_special_tokens=True)
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            if len(lines) < 2:
                raise ValueError(
                    "The speech translator did not produce both transcript and translation"
                )
            else:
                transcript, translation = lines[0], lines[-1]
            source = (
                "ja"
                if re.search(r"[ぁ-ヿ]", transcript)
                else "zh" if re.search(r"[一-鿿]", transcript) else "en"
            )
            if source == request.language:
                raise IndexRequestError(
                    "The dubbing language must differ from the source language"
                )
            else:
                pass
            normalized = self.projection.normalize(translation, request.language)
            target_text = (
                normalized if request.language in ("en", "es") else translation
            )
            prefix = transcript + "\n"
            encoded = self.tokenizer(
                prefix + target_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            spans = [
                (max(0, start - len(prefix)), end - len(prefix))
                for start, end in encoded.offset_mapping
                if end > len(prefix)
            ]
            if not spans:
                raise ValueError("Empty translation for speech projection")
            else:
                pass
            assert isinstance(payload.data, bytes)
            payload.data = DubTarget(
                reference=payload.data,
                transcript=transcript,
                translation=translation,
                normalized=normalized,
                language=request.language,
                input_ids=request.input_ids.tolist() + encoded.input_ids,
                audio_start=request.audio_starts[0],
                audio_embeddings=request.audio_embeddings[0],
                spans=spans,
            )
            return payload


class DubbingEngine(TranslationEngine):
    def resolve_checkpoint(self, model_path: str) -> str:
        self.root = Path(resolve_checkpoint(model_path))
        return str(self.root / "stlm_llm")

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> DubbingRunner:
        runner = DubbingRunner(model_worker, output_proc)
        runner.frontend = self.frontend
        return runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[DubbingProcessor, ResultBuilder]:
        processor = DubbingProcessor(self.root, self.context_length, self.device)
        return processor, processor.result

    def extra_scheduler_kwargs(self) -> SchedulerExtras[TranslationRequest]:
        return {"enable_async_decode": True, "request_build_max_workers": 4}


def create_executor(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[TranslationRequest]:
    return DubbingEngine().build(
        model_path,
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides=server_args_overrides,
    )
