# SPDX-License-Identifier: Apache-2.0
"""Echo dubbing uses one speech translator for generation and target alignment."""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend as CudaGraphBackend
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.index_translate import (
    MAX_DUBBING_SPEECH_TOKENS,
    IndexRequestError,
)
from sglang_omni.models.index_translate.config import (
    TranslationOptions,
    resolve_index_package,
)
from sglang_omni.models.index_translate.media import audio_source, dubbing_clip
from sglang_omni.models.index_translate.projection import Span, SpeechProjection
from sglang_omni.models.index_translate.requests import (
    TranslationProcessor,
    TranslationRequest,
)
from sglang_omni.models.index_translate.runner import TranslationRunner
from sglang_omni.models.index_translate.stages import ResultBuilder, TranslationEngine
from sglang_omni.platforms import current_platform
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.engine_factory import SchedulerExtras
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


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


def english_target_mask(
    vocabulary: Mapping[str, int], decode: Callable[[list[str]], str], device: str
) -> tuple[frozenset[int], torch.Tensor]:
    """Identify complete source-script characters and line breaks in the byte vocabulary."""
    source = re.compile("[一-鿿ぁ-ヿ가-힣]")
    line_breaks = set()
    excluded = [False] * (max(vocabulary.values()) + 1)
    for token, index in vocabulary.items():
        text = decode([token])
        excluded[index] = source.search(text) is not None
        if "\n" in text:
            line_breaks.add(index)
        else:
            pass
    return frozenset(line_breaks), torch.tensor(excluded, device=device)


@dataclass(kw_only=True)
class DubbingRequest(TranslationRequest):
    line_breaks: frozenset[int] = frozenset()
    source_script_mask: torch.Tensor | None = None


class DubbingRunner(TranslationRunner):
    def lookahead_eligible(self, batch: ScheduleBatch) -> bool:
        # An uncommitted token could be the newline. After it the mask is constant.
        return super().lookahead_eligible(batch) and not any(
            isinstance(req.omni_data, DubbingRequest)
            and req.omni_data.source_script_mask is not None
            and req.omni_data.line_breaks.isdisjoint(req.output_ids)
            for req in batch.reqs
        )

    def process_sampling_logits(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        for index, request in enumerate(requests):
            row = request.data
            assert isinstance(row, DubbingRequest) and row.req is not None
            mask = row.source_script_mask
            if mask is None or row.line_breaks.isdisjoint(row.req.output_ids):
                continue
            else:
                scores = logits_output.next_token_logits[index]
                size = min(len(scores), len(mask))
                scores[:size].masked_fill_(mask[:size], -torch.inf)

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
        super().__init__(root / "stlm_llm", context_length, None)
        self.instructions: dict[str, str] = json.loads(
            (root / "config.json").read_text()
        )["instruction"]
        self.projection = SpeechProjection(root, device)
        # The 2B decoder can repeat its source transcription on the English line.
        self.english_target = (
            english_target_mask(
                self.tokenizer.get_vocab(),
                self.tokenizer.backend_tokenizer.decoder.decode,
                device,
            )
            if self.scale == "2B"
            else None
        )

    def __call__(self, payload: StagePayload) -> TranslationRequest:
        request = DubbingRequest(stage_payload=payload)
        if isinstance(payload.data, DubTarget):
            target = payload.data
            request.audio_embeddings = [target.audio_embeddings]
            request.audio_starts = [target.audio_start]
            input_ids = target.input_ids
            budget = 0
        else:
            parameters = payload.request.params
            options = TranslationOptions.from_params(parameters)
            language = options.target_language or "en"
            if language not in self.projection.mapper.languages:
                raise IndexRequestError(
                    f"Unsupported Index-Echo dubbing language {language!r}"
                )
            else:
                request.language = language
            if language == "en" and self.english_target is not None:
                request.line_breaks, request.source_script_mask = self.english_target
            else:
                pass
            instruction = "<audio>\n" + self.instructions[language]
            payload.data, waveform = dubbing_clip(
                audio_source(payload), self.audio_limit_seconds, scale=self.scale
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
                    "max_new_tokens": min(
                        20 * len(embeddings), MAX_DUBBING_SPEECH_TOKENS
                    ),
                },
            )
            return StagePayload(
                request_id=payload.request_id,
                request=synthesis,
                data={"target_embeddings": embeddings},
            )
        elif request.finish_reason == "length":
            raise IndexRequestError(
                "The dubbing translation reached the token limit before synthesis"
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
            # Like the released bridge, don't reject Japanese targets based
            # on kana alone. A transcript can mix kana and the source text.
            if source == request.language and source != "ja":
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
        self.root = resolve_index_package(model_path)
        return str(self.root / "stlm_llm")

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        super().adjust_overrides(overrides)
        config = json.loads((Path(self.checkpoint_dir) / "config.json").read_text())
        bf16 = (
            not config.get("quantization_config")
            and overrides.get("quantization") is None
            and overrides["dtype"] == "bfloat16"
        )
        # note (Codex): Changes in the alignment states can change speech codes even for identical translations and seeds.
        if (
            bf16
            and current_platform.is_cuda()
            and not self.uses_cpu()
            and not self.uses_draft
            and all(
                overrides.get(key) in (None, "fa3")
                for key in (
                    "attention_backend",
                    "prefill_attention_backend",
                    "decode_attention_backend",
                )
            )
        ):
            overrides.setdefault("enable_deterministic_inference", True)
        else:
            pass
        # note (Codex): Limit coalescing to the BF16 9B. Larger batches caused mixed-script translations on 2B.
        if (
            bf16
            and config.get("text_config", config)["hidden_size"] == 4096
            and overrides["cuda_graph_backend_prefill"] == CudaGraphBackend.BREAKABLE
            and overrides.get("enable_return_hidden_states", True) is True
            and overrides.get("return_hidden_states_mode") in (None, "full")
        ):
            # note (Codex): The alignment pass needs every target token's hidden state for graph replay.
            overrides["enable_return_hidden_states"] = True
            limit = overrides["max_running_requests"]
            assert isinstance(limit, int)
            self.alignment_batch_size = limit
        else:
            self.alignment_batch_size = 0

    def make_model_runner(
        self, model_worker: ModelWorker, output_proc: SGLangOutputProcessor
    ) -> DubbingRunner:
        runner = DubbingRunner(model_worker, output_proc)
        self.frontend.encode_separately = resolved_view(
            model_worker.server_args
        ).enable_deterministic_inference
        runner.frontend = self.frontend
        return runner

    def make_adapters(
        self, model: torch.nn.Module
    ) -> tuple[DubbingProcessor, ResultBuilder]:
        processor = DubbingProcessor(self.root, self.context_length, self.device)
        return processor, processor.result

    def extra_scheduler_kwargs(self) -> SchedulerExtras[TranslationRequest]:
        options: SchedulerExtras[TranslationRequest] = {
            "enable_async_decode": True,
            "request_build_max_workers": 4,
        }
        if self.alignment_batch_size:
            options.update(
                async_prefill=True,
                request_build_max_pending=self.alignment_batch_size,
                prefill_coalesce_requests=self.alignment_batch_size,
                prefill_coalesce_wait_ms=20.0,
                prefill_coalesce_when_idle=True,
                prefill_coalesce_requires_pending_builds=True,
                prefill_coalesce_after_builds_during_decode=True,
            )
        else:
            pass
        return options


def create_executor(
    model_path: str,
    *,
    dtype: str,
    device: str | None = None,
    gpu_id: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    nccl_port: int | None = None,
    server_args_overrides: Mapping[str, object] | None = None,
) -> OmniScheduler[TranslationRequest]:
    return DubbingEngine(tp_rank=tp_rank, nccl_port=nccl_port).build(
        (
            str(resolve_index_package(model_path, server_args_overrides))
            if server_args_overrides and server_args_overrides.get("revision")
            else model_path
        ),
        device=device,
        gpu_id=gpu_id,
        dtype=dtype,
        server_args_overrides={**(server_args_overrides or {}), "tp_size": tp_size},
    )
