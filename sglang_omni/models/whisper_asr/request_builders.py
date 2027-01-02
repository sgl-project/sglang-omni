# SPDX-License-Identifier: Apache-2.0
"""StagePayload <-> SGLang request adapters for Whisper ASR."""

from __future__ import annotations

import math
import numbers
import time
from array import array
from dataclasses import dataclass
from functools import partial
from threading import Lock
from typing import Callable

import numpy as np
import torch
from numpy.typing import NDArray
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import (
    GenerationConfig,
    WhisperFeatureExtractor,
    WhisperProcessor,
    WhisperTokenizer,
)

from sglang_omni.models.whisper_asr.beam_rules import WhisperBeamLogitRules
from sglang_omni.models.whisper_asr.config import WHISPER_MAX_INPUT_SECONDS
from sglang_omni.models.whisper_asr.encoder_service import WhisperPreLMEncoderService
from sglang_omni.models.whisper_asr.start_of_transcript import (
    StartOfTranscriptPrompt,
    WhisperStartOfTranscript,
)
from sglang_omni.models.whisper_asr.timestamp_logit_processor import (
    WhisperTimestampLogitProcessor,
    WhisperTimestampParams,
)
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.exact_text_streaming import ExactTextStreamState
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.types import (
    BeamSearchSettings,
    DeferredResult,
    PreparedResult,
    parse_beam_diversity_mode,
    parse_beam_early_stopping,
)

_WHISPER_SAMPLE_RATE = 16000

_MAX_ENGINE_CLIP_S = float(WHISPER_MAX_INPUT_SECONDS)
_MAX_ENGINE_CLIP_MESSAGE = (
    f"Whisper ASR accepts audio up to {WHISPER_MAX_INPUT_SECONDS} seconds per "
    "request (the model's mel window); send longer audio through "
    "/v1/audio/transcriptions, which splits it into chunks"
)
# note (jiannan-17): Previous context = 1 start-of-prev token + up to 223 prompt tokens.
MAX_PREV_CONTEXT_TOKENS = 224
# note (jiannan-17): Standard Whisper decoder context is 448 positions.
_DEFAULT_DECODER_CONTEXT_LEN = 448
_LANGUAGE_ALIASES = {
    "en": "english",
    "eng": "english",
    "english": "english",
}


@dataclass
class WhisperASRRequestData(SGLangARRequestData):
    prompt_token_ids: list[int] | None = None
    output_ids: list[int] | None = None
    audio_duration_s: float = 0.0
    language: str = "en"
    detect_language: bool = False
    segment_timestamps: bool = False
    alignment_encoder_states: torch.Tensor | None = None
    engine_start_s: float = 0.0
    exact_text_stream_state: ExactTextStreamState | None = None
    start_of_transcript_prompt: StartOfTranscriptPrompt | None = None


# Note (Akazaakane): Whisper timestamp token IDs advance in 20 ms steps from
# the <|0.00|> token.
_TIMESTAMP_STEP_S = 0.02


def render_timestamped_text(
    tokenizer: WhisperTokenizer,
    output_ids: list[int],
    *,
    timestamp_begin_id: int,
) -> str:
    parts: list[str] = []
    text_ids: list[int] = []
    for token_id in output_ids:
        if token_id >= timestamp_begin_id:
            if text_ids:
                parts.append(tokenizer.decode(text_ids, skip_special_tokens=True))
                text_ids = []
            else:
                pass
            seconds = (token_id - timestamp_begin_id) * _TIMESTAMP_STEP_S
            parts.append(f"<|{seconds:.2f}|>")
        else:
            text_ids.append(token_id)
    if text_ids:
        parts.append(tokenizer.decode(text_ids, skip_special_tokens=True))
    else:
        pass
    return "".join(parts).strip()


def resolve_language(value: object) -> str:
    if value is None:
        return "english"
    else:
        pass
    language = str(value).strip().lower()
    if not language:
        return "english"
    else:
        pass
    return _LANGUAGE_ALIASES.get(language, language)


def suppressed_token_ids(generation_config: GenerationConfig) -> list[int]:
    return [
        int(token_id)
        for token_id in generation_config.suppress_tokens or []
        if token_id >= 0
    ]


def build_prefix_tokens(
    tokenizer: WhisperTokenizer,
    *,
    language: str,
    task: str,
    predict_timestamps: bool = False,
) -> list[int]:
    tokenizer.set_prefix_tokens(
        language=language,
        task=task,
        predict_timestamps=predict_timestamps,
    )
    return list(tokenizer.prefix_tokens)


def decoder_token_budgets(
    *,
    decoder_context_len: int,
    prefix_len: int,
    requested_max_new_tokens: int,
) -> tuple[int, int]:
    """Split the decoder position budget between generation and prev context.

    Allocation order: the mandatory task prefix first, then generation
    (clamped so it can never overflow the learned position table), and only
    the remaining positions go to previous-text context.
    """
    max_new_tokens = min(requested_max_new_tokens, decoder_context_len - prefix_len)
    max_prev_tokens = min(
        MAX_PREV_CONTEXT_TOKENS,
        decoder_context_len - prefix_len - max_new_tokens,
    )
    return max_new_tokens, max_prev_tokens


def build_prev_context_tokens(
    tokenizer: WhisperTokenizer, prompt: object, *, max_prev_tokens: int
) -> list[int]:
    """Map the OpenAI prompt field to Whisper prev-context tokens."""
    if max_prev_tokens < 2 or prompt is None:
        return []
    else:
        pass
    text = str(prompt).strip()
    if not text:
        return []
    else:
        pass
    sot_prev_id, *text_ids = tokenizer.get_prompt_ids(text, return_tensors=None)
    # note (jiannan-17): Recent text is the most useful continuation context, so
    # truncate from the front while preserving the required <|startofprev|> marker.
    return [sot_prev_id] + text_ids[-(max_prev_tokens - 1) :]


class WordAlignmentUnavailable(ImportError):
    """The optional packages for word timestamps could not be imported."""


WordAligner = Callable[[WhisperASRRequestData, StagePayload], PreparedResult]


def extract_whisper_features(
    extractor: WhisperFeatureExtractor, audio: NDArray[np.float32]
) -> torch.Tensor:
    """Keep Whisper's fixed encoder shape without analyzing every silent window."""
    if (
        type(extractor) is WhisperFeatureExtractor
        and extractor.padding_side == "right"
        and extractor.dither == 0
        and extractor.padding_value == 0
        and extractor.n_fft % 2 == 0
    ):
        # note (HaoyangPing0324): Centered STFT windows still see speech up to half a window past the clip.
        hop_samples = extractor.hop_length
        first_silent_frame = math.ceil(
            (len(audio) + extractor.n_fft // 2) / hop_samples
        )
        # note (HaoyangPing0324): Keep one all-padding frame because Whisper's log floor depends on the loudest frame.
        padded_samples = (first_silent_frame + 1) * hop_samples
        if padded_samples < extractor.n_samples:
            features = extractor(
                audio,
                sampling_rate=_WHISPER_SAMPLE_RATE,
                max_length=padded_samples,
                return_tensors="pt",
            ).input_features
            return torch.nn.functional.pad(
                features,
                (0, extractor.nb_max_frames - features.shape[-1]),
                mode="replicate",
            )
        else:
            pass
    else:
        pass
    return extractor(
        audio, sampling_rate=_WHISPER_SAMPLE_RATE, return_tensors="pt"
    ).input_features


def make_whisper_scheduler_adapters(
    *,
    processor: WhisperProcessor,
    tokenizer: WhisperTokenizer,
    generation_config: GenerationConfig,
    encoder_token_count: int,
    max_new_tokens: int,
    decoder_context_len: int | None = None,
    has_alignment_heads: bool = False,
    word_aligner: WordAligner | None = None,
    audio_encoder_service: WhisperPreLMEncoderService | None = None,
    speculative_num_steps: int = 0,
    start_of_transcript: WhisperStartOfTranscript | None = None,
) -> tuple[
    Callable[[StagePayload], WhisperASRRequestData],
    Callable[[WhisperASRRequestData], StagePayload | DeferredResult],
]:
    suppress_token_ids = suppressed_token_ids(generation_config)
    # note (ratish): the model runner masks these for the whole batch; only a draft reads them from the request.
    logit_bias = (
        {str(token_id): -1.0e9 for token_id in suppress_token_ids}
        if speculative_num_steps and suppress_token_ids
        else None
    )
    begin_suppress_token_ids = [
        int(token_id) for token_id in generation_config.begin_suppress_tokens or []
    ]
    # note (Dayuxiaoshui): set_prefix_tokens mutates shared tokenizer state
    # across request-build workers.
    tokenizer_lock = Lock()
    eos_token_id = int(tokenizer.eos_token_id)
    pad_token_id = int(tokenizer.pad_token_id or eos_token_id)
    # Note (Akazaakane): Language identification and timestamp decoding sample
    # tokens above the base vocabulary, so the sampling vocab must cover them.
    vocab_size = len(tokenizer)
    sot_token_id = int(tokenizer.convert_tokens_to_ids("<|startoftranscript|>"))
    no_timestamps_token_id = int(generation_config.no_timestamps_token_id)
    timestamp_begin_id = no_timestamps_token_id + 1
    timestamp_logit_processor = WhisperTimestampLogitProcessor.to_str()
    max_initial_timestamp_index = getattr(
        generation_config, "max_initial_timestamp_index", None
    )
    # note (Junnan Li): a uniform positive bias keeps the relative order of the
    # language tokens while guaranteeing one of them wins the detection step.
    lang_to_id = getattr(generation_config, "lang_to_id", None) or {}
    language_token_bias = {
        str(int(token_id)): 100.0 for token_id in lang_to_id.values()
    }
    id_to_language = {
        int(token_id): token.strip("<|>") for token, token_id in lang_to_id.items()
    }
    # note (jiannan-17): Prefer the decoder limit passed by the caller. Fall back
    # to generation_config.max_length, then to Whisper's default 448 positions.
    decoder_context_len = int(
        decoder_context_len
        or generation_config.max_length
        or _DEFAULT_DECODER_CONTEXT_LEN
    )
    # note (wilsonzheng0327): a speculative verify reads speculative_num_steps
    # positions past a request's newest token, so the request leaves them free.
    decoder_context_len -= speculative_num_steps

    def request_builder(payload: StagePayload) -> WhisperASRRequestData:
        params = payload.request.params or {}
        temperature = float(params.get("temperature") or 0.0)
        raw_repetition_penalty = params.get("repetition_penalty")
        if raw_repetition_penalty is not None and (
            isinstance(raw_repetition_penalty, bool)
            or not isinstance(raw_repetition_penalty, numbers.Real)
            or not 0.0 < raw_repetition_penalty <= 2.0
        ):
            # note (zhumengzhiren): SGLang's sampler takes (0, 2], as does the transcription form.
            raise ValueError(
                "repetition_penalty must be in (0, 2], "
                f"got {raw_repetition_penalty!r}"
            )
        else:
            pass
        repetition_penalty = (
            1.0 if raw_repetition_penalty is None else float(raw_repetition_penalty)
        )
        segment_timestamps = bool(params.get("segment_timestamps"))
        prepared = prepare_audio(
            payload,
            source_name="Whisper ASR",
            target_sample_rate=_WHISPER_SAMPLE_RATE,
            max_duration_s=_MAX_ENGINE_CLIP_S,
            max_duration_message=_MAX_ENGINE_CLIP_MESSAGE,
        )
        audio = prepared.waveform
        audio_duration_s = prepared.duration_s
        fingerprint = prepared.fingerprint

        language = resolve_language(params.get("language"))
        task = str(params.get("task") or "transcribe")
        detect_language = bool(params.get("detect_language"))
        raw_beam_width = params.get("beam_width")
        raw_diversity_rate = params.get("beam_search_diversity_rate")
        raw_length_penalty = params.get("beam_search_length_penalty")
        # note (zhumengzhiren): stage params are untyped, and int() would quietly turn a beam_width of 1.5 into a greedy request.
        if raw_beam_width is not None and (
            isinstance(raw_beam_width, bool)
            or not isinstance(raw_beam_width, numbers.Integral)
        ):
            raise ValueError(f"beam_width must be an integer, got {raw_beam_width!r}")
        elif raw_diversity_rate is not None and (
            isinstance(raw_diversity_rate, bool)
            or not isinstance(raw_diversity_rate, numbers.Real)
        ):
            raise ValueError(
                "beam_search_diversity_rate must be a number, "
                f"got {raw_diversity_rate!r}"
            )
        elif raw_length_penalty is not None and (
            isinstance(raw_length_penalty, bool)
            or not isinstance(raw_length_penalty, numbers.Real)
        ):
            raise ValueError(
                "beam_search_length_penalty must be a number, "
                f"got {raw_length_penalty!r}"
            )
        else:
            pass
        beam_width = 1 if raw_beam_width is None else int(raw_beam_width)
        beam_search_diversity_rate = (
            0.0 if raw_diversity_rate is None else float(raw_diversity_rate)
        )
        beam_search_diversity_mode = parse_beam_diversity_mode(
            params.get("beam_search_diversity_mode")
        )
        beam_search_length_penalty = (
            1.0 if raw_length_penalty is None else float(raw_length_penalty)
        )
        beam_search_early_stopping = parse_beam_early_stopping(
            params.get("beam_search_early_stopping")
        )
        if beam_width < 1:
            raise ValueError(f"beam_width must be at least 1, got {beam_width}")
        elif beam_width > 1 and temperature > 0.0:
            raise ValueError(
                "beam_width > 1 needs temperature 0; beam search is deterministic"
            )
        elif detect_language:
            # note (zhumengzhiren): detection is one greedy step, whose argmax is the top language at any beam width, so a beam request detects like a greedy one.
            beam_width = 1
        elif beam_width > 1 and bool(params.get("stream")):
            raise ValueError(
                "beam_width > 1 returns final transcripts only; set stream to false"
            )
        else:
            pass
        return_word_timestamps = params.get("return_word_timestamps", False)
        if not isinstance(return_word_timestamps, bool):
            raise ValueError("return_word_timestamps must be a boolean")
        elif return_word_timestamps:
            if beam_width == 1 or segment_timestamps or task != "transcribe":
                raise ValueError(
                    "return_word_timestamps requires a beam transcription without segment timestamps"
                )
            elif audio_encoder_service is None:
                raise ValueError(
                    "return_word_timestamps requires enable_pre_lm_encoder"
                )
            elif not has_alignment_heads:
                raise ValueError(
                    "return_word_timestamps requires a Whisper checkpoint with alignment heads"
                )
            elif word_aligner is None:
                raise ValueError(
                    "return_word_timestamps requires openai-whisper and its dependencies"
                )
            else:
                pass
        else:
            pass
        if detect_language:
            prompt_token_ids = [sot_token_id]
            start_of_transcript_position = 0
            request_max_new_tokens = 1
        else:
            with tokenizer_lock:
                prefix_token_ids = build_prefix_tokens(
                    tokenizer,
                    language=language,
                    task=task,
                    predict_timestamps=segment_timestamps,
                )
                request_max_new_tokens, max_prev_tokens = decoder_token_budgets(
                    decoder_context_len=decoder_context_len,
                    prefix_len=len(prefix_token_ids),
                    requested_max_new_tokens=int(
                        params.get("max_new_tokens") or max_new_tokens
                    ),
                )
                prev_context_ids = build_prev_context_tokens(
                    tokenizer, params.get("prompt"), max_prev_tokens=max_prev_tokens
                )
            prompt_token_ids = prev_context_ids + prefix_token_ids
            # The task prefix opens with <|startoftranscript|>.
            start_of_transcript_position = len(prev_context_ids)
        # note (jiannan-17): Keep the invariant at the assembly boundary so future
        # changes fail before an out-of-range decoder position reaches the GPU.
        if len(prompt_token_ids) + request_max_new_tokens > decoder_context_len:
            raise ValueError(
                "Whisper decoder budget exceeded: "
                f"{len(prompt_token_ids)} input tokens + "
                f"{request_max_new_tokens} max_new_tokens > {decoder_context_len}"
            )
        else:
            pass
        input_ids = [pad_token_id] * encoder_token_count + prompt_token_ids

        features = None
        cached_embedding = None
        if audio_encoder_service is not None:
            cached_embedding = audio_encoder_service.lookup_cached_embedding(
                fingerprint, encoder_token_count
            )
        else:
            pass
        if cached_embedding is None:
            features = extract_whisper_features(processor.feature_extractor, audio)
        else:
            pass

        audio_item = MultimodalDataItem(
            modality=Modality.AUDIO,
            hash=prepared.fingerprint_int,
            feature=features,
            model_specific_data={
                "audio_fingerprint": fingerprint,
                "num_audio_tokens": encoder_token_count,
            },
        )
        mm_inputs = MultimodalInputs(
            mm_items=[audio_item],
            num_image_tokens=encoder_token_count,
        )
        if audio_encoder_service is not None:
            if cached_embedding is None:
                audio_encoder_service.encode_item(audio_item)
            else:
                audio_encoder_service.attach_embedding(audio_item, cached_embedding)
        else:
            pass

        sampling_params = SamplingParams(
            max_new_tokens=request_max_new_tokens,
            temperature=temperature,
            top_p=1.0,
            repetition_penalty=repetition_penalty,
            stop_token_ids=[eos_token_id],
            logit_bias=language_token_bias if detect_language else logit_bias,
            custom_params=(
                {
                    "segment_timestamps": True,
                    "timestamp_begin_id": timestamp_begin_id,
                    "no_timestamps_token_id": no_timestamps_token_id,
                    "eos_token_id": eos_token_id,
                    "max_initial_timestamp_index": max_initial_timestamp_index,
                }
                if segment_timestamps
                else None
            ),
        )
        sampling_params.normalize(tokenizer=None)

        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=sampling_params,
            vocab_size=vocab_size,
            extra_key=fingerprint,
            custom_logit_processor=(
                timestamp_logit_processor if segment_timestamps else None
            ),
        )
        req.multimodal_inputs = mm_inputs
        req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        beam_search = (
            None
            if beam_width == 1
            else BeamSearchSettings(
                beam_width=beam_width,
                repetition_penalty=repetition_penalty,
                prompt_token_ids=tuple(prompt_token_ids),
                diversity_rate=beam_search_diversity_rate,
                diversity_mode=beam_search_diversity_mode,
                length_penalty=beam_search_length_penalty,
                early_stopping=beam_search_early_stopping,
                logit_rules=WhisperBeamLogitRules(
                    suppress_token_ids=suppress_token_ids,
                    begin_suppress_token_ids=begin_suppress_token_ids,
                    timestamp_params=(
                        WhisperTimestampParams(
                            segment_timestamps=True,
                            timestamp_begin_id=timestamp_begin_id,
                            no_timestamps_token_id=no_timestamps_token_id,
                            eos_token_id=eos_token_id,
                            max_initial_timestamp_index=max_initial_timestamp_index,
                            __req__=req,
                        )
                        if segment_timestamps
                        else None
                    ),
                ),
            )
        )

        start_of_transcript_prompt = StartOfTranscriptPrompt(
            prompt_key=(
                fingerprint,
                tuple(prompt_token_ids[: start_of_transcript_position + 1]),
            ),
            decoder_position=start_of_transcript_position,
        )
        if start_of_transcript is not None:
            start_of_transcript.expect(payload.request_id, start_of_transcript_prompt)
        else:
            pass

        return WhisperASRRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=req,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=request_max_new_tokens,
            temperature=temperature,
            audio_duration_s=audio_duration_s,
            language=language,
            detect_language=detect_language,
            segment_timestamps=segment_timestamps,
            alignment_encoder_states=(
                audio_item.precomputed_embeddings if return_word_timestamps else None
            ),
            engine_start_s=time.perf_counter(),
            stage_payload=payload,
            beam_search=beam_search,
            start_of_transcript_prompt=start_of_transcript_prompt,
        )

    def render_transcript(output_ids: list[int], segment_timestamps: bool) -> str:
        if segment_timestamps:
            return render_timestamped_text(
                tokenizer, output_ids, timestamp_begin_id=timestamp_begin_id
            )
        else:
            return tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    def result_adapter(data: WhisperASRRequestData) -> StagePayload | DeferredResult:
        payload = data.stage_payload
        output_ids = list(data.output_ids or [])
        if data.detect_language:
            text = id_to_language.get(output_ids[0], "") if output_ids else ""
        else:
            text = render_transcript(output_ids, data.segment_timestamps)
        n_best = (
            None
            if data.beam_hypotheses is None
            else [
                {
                    "text": render_transcript(
                        hypothesis.token_ids, data.segment_timestamps
                    ),
                    "cum_logprob": hypothesis.cumulative_logprob,
                    "score": hypothesis.score,
                    "finish_reason": hypothesis.finish_reason,
                    "token_ids": list(hypothesis.token_ids),
                    "token_logprobs": list(hypothesis.token_logprobs),
                }
                for hypothesis in data.beam_hypotheses
            ]
        )
        scores = (
            None
            if start_of_transcript is None or data.start_of_transcript_prompt is None
            else start_of_transcript.read(data.start_of_transcript_prompt.prompt_key)
        )
        if scores is None:
            no_speech_prob = None
            language_probability = None
        else:
            # A detection request reports the language it detected, a transcription the language its prompt names.
            if data.detect_language:
                language_token_id = output_ids[0] if output_ids else None
            else:
                language_token_id = data.prompt_token_ids[
                    data.start_of_transcript_prompt.decoder_position + 1
                ]
            language_column = start_of_transcript.language_columns.get(
                language_token_id
            )
            no_speech_prob = math.exp(scores[0])
            language_probability = (
                None
                if language_column is None
                else math.exp(scores[1 + language_column])
            )
        engine_time_s = (
            time.perf_counter() - data.engine_start_s if data.engine_start_s else 0.0
        )
        result = StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "text": text,
                "language": data.language,
                "duration_s": data.audio_duration_s,
                "asr_latency_s": engine_time_s,
                "finish_reason": data.finish_reason,
                "usage": {"engine_time_s": engine_time_s},
                "spec_tokens_details": data.spec_tokens_details,
                "n_best": n_best,
                "no_speech_prob": no_speech_prob,
                "language_probability": language_probability,
                "modality": "text",
            },
        )

        if data.alignment_encoder_states is not None and n_best is not None:
            assert word_aligner is not None
            # note (zhumengzhiren): At most one FP32 cost row per generated token plus a final boundary. Reserve the full encoder length before cropping.
            rows = sum(len(entry["token_ids"]) + 1 for entry in n_best)
            return DeferredResult(
                prepare=partial(word_aligner, data, result),
                buffer_bytes=rows
                * data.alignment_encoder_states.shape[0]
                * torch.float32.itemsize,
            )
        else:
            return result

    return request_builder, result_adapter


__all__ = [
    "MAX_PREV_CONTEXT_TOKENS",
    "WhisperASRRequestData",
    "WordAlignmentUnavailable",
    "make_whisper_scheduler_adapters",
]
