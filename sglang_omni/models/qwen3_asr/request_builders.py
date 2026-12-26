# SPDX-License-Identifier: Apache-2.0
"""StagePayload <-> SGLang request adapters for Qwen3-ASR.

Unlike Whisper (encoder-decoder, features consumed inside the model forward),
Qwen3-ASR is a Qwen3 causal LM that ingests audio as multimodal embeddings:
the prompt contains an <|audio_pad|> placeholder repeated once per audio
token, and the model's general_mm_embed_routine scatters the encoder output
into those positions. So request_builder must:
  * reuse a cached LM-ready embedding before mel extraction when available,
  * otherwise extract mel features (WhisperFeatureExtractor) + attention mask,
  * compute how many audio tokens the encoder will emit,
  * build the chat prompt with that many <|audio_pad|> tokens,
  * hand features or precomputed embeddings over as a MultimodalDataItem,
  * on a cache miss, submit encode and wait or return deferred admission.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Callable

import httpx
import torch
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
    Req,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase, WhisperFeatureExtractor

from sglang_omni.models.qwen3_asr.audio_lengths import (
    QWEN3_ASR_MAX_INPUT_SECONDS,
    QWEN3_ASR_OUTPUT_TOKENS_PER_SECOND,
    qwen3_asr_num_audio_tokens,
)
from sglang_omni.models.qwen3_asr.encoder_service import Qwen3ASRPreLMEncoderService
from sglang_omni.preprocessing.resource_connector import media_http_error
from sglang_omni.preprocessing.text import TemplateMessage, split_content_parts
from sglang_omni.preprocessing.transcription import PreparedAudio, prepare_audio
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend.request_data import (
    FINISH_LENGTH_KIND,
    SGLangARRequestData,
)
from sglang_omni.scheduling.token_text_streaming import (
    make_token_text_stream_output_builder,
)
from sglang_omni.scheduling.types import DeferredAdmission, RequestOutput
from sglang_omni.utils.audio import AudioDecodeError, audio_item_identity

from . import mrope_fast_path
from .languages import resolve_language

logger = logging.getLogger(__name__)

# A realtime refresh re-sends its segment from the start. The encoder attends within
# n_window_infer (800) mel-frame windows, so a completed window encodes the same alone
# or in the whole segment; giving each its own item keyed by its mel bytes lets the
# radix cache and the pre-LM encoder cache reuse it on the next refresh.
_REFRESH_WINDOW_FRAMES = 800
# The last frames' STFT reflects the segment end, so a window counts as completed only
# once the audio runs this many frames past it.
_REFRESH_WINDOW_MARGIN_FRAMES = 5


def refresh_window_spans(num_frames: int) -> list[tuple[int, int]]:
    completed = (
        max(0, num_frames - _REFRESH_WINDOW_MARGIN_FRAMES) // _REFRESH_WINDOW_FRAMES
    )
    spans = [
        (w * _REFRESH_WINDOW_FRAMES, (w + 1) * _REFRESH_WINDOW_FRAMES)
        for w in range(completed)
    ]
    spans.append((completed * _REFRESH_WINDOW_FRAMES, num_frames))
    return spans


@dataclass(frozen=True)
class AllEncoded:
    futures: tuple[object, ...]

    def done(self) -> bool:
        return all(future.done() for future in self.futures)

    def result(self, timeout: float | None = None) -> None:
        for future in self.futures:
            future.result(timeout)


_SAMPLE_RATE = 16000
# note (Wes): The scheduler packs top_k into an int32 tensor for each batch.
MAXIMUM_TOP_K: int = torch.iinfo(torch.int32).max

_AUDIO_START = "<|audio_start|>"
_AUDIO_PAD = "<|audio_pad|>"
_AUDIO_END = "<|audio_end|>"
_ASR_TEXT = "<asr_text>"
# Note(Audrey): the checkpoint's chat template emits this system turn even when
# empty; caller biasing text goes inside it.
_SYSTEM_PROMPT = "<|im_start|>system\n<|im_end|>\n"


def is_chat_input(inputs: object) -> bool:
    return isinstance(inputs, list) or (
        isinstance(inputs, dict) and "messages" in inputs
    )


def chat_bias_context(messages: list[TemplateMessage]) -> str | None:
    system_text: list[str] = []
    for message in messages:
        content = message["content"]
        if message["role"] != "system":
            continue
        elif isinstance(content, str):
            system_text.append(content)
        else:
            system_text.extend(
                part["text"] for part in content if part["type"] == "text"
            )
    # Strip like the transcription prompt, and keep each system message or text
    # part on its own line so hints do not run together.
    context = "\n".join(text.strip() for text in system_text if text.strip())
    if _AUDIO_PAD in context:
        raise ValueError(
            f"Qwen3-ASR system text contains a disallowed special token: {_AUDIO_PAD}"
        )
    else:
        return context or None


def prepare_asr_input(
    payload: StagePayload, max_chat_audio_s: float
) -> tuple[PreparedAudio, str | None]:
    """Resolve a transcription upload or a single chat clip and its biasing text."""
    inputs = payload.request.inputs
    if not is_chat_input(inputs):
        context = (payload.request.params or {}).get("prompt")
        audio = prepare_audio(
            payload, source_name="Qwen3-ASR", target_sample_rate=_SAMPLE_RATE
        )
        bias_context = str(context).strip() if context else None
        return audio, bias_context or None
    elif isinstance(inputs, dict):
        messages, media = split_content_parts(inputs["messages"])
        media.audios.extend(inputs.get("audios", []))
        media.images.extend(inputs.get("images", []))
        media.videos.extend(inputs.get("videos", []))
    else:
        messages, media = split_content_parts(inputs)

    if media.images or media.videos:
        raise ValueError("Qwen3-ASR does not support image or video chat content parts")
    elif len(media.audios) != 1 or not media.audios[0]:
        raise ValueError(
            "Qwen3-ASR requires exactly one audio clip in chat content parts or audios"
        )
    else:
        bias_context = chat_bias_context(messages)
        audio = prepare_audio(
            payload,
            source_name="Qwen3-ASR",
            target_sample_rate=_SAMPLE_RATE,
            source_resolver=lambda _: media.audios[0],
            max_duration_s=max_chat_audio_s,
        )
        return audio, bias_context


def system_turn(context: str | None) -> str:
    if not context:
        return _SYSTEM_PROMPT
    else:
        pass
    return f"<|im_start|>system\n{context}<|im_end|>\n"


@dataclass
class Qwen3ASRRequestData(SGLangARRequestData):
    enforce_request_limits: bool = True
    prompt_token_ids: list[int] | None = None
    output_ids: list[int] | None = None
    audio_duration_s: float = 0.0
    language: str | None = None
    engine_start_s: float = 0.0
    streaming_prefix_text: str = ""


def decode_token_ids(
    tokenizer: PreTrainedTokenizerBase,
    token_ids: list[int],
    skip_special_tokens: bool,
) -> str:
    try:
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
    except TypeError:
        return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)


def find_subsequence(values: list[int], pattern: list[int]) -> int | None:
    if not pattern:
        return None
    else:
        pass
    limit = len(values) - len(pattern) + 1
    for start in range(max(limit, 0)):
        if values[start : start + len(pattern)] == pattern:
            return start
        else:
            pass
    return None


def encode_literal(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, add_special_tokens=False))
    else:
        pass
    encoded = tokenizer(text, add_special_tokens=False)
    if hasattr(encoded, "input_ids"):
        input_ids = encoded.input_ids
    else:
        input_ids = encoded["input_ids"]
    return list(input_ids)


def retained_streaming_prefix(
    tokenizer: PreTrainedTokenizerBase, text: str, rollback_tokens: int
) -> tuple[list[int], str]:
    token_ids = encode_literal(tokenizer, text)
    retained = token_ids[: max(len(token_ids) - rollback_tokens, 0)]
    while retained:
        decoded = decode_token_ids(tokenizer, retained, skip_special_tokens=False)
        try:
            decoded.encode("utf-8")
        except UnicodeEncodeError:
            retained.pop()
            continue
        if decoded.endswith("\ufffd"):
            retained.pop()
            continue
        else:
            pass
        return retained, decoded
    return [], ""


def make_qwen3_asr_scheduler_adapters(
    *,
    tokenizer: PreTrainedTokenizerBase,
    max_new_tokens: int,
    feature_extractor: WhisperFeatureExtractor | None = None,
    context_length: int | None = None,
    audio_encoder_service: Qwen3ASRPreLMEncoderService | None = None,
    should_wait_for_encode: Callable[[], bool] | None = None,
    greedy_only: bool = False,
    supports_presence_penalty: bool = True,
    split_refresh_windows: bool = True,
    max_chat_audio_s: float = QWEN3_ASR_MAX_INPUT_SECONDS,
) -> tuple[
    Callable[
        [StagePayload], Qwen3ASRRequestData | DeferredAdmission[Qwen3ASRRequestData]
    ],
    Callable[[Qwen3ASRRequestData], StagePayload],
]:
    if feature_extractor is None:
        raise ValueError("Qwen3-ASR processor is missing a feature_extractor")
    else:
        pass

    audio_pad_token_id = int(tokenizer.convert_tokens_to_ids(_AUDIO_PAD))
    eos_token_id = int(tokenizer.eos_token_id)
    # note (Xinyu): added tokens such as <asr_text> live above
    # tokenizer.vocab_size. Req uses this bound to reject invalid model outputs,
    # so include the added tokens.
    vocab_size = len(tokenizer)
    asr_text_token_ids = encode_literal(tokenizer, _ASR_TEXT)

    @lru_cache(maxsize=None)
    def _prompt_parts(
        language: str | None, context: str | None = None
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        prompt = system_turn(context) + (
            f"<|im_start|>user\n"
            f"{_AUDIO_START}{_AUDIO_PAD}{_AUDIO_END}"
            f"<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        if language is not None:
            prompt += f"language {language}<asr_text>"
        else:
            pass
        template_ids = tokenizer(prompt, add_special_tokens=False).input_ids
        pad_positions = [
            index
            for index, token_id in enumerate(template_ids)
            if token_id == audio_pad_token_id
        ]
        if len(pad_positions) != 1:
            raise ValueError(
                "Qwen3-ASR prompt template must contain exactly one audio pad token"
            )
        else:
            pass
        audio_pad_index = pad_positions[0]
        return (
            tuple(template_ids[:audio_pad_index]),
            tuple(template_ids[audio_pad_index + 1 :]),
        )

    def _build_prompt_ids(
        num_audio_tokens: int,
        language: str | None,
        context: str | None,
        streaming_prefix_token_ids: list[int],
    ) -> list[int]:
        prefix_ids, suffix_ids = _prompt_parts(language, context)
        return [
            *prefix_ids,
            *([audio_pad_token_id] * num_audio_tokens),
            *suffix_ids,
            *streaming_prefix_token_ids,
        ]

    def _validate_context_budget(
        input_ids: list[int], request_max_new_tokens: int
    ) -> None:
        if (
            context_length is not None
            and len(input_ids) + request_max_new_tokens > context_length - 1
        ):
            raise ValueError(
                "Qwen3-ASR request is longer than the model's context length "
                f"({len(input_ids)} prompt/audio tokens + "
                f"{request_max_new_tokens} max_new_tokens > "
                f"{context_length - 1} usable tokens); "
                "reduce max_new_tokens or split the audio"
            )
        else:
            pass

    def request_builder(
        payload: StagePayload,
    ) -> Qwen3ASRRequestData | DeferredAdmission[Qwen3ASRRequestData]:
        params = payload.request.params or {}
        is_streaming_refresh = params.get("_asr_streaming") is True
        streaming_prefix = params.get("_asr_streaming_prefix_text")
        rollback_tokens = int(params.get("_asr_streaming_rollback_tokens", 0))
        streaming_prefix_token_ids, retained_prefix_text = (
            retained_streaming_prefix(
                tokenizer, streaming_prefix or "", rollback_tokens
            )
            if is_streaming_refresh and streaming_prefix
            else ([], "")
        )
        is_chat = is_chat_input(payload.request.inputs)
        chat_params = params if is_chat else {}
        top_k = chat_params.get("top_k", -1)
        temperature = float(params.get("temperature") or 0.0)
        if greedy_only and temperature != 0.0:
            raise ValueError(
                "This Qwen3-ASR configuration supports only greedy decoding; "
                "set temperature=0"
            )
        elif top_k is not None and top_k > MAXIMUM_TOP_K:
            raise ValueError(
                "Invalid Qwen3-ASR chat sampling parameters: "
                f"top_k must be at most {MAXIMUM_TOP_K}, got {top_k}."
            )
        else:
            pass
        explicit_max_new_tokens = params.get("max_new_tokens")
        sampling_params = SamplingParams(
            max_new_tokens=explicit_max_new_tokens,
            temperature=temperature,
            top_p=chat_params.get("top_p", 1.0),
            top_k=top_k,
            min_p=chat_params.get("min_p", 0.0),
            presence_penalty=chat_params.get("presence_penalty", 0.0),
            repetition_penalty=float(params.get("repetition_penalty", 1.0)),
            sampling_seed=chat_params.get("seed"),
            stop_token_ids=[eos_token_id],
        )
        sampling_params.normalize(tokenizer=None)
        if not supports_presence_penalty and sampling_params.presence_penalty != 0.0:
            raise ValueError(
                "Invalid Qwen3-ASR chat sampling parameters: "
                "Torch MPS does not support presence_penalty"
            )
        elif is_chat:
            try:
                sampling_params.verify(vocab_size)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid Qwen3-ASR chat sampling parameters: {exc}"
                ) from exc
        else:
            pass
        language = params.get("language")
        requested_language = None if language is None else str(language)
        forced_language = (
            None if requested_language is None else resolve_language(requested_language)
        )
        try:
            prepared, bias_context = prepare_asr_input(payload, max_chat_audio_s)
        except httpx.HTTPError as exc:
            raise media_http_error(exc, str(exc.request.url)) from exc
        except AudioDecodeError as exc:
            raise ValueError(
                "Qwen3-ASR could not decode the uploaded audio; provide a valid "
                "audio file."
            ) from exc
        audio = prepared.waveform
        audio_duration_s = prepared.duration_s
        fingerprint = prepared.fingerprint

        if explicit_max_new_tokens is not None:
            request_max_new_tokens = int(explicit_max_new_tokens)
        else:
            request_max_new_tokens = max(
                int(max_new_tokens),
                math.ceil(audio_duration_s * QWEN3_ASR_OUTPUT_TOKENS_PER_SECOND),
            )

        estimated_audio_tokens = None
        if context_length is not None or audio_encoder_service is not None:
            try:
                hop_length = int(feature_extractor.hop_length)
            except AttributeError as exc:
                raise ValueError(
                    "Qwen3-ASR feature extractor is missing its hop length"
                ) from exc
            if hop_length <= 0:
                raise ValueError(
                    "Qwen3-ASR feature extractor has an invalid hop length"
                )
            else:
                pass
            estimated_mel_frames = len(audio) // hop_length
            estimated_audio_tokens = qwen3_asr_num_audio_tokens(estimated_mel_frames)
        else:
            pass

        cached_embedding = None
        if audio_encoder_service is not None:
            assert estimated_audio_tokens is not None
            cached_embedding = audio_encoder_service.lookup_cached_embedding(
                fingerprint, estimated_audio_tokens
            )
        else:
            pass

        estimated_input_ids = None
        if context_length is not None:
            assert estimated_audio_tokens is not None
            # WhisperFeatureExtractor emits floor(samples / hop_length) frames.
            # Check the resulting prompt before the mel FFT so requests that
            # cannot fit the configured context do not consume preprocessing
            # memory and CPU.
            estimated_input_ids = _build_prompt_ids(
                estimated_audio_tokens,
                forced_language,
                bias_context,
                streaming_prefix_token_ids,
            )

            if explicit_max_new_tokens is None:
                remaining = context_length - 1 - len(estimated_input_ids)
                if remaining >= int(max_new_tokens):
                    request_max_new_tokens = min(request_max_new_tokens, remaining)
                else:
                    pass
            else:
                pass

            _validate_context_budget(estimated_input_ids, request_max_new_tokens)
        else:
            pass

        sampling_params.max_new_tokens = request_max_new_tokens
        if cached_embedding is None:
            # note (Jeffro Qu): unlike Whisper's default 30s window, here we pad the mel to the clip's true length.
            # WhisperFeatureExtractor defaults to padding="max_length", padding every clip to nb_max_frames=3000 (~30s),
            # so a short clip pays the full 30s of mel FFT on silence.
            # This is safe for Qwen3-ASR because its encoder is variable-length and keeps only the
            # valid frames via feature_attention_mask; vanilla Whisper's fixed-length encoder would instead break on padding="longest" (see ref: transformers#26241).
            # refs:
            #  https://github.com/huggingface/transformers/blob/main/src/transformers/models/whisper/feature_extraction_whisper.py
            #  https://github.com/huggingface/transformers/issues/26241
            extracted = feature_extractor(
                audio,
                sampling_rate=_SAMPLE_RATE,
                return_tensors="pt",
                return_attention_mask=True,
                padding="longest",
                # note (Junnan Li): Qwen3-ASR's encoder accepts mel sequences beyond
                # Whisper's 30-second window, so preprocessing must not truncate them.
                truncation=False,
            )
            features = extracted.input_features
            feature_attention_mask = getattr(extracted, "attention_mask", None)
            if feature_attention_mask is None:
                # WhisperFeatureExtractor normally returns one; fall back to all-valid.
                feature_attention_mask = torch.ones(
                    (features.shape[0], features.shape[-1]), dtype=torch.long
                )
            else:
                pass
            # note (Jeffro Qu): get_audio_feature uses the mask to select valid
            # frames; its no-mask branch transposes wrong, so the mask path must be taken.
            num_mel_frames = int(feature_attention_mask.sum().item())
            num_audio_tokens = int(qwen3_asr_num_audio_tokens(num_mel_frames))
            logger.debug(
                f"[qwen3-asr] mel_frames={num_mel_frames} "
                f"num_audio_tokens={num_audio_tokens} feat_shape={tuple(features.shape)}"
            )
        else:
            features = None
            feature_attention_mask = None
            assert estimated_audio_tokens is not None
            num_audio_tokens = estimated_audio_tokens

        input_ids = (
            estimated_input_ids
            if estimated_input_ids is not None
            and num_audio_tokens == estimated_audio_tokens
            else _build_prompt_ids(
                num_audio_tokens,
                forced_language,
                bias_context,
                streaming_prefix_token_ids,
            )
        )
        _validate_context_budget(input_ids, request_max_new_tokens)

        spans = (
            refresh_window_spans(features.shape[-1])
            if is_streaming_refresh and split_refresh_windows and features is not None
            else []
        )
        if len(spans) > 1:
            # The windows' 32-byte identities isolate them in the radix tree, so the
            # whole-segment extra_key would only stop the next refresh from reusing them.
            audio_start = input_ids.index(audio_pad_token_id)
            window_ids = input_ids[:audio_start]
            audio_items = []
            for begin, end in spans:
                window = features[:, :, begin:end].contiguous()
                window_tokens = int(qwen3_asr_num_audio_tokens(end - begin))
                digest = hashlib.blake2b(window.numpy().tobytes(), digest_size=32)
                item = MultimodalDataItem(
                    modality=Modality.AUDIO,
                    feature=window,
                    model_specific_data={
                        "feature_attention_mask": torch.ones(
                            (1, end - begin), dtype=feature_attention_mask.dtype
                        ),
                        "num_audio_tokens": window_tokens,
                        "audio_fingerprint": f"window:{digest.hexdigest()}",
                    },
                )
                item.set_identity(digest.digest())
                item.offsets = [(len(window_ids), len(window_ids) + window_tokens - 1)]
                window_ids.extend(item.padding_sequence(window_tokens))
                audio_items.append(item)
            if len(window_ids) - audio_start != num_audio_tokens:
                raise RuntimeError(
                    f"Qwen3-ASR refresh windows hold {len(window_ids) - audio_start} "
                    f"audio tokens, expected {num_audio_tokens}"
                )
            else:
                pass
            input_ids = window_ids + input_ids[audio_start + num_audio_tokens :]
            extra_key = None
        else:
            audio_item = MultimodalDataItem(
                modality=Modality.AUDIO,
                feature=features,
                model_specific_data={
                    "feature_attention_mask": feature_attention_mask,
                    # note (luojiaxuan): the pre-LM encoder service reads these to
                    # split batched encoder output and key its embedding cache.
                    "num_audio_tokens": num_audio_tokens,
                    "audio_fingerprint": fingerprint,
                },
            )
            # general_mm_embed_routine locates audio positions by matching each
            # item's pad_value against input_ids. The omni scheduler does not run
            # pad_input_ids for us, so compute the pad_value, replace the
            # <|audio_pad|> placeholders with it, and record the placeholder span as
            # item.offsets. SGLang treats offsets as inclusive.
            audio_item.set_identity(audio_item_identity(fingerprint))
            audio_start = input_ids.index(audio_pad_token_id)
            input_ids = [
                audio_item.pad_value if tok == audio_pad_token_id else tok
                for tok in input_ids
            ]
            audio_item.offsets = [(audio_start, audio_start + num_audio_tokens - 1)]
            audio_items = [audio_item]
            extra_key = fingerprint

        mm_inputs = MultimodalInputs(
            mm_items=audio_items,
            num_image_tokens=num_audio_tokens,
        )
        mm_inputs.audio_token_id = audio_pad_token_id
        # sglang indexes mm_input.mrope_positions[:, start:end] during prefill and
        # does not compute a default, so we must supply it. Qwen3-ASR's MRoPE is
        # degenerate for ASR (all 3 sections share the text position), i.e. plain
        # 1-D positions broadcast to shape [3, seq_len].
        seq_len = len(input_ids)
        positions = torch.arange(seq_len, dtype=torch.long)
        mm_inputs.mrope_positions = positions.unsqueeze(0).expand(3, -1).clone()
        mm_inputs.mrope_position_delta = torch.zeros((1, 1), dtype=torch.long)
        # Mark the input as degenerate-mrope so the decode and speculative fast
        # paths (mrope_fast_path.py) can skip the per-request delta work for it.
        setattr(mm_inputs, mrope_fast_path.DEGENERATE_MROPE_FLAG, True)

        logger.debug(
            f"[qwen3-asr] sampling temp={temperature} "
            f"max_new_tokens={request_max_new_tokens} params={dict(params)}"
        )
        if audio_encoder_service is not None and cached_embedding is not None:
            audio_encoder_service.attach_embedding(audio_items[0], cached_embedding)
        else:
            pass

        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=input_ids,
            sampling_params=sampling_params,
            vocab_size=vocab_size,
            extra_key=extra_key,
        )
        req.multimodal_inputs = mm_inputs
        req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

        req_data = Qwen3ASRRequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=req,
            prompt_token_ids=input_ids,
            max_new_tokens=request_max_new_tokens,
            temperature=temperature,
            audio_duration_s=audio_duration_s,
            language=requested_language,
            engine_start_s=time.perf_counter(),
            streaming_prefix_text=retained_prefix_text,
            stage_payload=payload,
        )
        if audio_encoder_service is None or cached_embedding is not None:
            return req_data
        else:
            pass
        # note (guozhihao-224): a request is only admitted with its complete
        # LM-ready embedding. Submit after validation so a failed encode
        # never reaches the waiting queue. Wait in this worker when the
        # build queue still fits the pool so encode_item keeps its timeout
        # and failed counting; otherwise return deferred admission so
        # other builds can overlap encode.
        if should_wait_for_encode is not None and should_wait_for_encode():
            for item in audio_items:
                audio_encoder_service.encode_item(item)
            return req_data
        else:
            pass
        return DeferredAdmission(
            value=req_data,
            ready=(
                audio_encoder_service.submit_item(audio_items[0])
                if len(audio_items) == 1
                else AllEncoded(
                    tuple(
                        audio_encoder_service.submit_item(item) for item in audio_items
                    )
                )
            ),
        )

    def result_adapter(data: Qwen3ASRRequestData) -> StagePayload:
        payload = data.stage_payload
        output_ids = list(data.output_ids or [])
        # Keep the marker handling at token level. Byte-level BPE decode->encode
        # is not an identity transform for all whitespace/Unicode transcripts.
        if logger.isEnabledFor(logging.DEBUG):
            raw = decode_token_ids(tokenizer, output_ids, skip_special_tokens=False)
            logger.debug(
                f"[qwen3-asr] n_out={len(output_ids)} ids={output_ids[:40]} raw={raw!r}"
            )
        else:
            pass
        asr_text_idx = find_subsequence(output_ids, asr_text_token_ids)
        detected_language = None
        if data.language is None and asr_text_idx is not None:
            prefix = decode_token_ids(
                tokenizer,
                output_ids[:asr_text_idx],
                skip_special_tokens=True,
            ).strip()
            label, separator, value = prefix.partition(" ")
            if separator and label.casefold() == "language":
                detected_language = value.strip() or None
                # The official parser treats this sentinel as unknown
                # language (and leaves any transcript tail untouched).
                if (
                    detected_language is not None
                    and detected_language.casefold() == "none"
                ):
                    detected_language = None
                else:
                    pass
            elif prefix:
                detected_language = prefix
            else:
                pass
        else:
            pass
        transcript_ids = (
            output_ids[asr_text_idx + len(asr_text_token_ids) :]
            if asr_text_idx is not None
            else output_ids
        )
        continuation = decode_token_ids(
            tokenizer, transcript_ids, skip_special_tokens=True
        )
        is_chat = is_chat_input(payload.request.inputs)
        # note (Wes): max_tokens can cut off the prefix before <asr_text>. After it, "language" may be transcript text.
        if (
            is_chat
            and data.language is None
            and asr_text_idx is None
            and data.finish_reason == FINISH_LENGTH_KIND
            and continuation.partition(" ")[0].casefold() == "language"
        ):
            transcript = ""
        else:
            transcript = f"{data.streaming_prefix_text}{continuation}"
        engine_time_s = (
            time.perf_counter() - data.engine_start_s if data.engine_start_s else 0.0
        )
        usage: dict[str, float | int] = {"engine_time_s": engine_time_s}
        if is_chat:
            assert data.prompt_token_ids is not None
            usage["prompt_tokens"] = len(data.prompt_token_ids)
            usage["completion_tokens"] = len(output_ids)
        else:
            pass
        resolved_language = data.language or detected_language
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "text": transcript,
                "language": resolved_language,
                "duration_s": data.audio_duration_s,
                "asr_latency_s": engine_time_s,
                "finish_reason": data.finish_reason,
                "usage": usage,
                "spec_tokens_details": data.spec_tokens_details,
                "modality": "text",
            },
        )

    return request_builder, result_adapter


def make_qwen3_asr_stream_output_builder(
    tokenizer: PreTrainedTokenizerBase,
    eos_token_id: int | None = None,
    min_emit_interval_s: float = 0.0,
) -> Callable[
    [str, Qwen3ASRRequestData, RequestOutput | SimpleNamespace], list[OutgoingMessage]
]:
    tokenizer_eos = tokenizer.eos_token_id
    resolved_eos = (
        eos_token_id
        if eos_token_id is not None
        else (int(tokenizer_eos) if tokenizer_eos is not None else None)
    )
    asr_text_token_ids = encode_literal(tokenizer, _ASR_TEXT)
    if not asr_text_token_ids:
        raise ValueError("Qwen3-ASR tokenizer produced no <asr_text> token IDs")
    else:
        pass

    token_stream_builder = make_token_text_stream_output_builder(
        decode_fn=lambda ids: decode_token_ids(
            tokenizer, ids, skip_special_tokens=True
        ),
        build_message_data=lambda delta: {
            "text": delta,
            "modality": "text",
            "stage_name": "asr",
        },
        build_message_metadata=lambda token_id: {
            "modality": "text",
            "token_id": token_id,
        },
        pending_ids_attr="_qwen3_asr_stream_pending_ids",
        last_emit_attr="_qwen3_asr_stream_last_emit_t",
        eos_token_id=resolved_eos,
        min_emit_interval_s=min_emit_interval_s,
        allow_terminal_flush=True,
        emit_trailing_replacement_on_terminal=True,
    )

    def _build_stream_output(
        request_id: str,
        req_data: Qwen3ASRRequestData,
        req_output: RequestOutput | SimpleNamespace,
    ) -> list[OutgoingMessage]:
        req = req_data.req
        if req is None:
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass
        stage_payload = req_data.stage_payload
        if stage_payload is None or not (stage_payload.request.params or {}).get(
            "stream", False
        ):
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass

        # note (Xinyu): Auto-language output starts with
        # language <name><asr_text>; suppress it until the transcript marker.
        if req_data.language is not None:
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass
        try:
            transcript_started = (
                req._qwen3_asr_stream_transcript_started
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        except AttributeError:
            transcript_started = False
        if transcript_started:
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass

        token_data = req_output.data
        if token_data is None:
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass
        try:
            token_id = int(token_data)
        except (TypeError, ValueError):
            return token_stream_builder(request_id, req_data, req_output)
        if resolved_eos is not None and token_id == resolved_eos:
            return token_stream_builder(request_id, req_data, req_output)
        else:
            pass

        try:
            matched = int(
                req._qwen3_asr_stream_marker_match_len
            )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        except AttributeError:
            matched = 0
        candidate = [*asr_text_token_ids[:matched], token_id]
        matched = 0
        for prefix_len in range(min(len(asr_text_token_ids), len(candidate)), 0, -1):
            if candidate[-prefix_len:] == asr_text_token_ids[:prefix_len]:
                matched = prefix_len
                break
            else:
                pass

        if matched == len(asr_text_token_ids):
            req._qwen3_asr_stream_transcript_started = True  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            req._qwen3_asr_stream_marker_match_len = 0  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        else:
            req._qwen3_asr_stream_marker_match_len = matched  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        return []

    def _flush_stream_output(
        request_id: str, req_data: Qwen3ASRRequestData
    ) -> list[OutgoingMessage]:
        return token_stream_builder.flush(request_id, req_data)  # type: ignore[attr-defined]

    _build_stream_output.flush = _flush_stream_output  # type: ignore[attr-defined]
    return _build_stream_output


__all__ = [
    "Qwen3ASRRequestData",
    "make_qwen3_asr_scheduler_adapters",
    "make_qwen3_asr_stream_output_builder",
]
