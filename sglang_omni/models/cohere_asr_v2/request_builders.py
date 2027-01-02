# SPDX-License-Identifier: Apache-2.0
"""StagePayload <-> SGLang request adapters for Cohere ASR v2."""

from __future__ import annotations

import logging
import time
from array import array
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.modality import Modality
from sglang.srt.sampling.sampling_params import SamplingParams
from transformers import PreTrainedTokenizerBase
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
)
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.encoder_service import (
    CohereAsrV2PreLMEncoderService,
)
from sglang_omni.models.cohere_asr_v2.host_log_mel import (
    HostLogMelExtractor,
    max_single_chunk_seconds,
)
from sglang_omni.models.cohere_asr_v2.mel_features import (
    dither_noise,
    dithered_waveform,
)
from sglang_omni.models.cohere_asr_v2.resample import (
    fits_device_resample,
    resampled_length,
)
from sglang_omni.models.cohere_asr_v2.source_rate_audio import (
    prepare_audio_at_source_rate,
)
from sglang_omni.models.cohere_asr_v2.timestamps import CohereAsrV2TimestampAligner
from sglang_omni.preprocessing.transcription import prepare_audio
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.exact_text_streaming import ExactTextStreamState
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.sglang_backend import SGLangARRequestData
from sglang_omni.scheduling.types import DeferredAdmission, RequestOutput
from sglang_omni.utils.audio import cached_resample

if TYPE_CHECKING:
    from sglang_omni.models.cohere_asr_v2.sglang_model import (
        CohereAsrV2ForConditionalGeneration,
    )
else:
    pass

logger = logging.getLogger(__name__)

TranscriptMode = Literal["verbatim", "clean"]


class TranscriptDecoder:
    """Decode output ids to text without a trailing partial character.

    The tokenizer spells rare characters as byte-fallback tokens and decodes a
    run of byte tokens together: when the run ends inside a UTF-8 sequence, the
    whole run (including characters it already completed) becomes U+FFFD. A
    streamed prefix could then lose a character it had already emitted, so the
    trailing incomplete byte tokens are left out until the character completes.
    """

    MAX_PARTIAL_BYTES = 3

    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer
        self.byte_token_ids = frozenset(
            token_id
            for token, token_id in tokenizer.get_vocab().items()
            if len(token) == 6 and token.startswith("<0x") and token.endswith(">")
        )

    def __call__(self, token_ids: list[int]) -> str:
        text = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        if not text.endswith("\ufffd"):
            return text
        else:
            pass
        for drop in range(1, min(self.MAX_PARTIAL_BYTES, len(token_ids)) + 1):
            if token_ids[-drop] not in self.byte_token_ids:
                break
            else:
                pass
            trimmed = self.tokenizer.decode(token_ids[:-drop], skip_special_tokens=True)
            if not trimmed.endswith("\ufffd"):
                return trimmed
            else:
                pass
        return text


# Copied from prompt_slots in the checkpoint's processor_config.json.
SUPPORTED_LANGUAGES = frozenset(
    ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
)
AUTO_LANGUAGE_TOKEN = "<|unklang|>"
PROMPT_PREFIX_TOKENS = ("▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>")
# Every decoder prompt is the prefix, the transcript mode and the language token.
DECODER_PROMPT_LENGTH = len(PROMPT_PREFIX_TOKENS) + 2
# The served transcript mode until the API carries one.
DEFAULT_TRANSCRIPT_MODE: TranscriptMode = "verbatim"


@dataclass
class CohereAsrV2RequestData(SGLangARRequestData):
    prompt_token_ids: list[int] | None = None
    output_ids: list[int] | None = None
    audio_duration_s: float = 0.0
    language: str | None = None
    engine_start_s: float = 0.0
    text_stream_state: ExactTextStreamState | None = None
    alignment_features: torch.Tensor | None = None
    alignment_sample_rate: int | None = None
    alignment_dither: torch.Tensor | None = None


def resolve_language(language: str | None) -> str | None:
    """Return the prompt language code, or None to let the model detect it."""
    if language is None:
        return None
    else:
        pass
    code = language.strip().casefold().replace("_", "-").split("-")[0]
    if code == "cn":
        code = "zh"
    else:
        pass
    if code not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language: {language!r}. Use one of "
            f"{', '.join(sorted(SUPPORTED_LANGUAGES))}, or omit it to detect the language."
        )
    else:
        pass
    return code


def build_decoder_prompt_ids(
    tokenizer: PreTrainedTokenizerBase,
    language: str | None,
    transcript_mode: TranscriptMode,
) -> list[int]:
    """Token ids the decoder starts from, ending with the language token."""
    language_token = AUTO_LANGUAGE_TOKEN if language is None else f"<|{language}|>"
    prompt_tokens = [*PROMPT_PREFIX_TOKENS, f"<|{transcript_mode}|>", language_token]
    prompt_ids = tokenizer.convert_tokens_to_ids(prompt_tokens)
    assert tokenizer.unk_token_id not in prompt_ids, (prompt_tokens, prompt_ids)
    return prompt_ids


def make_cohere_asr_v2_scheduler_adapters(
    *,
    tokenizer: PreTrainedTokenizerBase,
    feature_extractor: CohereAsrFeatureExtractor,
    hf_config: CohereAsrV2Config,
    model: CohereAsrV2ForConditionalGeneration,
    decoder_max_length: int,
    audio_encoder_service: CohereAsrV2PreLMEncoderService | None,
    alignment_tokenizer: PreTrainedTokenizerBase | None = None,
    device_mel_features: bool = False,
    device_resample: bool = False,
) -> tuple[
    Callable[
        [StagePayload],
        CohereAsrV2RequestData | DeferredAdmission[CohereAsrV2RequestData],
    ],
    Callable[[CohereAsrV2RequestData], StagePayload],
]:
    """Build the request builder and result adapter; decoder_max_length counts prompt and output.

    With device_mel_features the audio item carries the [1, samples] waveform with
    the extractor's dither already added, and the model computes its log-mel
    features on the encoder's device. With device_resample a waveform that is not
    at the extractor's rate keeps its own rate and no dither; the model resamples
    it there first and then adds the noise the item carries as audio_dither. A
    rate that fits_device_resample keeps off the device is resampled here
    instead, and that clip is dithered here like a 16 kHz one.
    """
    sample_rate = int(feature_extractor.sampling_rate)
    max_duration_s = max_single_chunk_seconds(feature_extractor)
    eos_token_id = int(tokenizer.eos_token_id)
    pad_token_id = int(hf_config.pad_token_id)
    vocab_size = int(hf_config.vocab_size)
    decode_transcript = TranscriptDecoder(tokenizer)
    timestamp_aligner = (
        CohereAsrV2TimestampAligner(
            tokenizer=tokenizer,
            alignment_tokenizer=alignment_tokenizer,
            sampling_rate=sample_rate,
            hop_length=feature_extractor.hop_length,
            subsampling_factor=hf_config.encoder_config.subsampling_factor,
        )
        if alignment_tokenizer is not None
        else None
    )
    log_mel = HostLogMelExtractor(feature_extractor)
    # The fewest samples whose features keep one log-mel frame.
    min_audio_samples = log_mel.hop_length + log_mel.n_fft % 2
    encoder_frames_by_mel_frames = encoder_output_lengths(
        hf_config.encoder_config,
        torch.arange(log_mel.mel_frame_count(int(max_duration_s * sample_rate)) + 1),
    ).tolist()
    logger.info(
        "Cohere ASR v2 ends a one-log-mel-frame clip after its first token "
        "(its features are all NaN)"
    )

    def request_builder(
        payload: StagePayload,
    ) -> CohereAsrV2RequestData | DeferredAdmission[CohereAsrV2RequestData]:
        params = payload.request.params or {}
        if params.get("return_word_timestamps") and (
            timestamp_aligner is None or model.alignment_head is None
        ):
            raise ValueError(
                "return_word_timestamps requires an alignment tokenizer and head"
            )
        else:
            pass
        raw_language = params.get("language")
        language = resolve_language(None if raw_language is None else str(raw_language))
        temperature = float(params.get("temperature") or 0.0)
        if device_resample:
            prepared = prepare_audio_at_source_rate(
                payload,
                source_name="Cohere ASR v2",
                target_sample_rate=sample_rate,
                max_duration_s=max_duration_s,
            )
        else:
            prepared = prepare_audio(
                payload,
                source_name="Cohere ASR v2",
                target_sample_rate=sample_rate,
                max_duration_s=max_duration_s,
            )
        waveform = prepared.waveform
        waveform_sample_rate = prepared.sample_rate
        if waveform_sample_rate != sample_rate and not fits_device_resample(
            waveform_sample_rate, sample_rate
        ):
            # note (0xjeffro): the encoder would resample this rate on the host,
            # on the thread that encodes every request's audio; here it holds up
            # only this request, as the host loader's resampling did.
            waveform = cached_resample(
                torch.from_numpy(waveform), waveform_sample_rate, sample_rate, None
            ).numpy()
            waveform_sample_rate = sample_rate
        else:
            pass
        # note (0xjeffro): with device resampling the waveform may still be at its upload rate; the frame check counts the samples the encoder resamples it to.
        num_samples = resampled_length(
            int(waveform.shape[0]), waveform_sample_rate, sample_rate
        )
        if log_mel.mel_frame_count(num_samples) < 1:
            # note (0xjeffro): a clip without a log-mel frame fails the encoder's subsampling convolution alone and is transcribed from padding in a batch; "accepts audio up to" makes the reply an HTTP 400.
            raise ValueError(
                f"Cohere ASR v2 audio is too short to transcribe: it accepts audio up to "
                f"{max_duration_s} seconds and no shorter than "
                f"{min_audio_samples / sample_rate:g} seconds ({min_audio_samples} "
                f"samples at {sample_rate} Hz), got {num_samples} samples at {sample_rate} Hz "
                f"after resampling"
            )
        else:
            pass
        if device_mel_features:
            waveform = torch.as_tensor(waveform, dtype=torch.float32)
            # The rate the model resamples the waveform from on its device.
            waveform_data = {"audio_sample_rate": waveform_sample_rate}
            if waveform_sample_rate == sample_rate:
                features = dithered_waveform(feature_extractor, waveform)[None]
            else:
                # note (0xjeffro): the extractor dithers the resampled clip, which
                # only exists on the encoder's device; its noise is drawn here so
                # that only the addition is left there.
                features = waveform.flatten()[None]
                noise = dither_noise(feature_extractor, num_samples)
                if noise is not None:
                    waveform_data["audio_dither"] = noise
                else:
                    pass
            mel_frames = log_mel.mel_frame_count(num_samples)
        else:
            # note (0xjeffro): the extractor's mask leaves out its last frame; keeping
            # only the masked frames encodes the same states as passing the mask to
            # the encoder.
            features = log_mel(waveform)
            mel_frames = features.shape[1]
            waveform_data = {}
        encoder_frames = encoder_frames_by_mel_frames[mel_frames]

        transcript_mode = params.get("transcript_mode", DEFAULT_TRANSCRIPT_MODE)
        if transcript_mode not in ("verbatim", "clean"):
            raise ValueError(
                f"Unsupported transcript_mode: {transcript_mode!r}; use verbatim or clean"
            )
        else:
            pass
        prompt_token_ids = build_decoder_prompt_ids(
            tokenizer, language, transcript_mode
        )
        if mel_frames == 1:
            # note (zhaochenyang20): one frame's per-clip variance divides by zero, so every feature is NaN and decoding repeats <unk>: the transcript is empty after any number of tokens.
            output_budget = 1
        else:
            output_budget = decoder_max_length - len(prompt_token_ids)
        requested_max_new_tokens = params.get("max_new_tokens")
        max_new_tokens = (
            output_budget
            if requested_max_new_tokens is None
            else min(int(requested_max_new_tokens), output_budget)
        )
        input_ids = [pad_token_id] * encoder_frames + prompt_token_ids

        audio_item = MultimodalDataItem(
            modality=Modality.AUDIO,
            hash=prepared.fingerprint_int,
            feature=features,
            model_specific_data={
                "audio_fingerprint": prepared.fingerprint,
                "num_audio_tokens": encoder_frames,
                **waveform_data,
            },
        )
        sampling_params = SamplingParams(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=1.0,
            stop_token_ids=[eos_token_id],
        )
        sampling_params.normalize(tokenizer=None)
        req = Req(
            rid=payload.request_id,
            origin_input_text="",
            origin_input_ids=array("q", input_ids),
            sampling_params=sampling_params,
            vocab_size=vocab_size,
            extra_key=prepared.fingerprint,
        )
        req.multimodal_inputs = MultimodalInputs(
            mm_items=[audio_item], num_image_tokens=encoder_frames
        )
        req._codec_suppress_tokens = None  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        request_data = CohereAsrV2RequestData(
            input_ids=torch.tensor(input_ids, dtype=torch.long),
            req=req,
            prompt_token_ids=prompt_token_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            audio_duration_s=prepared.duration_s,
            language=language,
            engine_start_s=time.perf_counter(),
            alignment_features=features,
            alignment_sample_rate=waveform_data.get("audio_sample_rate"),
            alignment_dither=waveform_data.get("audio_dither"),
            stage_payload=payload,
        )
        if audio_encoder_service is None:
            return request_data
        else:
            return DeferredAdmission(
                value=request_data, ready=audio_encoder_service.submit(audio_item)
            )

    def result_adapter(data: CohereAsrV2RequestData) -> StagePayload:
        payload = data.stage_payload
        text = decode_transcript(list(data.output_ids or [])).strip()
        engine_time_s = time.perf_counter() - data.engine_start_s
        words = None
        if (payload.request.params or {}).get("return_word_timestamps"):
            if timestamp_aligner is None or model.alignment_head is None:
                raise ValueError("This checkpoint has no word timestamp alignment head")
            else:
                pass
            with torch.inference_mode():
                mel_features = model.mel_features(
                    [torch.as_tensor(data.alignment_features).squeeze(0)],
                    [data.alignment_sample_rate],
                    [data.alignment_dither],
                )
                word_timestamp_logits, word_boundary_logits = model.encode_alignment(
                    mel_features
                )
            attention_mask = torch.ones(
                1,
                mel_features[0].shape[0],
                dtype=torch.bool,
                device=word_timestamp_logits.device,
            )
            words = timestamp_aligner.align(
                text=text,
                language=data.language,
                word_timestamp_logits=word_timestamp_logits,
                attention_mask=attention_mask,
                word_boundary_logits=word_boundary_logits,
            )
        else:
            pass
        return StagePayload(
            request_id=payload.request_id,
            request=payload.request,
            data={
                "text": text,
                "language": data.language,
                "duration_s": data.audio_duration_s,
                "words": words,
                "asr_latency_s": engine_time_s,
                "usage": {"engine_time_s": engine_time_s},
                "modality": "text",
                "finish_reason": data.finish_reason,
            },
        )

    return request_builder, result_adapter


class CohereAsrV2StreamOutputBuilder:
    """Emit the growth of the decoded transcript, so the deltas join to the final text."""

    def __init__(
        self, tokenizer: PreTrainedTokenizerBase, interval_seconds: float
    ) -> None:
        self.tokenizer = tokenizer
        self.interval_seconds = interval_seconds
        self.decode = TranscriptDecoder(tokenizer)

    def __call__(
        self,
        request_id: str,
        request_data: CohereAsrV2RequestData,
        request_output: RequestOutput,
    ) -> list[OutgoingMessage]:
        payload = request_data.stage_payload
        if payload is None or not (payload.request.params or {}).get("stream", False):
            return []
        else:
            pass
        if request_data.text_stream_state is None:
            # note (0xjeffro): decoding the whole prefix each time keeps the space a
            # word-start piece carries, which decoding a lone delta would drop.
            request_data.text_stream_state = ExactTextStreamState(
                decoder=self.decode, interval_seconds=self.interval_seconds
            )
        else:
            pass
        token_id = None if request_output.data is None else int(request_output.data)
        delta = request_data.text_stream_state.step(
            token_id,
            terminal=request_output.finished,
            now_seconds=time.perf_counter(),
        )
        if not delta:
            return []
        else:
            return [
                OutgoingMessage(
                    request_id=request_id,
                    type="stream",
                    target=None,
                    data={"text": delta, "modality": "text", "stage_name": "asr"},
                    metadata={"modality": "text", "token_id": token_id},
                )
            ]

    def flush(
        self, request_id: str, request_data: CohereAsrV2RequestData
    ) -> list[OutgoingMessage]:
        """Emit the rest of the transcript when the scheduler finishes the request."""
        return self(
            request_id,
            request_data,
            RequestOutput(request_id=request_id, data=None, finished=True),
        )
