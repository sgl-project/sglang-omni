# SPDX-License-Identifier: Apache-2.0
"""Irodori-TTS request boundary: the speech API validator and the host-side preprocessing of one request."""

from __future__ import annotations

import dataclasses
import math
import os
import secrets
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import unquote, urlparse

import numpy as np
import torch
import xxhash
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sglang_omni.models.irodori_tts.checkpoint import IrodoriConfig
from sglang_omni.models.irodori_tts.codec import (
    FRAMES_PER_SECOND,
    normalize_reference_loudness,
)
from sglang_omni.models.irodori_tts.config import DEFAULT_MAX_ONE_PASS_SECONDS
from sglang_omni.models.irodori_tts.text import (
    STYLE_CAPTION_PREFIX,
    VOICE_CAPTION_PREFIX,
    IrodoriTokenizer,
    normalize_text,
    split_text,
    untagged_text,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.protocol import CreateSpeechRequest
from sglang_omni.serve.speech_service import (
    SpeechRequestUpdates,
    SpeechRequestValidator,
    media_reference_from_descriptor,
)
from sglang_omni.utils.audio import audio_fingerprint, load_audio
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference

REQUEST_ERROR_PREFIX = "Irodori-TTS request:"
CODEC_SAMPLE_RATE = 48000
REFERENCE_AUDIO_FIELDS = ("audio_path", "ref_audio", "audio")
SEED_BITS = 63
DEFAULT_RF_STEPS = 40
DEFAULT_MEANFLOW_STEPS = 4
# note (XXXXRT666): sampler cost grows linearly with steps; the original's default is 40
MAX_STEPS = 128
MIN_SECONDS = 0.5
# note (XXXXRT666): about 100 minutes of speech at 100 characters a chunk
MAX_TEXT_CHUNKS = 512
# note (XXXXRT666): loudness normalization (BS.1770) costs ~11 ms on CPU per 8 s clone clip; cache decoded and normalized references keyed by file stat or data-URI digest
REFERENCE_AUDIO_CACHE_ENTRIES = 64
# note (XXXXRT666): the original encodes all the preceding audio and keeps its last max_prefix_frames frames; encoding only the end plus this margin gives the kept frames their left context without encoding minutes of audio
CONTINUATION_MARGIN_FRAMES = FRAMES_PER_SECOND
CONTINUATION_AUDIO_PARAMETER = "stage_params.generation.continuation_audio"


class GenerationParameters(BaseModel):
    """stage_params.generation of a speech request; guidance fields apply to rectified-flow checkpoints only.

    original_text and continuation_audio together make a continuation: the input text is spoken after the audio, whose transcript is original_text, and only the new speech is returned.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    voice_caption: str | None = None
    original_text: str | None = None
    continuation_audio: str | None = None
    seconds: float | None = Field(default=None, gt=0)
    duration_scale: float = Field(default=1.0, gt=0)
    num_steps: int | None = Field(default=None, ge=1, le=MAX_STEPS)
    cfg_scale_text: float = Field(default=3.0, ge=0)
    cfg_scale_speaker: float = Field(default=5.0, ge=0)
    cfg_scale_voice: float = Field(default=3.0, ge=0)
    cfg_scale_style: float = Field(default=5.0, ge=0)
    cfg_scale_tag: float = Field(default=5.0, ge=0)
    cfg_min_t: float = Field(default=0.5, ge=0, le=1)
    cfg_max_t: float = Field(default=1.0, ge=0, le=1)
    cfg_min_t_voice: float = Field(default=0.7, ge=0, le=1)
    cfg_min_t_style: float = Field(default=0.7, ge=0, le=1)
    cfg_min_t_tag: float = Field(default=0.7, ge=0, le=1)
    trim_tail: bool = True


@dataclass(kw_only=True)
class IrodoriRequest:
    """One generation: token ids, decoded reference clips at the codec rate, and its sampling settings.

    reference_latents, when set, is the voice as codec latents (frames, latent_dim) on the generation device and stands in for reference clips.
    A continuation conditions on its transcript followed by the new text (text_ids), lets the Duration Predictor read the new text alone (duration_ids), and carries the end of its preceding audio at the codec rate (continuation_waveform).
    one_pass_max_frames is set on the whole text of a request that also has chunks: the most frames the Duration Predictor's estimate (times duration_scale) may reach for it to be generated in one pass.
    """

    text_ids: list[int]
    untagged_ids: list[int] | None
    voice_ids: list[int] | None
    style_ids: list[int] | None
    reference_waveforms: list[torch.Tensor]
    reference_fingerprints: list[str]
    parameters: GenerationParameters
    num_steps: int
    seed: int
    reference_latents: torch.Tensor | None = None
    duration_ids: list[int] | None = None
    continuation_waveform: torch.Tensor | None = None
    continuation_fingerprint: str | None = None
    one_pass_max_frames: int | None = None


@dataclass(kw_only=True)
class IrodoriUtterance:
    """A speech request as one generation per text chunk, in text order; the decoder joins their audio.

    whole, when set, is the text as one generation, tried before the chunks: the generation stage keeps it when its estimated length fits one_pass_max_frames and runs the chunks otherwise.
    """

    chunks: list[IrodoriRequest]
    whole: IrodoriRequest | None = None

    @property
    def anchored(self) -> bool:
        """Whether the chunks after the first wait for it and take its voice: they have no reference audio to share."""
        return len(self.chunks) > 1 and not self.chunks[0].reference_waveforms


def mapping_field(values: Mapping[str, object], name: str) -> Mapping[str, object]:
    value = values.get(name)
    if value is None:
        return {}
    elif isinstance(value, Mapping):
        return value
    else:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {name} must be an object")


def reference_sources(inputs: object) -> list[str]:
    if not isinstance(inputs, Mapping) or inputs.get("references") is None:
        return []
    else:
        references = inputs["references"]
    if not isinstance(references, list):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} references must be a list")
    else:
        pass
    sources = []
    for reference in references:
        if not isinstance(reference, Mapping):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} a reference must be an object")
        else:
            pass
        candidates = [
            reference[name]
            for name in REFERENCE_AUDIO_FIELDS
            if isinstance(reference.get(name), str)
        ]
        data_uri = audio_data_uri_from_reference(reference)
        if data_uri is not None:
            candidates.append(data_uri)
        else:
            pass
        if not candidates:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} a reference has no audio")
        else:
            sources.append(candidates[0])
    return sources


def encode_limited(
    tokenizer: IrodoriTokenizer, text: str, limit: int, field_name: str
) -> list[int]:
    token_ids = tokenizer.encode(text)
    if len(token_ids) > limit:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} {field_name} has {len(token_ids)} tokens; the model accepts at most {limit}"
        )
    else:
        return token_ids


class IrodoriPreprocessor:
    """Validates a speech request and splits text longer than max_chunk_characters spoken characters into chunks generated separately; 0 never splits.

    A split text also keeps its whole form, which the generation stage runs instead when the Duration Predictor places it within max_one_pass_seconds; 0 always runs the chunks.
    """

    def __init__(
        self,
        tokenizer: IrodoriTokenizer,
        config: IrodoriConfig,
        max_chunk_characters: int,
        max_one_pass_seconds: float = DEFAULT_MAX_ONE_PASS_SECONDS,
    ) -> None:
        self.tokenizer = tokenizer
        self.config = config
        self.max_chunk_characters = max_chunk_characters
        self.one_pass_max_frames = min(
            config.max_clip_frames, int(max_one_pass_seconds * FRAMES_PER_SECOND)
        )
        self.reference_cache: OrderedDict[
            tuple[object, ...], tuple[torch.Tensor, str, int]
        ] = OrderedDict()
        self.reference_cache_lock = threading.Lock()

    def __call__(self, payload: StagePayload) -> StagePayload:
        request = payload.request
        inputs = request.inputs
        text = inputs.get("text") if isinstance(inputs, Mapping) else inputs
        if not isinstance(text, str):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} the input text must be a string")
        else:
            normalized_input = normalize_text(text)
            text = normalized_input.strip()
        if not text:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the text is empty after normalization"
            )
        else:
            pass
        speech_parameters = mapping_field(request.metadata, "tts_params")
        stage_parameters = mapping_field(request.params, "stage_params")
        try:
            parameters = GenerationParameters.model_validate(
                mapping_field(stage_parameters, "generation")
            )
        except ValidationError as error:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} invalid stage_params.generation: {error.errors()[0]['msg']}"
            ) from error
        speed = speech_parameters.get("speed", 1.0)
        if not isinstance(speed, int | float) or not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} speed must be a positive number")
        else:
            parameters = parameters.model_copy(
                update={"duration_scale": parameters.duration_scale / float(speed)}
            )
        style_caption = speech_parameters.get("instructions")
        if style_caption is not None and not isinstance(style_caption, str):
            raise ValueError(f"{REQUEST_ERROR_PREFIX} instructions must be a string")
        else:
            pass
        original_text = (
            normalize_text(parameters.original_text) if parameters.original_text else ""
        )
        continuation_source = parameters.continuation_audio or None
        if bool(original_text.strip()) != bool(continuation_source):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} a continuation needs both original_text and continuation_audio"
            )
        else:
            pass
        # note (siju-samuel): a request with seconds is generated in one pass, which a continuation shares with min_frames of its preceding audio
        max_seconds = (
            self.config.max_clip_frames
            - (self.config.min_frames if continuation_source else 0)
        ) / FRAMES_PER_SECOND
        if parameters.seconds is not None and parameters.seconds > max_seconds:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} seconds must be at most {max_seconds:g}, the length of one generation"
                f"{' after the preceding audio' if continuation_source else ''}; leave it unset to split a longer text"
            )
        else:
            pass
        sources = reference_sources(inputs)
        voice_caption = (parameters.voice_caption or "").strip()
        if voice_caption and sources:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} a voice caption cannot be combined with reference audio; choose one"
            )
        elif voice_caption and self.config.is_meanflow:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} this MeanFlow checkpoint was distilled without voice captions"
            )
        else:
            pass
        seed = request.params.get("seed")
        if seed is None:
            seed = secrets.randbits(SEED_BITS)
        elif isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} seed must be a non-negative integer"
            )
        else:
            pass
        config = self.config
        waveforms, fingerprints = self.load_references(sources)
        voice_ids = (
            encode_limited(
                self.tokenizer,
                VOICE_CAPTION_PREFIX + voice_caption,
                config.max_voice_tokens,
                "voice caption",
            )
            if voice_caption
            else None
        )
        style_ids = (
            encode_limited(
                self.tokenizer,
                STYLE_CAPTION_PREFIX + style_caption.strip(),
                config.max_style_tokens,
                "instructions",
            )
            if style_caption and style_caption.strip()
            else None
        )
        if continuation_source is not None:
            texts = []
            continuation_waveform, continuation_fingerprint = self.load_continuation(
                continuation_source
            )
        else:
            texts = self.chunk_texts(text, parameters)
            continuation_waveform, continuation_fingerprint = None, None
        num_steps = parameters.num_steps or (
            DEFAULT_MEANFLOW_STEPS if config.is_meanflow else DEFAULT_RF_STEPS
        )

        def generation(
            conditioning_text: str, seed_offset: int, duration_text: str | None
        ) -> IrodoriRequest:
            untagged = None if config.is_meanflow else untagged_text(conditioning_text)
            return IrodoriRequest(
                text_ids=encode_limited(
                    self.tokenizer,
                    conditioning_text,
                    config.max_text_tokens,
                    "original_text and text",
                ),
                untagged_ids=(
                    encode_limited(
                        self.tokenizer, untagged, config.max_text_tokens, "text"
                    )
                    if untagged is not None
                    else None
                ),
                voice_ids=voice_ids,
                style_ids=style_ids,
                reference_waveforms=waveforms,
                reference_fingerprints=fingerprints,
                parameters=parameters,
                num_steps=num_steps,
                seed=(seed + seed_offset) % (1 << SEED_BITS),
                duration_ids=(
                    encode_limited(
                        self.tokenizer, duration_text, config.max_text_tokens, "text"
                    )
                    if duration_text is not None
                    else None
                ),
                continuation_waveform=continuation_waveform,
                continuation_fingerprint=continuation_fingerprint,
            )

        if continuation_source is not None:
            # note (XXXXRT666): a continuation stays whole, as in the original, its length capped by the clip the preceding audio shares; the two normalized texts are joined before stripping, so a space at their seam stays
            chunks = [generation(f"{original_text}{normalized_input}".strip(), 0, text)]
        else:
            chunks = [
                generation(chunk_text, index, None)
                for index, chunk_text in enumerate(texts)
            ]
        if (
            len(chunks) > 1
            and self.one_pass_max_frames > 0
            and len(self.tokenizer.encode(text)) <= config.max_text_tokens
        ):
            whole = dataclasses.replace(
                generation(text, 0, None), one_pass_max_frames=self.one_pass_max_frames
            )
        else:
            whole = None
        payload.data = IrodoriUtterance(chunks=chunks, whole=whole)
        return payload

    def chunk_texts(self, text: str, parameters: GenerationParameters) -> list[str]:
        """The text's chunks; a request with fixed seconds stays whole, and slower speech gets shorter chunks."""
        if parameters.seconds is not None:
            return [text]
        else:
            limit = int(self.max_chunk_characters / max(1.0, parameters.duration_scale))
        texts = split_text(text, max(1, limit) if self.max_chunk_characters else 0)
        if len(texts) > MAX_TEXT_CHUNKS:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the text splits into {len(texts)} chunks; at most {MAX_TEXT_CHUNKS} are accepted"
            )
        else:
            return texts

    def reference_cache_key(self, source: str) -> tuple[object, ...] | None:
        if source.startswith(("http://", "https://")):
            return None
        elif source.startswith("data:"):
            return ("data", xxhash.xxh3_128_hexdigest(source.encode("utf-8")))
        else:
            path = (
                unquote(urlparse(source).path)
                if source.startswith("file://")
                else source
            )
            try:
                file_stat = os.stat(path)
            except OSError:
                return None
            return ("file", path, file_stat.st_mtime_ns, file_stat.st_size)

    def load_continuation(self, source: str) -> tuple[torch.Tensor, str]:
        """The end of a continuation's preceding audio at the codec rate, loudness-normalized, cut on the codec frame grid, and its fingerprint."""
        audio = load_audio(
            source,
            source_name="continuation audio",
            target_sample_rate=CODEC_SAMPLE_RATE,
        )
        hop_length = CODEC_SAMPLE_RATE // FRAMES_PER_SECOND
        if audio.size < hop_length:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the continuation audio is shorter than one frame"
            )
        elif not np.isfinite(audio).all():
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} the continuation audio has non-finite samples"
            )
        else:
            kept_frames = self.config.max_prefix_frames + CONTINUATION_MARGIN_FRAMES
            start = max(0, audio.size // hop_length - kept_frames) * hop_length
            audio = np.ascontiguousarray(audio[start:])
        normalized = normalize_reference_loudness(
            torch.from_numpy(audio), CODEC_SAMPLE_RATE
        )
        return normalized, audio_fingerprint(audio)

    def load_references(
        self, sources: list[str]
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Clips at the codec rate, loudness-normalized, in order until the reference cap; a single clip is cut to the cap."""
        remaining_samples = int(self.config.max_reference_seconds * CODEC_SAMPLE_RATE)
        waveforms = []
        fingerprints = []
        for source in sources:
            if remaining_samples <= 0:
                break
            else:
                pass
            cache_key = self.reference_cache_key(source)
            cached = None
            if cache_key is not None:
                with self.reference_cache_lock:
                    entry = self.reference_cache.get(cache_key)
                    if entry is not None and entry[2] <= remaining_samples:
                        self.reference_cache.move_to_end(cache_key)
                        cached = entry
                    else:
                        pass
            else:
                pass
            if cached is not None:
                normalized, fingerprint, sample_count = cached
                remaining_samples -= sample_count
                waveforms.append(normalized)
                fingerprints.append(fingerprint)
                continue
            else:
                pass
            audio = load_audio(
                source, source_name="reference", target_sample_rate=CODEC_SAMPLE_RATE
            )
            full_size = int(audio.size)
            if full_size < CODEC_SAMPLE_RATE // FRAMES_PER_SECOND:
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} a reference clip is shorter than one frame"
                )
            elif not np.isfinite(audio).all():
                raise ValueError(
                    f"{REQUEST_ERROR_PREFIX} a reference clip has non-finite samples"
                )
            else:
                audio = audio[:remaining_samples]
            sample_count = int(audio.size)
            remaining_samples -= sample_count
            normalized = normalize_reference_loudness(
                torch.from_numpy(np.ascontiguousarray(audio)), CODEC_SAMPLE_RATE
            )
            fingerprint = audio_fingerprint(audio)
            if cache_key is not None and sample_count == full_size:
                with self.reference_cache_lock:
                    self.reference_cache[cache_key] = (
                        normalized,
                        fingerprint,
                        sample_count,
                    )
                    if len(self.reference_cache) > REFERENCE_AUDIO_CACHE_ENTRIES:
                        self.reference_cache.popitem(last=False)
                    else:
                        pass
            else:
                pass
            waveforms.append(normalized)
            fingerprints.append(fingerprint)
        return waveforms, fingerprints


class IrodoriSpeechRequestValidator(SpeechRequestValidator):
    """The speech API validator, except that the preceding audio of a continuation passes the reference audio checks and the encoder keeps the model's pace."""

    def prepare_generation_updates(
        self, request: CreateSpeechRequest
    ) -> SpeechRequestUpdates:
        """The base updates, and continuation_audio checked against the media policy and size cap of ref_audio, then lowered like it."""
        updates = super().prepare_generation_updates(request)
        stage_parameters = request.stage_params or {}
        generation = stage_parameters.get("generation") or {}
        source = generation.get("continuation_audio")
        if isinstance(source, str) and source:
            descriptor = self.load_media_reference_descriptor(
                source, param=CONTINUATION_AUDIO_PARAMETER
            )
            updates["stage_params"] = {
                **stage_parameters,
                "generation": {
                    **generation,
                    "continuation_audio": media_reference_from_descriptor(descriptor),
                },
            }
        else:
            pass
        return updates

    def resolve_encode_speed(self, request: CreateSpeechRequest) -> float:
        """The model applies speed through its predicted duration, so the encoder must not stretch the waveform again."""
        return 1.0
