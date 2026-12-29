# SPDX-License-Identifier: Apache-2.0
"""Chatterbox request boundary: the speech API validator and the preprocessing that builds ChatterboxState."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from sglang_omni.models.chatterbox.hf_config import (
    MAX_NEW_SPEECH_TOKENS,
    S3GEN_SAMPLE_RATE,
)
from sglang_omni.models.chatterbox.payload_types import ChatterboxState
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.pipeline_state import store_state
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.utils.audio import load_audio
from sglang_omni.utils.audio_payload import audio_data_uri_from_reference

REQUEST_ERROR_PREFIX = "Chatterbox request:"
REFERENCE_AUDIO_FIELDS = ("audio_path", "ref_audio", "audio")
# note: the official SeedTTS benchmark sends max_new_tokens=2048 by default.
MAX_REQUEST_NEW_TOKENS = 2048
# note: the multilingual model ships one voice per code in upstream SUPPORTED_LANGUAGES
SUPPORTED_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ms": "Malay",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "sw": "Swahili",
    "tr": "Turkish",
    "zh": "Chinese",
}
DEFAULT_CFG_WEIGHT = 0.5
DEFAULT_EXAGGERATION = 0.5
DEFAULT_TEMPERATURE = 0.8
DEFAULT_REPETITION_PENALTY = 2.0
DEFAULT_MIN_P = 0.05
DEFAULT_TOP_P = 1.0
MAX_CFG_WEIGHT = 4.0
# note: upstream caps a reference at 6 s for the T3 prompt and 10 s for S3Gen conditioning
ENC_COND_LEN = 6 * 16000
DEC_COND_LEN = 10 * S3GEN_SAMPLE_RATE
SPEECH_COND_PROMPT_LEN = 150


@dataclass(frozen=True, kw_only=True)
class ChatterboxSpeechRequest:
    """Validated request fields; the reference audio source is optional (conds.pt fallback)."""

    text: str
    language_id: str | None
    audio_source: str | None
    cfg_weight: float
    exaggeration: float
    temperature: float
    top_p: float
    min_p: float
    repetition_penalty: float
    seed: int | None
    max_new_tokens: int
    watermark: bool


def mapping_parameter(
    values: Mapping[str, object], field_name: str
) -> Mapping[str, object]:
    """The object values holds under field_name, or an empty one when it is absent."""
    value = values.get(field_name)
    if value is None:
        return {}
    elif not isinstance(value, Mapping):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an object")
    else:
        return value


def number_parameter(
    values: Mapping[str, object], field_name: str, default: float
) -> float:
    """The number values holds under field_name, or default when it is absent."""
    value = values.get(field_name)
    if value is None:
        return default
    elif (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not -sys.float_info.max <= value <= sys.float_info.max
    ):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be a finite number")
    else:
        return float(value)


def optional_integer_parameter(
    values: Mapping[str, object], field_name: str
) -> int | None:
    """The integer values holds under field_name, or None when it is absent."""
    value = values.get(field_name)
    if value is None:
        return None
    elif isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} {field_name} must be an integer")
    else:
        return value


def parse_request(request: OmniRequest) -> ChatterboxSpeechRequest:
    """Validate a speech request: text, optional reference audio, language and sampling fields.

    cfg_weight, exaggeration and min_p arrive through stage_params.engine and watermark
    through stage_params.vocoder; the other sampling defaults follow the upstream
    ChatterboxMultilingualTTS.generate signature.
    """
    inputs = request.inputs
    if isinstance(inputs, Mapping):
        text = inputs.get("text")
        references = inputs.get("references")
    else:
        text = inputs
        references = None
    if not isinstance(text, str):
        raise ValueError(f"{REQUEST_ERROR_PREFIX} the input text must be a string")
    else:
        pass
    audio_sources: list[str] = []
    if references is not None:
        if not isinstance(references, list) or not all(
            isinstance(reference, Mapping) for reference in references
        ):
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} references must be a list of objects"
            )
        elif len(references) > 1:
            raise ValueError(
                f"{REQUEST_ERROR_PREFIX} at most one reference audio is supported"
            )
        else:
            reference = references[0]
            for field_name in REFERENCE_AUDIO_FIELDS:
                value = reference.get(field_name)
                if isinstance(value, str) and value:
                    audio_sources.append(value)
                    break
                else:
                    pass
            if not audio_sources:
                data_uri = audio_data_uri_from_reference(reference)
                if data_uri is not None:
                    audio_sources.append(data_uri)
                else:
                    pass
            else:
                pass
    else:
        pass
    speech_parameters = mapping_parameter(request.metadata, "tts_params")
    ref_audio = speech_parameters.get("ref_audio")
    if isinstance(ref_audio, str) and ref_audio:
        audio_sources.append(ref_audio)
    else:
        pass
    # note: the HTTP layer mirrors ref_audio into both inputs.references and
    # tts_params, so deduplicate identical sources before enforcing the limit.
    audio_sources = list(dict.fromkeys(audio_sources))
    if len(audio_sources) > 1:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} at most one reference audio is supported"
        )
    else:
        pass
    language = speech_parameters.get("language")
    language_names = {name.lower(): code for code, name in SUPPORTED_LANGUAGES.items()}
    if language is None or (isinstance(language, str) and language.lower() == "auto"):
        language_id = None
    elif isinstance(language, str) and language.lower() in SUPPORTED_LANGUAGES:
        language_id = language.lower()
    elif isinstance(language, str) and language.lower() in language_names:
        language_id = language_names[language.lower()]
    else:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} language must be one of "
            f"{', '.join(sorted(SUPPORTED_LANGUAGES))} or a supported language "
            f"name; got {language!r}"
        )
    parameters = request.params if isinstance(request.params, Mapping) else {}
    stage_parameters = mapping_parameter(parameters, "stage_params")
    engine_parameters = mapping_parameter(stage_parameters, "engine")
    vocoder_parameters = mapping_parameter(stage_parameters, "vocoder")
    cfg_weight = number_parameter(engine_parameters, "cfg_weight", DEFAULT_CFG_WEIGHT)
    exaggeration = number_parameter(
        engine_parameters, "exaggeration", DEFAULT_EXAGGERATION
    )
    min_p = number_parameter(engine_parameters, "min_p", DEFAULT_MIN_P)
    temperature = number_parameter(parameters, "temperature", DEFAULT_TEMPERATURE)
    top_p = number_parameter(parameters, "top_p", DEFAULT_TOP_P)
    repetition_penalty = number_parameter(
        parameters, "repetition_penalty", DEFAULT_REPETITION_PENALTY
    )
    seed = optional_integer_parameter(parameters, "seed")
    max_new_tokens = optional_integer_parameter(parameters, "max_new_tokens")
    if max_new_tokens is None:
        max_new_tokens = MAX_NEW_SPEECH_TOKENS
    else:
        pass
    watermark = vocoder_parameters.get("watermark")
    if watermark is None:
        watermark = True
    elif isinstance(watermark, bool):
        pass
    else:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} watermark must be a boolean")
    if not 0.0 <= cfg_weight <= MAX_CFG_WEIGHT:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} cfg_weight must be in [0, {MAX_CFG_WEIGHT}]"
        )
    elif not 0.0 <= exaggeration <= 1.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} exaggeration must be in [0, 1]")
    elif not 0.0 <= min_p <= 1.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} min_p must be in [0, 1]")
    elif temperature <= 0.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} temperature must be > 0")
    elif not 0.0 < top_p <= 1.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} top_p must be in (0, 1]")
    elif repetition_penalty <= 0.0:
        raise ValueError(f"{REQUEST_ERROR_PREFIX} repetition_penalty must be > 0")
    elif not 1 <= max_new_tokens <= MAX_REQUEST_NEW_TOKENS:
        raise ValueError(
            f"{REQUEST_ERROR_PREFIX} max_new_tokens must be in "
            f"[1, {MAX_REQUEST_NEW_TOKENS}]"
        )
    else:
        pass
    return ChatterboxSpeechRequest(
        text=text,
        language_id=language_id,
        audio_source=audio_sources[0] if audio_sources else None,
        cfg_weight=cfg_weight,
        exaggeration=exaggeration,
        temperature=temperature,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
        max_new_tokens=max_new_tokens,
        watermark=bool(watermark),
    )


class ChatterboxPreprocessor:
    """Speech payload to ChatterboxState: normalized text tokens plus T3 and S3Gen conditions.

    Without a reference audio the packaged conds.pt voice is used, exactly like
    upstream generate() with no audio_prompt_path.
    """

    def __init__(
        self,
        *,
        tokenizer: object,
        voice_encoder: object,
        s3gen: object,
        device: torch.device,
        conds: tuple[dict[str, object], dict[str, object]] | None,
    ) -> None:
        self.tokenizer = tokenizer
        self.voice_encoder = voice_encoder
        self.s3gen = s3gen
        self.device = device
        self.conds = conds

    def encode_reference(
        self, audio_source: str
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """One reference clip to (speaker_emb [1,256], cond_prompt_tokens [1,<=150], S3Gen ref_dict)."""
        from chatterbox.mtl_tts import S3_SR

        wav_24k = torch.from_numpy(
            load_audio(
                audio_source,
                source_name="reference audio",
                target_sample_rate=S3GEN_SAMPLE_RATE,
            )
        )[:DEC_COND_LEN]
        wav_16k = torchaudio_resample(wav_24k, S3GEN_SAMPLE_RATE, S3_SR)
        ref_dict = self.s3gen.embed_ref(wav_24k, S3GEN_SAMPLE_RATE, device=self.device)
        prompt_tokens, _ = self.s3gen.tokenizer(
            [wav_16k[:ENC_COND_LEN]], max_len=SPEECH_COND_PROMPT_LEN
        )
        prompt_tokens = torch.atleast_2d(prompt_tokens).to(torch.long).cpu()
        ve_embed = self.voice_encoder.embeds_from_wavs(
            [wav_16k.numpy()], sample_rate=S3_SR
        )
        speaker_emb = (
            torch.from_numpy(ve_embed).mean(axis=0, keepdim=True).float().cpu()
        )
        return speaker_emb, prompt_tokens, ref_dict

    def default_conditions(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        """The packaged conds.pt voice: (speaker_emb, cond_prompt_tokens, S3Gen ref_dict)."""
        assert (
            self.conds is not None
        ), "Chatterbox has no conds.pt voice to fall back on"
        t3_cond, gen_dict = self.conds
        return t3_cond["speaker_emb"], t3_cond["cond_prompt_speech_tokens"], gen_dict

    def __call__(self, payload: StagePayload) -> StagePayload:
        from chatterbox.mtl_tts import punc_norm

        request = parse_request(payload.request)
        text_tokens = self.tokenizer.text_to_tokens(
            punc_norm(request.text), language_id=request.language_id
        )
        if not isinstance(text_tokens, torch.Tensor) or text_tokens.numel() == 0:
            raise ValueError(f"{REQUEST_ERROR_PREFIX} the input has no text tokens")
        else:
            pass
        if request.audio_source is not None:
            try:
                speaker_emb, prompt_tokens, ref_dict = self.encode_reference(
                    request.audio_source
                )
            except ValueError as error:
                raise ValueError(f"{REQUEST_ERROR_PREFIX} {error}") from error
        else:
            speaker_emb, prompt_tokens, ref_dict = self.default_conditions()
        speech_parameters = mapping_parameter(payload.request.metadata, "tts_params")
        consumed_request = OmniRequest(
            inputs=None,
            params=payload.request.params,
            metadata={
                **payload.request.metadata,
                "tts_params": {
                    name: value
                    for name, value in speech_parameters.items()
                    if name != "ref_audio"
                },
            },
        )
        state = ChatterboxState(
            text_token_ids=[int(token) for token in text_tokens[0].tolist()],
            language_id=request.language_id,
            cfg_weight=request.cfg_weight,
            exaggeration=request.exaggeration,
            temperature=request.temperature,
            repetition_penalty=request.repetition_penalty,
            min_p=request.min_p,
            top_p=request.top_p,
            seed=request.seed,
            max_new_tokens=request.max_new_tokens,
            watermark=request.watermark,
            speaker_emb=speaker_emb,
            cond_prompt_speech_tokens=prompt_tokens,
            ref_prompt_token=cpu_tensor(ref_dict.get("prompt_token")),
            ref_prompt_token_len=cpu_tensor(ref_dict.get("prompt_token_len")),
            ref_prompt_feat=cpu_tensor(ref_dict.get("prompt_feat")),
            ref_embedding=cpu_tensor(ref_dict.get("embedding")),
        )
        return store_state(
            StagePayload(
                request_id=payload.request_id,
                request=consumed_request,
                data={},
            ),
            state,
        )


def cpu_tensor(value: object) -> torch.Tensor | None:
    """Detach a torch value to a CPU tensor, or pass None through."""
    if value is None:
        return None
    elif isinstance(value, torch.Tensor):
        return value.detach().cpu()
    else:
        return torch.as_tensor(value).cpu()


def torchaudio_resample(
    waveform: torch.Tensor, orig_sample_rate: int, target_sample_rate: int
) -> torch.Tensor:
    """Resample a 1-D waveform with torchaudio, matching upstream librosa.resample."""
    import torchaudio

    if orig_sample_rate == target_sample_rate:
        return waveform
    else:
        return torchaudio.functional.resample(
            waveform, orig_sample_rate, target_sample_rate
        )


class ChatterboxSpeechRequestValidator(SpeechRequestValidator):
    """The speech API validator, except that Chatterbox has no speed control, so the
    encoder must not stretch the output waveform."""

    def resolve_encode_speed(self, request: object) -> float:
        """The waveform keeps the model's pace; the request is the interface contract."""
        del request
        return 1.0
