# SPDX-License-Identifier: Apache-2.0
"""Official-runtime adapter for the Index-Echo S2ST packages.

The released S2ST package is a self-contained PyTorch pipeline:
ST LM (audio tower and connector) -> Hidden2CV mapper -> CosyVoice3.
This adapter loads that package unchanged and turns one request into one
waveform. It is deliberately a single serialized executor: the pipeline keeps
its own KV-free PyTorch state and is not written for concurrent calls.
"""

from __future__ import annotations

import json
import logging
import sys
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch

from sglang_omni.models.index_translate.constants import DEFAULT_MAX_S2ST_AUDIO_BYTES
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.preprocessing.transcription import (
    police_request_audio,
    resolve_audio_source,
)
from sglang_omni.proto.request import StagePayload
from sglang_omni.utils.audio import audio_request_timeout, decode_audio_data_uri
from sglang_omni.utils.audio_payload import audio_waveform_payload

logger = logging.getLogger(__name__)

STAGE_NAME = "s2st"
MIME_SUFFIX = {
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/mpeg": ".mp3",
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "audio/x-flac": ".flac",
    "audio/x-wav": ".wav",
}


class DubbingPipeline(Protocol):
    """The two released pipeline calls used by the serialized stage."""

    def extract(
        self,
        audio_path: str,
        *,
        lang: str,
        max_new_tokens: int | None = None,
    ) -> dict[str, object]: ...

    def synth(
        self,
        extracted: Mapping[str, object],
        *,
        out_wav: str | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
    ) -> tuple[object, dict[str, object]]: ...


def sniff_audio_suffix(data: bytes) -> str:
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return ".wav"
    elif data.startswith(b"fLaC"):
        return ".flac"
    elif data.startswith(b"OggS"):
        return ".ogg"
    elif data.startswith(b"ID3") or data[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return ".mp3"
    elif data[4:8] == b"ftyp":
        return ".m4a"
    else:
        return ".wav"


def mime_suffix(data_uri: str, data: bytes) -> str:
    header = data_uri[5:].split(",", 1)[0]
    media_type = header.split(";", 1)[0].strip().lower()
    return MIME_SUFFIX.get(media_type) or sniff_audio_suffix(data)


def write_temp_audio(data: bytes, suffix: str) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix="index_s2st_", suffix=suffix, delete=False
    ) as handle:
        handle.write(data)
        return Path(handle.name)


def request_audio_source(payload: StagePayload) -> object:
    inputs = payload.request.inputs
    if isinstance(inputs, dict) and inputs.get("audios"):
        audios = inputs["audios"]
        if not isinstance(audios, list) or len(audios) != 1:
            raise ValueError(
                "Index-Echo S2ST takes exactly one input recording in audios"
            )
        else:
            pass
        return audios[0]
    else:
        return resolve_audio_source(payload)


def checked_audio_bytes(audio_bytes: bytes, max_bytes: int) -> bytes:
    if len(audio_bytes) > max_bytes:
        raise ValueError(
            "Index-Echo S2ST audio input exceeds "
            f"{max_bytes} bytes, got {len(audio_bytes)}"
        )
    else:
        return audio_bytes


def audio_path_for_pipeline(
    payload: StagePayload,
    *,
    max_bytes: int = DEFAULT_MAX_S2ST_AUDIO_BYTES,
) -> tuple[str, Path | None]:
    source = police_request_audio(request_audio_source(payload), max_bytes=max_bytes)
    if isinstance(source, memoryview):
        source = source.tobytes()
    else:
        pass
    if isinstance(source, bytearray):
        source = bytes(source)
    else:
        pass
    if isinstance(source, Path):
        source = str(source)
    else:
        pass
    if isinstance(source, str):
        if source.startswith("data:"):
            data = decode_audio_data_uri(source)
            if data is None:
                raise ValueError("Index-Echo S2ST could not decode the audio data URI")
            else:
                pass
            data = checked_audio_bytes(data, max_bytes)
            path = write_temp_audio(data, mime_suffix(source, data))
            return str(path), path
        elif source.startswith(("http://", "https://")):
            data, media_type = get_global_resource_connector().load_http_bytes(
                source,
                timeout=float(audio_request_timeout()),
                max_bytes=max_bytes,
            )
            suffix = MIME_SUFFIX.get(
                (media_type or "").split(";", 1)[0].strip().lower()
            ) or sniff_audio_suffix(data)
            path = write_temp_audio(data, suffix)
            return str(path), path
        else:
            return source, None
    elif isinstance(source, bytes):
        source = checked_audio_bytes(source, max_bytes)
        path = write_temp_audio(source, sniff_audio_suffix(source))
        return str(path), path
    else:
        raise ValueError(
            "Index-Echo S2ST input must be one audio path, URL, or data URI; "
            f"got {type(source).__name__}"
        )


def stage_params(payload: StagePayload) -> dict[str, object]:
    params = payload.request.params or {}
    stage_params_value = params.get("stage_params")
    local: dict[str, object] = {}
    if isinstance(stage_params_value, Mapping):
        entry = stage_params_value.get(STAGE_NAME)
        if isinstance(entry, Mapping):
            local.update(entry)
        elif entry is not None:
            raise ValueError(f"stage_params.{STAGE_NAME} must be an object")
        else:
            pass
    else:
        pass
    return {**params, **local}


def optional_int(params: Mapping[str, object], key: str) -> int | None:
    value = params.get(key)
    if value is None:
        return None
    elif isinstance(value, bool):
        raise ValueError(f"{key} must be an integer")
    else:
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key} must be an integer") from exc


@dataclass
class IndexS2STRuntime:
    """Load the released S2ST package and run one serialized dub at a time."""

    model_dir: Path
    device: torch.device
    max_audio_bytes: int = DEFAULT_MAX_S2ST_AUDIO_BYTES

    def __post_init__(self) -> None:
        if self.max_audio_bytes <= 0:
            raise ValueError("max_audio_bytes must be positive")
        else:
            pass
        self.model_dir = self.model_dir.resolve()
        config_path = self.model_dir / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"Index-Echo S2ST package not found: {config_path}")
        else:
            pass
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("model_type") != "dubbing_bridge":
            raise ValueError(
                "model_path is not an Index-Echo S2ST package "
                f"(model_type={config.get('model_type')!r})"
            )
        else:
            pass
        self.target_languages = tuple(
            str(language) for language in config.get("langs") or ()
        )
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        else:
            pass
        model_root = str(self.model_dir)
        if model_root not in sys.path:
            sys.path.insert(0, model_root)
        else:
            pass
        # The released package only exists on the model path added above.
        from modeling_dubbing import DubbingBridgeModel

        started = time.perf_counter()
        bridge = DubbingBridgeModel.from_pretrained(model_root, device=str(self.device))
        self.bridge = bridge
        self.pipe: DubbingPipeline = bridge._pipe  # noqa: leading-underscore
        self.sample_rate = int(bridge.sample_rate)
        logger.info(
            f"Index-Echo S2ST official runtime loaded in "
            f"{time.perf_counter() - started:.1f}s on {self.device}"
        )

    def __call__(self, payload: StagePayload) -> StagePayload:
        params = stage_params(payload)
        target_language = params.get("target_language") or params.get("lang")
        if not isinstance(target_language, str) or not target_language:
            raise ValueError(
                "target_language is required for Index-Echo S2ST; pass it as "
                'stage_params: {"s2st": {"target_language": "en"}}'
            )
        else:
            pass
        if self.target_languages and target_language not in self.target_languages:
            raise ValueError(
                f"target_language must be one of {list(self.target_languages)}, "
                f"got {target_language!r}"
            )
        else:
            pass
        max_new_tokens = optional_int(params, "max_new_tokens")
        max_tokens = optional_int(params, "max_tokens")
        seed = optional_int(params, "seed")
        started = time.perf_counter()
        audio_path, temporary_path = audio_path_for_pipeline(
            payload,
            max_bytes=self.max_audio_bytes,
        )
        try:
            try:
                if max_new_tokens is None:
                    extracted = self.pipe.extract(
                        audio_path,
                        lang=target_language,
                    )
                else:
                    extracted = self.pipe.extract(
                        audio_path,
                        lang=target_language,
                        max_new_tokens=max_new_tokens,
                    )
            except AssertionError as exc:
                if "source lang == target lang" in str(exc) or "同语对" in str(exc):
                    raise ValueError(
                        f"source language and target_language are both "
                        f"{target_language!r}; Index-Echo S2ST does not support "
                        "same-language pairs"
                    ) from exc
                else:
                    raise
            synth_options: dict[str, object] = {"out_wav": None}
            if max_tokens is not None:
                synth_options["max_tokens"] = max_tokens
            else:
                pass
            if seed is not None:
                synth_options["seed"] = seed
            else:
                pass
            waveform, synthesis = self.pipe.synth(extracted, **synth_options)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            else:
                pass

        target_text = extracted["tgt_raw"]
        payload.data = {
            **audio_waveform_payload(
                waveform,
                sample_rate=self.sample_rate,
                modality="audio",
                source_hint="Index-Echo",
            ),
            "text": target_text,
            "target_text": target_text,
            "target_text_cv": extracted["tgt_cv"],
            "source_text": extracted["src_line"],
            "source_language": extracted["src_lang"],
            "target_language": target_language,
            "finish_reason": "stop" if synthesis.get("hit_eos") else "length",
            "modality": "audio",
            "usage": {
                "engine_time_s": round(time.perf_counter() - started, 3),
                "speech_output_tokens": int(synthesis["n_tokens"]),
            },
        }
        return payload


__all__ = ["STAGE_NAME", "IndexS2STRuntime"]
