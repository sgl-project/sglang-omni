# SPDX-License-Identifier: Apache-2.0
"""Batch whole-utterance CTC requests and restore submission order."""

from __future__ import annotations

from pathlib import Path
from stat import S_ISDIR
from urllib.parse import unquote, urlparse

import httpx
import torch
from sentencepiece import SentencePieceProcessor

from sglang_omni.models.sensevoice.config import SenseVoicePipelineConfig
from sglang_omni.models.sensevoice.frontend import acoustic_features, load_cmvn
from sglang_omni.models.sensevoice.model import (
    FIRST_TAG_ID,
    LANGUAGE_IDS,
    VOCAB_SIZE,
    SenseVoiceSmall,
    Utterance,
    collapse_ctc,
)
from sglang_omni.preprocessing.transcription import (
    police_request_audio,
    resolve_audio_source,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio import (
    decode_audio,
    has_operational_decoder_cause,
    resample_audio,
    resample_kernel_elements,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.device import resolve_concrete_device

SAMPLE_RATE = 16000
MAX_RESAMPLE_KERNEL_ELEMENTS = 1 << 20


def unavailable_local_file(source: object) -> bool:
    if not isinstance(source, str) or source.startswith(
        ("data:", "http://", "https://")
    ):
        return False
    elif source.startswith("file://"):
        source = unquote(urlparse(source).path)
    else:
        pass
    try:
        return S_ISDIR(Path(source).stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return True


def decode_clip(payload: StagePayload) -> torch.Tensor:
    source = resolve_audio_source(payload)
    checked = None
    try:
        checked = police_request_audio(source)
        audio, sample_rate = decode_audio(checked, source_name="SenseVoiceSmall")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        # note (Haoyang Ping): Both the connector and HTTP client can include a signed URL in their errors.
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            raise ValueError("could not load remote audio") from None
        else:
            raise
    except (
        RuntimeError,
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
    ) as exc:
        # note (Haoyang Ping): TorchCodec reports missing files as RuntimeError. Check the policy-approved path only after decoding fails.
        if (
            isinstance(exc, torch.OutOfMemoryError)
            or has_operational_decoder_cause(exc)
            or not unavailable_local_file(checked)
        ):
            raise
        else:
            raise ValueError("expected an existing local audio file") from None
    # note (Haoyang Ping): Bound the filter bank before allocating it. Even a short 16001 Hz clip would need 256 million coefficients.
    if (
        sample_rate <= 0
        or resample_kernel_elements(sample_rate, SAMPLE_RATE)
        > MAX_RESAMPLE_KERNEL_ELEMENTS
    ):
        raise ValueError("unsupported sample rate, please resample to 16 kHz")
    elif audio.numel() * 1000 < 25 * sample_rate:
        raise ValueError("expected at least 25 ms of audio")
    elif audio.numel() > sample_rate * SenseVoicePipelineConfig.max_native_clip_s:
        raise ValueError("each clip must be at most 30 seconds")
    else:
        return torch.from_numpy(resample_audio(audio, sample_rate, SAMPLE_RATE))


def prepare_utterance(
    payload: StagePayload,
    cmvn: tuple[torch.Tensor, torch.Tensor],
    use_itn: bool,
    dither: float,
) -> tuple[Utterance | None, float]:
    params = payload.request.params
    language = str(params.get("language") or "auto").strip().lower()
    if language not in LANGUAGE_IDS:
        raise ValueError("language must be auto, zh, en, ja, ko or yue")
    elif params.get("task", "transcribe") != "transcribe":
        raise ValueError("only transcription is supported")
    elif params.get("prompt") or params.get("keyterms") or params.get("hotwords"):
        raise ValueError("prompts and hotwords are not supported")
    elif params.get("temperature") or params.get("beam_width", 1) not in (None, 1):
        raise ValueError("greedy CTC requires temperature=0 and beam_width=1")
    elif (
        params.get("repetition_penalty", 1.0) != 1.0
        or params.get("max_new_tokens") is not None
    ):
        raise ValueError(
            "repetition_penalty and max_new_tokens do not apply to greedy CTC"
        )
    else:
        pass
    itn = params.get("itn", use_itn)
    if not isinstance(itn, bool):
        raise ValueError("itn must be a boolean")
    else:
        pass
    waveform = decode_clip(payload)
    duration_s = waveform.numel() / SAMPLE_RATE
    features = acoustic_features(waveform, cmvn, dither)
    if features is None:
        return None, duration_s
    else:
        return Utterance(features, language, itn), duration_s


def transcription(
    payload: StagePayload,
    frames: list[int],
    duration_s: float,
    tokenizer: SentencePieceProcessor,
    include_tags: bool,
) -> StagePayload:
    ids = collapse_ctc(frames)
    language = None
    if ids and ids[0] >= FIRST_TAG_ID:
        tag = tokenizer.id_to_piece(ids[0])[2:-2]
        if tag in LANGUAGE_IDS:
            language = tag
        else:
            pass
    else:
        pass
    text_ids = ids if include_tags else [token for token in ids if token < FIRST_TAG_ID]
    return StagePayload(
        request_id=payload.request_id,
        request=payload.request,
        data={
            "text": tokenizer.decode(text_ids) if text_ids else "",
            "language": language,
            "duration_s": duration_s,
            "audio_tokens": max(0, len(frames) - 4),
            "completion_tokens": len(text_ids),
            "finish_reason": "stop",
            "modality": "text",
        },
    )


def create_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    max_batch_size: int = 8,
    max_batch_wait_ms: float = 2,
    use_itn: bool = True,
    dither: float = 0.0,
    include_tags: bool = False,
) -> SimpleScheduler:
    path = Path(resolve_checkpoint(model_path))
    cmvn = load_cmvn(path / "am.mvn")
    tokenizer = SentencePieceProcessor(
        model_file=str(path / "chn_jpn_yue_eng_ko_spectok.bpe.model")
    )
    if (
        tokenizer.vocab_size() != VOCAB_SIZE
        or tokenizer.id_to_piece(FIRST_TAG_ID) != "<|zh|>"
    ):
        raise ValueError("Expected the SenseVoiceSmall vocabulary and control tags")
    else:
        pass
    model = SenseVoiceSmall.from_checkpoint(
        path, resolve_concrete_device(device, gpu_id)
    )

    def transcribe_batch(
        payloads: list[StagePayload],
    ) -> list[StagePayload | BaseException]:
        results: list[StagePayload | BaseException] = list(payloads)
        requests = []
        for index, payload in enumerate(payloads):
            try:
                utterance, duration_s = prepare_utterance(
                    payload, cmvn, use_itn, dither
                )
            except ValueError as exc:
                results[index] = ValueError(f"SenseVoiceSmall request: {exc}")
                continue
            if utterance is None:
                results[index] = transcription(
                    payload, [], duration_s, tokenizer, include_tags
                )
            else:
                requests.append((index, utterance, duration_s))
        if requests:
            frames = model([item for _, item, _ in requests])
            for (index, _, duration_s), ids in zip(requests, frames, strict=True):
                results[index] = transcription(
                    payloads[index], ids, duration_s, tokenizer, include_tags
                )
        else:
            pass
        return results

    def transcribe(payload: StagePayload) -> StagePayload:
        result = transcribe_batch([payload])[0]
        if isinstance(result, BaseException):
            raise result
        else:
            return result

    return SimpleScheduler(
        compute_fn=transcribe,
        batch_compute_fn=transcribe_batch,
        max_batch_size=max_batch_size,
        max_batch_wait_ms=max_batch_wait_ms,
        batch_wait_when_idle=False,
    )
