# SPDX-License-Identifier: Apache-2.0
"""Cohere ASR v2 request audio kept at its own sample rate, for resampling on the encoder's device.

The shared loader resamples every clip to the model's rate on the build thread.
With device resampling the request builder needs the samples that loader
decodes before that step; these helpers decode them the same way, from the
same shared pieces, and leave the shared loader as it is for every model.
"""

from __future__ import annotations

from urllib.parse import unquote, urlparse

import httpx
import numpy as np
import torch
import xxhash
from numpy.typing import NDArray

from sglang_omni.models.cohere_asr_v2.resample import resampled_length
from sglang_omni.preprocessing.audio import NonFiniteAudioError, parse_wav_bytes
from sglang_omni.preprocessing.transcription import (
    PreparedAudio,
    police_request_audio,
    resolve_audio_source,
)
from sglang_omni.proto import StagePayload
from sglang_omni.utils.audio import (
    audio_fingerprint,
    audio_request_timeout,
    decode_audio_data_uri,
    is_riff_wav,
    load_with_torchaudio,
)


def load_audio_at_source_rate(
    source: object, source_name: str = "audio"
) -> tuple[NDArray[np.float32], int]:
    """Mono float32 samples and their own rate, decoded as load_audio decodes them before it resamples.

    Sources resolve as in load_audio, a WAV the dependency-free parser reads skips
    torchaudio as there, and other channels are averaged into one as there.
    """
    if isinstance(source, memoryview):
        source = source.tobytes()
    else:
        pass
    if isinstance(source, bytearray):
        source = bytes(source)
    else:
        pass
    if isinstance(source, str):
        decoded = decode_audio_data_uri(source)
        if decoded is not None:
            source = decoded
        elif source.startswith(("http://", "https://")):
            response = httpx.get(
                source, timeout=audio_request_timeout(), follow_redirects=True
            )
            response.raise_for_status()
            source = response.content
        elif source.startswith("file://"):
            source = unquote(urlparse(source).path)
        else:
            pass
    else:
        pass

    if isinstance(source, bytes) and is_riff_wav(source):
        try:
            samples, sample_rate = parse_wav_bytes(source)
        except NonFiniteAudioError:
            raise
        except ValueError:
            pass
        else:
            samples = np.ascontiguousarray(samples, dtype=np.float32)
            if not samples.flags.writeable:
                samples = samples.copy()
            else:
                pass
            return samples, int(sample_rate)
    else:
        pass
    if isinstance(source, (bytes, str)):
        audio, sample_rate = load_with_torchaudio(source, source_name=source_name)
    else:
        raise ValueError(
            f"Unsupported {source_name} audio input: {type(source).__name__}"
        )
    if audio.ndim == 2 and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    else:
        pass
    return audio.to(torch.float32).reshape(-1).numpy(), int(sample_rate)


def prepare_audio_at_source_rate(
    payload: StagePayload,
    *,
    source_name: str,
    target_sample_rate: int,
    max_duration_s: float | None = None,
) -> PreparedAudio:
    """prepare_audio's PreparedAudio with the waveform left at its own sample_rate.

    The duration, and so the duration limit, is that of the waveform resampled to
    target_sample_rate. Audio already at that rate gets prepare_audio's
    fingerprint; the fingerprint of other audio hashes its samples seeded with
    their rate, since the same samples at another rate are other audio.
    """
    source = police_request_audio(resolve_audio_source(payload))
    waveform, sample_rate = load_audio_at_source_rate(source, source_name=source_name)
    duration_s = float(
        resampled_length(len(waveform), sample_rate, target_sample_rate)
        / target_sample_rate
    )
    if max_duration_s is not None and duration_s > max_duration_s:
        raise ValueError(
            f"{source_name} accepts audio up to {max_duration_s} seconds, "
            f"got {duration_s:.3f} seconds"
        )
    else:
        pass
    if sample_rate == target_sample_rate:
        fingerprint = audio_fingerprint(waveform)
    else:
        fingerprint = xxhash.xxh3_128_hexdigest(
            np.ascontiguousarray(waveform, dtype=np.float32), seed=sample_rate
        )
    return PreparedAudio(
        waveform=waveform,
        sample_rate=sample_rate,
        duration_s=duration_s,
        fingerprint=fingerprint,
    )
