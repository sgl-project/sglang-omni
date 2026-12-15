# SPDX-License-Identifier: Apache-2.0
"""Read a speech source once and preserve its original bytes for voice conditioning."""

import base64
import io
from itertools import chain
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import soxr
from numpy.typing import NDArray

from sglang_omni.models.index_translate import IndexRequestError
from sglang_omni.preprocessing.audio import AudioTooLongError, decode_audio_bytes
from sglang_omni.preprocessing.base import MediaIO, is_url
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.preprocessing.text import split_content_parts
from sglang_omni.preprocessing.transcription import resolve_audio_source
from sglang_omni.proto.request import StagePayload
from sglang_omni.utils.audio import AudioDecodeError, audio_request_timeout

SAMPLE_RATE = 16000


class ClipBytes(MediaIO[bytes]):
    def load_bytes(self, data: bytes) -> bytes:
        return data

    def load_base64(self, media_type: str, data: str) -> bytes:
        return base64.b64decode(data, validate=True)

    def load_file(self, filepath: Path) -> bytes:
        return filepath.read_bytes()


def read_clip(source: str | bytes) -> bytes:
    if isinstance(source, bytes):
        return source
    elif is_url(source):
        return get_global_resource_connector().load_resource(
            source, ClipBytes(), timeout=audio_request_timeout()
        )
    else:
        return get_global_resource_connector().load_local_path(source, ClipBytes())


def audio_source(payload: StagePayload, *, allow_video: bool = False) -> bytes:
    inputs = payload.request.inputs
    if isinstance(inputs, list) or isinstance(inputs, dict) and "messages" in inputs:
        source = inputs if isinstance(inputs, dict) else {"messages": inputs}
        _, media = split_content_parts(source["messages"])
        videos = [*media.videos, *source.get("videos", [])]
        clips = [*media.audios, *source.get("audios", []), *videos]
        if (
            len(clips) != 1
            or media.images
            or source.get("images")
            or (videos and not allow_video)
        ):
            raise IndexRequestError("Index-Echo requires exactly one speech recording")
        else:
            return read_clip(clips[0])
    else:
        uploaded = resolve_audio_source(payload)
        if not isinstance(uploaded, (bytes, str)):
            raise IndexRequestError(
                "Index-Translate requires exactly one speech recording"
            )
        else:
            return read_clip(uploaded)


def decode_samples(
    data: bytes, max_seconds: int | None
) -> tuple[NDArray[np.float32], int]:
    try:
        return decode_audio_bytes(data, max_seconds=max_seconds)
    except AudioTooLongError as error:
        raise IndexRequestError(
            f"Index-Translate accepts audio up to {max_seconds} seconds"
        ) from error
    except (ValueError, OSError) as error:
        raise AudioDecodeError(
            "Could not decode Index-Translate audio input"
        ) from error


def resample_clip(samples: NDArray[np.float32], rate: int) -> NDArray[np.float32]:
    if rate == SAMPLE_RATE:
        return samples
    else:
        # The released librosa frontend rounds duration up, while soxr rounds to nearest.
        length = (len(samples) * SAMPLE_RATE + rate - 1) // rate
        output = soxr.resample(samples, rate, SAMPLE_RATE)
        return (
            output
            if len(output) == length
            else np.pad(output, (0, length - len(output)))
        )


def decode_clip(data: bytes, max_seconds: int | None = None) -> NDArray[np.float32]:
    return resample_clip(*decode_samples(data, max_seconds))


def subtitle_clip(data: bytes) -> NDArray[np.float32]:
    """Echo runs VAD and transcription on the same mono FFmpeg PCM16 signal."""
    try:
        with av.open(io.BytesIO(data)) as container:
            if not container.streams.audio:
                raise ValueError("No audio track in Index-Echo input")
            else:
                resampler = av.AudioResampler(
                    format="s16", layout="mono", rate=SAMPLE_RATE
                )
            frames = chain(container.decode(audio=0), [None])
            pcm = [
                chunk.to_ndarray().reshape(-1)
                for frame in frames
                for chunk in resampler.resample(frame)
            ]
    except (av.FFmpegError, OSError, ValueError) as error:
        raise AudioDecodeError("Could not decode Index-Echo audio input") from error
    if not pcm:
        raise IndexRequestError("Index-Echo requires a nonempty audio track")
    else:
        return np.concatenate(pcm).astype(np.float32) / 32768.0


def dubbing_clip(data: bytes, max_seconds: int) -> tuple[bytes, NDArray[np.float32]]:
    samples, rate = decode_samples(data, max_seconds)
    peak = float(np.max(np.abs(samples), initial=0))
    if not np.isfinite(peak) or peak == 0:
        raise IndexRequestError("Dubbing needs a non-silent speech recording")
    elif peak < 0.01:
        # Very quiet speech can send Echo into a translation loop. Keep the
        # speaker reference at its native rate and give both paths the same gain.
        samples = samples * (0.05 / peak)
        buffer = io.BytesIO()
        sf.write(buffer, samples, rate, format="WAV", subtype="FLOAT")
        data = buffer.getvalue()
    else:
        pass
    return data, resample_clip(samples, rate)
