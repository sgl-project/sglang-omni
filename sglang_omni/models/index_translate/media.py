# SPDX-License-Identifier: Apache-2.0
"""Read a speech source once and preserve its original bytes for voice conditioning."""

import base64
import io
from itertools import chain
from pathlib import Path
from threading import local

import av
import librosa
import numpy as np
import soxr
import torch
from numpy.typing import NDArray
from scipy.io import wavfile
from silero_vad import get_speech_timestamps, load_silero_vad

from sglang_omni.models.index_translate import ASR_WINDOW_SECONDS, IndexRequestError
from sglang_omni.models.index_translate.config import IndexTranslatePipelineConfig
from sglang_omni.preprocessing.audio import AudioTooLongError, decode_audio_bytes
from sglang_omni.preprocessing.base import MediaIO, is_url
from sglang_omni.preprocessing.resource_connector import get_global_resource_connector
from sglang_omni.preprocessing.text import split_content_parts
from sglang_omni.preprocessing.transcription import resolve_audio_source
from sglang_omni.proto.request import StagePayload
from sglang_omni.serve.transcription_chunking import RMSSplitter
from sglang_omni.utils.audio import AudioDecodeError, audio_request_timeout

SAMPLE_RATE = 16000
ASR_SILENCE_PEAK = 4 / 32768  # Four PCM16 levels, about -78 dBFS.
margin_detector = local()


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


def recognition_windows(waveform: NDArray[np.float32]) -> list[NDArray[np.float32]]:
    """Use the transcription endpoint's quiet cuts for long, unsegmented inputs."""
    limit = ASR_WINDOW_SECONDS * SAMPLE_RATE
    if len(waveform) <= limit:
        return [waveform]
    else:
        splitter = RMSSplitter(
            search_window_s=IndexTranslatePipelineConfig.split_search_window_s
        )
        spans = splitter.split(
            waveform,
            SAMPLE_RATE,
            limit,
            min_tail_s=IndexTranslatePipelineConfig.min_tail_s,
        )
        return [
            waveform[start:end]
            for start, end in spans
            if np.max(np.abs(waveform[start:end])) > ASR_SILENCE_PEAK
        ] or [waveform]


def speech_bounds(samples: NDArray[np.float32], rate: int) -> tuple[int, int]:
    """Find the outer speech interval with 40 ms frames and a 20 ms hop."""
    _, (start, end) = librosa.effects.trim(
        samples,
        top_db=25,
        frame_length=max(2, rate // 25),
        hop_length=max(1, rate // 50),
    )
    return int(start), int(end)


def margin_contains_speech(
    samples: NDArray[np.float32], rate: int, start: int, end: int
) -> bool:
    # A loud speaker can mask a quieter one in a relative-energy test.
    # Silero keeps recurrent state, so each request builder needs its own model.
    if not hasattr(margin_detector, "vad"):
        margin_detector.vad = load_silero_vad()
    else:
        pass
    return any(
        get_speech_timestamps(
            torch.from_numpy(resample_clip(edge, rate)),
            margin_detector.vad,
            sampling_rate=SAMPLE_RATE,
        )
        for edge in (samples[:start], samples[end:])
        if edge.size
    )


def prepare_asr_audio(waveform: NDArray[np.float32], scale: str) -> NDArray[np.float32]:
    """Keep the input duration separate from the signal used for recognition."""
    if (
        len(waveform) > SAMPLE_RATE
        and np.max(np.abs(waveform[-SAMPLE_RATE:])) <= ASR_SILENCE_PEAK
    ):
        # For an entirely quiet recording argmax returns zero, preserving the clip.
        tail = int(np.argmax(np.abs(waveform[::-1]) > ASR_SILENCE_PEAK))
        waveform = waveform[: len(waveform) - tail + SAMPLE_RATE // 4]
    else:
        pass
    if scale == "2B" and len(waveform) > 2 * SAMPLE_RATE:
        # The 2B recognizer can repeat a phrase when most of the recording
        # is room tone on either side of it. Preserve all internal pauses.
        start, end = speech_bounds(waveform, SAMPLE_RATE)
        margin = min(start, len(waveform) - end)
        if margin >= SAMPLE_RATE and 2 * (end - start) < len(waveform):
            pad = SAMPLE_RATE // 2
            start, end = start - pad, end + pad
            if margin_contains_speech(waveform, SAMPLE_RATE, start, end):
                return waveform
            else:
                return waveform[start:end]
        else:
            pass
    elif scale in ("9B", "35B"):
        # Quiet recordings can lose words or whole sentences.
        peak = float(np.max(np.abs(waveform)))
        if ASR_SILENCE_PEAK < peak < 0.01:
            return waveform * (0.1 / peak)
        else:
            pass
    else:
        pass
    return waveform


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


def dubbing_clip(
    data: bytes, max_seconds: int, *, tail_seconds: float
) -> tuple[bytes, NDArray[np.float32]]:
    samples, rate = decode_samples(data, max_seconds)
    peak = float(np.max(np.abs(samples), initial=0))
    if not np.isfinite(peak) or peak == 0:
        raise IndexRequestError("Dubbing needs a non-silent speech recording")
    else:
        start, end = speech_bounds(samples, rate)
        # A long lead-in can make the speech decoder continue the noise.
        start = start - rate // 4 if start >= rate else 0
        end = (
            end + int(rate * tail_seconds)
            if len(samples) - end >= rate
            else len(samples)
        )
    if (start or end < len(samples)) and margin_contains_speech(
        samples, rate, start, end
    ):
        start, end = 0, len(samples)
    else:
        pass
    if peak < 0.01:
        samples = samples * (0.05 / peak)
    else:
        pass
    if peak < 0.01 or start > 0 or end < len(samples):
        # Use the same utterance for the transcript and speaker reference.
        samples = samples[start:end]
        buffer = io.BytesIO()
        # Reference caching uses the WAV bytes, so the header must not contain a timestamp.
        wavfile.write(buffer, rate, samples)
        data = buffer.getvalue()
    else:
        pass
    return data, resample_clip(samples, rate)
