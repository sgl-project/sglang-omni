# SPDX-License-Identifier: Apache-2.0
"""Shared audio utilities."""

from __future__ import annotations

import functools
import hashlib
import io
import logging
import math
import os
import wave
from typing import TypedDict
from urllib.parse import unquote, urlparse

import av
import httpx
import numpy as np
import pybase64
import torch
import torchaudio
import xxhash
from numpy.typing import NDArray
from sglang import LazyImport

current_platform: LazyImport = LazyImport("sglang_omni.platforms", "current_platform")

_DEFAULT_REQUEST_TIMEOUT = 5
logger = logging.getLogger(__name__)


class ResampleOptions(TypedDict, total=False):
    lowpass_filter_width: int
    rolloff: float
    resampling_method: str
    beta: float | None


class AudioDecodeError(ValueError):
    """Raised when supplied encoded audio cannot be decoded."""


_TORCHCODEC_USABLE: bool | None = None


def check_torchcodec_ready() -> bool:
    """Whether the torchcodec decoder backend can be imported and can open a WAV.

    torchaudio 2.10+ delegates decoding to torchcodec. CPU-only torch images
    (e.g. Ascend NPU containers) may ship torchcodec wheels that cannot load
    because they link CUDA-only libraries (libnvrtc/libc10_cuda); in that case
    audio decoding falls back to soundfile and PyAV.
    """
    global _TORCHCODEC_USABLE
    if _TORCHCODEC_USABLE is None:
        probe_wav = io.BytesIO()
        with wave.open(probe_wav, "wb") as probe_writer:
            probe_writer.setnchannels(1)
            probe_writer.setsampwidth(2)
            probe_writer.setframerate(16000)
            probe_writer.writeframes(bytes(32))
        try:
            from torchcodec.decoders import AudioDecoder

            # note (Haoling Pu): torchcodec imports fine on a host without FFmpeg and fails on its first decoder, so only a decoder shows that decoding works.
            AudioDecoder(probe_wav.getvalue())
        except (ImportError, OSError, RuntimeError) as exc:
            _TORCHCODEC_USABLE = False
            logger.warning(
                "TorchCodec decoder is unavailable; falling back to soundfile "
                "and PyAV for audio decoding: %s",
                exc,
            )
        else:
            _TORCHCODEC_USABLE = True
    else:
        pass
    return _TORCHCODEC_USABLE


def decode_with_soundfile(
    source: str | bytes | io.BytesIO,
    *,
    source_name: str,
) -> tuple[torch.Tensor, int]:
    """Decode audio with SoundFile when TorchCodec cannot be loaded.

    Unlike torchaudio 2.10's TorchCodec-backed loader, SoundFile does not need
    FFmpeg or CUDA-linked TorchCodec libraries. It covers the PCM/container
    formats supported by libsndfile and is therefore a compatibility fallback,
    not a general replacement for TorchCodec.
    """
    import soundfile as sf

    decoder_source = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        data, sample_rate = sf.read(decoder_source, dtype="float32", always_2d=True)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as exc:
        # openai_errors.py regex-matches this message to return 400, not 500.
        raise AudioDecodeError(f"Could not decode {source_name} audio input") from exc
    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sample_rate)


def decode_with_pyav(
    source: str | bytes | io.BytesIO,
    *,
    source_name: str,
) -> tuple[torch.Tensor, int]:
    """Decode audio with PyAV when SoundFile cannot read the container format."""
    decoder_source = io.BytesIO(source) if isinstance(source, bytes) else source
    if isinstance(decoder_source, io.BytesIO):
        decoder_source.seek(0)
    else:
        pass
    try:
        with av.open(decoder_source) as container:
            audio_stream = next(
                (stream for stream in container.streams if stream.type == "audio"),
                None,
            )
            if audio_stream is None:
                raise ValueError("No audio stream found")
            else:
                pass
            sample_rate = audio_stream.rate
            frames: list[NDArray[np.float32]] = []
            for frame in container.decode(audio_stream):
                samples = frame.to_ndarray()
                channels = len(frame.layout.channels)
                if samples.size == 0 or channels == 0:
                    continue
                else:
                    pass
                if np.issubdtype(samples.dtype, np.unsignedinteger):
                    midpoint = (np.iinfo(samples.dtype).max + 1) / 2
                    samples = (samples.astype(np.float32) - midpoint) / midpoint
                elif np.issubdtype(samples.dtype, np.signedinteger):
                    full_scale = -float(np.iinfo(samples.dtype).min)
                    samples = samples.astype(np.float32) / full_scale
                else:
                    samples = samples.astype(np.float32, copy=False)
                # Planar frames are (channels, samples); packed frames interleave channels in one row.
                if frame.format.is_planar:
                    samples = samples.reshape(channels, -1)
                else:
                    samples = samples.reshape(-1, channels).T
                if frame.sample_rate:
                    sample_rate = frame.sample_rate
                else:
                    pass
                frames.append(samples)
        if not frames or not sample_rate:
            raise ValueError("No audio frames decoded")
        else:
            pass
        waveform = np.ascontiguousarray(
            np.concatenate(frames, axis=1), dtype=np.float32
        )
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except Exception as exc:
        # openai_errors.py regex-matches this message to return 400, not 500.
        raise AudioDecodeError(f"Could not decode {source_name} audio input") from exc
    return torch.from_numpy(waveform), int(sample_rate)


def decode_without_torchcodec(
    source: bytes | str,
    *,
    source_name: str,
) -> tuple[torch.Tensor, int]:
    """Decode audio with SoundFile first, then PyAV for containers libsndfile rejects."""
    try:
        return decode_with_soundfile(source, source_name=source_name)
    except AudioDecodeError:
        return decode_with_pyav(source, source_name=source_name)


def has_operational_decoder_cause(exc: BaseException) -> bool:
    current = exc.__cause__ or exc.__context__
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, torch.OutOfMemoryError):
            return True
        else:
            pass
        if not isinstance(current, (RuntimeError, ValueError)):
            return True
        else:
            pass
        current = current.__cause__ or current.__context__
    return False


def is_invalid_audio_source(source: bytes | str) -> bool:
    candidate = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        container = av.open(candidate)
    except (av.error.InvalidDataError, av.error.EOFError, ValueError):
        return True
    except Exception:
        return False

    try:
        audio_stream = next(
            (stream for stream in container.streams if stream.type == "audio"),
            None,
        )
        if audio_stream is None:
            return True
        else:
            pass
        try:
            decoded_frame = False
            for _frame in container.decode(audio_stream):
                decoded_frame = True
            return not decoded_frame
        except (av.error.InvalidDataError, av.error.EOFError, ValueError):
            return True
        except Exception:
            return False
    finally:
        container.close()


def load_with_torchaudio(
    source: bytes | str, *, source_name: str
) -> tuple[torch.Tensor, int]:
    if not check_torchcodec_ready():
        return decode_without_torchcodec(source, source_name=source_name)
    else:
        pass
    decoder_source = io.BytesIO(source) if isinstance(source, bytes) else source
    try:
        # Function-scoped import so torchaudio is resolved from sys.modules at
        # call time (upstream stages.py did the same, and unit tests rely on
        # monkeypatching sys.modules["torchaudio"]).
        import torchaudio as _torchaudio

        return _torchaudio.load(decoder_source)
    except ImportError:
        return decode_without_torchcodec(source, source_name=source_name)
    except (MemoryError, torch.OutOfMemoryError):
        raise
    except RuntimeError as exc:
        if has_operational_decoder_cause(exc):
            # Operational failures (e.g. decoder OOM) must propagate unchanged;
            # only decode-level failures are candidates for the fallback.
            raise
        else:
            pass
        if not is_invalid_audio_source(source):
            raise
        else:
            pass
        raise AudioDecodeError(f"Could not decode {source_name} audio input") from exc


def is_riff_wav(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def is_sun_au(data: bytes) -> bool:
    return len(data) >= 24 and data[:4] == b".snd"


def resample_with_scipy(
    audio_np: NDArray[np.float32], sample_rate: int, target_sample_rate: int
) -> NDArray[np.float32]:
    import scipy.signal

    orig_freq = int(sample_rate)
    new_freq = target_sample_rate
    gcd = math.gcd(orig_freq, new_freq)
    up = new_freq // gcd
    down = orig_freq // gcd
    resampled_np = scipy.signal.resample_poly(audio_np, up, down, axis=-1)
    return resampled_np.astype(np.float32)


def try_fast_wav_decode(
    data: bytes,
    target_sample_rate: int,
    resample_kwargs: ResampleOptions | None = None,
) -> NDArray[np.float32] | None:
    # Note (akazaakane): Keep unsupported WAV encodings on torchaudio so the fast
    # path never narrows existing format coverage.
    from sglang_omni.preprocessing.audio import parse_wav_bytes

    try:
        audio, sample_rate = parse_wav_bytes(data)
    except ValueError:
        return None
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if not audio.flags.writeable:
        audio = audio.copy()
    else:
        pass
    if sample_rate == target_sample_rate:
        return audio
    else:
        pass

    if current_platform.supports_torchaudio_resample():
        resampled = cached_resample(
            torch.from_numpy(audio),
            sample_rate,
            target_sample_rate,
            resample_kwargs,
        )
        return resampled.numpy()
    else:
        return resample_with_scipy(audio, sample_rate, target_sample_rate)


@functools.lru_cache(maxsize=32)
def resample_kernel(
    orig_freq: int,
    new_freq: int,
    gcd: int,
    kwargs_items: tuple[tuple[str, int | float | str | None], ...],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, int]:
    # Note (Jiaxin Deng): torchaudio rebuilds this per call even though it
    # depends only on the rate pair, the options and the tensor type.
    return torchaudio.functional.functional._get_sinc_resample_kernel(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        orig_freq,
        new_freq,
        gcd,
        device=device,
        dtype=dtype,
        **dict(kwargs_items),
    )


def cached_resample(
    waveform: torch.Tensor,
    orig_freq: int,
    new_freq: int,
    resample_kwargs: ResampleOptions | None,
) -> torch.Tensor:
    kwargs = dict(resample_kwargs or {})
    orig_freq, new_freq = int(orig_freq), int(new_freq)
    try:
        gcd = math.gcd(orig_freq, new_freq)
        kernel, width = resample_kernel(
            orig_freq,
            new_freq,
            gcd,
            tuple(sorted(kwargs.items())),
            waveform.device,
            waveform.dtype,
        )
        return torchaudio.functional.functional._apply_sinc_resample_kernel(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            waveform, orig_freq, new_freq, gcd, kernel, width
        )
    except (AttributeError, TypeError, RuntimeError):
        return torchaudio.functional.resample(waveform, orig_freq, new_freq, **kwargs)


def decode_audio_data_uri(value: str) -> bytes | None:
    if not value.startswith("data:"):
        return None
    else:
        pass
    header, separator, payload = value.partition(",")
    if not separator or ";base64" not in header.lower() or not payload:
        raise AudioDecodeError("Invalid base64 audio data URI")
    else:
        pass
    try:
        return pybase64.b64decode(payload, validate=True)
    except Exception as exc:
        raise AudioDecodeError("Invalid base64 audio data URI") from exc


def audio_request_timeout() -> int:
    """Seconds an audio URL fetch may take, from REQUEST_TIMEOUT."""
    try:
        timeout = int(os.getenv("REQUEST_TIMEOUT", str(_DEFAULT_REQUEST_TIMEOUT)))
    except ValueError:
        return _DEFAULT_REQUEST_TIMEOUT
    if timeout <= 0:
        return _DEFAULT_REQUEST_TIMEOUT
    else:
        pass
    return timeout


def load_audio(
    source: object,
    source_name: str = "audio",
    target_sample_rate: int = 16000,
    mono: bool = True,
    trim_top_db: float | None = None,
    resample_kwargs: ResampleOptions | None = None,
) -> NDArray[np.float32]:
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

    if isinstance(source, bytes):
        # Note (akazaakane): The direct WAV/NumPy path avoids torchaudio decoder
        # startup when mono=True without changing channel-preserving loads.
        if mono and trim_top_db is None and is_riff_wav(source):
            fast = try_fast_wav_decode(
                source, target_sample_rate, resample_kwargs=resample_kwargs
            )
            if fast is not None:
                return fast
            else:
                pass
        else:
            pass
        audio, sample_rate = load_with_torchaudio(source, source_name=source_name)
    elif isinstance(source, str):
        audio, sample_rate = load_with_torchaudio(source, source_name=source_name)
    else:
        raise ValueError(
            f"Unsupported {source_name} audio input: {type(source).__name__}"
        )

    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    else:
        pass
    if mono and audio.ndim == 2 and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    else:
        pass
    audio = audio.to(torch.float32)
    if trim_top_db is not None:
        import librosa

        trimmed, _ = librosa.effects.trim(audio.numpy(), top_db=trim_top_db)
        audio = torch.from_numpy(trimmed)
    else:
        pass
    if sample_rate != target_sample_rate:
        if current_platform.supports_torchaudio_resample():
            audio = torchaudio.functional.resample(
                audio,
                int(sample_rate),
                target_sample_rate,
                **dict(resample_kwargs or {}),
            )
        else:
            waveform_np = audio.cpu().numpy()
            resampled_np = resample_with_scipy(
                waveform_np, int(sample_rate), target_sample_rate
            )
            audio = torch.from_numpy(resampled_np).float()
    else:
        pass
    if mono:
        audio = audio.squeeze(0)
    else:
        pass
    return audio.cpu().numpy()


def audio_fingerprint(audio: NDArray[np.generic]) -> str:
    contiguous = np.ascontiguousarray(audio, dtype=np.float32)
    return xxhash.xxh3_128_hexdigest(contiguous)


def audio_fingerprint_int(fingerprint: str) -> int:
    return int(fingerprint[:16], 16)


def audio_item_identity(fingerprint: str) -> bytes:
    """The 32-byte identity of one audio's multimodal item.

    It comes from the waveform fingerprint alone, so an item built without features on an
    encoder cache hit gets the placeholder ids of the item that filled the cache.
    """
    return hashlib.sha256(b"audio\0" + fingerprint.encode()).digest()
