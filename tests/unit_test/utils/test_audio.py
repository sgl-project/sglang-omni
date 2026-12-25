# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ast
import io
import struct
import sys
import wave
from pathlib import Path
from types import ModuleType

import av
import numpy as np
import pybase64
import pytest
import soundfile as sf

from sglang_omni.utils import audio
from sglang_omni.utils.audio import AudioDecodeError, load_audio
from sglang_omni.utils.g711 import ALAW, MULAW, wrap_g711_as_wav


def wav_bytes(
    num_samples: int = 1600, sample_rate: int = 16000, num_channels: int = 1
) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(num_channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * num_samples * num_channels)
    return buffer.getvalue()


def test_load_audio_accepts_base64_data_uri() -> None:
    encoded = pybase64.b64encode(wav_bytes()).decode("ascii")

    samples = load_audio(f"data:audio/wav;base64,{encoded}")

    assert samples.shape == (1600,)


def test_load_audio_rejects_non_base64_data_uri() -> None:
    with pytest.raises(ValueError, match="Invalid base64 audio data URI"):
        load_audio("data:audio/wav,not-base64")


def test_check_torchcodec_ready_probes_decoder_and_warns_once(
    monkeypatch, caplog
) -> None:
    fake_torchcodec = ModuleType("torchcodec")
    monkeypatch.setitem(sys.modules, "torchcodec", fake_torchcodec)
    monkeypatch.delitem(sys.modules, "torchcodec.decoders", raising=False)
    monkeypatch.setattr(audio, "_TORCHCODEC_USABLE", None)

    with caplog.at_level("WARNING", logger=audio.__name__):
        assert audio.check_torchcodec_ready() is False
        assert audio.check_torchcodec_ready() is False

    fallback_records = [
        record
        for record in caplog.records
        if "falling back to soundfile" in record.getMessage()
    ]
    assert len(fallback_records) == 1


def test_load_audio_falls_back_when_torchcodec_imports_but_cannot_decode(
    monkeypatch,
) -> None:
    """A FLAC upload returned HTTP 500 on a host without FFmpeg, where torchcodec imports but every decode fails."""

    def fail_to_load_library(source):
        raise RuntimeError("Could not load libtorchcodec")

    fake_decoders = ModuleType("torchcodec.decoders")
    fake_decoders.AudioDecoder = fail_to_load_library
    monkeypatch.setitem(sys.modules, "torchcodec", ModuleType("torchcodec"))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", fake_decoders)
    monkeypatch.setattr(audio, "_TORCHCODEC_USABLE", None)
    monkeypatch.setattr(audio.torchaudio, "load", fail_to_load_library)
    flac = io.BytesIO()
    sf.write(flac, np.linspace(-0.5, 0.5, 1600), 16000, format="FLAC")
    reference, _ = sf.read(io.BytesIO(flac.getvalue()), dtype="float32")

    samples = load_audio(flac.getvalue())

    np.testing.assert_array_equal(samples, reference)


def test_load_audio_falls_back_when_torchcodec_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)

    samples = load_audio(wav_bytes(), mono=False)

    assert samples.shape == (1, 1600)


def m4a_bytes(
    sample_rate: int = 16000,
    num_channels: int = 1,
    duration_s: float = 0.5,
) -> bytes:
    num_samples = int(sample_rate * duration_s)
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    left = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    if num_channels == 1:
        layout = "mono"
        planar = left.reshape(1, -1)
    elif num_channels == 2:
        layout = "stereo"
        right = (0.25 * np.cos(2 * np.pi * 660.0 * t)).astype(np.float32)
        planar = np.stack([left, right])
    else:
        raise ValueError(f"Unsupported channel count: {num_channels}")
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        audio_stream = container.add_stream("aac", rate=sample_rate)
        audio_stream.layout = layout
        frame = av.AudioFrame.from_ndarray(planar, format="fltp", layout=layout)
        frame.sample_rate = sample_rate
        for packet in audio_stream.encode(frame):
            container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)
    return buffer.getvalue()


@pytest.mark.parametrize("source_kind", ["bytes", "path"])
@pytest.mark.parametrize("mono", [True, False])
def test_load_audio_falls_back_to_pyav_for_m4a_when_torchcodec_is_unavailable(
    monkeypatch,
    tmp_path: Path,
    source_kind: str,
    mono: bool,
) -> None:
    """Valid M4A uploads failed with AudioDecodeError when TorchCodec was unavailable because libsndfile cannot read MP4/AAC containers."""
    clip = m4a_bytes(sample_rate=44100, num_channels=2, duration_s=0.5)
    with pytest.raises(sf.LibsndfileError):
        sf.read(io.BytesIO(clip))

    def fail_torchaudio_load(source):
        raise AssertionError("torchaudio.load must not be called without TorchCodec")

    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)
    monkeypatch.setattr(audio.torchaudio, "load", fail_torchaudio_load)
    if source_kind == "path":
        clip_path = tmp_path / "upload.m4a"
        clip_path.write_bytes(clip)
        source: bytes | str = str(clip_path)
    else:
        source = clip

    samples = load_audio(source, source_name="Qwen3-ASR", mono=mono)

    assert samples.dtype == np.float32
    assert np.isfinite(samples).all()
    if mono:
        assert samples.ndim == 1
        assert 7500 <= samples.shape[0] <= 10500
        assert float(np.max(np.abs(samples))) > 0.2
    else:
        assert samples.ndim == 2
        assert samples.shape[0] == 2
        assert 7500 <= samples.shape[1] <= 10500
        left_rms = float(np.sqrt(np.mean(samples[0] ** 2)))
        right_rms = float(np.sqrt(np.mean(samples[1] ** 2)))
        assert left_rms > 0.25
        assert 0.1 < right_rms < left_rms


def test_load_audio_falls_back_to_pyav_for_m4a_when_torchaudio_import_fails(
    monkeypatch,
) -> None:
    """M4A decoding must also fall back to PyAV when importing torchaudio raises ImportError."""
    clip = m4a_bytes(sample_rate=16000, num_channels=1, duration_s=0.5)
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: True)
    monkeypatch.setitem(sys.modules, "torchaudio", None)

    samples = load_audio(clip, source_name="Qwen3-ASR", target_sample_rate=16000)

    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert 7500 <= samples.shape[0] <= 10500
    assert float(np.max(np.abs(samples))) > 0.3


def test_load_audio_pyav_fallback_preserves_packed_stereo_channels(
    monkeypatch, tmp_path: Path
) -> None:
    """Packed multi-channel PCM streams decoded via PyAV must preserve channel assignment and amplitude."""
    sample_rate = 16000
    num_samples = 1600
    values = np.tile([0.25, -0.125], (num_samples, 1))
    packed = (values * 32768).astype(np.int16).reshape(1, -1)
    mkv_path = tmp_path / "packed_stereo.mkv"
    with av.open(str(mkv_path), mode="w") as container:
        stream = container.add_stream("pcm_s16le", rate=sample_rate)
        stream.layout = "stereo"
        frame = av.AudioFrame.from_ndarray(packed, format="s16", layout="stereo")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with pytest.raises(sf.LibsndfileError):
        sf.read(str(mkv_path))
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)

    samples = load_audio(str(mkv_path), target_sample_rate=sample_rate, mono=False)

    assert samples.shape == (2, num_samples)
    assert samples.dtype == np.float32
    np.testing.assert_allclose(samples[0], 0.25, atol=1e-7)
    np.testing.assert_allclose(samples[1], -0.125, atol=1e-7)


@pytest.mark.parametrize(
    "case_name", ["random_bytes", "truncated_m4a", "video_only_mp4", "missing_path"]
)
def test_load_audio_fallback_rejects_invalid_and_audio_less_inputs(
    monkeypatch, tmp_path: Path, case_name: str
) -> None:
    """Genuinely corrupt, missing, or audio-less inputs must still raise AudioDecodeError when TorchCodec is unavailable."""
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)
    if case_name == "random_bytes":
        source: bytes | str = b"not audio data"
    elif case_name == "truncated_m4a":
        source = m4a_bytes(sample_rate=16000, num_channels=1, duration_s=0.25)[:64]
    elif case_name == "video_only_mp4":
        video_path = tmp_path / "silent.mp4"
        with av.open(str(video_path), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=25)
            stream.width = 16
            stream.height = 16
            stream.pix_fmt = "yuv420p"
            frame = av.VideoFrame.from_ndarray(
                np.zeros((16, 16, 3), dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        source = video_path.read_bytes()
    elif case_name == "missing_path":
        source = str(tmp_path / "missing.m4a")
    else:
        raise ValueError(f"Unknown case: {case_name}")

    with pytest.raises(
        AudioDecodeError, match=r"^Could not decode Qwen3-ASR audio input$"
    ) as exc_info:
        load_audio(source, source_name="Qwen3-ASR")

    assert exc_info.value.__cause__ is not None


def test_load_audio_pyav_fallback_preserves_memory_error(monkeypatch) -> None:
    """Operational MemoryError in the PyAV fallback must not be reclassified as AudioDecodeError."""

    def raise_memory_error(*args, **kwargs):
        raise MemoryError("pyav out of memory")

    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)
    monkeypatch.setattr(audio.av, "open", raise_memory_error)

    with pytest.raises(MemoryError, match="pyav out of memory"):
        load_audio(b"not-wav", source_name="Qwen3-ASR")


def test_load_audio_soundfile_fallback_error_matches_bad_request_pattern(
    monkeypatch,
) -> None:
    # Regression: the soundfile fallback (taken whenever TorchCodec can't
    # load, which is the common case on Apple/no-FFmpeg setups) raised a
    # message that didn't match the "Could not decode .+ audio input"
    # bad-request pattern in openai_errors.py, so invalid uploads surfaced
    # as HTTP 500 instead of 400 on any deployment without TorchCodec.
    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: False)

    with pytest.raises(
        AudioDecodeError, match=r"^Could not decode Fun-ASR audio input$"
    ):
        load_audio(b"not audio data", source_name="Fun-ASR")


def test_load_audio_preserves_wrapped_decoder_oom(monkeypatch) -> None:
    decoder_oom = audio.torch.OutOfMemoryError("decoder out of memory")

    def raise_wrapped_oom(source):
        del source
        try:
            raise decoder_oom
        except audio.torch.OutOfMemoryError as exc:
            raise RuntimeError("decoder failed") from exc

    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: True)
    monkeypatch.setattr(
        audio,
        "is_invalid_audio_source",
        lambda source: pytest.fail("OOM must not be classified as invalid media"),
        raising=False,
    )
    monkeypatch.setattr(audio.torchaudio, "load", raise_wrapped_oom)

    with pytest.raises(RuntimeError) as exc_info:
        load_audio(b"encoded-audio")

    assert exc_info.value.__cause__ is decoder_oom


def test_load_audio_classifies_corrupt_local_path(monkeypatch, tmp_path) -> None:
    corrupt_path = tmp_path / "corrupt.wav"
    corrupt_path.write_bytes(b"not-audio")

    def raise_decode_error(source):
        assert source == str(corrupt_path)
        raise RuntimeError("invalid audio data")

    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: True)
    monkeypatch.setattr(audio.torchaudio, "load", raise_decode_error)

    with pytest.raises(AudioDecodeError, match="Could not decode Test"):
        load_audio(str(corrupt_path), source_name="Test")


def test_load_audio_can_preserve_channels() -> None:
    encoded = pybase64.b64encode(wav_bytes(num_channels=2)).decode("ascii")

    samples = load_audio(f"data:audio/wav;base64,{encoded}", mono=False)

    assert samples.shape == (2, 1600)


def test_load_audio_accepts_file_uri(tmp_path) -> None:
    path = tmp_path / "audio.wav"
    path.write_bytes(wav_bytes())

    samples = load_audio(path.as_uri())

    assert samples.shape == (1600,)


class FakeHTTPResponse:
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.raise_checked = False

    def raise_for_status(self) -> None:
        self.raise_checked = True


def test_load_audio_accepts_http_url(monkeypatch) -> None:
    response = FakeHTTPResponse(wav_bytes())
    calls = []

    def fake_get(url: str, *, timeout: int, follow_redirects: bool):
        calls.append(
            {
                "url": url,
                "timeout": timeout,
                "follow_redirects": follow_redirects,
            }
        )
        return response

    monkeypatch.setenv("REQUEST_TIMEOUT", "7")
    monkeypatch.setattr(audio.httpx, "get", fake_get)

    samples = load_audio("https://example.test/audio.wav")

    assert samples.shape == (1600,)
    assert calls == [
        {
            "url": "https://example.test/audio.wav",
            "timeout": 7,
            "follow_redirects": True,
        }
    ]
    assert response.raise_checked


def test_load_audio_uses_default_timeout_for_invalid_env(monkeypatch) -> None:
    response = FakeHTTPResponse(wav_bytes())
    calls = []

    def fake_get(url: str, *, timeout: int, follow_redirects: bool):
        calls.append(timeout)
        return response

    monkeypatch.setenv("REQUEST_TIMEOUT", "abc")
    monkeypatch.setattr(audio.httpx, "get", fake_get)

    samples = load_audio("https://example.test/audio.wav")

    assert samples.shape == (1600,)
    assert calls == [
        audio._DEFAULT_REQUEST_TIMEOUT
    ]  # noqa: leading-underscore  # production name


def sine_wav_bytes(
    sample_rate: int = 16000,
    num_channels: int = 1,
    duration_s: float = 0.1,
    sampwidth: int = 2,
) -> bytes:
    num_samples = int(sample_rate * duration_s)
    t = np.arange(num_samples) / sample_rate
    samples = np.sin(2 * np.pi * 440.0 * t)
    if sampwidth == 2:
        frames = (samples * 32767).astype("<i2")
    elif sampwidth == 3:
        i32 = (samples * 8388607).astype("<i4")
        frames = np.zeros(num_samples * 3, dtype=np.uint8)
        raw = i32.astype("<i4").tobytes()
        for i in range(num_samples):
            frames[i * 3 : i * 3 + 3] = np.frombuffer(
                raw[i * 4 : i * 4 + 3], dtype=np.uint8
            )
    else:
        raise ValueError(sampwidth)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(num_channels)
        wav.setsampwidth(sampwidth)
        wav.setframerate(sample_rate)
        if num_channels > 1:
            interleaved = np.repeat(frames, num_channels) if sampwidth == 2 else frames
            wav.writeframes(interleaved.tobytes())
        else:
            wav.writeframes(frames.tobytes())
    return buffer.getvalue()


def float32_wav_bytes(sample_rate: int = 16000, num_samples: int = 1600) -> bytes:
    t = np.arange(num_samples) / sample_rate
    samples = np.sin(2 * np.pi * 440.0 * t).astype("<f4")
    data = samples.tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.mark.parametrize("sample_rate", [8000, 16000, 44100])
def test_load_audio_fast_path_matches_torchaudio(monkeypatch, sample_rate) -> None:
    wav = sine_wav_bytes(sample_rate=sample_rate)

    fast = load_audio(wav)

    monkeypatch.setattr(audio, "is_riff_wav", lambda data: False)
    slow = load_audio(wav)

    assert fast.dtype == slow.dtype == np.float32
    assert fast.shape == slow.shape
    np.testing.assert_allclose(fast, slow, atol=1e-6)


def test_load_audio_fast_path_matches_torchaudio_stereo(monkeypatch) -> None:
    wav = sine_wav_bytes(num_channels=2)

    fast = load_audio(wav)

    monkeypatch.setattr(audio, "is_riff_wav", lambda data: False)
    slow = load_audio(wav)

    np.testing.assert_allclose(fast, slow, atol=1e-6)


def test_load_audio_fast_path_handles_float32_wav() -> None:
    samples = load_audio(float32_wav_bytes())

    assert samples.shape == (1600,)
    assert samples.dtype == np.float32
    assert samples.flags.writeable
    samples[0] = 0


def test_load_audio_fast_path_skips_torchaudio(monkeypatch) -> None:
    def fail_load(*args, **kwargs):
        raise AssertionError("torchaudio.load should not be called on the fast path")

    monkeypatch.setattr(audio.torchaudio, "load", fail_load)

    samples = load_audio(sine_wav_bytes())

    assert samples.shape == (1600,)


def test_load_audio_fast_path_resamples(monkeypatch) -> None:
    def fail_load(*args, **kwargs):
        raise AssertionError("torchaudio.load should not be called on the fast path")

    monkeypatch.setattr(audio.torchaudio, "load", fail_load)

    samples = load_audio(sine_wav_bytes(sample_rate=48000))

    assert samples.shape == (1600,)


@pytest.mark.parametrize("encoding", [MULAW, ALAW])
def test_load_audio_fast_path_decodes_g711_wav(monkeypatch, encoding: str) -> None:
    """A mu-law or A-law WAV needed torchaudio, so it failed wherever torchaudio could not decode."""
    wav = wrap_g711_as_wav(bytes(range(256)), encoding)
    reference, _ = sf.read(io.BytesIO(wav), dtype="float32")

    def fail_load(source):
        raise RuntimeError(f"Failed to create AudioDecoder for {source}")

    monkeypatch.setattr(audio, "check_torchcodec_ready", lambda: True)
    monkeypatch.setattr(audio.torchaudio, "load", fail_load)

    samples = load_audio(wav, target_sample_rate=8000)

    np.testing.assert_array_equal(samples, reference)


def test_load_audio_trims_before_resampling() -> None:
    import librosa
    import torch
    import torchaudio

    sample_rate = 16000
    tone = np.sin(2 * np.pi * 440 * np.arange(sample_rate // 2) / sample_rate)
    values = np.pad(tone, (sample_rate, sample_rate))
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes((values * 32767).astype("<i2").tobytes())
    wav = buffer.getvalue()
    raw, sample_rate = torchaudio.load(io.BytesIO(wav))
    expected, _ = librosa.effects.trim(raw.numpy(), top_db=30)
    resample_kwargs = {
        "lowpass_filter_width": 64,
        "rolloff": 0.95,
        "resampling_method": "sinc_interp_kaiser",
    }
    expected = torchaudio.functional.resample(
        torch.from_numpy(expected), sample_rate, 48000, **resample_kwargs
    )

    samples = load_audio(
        wav,
        target_sample_rate=48000,
        trim_top_db=30,
        resample_kwargs=resample_kwargs,
    )

    assert samples.shape == expected.squeeze(0).shape
    np.testing.assert_allclose(samples, expected.squeeze(0).numpy())


def test_load_audio_falls_back_for_24bit_pcm() -> None:
    samples = load_audio(sine_wav_bytes(sampwidth=3))

    assert samples.shape == (1600,)
    assert samples.dtype == np.float32


def test_load_audio_falls_back_for_non_wav_bytes() -> None:
    assert audio.try_fast_wav_decode(b"\xffnot a wav" * 10, 16000) is None
    assert not audio.is_riff_wav(b"ID3\x04" + b"\x00" * 20)


DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def test_load_audio_decodes_the_8khz_telephony_fixtures() -> None:
    original = load_audio((DATA_DIR / "query_to_draw.wav").read_bytes())
    raw = (DATA_DIR / "query_to_draw_8k.ulaw").read_bytes()
    from_raw = load_audio(wrap_g711_as_wav(raw, MULAW))
    from_wav = load_audio((DATA_DIR / "query_to_draw_8k_ulaw.wav").read_bytes())

    assert from_raw.shape == from_wav.shape == original.shape
    np.testing.assert_array_equal(from_raw, from_wav)
    correlation = np.corrcoef(from_raw, original)[0, 1]
    assert correlation > 0.98


def test_models_decode_audio_files_through_the_shared_loader() -> None:
    """torchaudio.load needs FFmpeg for TorchCodec; load_with_torchaudio falls back to soundfile."""
    package = Path(audio.__file__).resolve().parents[1]
    direct_loads = []
    for path in sorted(package.rglob("*.py")):
        if path == Path(audio.__file__).resolve():
            continue
        else:
            pass
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "load"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torchaudio"
            ):
                direct_loads.append(f"{path.relative_to(package.parent)}:{node.lineno}")
            else:
                pass
    assert direct_loads == []
