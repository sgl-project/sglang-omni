# SPDX-License-Identifier: Apache-2.0
"""Tests for model-agnostic audio decoding."""

import asyncio
import base64
import io
import struct

import av
import numpy as np
import pytest
import soundfile as sf
import torch

from sglang_omni.preprocessing.audio import (
    NonFiniteAudioError,
    decode_audio_bytes,
    decode_audio_bytes_av,
    ensure_audio_list_async,
    parse_wav_bytes,
)
from sglang_omni.preprocessing.resource_connector import MultiModalResourceConnector
from sglang_omni.serve.openai_errors import generation_error_status_code

SAMPLE_RATE = 16_000
LOSSY_TOLERANCE = 1 / 32768


def encode_audio(
    audio: np.ndarray, container_format: str, subtype: str, sample_rate: int
) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format=container_format, subtype=subtype)
    return buffer.getvalue()


def libsndfile_mono(data: bytes) -> np.ndarray:
    """The reference loader's decode: libsndfile floats averaged over channels."""
    audio, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return audio.mean(axis=1)


def tone(channels: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    left = 0.5 * np.sin(2 * np.pi * 440 * time)
    right = 0.25 * np.cos(2 * np.pi * 660 * time)
    return left if channels == 1 else np.column_stack((left, right))


def test_ogg_vorbis_decodes_as_the_reference_loader() -> None:
    data = encode_audio(tone(2), "OGG", "VORBIS", SAMPLE_RATE)

    decoded, sample_rate = decode_audio_bytes(data)

    assert sample_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, libsndfile_mono(data))


@pytest.mark.parametrize(
    "subtype", ["PCM_U8", "PCM_16", "PCM_32", "FLOAT", "DOUBLE", "ULAW", "ALAW"]
)
def test_every_wav_the_parser_read_decodes_unchanged(subtype: str) -> None:
    data = encode_audio(tone(2), "WAV", subtype, SAMPLE_RATE)

    decoded, sample_rate = decode_audio_bytes(data)
    parsed, parsed_rate = parse_wav_bytes(data)

    assert sample_rate == parsed_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, parsed)


def test_float_wav_samples_off_a_four_byte_boundary_parse_aligned() -> None:
    """A 32-bit float WAV with an 18-byte fmt chunk starts its samples 2 bytes off a 4-byte boundary, and the parsed samples are still an aligned float32 array."""
    samples = tone(1)
    fmt = struct.pack("<HHIIHHH", 3, 1, SAMPLE_RATE, 4 * SAMPLE_RATE, 4, 32, 0)
    payload = samples.astype("<f4").tobytes()
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    body += b"data" + struct.pack("<I", len(payload)) + payload
    data = b"RIFF" + struct.pack("<I", len(body)) + body

    parsed, sample_rate = parse_wav_bytes(data)

    assert sample_rate == SAMPLE_RATE
    assert parsed.flags.aligned
    np.testing.assert_array_equal(parsed, samples)


@pytest.mark.parametrize("sample_rate", [0, 2**31])
def test_a_g711_wav_with_an_unreadable_sample_rate_raises_value_error(
    sample_rate: int,
) -> None:
    """Every caller of the parser falls back on ValueError, so a malformed header must not escape as another error."""
    data = encode_audio(tone(1), "WAV", "ULAW", SAMPLE_RATE)
    rate_at = data.index(b"fmt ") + 12
    malformed = data[:rate_at] + struct.pack("<I", sample_rate) + data[rate_at + 4 :]

    with pytest.raises(ValueError, match="Unreadable G.711 WAV"):
        parse_wav_bytes(malformed)


def test_wav_whose_header_states_no_data_decodes_to_its_end() -> None:
    data = encode_audio(tone(1), "WAV", "PCM_16", SAMPLE_RATE)
    data_at = data.index(b"data")
    unsized = data[: data_at + 4] + bytes(4) + data[data_at + 8 :]

    decoded, sample_rate = decode_audio_bytes(unsized)

    assert sample_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, libsndfile_mono(data))


def test_flac_whose_header_states_no_length_decodes_to_its_end() -> None:
    data = encode_audio(tone(2), "FLAC", "PCM_16", SAMPLE_RATE)
    streaminfo = int.from_bytes(data[18:26], "big")
    unsized = data[:18] + (streaminfo & ~((1 << 36) - 1)).to_bytes(8, "big") + data[26:]

    decoded, sample_rate = decode_audio_bytes(unsized)

    assert sample_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, libsndfile_mono(data))


def test_wav_without_samples_is_an_error() -> None:
    data = encode_audio(np.zeros(0, dtype=np.float32), "WAV", "PCM_16", SAMPLE_RATE)

    with pytest.raises(ValueError, match="No audio frames decoded"):
        decode_audio_bytes(data)


def test_containers_libsndfile_rejects_decode_through_pyav() -> None:
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="adts") as container:
        stream = container.add_stream("aac", rate=SAMPLE_RATE, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            tone(1)[None, :], format="fltp", layout="mono"
        )
        frame.sample_rate = SAMPLE_RATE
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    data = buffer.getvalue()

    with pytest.raises(sf.LibsndfileError):
        sf.read(io.BytesIO(data))
    decoded, sample_rate = decode_audio_bytes(data)
    pyav_decoded, _ = decode_audio_bytes_av(data)

    assert sample_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, pyav_decoded)


@pytest.mark.parametrize("subtype", ["PCM_U8", "PCM_16", "FLOAT"])
def test_pyav_packed_decode_equals_libsndfile(subtype: str) -> None:
    data = encode_audio(tone(2), "WAV", subtype, SAMPLE_RATE)

    decoded, sample_rate = decode_audio_bytes_av(data)

    assert sample_rate == SAMPLE_RATE
    np.testing.assert_array_equal(decoded, libsndfile_mono(data))


def test_pyav_planar_decode_matches_libsndfile() -> None:
    data = encode_audio(tone(2, 48_000), "OGG", "OPUS", 48_000)

    decoded, sample_rate = decode_audio_bytes_av(data)

    reference = libsndfile_mono(data)
    assert sample_rate == 48_000
    assert decoded.shape == reference.shape
    np.testing.assert_allclose(decoded, reference, rtol=0, atol=LOSSY_TOLERANCE)


def test_pyav_float_audio_above_full_scale_keeps_its_amplitude() -> None:
    source = np.where(np.arange(8_000) % 2, -1.5, 1.5).astype(np.float32)
    data = encode_audio(source, "WAV", "FLOAT", 8_000)

    decoded, sample_rate = decode_audio_bytes_av(data)

    assert sample_rate == 8_000
    np.testing.assert_array_equal(decoded, source)


def encode_ieee_float_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Build a mono or stereo IEEE float WAV preserving NaN and Inf bit patterns."""
    subtype = "DOUBLE" if samples.dtype == np.float64 else "FLOAT"
    return encode_audio(samples, "WAV", subtype, sample_rate)


def nonfinite_samples(nonfinite_case: str) -> np.ndarray:
    samples = np.zeros(1600, dtype=np.float32)
    if nonfinite_case == "single-nan":
        samples[0] = np.nan
        return samples
    elif nonfinite_case == "all-nan":
        return np.full(1600, np.nan, dtype=np.float32)
    elif nonfinite_case == "pos-inf":
        samples[10] = np.inf
        return samples
    elif nonfinite_case == "neg-inf":
        samples[10] = -np.inf
        return samples
    elif nonfinite_case == "float64-overflow":
        overflow = np.zeros(1600, dtype=np.float64)
        overflow[0] = 1e300
        return overflow
    else:
        raise ValueError(f"Unknown sample case: {nonfinite_case}")


@pytest.mark.parametrize(
    "nonfinite_case",
    ["single-nan", "all-nan", "pos-inf", "neg-inf", "float64-overflow"],
)
@pytest.mark.parametrize(
    "decoder", [decode_audio_bytes, decode_audio_bytes_av, parse_wav_bytes]
)
def test_decoders_reject_nonfinite_audio(nonfinite_case: str, decoder) -> None:
    """Float WAV clips with NaN or Inf decoded silently and reached inference."""
    wav_bytes = encode_ieee_float_wav(nonfinite_samples(nonfinite_case))

    with pytest.raises(NonFiniteAudioError, match="non-finite"):
        decoder(wav_bytes)


@pytest.mark.parametrize(
    "nonfinite_case", ["single-nan", "all-nan", "pos-inf", "neg-inf"]
)
def test_nonfinite_data_uri_rejected_as_bad_request(nonfinite_case: str) -> None:
    """A data-URI float WAV with NaN poisoned the prefix cache instead of returning HTTP 400."""
    wav_bytes = encode_ieee_float_wav(nonfinite_samples(nonfinite_case))
    encoded = base64.b64encode(wav_bytes).decode("ascii")
    data_uri = f"data:audio/wav;base64,{encoded}"

    with pytest.raises(NonFiniteAudioError) as raised:
        asyncio.run(
            ensure_audio_list_async(
                [data_uri],
                target_sr=SAMPLE_RATE,
                resource_connector=MultiModalResourceConnector(),
            )
        )

    assert generation_error_status_code(raised.value) == 400
    assert generation_error_status_code(RuntimeError(str(raised.value))) == 400


def test_ensure_audio_list_async_rejects_nonfinite_ndarray() -> None:
    """Pre-decoded numpy waveforms with NaN bypassed decode-time validation."""
    with pytest.raises(NonFiniteAudioError) as raised:
        asyncio.run(
            ensure_audio_list_async(
                [nonfinite_samples("single-nan")],
                target_sr=SAMPLE_RATE,
                resource_connector=MultiModalResourceConnector(),
            )
        )

    assert generation_error_status_code(raised.value) == 400


def test_ensure_audio_list_async_rejects_nonfinite_tensor() -> None:
    """Pre-decoded torch tensors with NaN bypassed decode-time validation."""
    waveform = torch.zeros(1600, dtype=torch.float32)
    waveform[0] = float("nan")

    with pytest.raises(NonFiniteAudioError) as raised:
        asyncio.run(
            ensure_audio_list_async(
                [waveform],
                target_sr=SAMPLE_RATE,
                resource_connector=MultiModalResourceConnector(),
            )
        )

    assert generation_error_status_code(raised.value) == 400


@pytest.mark.parametrize(
    "decoder", [decode_audio_bytes, decode_audio_bytes_av, parse_wav_bytes]
)
def test_decoders_reject_stereo_wav_with_nan_in_one_channel(decoder) -> None:
    """A NaN in one stereo channel must still be rejected after mono averaging."""
    samples = np.zeros((1600, 2), dtype=np.float32)
    samples[5, 1] = np.nan
    wav_bytes = encode_ieee_float_wav(samples)

    with pytest.raises(NonFiniteAudioError, match="non-finite"):
        decoder(wav_bytes)


def test_all_zero_silence_data_uri_decodes_cleanly() -> None:
    """Genuine all-zero silence must remain accepted."""
    silence = np.zeros(1600, dtype=np.float32)
    wav_bytes = encode_ieee_float_wav(silence)
    encoded = base64.b64encode(wav_bytes).decode("ascii")
    data_uri = f"data:audio/wav;base64,{encoded}"

    audios = asyncio.run(
        ensure_audio_list_async(
            [data_uri],
            target_sr=SAMPLE_RATE,
            resource_connector=MultiModalResourceConnector(),
        )
    )

    assert len(audios) == 1
    np.testing.assert_array_equal(audios[0], silence)
