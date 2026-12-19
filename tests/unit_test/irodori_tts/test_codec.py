# SPDX-License-Identifier: Apache-2.0
"""Codec compatibility, reference frame budgets and v4.1 tail trimming."""

import base64
import io
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile
import torch

from sglang_omni.models.irodori_tts import codec, stages
from sglang_omni.models.irodori_tts.checkpoint import HOP_LENGTH_SAMPLES, SAMPLE_RATE_HZ
from sglang_omni.models.irodori_tts.config import GenerationFactoryArgs
from sglang_omni.serve.openai_errors import generation_error_status_code


@pytest.fixture
def speech_codec(codec_directory: Path) -> codec.SpeechCodec:
    return codec.SpeechCodec(codec_directory, torch.device("cpu"), 4)


def test_codec_must_match_checkpoint(
    codec_directory: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="latent dimensions do not match"):
        codec.SpeechCodec(codec_directory, torch.device("cpu"), 8)
    for field, value in (("sample_rate", 24000), ("hop_length", 960)):
        with monkeypatch.context() as scoped:
            scoped.setattr(codec.DACVAE, field, value)
            with pytest.raises(ValueError, match="48 kHz.*1920-sample hop"):
                codec.SpeechCodec(codec_directory, torch.device("cpu"), 4)


def test_full_clips_before_truncation(speech_codec: codec.SpeechCodec) -> None:
    """Only the combined latents may be cropped, including for resampled clips."""
    stereo = torch.stack((torch.zeros(1920), torch.ones(1920)))
    second = torch.full((1, 3840), -0.5)
    encoder = speech_codec.model.encoder
    with patch.object(encoder, "forward", wraps=encoder.forward) as encode:
        latent = speech_codec.encode([(stereo, 48000), (second, 24000)], 0.12)
    assert [call.args[0].shape for call in encode.call_args_list] == [
        (1, 1, 1920),
        (1, 1, 7680),
    ]
    assert latent.shape == (1, 3, 4)
    torch.testing.assert_close(latent[0, 0], torch.full((4,), 0.25))
    full = speech_codec.encode([(second, 24000)], 1.0)
    assert full.shape == (1, 4, 4)
    torch.testing.assert_close(latent[:, 1:], full[:, :2])
    assert (latent[:, 1:] < 0).all()


def test_exact_budget_stops_before_next_clip(speech_codec: codec.SpeechCodec) -> None:
    """Rounding 0.28 seconds up to eight frames used to consume an invalid next clip."""
    silent = torch.zeros(1, 7 * HOP_LENGTH_SAMPLES)
    too_short = torch.zeros(1, 960)
    latent = speech_codec.encode([(silent, 48000), (too_short, 48000)], 0.28)
    torch.testing.assert_close(latent, torch.zeros(1, 7, 4))
    with pytest.raises(ValueError, match="too short for codec padding"):
        speech_codec.encode([(too_short, 48000)], 1.0)
    padded = speech_codec.encode([(torch.ones(1, 961), 48000)], 1.0)
    torch.testing.assert_close(padded, torch.full((1, 1, 4), 0.5))


def test_non_finite_normalization_is_a_request_error(
    speech_codec: codec.SpeechCodec, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_normalization(signal: codec.AudioSignal, target_db: float) -> None:
        signal.audio_data.fill_(torch.nan)

    monkeypatch.setattr(codec.AudioSignal, "normalize", fail_normalization)
    with pytest.raises(ValueError, match="normalization produced non-finite") as error:
        speech_codec.encode([(torch.ones(1, 1920), SAMPLE_RATE_HZ)], 1.0)
    assert generation_error_status_code(error.value) == 400


@pytest.mark.parametrize(
    "frames,speech_ranges,retained_frames",
    [
        (12, [(0, 7)], 7),
        (25, [(0, 25)], 25),
        (30, [(20, 30)], 30),
        (30, [(0, 5), (25, 30)], 5),
        (30, [(0, 5), (24, 30)], 30),
    ],
)
def test_first_flat_window(
    speech_codec: codec.SpeechCodec,
    frames: int,
    speech_ranges: list[tuple[int, int]],
    retained_frames: int,
) -> None:
    """A 20-frame pause cuts resumed speech, except when it starts at frame zero."""
    latent = torch.zeros(1, frames, 4)
    for start, end in speech_ranges:
        latent[:, start:end] = 1
    sample_count = frames * HOP_LENGTH_SAMPLES - 3
    untrimmed = speech_codec.decode(latent, sample_count, False)
    assert untrimmed.shape == (sample_count,)
    torch.testing.assert_close(
        speech_codec.decode(latent, sample_count, True),
        untrimmed[: retained_frames * HOP_LENGTH_SAMPLES],
    )


@pytest.mark.parametrize("dependency", ["DACVAE", "AudioSignal"])
@pytest.mark.usefixtures("codec_dependencies")
def test_missing_dependency_precedes_checkpoint_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dependency: str
) -> None:
    monkeypatch.setattr(codec, dependency, None)
    resolve = Mock(side_effect=AssertionError("unexpected checkpoint resolution"))
    monkeypatch.setattr(stages, "resolve_checkpoint", resolve)
    with pytest.raises(ImportError, match="codec dependencies"):
        codec.SpeechCodec(tmp_path, torch.device("cpu"), 4)
    with pytest.raises(ImportError, match="codec dependencies"):
        stages.preprocessing(str(tmp_path))
    with pytest.raises(ImportError, match="codec dependencies"):
        stages.generation(
            str(tmp_path),
            **GenerationFactoryArgs(device="cpu").model_dump(exclude_none=True),
        )
    resolve.assert_not_called()


def test_reference_duration_limit_precedes_resampling_and_encoding(
    speech_codec: codec.SpeechCodec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oversized single or cumulative clips fail before resampling or codec forward."""
    resample_spy = Mock(side_effect=AssertionError("unexpected resample"))
    encoder_spy = Mock(side_effect=AssertionError("unexpected encode"))
    with monkeypatch.context() as scoped:
        scoped.setattr(codec, "resample", resample_spy)
        scoped.setattr(speech_codec.model.encoder, "forward", encoder_spy)
        with pytest.raises(ValueError, match="exceeds the 1s limit") as error:
            speech_codec.encode(
                [(torch.zeros(1, 16000), 8000)],
                120.0,
                max_reference_seconds=1.0,
            )
    assert generation_error_status_code(error.value) == 400
    resample_spy.assert_not_called()
    encoder_spy.assert_not_called()

    # Exact boundary passes, while cumulative duration over the limit rejects the second clip.
    exact = torch.ones(1, 48000)
    assert (
        speech_codec.encode([(exact, 48000)], 1.0, max_reference_seconds=1.0)
        is not None
    )
    with pytest.raises(ValueError, match="exceeds the 1s limit") as cumulative_error:
        speech_codec.encode(
            [(torch.ones(1, 28800), 48000), (torch.ones(1, 28800), 48000)],
            120.0,
            max_reference_seconds=1.0,
        )
    assert generation_error_status_code(cumulative_error.value) == 400


def test_coprime_sample_rate_resamples_with_bounded_memory(
    speech_codec: codec.SpeechCodec,
) -> None:
    """Coprime sample rates such as 48001 Hz resample cleanly without a giant sinc kernel."""
    t = torch.linspace(0.0, 1.0, 48001, dtype=torch.float32)
    tone = torch.sin(2.0 * torch.pi * 440.0 * t).unsqueeze(0)
    resampled = codec.resample(tone, 48001, codec.SAMPLE_RATE_HZ)
    assert resampled.shape == (1, codec.SAMPLE_RATE_HZ)
    assert resampled.dtype == torch.float32
    assert torch.isfinite(resampled).all()
    encoded = speech_codec.encode([(tone, 48001)], 1.0, max_reference_seconds=1.5)
    assert encoded is not None
    assert encoded.shape[1] == codec.SAMPLE_RATE_HZ // codec.HOP_LENGTH_SAMPLES


def test_cumulative_limit_rejects_excess_clip_even_after_frame_budget_is_met(
    speech_codec: codec.SpeechCodec, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All reference clips must satisfy max_reference_seconds before any resampling or codec encoding runs."""
    resample_spy = Mock(side_effect=AssertionError("unexpected resample"))
    encoder_spy = Mock(side_effect=AssertionError("unexpected encode"))
    clip_fills_budget = torch.ones(1, 48000)
    excess_second_clip = torch.ones(1, 4800)
    with monkeypatch.context() as scoped:
        scoped.setattr(codec, "resample", resample_spy)
        scoped.setattr(speech_codec.model.encoder, "forward", encoder_spy)
        with pytest.raises(ValueError, match="exceeds the 1s limit") as error:
            speech_codec.encode(
                [(clip_fills_budget, 48000), (excess_second_clip, 48000)],
                1.0,
                max_reference_seconds=1.0,
            )
    assert generation_error_status_code(error.value) == 400
    resample_spy.assert_not_called()
    encoder_spy.assert_not_called()


def test_exact_cumulative_boundary_matches_between_files_and_wav_bytes(
    tmp_path: Path,
) -> None:
    """0.42s + 0.58s at 48 kHz must satisfy a 1.0s cap identically for local files and WAV bytes."""
    first_samples = np.ones(20160, dtype=np.float32) * 0.25
    second_samples = np.ones(27840, dtype=np.float32) * -0.25
    first_path = tmp_path / "first.wav"
    second_path = tmp_path / "second.wav"
    soundfile.write(first_path, first_samples, SAMPLE_RATE_HZ)
    soundfile.write(second_path, second_samples, SAMPLE_RATE_HZ)

    def wav_b64(samples: np.ndarray) -> str:
        buffer = io.BytesIO()
        soundfile.write(buffer, samples, SAMPLE_RATE_HZ, format="WAV")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    from_files = stages.reference_waveforms(
        {
            "references": [
                {"audio_path": str(first_path)},
                {"audio_path": str(second_path)},
            ]
        },
        max_reference_seconds=1.0,
    )
    from_bytes = stages.reference_waveforms(
        {
            "references": [
                {"data": wav_b64(first_samples)},
                {"data": wav_b64(second_samples)},
            ]
        },
        max_reference_seconds=1.0,
    )
    assert [w.shape[-1] for w, _ in from_files] == [20160, 27840]
    assert [w.shape[-1] for w, _ in from_bytes] == [20160, 27840]

    over_second = np.ones(27841, dtype=np.float32) * -0.25
    over_path = tmp_path / "over.wav"
    soundfile.write(over_path, over_second, SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="exceeds the 1s limit"):
        stages.reference_waveforms(
            {
                "references": [
                    {"audio_path": str(first_path)},
                    {"audio_path": str(over_path)},
                ]
            },
            max_reference_seconds=1.0,
        )
    with pytest.raises(ValueError, match="exceeds the 1s limit"):
        stages.reference_waveforms(
            {
                "references": [
                    {"data": wav_b64(first_samples)},
                    {"data": wav_b64(over_second)},
                ]
            },
            max_reference_seconds=1.0,
        )


def test_repeating_decimal_exact_boundary_matches_between_files_and_wav_bytes(
    tmp_path: Path,
) -> None:
    """44,000 + 4,000 samples at 48 kHz total exactly 1.0s without repeating-decimal rounding rejection."""
    first_samples = np.ones(44000, dtype=np.float32) * 0.25
    second_samples = np.ones(4000, dtype=np.float32) * -0.25
    first_path = tmp_path / "first_44k.wav"
    second_path = tmp_path / "second_4k.wav"
    soundfile.write(first_path, first_samples, SAMPLE_RATE_HZ)
    soundfile.write(second_path, second_samples, SAMPLE_RATE_HZ)

    def wav_b64(samples: np.ndarray) -> str:
        buffer = io.BytesIO()
        soundfile.write(buffer, samples, SAMPLE_RATE_HZ, format="WAV")
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    from_files = stages.reference_waveforms(
        {
            "references": [
                {"audio_path": str(first_path)},
                {"audio_path": str(second_path)},
            ]
        },
        max_reference_seconds=1.0,
    )
    from_bytes = stages.reference_waveforms(
        {
            "references": [
                {"data": wav_b64(first_samples)},
                {"data": wav_b64(second_samples)},
            ]
        },
        max_reference_seconds=1.0,
    )
    assert [w.shape[-1] for w, _ in from_files] == [44000, 4000]
    assert [w.shape[-1] for w, _ in from_bytes] == [44000, 4000]


def test_capped_codec_encode_fails_fast_on_lazy_iterator(
    speech_codec: codec.SpeechCodec,
) -> None:
    """An oversized first clip fails immediately without pulling subsequent clips from a lazy iterator."""
    pulled_second = False

    def lazy_clips():
        nonlocal pulled_second
        yield torch.ones(1, 50000), SAMPLE_RATE_HZ
        pulled_second = True
        yield torch.ones(1, 1920), SAMPLE_RATE_HZ

    with pytest.raises(ValueError, match="exceeds the 1s limit"):
        speech_codec.encode(lazy_clips(), 1.0, max_reference_seconds=1.0)
    assert not pulled_second
