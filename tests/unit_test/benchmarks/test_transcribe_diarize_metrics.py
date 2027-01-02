# SPDX-License-Identifier: Apache-2.0
"""Transcription and diarization benchmark: presets, CER and DER, reports."""

from __future__ import annotations

import pytest

from benchmarks.metrics.transcribe_diarize_metrics import (
    DiarizationRow,
    _levenshtein_distance,
    clean_no_speaker,
    compute_diarization_metrics,
    split_clean_by_speaker,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[S01]我笑了", "我笑了"),
        ("[S01]她喜欢音乐", "她喜欢音乐"),
        ("[S01]I love music", "ilovemusic"),
        ("[S01][笑声]你好", "你好"),
        ("[S01]<silence>Hello [music]", "hello"),
    ],
)
def test_clean_no_speaker_only_strips_marked_events(text: str, expected: str) -> None:
    assert clean_no_speaker(text) == expected


def test_split_clean_by_speaker_preserves_spoken_event_words() -> None:
    assert split_clean_by_speaker(
        "[S01]我笑了[S02]I love music", implicit_single_speaker=False
    ) == {
        "[S1]": "我笑了",
        "[S2]": "ilovemusic",
    }


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    [
        ("", "", 0),
        ("abc", "", 3),
        ("", "abc", 3),
        ("kitten", "sitting", 3),
        ("你好世界", "你号世", 2),
        ("[S1]abc", "abc[S2]", 7),
    ],
)
def test_levenshtein_distance_matches_expected(
    reference: str,
    prediction: str,
    expected: int,
) -> None:
    assert _levenshtein_distance(reference, prediction) == expected


def test_compute_diarization_metrics_includes_timestamp_der_for_exact_match() -> None:
    result = compute_diarization_metrics(
        [
            DiarizationRow(
                sample_id="sample-1",
                audio_path="/tmp/sample-1.wav",
                reference_text="[0.00][S01]hello[1.00][1.00][S02]world[2.00]",
                prediction_text="[0.00][S01]hello[1.00][1.00][S02]world[2.00]",
            )
        ]
    )

    assert result.metrics["speaker_timestamp_der"] == pytest.approx(0.0)
    assert result.metrics["speaker_timestamp_der_valid_samples"] == 1
    assert result.metrics["speaker_timestamp_der_skipped"] == 0
    assert result.samples[0].speaker_timestamp_der_valid is True
    assert result.samples[0].speaker_timestamp_der == pytest.approx(0.0)


def test_timestamp_der_ignores_repeated_turn_when_matching_speakers() -> None:
    """Repeating a prediction used to change the speaker assignment and inflate DER."""
    result = compute_diarization_metrics(
        [
            DiarizationRow(
                sample_id="repeated-turn",
                audio_path="repeated.wav",
                reference_text="[0][S1]ab[5][5][S2]c[8]",
                prediction_text="[0][S7]a[3][0][S07]a[3][3][S8]b[5][5][S7]c[8]",
            )
        ]
    )

    sample = result.samples[0]
    assert sample.speaker_timestamp_pred_segments == 4
    assert sample.speaker_timestamp_der_confusion == pytest.approx(3.0)
    assert result.metrics["speaker_timestamp_der"] == pytest.approx(3 / 8)


def test_timestamp_der_counts_overlapping_reference_turns_once_per_speaker() -> None:
    """Overlapping turns used to favor the speaker with less active time."""
    result = compute_diarization_metrics(
        [
            DiarizationRow(
                sample_id="overlapping-turns",
                audio_path="overlapping.wav",
                reference_text="[0][S1]a[4][2][S1]b[6][5][S2]c[12]",
                prediction_text="[0][S7]abc[13]",
            )
        ]
    )

    sample = result.samples[0]
    assert sample.speaker_timestamp_ref_segments == 3
    assert sample.speaker_timestamp_der_total_seconds == pytest.approx(13.0)
    assert sample.speaker_timestamp_der_missed_detection == pytest.approx(1.0)
    assert sample.speaker_timestamp_der_false_alarm == pytest.approx(1.0)
    assert sample.speaker_timestamp_der_confusion == pytest.approx(5.0)
    assert sample.speaker_timestamp_der == pytest.approx(7 / 13)


def test_compute_diarization_metrics_marks_missing_timestamp_prediction_invalid() -> (
    None
):
    result = compute_diarization_metrics(
        [
            DiarizationRow(
                sample_id="sample-1",
                audio_path="/tmp/sample-1.wav",
                reference_text="[0.00][S01]hello[1.00]",
                prediction_text="[S01]hello",
            )
        ]
    )

    assert result.metrics["speaker_timestamp_der"] is None
    assert result.metrics["speaker_timestamp_der_valid_samples"] == 0
    assert result.metrics["speaker_timestamp_der_skipped_no_pred_segments"] == 1
    assert result.samples[0].speaker_timestamp_der_valid is False
    assert (
        result.samples[0].speaker_timestamp_der_invalid_reason
        == "no_pred_timestamped_speaker_segments"
    )


def test_compute_diarization_metrics_partitions_cer_above_50_percent() -> None:
    result = compute_diarization_metrics(
        [
            DiarizationRow(
                sample_id="ok",
                audio_path="/tmp/ok.wav",
                reference_text="[S01]hello",
                prediction_text="[S01]hello",
            ),
            DiarizationRow(
                sample_id="bad",
                audio_path="/tmp/bad.wav",
                reference_text="[S01]abc",
                prediction_text="[S01]" + "d" * 100,
            ),
        ]
    )

    assert result.metrics["cer_no_spk"] is not None
    assert result.metrics["cer_no_spk_below_50_corpus"] == pytest.approx(0.0)
    assert result.metrics["n_above_50_pct_cer"] == 1
    assert result.metrics_percent["cer_no_spk_below_50_corpus"] == pytest.approx(0.0)
    assert result.metrics_percent["n_above_50_pct_cer"] == 1


def test_extract_prediction_text_prefers_top_level_text_for_timestamps() -> None:
    from benchmarks.tasks.transcribe_diarize import extract_prediction_text

    payload = {
        "text": "[0.00][S01]hello[1.00][1.00][S02]world[2.00]",
        "segments": [
            {"text": "[S01]hello"},
            {"text": "[S02]world"},
        ],
    }

    assert extract_prediction_text(payload) == payload["text"]


def test_merge_concat_references_shifts_and_remaps() -> None:
    from benchmarks.tasks.transcribe_diarize import merge_concat_references

    clip_a = "[0.00][S01]hello[2.00][3.00][S02]there[4.50]"
    clip_b = "[1.00][S01]again[2.00]"

    merged = merge_concat_references([clip_a, clip_b], [0.0, 10.0], [None, None])

    assert merged == (
        "[0.00][S01]hello[2.00]" "[3.00][S02]there[4.50]" "[11.00][S03]again[12.00]"
    )


def test_merge_concat_references_drops_segments_past_truncation() -> None:
    from benchmarks.tasks.transcribe_diarize import merge_concat_references

    clip_a = "[0.00][S01]kept[2.00][5.00][S01]dropped[9.00]"
    clip_b = "[0.50][S01]tail[1.50]"

    merged = merge_concat_references([clip_a, clip_b], [0.0, 4.0], [4.0, None])

    assert merged == "[0.00][S01]kept[2.00][4.50][S02]tail[5.50]"


def test_merge_concat_references_rejects_reference_without_segments() -> None:
    from benchmarks.tasks.transcribe_diarize import merge_concat_references

    with pytest.raises(ValueError, match="no parseable timestamped segments"):
        merge_concat_references(["no markup here"], [0.0], [None])


def test_concat_filler_cut_aligns_to_reference_boundary(tmp_path) -> None:
    import numpy as np
    import soundfile as sf

    from benchmarks.tasks.transcribe_diarize import (
        Movies800Sample,
        build_long_audio_concat_sample,
    )

    rate = 100
    sf.write(tmp_path / "filler.wav", np.full(1000, 0.5, dtype=np.float32), rate)
    sf.write(tmp_path / "tail.wav", np.full(200, 0.5, dtype=np.float32), rate)
    clips = [
        Movies800Sample(
            sample_id="filler",
            audio_path=str(tmp_path / "filler.wav"),
            expected_text="[0.00][S01]hello[4.00][5.00][S01]world[9.50]",
        ),
        Movies800Sample(
            sample_id="tail",
            audio_path=str(tmp_path / "tail.wav"),
            expected_text="[0.00][S01]tail[2.00]",
        ),
    ]

    sample = build_long_audio_concat_sample(
        clips, target_duration_s=10.0, gap_s=1.0, sample_id="t"
    )

    waveform, out_rate = sf.read(sample.audio_path)
    assert out_rate == rate
    assert len(waveform) == 1000
    assert np.allclose(waveform[:400], 0.5, atol=1e-3)
    assert np.allclose(waveform[400:800], 0.0, atol=1e-4)
    assert np.allclose(waveform[800:], 0.5, atol=1e-3)
    assert "world" not in sample.expected_text
    assert "hello" in sample.expected_text
    assert "[8.00][S02]tail[10.00]" in sample.expected_text
