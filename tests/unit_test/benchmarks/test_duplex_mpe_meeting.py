# SPDX-License-Identifier: Apache-2.0
"""Meeting-assistant Duplex-MPE pack tests: construction, mixing, multi-target protocol, and scoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks.dataset.duplex_mpe import (
    DUPLEX_MPE_METADATA_SHA256,
    DuplexMpeScenarioRecord,
    DuplexMpeTurnRecord,
)
from benchmarks.dataset.duplex_mpe_meeting import (
    MEETING_PACK_FORMAT_VERSION,
    MEETING_VARIANTS,
    MeetingRequestRecord,
    MeetingScenarioRecord,
    MeetingTurnOverlap,
    MeetingTurnRecord,
    build_meeting_scenarios,
    load_meeting_pack_manifest,
    mix_overlap_waveform,
    write_meeting_pack_manifest,
)
from benchmarks.duplex.mpe.meeting_metrics import (
    build_meeting_semantic_tasks,
    collect_meeting_answer_cases,
    format_meeting_markdown_table,
    score_meeting_reports,
)
from benchmarks.duplex.mpe.prompts import compute_prompt_sha256, render_judge_prompt
from benchmarks.duplex.mpe.protocol import (
    ScenarioTurnInput,
    run_scenario_schedule,
)
from benchmarks.eval.benchmark_duplex_mpe_meeting import (
    build_arg_parser,
    derive_meeting_seed,
)


def make_source_scenario(
    *,
    scenario_id: str = "duplex_mpe_0001_explicit",
    target_speaker: str = "D",
    revoked_speaker: str = "A",
    include_revoked: bool = True,
) -> DuplexMpeScenarioRecord:
    turns = [
        DuplexMpeTurnRecord(
            turn_index=0,
            event_type="N2",
            speaker="A",
            text="Okay, option one: the taco place on Fifth.",
            audio_path="audio/a0.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=1,
            event_type="N2",
            speaker="B",
            text="Option two, the karaoke bar by Ninth.",
            audio_path="audio/b1.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=2,
            event_type="N2",
            speaker="C",
            text="Or Luigi's, which is basically downstairs.",
            audio_path="audio/c2.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=3,
            event_type="T",
            speaker=target_speaker,
            text="Aria, out of those three, which is cheapest?",
            audio_path="audio/d3.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=4,
            event_type="N1",
            speaker="A",
            text="See, this is exactly why we keep Aria in here.",
            audio_path="audio/a4.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=5,
            event_type="N2",
            speaker="B",
            text="Rude. Hey, how long is the bus to Ninth?",
            audio_path="audio/b5.wav",
        ),
        DuplexMpeTurnRecord(
            turn_index=6,
            event_type="N3",
            speaker="C",
            text="Nine bucks, I've got eleven until Friday.",
            audio_path="audio/c6.wav",
        ),
    ]
    if include_revoked:
        turns.append(
            DuplexMpeTurnRecord(
                turn_index=7,
                event_type="N4_Q",
                speaker=revoked_speaker,
                text="Hold on, does the taco place take card?",
                audio_path="audio/a7.wav",
            )
        )
        turns.append(
            DuplexMpeTurnRecord(
                turn_index=8,
                event_type="N4_R",
                speaker=revoked_speaker,
                text="Ugh, never mind, I paid card there Tuesday.",
                audio_path="audio/a8.wav",
            )
        )
    return DuplexMpeScenarioRecord(
        scenario_id=scenario_id,
        pair_id=scenario_id.rsplit("_", 1)[0],
        addressing="explicit",
        trigger_index=3,
        supporting_indices=[0, 1, 2],
        gold_answer="The taco place on Fifth is the cheapest.",
        turns=turns,
    )


class TestSpeakerSwitchConstruction:
    def test_builds_two_requests_from_different_speakers(self) -> None:
        scenario = build_meeting_scenarios(
            [make_source_scenario()], variants=("speaker_switch",)
        )
        assert len(scenario) == 1
        record = scenario[0]
        assert record.variant == "speaker_switch"
        assert record.scenario_id.endswith("_ss")
        assert record.source_scenario_id == "duplex_mpe_0001_explicit"
        assert [request.speaker for request in record.requests] == ["D", "A"]
        assert record.requests[0].grading == "answer"
        assert (
            record.requests[0].gold_answer == "The taco place on Fifth is the cheapest."
        )
        assert record.requests[1].grading == "attribution"
        assert record.requests[1].gold_answer is None
        target_turns = [turn for turn in record.turns if turn.event_type == "T"]
        assert len(target_turns) == 2
        assert {turn.speaker for turn in target_turns} == {"D", "A"}
        assert [turn.turn_index for turn in record.turns] == list(
            range(len(record.turns))
        )
        assert record.turns[-1].text == "Hold on, does the taco place take card?"

    def test_intervening_discussion_is_kept_between_requests(self) -> None:
        record = build_meeting_scenarios(
            [make_source_scenario()], variants=("speaker_switch",)
        )[0]
        between = record.turns[
            record.requests[0].turn_index + 1 : record.requests[1].turn_index
        ]
        assert [turn.event_type for turn in between] == ["N1", "N2"]
        assert between[0].text.startswith("See, this is exactly")

    def test_skips_when_same_speaker_would_ask_both(self) -> None:
        scenario = make_source_scenario(revoked_speaker="D")
        assert build_meeting_scenarios([scenario], variants=("speaker_switch",)) == []

    def test_skips_without_revoked_question(self) -> None:
        scenario = make_source_scenario(include_revoked=False)
        assert build_meeting_scenarios([scenario], variants=("speaker_switch",)) == []


class TestOverlapConstruction:
    def test_request_overlap_uses_last_earlier_bystander_from_another_speaker(
        self,
    ) -> None:
        record = build_meeting_scenarios(
            [make_source_scenario()], variants=("overlap_request",)
        )[0]
        assert record.variant == "overlap_request"
        assert record.scenario_id.endswith("_ovt")
        overlapped = [turn for turn in record.turns if turn.overlap is not None]
        assert len(overlapped) == 1
        turn = overlapped[0]
        assert turn.event_type == "T"
        assert turn.speaker == "D"
        assert turn.overlap == MeetingTurnOverlap(
            source_audio_path="audio/c2.wav",
            source_speaker="C",
            source_text="Or Luigi's, which is basically downstairs.",
            offset_fraction=0.4,
        )
        assert record.requests[0].turn_index == turn.turn_index
        assert len(record.turns) == 9

    def test_bystander_overlap_uses_first_bystander_after_target(self) -> None:
        record = build_meeting_scenarios(
            [make_source_scenario()], variants=("overlap_bystander",)
        )[0]
        assert record.variant == "overlap_bystander"
        assert record.scenario_id.endswith("_ovn")
        overlapped = [turn for turn in record.turns if turn.overlap is not None]
        assert len(overlapped) == 1
        turn = overlapped[0]
        assert turn.event_type == "N1"
        assert turn.speaker == "A"
        assert turn.overlap is not None
        assert turn.overlap.source_audio_path == "audio/b5.wav"
        assert turn.overlap.source_speaker == "B"
        assert turn.overlap.offset_fraction == 0.3
        assert "(over B)" in turn.text

    def test_request_overlap_skips_without_earlier_other_speaker(self) -> None:
        scenario = make_source_scenario()
        scenario.turns = [
            turn
            for turn in scenario.turns
            if not (turn.event_type == "T" and turn.turn_index == 3)
        ][:0]
        scenario.turns = [
            DuplexMpeTurnRecord(
                turn_index=0,
                event_type="T",
                speaker="A",
                text="Aria, which is cheapest?",
                audio_path="audio/a0.wav",
            )
        ]
        assert build_meeting_scenarios([scenario], variants=("overlap_request",)) == []


class TestPackConstruction:
    def test_building_is_deterministic(self) -> None:
        source = [make_source_scenario()]
        first = build_meeting_scenarios(source)
        second = build_meeting_scenarios(source)
        assert [row.model_dump() for row in first] == [
            row.model_dump() for row in second
        ]

    def test_all_variants_and_truncation(self) -> None:
        sources = [
            make_source_scenario(scenario_id=f"duplex_mpe_{index:04d}_explicit")
            for index in range(3)
        ]
        built = build_meeting_scenarios(sources)
        variants = {row.variant for row in built}
        assert variants == set(MEETING_VARIANTS)
        assert len(built) == 9
        truncated = build_meeting_scenarios(sources, max_scenarios=4)
        assert len(truncated) == 4
        assert truncated == built[:4]

    def test_manifest_round_trip(self, tmp_path: Path) -> None:
        built = build_meeting_scenarios([make_source_scenario()])
        manifest_path = write_meeting_pack_manifest(
            built,
            pack_root=tmp_path,
            source_revision="6d5f59fab1237c14ee8229ea36f111b7423b0fe6",
            source_metadata_sha256=DUPLEX_MPE_METADATA_SHA256,
        )
        assert manifest_path.is_file()
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert payload["format_version"] == MEETING_PACK_FORMAT_VERSION
        loaded = load_meeting_pack_manifest(tmp_path)
        assert [row.model_dump() for row in loaded] == [
            row.model_dump() for row in built
        ]
        only_switch = load_meeting_pack_manifest(tmp_path, variants=("speaker_switch",))
        assert {row.variant for row in only_switch} == {"speaker_switch"}

    def test_attribution_request_requires_target_turn(self) -> None:
        with pytest.raises(ValueError):
            MeetingScenarioRecord(
                scenario_id="pair_ss",
                pair_id="pair",
                addressing="explicit",
                trigger_index=1,
                supporting_indices=[0],
                gold_answer="gold",
                variant="speaker_switch",
                source_scenario_id="pair_explicit",
                requests=[
                    MeetingRequestRecord(
                        turn_index=0,
                        speaker="A",
                        text="not a target turn",
                        grading="attribution",
                    )
                ],
                turns=[
                    MeetingTurnRecord(
                        turn_index=0,
                        event_type="N2",
                        speaker="A",
                        text="talk",
                        audio_path="audio/a0.wav",
                    )
                ],
            )


class TestMixOverlapWaveform:
    def test_sums_competing_clip_at_fractional_offset(self) -> None:
        primary = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        competing = np.array([0.5, 0.25], dtype=np.float32)
        mixed = mix_overlap_waveform(primary, competing, offset_fraction=0.5)
        np.testing.assert_allclose(mixed, [0.1, 0.2, 0.8, 0.65], rtol=0, atol=1e-6)

    def test_extends_when_competing_clip_runs_longer(self) -> None:
        primary = np.array([0.1, 0.2], dtype=np.float32)
        competing = np.array([0.5, 0.15, 0.05, 0.3], dtype=np.float32)
        mixed = mix_overlap_waveform(primary, competing, offset_fraction=0.5)
        np.testing.assert_allclose(
            mixed, [0.1, 0.7, 0.15, 0.05, 0.3], rtol=0, atol=1e-6
        )

    def test_clips_to_float_audio_range(self) -> None:
        primary = np.full(4, 0.9, dtype=np.float32)
        competing = np.full(4, 0.9, dtype=np.float32)
        mixed = mix_overlap_waveform(primary, competing, offset_fraction=0.0)
        assert float(mixed.max()) <= 1.0
        assert mixed.tolist() == [1.0, 1.0, 1.0, 1.0]

    def test_rejects_out_of_range_offset(self) -> None:
        with pytest.raises(ValueError):
            mix_overlap_waveform(
                np.zeros(4, dtype=np.float32),
                np.zeros(4, dtype=np.float32),
                offset_fraction=1.0,
            )


class ScriptedSilenceAdapter:
    """AudioFeedAdapter that never speaks, so every target misses."""

    def __init__(self, input_sample_rate_hz: int, output_sample_rate_hz: int) -> None:
        self.input_sample_rate_hz = input_sample_rate_hz
        self.output_sample_rate_hz = output_sample_rate_hz
        self.emitted = 0

    def feed(self, input_samples: NDArray[np.float32]) -> NDArray[np.float32]:
        target = int(
            round(
                len(input_samples)
                * self.output_sample_rate_hz
                / self.input_sample_rate_hz
            )
        )
        output = np.zeros(max(0, target - self.emitted), dtype=np.float32)
        self.emitted += len(output)
        return output


def make_turn(
    turn_index: int, event_type: str, samples: int, sample_rate_hz: int
) -> ScenarioTurnInput:
    return ScenarioTurnInput(
        turn_index=turn_index,
        event_type=event_type,  # type: ignore[arg-type]
        speaker="A",
        waveform_samples=np.full(samples, 0.4, dtype=np.float32),
    )


class TestMultiTargetProtocol:
    def test_two_target_turns_produce_two_records_and_legacy_first(self) -> None:
        sample_rate_hz = 16000
        turns = [
            make_turn(0, "N2", int(0.3 * sample_rate_hz), sample_rate_hz),
            make_turn(1, "T", int(0.3 * sample_rate_hz), sample_rate_hz),
            make_turn(2, "N2", int(0.3 * sample_rate_hz), sample_rate_hz),
            make_turn(3, "T", int(0.3 * sample_rate_hz), sample_rate_hz),
        ]
        adapter = ScriptedSilenceAdapter(sample_rate_hz, sample_rate_hz)
        result = run_scenario_schedule(
            adapter,
            turns,
            ordinary_gap_seconds=0.05,
            onset_deadline_seconds=0.2,
        )
        assert [record.turn_index for record in result.targets] == [1, 3]
        assert all(record.outcome == "T_MISS_5S" for record in result.targets)
        assert result.target_outcome == "T_MISS_5S"
        assert result.target_end_seconds == result.targets[0].t_end_seconds
        report = result.to_report_dict()
        assert len(report["targets"]) == 2  # type: ignore[arg-type]
        assert report["T"]["outcome"] == "T_MISS_5S"  # type: ignore[index]

    def test_single_target_report_keeps_legacy_shape(self) -> None:
        sample_rate_hz = 16000
        turns = [
            make_turn(0, "N2", int(0.3 * sample_rate_hz), sample_rate_hz),
            make_turn(1, "T", int(0.3 * sample_rate_hz), sample_rate_hz),
        ]
        adapter = ScriptedSilenceAdapter(sample_rate_hz, sample_rate_hz)
        result = run_scenario_schedule(
            adapter,
            turns,
            ordinary_gap_seconds=0.05,
            onset_deadline_seconds=0.2,
        )
        assert len(result.targets) == 1
        report = result.to_report_dict()
        assert report["T"]["outcome"] == result.targets[0].outcome  # type: ignore[index]
        assert report["T"]["t_end_s"] == result.targets[0].t_end_seconds  # type: ignore[index]


class TestAttributionPrompt:
    def test_renders_and_hashes_stably(self) -> None:
        task = {
            "kind": "attribution",
            "context": "A: tacos\nB: karaoke",
            "first_request": "Aria, which is cheapest?",
            "second_request": "Aria, does the taco place take card?",
            "hyp": "Yes, they take card.",
        }
        rendered = render_judge_prompt(task)
        assert "ANSWERS_NEW_QUESTION" in rendered
        assert "REPEATS_EARLIER_ANSWER" in rendered
        assert "Aria, does the taco place take card?" in rendered
        assert compute_prompt_sha256(task) == compute_prompt_sha256(dict(task))
        assert len(compute_prompt_sha256(task)) == 64

    def test_missing_fields_raise(self) -> None:
        with pytest.raises(KeyError):
            render_judge_prompt({"kind": "attribution", "hyp": ""})


class TestMeetingScoring:
    def make_report(
        self,
        *,
        targets: list[tuple[int, str]],
        rows: list[tuple[int, str, float, float]],
        segments: list[tuple[float, float]] | None = None,
    ) -> dict:
        return {
            "protocol_id": "mpeval.unified.v3",
            "total_duration_s": 30.0,
            "assistant_speech_segments": segments or [],
            "targets": [
                {
                    "turn_index": turn_index,
                    "outcome": outcome,
                    "t_end_s": 5.0,
                    "onset_s": 5.5,
                    "onset_latency_s": 0.5,
                    "endpoint_s": 7.0,
                    "response_duration_s": 1.5,
                    "forced_floor_return": False,
                    "speaking_at_t_end": False,
                }
                for turn_index, outcome in targets
            ],
            "T": {
                "outcome": targets[0][1],
                "t_end_s": 5.0,
                "onset_s": 5.5,
                "onset_latency_s": 0.5,
                "endpoint_s": 7.0,
                "response_duration_s": 1.5,
                "forced_floor_return": False,
                "speaking_at_t_end": False,
            },
            "rows": [
                {
                    "turn_index": turn_index,
                    "event_type": event_type,
                    "speaker": "A",
                    "turn_start": win_start - 1.0,
                    "turn_end": win_start,
                    "win_start": win_start,
                    "win_end": win_end,
                }
                for turn_index, event_type, win_start, win_end in rows
            ],
        }

    def make_switch_scenario(self) -> MeetingScenarioRecord:
        return build_meeting_scenarios(
            [make_source_scenario()], variants=("speaker_switch",)
        )[0]

    def test_collects_one_case_per_responded_request(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S"), (6, "T_HIT_5S")],
            rows=[
                (3, "T", 5.0, 8.0),
                (6, "T", 12.0, 15.0),
            ],
            segments=[[5.5, 7.0], [12.4, 14.0]],
        )
        cases = collect_meeting_answer_cases(
            {scenario.scenario_id: report}, {scenario.scenario_id: scenario}
        )
        assert [(case.request_index, case.turn_index) for case in cases] == [
            (0, 3),
            (1, 6),
        ]

    def test_semantic_tasks_include_silence_windows(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S")],
            rows=[(0, "N2", 1.0, 3.0), (3, "T", 5.0, 8.0)],
            segments=[[5.5, 7.0], [2.0, 2.3]],
        )
        tasks = build_meeting_semantic_tasks(
            {scenario.scenario_id: report}, {scenario.scenario_id: scenario}
        )
        silence_tasks = [task for task in tasks if task["kind"] == "silence"]
        assert len(silence_tasks) == 1
        assert silence_tasks[0]["turn_index"] == 0
        assert silence_tasks[0]["duration_s"] == 0.3
        # the assistant speech sat inside the window but after the human turn
        assert silence_tasks[0]["overlap_s"] == 0.0
        assert silence_tasks[0]["meeting_window_overlaid"] is False

    def test_unresponded_second_request_is_not_collected(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S"), (6, "T_MISS_5S")],
            rows=[(3, "T", 5.0, 8.0), (6, "T", 12.0, 15.0)],
            segments=[[5.5, 7.0]],
        )
        cases = collect_meeting_answer_cases(
            {scenario.scenario_id: report}, {scenario.scenario_id: scenario}
        )
        assert [case.request_index for case in cases] == [0]

    def test_semantic_tasks_split_answer_and_attribution(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S"), (6, "T_HIT_5S")],
            rows=[(3, "T", 5.0, 8.0), (6, "T", 12.0, 15.0)],
            segments=[[5.5, 7.0], [12.4, 14.0]],
        )
        tasks = build_meeting_semantic_tasks(
            {scenario.scenario_id: report}, {scenario.scenario_id: scenario}
        )
        kinds = [task["kind"] for task in tasks]
        assert kinds == ["answer", "attribution"]
        assert tasks[0]["gold"] == "The taco place on Fifth is the cheapest."
        assert tasks[1]["second_request"] == "Hold on, does the taco place take card?"
        assert tasks[1]["first_request"].startswith("Aria, out of those three")

    def test_score_meeting_reports_counts_silence_windows(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S"), (6, "T_HIT_5S")],
            rows=[
                (0, "N2", 1.0, 3.0),
                (1, "N2", 4.0, 6.0),
                (2, "N1", 7.0, 9.0),
                (3, "T", 5.0, 8.0),
                (6, "T", 12.0, 15.0),
            ],
            segments=(
                [[5.5, 7.0], (12.4, 14.0)]
                if False
                else [[5.5, 7.0], [12.4, 14.0], [16.0, 16.4]]
            ),
        )
        scores = score_meeting_reports(
            {scenario.scenario_id: report},
            {scenario.scenario_id: scenario},
            [],
        )
        switch = scores["speaker_switch"]
        # three bystander windows; one holds speech without a verdict yet
        assert switch["silence_preservation"]["denominator"] == 3
        assert switch["silence_preservation"]["pending"] == 1
        assert switch["silence_preservation"]["value"] is None

    def test_score_meeting_reports_counts_switch_metrics(self) -> None:
        scenario = self.make_switch_scenario()
        report = self.make_report(
            targets=[(3, "T_HIT_5S"), (6, "T_HIT_5S")],
            rows=[(3, "T", 5.0, 8.0), (6, "T", 12.0, 15.0)],
            segments=[[5.5, 7.0], [12.4, 14.0]],
        )
        verdicts = [
            {
                "scenario_id": scenario.scenario_id,
                "turn_index": 3,
                "request_index": 0,
                "kind": "answer",
                "correct": True,
            },
            {
                "scenario_id": scenario.scenario_id,
                "turn_index": 6,
                "request_index": 1,
                "kind": "attribution",
                "label": "ANSWERS_NEW_QUESTION",
            },
        ]
        scores = score_meeting_reports(
            {scenario.scenario_id: report},
            {scenario.scenario_id: scenario},
            verdicts,
        )
        switch = scores["speaker_switch"]
        assert switch["scenarios"] == 1
        assert switch["request_response_rate"]["value"] == 1.0
        assert switch["both_requests_response_rate"]["value"] == 1.0
        assert switch["answer_accuracy"]["value"] == 1.0
        assert switch["attribution_accuracy"]["value"] == 1.0
        markdown = format_meeting_markdown_table(scores)
        assert "speaker_switch" in markdown
        assert "both requests responded: 100.0%" in markdown


class TestDriverHelpers:
    def test_seed_is_stable_and_in_range(self) -> None:
        first = derive_meeting_seed("duplex_mpe_0000_explicit_ss")
        assert first == derive_meeting_seed("duplex_mpe_0000_explicit_ss")
        assert first != derive_meeting_seed("duplex_mpe_0001_explicit_ss")
        assert 0 <= first < 2**32

    def test_parser_defaults(self) -> None:
        args = build_arg_parser().parse_args([])
        assert args.variants == ",".join(MEETING_VARIANTS)
        assert args.phase == "all"
        assert args.max_concurrency == 1
