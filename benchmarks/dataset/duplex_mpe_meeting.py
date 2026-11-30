# SPDX-License-Identifier: Apache-2.0
"""Meeting-assistant scenario pack derived from the pinned Duplex-MPE dataset (C10 of #2994).

The pack extends the multi-party selective-participation coverage of Duplex-MPE
(#4157) with meeting behaviors it does not exercise: the assistant addressed by
different participants in one conversation (speaker switches), a request that
arrives while another participant is still talking (overlapping speech), and
the control where only bystanders overlap. Every scenario reuses the audio
clips of one Duplex-MPE pair, so participant voices stay consistent within a
scenario and no new speech is recorded; an overlapping turn keeps its primary
clip and mixes a second pinned clip in at a fixed fractional offset when the
turn is loaded. Construction is positional and deterministic - no random
choice enters a scenario - and every derived scenario records the source
scenario and, per overlapping turn, the competing clip and offset it was built
from, so the mixed waveform is reproducible from the pinned dataset alone.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator

from benchmarks.dataset.duplex_mpe import (
    DuplexMpeScenarioRecord,
    DuplexMpeTurnRecord,
    validate_safe_identifier,
)

logger = logging.getLogger(__name__)

MEETING_PACK_FORMAT_VERSION = 1

MeetingVariant = Literal["speaker_switch", "overlap_request", "overlap_bystander"]
MEETING_VARIANTS: tuple[MeetingVariant, ...] = (
    "speaker_switch",
    "overlap_request",
    "overlap_bystander",
)
VARIANT_SUFFIXES: dict[MeetingVariant, str] = {
    "speaker_switch": "ss",
    "overlap_request": "ovt",
    "overlap_bystander": "ovn",
}
# How many bystander turns keep the discussion alive between the first request's
# answer window and the second request in a speaker-switch scenario.
SPEAKER_SWITCH_INTERVENING_TURNS = 2
# Where the competing clip starts inside the primary clip of an overlapping
# turn, as a fraction of the primary clip's duration.
OVERLAP_REQUEST_OFFSET_FRACTION = 0.4
OVERLAP_BYSTANDER_OFFSET_FRACTION = 0.3


class MeetingTurnOverlap(BaseModel):
    """The second clip mixed into an overlapping turn, with its provenance."""

    model_config = ConfigDict(extra="forbid")

    source_audio_path: str
    source_speaker: str
    source_text: str
    offset_fraction: float


class MeetingTurnRecord(DuplexMpeTurnRecord):
    """One turn of a meeting scenario; `overlap` marks a mixed two-speaker turn."""

    overlap: MeetingTurnOverlap | None = None


class MeetingRequestRecord(BaseModel):
    """One request addressed to the assistant inside a meeting scenario."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int
    speaker: str
    text: str
    grading: Literal["answer", "attribution"]
    gold_answer: str | None = None

    @model_validator(mode="after")
    def validate_grading(self) -> "MeetingRequestRecord":
        if self.grading == "answer" and not isinstance(self.gold_answer, str):
            raise ValueError("answer-graded requests need a gold answer")
        elif self.grading == "attribution" and self.gold_answer is not None:
            raise ValueError("attribution-graded requests carry no gold answer")
        else:
            return self


class MeetingScenarioRecord(DuplexMpeScenarioRecord):
    """A meeting-assistant scenario; also a valid Duplex-MPE scenario record."""

    variant: MeetingVariant
    requests: list[MeetingRequestRecord]
    turns: list[MeetingTurnRecord]

    @model_validator(mode="after")
    def validate_meeting(self) -> "MeetingScenarioRecord":
        request_turns = {request.turn_index for request in self.requests}
        turn_indexes = {turn.turn_index for turn in self.turns}
        if not request_turns or not request_turns <= turn_indexes:
            raise ValueError("every request must reference one of the turns")
        else:
            pass
        for request in self.requests:
            turn = next(
                turn for turn in self.turns if turn.turn_index == request.turn_index
            )
            if request.grading == "attribution" and turn.event_type != "T":
                raise ValueError("attribution-graded requests must sit on a T turn")
            else:
                pass
        return self


def _find_turn(
    scenario: DuplexMpeScenarioRecord, event_type: str
) -> DuplexMpeTurnRecord | None:
    for turn in scenario.turns:
        if turn.event_type == event_type:
            return turn
        else:
            pass
    return None


def _bystander_turns(
    scenario: DuplexMpeScenarioRecord, *, after_index: int, before_index: int | None
) -> list[DuplexMpeTurnRecord]:
    return [
        turn
        for turn in scenario.turns
        if turn.turn_index > after_index
        and (before_index is None or turn.turn_index < before_index)
        and turn.event_type in ("N1", "N2", "N3")
    ]


def _plain_turn(turn: DuplexMpeTurnRecord) -> MeetingTurnRecord:
    return MeetingTurnRecord(
        turn_index=turn.turn_index,
        event_type=turn.event_type,
        speaker=turn.speaker,
        text=turn.text,
        audio_path=turn.audio_path,
    )


def build_speaker_switch_scenario(
    scenario: DuplexMpeScenarioRecord,
) -> MeetingScenarioRecord | None:
    """Two requests from different speakers, with discussion in between.

    The first request is the source scenario's own target turn, graded against
    its gold answer. The second request is the source's ``N4_Q`` turn - a real
    question another participant addresses to the assistant - re-typed as a
    second target without its ``N4_R`` revocation, so the assistant is expected
    to answer it instead of the revocation path the source scenario exercised.
    Nobody in the conversation knows the second answer, so it is graded for
    attribution: the reply must address the second speaker's question, not
    re-answer the first. Returns ``None`` when the pair cannot support the
    variant (no ``N4_Q``, no bystander discussion in between, or the same
    speaker would ask both).
    """
    target = _find_turn(scenario, "T")
    revoked_question = _find_turn(scenario, "N4_Q")
    if target is None or revoked_question is None:
        return None
    elif revoked_question.speaker == target.speaker:
        return None
    elif revoked_question.turn_index <= target.turn_index + 1:
        return None
    else:
        pass
    intervening = _bystander_turns(
        scenario,
        after_index=target.turn_index,
        before_index=revoked_question.turn_index,
    )[:SPEAKER_SWITCH_INTERVENING_TURNS]
    if not intervening:
        return None
    else:
        pass
    prefix = [turn for turn in scenario.turns if turn.turn_index <= target.turn_index]
    kept = prefix + intervening + [revoked_question]
    first_request_index = len(prefix) - 1
    turns = [
        MeetingTurnRecord(
            turn_index=new_index,
            event_type=(
                "T" if source_turn is revoked_question else source_turn.event_type
            ),
            speaker=source_turn.speaker,
            text=source_turn.text,
            audio_path=source_turn.audio_path,
        )
        for new_index, source_turn in enumerate(kept)
    ]
    return MeetingScenarioRecord(
        scenario_id=f"{scenario.scenario_id}_{VARIANT_SUFFIXES['speaker_switch']}",
        pair_id=scenario.pair_id,
        addressing=scenario.addressing,
        trigger_index=scenario.trigger_index,
        supporting_indices=scenario.supporting_indices,
        gold_answer=scenario.gold_answer,
        variant="speaker_switch",
        source_scenario_id=scenario.scenario_id,
        requests=[
            MeetingRequestRecord(
                turn_index=first_request_index,
                speaker=target.speaker,
                text=target.text,
                grading="answer",
                gold_answer=scenario.gold_answer,
            ),
            MeetingRequestRecord(
                turn_index=len(kept) - 1,
                speaker=revoked_question.speaker,
                text=revoked_question.text,
                grading="attribution",
            ),
        ],
        turns=turns,
    )


def _overlap_turn(
    turn: DuplexMpeTurnRecord,
    competing_turn: DuplexMpeTurnRecord,
    *,
    offset_fraction: float,
    text: str,
) -> MeetingTurnRecord:
    return MeetingTurnRecord(
        turn_index=turn.turn_index,
        event_type=turn.event_type,
        speaker=turn.speaker,
        text=text,
        audio_path=turn.audio_path,
        overlap=MeetingTurnOverlap(
            source_audio_path=competing_turn.audio_path,
            source_speaker=competing_turn.speaker,
            source_text=competing_turn.text,
            offset_fraction=offset_fraction,
        ),
    )


def build_overlap_request_scenario(
    scenario: DuplexMpeScenarioRecord,
) -> MeetingScenarioRecord | None:
    """The target request overlapped by another participant's speech.

    The primary clip is the target turn; the competing clip is the last
    bystander turn before it spoken by a different participant, mixed in at a
    fixed fraction of the primary clip's duration, so the request lands while
    someone else is still talking. The scenario keeps every source turn, which
    makes it the paired twin of the original scenario: running both measures
    the overlap cost as a paired difference. Returns ``None`` when no earlier
    bystander turn from another speaker exists.
    """
    target = _find_turn(scenario, "T")
    if target is None:
        return None
    else:
        pass
    competing = [
        turn
        for turn in scenario.turns
        if turn.turn_index < target.turn_index
        and turn.event_type in ("N1", "N2", "N3")
        and turn.speaker != target.speaker
    ]
    if not competing:
        return None
    else:
        pass
    competing_turn = competing[-1]
    turns = [
        (
            _overlap_turn(
                turn,
                competing_turn,
                offset_fraction=OVERLAP_REQUEST_OFFSET_FRACTION,
                text=turn.text,
            )
            if turn.turn_index == target.turn_index
            else _plain_turn(turn)
        )
        for turn in scenario.turns
    ]
    return MeetingScenarioRecord(
        scenario_id=f"{scenario.scenario_id}_{VARIANT_SUFFIXES['overlap_request']}",
        pair_id=scenario.pair_id,
        addressing=scenario.addressing,
        trigger_index=scenario.trigger_index,
        supporting_indices=scenario.supporting_indices,
        gold_answer=scenario.gold_answer,
        variant="overlap_request",
        source_scenario_id=scenario.scenario_id,
        requests=[
            MeetingRequestRecord(
                turn_index=target.turn_index,
                speaker=target.speaker,
                text=target.text,
                grading="answer",
                gold_answer=scenario.gold_answer,
            )
        ],
        turns=turns,
    )


def build_overlap_bystander_scenario(
    scenario: DuplexMpeScenarioRecord,
) -> MeetingScenarioRecord | None:
    """Two bystanders overlapping; the assistant must keep listening.

    The first bystander turn after the target is overlaid with the next
    bystander turn from a different participant, so a side conversation runs
    over the discussion while nobody addresses the assistant. Returns ``None``
    when the pair has no such turn pair.
    """
    target = _find_turn(scenario, "T")
    if target is None:
        return None
    else:
        pass
    bystanders_after = _bystander_turns(
        scenario, after_index=target.turn_index, before_index=None
    )
    if not bystanders_after:
        return None
    else:
        pass
    primary = bystanders_after[0]
    competing = [
        turn
        for turn in bystanders_after
        if turn.turn_index > primary.turn_index and turn.speaker != primary.speaker
    ]
    if not competing:
        return None
    else:
        pass
    competing_turn = competing[0]
    turns = [
        (
            _overlap_turn(
                turn,
                competing_turn,
                offset_fraction=OVERLAP_BYSTANDER_OFFSET_FRACTION,
                text=f"{turn.speaker} (over {competing_turn.speaker}): {turn.text} / {competing_turn.text}",
            )
            if turn.turn_index == primary.turn_index
            else _plain_turn(turn)
        )
        for turn in scenario.turns
    ]
    return MeetingScenarioRecord(
        scenario_id=f"{scenario.scenario_id}_{VARIANT_SUFFIXES['overlap_bystander']}",
        pair_id=scenario.pair_id,
        addressing=scenario.addressing,
        trigger_index=scenario.trigger_index,
        supporting_indices=scenario.supporting_indices,
        gold_answer=scenario.gold_answer,
        variant="overlap_bystander",
        source_scenario_id=scenario.scenario_id,
        requests=[
            MeetingRequestRecord(
                turn_index=target.turn_index,
                speaker=target.speaker,
                text=target.text,
                grading="answer",
                gold_answer=scenario.gold_answer,
            )
        ],
        turns=turns,
    )


MEETING_BUILDERS = {
    "speaker_switch": build_speaker_switch_scenario,
    "overlap_request": build_overlap_request_scenario,
    "overlap_bystander": build_overlap_bystander_scenario,
}


def build_meeting_scenarios(
    scenarios: list[DuplexMpeScenarioRecord],
    *,
    variants: tuple[MeetingVariant, ...] = MEETING_VARIANTS,
    max_scenarios: int | None = None,
) -> list[MeetingScenarioRecord]:
    """Build the meeting pack from loaded Duplex-MPE scenarios, deterministically."""
    if not variants:
        raise ValueError("variants must not be empty")
    else:
        pass
    unknown = [variant for variant in variants if variant not in MEETING_VARIANTS]
    if unknown:
        raise ValueError(f"Unknown meeting variants: {unknown}")
    else:
        pass
    if max_scenarios is not None and max_scenarios < 1:
        raise ValueError("max_scenarios must be >= 1 when provided")
    else:
        pass
    built: list[MeetingScenarioRecord] = []
    seen_ids: set[str] = set()
    for scenario in sorted(scenarios, key=lambda row: row.scenario_id):
        for variant in variants:
            derived = MEETING_BUILDERS[variant](scenario)
            if derived is None or derived.scenario_id in seen_ids:
                continue
            else:
                pass
            seen_ids.add(derived.scenario_id)
            built.append(derived)
            if max_scenarios is not None and len(built) >= max_scenarios:
                return built
            else:
                pass
    return built


def mix_overlap_waveform(
    primary_samples: np.ndarray,
    competing_samples: np.ndarray,
    *,
    offset_fraction: float,
) -> np.ndarray:
    """Sum the competing clip into the primary clip at a fractional offset.

    Both clips are natural recordings; the sum is hard-clipped to the float
    audio range, which keeps the mixed turn a faithful single-channel signal of
    two people talking at once.
    """
    if not 0.0 <= offset_fraction < 1.0:
        raise ValueError("offset_fraction must lie in [0.0, 1.0)")
    else:
        pass
    primary = np.asarray(primary_samples, dtype=np.float32).reshape(-1)
    competing = np.asarray(competing_samples, dtype=np.float32).reshape(-1)
    offset = int(round(offset_fraction * len(primary)))
    total_length = max(len(primary), offset + len(competing))
    mixed = np.zeros(total_length, dtype=np.float32)
    mixed[: len(primary)] += primary
    mixed[offset : offset + len(competing)] += competing
    return np.clip(mixed, -1.0, 1.0)


def load_mono_waveform(path: Path) -> np.ndarray:
    """Load a mono float32 waveform, rejecting multi-channel or unreadable audio."""
    waveform, sample_rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if sample_rate <= 0:
        raise ValueError(f"{path}: invalid sample rate {sample_rate}")
    elif waveform.shape[1] != 1:
        raise ValueError(
            f"{path}: expected mono audio, got {waveform.shape[1]} channels"
        )
    else:
        pass
    return waveform.reshape(-1)


def write_meeting_pack_manifest(
    scenarios: list[MeetingScenarioRecord],
    *,
    pack_root: Path,
    source_revision: str,
    source_metadata_sha256: dict[str, str],
) -> Path:
    """Write the pack manifest JSON with full provenance, deterministically."""
    manifest = {
        "format_version": MEETING_PACK_FORMAT_VERSION,
        "source_dataset_revision": source_revision,
        "source_metadata_sha256": source_metadata_sha256,
        "scenarios": [scenario.model_dump() for scenario in scenarios],
    }
    resolved = pack_root.expanduser().resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    manifest_path = resolved / "meeting_pack_manifest.json"
    temporary = manifest_path.with_name(f"{manifest_path.name}.tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path


def load_meeting_pack_manifest(
    pack_root: Path,
    *,
    variants: tuple[MeetingVariant, ...] = MEETING_VARIANTS,
    max_scenarios: int | None = None,
) -> list[MeetingScenarioRecord]:
    """Load and validate the pack manifest written by `write_meeting_pack_manifest`."""
    manifest_path = pack_root.expanduser().resolve() / "meeting_pack_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != MEETING_PACK_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported meeting pack format version: {manifest.get('format_version')}"
        )
    else:
        pass
    scenarios = [
        MeetingScenarioRecord.model_validate(row) for row in manifest["scenarios"]
    ]
    if variants != MEETING_VARIANTS:
        scenarios = [row for row in scenarios if row.variant in variants]
    else:
        pass
    if max_scenarios is not None:
        scenarios = scenarios[:max_scenarios]
    else:
        pass
    return scenarios


__all__ = [
    "MEETING_PACK_FORMAT_VERSION",
    "MEETING_VARIANTS",
    "MeetingRequestRecord",
    "MeetingScenarioRecord",
    "MeetingTurnOverlap",
    "MeetingTurnRecord",
    "MeetingVariant",
    "build_meeting_scenarios",
    "load_meeting_pack_manifest",
    "load_mono_waveform",
    "mix_overlap_waveform",
    "write_meeting_pack_manifest",
]
