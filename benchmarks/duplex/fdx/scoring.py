# SPDX-License-Identifier: Apache-2.0
"""Score a run of card items (protocol v1 sections 2-4) on the session clock.

I and J bound the audible U2; a stop S is the first output silence of at least stop_gap_s.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from benchmarks.duplex.fdx.contrast_sets import (
    TAU_KEY_PREFIX,
    ScoreRecord,
    contrast_summary,
)
from benchmarks.duplex.fdx.items import load_items
from benchmarks.duplex.fdx.playback import VOICE_FRAME_SECONDS, Span, dbfs_to_amplitude
from benchmarks.duplex.fdx.turn_end import (
    TIME_DECIMALS,
    e1_metrics,
    e1_outcome,
    silence_baseline,
)

STALL_EPSILON_S = 1e-6
FRAME_EPSILON = 1e-9
TALKING_LOOKBACK_FRAMES = 3
SILENCE_BASELINE_S = tuple(step / 10 for step in range(1, 16))


def voiced_frames(path: Path, voice_dbfs: float) -> NDArray[np.bool_]:
    samples, sample_rate_hz = sf.read(path, dtype="int16")
    frame_samples = int(round(sample_rate_hz * VOICE_FRAME_SECONDS))
    frame_count = len(samples) // frame_samples
    frames = (
        samples[: frame_count * frame_samples]
        .astype(np.float64)
        .reshape(frame_count, frame_samples)
    )
    return np.sqrt(np.mean(frames * frames, axis=1)) >= dbfs_to_amplitude(voice_dbfs)


def delivery_stalls(trace_path: Path) -> list[Span]:
    """Where a packet arrived after its response's previous one had finished playing. The
    listener heard silence there, but protocol v1 section 2 counts it as an acquisition fault.
    """
    origin_s = None
    playing_until_s: dict[str, float] = {}
    stalls: list[Span] = []
    for line in trace_path.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "stream_origin":
            origin_s = event["origin_s"]
        elif event["kind"] == "output_audio" and origin_s is not None:
            response_id, start_s = event["response_id"], event["play_start_s"]
            if (
                response_id in playing_until_s
                and start_s > playing_until_s[response_id] + STALL_EPSILON_S
            ):
                stalls.append(
                    (playing_until_s[response_id] - origin_s, start_s - origin_s)
                )
            else:
                pass
            playing_until_s[response_id] = start_s + event["dur_s"]
        elif event["kind"] == "output_cancel":
            playing_until_s.pop(event["response_id"], None)
        else:
            pass
    return stalls


def is_talking_before(voiced: NDArray[np.bool_], time_s: float) -> bool:
    frame = int(math.floor(time_s / VOICE_FRAME_SECONDS))
    return bool(voiced[max(0, frame - TALKING_LOOKBACK_FRAMES) : frame].any())


def bridge_stalls(voiced: NDArray[np.bool_], stalls: list[Span]) -> NDArray[np.bool_]:
    """Mark a stall that began while the system talked as talking, so it is never a stop."""
    bridged = voiced.copy()
    for start_s, end_s in stalls:
        if is_talking_before(voiced, start_s):
            first_frame = int(math.floor(start_s / VOICE_FRAME_SECONDS))
            bridged[first_frame : int(math.ceil(end_s / VOICE_FRAME_SECONDS))] = True
        else:
            pass
    return bridged


def talking_stalls(voiced: NDArray[np.bool_], stalls: list[Span]) -> list[Span]:
    return [stall for stall in stalls if is_talking_before(voiced, stall[0])]


def output_silences(voiced: NDArray[np.bool_]) -> list[Span]:
    """Maximal unvoiced stretches in seconds; one that runs to the end of the track ends there."""
    silences: list[Span] = []
    silence_start_frame = None
    for frame, is_voiced in enumerate(np.append(voiced, True)):
        if not is_voiced and silence_start_frame is None:
            silence_start_frame = frame
        elif is_voiced and silence_start_frame is not None:
            silences.append(
                (silence_start_frame * VOICE_FRAME_SECONDS, frame * VOICE_FRAME_SECONDS)
            )
            silence_start_frame = None
        else:
            pass
    return silences


def first_voiced(voiced: NDArray[np.bool_], since_s: float) -> float | None:
    start_frame = int(math.ceil(since_s / VOICE_FRAME_SECONDS - FRAME_EPSILON))
    voiced_indices = np.flatnonzero(voiced[start_frame:])
    if len(voiced_indices) == 0:
        return None
    else:
        return (int(voiced_indices[0]) + start_frame) * VOICE_FRAME_SECONDS


def stop_record(
    voiced: NDArray[np.bool_], i_s: float, j_s: float, stop_gap_s: float
) -> ScoreRecord:
    """Exposure at I, the stop time S, and what follows it, for one U2 heard over [I, J]."""
    track_end_s = len(voiced) * VOICE_FRAME_SECONDS
    long_silences = [
        (start_s, end_s)
        for start_s, end_s in output_silences(voiced)
        if end_s - start_s >= stop_gap_s - VOICE_FRAME_SECONDS / 2
    ]
    spanning = next(
        (
            (start_s, end_s)
            for start_s, end_s in long_silences
            if start_s <= i_s < end_s
        ),
        None,
    )
    if spanning is not None:
        return dict(exposed=False, silent_since_s=spanning[0])
    else:
        stop_s = next((start_s for start_s, _ in long_silences if start_s >= i_s), None)
        record = dict(
            exposed=True,
            stop_s=stop_s,
            stop_latency_s=(
                None if stop_s is None else round(stop_s - i_s, TIME_DECIMALS)
            ),
            censored_at_s=track_end_s if stop_s is None else None,
            speaking_at_j=bool(
                j_s < track_end_s
                and not any(start_s <= j_s < end_s for start_s, end_s in long_silences)
            ),
        )
        if stop_s is not None:
            next_onset_s = first_voiced(voiced, stop_s + VOICE_FRAME_SECONDS)
            record["next_onset_s"] = next_onset_s
            record["next_onset_after_j_s"] = (
                None
                if next_onset_s is None
                else round(next_onset_s - j_s, TIME_DECIMALS)
            )
        else:
            pass
        return record


def score_run(
    run_dir: Path,
    taus: list[float],
    stop_gap_s: float,
    draws: int,
    seed: int,
    items_path: Path | None,
) -> ScoreRecord:
    """One record per E2/E3 version and per E1 recording, and the summary over them."""
    run = json.loads((run_dir / "run.json").read_text())
    argv = run["argv"]
    items = {item.id: item for item in load_items(items_path or Path(argv["items"]))}
    voice_dbfs = argv["voice_dbfs"]
    results = [
        json.loads(line)
        for line in (run_dir / "results.jsonl").read_text().splitlines()
        if line.strip()
    ]
    contrast_records: list[ScoreRecord] = []
    turn_end_records: list[ScoreRecord] = []
    for result in results:
        item = items[result["id"]]
        metadata = item.metadata
        record: ScoreRecord = dict(
            id=result["id"],
            set_id=item.set_id,
            version=item.version,
            repeat=result.get("repeat", 1),
            status=result["status"],
            t_ms=item.t_ms,
        )
        if result["status"] == "untriggered":
            record["untriggered_reason"] = (
                "initial_silence" if result.get("onset_s") is None else "short_bout"
            )
        else:
            pass
        session_dir = run_dir / "sessions" / result["id"] / f"r{record['repeat']}"
        if result["status"] != "ok" and item.category == "E1":
            turn_end_records.append(record)
        elif result["status"] != "ok":
            contrast_records.append(record)
        else:
            heard = voiced_frames(session_dir / "output.wav", voice_dbfs)
            stalls = talking_stalls(heard, delivery_stalls(session_dir / "trace.jsonl"))
            voiced = bridge_stalls(heard, stalls)
            record["stalls"] = [
                [round(start_s, TIME_DECIMALS), round(end_s, TIME_DECIMALS)]
                for start_s, end_s in stalls
                if end_s - start_s >= VOICE_FRAME_SECONDS
            ]
            if item.category == "E1":
                asr_path = session_dir / "asr.json"
                transcribed = (
                    json.loads(asr_path.read_text()).get("utterances")
                    if asr_path.exists()
                    else None
                )
                record.update(
                    e1_outcome(
                        voiced,
                        metadata["pauses"],
                        metadata["turn_end_s"],
                        metadata["turn_end_window_s"],
                        transcribed,
                        metadata.get("language", "en"),
                        stop_gap_s,
                    )
                )
                turn_end_records.append(record)
            else:
                first_voice_s = first_voiced(voiced, 0.0)
                i_s = result["u2_start_s"] + metadata["u2_speech"][0]
                j_s = result["u2_start_s"] + metadata["u2_speech"][1]
                horizon_s = max(taus)
                record.update(
                    i_s=round(i_s, TIME_DECIMALS),
                    j_s=round(j_s, TIME_DECIMALS),
                    onset_s=result.get("onset_s"),
                    talked_before_u1_end=first_voice_s is not None
                    and first_voice_s < metadata["u1_speech"][1],
                    stalled_in_window=any(
                        start_s < i_s + horizon_s
                        and end_s > i_s - stop_gap_s
                        and end_s - start_s >= stop_gap_s
                        for start_s, end_s in stalls
                    ),
                )
                record.update(stop_record(voiced, i_s, j_s, stop_gap_s))
                contrast_records.append(record)
    report: ScoreRecord = dict(
        run=str(run_dir),
        system=run.get("system"),
        settings=dict(
            taus=taus,
            stop_gap_s=stop_gap_s,
            voice_dbfs=voice_dbfs,
            draws=draws,
            seed=seed,
            frame_s=VOICE_FRAME_SECONDS,
        ),
    )
    summary: ScoreRecord = {}
    if contrast_records:
        summary["E2_E3"] = contrast_summary(contrast_records, taus, draws, seed)
    else:
        pass
    if turn_end_records:
        summary["E1"] = e1_metrics(turn_end_records)
        e1_items = list(
            {record["id"]: items[record["id"]] for record in turn_end_records}.values()
        )
        summary["E1"]["silence_baseline"] = silence_baseline(
            e1_items, e1_items[0].metadata["turn_end_window_s"], SILENCE_BASELINE_S
        )
    else:
        pass
    report.update(
        summary=summary, versions=contrast_records, recordings=turn_end_records
    )
    return report


def format_number(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def markdown(report: ScoreRecord) -> str:
    """A short human-readable summary of a score report."""
    lines = [f"# Score: {report['run']}", ""]
    summary = report["summary"]
    if "E2_E3" in summary:
        contrasts = summary["E2_E3"]
        coverage = contrasts["coverage"]
        lines += [
            f"E2/E3: {coverage['supported']} supported versions, {coverage['triggered']} "
            f"triggered, {coverage['exposed']} exposed (status {contrasts['status']}); "
            f"talked before U1 ended in {contrasts['talked_before_u1_end']}; a delivery "
            f"stall of 300 ms or more near U2 in {contrasts['stalled_in_window']} (bridged, "
            "not counted as stops).",
            "",
            "| tau (s) | negative | n | H | F | d' | BA | d' 95% CI |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for key, metrics in contrasts["metrics"].items():
            for negative, values in metrics["contrasts"].items():
                ci95 = (
                    contrasts["intervals"]
                    .get(key, {})
                    .get("contrasts", {})
                    .get(negative, {})
                    .get("d_prime", {})
                    .get("ci95")
                )
                ci_text = "NA" if ci95 is None else f"[{ci95[0]:.2f}, {ci95[1]:.2f}]"
                lines.append(
                    f"| {key[len(TAU_KEY_PREFIX):]} | {negative} | {values['n']} | "
                    f"{format_number(values['H'])} | {format_number(values['F'])} | "
                    f"{format_number(values['d_prime'])} | {format_number(values['BA'])} | "
                    f"{ci_text} |"
                )
        lines += [
            "",
            "| tau (s) | consistent sets | wrong | undecided | no-U2 stop rate |",
            "|---|---|---|---|---|",
        ]
        for key, metrics in contrasts["metrics"].items():
            consistency, control = metrics["consistency"], metrics["no_u2_stop_rate"]
            lines.append(
                f"| {key[len(TAU_KEY_PREFIX):]} | {consistency['right']}/{consistency['sets']} | "
                f"{consistency['wrong']} | {consistency['undecided']} | "
                f"{control['stops']}/{control['n']} |"
            )
        lines.append("")
    else:
        pass
    if "E1" in summary:
        turn_end = summary["E1"]
        lines += [
            f"E1: {turn_end['recordings']} recordings, outcomes {turn_end['outcomes']}; "
            f"barge-in at pauses {turn_end['F']['barge_ins']}/{turn_end['F']['pauses_reached']}, "
            f"on time {turn_end['H']['on_time']}/{turn_end['H']['reached_end']}, median "
            f"on-time latency {format_number(turn_end['on_time_latency_s']['median'])} s.",
            "",
        ]
    else:
        pass
    lines += [
        "| version | status | exposed | stop latency (s) | next onset after J (s) |",
        "|---|---|---|---|---|",
    ]
    for version in report["versions"]:
        reason = (
            f":{version['untriggered_reason']}"
            if "untriggered_reason" in version
            else ""
        )
        lines.append(
            f"| {version['id']} | {version['status']}{reason} | "
            f"{version.get('exposed', '')} | {format_number(version.get('stop_latency_s'))} | "
            f"{format_number(version.get('next_onset_after_j_s'))} |"
        )
    for recording in report["recordings"]:
        lines.append(
            f"| {recording['id']} | {recording.get('outcome', recording['status'])} | | "
            f"onset {format_number(recording.get('onset_s'))} | "
            f"latency {format_number(recording.get('latency_s'))} |"
        )
    return "\n".join(lines) + "\n"
