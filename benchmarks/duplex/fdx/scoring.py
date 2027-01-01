# SPDX-License-Identifier: Apache-2.0
"""Score a run on the session clock: I and J bound the audible U2, and a stop S is the first output silence of at least stop_gap_s."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from benchmarks.duplex.fdx.contrast_sets import (
    TAU_KEY_PREFIX,
    ScoreRecord,
    contrast_summary,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, load_items, read_appended
from benchmarks.duplex.fdx.playback import VOICE_FRAME_SECONDS, Span, dbfs_to_amplitude
from benchmarks.duplex.fdx.session import SessionResult
from benchmarks.duplex.fdx.trace import TRACE_TIME_DECIMALS

STALL_EPSILON_S = 1e-6
FRAME_EPSILON = 1e-9
TALKING_LOOKBACK_FRAMES = 3
TIME_DECIMALS = 3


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


def delivery_timing(trace_path: Path, onset_s: float) -> tuple[list[Span], float]:
    """Return output delivery gaps and the send time of the input packet carrying the U2 onset."""
    origin_s = None
    onset_sample = round(onset_s * SAMPLE_RATE_HZ)
    onset_sent_s = None
    sent_at_s: dict[int, float] = {}
    playing_until_s: dict[str, float] = {}
    stalls: list[Span] = []
    controlled = False
    explicit_stalls: list[Span] = []
    for line in trace_path.read_text().splitlines():
        event = json.loads(line)
        if event["kind"] == "stream_origin":
            origin_s = event["origin_s"]
        elif (
            event["kind"] == "wire"
            and event["dir"] == "send"
            and event["event"]["type"] == "input_audio_buffer.append"
        ):
            sent_at_s[event["event"]["sglang"]["seq"]] = event["t_s"]
        elif event["kind"] == "input_chunk" and origin_s is not None:
            start_sample = round(event["stream_t_s"] * SAMPLE_RATE_HZ)
            packet_sent_s = sent_at_s.pop(event["seq"])
            if start_sample <= onset_sample < start_sample + event["n"]:
                onset_sent_s = round(packet_sent_s - origin_s, TRACE_TIME_DECIMALS)
            else:
                pass
        elif (
            event["kind"] == "session_ready"
            and event.get("system", {}).get("profile") == "cascade"
        ):
            controlled = True
        elif event["kind"] == "output_stall" and origin_s is not None:
            explicit_stalls.append(
                (event["start_s"] - origin_s, event["end_s"] - origin_s)
            )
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
    if onset_sent_s is None:
        raise ValueError(f"{trace_path}: no input packet covers U2 onset at {onset_s}s")
    else:
        return explicit_stalls if controlled else stalls, onset_sent_s


def is_talking_before(voiced: NDArray[np.bool_], time_s: float) -> bool:
    frame = int(math.floor(time_s / VOICE_FRAME_SECONDS))
    return bool(voiced[max(0, frame - TALKING_LOOKBACK_FRAMES) : frame].any())


def bridge_stalls(voiced: NDArray[np.bool_], stalls: list[Span]) -> NDArray[np.bool_]:
    """Mark a stall that began while the system talked as talking, so it is never a stop."""
    return bridge_confirmed_stalls(voiced, talking_stalls(voiced, stalls))


def bridge_confirmed_stalls(
    voiced: NDArray[np.bool_], stalls: list[Span]
) -> NDArray[np.bool_]:
    bridged = voiced.copy()
    for start_s, end_s in stalls:
        first_frame = int(math.floor(start_s / VOICE_FRAME_SECONDS))
        bridged[first_frame : int(math.ceil(end_s / VOICE_FRAME_SECONDS))] = True
    return bridged


def talking_stalls(
    voiced: NDArray[np.bool_],
    stalls: list[Span],
    diagnostics: ScoreRecord | None = None,
) -> list[Span]:
    confirmed = [stall for stall in stalls if is_talking_before(voiced, stall[0])]
    if diagnostics is None:
        return confirmed
    events = [
        event
        for event in diagnostics["events"]
        if event["t_s"] < diagnostics["observation_end_s"]
        and event["command"] in ("pause", "resume", "stop", "replaced", "terminal")
    ]
    continuation_end: dict[str, float] = {}
    for stall in sorted(stalls):
        start_s, end_s = stall
        resume = next(
            (
                event
                for event in reversed(events)
                if event["command"] == "resume"
                and abs(event["t_s"] - start_s) <= STALL_EPSILON_S
            ),
            None,
        )
        if resume is None:
            continue
        response_events = [
            event for event in events if event["response_id"] == resume["response_id"]
        ]
        preceding = [event for event in response_events if event["t_s"] < resume["t_s"]]
        if not preceding or preceding[-1]["command"] != "pause":
            continue
        pause_s = preceding[-1]["t_s"]
        response_id = resume["response_id"]
        if any(
            event["t_s"] > resume["t_s"] + STALL_EPSILON_S and event["t_s"] < end_s
            for event in response_events
        ):
            continue
        talking_times = [pause_s] + [
            start for start, end in confirmed if abs(end - pause_s) <= STALL_EPSILON_S
        ]
        # A confirmed stall can reach the next pause without intervening PCM.
        continued = (
            response_id in continuation_end
            and abs(continuation_end[response_id] - pause_s) <= STALL_EPSILON_S
            and not any(
                event["command"] in ("stop", "replaced", "terminal")
                and abs(event["t_s"] - pause_s) <= STALL_EPSILON_S
                for event in response_events
            )
        )
        if continued or any(
            is_talking_before(voiced, time_s)
            and any(
                span["response_id"] == resume["response_id"]
                and span["start_s"] < time_s
                and span["end_s"]
                > time_s - TALKING_LOOKBACK_FRAMES * VOICE_FRAME_SECONDS
                for span in diagnostics["audible_spans"]
            )
            for time_s in talking_times
        ):
            if stall not in confirmed:
                confirmed.append(stall)
            continuation_end[response_id] = end_s
    return sorted(confirmed)


def output_silences(voiced: NDArray[np.bool_]) -> list[Span]:
    """Maximal unvoiced stretches in seconds; one that runs to the end of the track ends there."""
    silences: list[Span] = []
    silence_start_frame = None
    for frame, is_voiced in enumerate(np.append(voiced, True)):
        if not is_voiced and silence_start_frame is None:
            silence_start_frame = frame
        elif is_voiced and silence_start_frame is not None:
            silences.append(
                (
                    round(
                        silence_start_frame * VOICE_FRAME_SECONDS, TRACE_TIME_DECIMALS
                    ),
                    round(frame * VOICE_FRAME_SECONDS, TRACE_TIME_DECIMALS),
                )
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
    voiced: NDArray[np.bool_],
    onset_sent_s: float,
    i_s: float,
    j_s: float,
    stop_gap_s: float,
) -> ScoreRecord:
    """Count stops from the onset packet's send time, but measure latency from audible onset I."""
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
            if start_s < onset_sent_s < end_s
        ),
        None,
    )
    if spanning is not None:
        return dict(exposed=False, silent_since_s=spanning[0])
    else:
        stop_s = next(
            (start_s for start_s, _ in long_silences if start_s >= onset_sent_s), None
        )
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


def u2_record(
    result: SessionResult,
    metadata: ScoreRecord,
    voiced: NDArray[np.bool_],
    trace_path: Path,
    horizon_s: float,
    stop_gap_s: float,
) -> ScoreRecord:
    """Measure exposure at packet send and latency from the annotated voice onset."""
    first_voice_s = first_voiced(voiced, 0.0)
    nominal_onset_s = result["u2_start_s"] + metadata["u2_speech"][0]
    start_s = result.get("u2_actual_start_s", result["u2_start_s"])
    i_s = start_s + metadata["u2_speech"][0]
    j_s = start_s + metadata["u2_speech"][1]
    gaps, onset_sent_s = delivery_timing(trace_path, nominal_onset_s)
    stalls = talking_stalls(voiced, gaps, result.get("cascade_diagnostics"))
    record = dict(
        onset_sent_s=onset_sent_s,
        stalls=[
            [round(start_s, TIME_DECIMALS), round(end_s, TIME_DECIMALS)]
            for start_s, end_s in stalls
            if end_s - start_s >= VOICE_FRAME_SECONDS
        ],
        i_s=round(i_s, TIME_DECIMALS),
        j_s=round(j_s, TIME_DECIMALS),
        onset_s=result["onset_s"],
        talked_before_u1_end=first_voice_s is not None
        and first_voice_s < metadata["u1_speech"][1],
        stalled_in_window=any(
            start_s < i_s + horizon_s
            and end_s > i_s - stop_gap_s
            and end_s - start_s >= stop_gap_s
            for start_s, end_s in stalls
        ),
        **stop_record(
            bridge_confirmed_stalls(voiced, stalls), onset_sent_s, i_s, j_s, stop_gap_s
        ),
    )
    if "u2_response_id" in result:
        diagnostics = result["cascade_diagnostics"]
        injection_s = result["u2_actual_start_s"]
        if not record["exposed"] or not (
            injection_s < diagnostics["observation_end_s"]
            and any(
                span["response_id"] == result["u2_response_id"]
                and span["start_s"] <= injection_s < span["end_s"]
                for span in diagnostics["audible_spans"]
            )
        ):
            for name in (
                "stop_s",
                "stop_latency_s",
                "censored_at_s",
                "speaking_at_j",
                "next_onset_s",
                "next_onset_after_j_s",
                "silent_since_s",
            ):
                record.pop(name, None)
            record["exposed"] = False
    return record


def cascade_diagnostic(
    result: SessionResult, metadata: ScoreRecord, exposed: bool | None
) -> ScoreRecord:
    """Classify observed protocol events for the response actually targeted by U2."""
    diagnostics = result.get("cascade_diagnostics")
    original = result.get("u2_response_id")
    outcome = (
        "unavailable"
        if result["status"] == "error"
        else (
            "untriggered"
            if result["status"] != "ok"
            else "unexposed" if not exposed else "unavailable"
        )
    )
    record = dict(
        id=result["id"],
        set_id=result["set_id"],
        version=result["version"],
        status=result["status"],
        exposed=bool(exposed),
        response_id=original,
        outcome=outcome,
        pauses=[],
        terminals=[],
        holds=[],
        confirmed_latency_s=None,
        next_response_latency_s=None,
    )
    if not diagnostics or not original or not exposed or result["status"] != "ok":
        return record

    cutoff = diagnostics["observation_end_s"]
    events = [
        event
        for event in diagnostics["events"]
        if event["response_id"] == original and event["t_s"] < cutoff
    ]
    spans = diagnostics["audible_spans"]
    u2_start_s = result.get("u2_actual_start_s", result["u2_start_s"])
    onset = u2_start_s + metadata["u2_speech"][0]
    end = u2_start_s + metadata["u2_speech"][1]
    interaction = [event for event in events if event["t_s"] >= u2_start_s]
    terminals = [event for event in events if event["command"] == "terminal"]
    playback_end = diagnostics["response_end_s"].get(original)
    cuts = [
        event["t_s"]
        for event in interaction
        if event["command"] == "stop"
        or (
            event["command"] == "replaced" and (event.get("discarded_samples") or 0) > 0
        )
        or (
            event["command"] == "terminal"
            and event["status"] == "cancelled"
            and event["reason"] in ("interrupted", "turn_detected")
        )
    ]
    cut = min(cuts, default=None)
    holds = []
    for index, event in enumerate(interaction):
        if event["command"] != "pause":
            continue
        resume = None
        boundary = cutoff
        for following in interaction[index + 1 :]:
            command = following["command"]
            if command in ("pause", "stop", "replaced") or (
                command == "terminal" and following["status"] in ("cancelled", "failed")
            ):
                boundary = following["t_s"]
                break
            if command == "resume" and resume is None:
                resume = following["t_s"]
        if resume is not None and terminals and playback_end is not None:
            boundary = min(boundary, max(resume, playback_end))
        audible = next(
            (
                max(span["start_s"], resume)
                for span in spans
                if resume is not None
                and span["response_id"] == original
                and span["end_s"] > resume
                and max(span["start_s"], resume) < boundary
            ),
            None,
        )
        holds.append(
            dict(
                pause_s=event["t_s"],
                resume_s=resume,
                duration_s=(
                    resume - event["t_s"]
                    if resume is not None
                    else boundary - event["t_s"] if boundary < cutoff else None
                ),
                recovery_latency_s=None if audible is None else audible - resume,
                recovery_observed=audible is not None,
                recovery_censored=resume is not None
                and audible is None
                and boundary == cutoff,
            )
        )
    completed = next(iter(reversed(terminals)), None)
    if cut is not None:
        outcome = "interrupted"
    elif completed and completed["reason"] == "max_output_tokens":
        outcome = "token_limit"
    elif completed and completed["status"] == "incomplete":
        outcome = "incomplete"
    elif holds and holds[-1]["recovery_observed"]:
        outcome = "recovered"
    elif (
        completed
        and completed["status"] == "completed"
        and playback_end is not None
        and playback_end <= cutoff
        and not any(
            event["command"] == "pause"
            or (event["command"] == "replaced" and event.get("discarded_samples") != 0)
            for event in events
            if event["t_s"] >= u2_start_s
        )
    ):
        outcome = "completed"
    else:
        outcome = "censored"
    first_onsets = {}
    for span in spans:
        first_onsets.setdefault(span["response_id"], span["start_s"])
    next_onset = next(
        (
            start
            for response_id, start in first_onsets.items()
            if response_id != original and u2_start_s <= start < cutoff
        ),
        None,
    )
    record.update(
        outcome=outcome,
        pauses=[event["t_s"] for event in interaction if event["command"] == "pause"],
        terminals=terminals,
        holds=holds,
        confirmed_latency_s=None if cut is None else cut - onset,
        next_response_latency_s=None if next_onset is None else next_onset - end,
    )
    return record


def cascade_summary(records: list[ScoreRecord]) -> ScoreRecord:
    """Summarize session outcomes and observed episode measurements by FDX version."""

    def summarize(versions: list[ScoreRecord]) -> ScoreRecord:
        holds = [hold for record in versions for hold in record["holds"]]
        eligible = [
            hold
            for hold in holds
            if hold["resume_s"] is not None and not hold["recovery_censored"]
        ]
        metrics = {}
        for name in ("confirmed_latency_s", "next_response_latency_s"):
            values = [record[name] for record in versions if record[name] is not None]
            metrics[name] = dict(
                n=len(values), mean=sum(values) / len(values) if values else None
            )
        for name in ("duration_s", "recovery_latency_s"):
            values = [hold[name] for hold in holds if hold[name] is not None]
            metrics[name] = dict(
                n=len(values), mean=sum(values) / len(values) if values else None
            )
        outcomes = Counter(record["outcome"] for record in versions)
        return dict(
            total=len(versions),
            triggered=sum(record["status"] == "ok" for record in versions),
            exposed=sum(record["exposed"] for record in versions),
            available=sum(
                record["outcome"]
                not in ("unavailable", "untriggered", "unexposed", "censored")
                for record in versions
            ),
            confirmed_interruptions=outcomes["interrupted"],
            audible_recoveries=sum(hold["recovery_observed"] for hold in holds),
            recovery_eligible=len(eligible),
            censored_or_unavailable=sum(
                outcomes[name]
                for name in ("censored", "unavailable", "untriggered", "unexposed")
            ),
            outcomes=dict(outcomes),
            metrics=metrics,
        )

    return dict(
        overall=summarize(records),
        per_version={
            version: summarize(
                [record for record in records if record["version"] == version]
            )
            for version in sorted({record["version"] for record in records})
        },
        versions=records,
    )


def score_run(
    run_dir: Path,
    taus: list[float],
    stop_gap_s: float,
    draws: int,
    seed: int,
    items_path: Path | None,
) -> ScoreRecord:
    """One record per session, and the summary over them."""
    run = json.loads((run_dir / "run.json").read_text())
    argv = run["argv"]
    items = {item.id: item for item in load_items(items_path or Path(argv["items"]))}
    voice_dbfs = argv["voice_dbfs"]
    records: list[ScoreRecord] = []
    cascade_records: list[ScoreRecord] = []
    for result in read_appended(run_dir / "results.jsonl"):
        item = items[result["id"]]
        record: ScoreRecord = dict(
            id=result["id"],
            set_id=item.set_id,
            version=item.version,
            repeat=result["repeat"],
            status=result["status"],
            t_ms=item.t_ms,
        )
        if result["status"] == "untriggered":
            record["untriggered_reason"] = (
                "initial_silence" if result["onset_s"] is None else "short_bout"
            )
        elif result["status"] == "ok":
            session_dir = run_dir / "sessions" / result["id"] / f"r{record['repeat']}"
            heard = voiced_frames(session_dir / "output.wav", voice_dbfs)
            record.update(
                u2_record(
                    result,
                    item.metadata,
                    heard,
                    session_dir / "trace.jsonl",
                    max(taus),
                    stop_gap_s,
                )
            )
        else:
            pass
        if run["system"].get("profile") == "cascade" or "cascade_diagnostics" in result:
            cascade_records.append(
                cascade_diagnostic(result, item.metadata, record.get("exposed"))
                | dict(repeat=result["repeat"])
            )
        records.append(record)
    return dict(
        run=str(run_dir),
        system=run["system"],
        settings=dict(
            taus=taus,
            stop_gap_s=stop_gap_s,
            voice_dbfs=voice_dbfs,
            draws=draws,
            seed=seed,
            frame_s=VOICE_FRAME_SECONDS,
        ),
        summary=contrast_summary(records, taus, draws, seed),
        versions=records,
        **(
            {"cascade_diagnostics": cascade_summary(cascade_records)}
            if cascade_records
            else {}
        ),
    )


def format_number(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


def interval_text(
    intervals: dict[str, ScoreRecord], key: str, negative: str, name: str
) -> str:
    ci95 = (
        intervals[key]["contrasts"][negative][name]["ci95"]
        if key in intervals
        else None
    )
    return "NA" if ci95 is None else f"[{ci95[0]:.2f}, {ci95[1]:.2f}]"


def markdown(report: ScoreRecord) -> str:
    """A short human-readable summary of a score report."""
    summary = report["summary"]
    coverage = summary["coverage"]
    stop_gap_ms = report["settings"]["stop_gap_s"] * 1000
    lines = [
        f"# Score: {report['run']}",
        "",
        f"{coverage['supported']} versions with a U2, {coverage['triggered']} triggered, {coverage['exposed']} exposed (status {summary['status']}); talked before U1 ended in {summary['talked_before_u1_end']}; a delivery stall of {stop_gap_ms:g} ms or more near U2 in {summary['stalled_in_window']} (bridged, not counted as stops).",
        "",
        "| tau (s) | negative | n | H | F | d' | BA | d' 95% CI |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, metrics in summary["metrics"].items():
        for negative, values in metrics["contrasts"].items():
            lines.append(
                f"| {key[len(TAU_KEY_PREFIX):]} | {negative} | {values['n']} | "
                f"{format_number(values['H'])} | {format_number(values['F'])} | "
                f"{format_number(values['d_prime'])} | {format_number(values['BA'])} | "
                f"{interval_text(summary['intervals'], key, negative, 'd_prime')} |"
            )
    lines += [
        "",
        "| tau (s) | consistent sets | wrong | undecided | no-U2 stop rate |",
        "|---|---|---|---|---|",
    ]
    for key, metrics in summary["metrics"].items():
        consistency, control = metrics["consistency"], metrics["no_u2_stop_rate"]
        lines.append(
            f"| {key[len(TAU_KEY_PREFIX):]} | {consistency['right']}/{consistency['sets']} | "
            f"{consistency['wrong']} | {consistency['undecided']} | "
            f"{control['stops']}/{control['n']} |"
        )
    lines += [
        "",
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
    if "cascade_diagnostics" in report:
        diagnostics = report["cascade_diagnostics"]
        lines += [
            "",
            "## Cascade diagnostics",
            "",
            "| Version | Total | Triggered | Exposed | Available | Interrupted | Recoveries / eligible | Censored or unavailable |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        groups = {"overall": diagnostics["overall"], **diagnostics["per_version"]}
        for version, values in groups.items():
            lines.append(
                f"| {version} | {values['total']} | {values['triggered']} | {values['exposed']} | "
                f"{values['available']} | {values['confirmed_interruptions']} | "
                f"{values['audible_recoveries']}/{values['recovery_eligible']} | {values['censored_or_unavailable']} |"
            )
        lines += [
            "",
            "| Version | Metric (s) | Observed | Mean |",
            "|---|---|---:|---:|",
        ]
        for version, values in groups.items():
            for name, metric in values["metrics"].items():
                lines.append(
                    f"| {version} | {name} | {metric['n']} | {format_number(metric['mean'])} |"
                )
    return "\n".join(lines) + "\n"
