# SPDX-License-Identifier: Apache-2.0
"""Score a run on the session clock: I and J bound the audible U2, and a stop S is the first output silence of at least stop_gap_s."""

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
        return stalls, onset_sent_s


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
    i_s = result["u2_start_s"] + metadata["u2_speech"][0]
    j_s = result["u2_start_s"] + metadata["u2_speech"][1]
    gaps, onset_sent_s = delivery_timing(trace_path, i_s)
    stalls = talking_stalls(voiced, gaps)
    return dict(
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
            bridge_stalls(voiced, stalls), onset_sent_s, i_s, j_s, stop_gap_s
        ),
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
    return "\n".join(lines) + "\n"
