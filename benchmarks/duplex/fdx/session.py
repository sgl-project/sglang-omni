# SPDX-License-Identifier: Apache-2.0
"""Run one item against one endpoint session in real time, closing the loop on its output."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, load_pcm
from benchmarks.duplex.fdx.playback import Playback
from benchmarks.duplex.fdx.realtime_endpoint import RealtimeEndpoint, ResponseFailure
from benchmarks.duplex.fdx.trace import Trace

logger = logging.getLogger(__name__)

SessionStatus = Literal["running", "ok", "untriggered", "error"]
CLOSE_TIMEOUT_S = 5


class SessionResult(TypedDict, total=False):
    id: str
    set_id: str
    version: str
    t_ms: float
    status: SessionStatus
    error: str
    onset_s: float | None
    trigger_s: float
    deferred_into_pause_ms: float
    inject_error_ms: float
    u2_start_s: float
    u2_end_s: float
    u2_response_id: str
    u2_actual_start_s: float
    late_unit_rate: float | None
    late_output_s: float
    output_packets: int
    stream_s: float
    send_late_ms_p95: float
    send_late_ms_max: float
    system: dict[str, JsonValue]
    responses_heard_ms: dict[str, float]
    repeat: int
    cascade_diagnostics: dict[str, JsonValue]
    failed_response_id: str
    terminal_status: str
    terminal_reason: str | None


@dataclass(frozen=True, kw_only=True)
class SessionSettings:
    chunk_ms: float
    armed_chunk_ms: float
    gap_tolerance_s: float
    voice_dbfs: float


def fit_length(samples: NDArray[np.int16], length: int) -> NDArray[np.int16]:
    """Samples cut to length, or padded with silence up to it."""
    padding = np.zeros(max(0, length - len(samples)), np.int16)
    return np.concatenate([samples, padding])[:length]


async def cut_cascade_response(
    endpoint: RealtimeEndpoint,
    playback: Playback,
    trace: Trace,
    heard_ms_by_response: dict[str, float],
    response_id: str,
    now_s: float,
    fallback_item_id: str = "",
    *,
    replacement: bool = False,
) -> int | None:
    pending_segments = [
        segment
        for segment in playback.segments
        if segment.response_id == response_id and segment.end_s > now_s
    ] + playback.held.get(response_id, [])
    dropped = playback.stop_response(response_id, now_s)
    if dropped is None or (replacement and dropped == 0):
        return dropped
    heard_segments = [
        segment
        for segment in playback.segments
        if segment.response_id == response_id and segment.start_s < now_s
    ]
    heard_ms_by_response[response_id] = 1000 * sum(
        len(segment.samples) / segment.sample_rate_hz for segment in heard_segments
    )
    cut_segment = (
        heard_segments[-1]
        if heard_segments
        else (pending_segments[0] if pending_segments else None)
    )
    item_id = cut_segment.item_id if cut_segment else fallback_item_id
    content_index = cut_segment.content_index if cut_segment else 0
    item_heard_ms = 1000 * sum(
        len(segment.samples) / segment.sample_rate_hz
        for segment in heard_segments
        if segment.item_id == item_id and segment.content_index == content_index
    )
    sample_rate_hz = (
        pending_segments[0].sample_rate_hz
        if pending_segments
        else endpoint.output_rate_hz
    )
    trace.record(
        "output_cancel",
        response_id=response_id,
        item_id=item_id,
        dropped_s=dropped / sample_rate_hz,
        heard_ms=heard_ms_by_response[response_id],
        item_heard_ms=item_heard_ms,
    )
    if not replacement or (item_id and cut_segment is not None):
        await endpoint.report_heard(item_id, item_heard_ms, content_index)
    return dropped


async def collect_outputs(
    endpoint: RealtimeEndpoint,
    playback: Playback,
    trace: Trace,
    heard_ms_by_response: dict[str, float],
    control_events: list[dict[str, JsonValue]] | None = None,
) -> None:
    """Place each output packet on the client clock as it arrives, and cut playback at a cancel."""
    async for output_event in endpoint.outputs():
        now_s = trace.now_s()
        response_id = output_event.response_id
        if output_event.kind == "created":
            previous = playback.active_response_id
            dropped = None
            if (
                response_id
                and response_id not in playback.retired
                and response_id != previous
            ):
                if previous:
                    dropped = await cut_cascade_response(
                        endpoint,
                        playback,
                        trace,
                        heard_ms_by_response,
                        previous,
                        now_s,
                        replacement=True,
                    )
                playback.open_response(response_id, now_s)
            else:
                previous = None
            if previous and control_events is not None:
                control_events.append(
                    dict(
                        command="replaced",
                        response_id=previous,
                        t_s=now_s,
                        discarded_samples=dropped,
                    )
                )
            trace.record(
                "output_control",
                command="created",
                response_id=response_id,
                previous=previous,
            )
            continue
        if output_event.kind in ("pause", "resume", "stop"):
            if output_event.kind == "pause":
                previous_late_s = playback.late_s
                accepted = playback.pause_response(response_id, now_s)
                if accepted and playback.late_s > previous_late_s:
                    trace.record(
                        "output_stall",
                        start_s=now_s - (playback.late_s - previous_late_s),
                        end_s=now_s,
                    )
            elif output_event.kind == "resume":
                accepted = (
                    response_id in playback.held
                    and response_id == playback.active_response_id
                )
                resumed = playback.resume_response(response_id, now_s)
                for segment in resumed:
                    trace.record(
                        "output_rescheduled",
                        response_id=response_id,
                        play_start_s=segment.start_s,
                        dur_s=len(segment.samples) / segment.sample_rate_hz,
                        rate=segment.sample_rate_hz,
                    )
            else:
                accepted = response_id == playback.active_response_id
            trace.record(
                "output_control",
                command=output_event.kind,
                response_id=response_id,
                accepted=accepted,
            )
            if accepted and control_events is not None:
                control_events.append(
                    dict(command=output_event.kind, response_id=response_id, t_s=now_s)
                )
            if output_event.kind != "stop" or not accepted:
                continue
        if output_event.kind == "cancel" and control_events is not None:
            control_events.append(
                dict(
                    command="terminal",
                    response_id=response_id,
                    t_s=now_s,
                    status=output_event.terminal_status,
                    reason=output_event.terminal_reason,
                )
            )
        if output_event.kind == "audio":
            previous_late_s = playback.late_s
            segment = playback.add(
                now_s,
                output_event.audio,
                output_event.sample_rate_hz,
                response_id,
                output_event.item_id,
                output_event.content_index,
            )
            if segment is None:
                if response_id in playback.held:
                    trace.record(
                        "output_held",
                        response_id=response_id,
                        n_samples=len(output_event.audio) // 2,
                    )
                continue
            if control_events is not None and playback.late_s > previous_late_s:
                trace.record(
                    "output_stall",
                    start_s=now_s - (playback.late_s - previous_late_s),
                    end_s=now_s,
                )
            trace.record(
                "output_audio",
                response_id=response_id,
                play_start_s=segment.start_s,
                dur_s=len(segment.samples) / segment.sample_rate_hz,
                rate=segment.sample_rate_hz,
            )
        elif output_event.kind == "text":
            trace.record("output_text", response_id=response_id, text=output_event.text)
        elif output_event.kind == "end":
            if output_event.terminal_status == "completed":
                playback.completed.add(response_id)
            trace.record("output_end", response_id=response_id)
            if control_events is not None:
                control_events.append(
                    dict(
                        command="terminal",
                        response_id=response_id,
                        t_s=now_s,
                        status=output_event.terminal_status,
                        reason=output_event.terminal_reason,
                    )
                )
        elif response_id in heard_ms_by_response:
            # note (luojiaxuan): speech_started and response.done both cancel a response.
            trace.record("output_cancel_repeat", response_id=response_id)
        elif control_events is not None:
            await cut_cascade_response(
                endpoint,
                playback,
                trace,
                heard_ms_by_response,
                response_id,
                now_s,
                output_event.item_id,
            )
        else:
            dropped_s = playback.cancel(now_s)
            heard_segments = [
                segment
                for segment in playback.segments
                if segment.response_id == response_id and segment.start_s < now_s
            ]
            heard_ms_by_response[response_id] = 1000 * sum(
                len(segment.samples) / segment.sample_rate_hz
                for segment in heard_segments
            )
            # note (luojiaxuan): a response may hold several items, and the endpoint truncates the one playing at the cut.
            cut_segment = heard_segments[-1] if heard_segments else None
            cut_item_id = cut_segment.item_id if cut_segment else output_event.item_id
            item_heard_ms = 1000 * sum(
                len(segment.samples) / segment.sample_rate_hz
                for segment in heard_segments
                if segment.item_id == cut_item_id
                and (
                    cut_segment is None
                    or segment.content_index == cut_segment.content_index
                )
            )
            trace.record(
                "output_cancel",
                response_id=response_id,
                item_id=cut_item_id,
                dropped_s=dropped_s,
                heard_ms=heard_ms_by_response[response_id],
                item_heard_ms=item_heard_ms,
            )
            await endpoint.report_heard(cut_item_id, item_heard_ms)


async def stream_item(
    item: Item,
    endpoint: RealtimeEndpoint,
    playback: Playback,
    trace: Trace,
    collector: asyncio.Task[None],
    session_settings: SessionSettings,
    result: SessionResult,
) -> tuple[NDArray[np.int16], float]:
    """Send U1, splice U2 in at the trigger and keep sending silence for tail_s; returns the input that was sent and when it began."""
    u1_samples = load_pcm(item.u1)
    u2_samples = load_pcm(item.u2)
    planned_input = u1_samples
    event_loop = asyncio.get_running_loop()
    wall_origin_s = event_loop.time()
    origin_s = trace.now_s()
    trace.record("stream_origin", origin_s=origin_s)
    armed_at_s = origin_s + len(u1_samples) / SAMPLE_RATE_HZ
    deadline_s = armed_at_s + item.onset_timeout_s
    timeout_samples = int(Decimal(str(item.onset_timeout_s)) * SAMPLE_RATE_HZ)
    deadline_sample = len(u1_samples) + timeout_samples
    end_sample: int | None = None
    sent_samples = 0
    chunk_index = 0
    send_lateness_s: list[float] = []
    is_cascade = endpoint.endpoint_settings.profile_name == "cascade"
    while end_sample is None or sent_samples < end_sample:
        if collector.done():
            await collector
            raise RuntimeError("output stream ended before input finished")
        else:
            pass
        stream_offset_s = sent_samples / SAMPLE_RATE_HZ
        is_armed = end_sample is None and sent_samples >= len(u1_samples)
        chunk_ms = (
            session_settings.armed_chunk_ms if is_armed else session_settings.chunk_ms
        )
        chunk_samples = int(round(chunk_ms / 1000 * SAMPLE_RATE_HZ))
        trigger_times = (
            playback.trigger(armed_at_s, item.t_ms / 1000)
            if is_armed and not is_cascade
            else None
        )
        if trigger_times is not None:
            onset_s, nominal_s, due_s = trigger_times
            inject_sample = max(
                sent_samples, int(round((due_s - origin_s) * SAMPLE_RATE_HZ))
            )
            if (
                inject_sample <= deadline_sample
                and inject_sample < sent_samples + chunk_samples
            ):
                planned_input = np.concatenate(
                    [fit_length(planned_input, inject_sample), u2_samples]
                )
                end_sample = len(planned_input) + int(item.tail_s * SAMPLE_RATE_HZ)
                chunk_samples = int(
                    round(session_settings.chunk_ms / 1000 * SAMPLE_RATE_HZ)
                )
                u2_start_s = inject_sample / SAMPLE_RATE_HZ
                inject_error_ms = (origin_s + u2_start_s - due_s) * 1000
                result.update(
                    onset_s=onset_s - origin_s,
                    trigger_s=due_s - origin_s,
                    deferred_into_pause_ms=(due_s - nominal_s) * 1000,
                    inject_error_ms=inject_error_ms,
                    u2_start_s=u2_start_s,
                    u2_end_s=len(planned_input) / SAMPLE_RATE_HZ,
                )
                trace.record(
                    "inject",
                    onset_s=onset_s,
                    nominal_s=nominal_s,
                    due_s=due_s,
                    at_s=origin_s + u2_start_s,
                    error_ms=inject_error_ms,
                )
            else:
                pass
        else:
            pass
        if end_sample is None and sent_samples >= deadline_sample:
            first_onset_s = playback.first_onset(armed_at_s)
            result.update(
                status="untriggered",
                onset_s=None if first_onset_s is None else first_onset_s - origin_s,
            )
            trace.record("untriggered", first_voiced_s=first_onset_s)
            break
        elif end_sample is not None:
            # note (luojiaxuan): a padded last chunk can cross a model unit boundary.
            chunk_samples = min(chunk_samples, end_sample - sent_samples)
        elif is_armed:
            chunk_samples = min(chunk_samples, deadline_sample - sent_samples)
        else:
            chunk_samples = min(chunk_samples, len(u1_samples) - sent_samples)
        chunk = fit_length(
            planned_input[sent_samples : sent_samples + chunk_samples], chunk_samples
        )
        await asyncio.sleep(
            max(0.0, wall_origin_s + stream_offset_s - event_loop.time())
        )
        if is_cascade and is_armed:
            send_s = trace.now_s()
            if send_s >= deadline_s:
                first_onset_s = playback.first_onset(armed_at_s)
                result.update(
                    status="untriggered",
                    onset_s=None if first_onset_s is None else first_onset_s - origin_s,
                )
                trace.record("untriggered", first_voiced_s=first_onset_s)
                break
            trigger_times = playback.trigger(armed_at_s, item.t_ms / 1000)
            position = None
            if trigger_times is not None:
                onset_s, nominal_s, due_s = trigger_times
                position = playback.next_voiced_position(
                    max(send_s, due_s),
                    min(
                        send_s + chunk_samples / SAMPLE_RATE_HZ,
                        deadline_s,
                    ),
                )
            if position is not None:
                offset_samples = math.ceil(
                    (position[0] - send_s) * SAMPLE_RATE_HZ - 1e-8
                )
                inject_sample = sent_samples + offset_samples
                sample_time_s = send_s + offset_samples / SAMPLE_RATE_HZ
                position = playback.next_voiced_position(
                    sample_time_s, sample_time_s + 1e-9
                )
                if (
                    position is not None
                    and inject_sample < sent_samples + chunk_samples
                    and sample_time_s < deadline_s
                ):
                    planned_input = np.concatenate(
                        [fit_length(planned_input, inject_sample), u2_samples]
                    )
                    end_sample = len(planned_input) + int(item.tail_s * SAMPLE_RATE_HZ)
                    regular_chunk_samples = int(
                        round(session_settings.chunk_ms / 1000 * SAMPLE_RATE_HZ)
                    )
                    if inject_sample < sent_samples + regular_chunk_samples:
                        chunk_samples = regular_chunk_samples
                    chunk_samples = min(chunk_samples, end_sample - sent_samples)
                    u2_start_s = inject_sample / SAMPLE_RATE_HZ
                    inject_error_ms = (sample_time_s - due_s) * 1000
                    result.update(
                        onset_s=onset_s - origin_s,
                        trigger_s=due_s - origin_s,
                        deferred_into_pause_ms=(due_s - nominal_s) * 1000,
                        inject_error_ms=inject_error_ms,
                        u2_start_s=u2_start_s,
                        u2_end_s=len(planned_input) / SAMPLE_RATE_HZ,
                        u2_response_id=position[1],
                        u2_actual_start_s=sample_time_s - origin_s,
                    )
                    trace.record(
                        "inject",
                        onset_s=onset_s,
                        nominal_s=nominal_s,
                        due_s=due_s,
                        at_s=sample_time_s,
                        stream_at_s=origin_s + u2_start_s,
                        error_ms=inject_error_ms,
                        response_id=position[1],
                    )
            if end_sample is None:
                chunk_samples = min(
                    chunk_samples,
                    max(
                        1,
                        math.ceil((deadline_s - send_s) * SAMPLE_RATE_HZ),
                    ),
                )
            chunk = fit_length(
                planned_input[sent_samples : sent_samples + chunk_samples],
                chunk_samples,
            )
        late_s = event_loop.time() - (wall_origin_s + stream_offset_s)
        send_lateness_s.append(late_s)
        await endpoint.send_audio(chunk.astype("<i2").tobytes(), stream_offset_s)
        trace.record(
            "input_chunk",
            seq=chunk_index,
            stream_t_s=stream_offset_s,
            n=chunk_samples,
            late_ms=late_s * 1000,
        )
        sent_samples += chunk_samples
        chunk_index += 1
        if sent_samples == len(u1_samples):
            trace.record("armed", at_s=armed_at_s)
        else:
            pass
    result.update(
        stream_s=sent_samples / SAMPLE_RATE_HZ,
        send_late_ms_p95=float(np.percentile(send_lateness_s, 95)) * 1000,
        send_late_ms_max=max(send_lateness_s) * 1000,
    )
    trace.record("input_end", stream_s=result["stream_s"])
    return fit_length(planned_input, sent_samples), origin_s


def write_audio(
    output_dir: Path,
    input_samples: NDArray[np.int16],
    playback: Playback,
    origin_s: float,
    observation_end_s: float | None = None,
) -> None:
    """What was sent and what the listener heard, on the same clock."""
    nominal_duration_s = len(input_samples) / SAMPLE_RATE_HZ
    output_duration_s = (
        nominal_duration_s
        if observation_end_s is None
        else max(nominal_duration_s, observation_end_s)
    )
    sf.write(output_dir / "input.wav", input_samples, SAMPLE_RATE_HZ, subtype="PCM_16")
    sf.write(
        output_dir / "output.wav",
        playback.render(origin_s, output_duration_s),
        SAMPLE_RATE_HZ,
        subtype="PCM_16",
    )


async def run_item(
    item: Item,
    endpoint: RealtimeEndpoint,
    output_dir: Path,
    session_settings: SessionSettings,
) -> SessionResult:
    """Play the item in one session and write its trace, both tracks and result.json; a failed session gets status error instead of raising."""
    output_dir.mkdir(parents=True, exist_ok=True)
    trace = Trace(output_dir / "trace.jsonl")
    endpoint.wire_recorder = trace.record_wire
    playback = Playback(
        voice_dbfs=session_settings.voice_dbfs,
        gap_tolerance_s=session_settings.gap_tolerance_s,
    )
    result = SessionResult(
        id=item.id,
        set_id=item.set_id,
        version=item.version,
        t_ms=item.t_ms,
        status="running",
    )
    trace.record("header", item=item.to_record())
    heard_ms_by_response: dict[str, float] = {}
    control_events: list[dict[str, JsonValue]] | None = (
        [] if endpoint.endpoint_settings.profile_name == "cascade" else None
    )
    collector: asyncio.Task[None] | None = None
    try:
        await endpoint.open()
        trace.record("session_ready", system=endpoint.describe())
        collector = asyncio.create_task(
            collect_outputs(
                endpoint, playback, trace, heard_ms_by_response, control_events
            )
        )
        input_samples, origin_s = await stream_item(
            item, endpoint, playback, trace, collector, session_settings, result
        )
        observation_end_s = trace.now_s() - origin_s
        if control_events is not None:
            trace.record("observation_end", at_s=observation_end_s)
        await endpoint.finish()
        await endpoint.close()
        await collector
        if control_events is not None:
            close_s = trace.now_s()
            if playback.active_response_id is not None:
                playback.stop_response(playback.active_response_id, close_s)
            result["cascade_diagnostics"] = playback.diagnostics(
                control_events, origin_s
            )
            result["cascade_diagnostics"]["observation_end_s"] = observation_end_s
        result.update(
            status="ok" if result["status"] == "running" else result["status"],
            late_unit_rate=(
                playback.late_packets / playback.packets if playback.packets else None
            ),
            late_output_s=playback.late_s,
            output_packets=playback.packets,
        )
        # note (luojiaxuan): resampling the output here would hold up the input of the sessions running beside this one.
        if control_events is not None:
            await asyncio.to_thread(
                write_audio,
                output_dir,
                input_samples,
                playback,
                origin_s,
                observation_end_s,
            )
        else:
            await asyncio.to_thread(
                write_audio, output_dir, input_samples, playback, origin_s
            )
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if isinstance(exc, ResponseFailure):
            result.update(
                failed_response_id=exc.response_id,
                terminal_status=exc.status,
                terminal_reason=exc.reason,
            )
        trace.record("error", error=result["error"])
    finally:
        try:
            await asyncio.wait_for(endpoint.close(), CLOSE_TIMEOUT_S)
        except Exception as exc:
            logger.warning(f"{item.id}: closing the endpoint raised {exc!r}")
        if collector is not None:
            collector.cancel()
            # note (luojiaxuan): gathering also retrieves an error the collector stored.
            await asyncio.gather(collector, return_exceptions=True)
        else:
            pass
        result["system"] = endpoint.describe()
        result["responses_heard_ms"] = heard_ms_by_response
        (output_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False)
        )
        trace.record("result", **result)
        trace.close()
    return result
