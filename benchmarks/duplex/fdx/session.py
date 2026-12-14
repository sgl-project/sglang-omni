# SPDX-License-Identifier: Apache-2.0
"""Run one item against one endpoint session in real time, closing the loop on its output."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue

from benchmarks.duplex.fdx.endpoints import (
    EndpointAdapter,
    HistoryMode,
    UnsupportedError,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, load_pcm
from benchmarks.duplex.fdx.playback import Playback
from benchmarks.duplex.fdx.trace import Trace

logger = logging.getLogger(__name__)

RunMode = Literal["closed", "open", "stream"]
SessionStatus = Literal["running", "ok", "untriggered", "unsupported", "error"]
CLOSE_TIMEOUT_S = 5


class SessionResult(TypedDict, total=False):
    id: str
    set_id: str
    version: str
    category: str
    mode: RunMode
    t_ms: float
    status: SessionStatus
    history_mode: HistoryMode
    history_turns: int
    reason: str
    error: str
    onset_s: float | None
    trigger_s: float
    deferred_into_pause_ms: float
    inject_s: float
    inject_error_ms: float
    u2_start_s: float | None
    u2_end_s: float
    lead_in: bool
    late_unit_rate: float | None
    late_output_s: float
    output_packets: int
    stream_s: float
    u1_end_s: float
    send_late_ms_p95: float
    send_late_ms_max: float
    replayed: str
    system: dict[str, JsonValue]
    responses_heard_ms: dict[str, float]
    repeat: int


@dataclass(frozen=True, kw_only=True)
class SessionSettings:
    mode: RunMode
    history_mode: HistoryMode
    instructions: str | None
    chunk_ms: float
    armed_chunk_ms: float
    gap_tolerance_s: float
    voice_dbfs: float


def fit_length(samples: NDArray[np.int16], length: int) -> NDArray[np.int16]:
    """Samples cut to length, or padded with silence up to it."""
    padding = np.zeros(max(0, length - len(samples)), np.int16)
    return np.concatenate([samples, padding])[:length]


async def run_item(
    item: Item,
    adapter: EndpointAdapter,
    output_dir: Path,
    session_settings: SessionSettings,
) -> SessionResult:
    """Stream U1, then splice U2 once the system has talked for t_ms (closed mode) or at
    a fixed offset (open mode); input is one continuous stream, silent between them.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    trace = Trace(output_dir / "trace.jsonl")
    adapter.wire_recorder = trace.record_wire
    u1_samples = load_pcm(item.u1)
    u2_samples = load_pcm(item.u2) if item.u2 is not None else None
    lead_in_samples = load_pcm(item.lead_in) if item.lead_in is not None else None
    mode = (
        "stream"
        if session_settings.mode == "stream" or u2_samples is None
        else session_settings.mode
    )
    injected_samples = None
    if u2_samples is not None and lead_in_samples is not None:
        lead_gap = np.zeros(
            int(round(item.lead_gap_ms / 1000 * SAMPLE_RATE_HZ)), np.int16
        )
        injected_samples = np.concatenate([lead_in_samples, lead_gap, u2_samples])
    elif u2_samples is not None:
        injected_samples = u2_samples
    else:
        pass
    planned_input = u1_samples.copy()
    if mode == "open" and item.open_loop_audio is not None:
        planned_input = load_pcm(item.open_loop_audio)
    elif mode == "open":
        u2_offset_s = (
            item.open_loop_u2_s
            if item.open_loop_u2_s is not None
            else len(u1_samples) / SAMPLE_RATE_HZ
        )
        planned_input = np.concatenate(
            [
                fit_length(planned_input, int(round(u2_offset_s * SAMPLE_RATE_HZ))),
                injected_samples,
            ]
        )
    else:
        pass
    playback = Playback(
        voice_dbfs=session_settings.voice_dbfs,
        gap_tolerance_s=session_settings.gap_tolerance_s,
    )
    result = SessionResult(
        id=item.id,
        set_id=item.set_id,
        version=item.version,
        category=item.category,
        mode=mode,
        t_ms=item.t_ms,
        status="running",
        history_mode=session_settings.history_mode,
        history_turns=len(item.history),
    )
    trace.record(
        "header",
        item=item.to_record(),
        mode=mode,
        history_mode=session_settings.history_mode,
        chunk_ms=session_settings.chunk_ms,
        armed_chunk_ms=session_settings.armed_chunk_ms,
        gap_tolerance_s=session_settings.gap_tolerance_s,
        voice_dbfs=session_settings.voice_dbfs,
        clock="time.perf_counter seconds since session trace opened",
    )
    origin_s = None
    heard_ms_by_response: dict[str, float] = {}
    collector = None
    send_lateness_s: list[float] = []

    async def collect_outputs() -> None:
        async for output_event in adapter.outputs():
            now_s = trace.now_s()
            response_id = output_event.response_id
            if output_event.kind == "audio":
                segment = playback.add(
                    now_s,
                    output_event.audio,
                    output_event.sample_rate_hz,
                    response_id,
                    output_event.item_id,
                )
                trace.record(
                    "output_audio",
                    response_id=response_id,
                    play_start_s=segment.start_s,
                    dur_s=len(segment.samples) / segment.sample_rate_hz,
                    rate=segment.sample_rate_hz,
                )
            elif output_event.kind == "text":
                trace.record(
                    "output_text",
                    response_id=response_id,
                    text=output_event.text,
                    **output_event.trace_fields,
                )
            elif output_event.kind == "cancel" and response_id in heard_ms_by_response:
                # note (Junnan Li): speech_started and response.done both cancel a response.
                trace.record("output_cancel_repeat", response_id=response_id)
            elif output_event.kind == "cancel":
                dropped_s = playback.cancel(now_s)
                heard_segments = [
                    segment
                    for segment in playback.segments
                    if segment.response_id == response_id and segment.start_s < now_s
                ]
                heard_ms_by_response[response_id] = (
                    sum(
                        min(segment.end_s, now_s) - segment.start_s
                        for segment in heard_segments
                    )
                    * 1000
                )
                # note (luojiaxuan): a response may hold several items; truncate the playing one.
                cut_item_id = (
                    heard_segments[-1].item_id
                    if heard_segments and heard_segments[-1].item_id
                    else output_event.item_id
                )
                item_heard_ms = (
                    sum(
                        min(segment.end_s, now_s) - segment.start_s
                        for segment in heard_segments
                        if segment.item_id == cut_item_id
                    )
                    * 1000
                    if cut_item_id
                    else heard_ms_by_response[response_id]
                )
                trace.record(
                    "output_cancel",
                    response_id=response_id,
                    item_id=cut_item_id,
                    dropped_s=dropped_s,
                    heard_ms=heard_ms_by_response[response_id],
                    item_heard_ms=item_heard_ms,
                )
                await adapter.report_heard(response_id, cut_item_id, item_heard_ms)
            else:
                trace.record("output_end", response_id=response_id)

    try:
        try:
            await adapter.open(
                instructions=session_settings.instructions,
                history=item.history,
                history_mode=session_settings.history_mode,
            )
        except UnsupportedError as exc:
            result.update(status="unsupported", reason=str(exc))
            trace.record("unsupported", reason=str(exc))
            return result
        trace.record("session_ready", system=adapter.describe())
        collector = asyncio.create_task(collect_outputs())
        event_loop = asyncio.get_running_loop()
        sent_samples = 0
        chunk_index = 0
        armed_at_s = None
        deadline_s = None
        is_injected = False
        tail_samples = int(item.tail_s * SAMPLE_RATE_HZ)
        end_sample = len(planned_input) + tail_samples if mode != "closed" else None
        wall_origin_s = None
        while True:
            if collector.done():
                await collector
                raise RuntimeError("output stream ended before input finished")
            else:
                pass
            stream_offset_s = sent_samples / SAMPLE_RATE_HZ
            is_waiting = mode == "closed" and not is_injected
            if is_waiting and armed_at_s is None and sent_samples >= len(u1_samples):
                armed_at_s = origin_s + len(u1_samples) / SAMPLE_RATE_HZ
                deadline_s = armed_at_s + item.onset_timeout_s
                trace.record("armed", at_s=armed_at_s)
            else:
                pass
            trigger_times = (
                playback.trigger(armed_at_s, item.t_ms / 1000)
                if is_waiting and armed_at_s is not None
                else None
            )
            if trigger_times is not None:
                onset_s, nominal_s, due_s = trigger_times
                inject_sample = max(
                    sent_samples, int(round((due_s - origin_s) * SAMPLE_RATE_HZ))
                )
                chunk_end_sample = sent_samples + int(
                    round(session_settings.armed_chunk_ms / 1000 * SAMPLE_RATE_HZ)
                )
                if inject_sample < chunk_end_sample:
                    planned_input = np.concatenate(
                        [fit_length(planned_input, inject_sample), injected_samples]
                    )
                    is_injected = True
                    inject_at_s = origin_s + inject_sample / SAMPLE_RATE_HZ
                    lead_in_s = (
                        len(injected_samples) - len(u2_samples)
                    ) / SAMPLE_RATE_HZ
                    u2_at_s = inject_at_s + lead_in_s
                    end_sample = len(planned_input) + tail_samples
                    result.update(
                        onset_s=onset_s - origin_s,
                        trigger_s=due_s - origin_s,
                        deferred_into_pause_ms=(due_s - nominal_s) * 1000,
                        inject_s=inject_at_s - origin_s,
                        inject_error_ms=(inject_at_s - due_s) * 1000,
                        u2_start_s=u2_at_s - origin_s,
                        u2_end_s=len(planned_input) / SAMPLE_RATE_HZ,
                        lead_in=lead_in_samples is not None,
                    )
                    trace.record(
                        "inject",
                        onset_s=onset_s,
                        nominal_s=nominal_s,
                        due_s=due_s,
                        at_s=inject_at_s,
                        error_ms=(inject_at_s - due_s) * 1000,
                        sample=inject_sample,
                        lead_in_s=lead_in_s,
                    )
                else:
                    pass
            elif (
                is_waiting
                and armed_at_s is not None
                and origin_s + stream_offset_s >= deadline_s
            ):
                first_onset_s = playback.first_onset(armed_at_s)
                result.update(
                    status="untriggered",
                    onset_s=None if first_onset_s is None else first_onset_s - origin_s,
                )
                trace.record(
                    "untriggered",
                    waited_s=item.onset_timeout_s,
                    first_voiced_s=first_onset_s,
                )
                break
            else:
                pass
            if end_sample is not None and sent_samples >= end_sample:
                break
            else:
                pass
            current_chunk_ms = (
                session_settings.armed_chunk_ms
                if mode == "closed" and armed_at_s is not None and not is_injected
                else session_settings.chunk_ms
            )
            chunk_samples = int(round(current_chunk_ms / 1000 * SAMPLE_RATE_HZ))
            if end_sample is not None:
                # note (luojiaxuan): a padded last chunk can cross a model unit boundary.
                chunk_samples = min(chunk_samples, end_sample - sent_samples)
            else:
                pass
            chunk = fit_length(
                planned_input[sent_samples : sent_samples + chunk_samples],
                chunk_samples,
            )
            if wall_origin_s is None:
                wall_origin_s = event_loop.time()
                origin_s = trace.now_s()
                trace.record("stream_origin", origin_s=origin_s)
            else:
                await asyncio.sleep(
                    max(0.0, wall_origin_s + stream_offset_s - event_loop.time())
                )
            late_s = event_loop.time() - (wall_origin_s + stream_offset_s)
            send_lateness_s.append(late_s)
            await adapter.send_audio(chunk.astype("<i2").tobytes(), stream_offset_s)
            trace.record(
                "input_chunk",
                seq=chunk_index,
                stream_t_s=stream_offset_s,
                n=chunk_samples,
                late_ms=late_s * 1000,
                voiced=bool(np.any(chunk)),
            )
            sent_samples += chunk_samples
            chunk_index += 1
        input_audio = fit_length(planned_input, sent_samples)
        trace.record("input_end", stream_s=sent_samples / SAMPLE_RATE_HZ)
        await adapter.finish()
        await adapter.close()
        await collector
        if result["status"] == "running":
            result["status"] = "ok"
        else:
            pass
        result.update(
            late_unit_rate=(
                playback.late_packets / playback.packets if playback.packets else None
            ),
            late_output_s=playback.late_s,
            output_packets=playback.packets,
            stream_s=sent_samples / SAMPLE_RATE_HZ,
            u1_end_s=len(u1_samples) / SAMPLE_RATE_HZ,
            send_late_ms_p95=(
                float(np.percentile(send_lateness_s, 95)) if send_lateness_s else 0
            )
            * 1000,
            send_late_ms_max=max(send_lateness_s, default=0) * 1000,
        )
        if mode == "open" and item.open_loop_audio is not None:
            result.update(
                u2_start_s=item.open_loop_u2_s, replayed=str(item.open_loop_audio)
            )
        elif mode == "open":
            inject_sample = len(planned_input) - len(injected_samples)
            lead_in_sample_count = len(injected_samples) - len(u2_samples)
            result.update(
                inject_s=inject_sample / SAMPLE_RATE_HZ,
                u2_start_s=(inject_sample + lead_in_sample_count) / SAMPLE_RATE_HZ,
                u2_end_s=len(planned_input) / SAMPLE_RATE_HZ,
                lead_in=lead_in_samples is not None,
            )
        else:
            pass
        sf.write(
            output_dir / "input.wav", input_audio, SAMPLE_RATE_HZ, subtype="PCM_16"
        )
        sf.write(
            output_dir / "output.wav",
            playback.render(origin_s, sent_samples / SAMPLE_RATE_HZ),
            SAMPLE_RATE_HZ,
            subtype="PCM_16",
        )
    except Exception as exc:
        # note (luojiaxuan): a failed session is recorded as status error; the run goes on.
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        trace.record("error", error=result["error"])
    finally:
        try:
            await asyncio.wait_for(adapter.close(), CLOSE_TIMEOUT_S)
        except Exception as exc:
            logger.warning(f"{item.id}: closing the endpoint raised {exc!r}")
        if collector is not None:
            collector.cancel()
            # note (Junnan Li): gathering also retrieves an error the collector stored.
            await asyncio.gather(collector, return_exceptions=True)
        else:
            pass
        result["system"] = adapter.describe()
        result["responses_heard_ms"] = heard_ms_by_response
        (output_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str)
        )
        trace.record(
            "result",
            **{name: value for name, value in result.items() if name != "system"},
        )
        trace.close()
    return result
