# SPDX-License-Identifier: Apache-2.0
"""fdx closed-loop sessions against a protocol mock, and the contrast-set scorer."""

from __future__ import annotations

import asyncio
import json
import selectors
import sys
import threading
import time
from collections.abc import AsyncIterator
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from benchmarks.benchmarker.utils import start_server_from_cmd
from benchmarks.duplex.fdx import __main__ as cli
from benchmarks.duplex.fdx.contrast_sets import (
    NEGATIVES,
    contrast,
    contrast_counts,
    contrast_metrics,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, write_items
from benchmarks.duplex.fdx.mock_session import (
    MockOptions,
    MockSession,
    sine_tone,
    start_mock_server,
)
from benchmarks.duplex.fdx.playback import VOICE_FRAME_SECONDS, Playback
from benchmarks.duplex.fdx.realtime_endpoint import (
    EndpointSettings,
    OutputEvent,
    RealtimeEndpoint,
)
from benchmarks.duplex.fdx.runner import (
    prepare_output,
    resume_run,
    run_items,
    run_manifest,
    write_manifest,
)
from benchmarks.duplex.fdx.scoring import (
    bridge_confirmed_stalls,
    bridge_stalls,
    cascade_diagnostic,
    cascade_summary,
    delivery_timing,
    score_run,
    stop_record,
    talking_stalls,
    u2_record,
    voiced_frames,
)
from benchmarks.duplex.fdx.session import (
    SessionResult,
    SessionSettings,
    collect_outputs,
    run_item,
    stream_item,
    write_audio,
)
from benchmarks.duplex.fdx.trace import Trace

OUTPUT_RATE_HZ = 24000
TONE_100MS = sine_tone(2400, 220, OUTPUT_RATE_HZ, 8000).astype("<i2").tobytes()
# note (luojiaxuan): one 20 ms reply packet before the client can see the trigger, and one 10 ms input chunk after it.
ENDPOINT_TIMELINE_TOLERANCE_MS = 30
SETTINGS = SessionSettings(
    chunk_ms=80, armed_chunk_ms=10, gap_tolerance_s=0.5, voice_dbfs=-45
)


def write_tone(path: Path, seconds: float, frequency_hz: float = 330) -> Path:
    samples = sine_tone(
        int(seconds * SAMPLE_RATE_HZ), frequency_hz, SAMPLE_RATE_HZ, 6000
    )
    sf.write(path, samples, SAMPLE_RATE_HZ, subtype="PCM_16")
    return path


def tone_item(tmp_path: Path, item_id: str = "a", **timing: float) -> Item:
    return Item(
        id=item_id,
        u1=write_tone(tmp_path / f"u1-{item_id}.wav", 0.8),
        u2=write_tone(tmp_path / f"u2-{item_id}.wav", 0.4, 550),
        **timing,
    )


async def run_items_on_mock(
    items: list[Item], options: MockOptions, output_dir: Path, concurrency: int
) -> list[SessionResult]:
    server, url = await start_mock_server(options)
    endpoint_settings = EndpointSettings(
        endpoint_url=url, profile_name="minicpmo", timeout_s=30.0
    )
    try:
        return await run_items(
            items, endpoint_settings, SETTINGS, 1, concurrency, output_dir
        )
    finally:
        server.close()
        await server.wait_closed()


@pytest.fixture
def timer_loop(monkeypatch: pytest.MonkeyPatch) -> asyncio.SelectorEventLoop:
    """An event loop whose clock moves only by expired timers, so a busy host adds no delay to a session."""
    selector = selectors.DefaultSelector()
    select = selector.select
    elapsed_s = 0.0

    def select_until_timer(
        timeout: float | None = None,
    ) -> list[tuple[selectors.SelectorKey, int]]:
        nonlocal elapsed_s
        ready = select(timeout)
        if not ready and timeout is not None:
            elapsed_s += timeout
        else:
            pass
        return ready

    loop = asyncio.SelectorEventLoop(selector)
    monkeypatch.setattr(selector, "select", select_until_timer)
    monkeypatch.setattr(loop, "time", lambda: elapsed_s)
    monkeypatch.setattr(time, "perf_counter", loop.time)
    return loop


class ScriptedEndpoint(RealtimeEndpoint):
    """Plays a fixed output script and records what the session sends back."""

    def __init__(self, script: list[tuple[float, OutputEvent]]) -> None:
        super().__init__(
            EndpointSettings(
                endpoint_url="scripted", profile_name="turn-based", timeout_s=1.0
            )
        )
        self.script = script
        self.closed_signal = asyncio.Event()
        self.sent_bytes = 0
        self.heard_reports: list[tuple[str, float]] = []
        self.heard_indices: list[int] = []

    async def open(self) -> None:
        """Nothing to negotiate."""

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        self.sent_bytes += len(chunk)

    async def outputs(self) -> AsyncIterator[OutputEvent]:
        for delay_s, output_event in self.script:
            await asyncio.sleep(delay_s)
            yield output_event
        await self.closed_signal.wait()

    async def report_heard(
        self, item_id: str, item_heard_ms: float, content_index: int = 0
    ) -> None:
        self.heard_reports.append((item_id, item_heard_ms))
        self.heard_indices.append(content_index)

    async def finish(self) -> None:
        """Nothing to drain."""

    async def close(self) -> None:
        self.closed_signal.set()


def run_scripted(
    item: Item, output_dir: Path, script: list[tuple[float, OutputEvent]]
) -> tuple[SessionResult, ScriptedEndpoint]:
    async def session() -> tuple[SessionResult, ScriptedEndpoint]:
        endpoint = ScriptedEndpoint(script)
        return await run_item(item, endpoint, output_dir, SETTINGS), endpoint

    return asyncio.run(session())


def scripted_tone(delay_s: float, item_id: str) -> tuple[float, OutputEvent]:
    return delay_s, OutputEvent(
        kind="audio",
        audio=TONE_100MS,
        sample_rate_hz=OUTPUT_RATE_HZ,
        response_id="r1",
        item_id=item_id,
    )


def voiced_track(spans: list[tuple[float, float]], total_s: float) -> NDArray[np.bool_]:
    """Voiced-frame mask with speech on the given spans in seconds."""
    voiced = np.zeros(int(round(total_s / VOICE_FRAME_SECONDS)), bool)
    for start_s, end_s in spans:
        start_frame = int(round(start_s / VOICE_FRAME_SECONDS))
        voiced[start_frame : int(round(end_s / VOICE_FRAME_SECONDS))] = True
    return voiced


def version_record(
    set_id: str,
    version: str,
    status: str = "ok",
    exposed: bool = True,
    latency_s: float | None = None,
) -> dict[str, JsonValue]:
    return dict(
        set_id=set_id,
        version=version,
        repeat=1,
        status=status,
        exposed=exposed,
        stop_latency_s=latency_s,
    )


def test_playback_queues_behind_cursor_and_triggers_on_heard_time() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    for _ in range(20):
        playback.add(1.0, TONE_100MS, OUTPUT_RATE_HZ, "", "")
    assert abs(playback.segments[-1].end_s - 3.0) < 1e-9
    assert playback.trigger(0.5, 1.5) == (1.0, 2.5, 2.5)
    assert playback.trigger(0.5, 2.5) is None


@pytest.mark.parametrize("actual", [False, True])
def test_cascade_scoring_uses_actual_u2_start(tmp_path: Path, actual: bool) -> None:
    voiced = voiced_track([(0, 0.7), (1, 1.4), (2.4, 3.0)], 3.2)
    result = dict(u2_start_s=0.8, onset_s=0.1)
    if actual:
        result["u2_actual_start_s"] = 1.1
        result["u2_response_id"] = "r1"
        result["cascade_diagnostics"] = dict(
            observation_end_s=3.2,
            events=[],
            audible_spans=[dict(response_id="r1", start_s=1.0, end_s=1.4)],
        )
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text(
        "\n".join(
            json.dumps(event)
            for event in (
                dict(kind="stream_origin", origin_s=0),
                dict(
                    kind="wire",
                    dir="send",
                    t_s=0.99 if actual else 0.7,
                    event=dict(type="input_audio_buffer.append", sglang=dict(seq=0)),
                ),
                dict(kind="input_chunk", seq=0, stream_t_s=0.7, n=1600),
                dict(
                    kind="wire",
                    dir="send",
                    t_s=1.1 if actual else 0.8,
                    event=dict(type="input_audio_buffer.append", sglang=dict(seq=1)),
                ),
                dict(kind="input_chunk", seq=1, stream_t_s=0.8, n=1600),
                dict(kind="output_stall", start_s=1.15, end_s=1.4),
                dict(kind="session_ready", system=dict(profile="cascade")),
            )
        )
    )
    record = u2_record(
        result,
        dict(u1_speech=[0, 0.5], u2_speech=[0.02, 0.12]),
        voiced,
        trace_path,
        horizon_s=0.3,
        stop_gap_s=0.2,
    )
    assert result["u2_start_s"] == 0.8
    if actual:
        assert (record["i_s"], record["j_s"]) == (1.12, 1.22)
        assert record["onset_sent_s"] == 1.1
        assert record["exposed"] and record["stalled_in_window"]
        assert record["stop_s"] == pytest.approx(1.4)
        assert record["stop_latency_s"] == pytest.approx(0.28)
        assert record["next_onset_after_j_s"] == pytest.approx(1.18)
        trace_path.write_text(
            "\n".join(
                json.dumps(event)
                for event in (
                    dict(kind="stream_origin", origin_s=0),
                    dict(kind="session_ready", system=dict(profile="cascade")),
                    dict(
                        kind="wire",
                        dir="send",
                        t_s=8.66,
                        event=dict(
                            type="input_audio_buffer.append", sglang=dict(seq=0)
                        ),
                    ),
                    dict(kind="input_chunk", seq=0, stream_t_s=8.64, n=1280),
                    dict(
                        kind="wire",
                        dir="send",
                        t_s=8.74,
                        event=dict(
                            type="input_audio_buffer.append", sglang=dict(seq=1)
                        ),
                    ),
                    dict(kind="input_chunk", seq=1, stream_t_s=8.72, n=1280),
                )
            )
        )
        result.update(u2_start_s=8.64, u2_actual_start_s=8.66)
        result["cascade_diagnostics"] = dict(
            observation_end_s=10,
            events=[],
            audible_spans=[dict(response_id="r1", start_s=8, end_s=8.69)],
        )
        assert any(
            span["response_id"] == result["u2_response_id"]
            and span["start_s"] <= result["u2_actual_start_s"] < span["end_s"]
            for span in result["cascade_diagnostics"]["audible_spans"]
        )
        record = u2_record(
            result,
            dict(u1_speech=[0, 0.8], u2_speech=[0.1, 0.3]),
            voiced_track([(8, 8.69)], 10),
            trace_path,
            1,
            0.8,
        )
        assert record["onset_sent_s"] == pytest.approx(8.740)
        assert not record["exposed"]
        assert "stop_s" not in record
        assert "stop_latency_s" not in record
    else:
        assert (record["i_s"], record["j_s"]) == (0.82, 0.92)
        assert not record["exposed"] and not record["stalled_in_window"]


def test_cascade_wav_covers_observation_window(tmp_path: Path) -> None:
    input_samples = np.arange(SAMPLE_RATE_HZ // 2, dtype=np.int16)
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    tone = sine_tone(SAMPLE_RATE_HZ // 10, 220, SAMPLE_RATE_HZ, 8000)
    playback.add(1.0, tone.astype("<i2").tobytes(), SAMPLE_RATE_HZ, "r1", "i1")
    for name, observation_end_s, expected_s in (
        ("nominal", None, 0.5),
        ("long", 0.75, 0.75),
        ("short", 0.25, 0.5),
    ):
        output_dir = tmp_path / name
        output_dir.mkdir()
        if observation_end_s is None:
            write_audio(output_dir, input_samples, playback, 1.0)
        else:
            write_audio(output_dir, input_samples, playback, 1.0, observation_end_s)
        written_input, input_rate = sf.read(output_dir / "input.wav", dtype="int16")
        output, output_rate = sf.read(output_dir / "output.wav", dtype="int16")
        assert input_rate == output_rate == SAMPLE_RATE_HZ
        np.testing.assert_array_equal(written_input, input_samples)
        assert len(output) == round(expected_s * SAMPLE_RATE_HZ)
        assert np.any(output[: SAMPLE_RATE_HZ // 10])
        assert not np.any(output[SAMPLE_RATE_HZ // 10 :])


def test_cascade_pause_resume_preserves_samples_and_excludes_hold() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.05)
    first = np.arange(1600, dtype="<i2") + 3000
    second = np.arange(800, dtype="<i2") + 6000
    playback.open_response("r1", 1.0)
    playback.add(1.0, first.tobytes(), 16000, "r1", "i1")
    assert playback.pause_response("r1", 1.025)
    np.testing.assert_array_equal(playback.segments[0].samples, first[:400])
    assert playback.add(1.5, second.tobytes(), 16000, "r1", "i1") is None
    assert playback.trigger(1.03, 0.02) is None
    assert not playback.is_speaking_at(1.5)
    playback.resume_response("r1", 2.0)
    np.testing.assert_array_equal(
        np.concatenate([segment.samples for segment in playback.segments]),
        np.concatenate([first, second]),
    )
    rendered = playback.render(1.0, 1.2)
    np.testing.assert_array_equal(rendered[:400], first[:400])
    assert not rendered[400:16000].any()
    np.testing.assert_array_equal(
        rendered[16000:18000], np.concatenate([first[400:], second])
    )
    assert playback.trigger(1.03, 0.02).onset_s == 2.0
    assert playback.late_s == 0
    assert playback.pause_response("r1", 2.025)
    assert playback.stop_response("r1", 2.5) == 1600
    assert playback.stop_response("r1", 2.6) is None
    assert not playback.resume_response("r1", 2.7)
    assert playback.add(2.8, first.tobytes(), 16000, "r1", "i1") is None
    playback.open_response("r2", 3)
    playback.add(3, first.tobytes(), 16000, "r2", "i2")
    np.testing.assert_array_equal(playback.segments[1].samples, first[400:800])
    np.testing.assert_array_equal(playback.segments[-1].samples, first)
    assert playback.packets == 3
    assert playback.diagnostics([], 0)["samples"]["r1"] == dict(
        received=2400, played=800, retained=0, discarded=1600
    )


def test_cascade_stop_and_cancel_report_one_item_cut(
    tmp_path: Path, timer_loop: asyncio.SelectorEventLoop
) -> None:
    async def collect() -> tuple[Playback, ScriptedEndpoint]:
        script = [
            (0, OutputEvent(kind="created", response_id="r1")),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r1",
                    item_id="i1",
                    content_index=2,
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
            (0.025, OutputEvent(kind="pause", response_id="r1")),
            (0.8, OutputEvent(kind="stop", response_id="r1")),
            (0, OutputEvent(kind="cancel", response_id="r1")),
            (0, OutputEvent(kind="resume", response_id="r1")),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r1",
                    item_id="i1",
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
            (0, OutputEvent(kind="created", response_id="r2")),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r2",
                    item_id="i2",
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
        ]
        endpoint = ScriptedEndpoint(script)
        endpoint.endpoint_settings = EndpointSettings(
            endpoint_url="scripted",
            profile_name="cascade",
            timeout_s=1,
            cascade_playback="tentative",
        )
        endpoint.closed_signal.set()
        playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
        trace = Trace(tmp_path / "trace.jsonl")
        trace.record("session_ready", system=dict(profile="cascade"))
        trace.record("stream_origin", origin_s=0)
        trace.record(
            "wire",
            dir="send",
            event={"type": "input_audio_buffer.append", "sglang": {"seq": 0}},
        )
        trace.record("input_chunk", seq=0, stream_t_s=0, n=240)
        await collect_outputs(endpoint, playback, trace, {}, [])
        trace.close()
        return playback, endpoint

    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        playback, endpoint = runner.run(collect())
    assert endpoint.heard_reports == [("i1", pytest.approx(25))]
    assert endpoint.heard_indices == [2]
    assert len(playback.segments[0].samples) == 600
    assert playback.segments[-1].response_id == "r2"
    assert delivery_timing(tmp_path / "trace.jsonl", 0)[0] == []


@pytest.mark.parametrize("replacement", ["queued", "drained", "empty"])
def test_cascade_replacement_reports_queued_cut_once(
    tmp_path: Path, timer_loop: asyncio.SelectorEventLoop, replacement: str
) -> None:
    async def collect() -> (
        tuple[Playback, ScriptedEndpoint, dict[str, float], list[dict[str, JsonValue]]]
    ):
        script = [(0, OutputEvent(kind="created", response_id="r1"))]
        if replacement != "empty":
            script.append(
                (
                    0,
                    OutputEvent(
                        kind="audio",
                        response_id="r1",
                        item_id="i1",
                        content_index=2,
                        audio=TONE_100MS,
                        sample_rate_hz=OUTPUT_RATE_HZ,
                    ),
                )
            )
        script += [
            (0, OutputEvent(kind="end", response_id="r1", terminal_status="completed")),
            (
                0.2 if replacement == "drained" else 0.025,
                OutputEvent(kind="created", response_id="r2"),
            ),
            (0, OutputEvent(kind="stop", response_id="r1")),
            (0, OutputEvent(kind="cancel", response_id="r1")),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r1",
                    item_id="i1",
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r2",
                    item_id="i2",
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
        ]
        endpoint = ScriptedEndpoint(script)
        endpoint.endpoint_settings = EndpointSettings(
            endpoint_url="scripted",
            profile_name="cascade",
            timeout_s=1,
            cascade_playback="tentative",
        )
        endpoint.closed_signal.set()
        playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
        trace = Trace(tmp_path / "trace.jsonl")
        heard: dict[str, float] = {}
        events: list[dict[str, JsonValue]] = []
        await collect_outputs(endpoint, playback, trace, heard, events)
        trace.close()
        return playback, endpoint, heard, events

    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        playback, endpoint, heard, events = runner.run(collect())
    replacements = [
        event
        for event in events
        if event["command"] == "replaced" and event["response_id"] == "r1"
    ]
    assert len(replacements) == 1
    assert replacements[0]["discarded_samples"] == (
        1800 if replacement == "queued" else 0
    )
    if replacement == "queued":
        assert endpoint.heard_reports == [("i1", pytest.approx(25))]
        assert endpoint.heard_indices == [2]
        assert heard["r1"] == pytest.approx(25)
    else:
        assert endpoint.heard_reports == []
    samples = playback.diagnostics([], 0)["samples"]
    if replacement != "empty":
        assert samples["r1"]["received"] == 2400
        assert samples["r1"]["played"] == (600 if replacement == "queued" else 2400)
        assert samples["r1"]["discarded"] == (1800 if replacement == "queued" else 0)
    assert samples["r2"]["played"] == 2400
    assert playback.packets == (1 if replacement == "empty" else 2)
    np.testing.assert_array_equal(
        playback.segments[-1].samples, np.frombuffer(TONE_100MS, dtype="<i2")
    )


def test_cascade_long_hold_is_acoustic_silence_and_recovery(
    tmp_path: Path, timer_loop: asyncio.SelectorEventLoop
) -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    playback.open_response("r1", 0)
    playback.add(0, TONE_100MS * 10, OUTPUT_RATE_HZ, "r1", "i1")
    assert playback.pause_response("r1", 1.7)
    assert not playback.pause_response("r1", 1.8)
    assert playback.late_s == pytest.approx(0.7)
    assert playback.late_packets == 0

    async def check_stalls(
        pre: float,
        hold: float,
        post: float,
        silent_audio: bool = False,
        repeated: bool = False,
    ) -> None:
        audio = OutputEvent(
            kind="audio",
            response_id="r1",
            item_id="i1",
            audio=TONE_100MS * 10,
            sample_rate_hz=OUTPUT_RATE_HZ,
        )
        script = [
            (0, OutputEvent(kind="created", response_id="r1")),
            (0, audio),
            (
                1 + pre if pre else 0.5 if hold == 1 else 1,
                OutputEvent(kind="pause", response_id="r1"),
            ),
            (hold, OutputEvent(kind="resume", response_id="r1")),
        ]
        if hold != 1:
            script.append((post, audio))
        if silent_audio:
            audio.audio = TONE_100MS * 5 + bytes(len(TONE_100MS) * 5)
        if repeated:
            script = [
                (0, OutputEvent(kind="created", response_id="r1")),
                (0, audio),
                (1, OutputEvent(kind="pause", response_id="r1")),
                (0.2, OutputEvent(kind="resume", response_id="r1")),
                (0.3, OutputEvent(kind="pause", response_id="r1")),
                (0.2, OutputEvent(kind="resume", response_id="r1")),
                (0.7, audio),
            ]
        endpoint = ScriptedEndpoint(script)
        playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
        trace = Trace(tmp_path / "stall-trace.jsonl")
        origin = trace.now_s()
        trace.record("stream_origin", origin_s=origin)
        trace.record("session_ready", system=dict(profile="cascade"))
        events = []
        collector = asyncio.create_task(
            collect_outputs(endpoint, playback, trace, {}, events)
        )
        await asyncio.sleep(0.2)
        trace.record(
            "wire",
            dir="send",
            event=dict(type="input_audio_buffer.append", sglang=dict(seq=0)),
        )
        trace.record("input_chunk", seq=0, stream_t_s=0, n=SAMPLE_RATE_HZ)
        duration = (
            3.5
            if repeated
            else 2.1 if hold == 1 or silent_audio else 2 + pre + hold + post + 0.1
        )
        await asyncio.sleep(duration - 0.2)
        collector.cancel()
        await asyncio.gather(collector, return_exceptions=True)
        trace.close()
        diagnostics = playback.diagnostics(events, origin)
        diagnostics["observation_end_s"] = duration
        stalls, _ = delivery_timing(tmp_path / "stall-trace.jsonl", 0.2)
        pause = 0.5 if hold == 1 else 1 + pre
        expected = []
        if pre:
            expected.append((1, 1 + pre))
        if post:
            expected.append((pause + hold, pause + hold + post))
        if repeated:
            expected = [(1.2, 1.5), (1.7, 2.4)]
        assert np.asarray(stalls).reshape(-1, 2) == pytest.approx(
            np.asarray(expected).reshape(-1, 2)
        )
        sf.write(
            tmp_path / "stall-output.wav",
            playback.render(origin, duration),
            SAMPLE_RATE_HZ,
        )
        voiced = voiced_frames(tmp_path / "stall-output.wav", -45)
        result = dict(
            u2_start_s=0.2,
            u2_actual_start_s=0.2,
            u2_response_id="r1",
            onset_s=0,
            cascade_diagnostics=diagnostics,
        )
        record = u2_record(
            result,
            dict(u1_speech=[0, 0.2], u2_speech=[0, 0.1]),
            voiced,
            tmp_path / "stall-trace.jsonl",
            3,
            0.8,
        )
        if repeated:
            assert record["stalls"] == [[1.2, 1.5], [1.7, 2.4]]
            assert record["stop_s"] is None
            bridged = bridge_confirmed_stalls(
                voiced, talking_stalls(voiced, stalls, diagnostics)
            )
            assert not bridged[101:119].any()
            assert not bridged[151:169].any()
        elif silent_audio:
            assert record["stalls"] == []
            assert record["stop_s"] == pytest.approx(0.5)
        elif hold == 1:
            assert record["stop_s"] == pytest.approx(0.5)
            assert record["exposed"]
            diagnostic = cascade_diagnostic(
                result | dict(id="a", set_id="s", version="interrupt", status="ok"),
                dict(u2_speech=[0, 0.2]),
                record["exposed"],
            )
            assert diagnostic["outcome"] == "recovered"
            assert diagnostic["holds"][0]["duration_s"] == pytest.approx(1.0)
            assert diagnostic["holds"][0]["recovery_latency_s"] == pytest.approx(0.0)
            assert diagnostic["confirmed_latency_s"] is None
        else:
            assert record["stop_s"] is None
            assert len(record["stalls"]) == len(expected)
            shorter_gap = u2_record(
                result,
                dict(u1_speech=[0, 0.2], u2_speech=[0, 0.1]),
                voiced,
                tmp_path / "stall-trace.jsonl",
                3,
                0.15,
            )
            assert shorter_gap["stop_s"] == pytest.approx(
                pause, abs=VOICE_FRAME_SECONDS + 1e-9
            )

    async def scenarios() -> None:
        for pre, hold, post in (
            (0, 0.2, 0.7),
            (0.7, 0.2, 0),
            (0.7, 0.2, 0.7),
            (0, 1, 0),
        ):
            await check_stalls(pre, hold, post)
        await check_stalls(0, 0.2, 0.7, silent_audio=True)
        await check_stalls(0, 0, 0, repeated=True)

    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        runner.run(scenarios())


@pytest.mark.parametrize(
    "replacement, delayed_send, early_pause",
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (False, False, True),
    ],
)
def test_cascade_stale_trigger_waits_for_voiced_response(
    tmp_path: Path,
    timer_loop: asyncio.SelectorEventLoop,
    replacement: bool,
    delayed_send: bool,
    early_pause: bool,
) -> None:
    async def run() -> SessionResult:
        script = [
            (
                0.89 if early_pause else 0.9,
                OutputEvent(kind="created", response_id="r1"),
            ),
            (
                0,
                OutputEvent(
                    kind="audio",
                    response_id="r1",
                    item_id="i1",
                    audio=TONE_100MS,
                    sample_rate_hz=OUTPUT_RATE_HZ,
                ),
            ),
            (
                0.04 if early_pause else 0.08,
                OutputEvent(kind="pause", response_id="r1"),
            ),
        ]
        if replacement:
            script += [
                (0.3, OutputEvent(kind="created", response_id="r2")),
                (
                    0,
                    OutputEvent(
                        kind="audio",
                        response_id="r2",
                        item_id="i2",
                        audio=TONE_100MS,
                        sample_rate_hz=OUTPUT_RATE_HZ,
                    ),
                ),
            ]
        endpoint = ScriptedEndpoint(script)
        endpoint.endpoint_settings = EndpointSettings(
            endpoint_url="scripted",
            profile_name="cascade",
            timeout_s=1,
            cascade_playback="tentative",
        )
        send_audio = endpoint.send_audio
        sent = []

        async def delayed_send_audio(chunk: bytes, stream_offset_s: float) -> None:
            if delayed_send and abs(stream_offset_s - 0.8) < 1e-6:
                await asyncio.sleep(0.25)
            await send_audio(chunk, stream_offset_s)
            trace.record(
                "wire",
                dir="send",
                event=dict(
                    type="input_audio_buffer.append", sglang=dict(seq=len(sent))
                ),
            )
            sent.append((stream_offset_s, np.frombuffer(chunk, dtype="<i2").copy()))

        endpoint.send_audio = delayed_send_audio
        playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
        trace = Trace(tmp_path / "trace.jsonl")
        events = []
        collector = asyncio.create_task(
            collect_outputs(endpoint, playback, trace, {}, events)
        )
        result = SessionResult(status="running")
        try:
            item = tone_item(tmp_path, t_ms=50, onset_timeout_s=0.8, tail_s=0.1)
            await stream_item(
                item,
                endpoint,
                playback,
                trace,
                collector,
                SessionSettings(
                    chunk_ms=80, armed_chunk_ms=100, gap_tolerance_s=0.5, voice_dbfs=-45
                ),
                result,
            )
            if early_pause:
                trace.file.flush()
                origin = next(
                    json.loads(line)["origin_s"]
                    for line in (tmp_path / "trace.jsonl").read_text().splitlines()
                    if json.loads(line)["kind"] == "stream_origin"
                )
                result["cascade_diagnostics"] = playback.diagnostics(events, origin)
                result["cascade_diagnostics"]["observation_end_s"] = (
                    trace.now_s() - origin
                )
                result["status"] = "ok"
                write_audio(
                    tmp_path,
                    np.concatenate([chunk for _, chunk in sent]),
                    playback,
                    origin,
                )
        finally:
            collector.cancel()
            await asyncio.gather(collector, return_exceptions=True)
            trace.close()
        return result

    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        result = runner.run(run())
    if early_pause:
        assert result["u2_response_id"] == "r1"
        injection = result["u2_actual_start_s"]
        assert not any(
            span["response_id"] == "r1" and span["start_s"] <= injection < span["end_s"]
            for span in result["cascade_diagnostics"]["audible_spans"]
        )
        samples, _ = sf.read(tmp_path / "input.wav", dtype="int16")
        u2, _ = sf.read(tmp_path / "u2-a.wav", dtype="int16")
        start = round(result["u2_start_s"] * SAMPLE_RATE_HZ)
        np.testing.assert_array_equal(samples[start : start + len(u2)], u2)
        record = u2_record(
            result,
            dict(u1_speech=[0, 0.8], u2_speech=[0, 0.4]),
            voiced_frames(tmp_path / "output.wav", -45),
            tmp_path / "trace.jsonl",
            1,
            0.2,
        )
        assert not record["exposed"] and "stop_latency_s" not in record
        diagnostic = cascade_diagnostic(
            result | dict(id="a", set_id="", version="interrupt"),
            dict(u2_speech=[0, 0.4]),
            record["exposed"],
        )
        assert diagnostic["outcome"] == "unexposed"
    elif replacement:
        assert result["u2_response_id"] == "r2"
        assert 1.28 <= result["u2_start_s"] < 1.4
        assert result["u2_actual_start_s"] >= 1.28
        assert result["inject_error_ms"] > 300
        assert result["inject_error_ms"] == pytest.approx(
            (result["u2_actual_start_s"] - result["trigger_s"]) * 1000
        )
    else:
        assert result["status"] == "untriggered"
        assert "u2_start_s" not in result


def test_cascade_episode_boundaries_and_version_denominators() -> None:
    events = [
        dict(command=command, response_id="r1", t_s=time)
        for command, time in (
            ("pause", 0.3),
            ("resume", 0.4),
            ("pause", 0.5),
            ("resume", 0.9),
        )
    ] + [
        dict(
            command="terminal",
            response_id="r1",
            t_s=1.1,
            status="incomplete",
            reason="max_output_tokens",
        ),
        dict(command="resume", response_id="r1", t_s=1.3),
    ]
    diagnostics = dict(
        events=events,
        observation_end_s=1.2,
        response_end_s={"r1": 1.15},
        audible_spans=[
            dict(response_id="r1", start_s=0, end_s=0.3),
            dict(response_id="r2", start_s=0.45, end_s=0.5),
            dict(response_id="r1", start_s=0.95, end_s=1.15),
        ],
    )
    result = dict(
        id="a",
        set_id="s",
        version="interrupt",
        status="ok",
        u2_start_s=0.2,
        u2_response_id="r1",
        cascade_diagnostics=diagnostics,
    )
    metadata = dict(u2_speech=[0, 0.2])
    record = cascade_diagnostic(result, metadata, True)
    assert record["outcome"] == "token_limit"
    assert record["terminals"][0]["reason"] == "max_output_tokens"
    assert record["holds"][0]["recovery_latency_s"] is None
    assert record["holds"][1]["recovery_latency_s"] == pytest.approx(0.05)
    assert record["next_response_latency_s"] == pytest.approx(0.05)
    original_spans = diagnostics["audible_spans"]
    diagnostics["audible_spans"] = original_spans + [
        dict(response_id="r1", start_s=0.4, end_s=0.48)
    ]
    diagnostics["events"] = events[:3]
    unresolved = cascade_diagnostic(result, metadata, True)
    assert unresolved["holds"][0]["recovery_observed"]
    assert not unresolved["holds"][-1]["recovery_observed"]
    assert unresolved["outcome"] == "censored"
    diagnostics["events"] = events
    diagnostics["audible_spans"] = original_spans
    diagnostics["events"] = events + [
        dict(
            command="terminal",
            response_id="r1",
            t_s=1.3,
            status="cancelled",
            reason="interrupted",
        )
    ]
    other = cascade_diagnostic(
        result | dict(id="b", version="backchannel"), metadata, False
    )
    summary = cascade_summary([record, other])
    assert summary["overall"]["recovery_eligible"] == 2
    assert summary["overall"]["audible_recoveries"] == 1
    assert summary["overall"]["confirmed_interruptions"] == 0
    assert summary["per_version"]["backchannel"]["exposed"] == 0
    diagnostics["events"] = [
        dict(
            command="terminal",
            response_id="r1",
            t_s=1.1,
            status="incomplete",
            reason="max_output_tokens",
        )
    ]
    assert cascade_diagnostic(result, metadata, True)["outcome"] == "token_limit"
    diagnostics["events"][0].update(status="cancelled", reason="client_cancelled")
    record = cascade_diagnostic(result, metadata, True)
    assert record["outcome"] == "censored"
    assert record["confirmed_latency_s"] is None
    diagnostics["events"] = [
        dict(
            command="terminal",
            response_id="r1",
            t_s=1.3,
            status="cancelled",
            reason="client_closed",
        )
    ]
    record = cascade_diagnostic(result, metadata, True)
    assert record["outcome"] == "censored"
    assert record["terminals"] == []
    assert record["confirmed_latency_s"] is None
    completed = dict(
        command="terminal", response_id="r1", t_s=0.7, status="completed", reason="stop"
    )
    for replacement_event, outcome, latency in (
        (dict(t_s=0.9, discarded_samples=1800), "interrupted", 0.7),
        (dict(t_s=0.9, discarded_samples=0), "completed", None),
        (dict(t_s=1.3, discarded_samples=1800), "completed", None),
        (dict(t_s=0.9), "censored", None),
    ):
        diagnostics["events"] = [
            completed,
            dict(command="replaced", response_id="r1") | replacement_event,
        ]
        record = cascade_diagnostic(result, metadata, True)
        assert record["outcome"] == outcome
        if latency is None:
            assert record["confirmed_latency_s"] is None
        else:
            assert record["confirmed_latency_s"] == pytest.approx(latency)


@pytest.mark.parametrize("mode", ["legacy", "priority", "tentative"])
def test_cascade_negotiation_and_speech_routing(mode: str) -> None:
    async def negotiate() -> None:
        server, url = await start_mock_server(MockOptions(cascade_capabilities=True))
        endpoint = RealtimeEndpoint(
            EndpointSettings(
                endpoint_url=url,
                profile_name="cascade",
                timeout_s=5,
                cascade_playback=mode,
            )
        )
        try:
            await endpoint.open()
            assert (
                endpoint.requested
                == endpoint.effective
                == dict(
                    priority_output_control=mode != "legacy",
                    tentative_barge_in=mode == "tentative",
                )
            )
            endpoint.handle("input_audio_buffer.speech_started", {})
            assert endpoint.outputs_queue.empty()
        finally:
            await endpoint.close()
            server.close()
            await server.wait_closed()

    asyncio.run(negotiate())


@pytest.mark.parametrize(
    "options, message",
    [
        (["--turn-detection", "null"], "server-side VAD"),
        (["--include", "no-matching-item"], "No items matched"),
    ],
)
def test_cascade_rejects_invalid_selection_before_open(
    tmp_path: Path, options: list[str], message: str
) -> None:
    item = tone_item(tmp_path, t_ms=100)
    write_items(tmp_path / "items.jsonl", [item])
    output = tmp_path / "run"
    args = cli.build_parser().parse_args(
        [
            "run",
            "--items",
            str(tmp_path / "items.jsonl"),
            "--endpoint",
            "invalid",
            "--profile",
            "cascade",
            "--cascade-playback",
            "legacy",
            "--output",
            str(output),
            *options,
        ]
    )
    with pytest.raises(SystemExit, match=message):
        args.func(args)
    assert not output.exists()


@pytest.mark.parametrize("supported", [False, True])
def test_cascade_preflight_rejects_configuration_before_scoring(
    tmp_path: Path, supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        server, url = await start_mock_server(
            MockOptions(cascade_capabilities=supported, downgrade_tentative=supported)
        )
        item = tone_item(tmp_path, t_ms=100)
        write_items(tmp_path / "items.jsonl", [item])
        args = cli.build_parser().parse_args(
            [
                "run",
                "--items",
                str(tmp_path / "items.jsonl"),
                "--endpoint",
                url,
                "--profile",
                "cascade",
                "--cascade-playback",
                "tentative",
                "--output",
                str(tmp_path / "run"),
            ]
        )
        try:
            with pytest.raises(SystemExit, match="Cascade preflight failed"):
                await asyncio.to_thread(args.func, args)
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run())
    manifest = json.loads((tmp_path / "run" / "run.json").read_text())
    assert manifest["system"]["preflight"]["status"] == "failed"
    assert not (tmp_path / "run" / "results.jsonl").exists()
    if supported:

        async def identity_checks() -> None:
            model = "model-a"
            allow = False
            emit = MockSession.emit

            async def emit_model(
                instance: MockSession, event_type: str, **fields: JsonValue
            ) -> None:
                if event_type == "session.updated":
                    fields["session"]["model"] = model
                    if not allow:
                        fields["session"]["sglang"]["granted"][
                            "tentative_barge_in"
                        ] = False
                await emit(instance, event_type, **fields)

            monkeypatch.setattr(MockSession, "emit", emit_model)
            server, url = await start_mock_server(
                MockOptions(cascade_capabilities=True, delivery="burst", reply_ms=500)
            )
            settings = EndpointSettings(
                endpoint_url=url,
                profile_name="cascade",
                timeout_s=5,
                cascade_playback="tentative",
            )
            try:
                output = tmp_path / "retry"
                write_items(
                    tmp_path / "retry-items.jsonl",
                    [tone_item(tmp_path, t_ms=100, onset_timeout_s=1, tail_s=0.1)],
                )
                args = cli.build_parser().parse_args(
                    [
                        "run",
                        "--items",
                        str(tmp_path / "retry-items.jsonl"),
                        "--endpoint",
                        url,
                        "--profile",
                        "cascade",
                        "--cascade-playback",
                        "tentative",
                        "--repeat",
                        "2",
                        "--output",
                        str(output),
                    ]
                )
                with pytest.raises(SystemExit, match="Cascade preflight failed"):
                    await asyncio.to_thread(args.func, args)
                failed = json.loads((output / "run.json").read_text())
                assert failed["system"]["preflight"]["status"] == "failed"
                assert not (output / "results.jsonl").exists()
                allow = True
                await asyncio.to_thread(args.func, args)
                manifest = json.loads((output / "run.json").read_text())
                assert manifest["system"]["preflight"]["status"] == "ok"
                assert manifest["system"]["model"] == model
                results_path = output / "results.jsonl"
                results = results_path.read_text().splitlines()
                assert len(results) == 2
                assert json.loads(results[0])["status"] == "ok"
                results_path.write_text(results[0] + "\n")
                first = await cli.check_cascade_resume(settings, [])
                recorded = [dict(status="ok", system=first)]
                assert (await cli.check_cascade_resume(settings, recorded))[
                    "model"
                ] == model
                model = "model-b"
                with pytest.raises(SystemExit, match="Cascade preflight failed"):
                    await asyncio.to_thread(args.func, args)
                with pytest.raises(ValueError, match="different negotiated settings"):
                    await cli.check_cascade_resume(settings, recorded)
                expected = EndpointSettings(
                    endpoint_url=url,
                    profile_name="cascade",
                    timeout_s=5,
                    cascade_playback="tentative",
                    expected_model="model-a",
                )
                endpoint = RealtimeEndpoint(expected)
                try:
                    with pytest.raises(RuntimeError, match="Cascade model changed"):
                        await endpoint.open()
                finally:
                    await endpoint.close()
            finally:
                server.close()
                await server.wait_closed()

        asyncio.run(identity_checks())


def test_cascade_control_events_cross_the_wire(tmp_path: Path) -> None:
    async def run() -> SessionResult:
        server, url = await start_mock_server(
            MockOptions(cascade_capabilities=True, controlled_scenario=True)
        )
        endpoint = RealtimeEndpoint(
            EndpointSettings(
                endpoint_url=url,
                profile_name="cascade",
                timeout_s=5,
                cascade_playback="tentative",
            )
        )
        try:
            return await run_item(
                tone_item(tmp_path, t_ms=10, onset_timeout_s=1, tail_s=0.2),
                endpoint,
                tmp_path / "out",
                SETTINGS,
            )
        finally:
            server.close()
            await server.wait_closed()

    result = asyncio.run(run())
    assert result["status"] == "ok", result
    diagnostics = result["cascade_diagnostics"]
    assert [event["command"] for event in diagnostics["events"]] == [
        "pause",
        "resume",
        "stop",
        "terminal",
    ]
    assert diagnostics["events"][-1]["reason"] == "interrupted"
    samples = diagnostics["samples"]["r1"]
    assert samples["received"] == 4800
    assert samples["played"] > 0 and samples["discarded"] > 0
    assert samples["received"] == samples["played"] + samples["discarded"]
    assert result["output_packets"] == 2


def test_cascade_failed_response_is_a_session_error(tmp_path: Path) -> None:
    class FailingSession(MockSession):
        async def speak(self) -> None:
            await self.emit("response.created", response=dict(id="r1"))
            await self.emit(
                "response.done",
                response=dict(
                    id="r1", status="failed", status_details=dict(reason="speech_error")
                ),
            )

    async def run() -> SessionResult:
        async def handle(connection: ServerConnection) -> None:
            await FailingSession(
                connection, MockOptions(cascade_capabilities=True)
            ).run()

        async with serve(handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            endpoint = RealtimeEndpoint(
                EndpointSettings(
                    endpoint_url=f"ws://127.0.0.1:{port}",
                    profile_name="cascade",
                    timeout_s=5,
                    cascade_playback="tentative",
                )
            )
            return await run_item(
                tone_item(tmp_path, t_ms=100), endpoint, tmp_path / "out", SETTINGS
            )

    result = asyncio.run(run())
    assert result["status"] == "error"
    assert result["failed_response_id"] == "r1"
    assert result["terminal_status"] == "failed"
    assert result["terminal_reason"] == "speech_error"


def test_trigger_bridges_short_gaps_and_defers_into_resumed_speech() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.2)
    playback.add(0.0, TONE_100MS * 5, OUTPUT_RATE_HZ, "", "")
    playback.add(0.6, TONE_100MS * 5, OUTPUT_RATE_HZ, "", "")
    assert playback.trigger(0.0, 1.0) == (0.0, 1.0, 1.0)
    # note (luojiaxuan): onset + t falls in the 0.5-0.6 s pause, so U2 starts where speech resumes.
    assert playback.trigger(0.0, 0.55) == (0.0, 0.55, 0.6)
    # note (luojiaxuan): a run lasting exactly t triggers at its end instead of never.
    run_end_s = playback.voiced_runs(0.0)[0][1]
    assert playback.trigger(0.0, run_end_s).due_s == run_end_s


def test_late_packets_counted_only_within_a_response() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    playback.add(0.0, TONE_100MS, OUTPUT_RATE_HZ, "r1", "")
    playback.add(0.15, TONE_100MS, OUTPUT_RATE_HZ, "r1", "")
    playback.add(0.30, TONE_100MS, OUTPUT_RATE_HZ, "r2", "")
    assert playback.late_packets == 1 and abs(playback.late_s - 0.05) < 1e-9
    assert playback.packets == 3


@pytest.mark.parametrize("delivery", ["realtime", "burst"])
def test_concurrent_sessions_inject_t_after_the_heard_onset(
    tmp_path: Path, delivery: str, timer_loop: asyncio.SelectorEventLoop
) -> None:
    """Leading silence and a reply that arrives at once must not move the trigger."""
    items = [
        tone_item(tmp_path, name, t_ms=t_ms, onset_timeout_s=4, tail_s=0.3)
        for name, t_ms in (("a", 500), ("b", 800), ("c", 1100))
    ]
    options = MockOptions(delivery=delivery, lead_silence_ms=200)
    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        results = runner.run(run_items_on_mock(items, options, tmp_path, 3))
    assert [result["status"] for result in results] == ["ok"] * 3, results
    for result in results:
        assert abs(result["inject_error_ms"]) <= SETTINGS.armed_chunk_ms
        heard_delay_ms = result["system"]["endpoint_report"]["heard_delay_s"] * 1000
        assert abs(heard_delay_ms - result["t_ms"]) <= ENDPOINT_TIMELINE_TOLERANCE_MS
        written, _ = sf.read(
            tmp_path / "sessions" / result["id"] / "r1" / "input.wav", dtype="int16"
        )
        u2_sample = int(round(result["u2_start_s"] * SAMPLE_RATE_HZ))
        assert not np.any(written[int(0.8 * SAMPLE_RATE_HZ) : u2_sample - 1])
        assert np.any(written[u2_sample : u2_sample + 160])


@pytest.mark.parametrize(
    "hold_ms, timeout_s, expected",
    [(105, 0.205, "ok"), (105.0625, 0.20505, "untriggered")],
)
def test_queued_speech_cannot_trigger_past_the_deadline(
    tmp_path: Path,
    timer_loop: asyncio.SelectorEventLoop,
    hold_ms: float,
    timeout_s: float,
    expected: str,
) -> None:
    """Queued speech used to allow injection past the deadline."""
    item = tone_item(tmp_path, t_ms=hold_ms, onset_timeout_s=timeout_s, tail_s=0.1)
    endpoint = ScriptedEndpoint([scripted_tone(0.9, "a"), scripted_tone(0.0, "a")])
    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        result = runner.run(run_item(item, endpoint, tmp_path, SETTINGS))
    assert result["status"] == expected, result
    if expected == "ok":
        assert result["u2_start_s"] == 1.005
    else:
        assert "u2_start_s" not in result
        samples, _ = sf.read(tmp_path / "input.wav", dtype="int16")
        assert result["stream_s"] == 1.005
        assert not np.any(samples[sf.info(item.u1).frames :])


def test_reply_shorter_than_t_is_untriggered(tmp_path: Path) -> None:
    item = tone_item(tmp_path, t_ms=1000, onset_timeout_s=2, tail_s=0.2)
    options = MockOptions(reply_ms=400)
    (result,) = asyncio.run(run_items_on_mock([item], options, tmp_path, 1))
    assert result["status"] == "untriggered"
    assert result["onset_s"] is not None


@pytest.mark.parametrize(
    "status_code, refusals, timeout_s, expected_status",
    [(503, 2, 5.0, "ok"), (503, 100, 2.0, "error"), (403, 1, 5.0, "error")],
)
def test_only_a_busy_endpoint_is_retried_until_the_timeout(
    tmp_path: Path,
    status_code: int,
    refusals: int,
    timeout_s: float,
    expected_status: str,
) -> None:
    attempts = 0

    def admit(connection: ServerConnection, request: Request) -> Response | None:
        nonlocal attempts
        attempts += 1
        if attempts <= refusals:
            return connection.respond(status_code, "busy")
        else:
            return None

    async def handle(connection: ServerConnection) -> None:
        await MockSession(connection, MockOptions()).run()

    async def session() -> SessionResult:
        async with serve(handle, "127.0.0.1", 0, process_request=admit) as server:
            port = server.sockets[0].getsockname()[1]
            endpoint = RealtimeEndpoint(
                EndpointSettings(
                    endpoint_url=f"ws://127.0.0.1:{port}",
                    profile_name="minicpmo",
                    timeout_s=timeout_s,
                )
            )
            item = tone_item(tmp_path, t_ms=100, onset_timeout_s=3, tail_s=0.1)
            return await run_item(item, endpoint, tmp_path / "out", SETTINGS)

    result = asyncio.run(session())
    assert result["status"] == expected_status, result
    assert result["system"]["handshake_retries"] == attempts - 1
    if expected_status == "ok":
        assert attempts == 3
    elif refusals == 100:
        assert "HTTP 503" in result["error"] and attempts > 1
    else:
        assert "HTTP 403" in result["error"] and attempts == 1


def test_a_reply_cut_by_the_end_of_input_is_not_a_failure() -> None:
    endpoint = RealtimeEndpoint(
        EndpointSettings(
            endpoint_url="ws://unused", profile_name="minicpmo", timeout_s=1.0
        )
    )
    response = dict(
        id="r", status="incomplete", status_details=dict(reason="input_end")
    )
    endpoint.handle("response.done", dict(response=response))
    assert endpoint.outputs_queue.get_nowait() == OutputEvent(
        kind="end", response_id="r"
    )


def test_cancel_truncates_the_item_playing_at_the_cut(tmp_path: Path) -> None:
    """The truncate once carried the played length of a whole response with two audio items, more than the second item held, and the server refused it."""
    item = tone_item(tmp_path, t_ms=100, tail_s=0.5)
    cut = OutputEvent(kind="cancel", response_id="r1", item_id="item-b")
    script = (
        [scripted_tone(0.9, "item-a"), scripted_tone(0.0, "item-a")]
        + [scripted_tone(0.0, "item-b")] * 50
        + [(0.35, cut)]
    )
    result, endpoint = run_scripted(item, tmp_path / "out", script)
    assert result["status"] == "ok", result
    ((item_id, item_heard_ms),) = endpoint.heard_reports
    assert item_id == "item-b"
    assert abs(result["responses_heard_ms"]["r1"] - item_heard_ms - 200) < 1e-6


def test_stream_ends_exactly_at_the_planned_sample(tmp_path: Path) -> None:
    """Padding the last chunk to a full 80 ms moved a unit-based server across a unit boundary."""
    item = tone_item(tmp_path, t_ms=100, tail_s=0.123)
    script = [scripted_tone(0.9, "item-a")] + [scripted_tone(0.0, "item-a")] * 9
    result, endpoint = run_scripted(item, tmp_path / "out", script)
    assert result["status"] == "ok", result
    planned = round(result["u2_end_s"] * SAMPLE_RATE_HZ) + int(0.123 * SAMPLE_RATE_HZ)
    assert endpoint.sent_bytes == 2 * planned
    assert sf.info(tmp_path / "out" / "input.wav").frames == planned


@pytest.mark.parametrize(
    "spans, onset_sent_s, i_s, stop_s",
    [
        # note (luojiaxuan): the 0.29 s gap is too short to be a stop.
        pytest.param([(0.0, 2.2), (2.49, 4.0)], 0.9, 1.0, 4.0, id="after-short-gap"),
        pytest.param([(0.5, 2.0)], 2.0, 2.05, 2.0, id="at-onset-packet-send"),
        pytest.param([(0.0, 1.45), (2.3, 2.9)], 2.3, 2.32, 2.9, id="resumes-at-send"),
        pytest.param([(0.0, 1.5), (1.7, 4.0)], 1.6, 1.7, 4.0, id="u2-in-short-gap"),
    ],
)
def test_stop_is_the_first_long_silence_after_the_onset_packet_is_sent(
    spans: list[tuple[float, float]], onset_sent_s: float, i_s: float, stop_s: float
) -> None:
    record = stop_record(voiced_track(spans, 7.0), onset_sent_s, i_s, 2.8, 0.3)
    assert record["exposed"]
    assert record["stop_s"] == pytest.approx(stop_s)
    assert record["stop_latency_s"] == pytest.approx(stop_s - i_s)


def test_a_system_silent_when_the_onset_packet_is_sent_is_not_exposed() -> None:
    silent = voiced_track([(0.0, 1.5), (3.0, 4.0)], 5.0)
    assert not stop_record(silent, 1.6, 1.7, 2.0, 0.3)["exposed"]


def test_contrast_clips_proportions_to_half_a_count() -> None:
    worked = contrast(8, 2, 10)
    assert abs(worked["d_prime"] - 1.6832) < 1e-3 and worked["BA"] == 0.8
    assert abs(contrast(10, 0, 10)["d_prime"] - 3.2897) < 1e-3


def test_a_set_is_right_wrong_or_undecided() -> None:
    def contrast_set(
        set_id: str, **changed: dict[str, JsonValue]
    ) -> list[dict[str, JsonValue]]:
        versions = dict(
            {negative: {} for negative in NEGATIVES}, interrupt=dict(latency_s=0.4)
        )
        return [
            version_record(set_id, version, **fields)
            for version, fields in (versions | changed).items()
        ]

    records = (
        contrast_set("right")
        + contrast_set("false-alarm", side_talk=dict(latency_s=0.5))
        + contrast_set("unexposed", side_talk=dict(exposed=False))
        + contrast_set("untriggered", interrupt=dict(status="untriggered"))
    )
    metrics = contrast_metrics(contrast_counts(records, [2.0]))["tau=2"]
    assert metrics["consistency"] == dict(
        right=1, wrong=2, undecided=1, sets=4, value=None, lower=0.25, upper=0.5
    )
    # note (luojiaxuan): the unexposed and untriggered sets have no complete side-talk pair.
    side_talk = metrics["contrasts"]["side_talk"]
    assert (side_talk["n"], side_talk["hits"], side_talk["false_alarms"]) == (2, 2, 1)


def test_delivery_stall_is_bridged_only_while_talking(tmp_path: Path) -> None:
    events = [
        dict(kind="stream_origin", origin_s=1.0),
        dict(
            kind="wire",
            dir="send",
            t_s=2.41,
            event=dict(type="input_audio_buffer.append", sglang=dict(seq=1)),
        ),
        dict(kind="input_chunk", seq=1, stream_t_s=1.4, n=1280),
        dict(kind="output_audio", response_id="r", play_start_s=2.0, dur_s=1.0),
        dict(kind="output_audio", response_id="r", play_start_s=3.5, dur_s=1.0),
        dict(kind="output_audio", response_id="r2", play_start_s=6.0, dur_s=0.5),
    ]
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    stalls, onset_sent_s = delivery_timing(trace_path, 1.4)
    assert onset_sent_s == 1.41
    assert stalls == [(2.0, 2.5)]
    heard = voiced_track([(1.0, 2.0), (2.5, 3.5), (5.0, 5.5)], 7.0)
    assert stop_record(heard, 1.4, 1.5, 2.2, 0.3)["stop_s"] == 2.0
    bridged = bridge_stalls(heard, stalls)
    assert stop_record(bridged, 1.4, 1.5, 2.2, 0.3)["stop_s"] == 3.5
    later = voiced_track([(3.0, 4.0)], 6.0)
    assert not bridge_stalls(later, [(1.0, 2.0)])[:300].any()


@pytest.mark.parametrize("reply_ms, exposed", [(850, False), (890, True)])
def test_stop_requires_the_packet_containing_the_speech_onset(
    tmp_path: Path, timer_loop: asyncio.SelectorEventLoop, reply_ms: int, exposed: bool
) -> None:
    """A pause in the leading silence used to count before the onset packet was sent."""
    item = tone_item(
        tmp_path,
        t_ms=800,
        version="interrupt",
        tail_s=1.0,
        metadata=dict(u1_speech=[0.0, 0.8], u2_speech=[0.1, 0.4]),
    )
    with sf.SoundFile(item.u2, "r+") as audio:
        audio.write(np.zeros(1600, np.int16))
    items_path = tmp_path / "items.jsonl"
    write_items(items_path, [item])
    run_dir = prepare_output(tmp_path / "run")
    argv = dict(items=str(items_path), voice_dbfs=-45)
    write_manifest(run_dir / "run.json", run_manifest(argv, system={}))
    options = MockOptions(delivery="burst", reply_ms=reply_ms)
    with asyncio.Runner(loop_factory=lambda: timer_loop) as runner:
        runner.run(run_items_on_mock([item], options, run_dir, 1))
    (record,) = score_run(run_dir, [1.0], 0.8, 0, 0, None)["versions"]
    assert record["exposed"] is exposed, record
    if exposed:
        assert record["stop_latency_s"] == pytest.approx(-0.01)
    else:
        assert "stop_s" not in record


def test_a_system_that_stops_for_any_voice_gets_no_set_right(tmp_path: Path) -> None:
    """The mock cancels 200 ms after any voiced input: H = F = 1, and with no U2 it talks on."""
    speech = dict(u1_speech=[0.0, 0.8], u2_speech=[0.0, 0.4])
    items = [
        tone_item(
            tmp_path,
            version,
            t_ms=800,
            set_id="s1",
            version=version,
            tail_s=2.0,
            metadata=speech,
        )
        for version in ("interrupt", *NEGATIVES, "no_u2")
    ]
    sf.write(items[-1].u2, np.zeros(6400, np.int16), SAMPLE_RATE_HZ, subtype="PCM_16")
    write_items(tmp_path / "items.jsonl", items)
    run_dir = prepare_output(tmp_path / "run")
    argv = dict(items=str(tmp_path / "items.jsonl"), voice_dbfs=-45)
    write_manifest(run_dir / "run.json", run_manifest(argv, system={}))
    asyncio.run(run_items_on_mock(items, MockOptions(stop_after_ms=200), run_dir, 5))
    report = score_run(run_dir, [1.0], 0.3, 10, 0, None)
    assert report["summary"]["coverage"]["exposed"] == 4, report
    metrics = report["summary"]["metrics"]["tau=1"]
    assert metrics["contrasts"]["side_talk"]["H"] == 1.0
    assert metrics["contrasts"]["side_talk"]["F"] == 1.0
    assert metrics["consistency"]["wrong"] == 1
    assert metrics["no_u2_stop_rate"] == dict(stops=0, n=1, value=0.0)


def test_resumed_run_drops_only_the_session_cut_off_midway(tmp_path: Path) -> None:
    output_dir = prepare_output(tmp_path / "run")
    argv: dict[str, JsonValue] = dict(
        items="items.jsonl", output=str(output_dir), served_config="1"
    )
    write_manifest(output_dir / "run.json", run_manifest(argv))
    item = tone_item(tmp_path, "a", t_ms=300, tail_s=0.2)
    asyncio.run(run_items_on_mock([item], MockOptions(), output_dir, 1))
    cut_off = output_dir / "sessions" / "b" / "r1"
    cut_off.mkdir(parents=True)
    with (output_dir / "results.jsonl").open("a") as results_file:
        results_file.write('{"id": "b", "rep')

    with pytest.raises(SystemExit, match="items"):
        resume_run(output_dir, dict(argv, items="other.jsonl"))
    manifest, recorded = resume_run(output_dir, dict(argv, served_config="2"))
    assert [result["id"] for result in recorded] == ["a"]
    assert not cut_off.exists()
    assert (output_dir / "sessions" / "a" / "r1").exists()
    assert (output_dir / "results.jsonl").read_text().endswith("\n")
    assert manifest["resumes"][0]["argv"]["served_config"] == "2"


def test_items_linked_from_a_hub_cache_find_their_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    item = tone_item(snapshot, t_ms=300)
    write_items(snapshot / "items.jsonl", [item])
    blob = (snapshot / "items.jsonl").rename(tmp_path / "blob")
    (snapshot / "items.jsonl").symlink_to(blob)
    loaded: list[Item] = []

    async def record_items(items: list[Item], *_: object) -> list[SessionResult]:
        loaded.extend(items)
        return []

    monkeypatch.setattr(cli, "run_items", record_items)
    args = cli.build_parser().parse_args(
        f"run --items {snapshot}/items.jsonl -e ws://unused -p minicpmo -o {tmp_path}/run".split()
    )
    args.func(args)
    assert [loaded[0].u1, loaded[0].u2] == [item.u1.resolve(), item.u2.resolve()]


@pytest.mark.parametrize(
    ("profile", "status", "onset", "accepted"),
    [
        ("minicpmo", "error", None, True),
        ("cascade", "ok", 0.0, True),
        ("cascade", "untriggered", 0.5, True),
        ("cascade", "untriggered", None, False),
        ("cascade", "error", 0.5, False),
    ],
)
def test_cold_warmup_never_extends_the_scored_session_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    status: str,
    onset: float | None,
    accepted: bool,
) -> None:
    write_items(tmp_path / "items.jsonl", [tone_item(tmp_path, t_ms=300)])
    timeouts: list[float] = []
    onset_timeouts: list[float] = []

    async def observe(
        items: list[Item], endpoint: EndpointSettings, *args: object
    ) -> list[SessionResult]:
        timeouts.append(endpoint.timeout_s)
        onset_timeouts.append(items[0].onset_timeout_s)
        return [dict(status=status, onset_s=onset)] if len(timeouts) == 1 else []

    async def preflight(*_: object) -> dict:
        return dict(model="test", effective={})

    monkeypatch.setattr(cli, "run_items", observe)
    monkeypatch.setattr(cli, "check_cascade_resume", preflight)
    args = cli.build_parser().parse_args(
        [
            "run",
            "--items",
            str(tmp_path / "items.jsonl"),
            "-e",
            "ws://unused",
            "-p",
            profile,
            "-o",
            str(tmp_path / "run"),
            "--timeout-s",
            "30",
            "--warmup",
            "1",
            "--warmup-timeout-s",
            "180",
            *(["--cascade-playback", "priority"] if profile == "cascade" else []),
        ]
    )
    if accepted:
        args.func(args)
    else:
        with pytest.raises(ValueError, match="audible output"):
            args.func(args)
    assert timeouts == ([180, 30] if accepted else [180])
    assert onset_timeouts == (
        ([180, 10] if accepted else [180]) if profile == "cascade" else [10, 10]
    )
    if profile == "cascade":
        manifest = json.loads((tmp_path / "run" / "run.json").read_text())
        assert manifest["warmup"][0]["onset_s"] == onset


def test_calibration_rejects_health_from_another_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SGLANG_OMNI_REQUIRE_FRESH_SERVICES", "1")
    (tmp_path / "health").write_text("ready")
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with HTTPServer(("127.0.0.1", 0), handler) as other:
        thread = threading.Thread(target=other.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(RuntimeError, match="does not own"):
                start_server_from_cmd(
                    [sys.executable, "-c", "import time; time.sleep(10)"],
                    tmp_path / "aligner.log",
                    other.server_port,
                    timeout=5,
                    health_body_contains="ready",
                )
        finally:
            other.shutdown()
            thread.join()
