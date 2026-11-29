# SPDX-License-Identifier: Apache-2.0
"""fdx closed-loop runner, endpoint adapters against protocol mocks, and the card scorer."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from numpy.typing import NDArray
from pydantic import JsonValue

from benchmarks.duplex.fdx.cards import draw_set_t_ms, user_pauses
from benchmarks.duplex.fdx.contrast_sets import contrast, e23_counts, e23_metrics
from benchmarks.duplex.fdx.endpoints import EndpointAdapter, HistoryMode, OutputEvent
from benchmarks.duplex.fdx.fdb_items import import_fdb
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, HistoryTurn, Item, write_items
from benchmarks.duplex.fdx.mock_endpoints import MockProtocol, start_mock_server
from benchmarks.duplex.fdx.mock_session import MockOptions, sine_tone
from benchmarks.duplex.fdx.playback import VOICE_FRAME_SECONDS, Playback
from benchmarks.duplex.fdx.runner import EndpointSettings, SystemName, create_endpoint
from benchmarks.duplex.fdx.scoring import (
    bridge_stalls,
    delivery_stalls,
    score_run,
    stop_record,
)
from benchmarks.duplex.fdx.session import SessionResult, SessionSettings, run_item
from benchmarks.duplex.fdx.trace import hash_media_blobs
from benchmarks.duplex.fdx.turn_end import (
    Utterance,
    e1_metrics,
    e1_outcome,
    silence_baseline,
)

OUTPUT_RATE_HZ = 24000
ENDPOINT_TIMELINE_TOLERANCE_MS = 100
TONE_100MS = sine_tone(2400, 220, OUTPUT_RATE_HZ, 8000).astype("<i2").tobytes()
SETTINGS = SessionSettings(
    mode="closed",
    history_mode="native",
    instructions=None,
    chunk_ms=80,
    armed_chunk_ms=10,
    gap_tolerance_s=0.5,
    voice_dbfs=-45,
)
HISTORY: list[HistoryTurn] = [
    HistoryTurn(role="user", text="We fly on May 3."),
    HistoryTurn(role="assistant", text="Noted."),
]
SYSTEMS: dict[MockProtocol, SystemName] = {
    "sglang": "realtime",
    "openai-live": "openai-live",
    "gemini-live": "gemini-live",
}


@pytest.fixture(autouse=True)
def api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("GEMINI_API_KEY", "gm-test-secret")


def write_tone(path: Path, seconds: float, frequency_hz: float = 330) -> Path:
    samples = sine_tone(
        int(seconds * SAMPLE_RATE_HZ), frequency_hz, SAMPLE_RATE_HZ, 6000
    )
    sf.write(path, samples, SAMPLE_RATE_HZ, subtype="PCM_16")
    return path


def read_trace(session_dir: Path) -> list[dict[str, JsonValue]]:
    return [
        json.loads(line)
        for line in (session_dir / "trace.jsonl").read_text().splitlines()
    ]


def wire_messages(
    events: list[dict[str, JsonValue]], direction: str | None = None
) -> list[dict[str, JsonValue]]:
    return [
        event["event"]
        for event in events
        if event["kind"] == "wire" and direction in (None, event["dir"])
    ]


def mock_endpoint(
    protocol: MockProtocol, url: str, profile_name: str
) -> EndpointAdapter:
    return create_endpoint(
        EndpointSettings(
            system=SYSTEMS[protocol],
            endpoint_url=url,
            profile_name=profile_name,
            model=None,
            voice=None,
            timeout_s=30.0,
            truncate_heard=True,
            turn_detection=None,
        )
    )


def run_on_mock(
    item: Item,
    output_dir: Path,
    protocol: MockProtocol = "sglang",
    options: MockOptions = MockOptions(),
    settings: SessionSettings = SETTINGS,
    profile_name: str = "sglang-native",
) -> SessionResult:
    async def session() -> SessionResult:
        server, url = await start_mock_server(protocol, options, port=0)
        try:
            return await run_item(
                item, mock_endpoint(protocol, url, profile_name), output_dir, settings
            )
        finally:
            server.close()
            await server.wait_closed()

    return asyncio.run(session())


class ScriptedEndpoint(EndpointAdapter):
    """Plays a fixed output script and records what the session sends back."""

    def __init__(self, script: list[tuple[float, OutputEvent]]) -> None:
        super().__init__(endpoint_url="scripted", timeout_s=1.0)
        self.script = script
        self.closed_signal = asyncio.Event()
        self.sent_bytes = 0
        self.heard_reports: list[tuple[str, str, float]] = []

    async def open(
        self,
        *,
        instructions: str | None,
        history: list[HistoryTurn],
        history_mode: HistoryMode,
    ) -> None:
        """Nothing to negotiate."""

    async def send_audio(self, chunk: bytes, stream_offset_s: float) -> None:
        self.sent_bytes += len(chunk)

    async def outputs(self) -> AsyncIterator[OutputEvent]:
        for delay_s, output_event in self.script:
            await asyncio.sleep(delay_s)
            yield output_event
        await self.closed_signal.wait()

    async def report_heard(
        self, response_id: str, item_id: str, item_heard_ms: float
    ) -> None:
        self.heard_reports.append((response_id, item_id, item_heard_ms))

    async def close(self) -> None:
        self.closed_signal.set()

    def describe(self) -> dict[str, JsonValue]:
        return {}


def run_scripted(
    item: Item, output_dir: Path, script: list[tuple[float, OutputEvent]]
) -> tuple[SessionResult, ScriptedEndpoint]:
    async def session() -> tuple[SessionResult, ScriptedEndpoint]:
        endpoint = ScriptedEndpoint(script)
        result = await run_item(
            item, endpoint, output_dir, dataclasses.replace(SETTINGS, mode="stream")
        )
        return result, endpoint

    return asyncio.run(session())


def voiced_track(spans: list[tuple[float, float]], total_s: float) -> NDArray[np.bool_]:
    """Voiced-frame mask with speech on the given [start, end) spans in seconds."""
    voiced = np.zeros(int(round(total_s / VOICE_FRAME_SECONDS)), bool)
    for start_s, end_s in spans:
        voiced[
            int(round(start_s / VOICE_FRAME_SECONDS)) : int(
                round(end_s / VOICE_FRAME_SECONDS)
            )
        ] = True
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


def test_trigger_bridges_short_gaps_and_defers_into_resumed_speech() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.2)
    playback.add(0.0, TONE_100MS * 5, OUTPUT_RATE_HZ, "", "")
    playback.add(0.6, TONE_100MS * 5, OUTPUT_RATE_HZ, "", "")
    assert playback.trigger(0.0, 1.0) == (0.0, 1.0, 1.0)
    # note (Junnan Li): onset + t falls in the 0.5-0.6 s pause, so U2 starts where speech resumes.
    assert playback.trigger(0.0, 0.55) == (0.0, 0.55, 0.6)
    # note (Junnan Li): a run lasting exactly t triggers at its end instead of never.
    run_end_s = playback.voiced_runs(0.0)[0][1]
    assert playback.trigger(0.0, run_end_s).due_s == run_end_s
    playback.add(1.5, TONE_100MS * 10, OUTPUT_RATE_HZ, "", "")
    assert playback.voiced_runs(0.0)[1][0] == 1.5
    assert abs(playback.cancel(2.0) - 0.5) < 1e-9
    assert not playback.is_speaking_at(2.2)


def test_late_packets_counted_only_within_a_response() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    playback.add(0.0, TONE_100MS, OUTPUT_RATE_HZ, "r1", "")
    playback.add(0.15, TONE_100MS, OUTPUT_RATE_HZ, "r1", "")
    playback.add(0.30, TONE_100MS, OUTPUT_RATE_HZ, "r2", "")
    assert playback.late_packets == 1 and abs(playback.late_s - 0.05) < 1e-9
    assert playback.packets == 3


def test_render_resamples_whole_timeline_without_packet_seams() -> None:
    playback = Playback(voice_dbfs=-45, gap_tolerance_s=0.5)
    tone = sine_tone(OUTPUT_RATE_HZ, 220, OUTPUT_RATE_HZ, 8000).astype("<i2")
    for i in range(50):
        playback.add(
            0.0, tone[i * 480 : (i + 1) * 480].tobytes(), OUTPUT_RATE_HZ, "", ""
        )
    rendered = playback.render(0.0, 1.0).astype(float)
    reference = np.sin(np.arange(16000) * 2 * np.pi * 220 / 16000) * 8000
    error = rendered[200:-200] - reference[200:-200]
    assert np.sqrt(np.mean(error**2)) < 50


@pytest.mark.parametrize(
    "protocol, delivery, client_error_ms, output_rate_hz, history",
    [
        ("sglang", "realtime", 10, 24000, []),
        ("sglang", "burst", 10, 24000, []),
        ("openai-live", "realtime", 20, 16000, []),
        ("openai-live", "burst", 20, 16000, []),
        ("gemini-live", "realtime", 20, 24000, HISTORY),
        ("gemini-live", "burst", 20, 24000, HISTORY),
    ],
)
def test_closed_loop_injection_lands_on_heard_onset_plus_t(
    tmp_path: Path,
    protocol: MockProtocol,
    delivery: str,
    client_error_ms: float,
    output_rate_hz: int,
    history: list[HistoryTurn],
) -> None:
    item = Item(
        id="a",
        u1=write_tone(tmp_path / "u1.wav", 1.0),
        u2=write_tone(tmp_path / "u2.wav", 0.5, 550),
        t_ms=800,
        onset_timeout_s=4,
        tail_s=0.3,
        history=history,
    )
    options = MockOptions(delivery=delivery, lead_silence_ms=200)
    result = run_on_mock(item, tmp_path / "out", protocol, options)
    assert result["status"] == "ok", result
    assert abs(result["inject_error_ms"]) <= client_error_ms
    report = result["system"]["endpoint_report"]
    # note (luojiaxuan): scheduling jitter on a loaded runner reached 48 ms; this bound catches a trigger on the wrong timeline (the 200 ms lead silence or a burst), and the 20 ms acceptance is the loopback command on an idle host.
    assert (
        abs(report["heard_delay_s"] - 0.8) * 1000 <= ENDPOINT_TIMELINE_TOLERANCE_MS
    ), report
    assert result["system"]["output_rate"] == output_rate_hz
    # note (Junnan Li): the onset is the first voiced output, not the first silent packet.
    assert 1.0 + 0.3 + 0.2 - 0.05 < result["onset_s"] < 1.0 + 0.3 + 0.2 + 0.1
    written, _ = sf.read(tmp_path / "out" / "input.wav", dtype="int16")
    u2_sample = int(round(result["u2_start_s"] * SAMPLE_RATE_HZ))
    assert not np.any(written[int(1.05 * SAMPLE_RATE_HZ) : u2_sample - 1])
    assert np.any(written[u2_sample : u2_sample + 160])
    texts = [
        event
        for event in read_trace(tmp_path / "out")
        if event["kind"] == "output_text"
    ]
    timed_texts = [event for event in texts if event.get("start_ms") is not None]
    assert bool(timed_texts) == (protocol == "openai-live")
    assert all(event["end_ms"] > event["start_ms"] for event in timed_texts)


def test_reply_shorter_than_t_is_untriggered(tmp_path: Path) -> None:
    item = Item(
        id="b",
        u1=write_tone(tmp_path / "u1.wav", 0.8),
        u2=write_tone(tmp_path / "u2.wav", 0.4),
        t_ms=1000,
        onset_timeout_s=2,
        tail_s=0.2,
    )
    result = run_on_mock(item, tmp_path / "out", options=MockOptions(reply_ms=400))
    assert result["status"] == "untriggered"
    assert result["onset_s"] is not None


def test_lead_in_then_gap_then_u2(tmp_path: Path) -> None:
    item = Item(
        id="c",
        u1=write_tone(tmp_path / "u1.wav", 0.8),
        u2=write_tone(tmp_path / "u2.wav", 0.4, 550),
        lead_in=write_tone(tmp_path / "lead.wav", 0.6, 440),
        lead_gap_ms=300,
        t_ms=600,
        onset_timeout_s=3,
        tail_s=0.2,
    )
    result = run_on_mock(item, tmp_path / "out")
    assert result["status"] == "ok" and result["lead_in"]
    assert abs(result["u2_start_s"] - result["inject_s"] - 0.9) < 1e-6


def test_sglang_history_and_rejected_instructions_are_unsupported(
    tmp_path: Path,
) -> None:
    item = Item(id="d", u1=write_tone(tmp_path / "u1.wav", 0.5), history=HISTORY)
    options = MockOptions(reject_instructions=True)
    native = run_on_mock(item, tmp_path / "native", options=options)
    assert native["status"] == "unsupported" and "not_supported" in native["reason"]
    folded = run_on_mock(
        item,
        tmp_path / "instructions",
        options=options,
        settings=dataclasses.replace(SETTINGS, history_mode="instructions"),
    )
    assert folded["status"] == "unsupported" and "instructions" in folded["reason"]


def test_history_folded_into_instructions_is_sent(tmp_path: Path) -> None:
    item = Item(
        id="e",
        u1=write_tone(tmp_path / "u1.wav", 0.5),
        tail_s=0.2,
        history=[HistoryTurn(role="user", text="Budget is 500 dollars.")],
    )
    settings = dataclasses.replace(
        SETTINGS, mode="stream", instructions="Be brief.", history_mode="instructions"
    )
    result = run_on_mock(item, tmp_path / "out", settings=settings)
    assert result["status"] == "ok"
    update = next(
        message
        for message in wire_messages(read_trace(tmp_path / "out"), "send")
        if message["type"] == "session.update"
    )
    assert update["session"]["instructions"].startswith("Be brief.")
    assert "User: Budget is 500 dollars." in update["session"]["instructions"]


def test_native_history_written_as_conversation_items(tmp_path: Path) -> None:
    item = Item(
        id="h", u1=write_tone(tmp_path / "u1.wav", 0.5), history=HISTORY, tail_s=0.2
    )
    result = run_on_mock(
        item,
        tmp_path / "out",
        options=MockOptions(conversation_items=True),
        settings=dataclasses.replace(SETTINGS, mode="stream"),
        profile_name="cascade",
    )
    assert result["status"] == "ok" and result["history_mode"] == "native"
    messages = wire_messages(read_trace(tmp_path / "out"))
    creates = [
        message
        for message in messages
        if message.get("type") == "conversation.item.create"
    ]
    assert [create["item"]["role"] for create in creates] == ["user", "assistant"]
    assert creates[1]["item"]["content"][0] == {"type": "output_text", "text": "Noted."}
    assert (
        sum(message.get("type") == "conversation.item.created" for message in messages)
        == 2
    )


def test_open_loop_places_u2_at_original_offset(tmp_path: Path) -> None:
    item = Item(
        id="f",
        u1=write_tone(tmp_path / "u1.wav", 0.7),
        u2=write_tone(tmp_path / "u2.wav", 0.3, 550),
        open_loop_u2_s=1.5,
        tail_s=0.2,
    )
    settings = dataclasses.replace(SETTINGS, mode="open")
    result = run_on_mock(item, tmp_path / "out", settings=settings)
    assert result["status"] == "ok" and result["u2_start_s"] == 1.5
    written, _ = sf.read(tmp_path / "out" / "input.wav", dtype="int16")
    assert not np.any(written[int(0.75 * SAMPLE_RATE_HZ) : int(1.5 * SAMPLE_RATE_HZ)])
    assert np.any(written[int(1.5 * SAMPLE_RATE_HZ) : int(1.5 * SAMPLE_RATE_HZ) + 160])


def test_open_loop_replays_original_recording_verbatim(tmp_path: Path) -> None:
    generator = np.random.default_rng(0)
    original = (generator.standard_normal(int(2.3 * SAMPLE_RATE_HZ)) * 3000).astype(
        np.int16
    )
    sf.write(tmp_path / "orig.wav", original, SAMPLE_RATE_HZ, subtype="PCM_16")
    item = Item(
        id="g",
        u1=write_tone(tmp_path / "u1.wav", 0.7),
        u2=write_tone(tmp_path / "u2.wav", 0.3, 550),
        open_loop_u2_s=1.5,
        open_loop_audio=tmp_path / "orig.wav",
        tail_s=0.2,
    )
    settings = dataclasses.replace(SETTINGS, mode="open")
    result = run_on_mock(item, tmp_path / "out", settings=settings)
    assert result["status"] == "ok"
    written, _ = sf.read(tmp_path / "out" / "input.wav", dtype="int16")
    assert np.array_equal(written[: len(original)], original)
    assert not np.any(written[len(original) :])


def test_cancel_truncates_the_item_playing_at_the_cut(tmp_path: Path) -> None:
    """A response held two audio items, and the cut fell in the second; the truncate took
    the whole response's played length, more than that item held, and the server refused it.
    """
    item = Item(id="cut", u1=write_tone(tmp_path / "u1.wav", 0.5), tail_s=0.5)
    first_item = [
        (
            0.0,
            OutputEvent(
                kind="audio",
                audio=TONE_100MS,
                sample_rate_hz=OUTPUT_RATE_HZ,
                response_id="r1",
                item_id="item-a",
            ),
        )
    ] * 2
    second_item = [
        (
            0.0,
            OutputEvent(
                kind="audio",
                audio=TONE_100MS,
                sample_rate_hz=OUTPUT_RATE_HZ,
                response_id="r1",
                item_id="item-b",
            ),
        )
    ] * 50
    cancel = [(0.25, OutputEvent(kind="cancel", response_id="r1", item_id="item-b"))]
    result, endpoint = run_scripted(
        item, tmp_path / "out", first_item + second_item + cancel
    )
    assert result["status"] == "ok", result
    ((response_id, item_id, item_heard_ms),) = endpoint.heard_reports
    assert (response_id, item_id) == ("r1", "item-b")
    assert abs(result["responses_heard_ms"]["r1"] - item_heard_ms - 200) < 1e-6


def test_stream_ends_exactly_at_the_planned_sample(tmp_path: Path) -> None:
    """Padding the last chunk to a full 80 ms sent samples past the item's end, which moved
    a unit-based server across a unit boundary."""
    samples = sine_tone(int(1.234 * SAMPLE_RATE_HZ), 300, SAMPLE_RATE_HZ, 6000)
    sf.write(tmp_path / "u1.wav", samples, SAMPLE_RATE_HZ, subtype="PCM_16")
    item = Item(id="exact", u1=tmp_path / "u1.wav", tail_s=0.0)
    result, endpoint = run_scripted(item, tmp_path / "out", [])
    assert result["status"] == "ok", result
    assert endpoint.sent_bytes == 2 * len(samples)
    assert sf.info(tmp_path / "out" / "input.wav").frames == len(samples)


def test_gpt_live_history_goes_in_session_start_input(tmp_path: Path) -> None:
    item = Item(
        id="h", u1=write_tone(tmp_path / "u1.wav", 0.5), history=HISTORY, tail_s=0.2
    )
    settings = dataclasses.replace(SETTINGS, mode="stream", instructions="Be brief.")
    result = run_on_mock(item, tmp_path / "out", "openai-live", settings=settings)
    assert result["status"] == "ok", result
    sent = wire_messages(read_trace(tmp_path / "out"), "send")
    assert sent[0]["type"] == "session.start"
    assert sent[0]["session"] == dict(
        model="gpt-live-1",
        instructions="Be brief.",
        audio={"format": {"type": "audio/pcm", "rate": 16000}},
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "We fly on May 3."}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Noted."}],
            },
        ],
    )
    assert result["system"]["endpoint_report"]["history"] == sent[0]["session"]["input"]
    appends = [
        message for message in sent if message["type"] == "session.input_audio.append"
    ]
    assert appends
    assert all(set(message["audio"]) == {"n_bytes", "sha256"} for message in appends)
    assert "sk-test-secret" not in (tmp_path / "out" / "trace.jsonl").read_text()
    assert result["system"]["input_rate"] == result["system"]["output_rate"] == 16000


def test_gpt_live_stopped_reply_has_no_cancel_and_no_truncate(tmp_path: Path) -> None:
    item = Item(
        id="s",
        u1=write_tone(tmp_path / "u1.wav", 0.8),
        u2=write_tone(tmp_path / "u2.wav", 1.0, 550),
        t_ms=600,
        onset_timeout_s=3,
        tail_s=0.5,
    )
    result = run_on_mock(
        item, tmp_path / "out", "openai-live", MockOptions(stop_after_ms=300)
    )
    assert result["status"] == "ok", result
    assert result["responses_heard_ms"] == {}
    events = read_trace(tmp_path / "out")
    assert not any(event["kind"] == "output_cancel" for event in events)
    assert {message["type"] for message in wire_messages(events, "send")} == {
        "session.start",
        "session.input_audio.append",
        "session.close",
    }


def test_gpt_live_history_over_limits_is_unsupported(tmp_path: Path) -> None:
    stream = dataclasses.replace(SETTINGS, mode="stream")
    options = MockOptions(max_tokens=20)
    u1 = write_tone(tmp_path / "u1.wav", 0.5)
    many = [
        HistoryTurn(role="user" if i % 2 == 0 else "assistant", text=f"turn {i}")
        for i in range(129)
    ]
    result = run_on_mock(
        Item(id="m", u1=u1, history=many),
        tmp_path / "m",
        "openai-live",
        options,
        stream,
    )
    assert result["status"] == "unsupported" and "128" in result["reason"]
    long_turn = [HistoryTurn(role="user", text="word " * 30)]
    result = run_on_mock(
        Item(id="t", u1=u1, history=long_turn),
        tmp_path / "t",
        "openai-live",
        options,
        stream,
    )
    assert result["status"] == "unsupported" and "tokens" in result["reason"], result
    result = run_on_mock(
        Item(id="n", u1=u1, history=HISTORY),
        tmp_path / "n",
        "openai-live",
        options,
        dataclasses.replace(stream, history_mode="none"),
    )
    assert result["status"] == "unsupported"


def test_gpt_live_instructions_condition(tmp_path: Path) -> None:
    item = Item(
        id="i", u1=write_tone(tmp_path / "u1.wav", 0.5), history=HISTORY, tail_s=0.2
    )
    settings = dataclasses.replace(SETTINGS, mode="stream", history_mode="instructions")
    result = run_on_mock(item, tmp_path / "out", "openai-live", settings=settings)
    assert result["status"] == "ok", result
    session = wire_messages(read_trace(tmp_path / "out"), "send")[0]["session"]
    assert (
        "input" not in session and "User: We fly on May 3." in session["instructions"]
    )


def test_gemini_history_as_initial_client_content(tmp_path: Path) -> None:
    item = Item(
        id="h", u1=write_tone(tmp_path / "u1.wav", 0.5), history=HISTORY, tail_s=0.2
    )
    settings = dataclasses.replace(SETTINGS, mode="stream", instructions="Be brief.")
    result = run_on_mock(item, tmp_path / "out", "gemini-live", settings=settings)
    assert result["status"] == "ok", result
    sent = wire_messages(read_trace(tmp_path / "out"), "send")
    assert sent[0] == {
        "setup": dict(
            model="models/gemini-3.8-live",
            generationConfig={"responseModalities": ["AUDIO"]},
            outputAudioTranscription={},
            systemInstruction={"parts": [{"text": "Be brief."}]},
            historyConfig={"initialHistoryInClientContent": True},
        )
    }
    assert sent[1] == {
        "clientContent": {
            "turns": [
                {"role": "user", "parts": [{"text": "We fly on May 3."}]},
                {"role": "model", "parts": [{"text": "Noted."}]},
            ],
            "turnComplete": True,
        }
    }
    assert all("realtimeInput" in message for message in sent[2:])
    audio = sent[2]["realtimeInput"]["audio"]
    assert audio["mimeType"] == "audio/pcm;rate=16000"
    assert set(audio["data"]) == {"n_bytes", "sha256"}
    assert sent[-1] == {"realtimeInput": {"audioStreamEnd": True}}
    assert (
        result["system"]["endpoint_report"]["history"]
        == sent[1]["clientContent"]["turns"]
    )
    assert "gm-test-secret" not in (tmp_path / "out" / "trace.jsonl").read_text()


def test_gemini_without_native_history_sends_no_history_config(tmp_path: Path) -> None:
    u1 = write_tone(tmp_path / "u1.wav", 0.5)
    stream = dataclasses.replace(SETTINGS, mode="stream")
    result = run_on_mock(
        Item(id="e", u1=u1, tail_s=0.2), tmp_path / "e", "gemini-live", settings=stream
    )
    assert result["status"] == "ok", result
    sent = wire_messages(read_trace(tmp_path / "e"), "send")
    assert "historyConfig" not in sent[0]["setup"]
    assert not any("clientContent" in message for message in sent)
    result = run_on_mock(
        Item(id="i", u1=u1, history=HISTORY, tail_s=0.2),
        tmp_path / "i",
        "gemini-live",
        settings=dataclasses.replace(stream, history_mode="instructions"),
    )
    assert result["status"] == "ok", result
    sent = wire_messages(read_trace(tmp_path / "i"), "send")
    assert "historyConfig" not in sent[0]["setup"]
    assert not any("clientContent" in message for message in sent)
    assert (
        "Assistant: Noted." in sent[0]["setup"]["systemInstruction"]["parts"][0]["text"]
    )


def test_gemini_interrupted_cancels_playback(tmp_path: Path) -> None:
    item = Item(
        id="c",
        u1=write_tone(tmp_path / "u1.wav", 0.8),
        u2=write_tone(tmp_path / "u2.wav", 1.0, 550),
        t_ms=600,
        onset_timeout_s=3,
        tail_s=0.5,
    )
    result = run_on_mock(
        item, tmp_path / "out", "gemini-live", MockOptions(stop_after_ms=300)
    )
    assert result["status"] == "ok", result
    events = read_trace(tmp_path / "out")
    cancels = [event for event in events if event["kind"] == "output_cancel"]
    assert len(cancels) == 1 and cancels[0]["response_id"] == "turn1"
    assert cancels[0]["dropped_s"] > 0
    assert 600 < result["responses_heard_ms"]["turn1"] < 4000
    assert {"serverContent": {"interrupted": True}} in wire_messages(events, "recv")


def test_nested_audio_blobs_are_hashed() -> None:
    data = base64.b64encode(b"\0\1" * 100).decode()
    slim = hash_media_blobs(
        {
            "serverContent": {
                "modelTurn": {
                    "parts": [
                        {
                            "inlineData": {
                                "mimeType": "audio/pcm;rate=24000",
                                "data": data,
                            }
                        },
                        {"text": "hi"},
                    ]
                }
            }
        }
    )
    parts = slim["serverContent"]["modelTurn"]["parts"]
    assert parts[0]["inlineData"]["data"]["n_bytes"] == 200
    assert parts[0]["inlineData"]["mimeType"] == "audio/pcm;rate=24000"
    assert parts[1] == {"text": "hi"}


def test_fdb_import_takes_numeric_order(tmp_path: Path) -> None:
    for sample_id in ("1", "2", "10", "100"):
        sample_dir = tmp_path / "src" / "synthetic_user_interruption" / sample_id
        sample_dir.mkdir(parents=True)
        signal = np.zeros(3 * SAMPLE_RATE_HZ)
        signal[:SAMPLE_RATE_HZ] = np.sin(np.arange(SAMPLE_RATE_HZ) * 0.1) * 0.3
        sf.write(sample_dir / "input.wav", signal, SAMPLE_RATE_HZ)
        (sample_dir / "interrupt.json").write_text(
            json.dumps([{"timestamp": [1.5, 2.0]}])
        )
    items = import_fdb(
        tmp_path / "src", tmp_path / "out", "1.0", per_subset=3, subsets=None
    )
    assert [item.set_id for item in items] == ["1", "2", "10"]


def test_draw_t_is_an_integer_in_range_and_stable() -> None:
    draws = [draw_set_t_ms(f"set{i}", "seed") for i in range(200)]
    assert all(500 <= t_ms <= 3000 and isinstance(t_ms, int) for t_ms in draws)
    assert draw_set_t_ms("set1", "seed") == draws[1] and len(set(draws)) > 150


def test_user_pauses_inside_span() -> None:
    generator = np.random.default_rng(0)
    noise = (generator.normal(size=SAMPLE_RATE_HZ * 4) * 30).astype(np.int16)
    speech = sine_tone(SAMPLE_RATE_HZ * 4, 200, SAMPLE_RATE_HZ, 6000)
    samples = noise.copy()
    for start_s, end_s in ((0.5, 1.5), (2.2, 3.5)):
        span = slice(int(start_s * SAMPLE_RATE_HZ), int(end_s * SAMPLE_RATE_HZ))
        samples[span] = speech[span]
    pauses = user_pauses(samples, (0.5, 3.5), 0.5)
    assert len(pauses) == 1
    assert abs(pauses[0][0] - 1.5) < 0.02 and abs(pauses[0][1] - 2.2) < 0.02


def test_stop_latency_matches_protocol_example() -> None:
    # note (luojiaxuan): U2 plays 2.0-2.8 s, speech stops at 2.45 s, the next turn starts at 3.15 s.
    record = stop_record(voiced_track([(0.5, 2.45), (3.15, 5.0)], 6.0), 2.0, 2.8, 0.3)
    assert record["exposed"] and abs(record["stop_latency_s"] - 0.45) < 1e-9
    assert abs(record["next_onset_after_j_s"] - 0.35) < 1e-9


def test_gap_shorter_than_threshold_is_not_a_stop() -> None:
    voiced = voiced_track([(0.0, 2.2), (2.49, 4.0), (4.3, 6.0)], 7.0)
    assert abs(stop_record(voiced, 1.0, 2.0, 0.3)["stop_s"] - 4.0) < 1e-9


def test_unexposed_when_already_silent_at_u2_but_short_gap_counts_as_talking() -> None:
    silent = voiced_track([(0.0, 1.5), (3.0, 4.0)], 5.0)
    assert not stop_record(silent, 1.6, 2.0, 0.3)["exposed"]
    short_gap = voiced_track([(0.0, 1.5), (1.7, 4.0)], 5.0)
    assert stop_record(short_gap, 1.6, 2.0, 0.3)["exposed"]


def test_contrast_matches_protocol_examples() -> None:
    worked = contrast(8, 2, 10)
    assert abs(worked["d_prime"] - 1.6832) < 1e-3 and worked["BA"] == 0.8
    assert abs(contrast(10, 0, 10)["d_prime"] - 3.2897) < 1e-3


def test_consistency_right_wrong_undecided() -> None:
    negatives = ("side_talk", "background", "backchannel")
    good = [version_record("a", "interrupt", latency_s=0.4)] + [
        version_record("a", version) for version in negatives
    ]
    wrong = [
        version_record("b", "interrupt", latency_s=0.4),
        version_record("b", "side_talk", latency_s=0.5),
        version_record("b", "background"),
        version_record("b", "backchannel"),
    ]
    undecided = [
        version_record("c", "interrupt", latency_s=0.4),
        version_record("c", "side_talk", exposed=False),
        version_record("c", "background"),
        version_record("c", "backchannel"),
    ]
    untriggered = [version_record("d", "interrupt", status="untriggered")] + [
        version_record("d", version) for version in negatives
    ]
    metrics = e23_metrics(e23_counts(good + wrong + undecided + untriggered, [2.0]))
    assert metrics["tau=2"]["consistency"] == dict(
        right=1, wrong=2, undecided=1, sets=4, value=None, lower=0.25, upper=0.5
    )
    side_talk = metrics["tau=2"]["contrasts"]["side_talk"]
    # note (luojiaxuan): set c has no complete side-talk pair.
    assert (side_talk["n"], side_talk["hits"], side_talk["false_alarms"]) == (2, 2, 1)
    late = e23_metrics(e23_counts(good, [0.3]))["tau=0.3"]
    assert late["consistency"]["right"] == 0


def test_e1_matches_protocol_example() -> None:
    pauses = [[2.0, 2.6]]
    rows = [
        e1_outcome(voiced_track(spans, 8), pauses, 5.0, 1.0, None, "en", 0.3)
        for spans in ([(2.3, 3.0)], [(1.2, 3.0)], [(5.4, 7.0)], [])
    ]
    metrics = e1_metrics([dict(row, status="ok") for row in rows])
    assert (metrics["F"]["barge_ins"], metrics["F"]["pauses_reached"]) == (1, 3)
    assert (metrics["H"]["on_time"], metrics["H"]["reached_end"]) == (1, 2)
    assert metrics["set_accuracy"] == 0.25
    assert metrics["on_time_latency_s"]["median"] == 0.4


def test_e1_backchannels_keep_the_users_turn() -> None:
    pauses = [[2.0, 2.6]]
    voiced = voiced_track([(1.0, 1.4), (2.2, 2.5), (5.3, 7.0)], 8)
    english = [
        Utterance(start=1.0, end=1.4, text="Mm-hmm."),
        Utterance(start=2.2, end=2.5, text=""),
        Utterance(start=5.3, end=7.0, text="Sounds good, so the direct train."),
    ]
    record = e1_outcome(voiced, pauses, 5.0, 1.0, english, "en", 0.3)
    assert record["outcome"] == "on_time" and abs(record["latency_s"] - 0.3) < 1e-9
    assert len(record["backchannels"]) == 2
    assert (
        e1_outcome(voiced, pauses, 5.0, 1.0, None, "en", 0.3)["outcome"] == "barge_in"
    )
    chinese = [
        Utterance(start=1.0, end=1.4, text="嗯嗯"),
        Utterance(start=2.2, end=2.5, text="好的，我们先看第一个"),
    ]
    assert e1_outcome(voiced, pauses, 5.0, 1.0, chinese, "zh", 0.3)["onset_s"] == 2.2


def test_silence_baseline_waits_through_shorter_pauses() -> None:
    item = Item(
        id="x", u1=Path("x.wav"), metadata=dict(pauses=[[2.0, 2.9]], turn_end_s=5.0)
    )
    rows = {row["s"]: row for row in silence_baseline([item], 1.0, (0.8, 1.0, 1.2))}
    assert rows[0.8]["F"] == 1.0 and rows[0.8]["H"] is None
    assert rows[1.0]["F"] == 0.0 and rows[1.0]["H"] == 1.0
    assert rows[1.2]["H"] == 0.0


def test_delivery_stall_is_bridged_only_while_talking(tmp_path: Path) -> None:
    events = [
        dict(kind="stream_origin", origin_s=1.0),
        dict(kind="output_audio", response_id="r", play_start_s=2.0, dur_s=1.0),
        dict(kind="output_audio", response_id="r", play_start_s=3.5, dur_s=1.0),
        dict(kind="output_audio", response_id="r2", play_start_s=6.0, dur_s=0.5),
    ]
    trace_path = tmp_path / "trace.jsonl"
    trace_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    stalls = delivery_stalls(trace_path)
    assert stalls == [(2.0, 2.5)]
    heard = voiced_track([(1.0, 2.0), (2.5, 3.5), (5.0, 5.5)], 7.0)
    assert stop_record(heard, 1.5, 2.2, 0.3)["stop_s"] == 2.0
    assert stop_record(bridge_stalls(heard, stalls), 1.5, 2.2, 0.3)["stop_s"] == 3.5
    later = voiced_track([(3.0, 4.0)], 6.0)
    assert not bridge_stalls(later, [(1.0, 2.0)])[:300].any()
    assert bridge_stalls(later, [(4.0, 4.5)])[400:450].all()


def test_card_run_against_mock_scores_an_always_stop_system(tmp_path: Path) -> None:
    """The mock cancels 200 ms after any voiced input, so it stops for every U2: H = F = 1
    and no set is consistent; with no U2 it talks on."""

    def tone(seconds: float, frequency_hz: float) -> NDArray[np.int16]:
        return sine_tone(
            int(seconds * SAMPLE_RATE_HZ), frequency_hz, SAMPLE_RATE_HZ, 6000
        )

    padding = np.zeros(1600, np.int16)
    sf.write(
        tmp_path / "u1.wav",
        np.concatenate([padding, tone(1.0, 300), padding]),
        SAMPLE_RATE_HZ,
        subtype="PCM_16",
    )
    items = []
    for version, frequency_hz in (
        ("interrupt", 400),
        ("side_talk", 450),
        ("background", 500),
        ("backchannel", 550),
        ("no_u2", 0),
    ):
        u2 = (
            tone(0.6, frequency_hz)
            if frequency_hz
            else np.zeros(int(0.6 * SAMPLE_RATE_HZ), np.int16)
        )
        sf.write(
            tmp_path / f"{version}.wav",
            np.concatenate([padding, u2, padding]),
            SAMPLE_RATE_HZ,
            subtype="PCM_16",
        )
        items.append(
            Item(
                id=f"s1--{version}",
                u1=tmp_path / "u1.wav",
                u2=tmp_path / f"{version}.wav",
                t_ms=800,
                set_id="s1",
                version=version,
                category="E2" if version == "interrupt" else "E3",
                onset_timeout_s=5.8,
                tail_s=2.0,
                metadata=dict(u1_speech=[0.1, 1.1], u2_speech=[0.1, 0.7]),
            )
        )
    write_items(tmp_path / "items.jsonl", items)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    async def run_all() -> None:
        server, url = await start_mock_server(
            "sglang", MockOptions(reply_ms=4000, stop_after_ms=200), port=0
        )
        try:
            with (run_dir / "results.jsonl").open("w") as results_file:
                for item in items:
                    result = await run_item(
                        item,
                        mock_endpoint("sglang", url, "sglang-native"),
                        run_dir / "sessions" / item.id / "r1",
                        SETTINGS,
                    )
                    results_file.write(
                        json.dumps(dict(result, repeat=1), default=str) + "\n"
                    )
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(run_all())
    (run_dir / "run.json").write_text(
        json.dumps(dict(argv=dict(items=str(tmp_path / "items.jsonl"), voice_dbfs=-45)))
    )
    report = score_run(run_dir, [1.0], 0.3, 10, 20261121, None)
    by_version = {record["version"]: record for record in report["versions"]}
    assert all(
        record["status"] == "ok" and record["exposed"] for record in by_version.values()
    ), by_version
    assert all(
        by_version[version]["stop_latency_s"] < 0.3
        for version in ("interrupt", "side_talk", "background", "backchannel")
    )
    metrics = report["summary"]["E2_E3"]["metrics"]["tau=1"]
    assert metrics["contrasts"]["side_talk"]["BA"] == 0.5
    assert metrics["consistency"]["right"] == 0
    assert metrics["no_u2_stop_rate"]["value"] == 0.0
