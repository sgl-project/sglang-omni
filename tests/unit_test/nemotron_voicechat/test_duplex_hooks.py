# SPDX-License-Identifier: Apache-2.0
"""Model hooks preserve audio content and session lifetime across units."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from sglang_omni.models.nemotron_voicechat.code2wav_stream import StreamingCodec
from sglang_omni.models.nemotron_voicechat.conformer import StreamingPerception
from sglang_omni.models.nemotron_voicechat.duplex_hooks import (
    CodecHooks,
    PerceptionHooks,
)
from sglang_omni.models.tools.runner import ToolRunner
from sglang_omni.models.tools.session import ToolHooks
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import TOOL, TOOL_CALL, TOOL_RESPONSE
from sglang_omni.proto.tools import ToolCall, tool_call_chunk, tool_responses_of
from sglang_omni.scheduling.session import DEFAULT_MAX_CONCURRENCY, SessionContext


def stage_payload(
    fields: dict[str, torch.Tensor | bytes | str | int | bool | None] | None = None,
) -> StagePayload:
    return StagePayload("unit", OmniRequest(None), fields or {})


def audio_chunk(pcm: bytes = bytes(2560), *, eos: bool = False) -> TimedChunk:
    return TimedChunk("audio", 0, len(pcm) / 32, 0, pcm, "pcm16", eos)


def test_perception_preserves_pcm_and_drains_without_an_extra_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    input_waveforms: list[torch.Tensor] = []

    def encode_frame(waveform: torch.Tensor) -> torch.Tensor:
        input_waveforms.append(waveform.clone())
        return waveform.mean().repeat(1, 4)

    stream = Mock(spec=StreamingPerception, push=encode_frame)
    monkeypatch.setattr(
        "sglang_omni.models.nemotron_voicechat.duplex_hooks.GraphPerception",
        Mock(return_value=stream),
    )
    hooks = PerceptionHooks(Mock(), max_open_sessions=1)
    session_identity = SessionIdentity("perception")
    hooks.open(session_identity, OmniRequest(None))
    context = SessionContext(
        session_identity=session_identity,
        cancelled=threading.Event(),
        emit=Mock(),
    )
    first_output = hooks.append(
        audio_chunk(b"\x00\x80" * 1280), stage_payload(), context
    )
    response = {"responses": [{"id": "call_1_0", "name": "f", "response": 1}]}
    for turn in (41, 42, 42):
        payload = response if turn == 42 else {"responses": [{"id": "stale"}]}
        hooks.control(
            session_identity,
            TimedChunk(TOOL, 0, 0, 0, payload, TOOL_RESPONSE, turn=turn),
        )
    hooks.control(
        session_identity,
        TimedChunk("control", 0, 0, 0, {"type": "interrupt"}, "session", turn=41),
    )
    second_output = hooks.append(audio_chunk(), stage_payload(), context)
    assert second_output.data["tool_response"] == {
        "responses": response["responses"] * 2
    }
    final_output = hooks.append(audio_chunk(b"", eos=True), stage_payload(), context)
    torch.testing.assert_close(first_output.data["acoustic"], -torch.ones(1, 4))
    torch.testing.assert_close(second_output.data["acoustic"], torch.zeros(1, 4))
    assert len(input_waveforms) == 2
    assert final_output.data == {"acoustic": None, "eos": True}
    with pytest.raises(ValueError, match="already ended"):
        hooks.append(audio_chunk(), stage_payload(), context)
    # note (Junnan Li): A tool response can return after the user's audio ended; it must not fail the session.
    hooks.control(
        session_identity,
        TimedChunk(TOOL, 0, 0, 0, {"responses": []}, TOOL_RESPONSE, turn=1),
    )
    hooks.close(session_identity)
    assert hooks.usage(session_identity).bytes == 0


def test_perception_sessions_own_independent_stream_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_stream = Mock(spec=StreamingPerception)
    first_stream.push.return_value = torch.full((1, 4), 1.0)
    second_stream = Mock(spec=StreamingPerception)
    second_stream.push.return_value = torch.full((1, 4), 2.0)
    monkeypatch.setattr(
        "sglang_omni.models.nemotron_voicechat.duplex_hooks.GraphPerception",
        Mock(side_effect=[first_stream, second_stream]),
    )
    hooks = PerceptionHooks(Mock(), max_open_sessions=2)
    first_session = SessionIdentity("first")
    second_session = SessionIdentity("second")
    hooks.open(first_session, OmniRequest(None))
    hooks.open(second_session, OmniRequest(None))

    def session_context(session_identity: SessionIdentity) -> SessionContext:
        return SessionContext(
            session_identity=session_identity,
            cancelled=threading.Event(),
            emit=Mock(),
        )

    first_output = hooks.append(
        audio_chunk(b"\x01\x00" * 1280),
        stage_payload(),
        session_context(first_session),
    )
    second_output = hooks.append(
        audio_chunk(b"\x02\x00" * 1280),
        stage_payload(),
        session_context(second_session),
    )
    torch.testing.assert_close(first_output.data["acoustic"], torch.full((1, 4), 2.0))
    torch.testing.assert_close(second_output.data["acoustic"], torch.full((1, 4), 1.0))
    first_stream.push.assert_called_once()
    second_stream.push.assert_called_once()

    hooks.close(first_session)
    hooks.close(second_session)
    assert len(hooks.available_streams) == 2


@pytest.mark.parametrize(
    "chunk",
    [
        audio_chunk(b""),
        audio_chunk(b"1"),
        audio_chunk(b"12"),
        audio_chunk(bytes(2562)),
        replace(audio_chunk(), modality="text"),
        replace(audio_chunk(), format="float32"),
    ],
)
def test_perception_rejects_invalid_audio_before_model_execution(
    monkeypatch: pytest.MonkeyPatch,
    chunk: TimedChunk,
) -> None:
    stream = Mock(spec=StreamingPerception)
    monkeypatch.setattr(
        "sglang_omni.models.nemotron_voicechat.duplex_hooks.GraphPerception",
        Mock(return_value=stream),
    )
    hooks = PerceptionHooks(Mock(), max_open_sessions=1)
    session_identity = SessionIdentity("invalid-input")
    hooks.open(session_identity, OmniRequest(None))
    context = SessionContext(
        session_identity=session_identity, cancelled=threading.Event(), emit=Mock()
    )
    with pytest.raises(ValueError):
        hooks.append(chunk, stage_payload(), context)
    stream.push.assert_not_called()


class ConstantFrameDecoder:
    samples_per_frame = 1764
    num_quantizers = 1

    def required_context_frames(self, holdback_samples: int) -> int:
        return (holdback_samples + self.samples_per_frame - 1) // self.samples_per_frame

    def __call__(self, code_frames: torch.Tensor) -> torch.Tensor:
        return code_frames[:, 0].float().repeat_interleave(self.samples_per_frame) / 100


def test_codec_matches_offline_samples_including_final_tail() -> None:
    decoder = ConstantFrameDecoder()
    hooks = CodecHooks(decoder, "cpu")
    session_identity = SessionIdentity("codec")
    hooks.open(session_identity, OmniRequest(None))
    reference = StreamingCodec(decoder, "cpu", chunk_frames=(1,))
    output_chunks: list[TimedChunk] = []
    context = SessionContext(
        session_identity=session_identity,
        cancelled=threading.Event(),
        emit=output_chunks.append,
    )
    expected_packets: list[bytes] = []
    actual_packets: list[bytes] = []
    for frame_index in range(50):
        codes = torch.tensor([[frame_index]])
        output = hooks.append(audio_chunk(), stage_payload({"codes": codes}), context)
        actual_packets.append(output.data["pcm"])
        reference_audio = reference.push(codes)
        expected_packets.append(
            (reference_audio.numpy() * 32767).astype("<i2").tobytes()
        )
    output = hooks.append(
        audio_chunk(b"", eos=True), stage_payload({"eos": True}), context
    )
    actual_packets.append(output.data["pcm"])
    expected_packets.append((reference.flush().numpy() * 32767).astype("<i2").tobytes())
    assert b"".join(actual_packets) == b"".join(expected_packets)
    assert sum(map(len, actual_packets)) == 50 * 1764 * 2
    assert len(output_chunks) == 51
    assert output_chunks[-1].eos
    hooks.close(session_identity)
    assert hooks.usage(session_identity).bytes == 0


def test_codec_memory_stays_bounded_and_reopen_clears_audio_history() -> None:
    hooks = CodecHooks(ConstantFrameDecoder(), "cpu")
    session_identity = SessionIdentity("bounded-codec")
    hooks.open(session_identity, OmniRequest(None))
    context = SessionContext(
        session_identity=session_identity, cancelled=threading.Event(), emit=Mock()
    )
    for frame_index in range(100):
        hooks.append(
            audio_chunk(),
            stage_payload({"codes": torch.tensor([[frame_index]])}),
            context,
        )
        assert (
            hooks.usage(session_identity).bytes <= 16 * torch.tensor(0).element_size()
        )
    hooks.append(audio_chunk(b"", eos=True), stage_payload({"eos": True}), context)
    with pytest.raises(ValueError, match="already ended"):
        hooks.append(
            audio_chunk(),
            stage_payload({"codes": torch.zeros(1, 1, dtype=torch.long)}),
            context,
        )
    hooks.close(session_identity)
    hooks.open(session_identity, OmniRequest(None))
    output = hooks.append(
        audio_chunk(),
        stage_payload({"codes": torch.zeros(1, 1, dtype=torch.long)}),
        context,
    )
    assert output.data["pcm"] == bytes((1764 - 256) * 2)


@pytest.mark.parametrize("reply_turn", [None, 42])
def test_codec_preserves_reply_turn_separately_from_call_ids(reply_turn) -> None:
    hooks = CodecHooks(ConstantFrameDecoder(), "cpu")
    session_identity = SessionIdentity("tool-codec")
    hooks.open(session_identity, OmniRequest(None))
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=session_identity,
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    calls = [{"name": "f", "arguments": {"x": 1}}, {"name": "g", "arguments": {}}]
    hooks.append(
        TimedChunk("audio", 8000, 80, 100, bytes(2560), "pcm16", turn=reply_turn),
        stage_payload(
            {"codes": torch.zeros(1, 1, dtype=torch.long), "tool_calls": calls}
        ),
        context,
    )
    hooks.append(
        TimedChunk("audio", 8080, 80, 101, bytes(2560), "pcm16", turn=reply_turn),
        stage_payload(
            {"codes": torch.zeros(1, 1, dtype=torch.long), "tool_calls": calls[:1]}
        ),
        context,
    )
    tool_chunks = [chunk for chunk in emitted if chunk.format == TOOL_CALL]
    assert [chunk.modality for chunk in tool_chunks] == [TOOL, TOOL]
    assert tool_chunks[0].payload == {
        "calls": [
            {"id": "call_1_0", "name": "f", "arguments": {"x": 1}},
            {"id": "call_1_1", "name": "g", "arguments": {}},
        ]
    }
    assert [chunk.turn for chunk in emitted] == [reply_turn] * 4
    assert tool_chunks[1].payload["calls"][0]["id"] == "call_2_0"
    assert [chunk.format for chunk in emitted if chunk.format != TOOL_CALL] == [
        "voicechat",
        "voicechat",
    ]

    assert [chunk.t_start_ms for chunk in emitted] == [8000, 8000, 8080, 8080]
    assert [chunk.seq for chunk in emitted] == [100, 100, 101, 101]
    assert all(chunk.duration_ms == 0 for chunk in tool_chunks)
    responses = []
    tool_hooks = ToolHooks(
        ToolRunner({"f": lambda arguments: arguments, "g": lambda arguments: arguments})
    )
    tool_context = SessionContext(
        session_identity=SessionIdentity("tools"),
        cancelled=threading.Event(),
        emit=responses.append,
    )
    for tool_chunk in tool_chunks:
        tool_hooks.append(tool_chunk, stage_payload(), tool_context)
    assert [response.turn for response in responses] == [reply_turn, reply_turn]
    assert [response["id"] for response in responses[0].payload["responses"]] == [
        "call_1_0",
        "call_1_1",
    ]


def test_cancelled_tool_releases_append_but_keeps_its_slot_until_return() -> None:
    """A timed-out tool held up close and still ran the next call after returning."""
    entered = threading.Event()
    release = threading.Event()
    running: list[threading.Thread] = []
    later_call = Mock(return_value=1)

    def blocked(arguments: dict[str, int]) -> bool:
        running.append(threading.current_thread())
        entered.set()
        return release.wait(10)

    hooks = ToolHooks(ToolRunner({"blocked": blocked, "later": later_call}))
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=SessionIdentity("fresh"),
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    calls = [
        ToolCall(id="1", name="blocked", arguments={}),
        ToolCall(id="2", name="later", arguments={}),
    ]
    with ThreadPoolExecutor(max_workers=1) as worker:
        try:
            for i in range(DEFAULT_MAX_CONCURRENCY):
                entered.clear()
                old = replace(
                    context,
                    session_identity=SessionIdentity("old", i),
                    cancelled=threading.Event(),
                )
                append = worker.submit(
                    hooks.append, tool_call_chunk(calls, turn=1), stage_payload(), old
                )
                assert entered.wait(2)
                old.cancelled.set()
                append.result(timeout=2)
            hooks.append(tool_call_chunk(calls[1:], turn=2), stage_payload(), context)
            assert tool_responses_of(emitted[0])[0].response == {
                "error": "tool stage busy"
            }
        finally:
            release.set()
    for thread in running:
        thread.join(timeout=2)
        assert not thread.is_alive()
    later_call.assert_not_called()
    hooks.append(tool_call_chunk(calls[1:], turn=3), stage_payload(), context)
    assert [chunk.turn for chunk in emitted] == [2, 3]
    assert tool_responses_of(emitted[1])[0].response == 1
    later_call.assert_called_once_with({})


def test_cancelled_async_tool_can_clean_up() -> None:
    """Cancelling an append used to leave a cooperative async tool waiting forever."""
    entered = threading.Event()
    cleaned = threading.Event()

    async def blocked(arguments: dict[str, int]) -> None:
        entered.set()
        try:
            await asyncio.wait_for(asyncio.Event().wait(), timeout=6)
        finally:
            cleaned.set()

    hooks = ToolHooks(ToolRunner({"blocked": blocked}))
    emitted: list[TimedChunk] = []
    context = SessionContext(
        session_identity=SessionIdentity("call"),
        cancelled=threading.Event(),
        emit=emitted.append,
    )
    call = ToolCall(id="1", name="blocked", arguments={})
    with ThreadPoolExecutor(max_workers=1) as worker:
        append = worker.submit(
            hooks.append, tool_call_chunk([call], turn=1), stage_payload(), context
        )
        assert entered.wait(2)
        context.cancelled.set()
        append.result(timeout=2)
        assert cleaned.wait(2)
        assert not emitted


def test_codec_empty_session_drains_without_audio() -> None:
    hooks = CodecHooks(ConstantFrameDecoder(), "cpu")
    session_identity = SessionIdentity("empty-codec")
    hooks.open(session_identity, OmniRequest(None))
    emitted_chunks: list[TimedChunk] = []
    context = SessionContext(
        session_identity=session_identity,
        cancelled=threading.Event(),
        emit=emitted_chunks.append,
    )
    output = hooks.append(
        audio_chunk(b"", eos=True), stage_payload({"eos": True}), context
    )
    assert output.data["pcm"] == b""
    assert emitted_chunks[-1].eos
    assert emitted_chunks[-1].duration_ms == 0


def test_codec_sessions_keep_history_and_completion_independent() -> None:
    hooks = CodecHooks(ConstantFrameDecoder(), "cpu")
    first_session = SessionIdentity("first-codec")
    second_session = SessionIdentity("second-codec")
    hooks.open(first_session, OmniRequest(None))
    hooks.open(second_session, OmniRequest(None))

    def session_context(session_identity: SessionIdentity) -> SessionContext:
        return SessionContext(
            session_identity=session_identity,
            cancelled=threading.Event(),
            emit=Mock(),
        )

    first_output = hooks.append(
        audio_chunk(),
        stage_payload({"codes": torch.tensor([[1]])}),
        session_context(first_session),
    )
    second_output = hooks.append(
        audio_chunk(),
        stage_payload({"codes": torch.tensor([[2]])}),
        session_context(second_session),
    )
    assert first_output.data["pcm"] != second_output.data["pcm"]
    hooks.append(
        audio_chunk(b"", eos=True),
        stage_payload({"eos": True}),
        session_context(first_session),
    )
    continued = hooks.append(
        audio_chunk(),
        stage_payload({"codes": torch.tensor([[3]])}),
        session_context(second_session),
    )
    assert continued.data["pcm"]


@pytest.mark.accelerator
@pytest.mark.parametrize(
    "device",
    [
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA graph requires GPU"
            ),
        ),
        pytest.param(
            "xpu",
            marks=pytest.mark.skipif(
                not torch.xpu.is_available(), reason="XPU graph requires an Intel GPU"
            ),
        ),
    ],
)
@torch.inference_mode()
def test_codec_replay_matches_eager_for_changing_codes(device: str) -> None:
    def decode_codes(codes: torch.Tensor) -> torch.Tensor:
        return codes.float().sin().sum(-1).repeat_interleave(4)

    hooks = CodecHooks(decode_codes, device)
    for frame_count in [1, 15, 16, 16, 16]:
        codes = torch.randint(0, 100, (frame_count, 8), device=device)
        torch.testing.assert_close(
            hooks.decode(codes), decode_codes(codes), rtol=0, atol=0
        )
    assert hooks.decode_graph is not None
