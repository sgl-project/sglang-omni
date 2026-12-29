# SPDX-License-Identifier: Apache-2.0
"""VoiceChat stages as separate Session nodes: frame hand-off, end of input and late outputs."""

import asyncio
import threading
from dataclasses import replace
from unittest.mock import Mock

import msgpack
import pytest
import torch
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.nemotron_voicechat import duplex_config
from sglang_omni.models.nemotron_voicechat.duplex_ar import (
    DuplexTalkerRunner,
    DuplexThinkerRunner,
    TalkerAdapter,
    ThinkerAdapter,
)
from sglang_omni.models.nemotron_voicechat.duplex_config import (
    STAGES,
    TOOL_STAGE,
    VOICECHAT_NODE,
    NemotronVoiceChatDuplexPipelineConfig,
    NemotronVoiceChatToolPipelineConfig,
)
from sglang_omni.models.nemotron_voicechat.duplex_hooks import (
    CodecHooks,
    PerceptionHooks,
    PerceptionState,
)
from sglang_omni.models.nemotron_voicechat.fusion import AddFusion
from sglang_omni.models.nemotron_voicechat.payload_types import (
    FRAME_FORMAT,
    INPUT_END_FORMAT,
    VOICECHAT_FORMAT,
)
from sglang_omni.models.nemotron_voicechat.realtime import make_adapter
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SESSION_METADATA_KEY,
    OutputChunk,
    SessionIdentity,
    SessionOperation,
    TimedChunk,
)
from sglang_omni.proto.streams import TOOL_CALL, TOOL_RESPONSE
from sglang_omni.scheduling.session import SessionContext
from sglang_omni.serve.realtime.output import AudioDelta, OutputEvent, ResponseFinished

SESSION = SessionIdentity("nodes")
FRAME_BYTES = 2560


def audio_chunk(seq: int, pcm: bytes = bytes(FRAME_BYTES), eos: bool = False):
    return TimedChunk("audio", 80 * seq, 80, seq, pcm, "pcm16", eos)


def over_the_wire(chunk: TimedChunk) -> TimedChunk:
    return TimedChunk(**msgpack.unpackb(msgpack.packb(chunk.to_dict())))


def make_payload(chunk: TimedChunk, stages: tuple[str, ...]) -> StagePayload:
    operation = SessionOperation("append", SESSION, stages, chunk)
    return StagePayload(
        "unit",
        OmniRequest(None, metadata={SESSION_METADATA_KEY: operation.to_dict()}),
        {},
    )


def make_context(emitted: list[TimedChunk]) -> SessionContext:
    return SessionContext(
        session_identity=SESSION, cancelled=threading.Event(), emit=emitted.append
    )


def perceive(
    chunks: list[TimedChunk], stages: tuple[str, ...]
) -> tuple[list[TimedChunk], list[StagePayload]]:
    hooks = PerceptionHooks(Mock(), max_open_sessions=0)
    stream = Mock()
    stream.push.side_effect = lambda waveform: waveform[:, :4] + stream.push.call_count
    hooks.states[SESSION] = PerceptionState(stream=stream)
    emitted: list[TimedChunk] = []
    results = [
        hooks.append(chunk, make_payload(chunk, stages), make_context(emitted))
        for chunk in chunks
    ]
    return emitted, results


def test_perception_hands_frames_on_only_from_its_own_node() -> None:
    chunks = [audio_chunk(0), audio_chunk(1), audio_chunk(2, b"", eos=True)]
    shared, shared_results = perceive(chunks, tuple(STAGES))
    assert shared == []
    emitted, node_results = perceive(chunks, ("perception",))
    assert [result.data for result in node_results] == [{}] * 3
    assert [chunk.format for chunk in emitted] == [
        FRAME_FORMAT,
        FRAME_FORMAT,
        INPUT_END_FORMAT,
    ]
    assert not any(chunk.eos for chunk in emitted)
    assert emitted[-1].payload == {"frame_count": 2}
    for frame, result in zip(emitted[:2], shared_results):
        acoustic = torch.frombuffer(
            bytearray(over_the_wire(frame).payload["acoustic"]), dtype=torch.float32
        )
        assert torch.equal(acoustic, result.data["acoustic"].reshape(-1))


def test_final_frame_with_audio_counts_before_the_input_end() -> None:
    emitted, _ = perceive([audio_chunk(0), audio_chunk(1, eos=True)], ("perception",))
    assert [chunk.format for chunk in emitted] == [
        FRAME_FORMAT,
        FRAME_FORMAT,
        INPUT_END_FORMAT,
    ]
    assert emitted[-1].payload == {"frame_count": 2}
    assert not any("eos" in frame.payload for frame in emitted[:2])


def make_thinker() -> ThinkerAdapter:
    embeddings = torch.nn.Embedding.from_pretrained(
        torch.arange(40).float().reshape(10, 4)
    )
    runner = object.__new__(DuplexThinkerRunner)
    runner.model = Mock(
        llm=Mock(
            get_input_embeddings=Mock(return_value=embeddings),
            config=Mock(vocab_size=10),
        ),
        fusion=AddFusion(
            {
                "duplex_user_channel_weight": 2,
                "duplex_text_channel_weight": 3,
                "duplex_function_channel_weight": 5,
            }
        ),
    )
    tokenizer = Mock(spec=PreTrainedTokenizerBase, all_special_ids=[0])
    tokenizer.convert_tokens_to_ids.return_value = 0
    tokenizer.decode.side_effect = lambda token_ids: "x" * len(token_ids)
    tokenizer.encode.return_value = [8, 9]
    adapter = ThinkerAdapter(
        runner,
        prompt_token_ids=[1, 2],
        pad_token_id=0,
        tokenizer=tokenizer,
        context_length=32,
    )
    adapter.open(SESSION, OmniRequest(None))
    return adapter


def test_thinker_node_matches_the_shared_route_and_commits_each_frame_once() -> None:
    node, shared = make_thinker(), make_thinker()
    tool_response = {"responses": [{"id": "1", "name": "f", "response": {"y": 2}}]}
    response_event = TimedChunk("tool", 0, 0, 0, tool_response, format=TOOL_RESPONSE)
    for seq in range(4):
        acoustic = torch.full((1, 4), seq + 0.5)
        chunk = over_the_wire(
            replace(
                audio_chunk(seq),
                payload={"acoustic": acoustic.numpy().tobytes()},
                format=FRAME_FORMAT,
            )
        )
        node_payload = make_payload(chunk, ("thinker",))
        shared_payload = StagePayload(
            "shared", OmniRequest(None), {"acoustic": acoustic}
        )
        if seq == 1:
            shared.control(SESSION, response_event)
        elif seq == 2:
            shared_payload.data["tool_response"] = tool_response
            node.control(SESSION, response_event)
        else:
            pass
        node.prepare_unit(SESSION, chunk, node_payload)
        shared.prepare_unit(SESSION, audio_chunk(seq), shared_payload)
        requests = [
            node.build(SESSION, chunk, node_payload),
            shared.build(SESSION, audio_chunk(seq), shared_payload),
        ]
        for request in requests:
            request.output_ids, request.function_ids = [seq + 1], [7]
        (frame,) = node.flush(SESSION, requests[0])
        assert node.result(SESSION, requests[0]).data == {}
        assert list(shared.flush(SESSION, requests[1])) == []
        expected = shared.result(SESSION, requests[1]).data
        del expected["acoustic"]
        assert expected.pop("tool_calls") == []
        frame = over_the_wire(frame)
        assert (frame.format, frame.seq) == (FRAME_FORMAT, seq)
        assert frame.payload == expected
    node_state, shared_state = node.states[SESSION], shared.states[SESSION]
    assert node_state.text_token_ids == shared_state.text_token_ids == [1, 2, 3, 4]
    assert torch.equal(
        torch.cat(node_state.fusion_rows), torch.cat(shared_state.fusion_rows)
    )


def test_thinker_node_sends_each_closed_call_to_the_tool_stage() -> None:
    adapter = make_thinker()
    call = {"name": "f", "arguments": {"x": 1}}
    frame_calls = iter([[call, call], [], [call]])

    def complete_frame(identity: SessionIdentity, request: Mock) -> StagePayload:
        return StagePayload(
            "unit", OmniRequest(None), {"tool_calls": next(frame_calls)}
        )

    adapter.complete_frame = complete_frame
    emitted: list[TimedChunk] = []
    for seq in range(3):
        adapter.states[SESSION].frame_chunk = replace(
            audio_chunk(seq), payload={}, format=FRAME_FORMAT
        )
        emitted.extend(adapter.flush(SESSION, Mock()))
    calls = [chunk for chunk in emitted if chunk.format == TOOL_CALL]
    assert [chunk.seq for chunk in calls] == [0, 2]
    assert [[c["id"] for c in chunk.payload["calls"]] for chunk in calls] == [
        ["call_1_0", "call_1_1"],
        ["call_2_0"],
    ]
    frames = [chunk for chunk in emitted if chunk.format == FRAME_FORMAT]
    assert [frame.payload for frame in frames] == [{}] * 3


def test_talker_node_hands_codes_and_text_to_the_codec() -> None:
    runner = object.__new__(DuplexTalkerRunner)
    adapter = TalkerAdapter(runner, context_length=32)
    adapter.open(SESSION, OmniRequest(None))
    thinker_frame = {"text_token": 3, "text": "hi"}
    chunk = replace(audio_chunk(0), payload=thinker_frame, format=FRAME_FORMAT)
    payload = make_payload(chunk, ("talker",))
    adapter.prepare_unit(SESSION, chunk, payload)
    request = Mock(
        stage_payload=payload,
        talker_model_inputs={"duplex_codes": torch.tensor([[4, 5]])},
    )
    (frame,) = adapter.flush(SESSION, request)
    assert over_the_wire(frame).payload == {**thinker_frame, "codes": [[4, 5]]}
    assert adapter.states[SESSION].previous_codes.tolist() == [[4, 5]]
    assert adapter.result(SESSION, request).data == {}


class ConstantFrameDecoder:
    samples_per_frame = 1764

    def required_context_frames(self, holdback_samples: int) -> int:
        return (holdback_samples + self.samples_per_frame - 1) // self.samples_per_frame

    def __call__(self, code_frames: torch.Tensor) -> torch.Tensor:
        return code_frames[:, 0].float().repeat_interleave(self.samples_per_frame) / 100


def speak(chunks: list[TimedChunk]) -> list[TimedChunk]:
    hooks = CodecHooks(ConstantFrameDecoder(), "cpu")
    hooks.open(SESSION, OmniRequest(None))
    emitted: list[TimedChunk] = []
    for chunk in chunks:
        payload = make_payload(chunk, ("code2wav",))
        if chunk.format == "pcm16":
            payload.data = {"codes": torch.tensor([[chunk.seq]]), "eos": chunk.eos}
        else:
            pass
        hooks.append(chunk, payload, make_context(emitted))
    return emitted


@pytest.mark.parametrize("frames_after_the_end", [0, 1, 5])
def test_codec_node_ends_after_the_last_frame(frames_after_the_end: int) -> None:
    frames = [
        replace(audio_chunk(seq), payload={"codes": [[seq]]}, format=FRAME_FORMAT)
        for seq in range(5)
    ]
    end = replace(audio_chunk(5), payload={"frame_count": 5}, format=INPUT_END_FORMAT)
    frames.insert(5 - frames_after_the_end, end)
    spoken = speak(frames)
    reference = speak([audio_chunk(seq, eos=seq == 4) for seq in range(5)])
    assert len(spoken) == 5 + (frames_after_the_end == 0)
    assert [chunk.eos for chunk in spoken].count(True) == 1
    assert spoken[-1].eos
    assert b"".join(chunk.payload["pcm"] for chunk in spoken) == b"".join(
        chunk.payload["pcm"] for chunk in reference
    )


def test_codec_node_finishes_a_session_without_audio() -> None:
    (chunk,) = speak(
        [replace(audio_chunk(0), payload={"frame_count": 0}, format=INPUT_END_FORMAT)]
    )
    assert chunk.eos
    assert chunk.payload["pcm"] == b""


@pytest.mark.parametrize("is_cpu", [True, False])
def test_only_cpu_splits_the_stages(
    monkeypatch: pytest.MonkeyPatch, is_cpu: bool
) -> None:
    monkeypatch.setattr(duplex_config.current_platform, "is_cpu", lambda: is_cpu)
    duplex = NemotronVoiceChatDuplexPipelineConfig(model_path="unused")
    tool = NemotronVoiceChatToolPipelineConfig(model_path="unused")
    assert duplex.overlaps_frames() == tool.overlaps_frames() == is_cpu
    assert [stage.next for stage in duplex.stages[:3]] == (
        [None] * 3 if is_cpu else STAGES[1:]
    )
    assert [stage.terminal for stage in duplex.stages] == [is_cpu] * 3 + [True]
    if is_cpu:
        graph = duplex.session_graph()
        assert graph.order() == tuple(STAGES)
        assert graph.publish == {"code2wav": (VOICECHAT_FORMAT,)}
        assert graph.reading_nodes("perception", INPUT_END_FORMAT) == ("code2wav",)
        publisher, caller = "code2wav", "thinker"
    else:
        assert duplex.session_graph() is None
        publisher = caller = VOICECHAT_NODE
    tool_graph = tool.session_graph()
    assert tool_graph.publish == {publisher: (VOICECHAT_FORMAT,)}
    assert tool_graph.reading_nodes(caller, TOOL_CALL) == (TOOL_STAGE,)
    assert [
        target for target, _ in tool_graph.control_targets(TOOL_STAGE, TOOL_RESPONSE)
    ] == [caller]
    assert tool_graph.input_nodes() == (tool_graph.order()[0],)


class LateClient:
    """Confirm every input at once and speak all of it after the last one."""

    def __init__(self) -> None:
        self.outputs: asyncio.Queue[OutputChunk | None] = asyncio.Queue()
        self.spoken: list[OutputChunk] = []

    async def open_session(self, request: OmniRequest, **options: object):
        return SESSION

    async def append_session(
        self, identity: SessionIdentity, chunk: TimedChunk, **options: object
    ) -> None:
        output = OutputChunk(
            identity,
            chunk.seq,
            chunk.seq,
            "audio",
            chunk.t_start_ms,
            80,
            {"pcm": bytes([chunk.seq, 0]), "text": "", "eos": chunk.eos},
            VOICECHAT_FORMAT,
            chunk.eos,
        )
        self.spoken.append(output)
        if chunk.eos:
            for spoken in self.spoken:
                await self.outputs.put(spoken)
        else:
            pass
        await self.outputs.put(replace(output, payload=None, kind="input_done"))

    async def control_session(
        self, identity: SessionIdentity, event: TimedChunk
    ) -> None:
        raise AssertionError("the conversation sends no control")

    async def session_outputs(self, identity: SessionIdentity):
        while (output := await self.outputs.get()) is not None:
            yield output

    async def close_session(self, identity: SessionIdentity) -> None:
        await self.outputs.put(None)


async def converse(overlaps_frames: bool) -> list[OutputEvent]:
    adapter = make_adapter(LateClient(), overlaps_frames=overlaps_frames)
    events: list[OutputEvent] = []

    async def emit(event: OutputEvent, unit: object = None) -> None:
        events.append(event)

    config = {"audio": {"input": {"format": {"rate": 16000}}}}
    await adapter.open("late", config, emit)
    for seq in range(3):
        await asyncio.wait_for(adapter.process_chunk(audio_chunk(seq, eos=seq == 2)), 5)
    await adapter.close()
    return events


def test_overlapped_outputs_are_spoken_after_their_input_is_confirmed() -> None:
    events = asyncio.run(converse(overlaps_frames=True))
    spoken = [event.pcm for event in events if isinstance(event, AudioDelta)]
    assert spoken == [b"\0\0", b"\1\0", b"\2\0"]
    assert isinstance(events[-1], ResponseFinished)
