# SPDX-License-Identifier: Apache-2.0
"""Exercise native Session hooks without loading model weights."""

import json
from array import array
from collections.abc import Iterator, Sequence
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from typing import Protocol
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
from sglang.srt.session.session_controller import Session
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from benchmarks.duplex.profiles import PROFILES
from sglang_omni.models.llada3_live.adapter import Call as ThinkerCall
from sglang_omni.models.llada3_live.adapter import LiveAdapter
from sglang_omni.models.llada3_live.config import (
    DECISION_FORMAT,
    LLaDA3LivePipelineConfig,
    component_path,
)
from sglang_omni.models.llada3_live.protocol import (
    STATES,
    DelegationStream,
    DuplexProtocol,
)
from sglang_omni.models.llada3_live.realtime import LiveSession, create_deployment
from sglang_omni.models.llada3_live.speech import SpeechHooks
from sglang_omni.models.llada3_live.talker.mtp_batch import pack, unpack
from sglang_omni.models.llada3_live.talker.speech_text import SpeechTextNormalizer
from sglang_omni.models.llada3_live.talker.streaming import ZhTextSegments, compact_kv
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    AUDIO,
    CONTROL,
    INTERRUPT,
    PCM16,
    SESSION_CONTROL,
    TEXT,
    TEXT_DELTA,
    TOOL,
    TOOL_CALL,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.scheduling.session import SessionContext
from sglang_omni.serve.realtime.output import (
    FunctionCallFinished,
    ResponseFinished,
    TextDelta,
    UnitDecision,
)
from sglang_omni.utils.hf import try_resolve_arch_from_raw_config


def test_shared_checkpoint_and_native_ports(tmp_path: Path) -> None:
    for name in ("thinker", "talker"):
        (tmp_path / name).mkdir()
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            dict(model_name="LLaDA3.0-Live", component_paths={"thinker": "thinker"})
        )
    )
    pipeline = LLaDA3LivePipelineConfig(model_path=str(tmp_path))
    assert try_resolve_arch_from_raw_config(str(tmp_path)) == pipeline.architecture
    assert component_path(str(tmp_path / "thinker"), "talker") == tmp_path / "talker"
    assert pipeline.max_output_lead_ms == 400
    deployment = create_deployment(None, pipeline)
    assert deployment.max_connections == 8
    assert deployment.capabilities.interaction == "native"
    assert deployment.capabilities.native_unit_ms == 400
    assert deployment.capabilities.output_sample_rate_hz == 24000
    config.write_text(json.dumps({"component_paths": {"talker": "../other"}}))
    with pytest.raises(ValueError):
        component_path(str(tmp_path), "talker")


@pytest.mark.asyncio
async def test_cancel_preserves_the_in_flight_audio_append() -> None:
    """Preempting the Thinker dropped the pending unit and wedged the session."""
    client = AsyncMock()
    session = LiveSession(client)
    session.session_identity = SessionIdentity("call")
    await session.cancel()
    client.control_session.assert_not_awaited()
    session.start_response(7)
    await session.cancel()
    client.control_session.assert_awaited_once_with(
        session.session_identity,
        TimedChunk(
            CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL, turn=7
        ),
        stages=["talker"],
    )


class InputStep(Protocol):
    def __call__(
        self,
        text: str = "",
        state: str = "response",
        tasks: Sequence[str] = (),
        end: bool = False,
        attrs: Sequence[str] = (),
        voiced: bool = False,
    ) -> None: ...


Call = tuple[
    InputStep, Queue[TimedChunk], list[tuple[str, str]], SpeechHooks, SessionIdentity
]


@pytest.fixture
def call() -> Iterator[Call]:
    played = []
    events = Queue()

    def generate(
        units: Iterator[str], *, language: str, instruct: str
    ) -> Iterator[np.ndarray]:
        for text in units:
            played.append((text, instruct))
            yield np.full(1920, 0.125, dtype=np.float32)

    hooks = SpeechHooks(generate)
    identity = SessionIdentity("test")
    request = OmniRequest(inputs=None)
    context = SessionContext(
        session_identity=identity, cancelled=Event(), emit=events.put
    )
    hooks.open(identity, request)
    hooks.attach_output_stream(identity, events.put)
    hooks.attach_output_error_handler(identity, events.put)

    def step(
        text: str = "",
        state: str = "response",
        tasks: Sequence[str] = (),
        end: bool = False,
        attrs: Sequence[str] = (),
        voiced: bool = False,
    ) -> None:
        decision = dict(
            state=state,
            text=text,
            turn_eos=end,
            attributes=attrs,
            delegation_started=bool(tasks),
            delegations=list(tasks),
            speak_probability=0.8,
            protocol_errors=[],
        )
        payload = StagePayload("r", request, decision)
        chunk = TimedChunk(AUDIO, 0, 400, 0, bytes([int(voiced)]) * 12800, format=PCM16)
        assert hooks.append(chunk, payload, context).data == {"accepted": True}
        assert events.get(timeout=2).format == DECISION_FORMAT

    try:
        yield step, events, played, hooks, identity
    finally:
        hooks.close(identity)


def test_acknowledgement_and_private_task(call: Call) -> None:
    step, events, played, hooks, identity = call
    step(
        "好的。",
        tasks=["look up the weather"],
        end=True,
        attrs=["语速慢", "喜悦", "上海话"],
    )
    assert control_type(events.get(timeout=2)) == TURN_STARTED
    assert events.get(timeout=2).format == TEXT_DELTA
    outputs = [events.get(timeout=2) for _ in range(3)]
    assert control_type(outputs[-1]) == TURN_DONE
    task = next(e for e in outputs if e.format == TOOL_CALL)
    assert task.payload["calls"][0]["arguments"] == {"content": "look up the weather"}
    frame = next(e for e in outputs if e.format == PCM16)
    assert (
        frame.turn == task.turn
        and frame.duration_ms == 80
        and len(frame.payload) == 3840
    )
    assert played == [("好的。", "吴语")]
    step(state="listen")
    assert events.empty()
    hooks.control(identity, outputs[-1])
    assert not hooks.sessions[identity].replies


@pytest.mark.parametrize("explicit", [True, False])
def test_interrupt_stops_waiting_reader_and_discards_old_turn(
    call: Call, explicit: bool
) -> None:
    step, events, played, hooks, identity = call
    step("一。")
    assert control_type(events.get(timeout=2)) == TURN_STARTED
    assert events.get(timeout=2).format == TEXT_DELTA
    assert events.get(timeout=2).format == PCM16
    if explicit:
        hooks.control(
            identity,
            TimedChunk(CONTROL, 0, 0, 0, {"type": INTERRUPT}, format=SESSION_CONTROL),
        )
    else:
        step(state="listen", voiced=True)
    assert control_type(events.get(timeout=2)) == TURN_INTERRUPTED
    if explicit:
        step("旧。", end=True)
    step("新。", end=True)
    assert control_type(events.get(timeout=2)) == TURN_STARTED
    assert events.get(timeout=2).payload == {"text": "新。"}
    assert events.get(timeout=2).turn == 2
    assert control_type(events.get(timeout=2)) == TURN_DONE
    assert [x for x, _ in played] == ["一。", "新。"]
    with pytest.raises(Empty):
        events.get(timeout=0.03)


@pytest.mark.parametrize(
    "text,spoken",
    [
        ("完成了🎉🎉", "完成了"),
        ("Done 🎉", "Done 🎉"),
        ("10086", "10086"),
        ("ID 12345678", "ID 12345678"),
    ],
)
def test_normalization_only_changes_chinese_speech(
    call: Call, text: str, spoken: str
) -> None:
    """Trailing emoji produced an extra vocalization after a Chinese answer."""
    step, events, played, _, _ = call
    step(text, end=True)
    assert control_type(events.get(timeout=2)) == TURN_STARTED
    assert events.get(timeout=2).payload == {"text": text}
    assert events.get(timeout=2).format == PCM16
    assert control_type(events.get(timeout=2)) == TURN_DONE
    assert played == [(spoken, "")]


def test_mixed_length_cache_rows() -> None:
    def row(n: int) -> dict[str, torch.Tensor]:
        x = torch.full((1, 1, n, 1), float(n))
        return dict(
            talker_past_0_k=x,
            talker_past_0_v=x,
            attention_bias=torch.zeros(1, 1, 1, n + 1),
        )

    batch, lengths = pack("talker", [row(2), row(4)], bucket=6)
    assert lengths == [2, 4]
    assert batch["attention_bias"][0, 0, 0, :4].max() < -1000
    output = torch.nn.functional.pad(batch["talker_past_0_k"], (0, 0, 0, 1))
    results = unpack({"talker_present_0_k": output}, lengths)
    for n, result in zip(lengths, results):
        torch.testing.assert_close(
            result["talker_present_0_k"][:, :, :-1], row(n)["talker_past_0_k"]
        )


@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("比例是1/", "3。", "比例是三分之一。"),
        ("共1000", "00001次", "共一亿零一次"),
        ("编号00", "103", "编号零零一零三"),
        ("拨打010-", "12345678。", "拨打010-12345678。"),
        ("日期2026-", "12-30。", "日期2026-12-30。"),
        ("https://example.org/1/", "3", "https://example.org/1/3"),
        ("好的👩🏽", "\u200d💻，走吧！", "好的，走吧！"),
        ("第1", "\ufe0f\u20e3项，电话12", "第项，电话一二"),
        ("符号#\ufe0f", "\u20e3和普通#号", "符号和普通#号"),
        ("中文go🎉", "home", "中文go home"),
        ("数字12🎉", "34。", "数字12 34。"),
    ],
)
def test_number_at_chunk_boundary(left: str, right: str, expected: str) -> None:
    normalize = SpeechTextNormalizer()
    assert normalize.feed(left) + normalize.feed(right) + normalize.finish() == expected


def test_native_decisions_and_delegation_do_not_merge_adjacent_turns() -> None:
    bridge = LiveSession(None)

    def output(
        turn: int | None, modality: str, fmt: str, payload: dict[str, object]
    ) -> OutputChunk:
        return OutputChunk(
            session_identity=SessionIdentity("stream"),
            seq=0,
            input_seq=0,
            modality=modality,
            t_start_ms=0,
            duration_ms=0,
            payload=payload,
            format=fmt,
            turn=turn,
        )

    decision = output(
        None,
        TEXT,
        DECISION_FORMAT,
        dict(speak_probability=0.81, is_listen=False, end_of_turn=False),
    )
    assert bridge.project(decision) == [UnitDecision(0.81, False, False)]
    bridge.project(output(1, TEXT, TEXT_DELTA, {"text": "Checking."}))
    call = {"id": "call_1", "name": "start_task", "arguments": {"content": "weather"}}
    events = bridge.project(output(1, TOOL, TOOL_CALL, {"calls": [call]}))
    assert len(events) == 1 and isinstance(events[0], FunctionCallFinished)
    assert json.loads(events[0].arguments) == call["arguments"]
    assert bridge.project(output(2, TEXT, TEXT_DELTA, {"text": "Done."})) == []
    events = bridge.project(output(1, CONTROL, SESSION_CONTROL, {"type": TURN_DONE}))
    finished = next(e for e in events if isinstance(e, ResponseFinished))
    delta = next(e for e in events if isinstance(e, TextDelta))
    assert finished.text == "Checking."
    assert delta.text == "Done." and finished.response_id != delta.response_id


def test_native_duplex_benchmark_contract_matches_deployment() -> None:
    pipeline = LLaDA3LivePipelineConfig(model_path="stub")
    capabilities = create_deployment(None, pipeline).capabilities
    profile = PROFILES["llada3-live"]
    assert profile.protocol == capabilities.interaction
    assert profile.output_sample_rate == capabilities.output_sample_rate_hz
    assert profile.native_unit_ms == capabilities.native_unit_ms


def test_graph_replay_keeps_only_the_sessions_unpadded_cache() -> None:
    slab = torch.arange(2 * 2 * 7, dtype=torch.float32).view(2, 2, 1, 7, 1)
    keys = ["talker_present_0_k", "talker_present_0_v"]
    output = dict(zip(keys, slab.unbind()))
    output[keys[0]].mtp_bank = slab
    first, second = unpack(output, [2, 4])
    expected = slab.clone()
    slab.fill_(-1)
    for i, (row, length) in enumerate(zip((first, second), (2, 4))):
        bank = row[keys[0]].mtp_bank
        torch.testing.assert_close(bank, expected[:, i : i + 1, :, -(length + 1) :])
        assert bank.untyped_storage().nbytes() == bank.numel() * bank.element_size()
        for index, name in enumerate(keys):
            torch.testing.assert_close(row[name], bank[index])


def test_explicit_architecture_takes_precedence(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_name": "LLaDA3.0-Live",
                "component_paths": {},
                "architectures": ["CustomModel"],
            }
        )
    )
    assert try_resolve_arch_from_raw_config(str(tmp_path)) == "CustomModel"


def test_segment_boundary_emits_before_reading_more_text() -> None:
    first = "字" * 31 + "。"
    fragments = iter([first, "", "  ", first + "末尾"])
    segments = ZhTextSegments(fragments, target=32).segments()
    opening = next(segments)
    assert next(opening) == first
    assert next(fragments) == ""
    assert not list(opening)
    assert ["".join(s) for s in segments] == [first, "末尾"]


@pytest.mark.parametrize("layout,paired", [("half", 2), ("interleaved", 1)])
def test_compact_kv_preserves_prefix_and_rotates_only_shifted_keys(
    layout: str, paired: int
) -> None:
    keys = torch.zeros(1, 1, 6, 4)
    keys[..., 0] = 1
    values = torch.arange(6).view(1, 1, 6, 1).expand_as(keys)
    cache = [keys, values]
    assert compact_kv(cache, 2, 2, layout) is cache
    key, value = compact_kv(cache, 2, 4, layout)
    expected = keys[:, :, :4].clone()
    expected[:, :, 2:, 0] = np.cos(-2)
    expected[:, :, 2:, paired] = np.sin(-2)
    torch.testing.assert_close(key, expected)
    torch.testing.assert_close(value, values[:, :, [0, 1, 4, 5]])
    assert torch.all(keys[..., 0] == 1)


@pytest.fixture
def thinker() -> LiveAdapter:
    """The Thinker adapter over a byte tokenizer, without weights or an audio encoder."""
    vocabulary = {
        c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    backend = Tokenizer(models.BPE(vocabulary, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|im_end|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<delegation>",
            "</delegation>",
            *(f"<{state}>" for state in STATES),
            "<|turn_eos|>",
            "<|audio_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
        ],
    )
    tokenizer.additional_stop_token_ids = None
    names = {state: f"<{state}>" for state in STATES}
    names.update(turn_eos="<|turn_eos|>", im_end="<|im_end|>")
    adapter = object.__new__(LiveAdapter)
    adapter.tokenizer = tokenizer
    adapter.vocabulary_size = len(tokenizer)
    adapter.protocol = DuplexProtocol(
        tokenizer,
        dict(
            format="chatml_duplex_imend_400ms5_strict_v2",
            ids={
                name: tokenizer.convert_tokens_to_ids(token)
                for name, token in names.items()
            },
            chunk_ms=400,
            max_text_tokens=5,
        ),
    )
    adapter.audio = Mock()
    adapter.audio.encode.return_value = torch.zeros(5, 1)
    adapter.calls = {}
    return adapter


SPOKEN_BLOCK = "<response>hi<|turn_eos|><|im_end|>"
OPENED_DELEGATION = "<response><delegation>find<|im_end|>"
CLOSED_DELEGATION = "<response> it</delegation><|im_end|>"


@pytest.mark.parametrize(
    "blocks,decode_forwards,tasks,errors",
    [
        (["<silence><|im_end|>"] * 3, 0, [], []),
        (["<listen><|im_end|>", SPOKEN_BLOCK, "<silence><|im_end|>"], 4, [], []),
        ([SPOKEN_BLOCK, "<listen><|im_end|>", SPOKEN_BLOCK], 8, [], []),
        (
            [OPENED_DELEGATION, "<silence> me<|im_end|>", CLOSED_DELEGATION],
            15,
            ["find me it"],
            [],
        ),
        ([OPENED_DELEGATION, "<listen><|im_end|>", "<silence><|im_end|>"], 7, [], []),
        # A quiet state sampled in the middle of speech ends the block too, and is reported.
        (
            ["<response>hi<silence><|im_end|>", SPOKEN_BLOCK],
            7,
            [],
            ["extra_protocol_token_in_body"],
        ),
        # The end of a reply is kept even when it arrives in a quiet block.
        (
            [
                "<response>hi<|im_end|>",
                "<silence><|turn_eos|><|im_end|>",
                "<silence><|im_end|>",
            ],
            5,
            [],
            ["quiet_state_payload"],
        ),
    ],
)
def test_quiet_blocks_skip_a_forward_and_keep_the_same_history(
    thinker: LiveAdapter,
    blocks: list[str],
    decode_forwards: int,
    tasks: list[str],
    errors: list[str],
) -> None:
    protocol = thinker.protocol
    identity = SessionIdentity("call")
    thinker.calls[identity] = ThinkerCall(
        DelegationStream(*protocol.delimiters), {"temperature": 0}, 1.0
    )
    session = Session(0, "native", streaming=True)
    history, forwards, delegations, reported = [], 0, [], []
    for i, block in enumerate(blocks):
        feedback = "done" if i == 1 else ""
        if feedback:
            thinker.calls[identity].feedback.append(feedback)
        else:
            pass
        expected_tokens = thinker.tokenizer.encode(block, add_special_tokens=False)
        payload = StagePayload(f"unit-{i}", OmniRequest(inputs=None), None)
        unit = thinker.build(
            identity, TimedChunk(AUDIO, i, 400, i, bytes(12800), format=PCM16), payload
        )
        request = session.create_req(
            TokenizedGenerateReqInput(
                rid=payload.request_id,
                input_text=None,
                input_ids=array("q", unit.req.origin_input_ids),
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=unit.req.sampling_params,
                session_params=SessionParams(id="native"),
                stream=False,
                logprob_start_len=-1,
                return_logprob=False,
                top_logprobs_num=0,
                token_ids_logprob=None,
            ),
            thinker.tokenizer,
            thinker.vocabulary_size,
            eos_token_ids=unit.req.eos_token_ids,
        )
        history += protocol.chunk_ids(i == 0, feedback)[0]
        assert list(request.origin_input_ids) == history
        [span] = unit.unit_embedding_spans
        offset = len(request.origin_input_ids) - len(unit.req.origin_input_ids)
        assert history[offset + span.start : offset + span.end] == [protocol.pad] * 5
        for token in expected_tokens:
            request.output_ids.append(token)
            request.update_finish_state()
            if request.finished():
                break
            else:
                forwards += 1
        assert request.finished()
        session.finish_req(request)
        unit.output_ids = list(request.output_ids_through_stop)
        unit.model_inputs["speak_probability"] = 0.0
        decision = thinker.result(identity, unit).data
        assert decision["token_ids"] == expected_tokens
        reported += decision["protocol_errors"]
        delegations += decision["delegations"]
        history += expected_tokens
    assert (forwards, delegations, reported) == (decode_forwards, tasks, errors)
