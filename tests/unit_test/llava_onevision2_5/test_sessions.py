# SPDX-License-Identifier: Apache-2.0
"""Streaming sessions of LLaVA-OneVision-2.5: the history a step joins, the answers beside it, the room they need, and one session as its client meets it."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import Qwen2VLImageProcessor

from sglang_omni.models.llava_onevision2_5 import (
    engine_builder,
    realtime,
    session_history,
    session_stages,
)
from sglang_omni.models.llava_onevision2_5.config import AnswerHistory, Variants
from sglang_omni.models.llava_onevision2_5.session_adapter import CANCEL_ANSWER_FORMAT
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid
from sglang_omni.proto.session import ChunkPayload, TimedChunk, find_session_operation
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from sglang_omni.scheduling.sglang_backend.shared_session_history import (
    SharedSessionHistory,
)
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.session_wire import pack, unpack
from tests.unit_test.fixtures import llava_onevision_model as small_model
from tests.unit_test.fixtures.answering_session import (
    errors,
    open_session,
    operation_payload,
    run_until_idle,
    running_answers,
    take_messages,
)
from tests.unit_test.fixtures.hybrid_session_pools import hybrid_session_pools
from tests.unit_test.fixtures.llava_onevision_session import (
    ANSWER_MAX_TOKENS,
    IDENTITY,
    SessionEvent,
    build_adapter,
    live_scheduler,
    live_step,
    session_events,
)
from tests.unit_test.fixtures.session_client import FakeSessionClient
from tests.unit_test.fixtures.session_scheduler import run_pass
from tests.unit_test.fixtures.sharing_session import assert_every_history_is_intact

IMAGE_TOKEN_ID, RESPONSE_TOKEN_ID = 248056, 248078
RECORDING_FILE = Path(__file__).parent / "data" / "streaming_sessions.json"
RECORDINGS = json.loads(RECORDING_FILE.read_text())
PADS = re.compile(r"(?:<\|image_pad\|>)+")


def encode_as_recorded(text: str) -> list[int]:
    """As many ids as the published tokenizer gave for this text, with the pads of every frame in a run of their own."""
    key = PADS.sub(lambda run: f"<pads:{run.group().count('pad')}>", text)
    input_ids: list[int] = []
    for run in PADS.findall(text):
        input_ids += [1, *[IMAGE_TOKEN_ID] * run.count("pad")]
    return input_ids + [1] * (RECORDINGS["token_counts"][key] - len(input_ids))


@pytest.mark.parametrize("session_name", ["compaction", "text_only"])
def test_a_recorded_session_is_reproduced(session_name: str) -> None:
    """Step by step: the text, when the history is rebuilt, its length and its text cursor. One of the two is rebuilt twice."""
    session = RECORDINGS[session_name]
    history = session_history.SessionHistory(
        system_prompt="You are a real-time streaming video assistant.",
        context_length=session["context_length"],
        answer_max_tokens=session["answer_max_tokens"],
        encode_text=encode_as_recorded,
    )
    answers = {answer["second"]: answer["text"] for answer in session["answers"]}
    for step in session["steps"]:
        time_ms, frame_count = round(step["second"] * 1000), step["frame_count"]
        grid = FrameGrid(frame_number=time_ms, patch_rows=24, patch_columns=42)
        turn = session_history.SessionTurn(
            milliseconds=time_ms,
            question=step["question"],
            frame_grids=[grid] * frame_count,
            embeddings=[torch.empty(112, 1)] * frame_count,
        )
        planned = history.plan_turn(turn)

        assert PADS.sub("<pads:112>", planned.text) == step["text"]
        assert planned.is_rebuilt == step["is_compacted"]
        assert planned.positions.axes.shape[1] == step["history_token_count"]
        assert planned.positions.delta == step["rope_position_delta"]
        assert planned.input_ids.count(IMAGE_TOKEN_ID) == 112 * len(planned.embeddings)

        is_response = step["control_token_id"] == RESPONSE_TOKEN_ID
        history.commit_turn(planned, "response" if is_response else "silence")
        if is_response and step["second"] in answers:
            history.record_answer(turn.milliseconds, answers[step["second"]])
        else:
            pass


def test_a_rebuild_makes_room_for_a_large_step_and_must_not_be_aborted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An answer that waits to enter so large a step has no room beside it, which used to end the session. After an abort the engine has neither history, and a small step must not go on from an empty one."""
    adapter = build_adapter(context_length=520)
    with live_scheduler(monkeypatch, adapter) as scheduler:
        open_session(scheduler)
        # note (Yanchuan): of the 503 tokens that a history may have, this frame leaves room for a small step, but not for an answer.
        large = {"pad_counts": (360,), "answer": "a circle"}
        for sequence, control in enumerate(("response", "silence")):
            run_pass(scheduler, live_step(scheduler, sequence, control, **large))
            run_until_idle(scheduler)
            assert not errors(take_messages(scheduler))
        assert adapter.sessions[IDENTITY].step.planned.is_rebuilt

        payload = live_step(scheduler, 2, "silence", **large)
        bridge = scheduler.session_bridge
        unit = bridge.accept(payload, find_session_operation(payload.request.metadata))
        bridge.prepare_unit(unit, payload)
        scheduler.abort("step-2")
        run_pass(scheduler, live_step(scheduler, 3, "silence", pad_counts=()))

        assert "aborted" in errors(take_messages(scheduler))["step-3"]


def frame_rows(spans: Iterable[EmbeddingSpan]) -> list[tuple[int, float]]:
    """The position of every row of the spans and the second it holds, which is that of its frame."""
    return [
        (span.start + index, float(row[0]) / 1000)
        for span in spans
        for index, row in enumerate(span.input_embeds)
    ]


@pytest.mark.parametrize("answer_history", ["shared", "recomputed"])
def test_the_engine_holds_the_written_history_across_answers_and_a_rebuild(
    answer_history: AnswerHistory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After every step its tokens, positions and frames are those of the text the steps wrote, also once the history was replaced under two running answers, which read the old one to their end."""
    adapter = build_adapter(context_length=950, answer_history=answer_history)
    answers = {1: "first answer", 9: "a long answer", 10: "overlapping", 13: "rebuilt"}
    written_text = ""
    rebuilds: dict[int, list[str]] = {}
    answer_axes: dict[str, torch.Tensor] = {}
    expected_answers: dict[str, tuple[list[int], list[tuple[int, float]], int]] = {}
    with live_scheduler(monkeypatch, adapter) as scheduler:
        open_session(scheduler)
        for sequence in range(19):
            payload = live_step(
                scheduler,
                sequence,
                "response" if sequence in answers else "silence",
                answer=answers.get(sequence, ""),
                question="and now?" if sequence in (0, 5) else None,
                pad_counts=(6, 2) if sequence % 4 == 0 else (4,),
            )
            run_pass(scheduler, payload)
            planned = adapter.sessions[IDENTITY].step.planned
            if planned.is_rebuilt:
                written_text = planned.text
                rebuilds[sequence] = running_answers(scheduler)
            else:
                written_text += planned.text
            input_ids = adapter.tokenizer.encode(written_text)
            [request] = scheduler.session_controller.get("session").turns.values()
            assert list(request.origin_input_ids) == input_ids
            axes = request.multimodal_inputs.mrope_positions
            assert torch.equal(axes, planned.positions.axes)
            frame = rf"<([\d.]+) seconds><\|vision_start\|>({PADS.pattern})"
            pad_seconds = [
                float(seconds)
                for seconds, pads in re.findall(frame, written_text)
                for _ in range(pads.count("pad"))
            ]
            pads = [i for i, token in enumerate(input_ids) if token == IMAGE_TOKEN_ID]
            rows = list(zip(pads, pad_seconds, strict=True))
            session = scheduler.session_bridge.sessions["session"]
            assert frame_rows(session.embedding_spans) == rows
            expected_answers[f"step-{sequence}-answer"] = (
                [*input_ids, RESPONSE_TOKEN_ID],
                rows if answer_history == "recomputed" else [],
                planned.positions.delta,
            )
            # note (Yanchuan): a pass that takes a step in does not decode, so the answers move on between the steps.
            for _ in range(2):
                run_pass(scheduler)
                assert_every_history_is_intact(scheduler)
                for request_id in running_answers(scheduler):
                    answer = scheduler.find_request_data(request_id)
                    held_rows = frame_rows(answer.session_embedding_spans)
                    positions = answer.req.multimodal_inputs
                    delta = positions.mrope_position_delta.item()
                    held = (list(answer.req.origin_input_ids), held_rows, delta)
                    assert held == expected_answers[request_id]
                    axes = positions.mrope_positions
                    first_axes = answer_axes.setdefault(request_id, axes.clone())
                    assert torch.equal(axes, first_axes)
        run_until_idle(scheduler)
        messages = take_messages(scheduler)

    assert rebuilds == {13: ["step-9-answer", "step-10-answer"]}
    assert not errors(messages)
    events = session_events(messages)
    kinds = [(turn, event["event"], event["step"]) for turn, event in events]
    for number, (sequence, text) in enumerate(answers.items()):
        control = kinds.index((None, "control", sequence))
        assert events[control][1]["answer"] == number
        assert control < kinds.index((number, "start", sequence))
        payloads = [event for turn, event in events if turn == number]
        assert "".join(event["text"] for event in payloads) == text
        assert payloads[-1]["end_reason"] == "finished"


@pytest.mark.parametrize(
    ("answer", "end_reason", "is_recorded"),
    [
        ("aé天\ufffd", "finished", True),
        ("a" * (ANSWER_MAX_TOKENS - 2) + "天", "length", False),
        ("a" * 9, "cancelled", False),
        ("<|image_pad|>", "finished", False),
    ],
)
def test_only_a_finished_answer_enters_the_history(
    answer: str, end_reason: str, is_recorded: bool, scheduler: OmniScheduler
) -> None:
    """A token is a byte here: the client gets whole characters, and not the one that the end cut in half. The history gets the text under the time of its step, unless it spells a frame, which would have no embeddings."""
    adapter = scheduler.session_bridge.adapter
    payload = live_step(scheduler, 1, "response", answer=answer)
    spelled = [
        i for part in re.split("(?<=image)", answer) for i in adapter.encode_text(part)
    ]
    scheduler.model_runner.token_ids_by_request_id["step-1-answer"] = [*spelled, 248046]
    run_pass(scheduler, payload)
    for _ in range(4):
        run_pass(scheduler)
    controls = [
        operation_payload(
            name,
            "control",
            chunk=TimedChunk("control", 0, 0, 0, {"answer": 0}, format=name),
            should_preempt=True,
        )
        for name in ("session.interrupt", CANCEL_ANSWER_FORMAT)
        if end_reason == "cancelled"
    ]
    # note (Yanchuan): the unknown control used to cancel the step that came with it, and nothing ever answered that append.
    run_pass(scheduler, live_step(scheduler, 2, "silence"), *controls)
    run_until_idle(scheduler)
    # note (Yanchuan): the cancellation comes once more when its answer has ended, beside another step.
    run_pass(scheduler, live_step(scheduler, 3, "silence"), *controls[1:])

    messages = take_messages(scheduler)
    answered = [message.request_id for message in messages if message.type == "result"]
    expected = ["step-1", "step-2", "step-3", *[CANCEL_ANSWER_FORMAT] * len(controls)]
    assert sorted(answered) == sorted(expected)
    assert set(errors(messages)) == {"session.interrupt" for _ in controls}
    events = session_events(messages)
    assert [event["step"] for turn, event in events if turn is None] == [1, 2, 3]
    events = [event for turn, event in events if turn == 0]
    assert events[-1]["end_reason"] == end_reason
    sent_text = "".join(event["text"] for event in events)
    assert sent_text and answer.startswith(sent_text)
    assert (sent_text == answer) == (end_reason == "finished")
    step_text = adapter.sessions[IDENTITY].step.planned.text
    record = f'<answer_memory>{{"timestep": "00:00:01", "content": "{answer}"}}'
    assert (record in step_text) == ("answer_memory" in step_text) == is_recorded


@pytest.mark.parametrize(
    ("answer_history", "answer_tokens"), [("shared", 17), ("recomputed", 417)]
)
@pytest.mark.parametrize(
    "lacking", [None, "kv_slot_count", "state_slot_count", "request_row_count"]
)
def test_all_sessions_fit_at_once_or_the_server_does_not_start(
    lacking: str | None,
    answer_history: AnswerHistory,
    answer_tokens: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two sessions, each with two histories of 400 tokens, because answers still read the old one after a rebuild, and three answers."""
    counts = {
        "kv_slot_count": 2 * (2 * 400 + 3 * answer_tokens),
        "state_slot_count": 11,
        "request_row_count": 11,
    }
    if lacking is None:
        expectation = nullcontext()
    else:
        expectation = pytest.raises(ValueError, match=f"need {counts[lacking]} ")
        counts[lacking] -= 1
    builder = engine_builder.LlavaOnevision25SessionEngineBuilder(
        tokenizer=small_model.byte_tokenizer(),
        max_sessions=2,
        max_answers_per_session=3,
        answer_max_tokens=16,
        answer_history=answer_history,
    )
    builder.context_length = 400
    builder_class = engine_builder.LlavaOnevision25EngineBuilder
    monkeypatch.setattr(builder_class, "build_runtime", Mock())

    with hybrid_session_pools(**counts, context_length=400) as pools, expectation:
        builder.build_runtime(
            **dict.fromkeys(("model_worker", "model", "output_proc", "server_args")),
            tree_cache=pools.tree_cache,
            req_to_token_pool=pools.request_rows,
            token_to_kv_pool_allocator=pools.allocator,
            model_config=SimpleNamespace(vocab_size=248320),
        )
        # note (Yanchuan): an answer that brings no frames and borrows no history would write about frames it never saw.
        is_lent = isinstance(pools.tree_cache.session, SharedSessionHistory)
        assert is_lent == (builder.adapter.answer_history == "shared")


class LiveClient(FakeSessionClient):
    """In place of the coordinator, takes an append through the two stages ahead of the language model and then runs that until it is idle."""

    def __init__(
        self, scheduler: OmniScheduler, image_processor: Qwen2VLImageProcessor
    ) -> None:
        super().__init__()
        self.scheduler = scheduler
        encoder, cpu = small_model.small_encoder(), torch.device("cpu")
        self.stages = [
            session_stages.LivePreprocessingHooks(image_processor),
            session_stages.LiveVisionHooks(encoder, device=cpu, dtype=torch.float32),
        ]

    def health(self) -> dict[str, bool]:
        return {"running": True}

    def answer(self, chunk: TimedChunk) -> None:
        payload = operation_payload(f"step-{chunk.seq}", "append", chunk=chunk)
        for stage in self.stages:
            payload = stage.append(chunk, payload, None)
        run_pass(self.scheduler, payload)
        run_until_idle(self.scheduler)
        messages = take_messages(self.scheduler)
        for error in errors(messages).values():
            raise ValueError(error)
        for turn, event in session_events(messages):
            self.emit("text", None, event, turn=turn)


@pytest.mark.parametrize(
    ("wrong_append", "reason"),
    [
        ({"frames": [], "text": " \n"}, "needs a frame or a question"),
        ({"text": "hi", "image": b""}, "image"),
        (b"raw bytes", "a map with frames, text or both"),
        ({"frames": [small_model.png(9, 9)[:99]]}, "one of JPEG, PNG, WEBP"),
        ({"frames": [small_model.png(4096, 4097)]}, "4096x4097 pixels"),
        ({"frames": [b""] * 17}, "at most 16"),
        ({"text": '"' * 13}, "at most 25 tokens, not 26 tokens"),
    ],
)
def test_a_session_over_the_wire(
    wrong_append: ChunkPayload,
    reason: str,
    scheduler: OmniScheduler,
    image_processor: Qwen2VLImageProcessor,
) -> None:
    """A client sends pictures of two sizes and a question, reads the controls and the answer, and is told why its session ends."""
    client = LiveClient(scheduler, image_processor)
    live_step(scheduler, 0, "response", answer="a circle")
    live_step(scheduler, 1, "silence")
    square, wide = small_model.png(96, 96), small_model.png(192, 96)
    appends = [
        {"frames": [square], "text": " What is it? "},
        {"frames": [wide, square]},
        wrong_append,
    ]
    config = Variants["session"](model_path="unused")
    app = create_app(
        client,
        model_name="llava",
        enable_realtime=True,
        realtime_deployment=realtime.build_realtime_deployment(client, config),
    )
    outputs: list[tuple[int | None, SessionEvent | None]] = []
    with TestClient(app).websocket_connect("/v1/session") as websocket:
        websocket.send_bytes(pack({"op": "open", "params": {}}))
        for sequence, payload in enumerate(appends):
            chunk = TimedChunk("video", 1000.4 * sequence, 0, sequence, payload)
            websocket.send_bytes(pack({"op": "append", "chunk": chunk.to_dict()}))
            kind = "accepted"
            while kind in ("opened", "accepted", "data"):
                frame = unpack(websocket.receive_bytes())
                output = frame.get("chunk", {"kind": frame["op"], "turn": None})
                kind = output["kind"]
                outputs.append((output["turn"], output.get("payload")))

    assert reason in frame["message"]
    controls = [event["control"] for turn, event in outputs if event and turn is None]
    assert controls == ["response", "silence"]
    assert "".join(event["text"] for turn, event in outputs if turn == 0) == "a circle"
    history = scheduler.session_bridge.adapter.sessions[IDENTITY].history
    assert '"content": "What is it?"' in history.turns[0].body
    spans = scheduler.session_bridge.sessions["session"].embedding_spans
    assert [span.end - span.start for span in spans] == [4, 8, 4]
