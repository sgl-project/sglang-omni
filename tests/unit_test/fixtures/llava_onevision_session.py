# SPDX-License-Identifier: Apache-2.0
"""LLaVA-OneVision-2.5 sessions on the CPU scheduler, with scripted steps and answers, and readers of the events they send."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import pytest
import torch

from sglang_omni.models.llava_onevision2_5.config import AnswerHistory
from sglang_omni.models.llava_onevision2_5.payloads import LiveStep
from sglang_omni.models.llava_onevision2_5.session_adapter import (
    LlavaOnevision25SessionAdapter,
)
from sglang_omni.models.llava_onevision2_5.session_events import SESSION_EVENT_FORMAT
from sglang_omni.models.llava_onevision2_5.visual_inputs import FrameGrid, VisualInput
from sglang_omni.proto.request import StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling import omni_scheduler
from sglang_omni.scheduling.message import OutgoingMessage
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.shared_session_history import (
    install_shared_session_history,
)
from tests.unit_test.fixtures.answering_session import STAGE, operation_payload
from tests.unit_test.fixtures.hybrid_session_pools import hybrid_session_pools
from tests.unit_test.fixtures.llava_onevision_model import (
    CONTROL_TOKEN_IDS,
    SPECIAL_TOKEN_IDS,
    byte_tokenizer,
)
from tests.unit_test.fixtures.session_scheduler import session_scheduler_over_pools
from tests.unit_test.fixtures.sharing_session import HybridModelRunner

VOCAB_SIZE = 248320
ANSWER_MAX_TOKENS = 16
IDENTITY = SessionIdentity("session")
SessionEvent = dict[str, str | int | None]


def build_adapter(
    *, context_length: int = 1600, answer_history: AnswerHistory = "shared"
) -> LlavaOnevision25SessionAdapter:
    return LlavaOnevision25SessionAdapter(
        byte_tokenizer(),
        VOCAB_SIZE,
        context_length=context_length,
        answer_max_tokens=ANSWER_MAX_TOKENS,
        max_answers_per_session=3,
        max_open_sessions=2,
        answer_history=answer_history,
    )


@contextmanager
def live_scheduler(
    monkeypatch: pytest.MonkeyPatch, adapter: LlavaOnevision25SessionAdapter
) -> Iterator[OmniScheduler]:
    """The real event loop around the adapter, on the pools of a hybrid model; every KV slot, state slot, row and piece of session state has to be gone at the end."""
    monkeypatch.setattr(omni_scheduler, "_get_active_stage", lambda: STAGE)
    with hybrid_session_pools(
        kv_slot_count=16384,
        state_slot_count=5,
        request_row_count=5,
        context_length=adapter.context_length,
    ) as pools:
        if adapter.answer_history == "shared":
            install_shared_session_history(pools.tree_cache)
        else:
            pass
        with session_scheduler_over_pools(
            monkeypatch,
            adapter,
            request_pool=pools.request_rows,
            allocator=pools.allocator,
            tree_cache=pools.tree_cache,
            vocab_size=VOCAB_SIZE,
            model_runner=HybridModelRunner(pools),
        ) as scheduler:
            yield scheduler
            scheduler.session_bridge.close_open_sessions()
            assert pools.free_counts() == pools.initial_free_counts
            assert not adapter.sessions


def live_step(
    scheduler: OmniScheduler,
    sequence: int,
    control: str,
    *,
    answer: str = "",
    question: str | None = None,
    pad_counts: tuple[int, ...] = (4,),
) -> StagePayload:
    """The append of second sequence as the vision stage hands it on, with frames whose rows hold that time; its step samples the control, and its answer this text."""
    scripts = scheduler.model_runner.token_ids_by_request_id
    scripts[f"step-{sequence}"] = [CONTROL_TOKEN_IDS[f"<{control}>"]]
    scripts[f"step-{sequence}-answer"] = [
        *scheduler.session_bridge.adapter.tokenizer.encode(answer),
        SPECIAL_TOKEN_IDS["<|im_end|>"],
    ]
    time_ms = sequence * 1000
    grids = [
        FrameGrid(frame_number=time_ms, patch_rows=3, patch_columns=3 * pad_count)
        for pad_count in pad_counts
    ]
    visual = VisualInput(
        kind="video",
        pixel_values=torch.empty(0),
        patch_positions=torch.empty(0),
        frame_grids=grids,
        frame_seconds=[float(sequence)] * len(grids),
    )
    step = LiveStep(
        visuals=[visual],
        embeddings=[torch.full((count, 2), float(time_ms)) for count in pad_counts],
        milliseconds=time_ms,
        question=question,
    )
    chunk = TimedChunk("video", time_ms, 0, sequence, {})
    return operation_payload(
        f"step-{sequence}", "append", chunk=chunk, data=step.to_dict()
    )


def session_events(
    messages: Iterable[OutgoingMessage],
) -> list[tuple[int | None, SessionEvent]]:
    """The turn and the payload of every chunk the session sent, as a client would decode them; the number of an answer is its turn."""
    chunks = [
        TimedChunk.from_dict(message.data)
        for message in messages
        if message.type == "stream"
    ]
    assert {chunk.format for chunk in chunks} == {SESSION_EVENT_FORMAT}
    return [(chunk.turn, chunk.payload) for chunk in chunks]
