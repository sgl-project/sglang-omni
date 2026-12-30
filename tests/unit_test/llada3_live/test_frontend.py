# SPDX-License-Identifier: Apache-2.0
"""The Thinker session adapter's context budget, without a model."""

from types import SimpleNamespace

import pytest

from sglang_omni.admission import ContextExhaustedError
from sglang_omni.models.llada3_live.config import CONTEXT_LENGTH
from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import MAX_DUPLEX_TOKENS
from sglang_omni.models.llada3_live.duplex_live.llada_live_frontend import (
    LLaDA3LiveAdapter,
    LLaDA3LiveEngine,
)
from sglang_omni.proto.session import SessionIdentity

CHUNK_TOKENS = 16


@pytest.mark.parametrize("missing_tokens", [1, 9])
def test_chunk_without_room_for_a_whole_frame_ends_the_session(
    missing_tokens: int,
) -> None:
    """A chunk near the end of the context ran with a shortened token budget, and its cut reply failed the session as a broken frame."""
    adapter = LLaDA3LiveAdapter(None)
    identity = SessionIdentity("call", 1)
    assert adapter.plan_history_cut(identity, None, 1000, 1000) is None
    with pytest.raises(ContextExhaustedError) as refusal:
        adapter.plan_history_cut(identity, None, 1000 + missing_tokens, 1000)
    assert ContextExhaustedError.matches(refusal.value)


def test_instructions_fill_the_context_up_to_one_whole_chunk() -> None:
    engine = object.__new__(LLaDA3LiveEngine)
    engine.chunk = [0] * CHUNK_TOKENS
    engine.default_system_text = "default"
    engine.system_prompt_time = None
    room = CONTEXT_LENGTH - CHUNK_TOKENS - MAX_DUPLEX_TOKENS
    engine.framing = SimpleNamespace(system_ids=lambda text: [0] * room)
    assert len(engine.prepare_system_prompt("long")) == room
    engine.framing = SimpleNamespace(system_ids=lambda text: [0] * (room + 1))
    with pytest.raises(ContextExhaustedError) as refusal:
        engine.prepare_system_prompt("long")
    assert ContextExhaustedError.matches(refusal.value)
