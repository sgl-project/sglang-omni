# SPDX-License-Identifier: Apache-2.0
"""The reply text the Thinker adapter releases per chunk when a character spans chunks."""

from types import SimpleNamespace

from sglang_omni.models.llada3_live.duplex_live.llada_live_frontend import (
    LLaDA3LiveAdapter,
)
from sglang_omni.proto.session import SessionIdentity


class ByteTokenizer:
    """One token per UTF-8 byte, decoded the way byte-level BPE decodes an incomplete tail."""

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8", errors="replace")


def make_adapter() -> LLaDA3LiveAdapter:
    engine = SimpleNamespace(
        spoken={},
        tokenizer=ByteTokenizer(),
        speech_decode=SimpleNamespace(histories={}),
        first=set(),
        primed={},
        session_systems={},
        delegation_streams={},
        audio=SimpleNamespace(close_context=lambda sid: None),
    )
    return LLaDA3LiveAdapter(engine)


def chunk(data: bytes, state: str = "response", turn_eos: bool = False) -> dict:
    return dict(
        state=state,
        text_token_ids=list(data),
        turn_eos=turn_eos,
        delegation_started=False,
    )


def test_character_cut_by_a_chunk_boundary_is_released_once_whole() -> None:
    adapter = make_adapter()
    text = "你好😀"
    data = text.encode()
    pieces = [data[:4], data[4:6], data[6:8], data[8:]]
    deltas = [adapter.spoken_text("call", chunk(piece)) for piece in pieces]
    assert deltas == ["你", "好", "", "😀"]
    assert "".join(deltas) == text


def test_turn_end_drops_the_reply_text_state() -> None:
    adapter = make_adapter()
    assert adapter.spoken_text("call", chunk("你".encode(), turn_eos=True)) == "你"
    assert "call" not in adapter.engine.spoken
    assert adapter.spoken_text("call", chunk("好".encode())) == "好"


def test_closed_session_id_starts_clean_and_leaves_other_sessions_alone() -> None:
    """Two sessions interleave; one closes holding half a character and its id is reused."""
    adapter = make_adapter()
    first, second = "你".encode(), "好的".encode()
    assert adapter.spoken_text("a", chunk(first[:2])) == ""
    assert adapter.spoken_text("b", chunk(second[:4])) == "好"
    adapter.close(SessionIdentity("a", 1))
    assert "a" not in adapter.engine.spoken
    assert adapter.spoken_text("a", chunk("行".encode())) == "行"
    assert adapter.spoken_text("b", chunk(second[4:])) == "的"
