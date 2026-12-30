# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for block boundaries, sampling, and asynchronous results."""

from array import array
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from sglang_omni.models.llada3_live.protocol import (
    MAX_BLOCK_TOKENS,
    DelegationStream,
    DuplexProtocol,
    session_prompt,
)
from sglang_omni.models.llada3_live.realtime import LiveSession
from sglang_omni.models.llada3_live.talker.token_stream import (
    ordinary_tokenizer,
    speech_tokens,
)
from sglang_omni.proto.session import SessionIdentity
from sglang_omni.proto.tools import tool_responses_of
from sglang_omni.serve.realtime.types import ProtocolError


def test_prompt_uses_session_date_and_ignores_empty_overrides() -> None:
    now = datetime(2025, 12, 31, 17, tzinfo=timezone.utc)
    prompt = session_prompt("  ", "Default", now)
    assert prompt.startswith("Default") and "2026年1月1日" in prompt
    assert session_prompt(prompt, "Default", now) == prompt


def test_full_block_with_every_attribute_category() -> None:
    ids = dict(silence=1, response=2, backchannel=3, listen=4, turn_eos=5, im_end=6)
    attributes = dict(enumerate(["喜悦", "语速快", "语调高", "音量大", "四川话"], 7))
    tokens = [2, *attributes, 101, 102, 103, 104, 105, 5, 6]
    assert len(tokens) == MAX_BLOCK_TOKENS
    decision = DelegationStream(12, 13).parse(
        tokens,
        ids,
        set(range(1, 14)),
        attributes,
        lambda values, **options: "".join(map(chr, values)),
    )
    assert not decision["protocol_errors"] and decision["turn_eos"]


@pytest.mark.parametrize(
    "generated,delegating",
    [([], False), ([2, 8], True), ([2, 4], False), ([1], False), ([2, 5], False)],
)
def test_sampling_cannot_change_control_or_delegation(
    generated: list[int], delegating: bool
) -> None:
    protocol = object.__new__(DuplexProtocol)
    protocol.ids = {"response": 2, "backchannel": 3, "turn_eos": 4}
    protocol.delimiters = (5, 6)
    logits = torch.arange(10, dtype=torch.float32)
    protocol.sample_speech(logits, torch.arange(10) < 7, generated, [], delegating, 1.0)
    assert logits.argmax() == 9 and torch.isfinite(logits).sum() == 1


@pytest.mark.parametrize(
    "generated,winner,delegating,expected",
    [
        ([2, 7, 8, 9, 10], 11, False, None),
        ([2, 7, 8, 9, 10, 11], 12, False, 1),
        ([2, 7, 8, 9, 10, 11], 4, False, 4),
        ([2, 7, 8, 9, 10, 11], 5, False, 5),
        ([2, 7, 8, 9, 10, 11], 12, True, None),
        ([2, 5, 7, 8, 9, 10, 11], 12, False, None),
        ([2, 7, 4], 11, False, 1),
        ([2] + [7] * (MAX_BLOCK_TOKENS - 2), 12, True, 1),
    ],
)
def test_block_limit_preserves_turn_and_task_boundaries(
    generated: list[int], winner: int, delegating: bool, expected: int | None
) -> None:
    protocol = object.__new__(DuplexProtocol)
    protocol.im_end = 1
    protocol.ids = {"turn_eos": 4}
    protocol.delimiters = (5, 6)
    protocol.special = set(range(7))
    logits = torch.zeros(13)
    logits[winner] = 1
    closed = protocol.close_block(logits, array("q", generated), delegating)
    if expected is None:
        assert not closed and logits.argmax() == winner and logits.isfinite().all()
    else:
        assert closed and logits.argmax() == expected and logits.isfinite().sum() == 1


@pytest.mark.parametrize("control_wins", [False, True])
def test_repetition_applies_to_recent_spoken_words_only(control_wins: bool) -> None:
    protocol = object.__new__(DuplexProtocol)
    protocol.ids = {"response": 2, "backchannel": 3, "turn_eos": 4}
    protocol.delimiters = (5, 6)
    protocol.special = set(range(7))
    logits = torch.arange(10, dtype=torch.float32)
    logits[4] = 11 if control_wins else 4
    protocol.sample_speech(
        logits, torch.arange(10) < 7, array("q", [2, 1, 8]), [9] + [8] * 126, False, 2
    )
    if control_wins:
        assert logits.argmax() == 4 and torch.isfinite(logits).sum() == 1
    else:
        assert (
            logits[9] == 4.5
            and logits[8] == 4
            and logits.argmax() == 7
            and not torch.isfinite(logits[:7]).any()
        )


@pytest.fixture
def tokenizer(tmp_path: Path) -> Tokenizer:
    vocab = {c: i for i, c in enumerate(pre_tokenizers.ByteLevel.alphabet())}
    vocab.update({"so": 256, "sor": 257, "sort": 258})
    tokenizer = Tokenizer(models.BPE(vocab, [("s", "o"), ("so", "r"), ("sor", "t")]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<|im_end|>"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return ordinary_tokenizer(path)


@pytest.mark.parametrize(
    "parts",
    [
        ["There is no interference,so", "rt of."],
        ["中文", "测试。"],
        ["hello ", "world"],
        ["items #3", " and #4"],
        ["😀", " 咖啡", "☕"],
        ["<|im_", "end|>"],
        ["你", "好 ", "again."],
    ],
)
def test_stream_tokenization_preserves_bytes_and_merges_suffix(
    tokenizer: Tokenizer, parts: list[str]
) -> None:
    ids = sum(speech_tokens(tokenizer, parts), [])
    assert ids == tokenizer.encode("".join(parts)).ids
    assert tokenizer.decode(ids) == "".join(parts)


def test_first_token_is_immediate_and_idle_flush_is_final(tokenizer: Tokenizer) -> None:
    stream = speech_tokens(tokenizer, iter(["a", "so", "", "rt"]))
    assert next(stream) == tokenizer.encode("a").ids
    assert next(stream) == [256]
    assert tokenizer.decode(sum(stream, [])) == "rt"


@pytest.mark.asyncio
async def test_task_result_is_ordered_scoped_and_single_use() -> None:
    client = AsyncMock()
    bridge = LiveSession(client)
    bridge.session_identity = SessionIdentity("test")
    bridge.unanswered.add("id")
    for invalid in (" ", "x" * 2049):
        with pytest.raises(ProtocolError):
            await bridge.answer_call("id", invalid)
    await bridge.answer_call("id", "Result")
    args = client.control_session.await_args
    assert args.kwargs["stages"] == ["thinker"]
    assert tool_responses_of(args.args[1])[0].response == "Result"
    with pytest.raises(ProtocolError):
        await bridge.answer_call("id", "Duplicate")
    client.control_session.assert_awaited_once()
