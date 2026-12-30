# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Live chunk framing, attributes and private delegation tasks."""

import pytest

from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import DelegationStream

IDS = dict(silence=1, response=2, backchannel=3, listen=4, turn_eos=5, im_end=6)
ATTRS = {7: "喜悦", 8: "语速慢"}
OPENING, CLOSING = 9, 10
SPECIAL = set(IDS.values()) | set(ATTRS) | {OPENING, CLOSING}


def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
    assert not skip_special_tokens
    return "".join(map(chr, tokens))


def parse(stream: DelegationStream, tokens: list[int]) -> dict[str, object]:
    original = tokens.copy()
    result = stream.parse(tokens, IDS, SPECIAL, ATTRS, decode)
    assert tokens == result["token_ids"] == original
    assert result["raw"] == "".join(map(chr, original))
    return result


@pytest.fixture
def stream() -> DelegationStream:
    return DelegationStream(OPENING, CLOSING)


def test_complete_turn_returns_speech_and_attributes(stream: DelegationStream) -> None:
    result = parse(stream, [2, 7, 8, 100, 101, 5, 6])
    assert result["text_token_ids"] == [100, 101]
    assert result["attributes"] == ["喜悦", "语速慢"]
    assert result["turn_eos"] and not result["protocol_errors"]


def test_attribute_in_continuation_is_an_error_until_listen_ends_the_turn(
    stream: DelegationStream,
) -> None:
    parse(stream, [2, 100, 6])
    continuation = parse(stream, [2, 7, 100, 6])
    assert "attribute_in_continuation" in continuation["protocol_errors"]
    assert not parse(stream, [4, 6])["text"] and not stream.active
    assert "quiet_state_payload" in parse(stream, [1, 7, 6])["protocol_errors"]


def test_spoken_prefix_is_kept_and_each_task_is_dispatched_once(
    stream: DelegationStream,
) -> None:
    result = parse(stream, [2, 100, OPENING, 65, CLOSING, 5, 6])
    assert result["text_token_ids"] == [100] and result["delegations"] == ["A"]
    result = parse(stream, [2, 101, OPENING, 65, 6])
    assert result["text_token_ids"] == [101] and not result["delegations"]
    # Another session is unaffected by the task still open in this one.
    other = DelegationStream(OPENING, CLOSING)
    assert parse(other, [2, 102, 5, 6])["text"] == "f"
    result = parse(stream, [2, 66, CLOSING, OPENING, 67, CLOSING, 5, 6])
    assert not result["text"] and result["delegations"] == ["AB", "C"]
    assert not result["protocol_errors"]


@pytest.mark.parametrize(
    "blocks",
    [
        [[OPENING, 65, CLOSING, 5, 6]],
        [[OPENING, 65, 6], [2, 66, CLOSING, 67, 5, 6]],
        [[2, OPENING, 65, 6], [66, 6], [2, CLOSING, 67, 5, 6]],
        [[2, OPENING, 65, 6], [CLOSING, 66, 5, 6]],
        [[OPENING, 6], [2, 65, 6], [2, 66, CLOSING, 67, 5, 6]],
    ],
)
def test_invalid_first_state_quarantines_the_task_until_its_close(
    stream: DelegationStream, blocks: list[list[int]]
) -> None:
    # Private tokens stay quarantined across chunks, but speech after the
    # matching close is allowed.
    for raw in blocks:
        result = parse(stream, raw)
        assert not result["delegations"]
        if raw[0] != 2:
            assert result["state"] == "invalid"
            assert "invalid_first_state" in result["protocol_errors"]
            assert not result["text_token_ids"]
        else:
            assert result["text_token_ids"] == ([67] if 67 in raw else [])
    assert not stream.depth and not stream.pending
    recovered = parse(stream, [2, OPENING, 68, CLOSING, 5, 6])
    assert recovered["delegations"] == ["D"]


@pytest.mark.parametrize(
    "malformed",
    [
        [],
        [2, 65],
        [2, 5, 5, 6],
        [2, CLOSING, 5, 6],
        [2, OPENING, 65, OPENING, 66, CLOSING, CLOSING, 5, 6],
        [2, OPENING, 65, 5, 6],
        [1, OPENING, 65, CLOSING, 6],
        [2, OPENING, 32, CLOSING, 6],
        [2, OPENING, 65, 4, CLOSING, 6],
    ],
)
def test_malformed_block_yields_neither_speech_nor_task(
    stream: DelegationStream, malformed: list[int]
) -> None:
    result = parse(stream, malformed)
    assert result["protocol_errors"]
    assert not result["delegations"] and not result["text"]


@pytest.mark.parametrize(
    "bad",
    [[1, OPENING, 65, 6], [2, OPENING, 65], [2, 7, 7, OPENING, 65, 6]],
)
def test_task_opened_in_a_bad_block_is_discarded_at_its_close(
    stream: DelegationStream, bad: list[int]
) -> None:
    assert parse(stream, bad)["protocol_errors"]
    result = parse(stream, [2, 66, CLOSING, 5, 6])
    assert not result["text"] and not result["delegations"]


def test_listen_drops_the_open_task(stream: DelegationStream) -> None:
    parse(stream, [OPENING, 65, 6])
    parse(stream, [4, 6])
    assert not stream.pending and not stream.depth
    late_close = parse(stream, [2, CLOSING, 5, 6])
    assert "unexpected_delegation_close" in late_close["protocol_errors"]
