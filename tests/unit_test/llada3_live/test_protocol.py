# SPDX-License-Identifier: Apache-2.0
"""Verify turn framing and private delegation boundaries across audio blocks."""

from sglang_omni.models.llada3_live.protocol import Decision, DelegationStream


def test_stream_framing_and_task_isolation() -> None:
    ids = dict(silence=1, response=2, backchannel=3, listen=4, turn_eos=5, im_end=6)
    attrs = {7: "喜悦", 8: "语速慢"}
    opening, closing = 9, 10
    special = set(ids.values()) | set(attrs) | {opening, closing}
    p = DelegationStream(opening, closing)

    def decode(tokens: list[int], *, skip_special_tokens: bool) -> str:
        assert not skip_special_tokens
        return "".join(map(chr, tokens))

    def parse(tokens: list[int], stream: DelegationStream = p) -> Decision:
        original = tokens.copy()
        result = stream.parse(tokens, ids, special, attrs, decode)
        assert tokens == result["token_ids"] == original
        assert result["raw"] == "".join(map(chr, original))
        return result

    r = parse([2, 7, 8, 100, 101, 5, 6])
    assert r["text_token_ids"] == [100, 101] and r["attributes"] == ["喜悦", "语速慢"]
    assert r["turn_eos"] and not r["protocol_errors"]
    parse([2, 100, 6])
    assert "attribute_in_continuation" in parse([2, 7, 100, 6])["protocol_errors"]
    assert not parse([4, 6])["text"] and not p.active
    assert "quiet_state_payload" in parse([1, 7, 6])["protocol_errors"]

    # Keep the spoken prefix and dispatch each complete task once.
    r = parse([2, 100, opening, 65, closing, 5, 6])
    assert r["text_token_ids"] == [100] and r["delegations"] == ["A"]
    r = parse([2, 101, opening, 65, 6])
    assert r["text_token_ids"] == [101] and not r["delegations"]
    assert parse([2, 102, 5, 6], DelegationStream(opening, closing))["text"] == "f"
    r = parse([2, 66, closing, opening, 67, closing, 5, 6])
    assert (
        not r["text"] and r["delegations"] == ["AB", "C"] and not r["protocol_errors"]
    )

    # Native LLaDA-Live framing: don't skip a malformed opener. Keep private
    # tokens quarantined across chunks, but allow speech after the matching close.
    for blocks in [
        [[opening, 65, closing, 5, 6]],
        [[opening, 65, 6], [2, 66, closing, 67, 5, 6]],
        [[2, opening, 65, 6], [66, 6], [2, closing, 67, 5, 6]],
        [[2, opening, 65, 6], [closing, 66, 5, 6]],
        [[opening, 6], [2, 65, 6], [2, 66, closing, 67, 5, 6]],
    ]:
        p.reset()
        for raw in blocks:
            r = parse(raw)
            assert not r["delegations"]
            if raw[0] != 2:
                assert (
                    r["state"] == "invalid"
                    and "invalid_first_state" in r["protocol_errors"]
                )
                assert not r["text_token_ids"]
            else:
                assert r["text_token_ids"] == ([67] if 67 in raw else [])
        assert not p.depth and not p.pending
        assert parse([2, opening, 68, closing, 5, 6])["delegations"] == ["D"]

    for malformed in [
        [],
        [2, 65],
        [2, 5, 5, 6],
        [2, closing, 5, 6],
        [2, opening, 65, opening, 66, closing, closing, 5, 6],
        [2, opening, 65, 5, 6],
        [1, opening, 65, closing, 6],
        [2, opening, 32, closing, 6],
        [2, opening, 65, 4, closing, 6],
    ]:
        p.reset()
        r = parse(malformed)
        assert (
            r["protocol_errors"] and not r["delegations"] and not r["text"]
        ), malformed

    for bad in [[1, opening, 65, 6], [2, opening, 65], [2, 7, 7, opening, 65, 6]]:
        p.reset()
        assert parse(bad)["protocol_errors"]
        r = parse([2, 66, closing, 5, 6])
        assert not r["text"] and not r["delegations"]

    parse([opening, 65, 6])
    parse([4, 6])
    assert not p.pending and not p.depth
    assert "unexpected_delegation_close" in parse([2, closing, 5, 6])["protocol_errors"]
