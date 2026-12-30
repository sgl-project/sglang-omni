# SPDX-License-Identifier: Apache-2.0
"""Cross-packet merge, immediate start, bounded tail and byte conservation."""

import pytest

from sglang_omni.models.llada3_live.duplex_live.qwen_token_stream import QwenTokenStream

WORDS = ["你", "好", "你好", "今天", "我们", "今天我们", "。", "!"]
TABLE = {
    **{i: word.encode() for i, word in enumerate(WORDS)},
    100: b"\xf0\xa0",
    101: b"\xae\xb7",
}


class Tokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        if text == "𠮷":
            return [100, 101]
        out = []
        while text:
            word = max((w for w in WORDS if text.startswith(w)), key=len)
            out.append(WORDS.index(word))
            text = text[len(word) :]
        return out


@pytest.fixture
def stream() -> QwenTokenStream:
    return QwenTokenStream(Tokenizer(), TABLE)


def test_tokens_merge_across_packets(stream: QwenTokenStream) -> None:
    out = stream.feed("你好今天", now=0)
    # Starts without waiting for another packet or sentence.
    assert out == [2]
    out += stream.feed("我们", now=0.4)
    out += stream.feed("。", now=0.8)
    out += stream.flush(now=0.8)
    assert out == Tokenizer().encode("你好今天我们。", False)
    assert stream.conflicts == 0 and stream.output_tokens == 3


def test_deadline_flushes_the_tail_without_losing_later_bytes(
    stream: QwenTokenStream,
) -> None:
    assert stream.feed("你好今天", now=0) == [2]
    assert 0 < stream.remaining(now=0.49) < 0.02
    assert stream.flush(now=0.5, deadline=True) == [3]
    assert stream.deadline_flushes == 1 and stream.remaining(now=0.5) is None
    # A delayed continuation cannot rewrite already submitted text or lose bytes.
    tail = stream.feed("我们。", now=0.6) + stream.flush(now=0.6)
    assert b"".join(TABLE[i] for i in [2, 3] + tail).decode() == "你好今天我们。"
    assert stream.conflicts == 1


def test_one_token_first_packet_starts_immediately(stream: QwenTokenStream) -> None:
    assert stream.feed("今天", now=0) == [3]
    assert stream.remaining(now=0) is None
    assert stream.feed("我们。", now=0.4) + stream.flush(now=0.4) == [4, 6]
    assert stream.conflicts == 1


def test_character_split_over_tokens_is_emitted_whole(stream: QwenTokenStream) -> None:
    assert stream.feed("𠮷", now=0) == [100, 101]
    assert stream.flush(now=0) == []
