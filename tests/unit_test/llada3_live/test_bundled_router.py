# SPDX-License-Identifier: Apache-2.0
"""Stream contract of the Thinker to Talker router on a tiny byte-level package."""

import json
from pathlib import Path

import pytest
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers

from sglang_omni.models.llada3_live.duplex_live.router.qwen_chunk_router import (
    QWEN_PATTERN,
    QwenChunkRouter,
)

CHARACTER = "好".encode()
EOD_ID, PAD_ID = 1000, 1001


def write_router_package(package: Path) -> None:
    """Write a byte vocabulary with one merge, hi, and one partial-character Live ID."""
    vocab = {
        symbol: i
        for i, symbol in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))
    }
    byte_count = len(vocab)
    vocab["hi"] = byte_count
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[("h", "i")]))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(QWEN_PATTERN), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tokenizer.save(str(package / "qwen_ordinary_tokenizer.json"))
    # Every byte is a Live ID of its own. The last Live ID holds the first two
    # of the three bytes of CHARACTER.
    head = tokenizer.encode(CHARACTER.decode(), add_special_tokens=False).ids[:2]
    qwen_ids_by_live_id = [[i] for i in range(byte_count)] + [head]
    mapping = {
        "live_ordinary_size": len(qwen_ids_by_live_id),
        "qwen_ordinary_size": len(vocab),
        "qwen_embedding_rows": PAD_ID + 1,
        "qwen_ids_by_live_id": qwen_ids_by_live_id,
        "protocol": {
            "config_ids": {"tts_eos_token_id": EOD_ID, "tts_pad_token_id": PAD_ID}
        },
    }
    (package / "mapping.json").write_text(json.dumps(mapping))
    (package / "stream_config.json").write_text("{}")


@pytest.fixture
def router(tmp_path: Path) -> QwenChunkRouter:
    write_router_package(tmp_path)
    return QwenChunkRouter(tmp_path)


def test_truncated_utf8_tail_is_rejected_before_any_state_change(
    router: QwenChunkRouter,
) -> None:
    head = router.live_bytes.index(CHARACTER[:2])
    tail = router.live_bytes.index(CHARACTER[2:])
    stream = router.new_stream()
    with pytest.raises(UnicodeDecodeError):
        stream.push([head], final=True)
    assert stream.status["input_live_tokens"] == 0
    assert not stream.status["closed"]
    assert stream.read() is None
    stream.push([head, tail], final=True)
    packet = stream.read()
    assert packet.is_final
    text = b"".join(router.qwen_bytes[i] for i in packet.ids[: packet.text_length])
    assert text == CHARACTER


def test_packets_hold_five_ids_and_the_last_one_ends_with_eod_and_pad(
    router: QwenChunkRouter,
) -> None:
    hi, a, b, c, d, e = (
        router.qwen_bytes.index(text) for text in (b"hi", b"a", b"b", b"c", b"d", b"e")
    )
    stream = router.new_stream()
    # Five Live IDs merge into four Qwen IDs, one short of a packet.
    stream.push([router.live_bytes.index(bytes([byte])) for byte in b"hiabc"])
    assert stream.read() is None
    stream.push([router.live_bytes.index(bytes([byte])) for byte in b"de"], final=True)
    packets = [packet.to_dict() for packet in iter(stream.read, None)]
    assert packets == [
        dict(qwen_ids=[hi, a, b, c, d], text_length=5, valid_length=5, is_final=False),
        dict(
            qwen_ids=[e, EOD_ID, PAD_ID, PAD_ID, PAD_ID],
            text_length=1,
            valid_length=2,
            is_final=True,
        ),
    ]
    assert stream.drained
