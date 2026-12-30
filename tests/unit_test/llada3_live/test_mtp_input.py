# SPDX-License-Identifier: Apache-2.0
"""MTP ingress boundaries: partial UTF-8, exact fourth-token PAD and cancellation."""

import threading
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.llada3_live.duplex_live.mtp_runtime import (
    OnlineChunk,
    OnlineInput,
    SpeechCancelled,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.talker_runtime import (
    TTS_PAD_TOKEN_ID,
)


class Embedding:
    def run(self, inputs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"text_values": inputs["text_ids"].unsqueeze(-1)}


class PacketTN:
    def __init__(self, language: str) -> None:
        self.packets = []

    def feed(self, text: str) -> tuple[str, str, list[object]]:
        self.packets.append(text)
        return text.replace("20元", "二十元"), "", []

    def flush(self) -> tuple[str, str, list[object]]:
        return "", "", []


class Tokenizer:
    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        ids = []
        while text:
            for word, token in [(" x你", 5), ("二十元", 6), ("123", 4), ("a", 0)]:
                if text.startswith(word):
                    ids.append(token)
                    text = text[len(word) :]
                    break
            else:
                raise AssertionError(text)
        return ids


@pytest.fixture
def runtime() -> SimpleNamespace:
    return SimpleNamespace(
        device="cpu",
        manifest={"max_text_tokens": 4096},
        stages={"text_embedding": Embedding()},
        pad_after=4,
    )


@pytest.fixture
def normalized_stream() -> OnlineInput:
    return OnlineInput(
        [
            b"a",
            b" x\xe4",
            b"\xbd\xa0",
            "20元".encode(),
            b"123",
            " x你".encode(),
            "二十元".encode(),
        ],
        threading.Event(),
        "chinese",
        SimpleNamespace(StreamingTextNormalizer=PacketTN),
        Tokenizer(),
    )


def closed_stream(table: list[bytes], packets: list[list[int]]) -> OnlineInput:
    """Build an input without text normalization whose packets have all arrived."""
    stream = OnlineInput(table, threading.Event(), "chinese", None)
    for packet in packets:
        stream.packets.put(packet)
    stream.packets.put(None)
    return stream


def iter_values(
    stream: OnlineInput, runtime: SimpleNamespace
) -> Iterator[tuple[OnlineChunk, list[int]]]:
    for chunk in stream:
        yield chunk, [int(value.item()) for value in chunk.values(runtime)]


def check_cancel_unblocks_read(stream: OnlineInput) -> None:
    finished = threading.Event()

    def wait_for_packet() -> None:
        try:
            stream.read()
        except SpeechCancelled:
            finished.set()

    thread = threading.Thread(target=wait_for_packet, daemon=True)
    thread.start()
    try:
        stream.cancelled.set()
        thread.join(timeout=0.3)
        assert finished.is_set() and not thread.is_alive()
    finally:
        stream.cancelled.set()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    ("packets", "expected"),
    [
        ([[0], [1, 2, 3]], [0, 1, 2, 3, TTS_PAD_TOKEN_ID]),
        ([[0], [1, 2], [3], [4]], [0, 1, 2, 3, TTS_PAD_TOKEN_ID, 4]),
    ],
)
def test_pad_follows_the_fourth_token_across_packets(
    runtime: SimpleNamespace, packets: list[list[int]], expected: list[int]
) -> None:
    # Split the first Chinese character across token packets, as a byte BPE can.
    table = [b"\xe4", b"\xbd\xa0", "好".encode(), b"!", b" x"]
    chunks = list(iter_values(closed_stream(table, packets), runtime))
    assert len(chunks) == 1 and chunks[0][0].is_last
    assert chunks[0][0].text == b"".join(
        table[i] for packet in packets for i in packet
    ).decode("utf-8")
    assert chunks[0][1] == expected


def test_sentence_boundary_inside_one_packet_splits_the_segment(
    runtime: SimpleNamespace,
) -> None:
    stream = closed_stream([b"a", b"."], [[0] * 100 + [1] + [0] * 100 + [1]])
    chunks = list(iter_values(stream, runtime))
    assert [chunk.text for chunk, _ in chunks] == ["a" * 100 + "."] * 2
    assert [chunk.is_last for chunk, _ in chunks] == [False, True]
    assert all(values.count(TTS_PAD_TOKEN_ID) == 1 for _, values in chunks)


@pytest.mark.parametrize("sep", ["、", "，", ","])
def test_dense_list_splits_on_a_separator_without_losing_tokens(
    runtime: SimpleNamespace, sep: str
) -> None:
    stream = closed_stream(
        ["十".encode(), sep.encode()],
        [[0, 1] * 23 + [0], [1] + [0, 1] * 21 + [0]],
    )
    chunks = list(iter_values(stream, runtime))
    assert [chunk.text for chunk, _ in chunks] == [
        ("十" + sep) * 24,
        ("十" + sep) * 21 + "十",
    ]
    assert [chunk.is_last for chunk, _ in chunks] == [False, True]
    assert all(values.count(TTS_PAD_TOKEN_ID) == 1 for _, values in chunks)


def test_single_comma_does_not_split_the_segment(runtime: SimpleNamespace) -> None:
    stream = closed_stream([b"a", b","], [[0] * 100 + [1] + [0] * 40])
    assert len(list(iter_values(stream, runtime))) == 1


def test_cancel_unblocks_a_read_waiting_for_the_first_packet() -> None:
    check_cancel_unblocks_read(OnlineInput([], threading.Event(), "chinese", None))


def test_normalized_packets_are_read_without_waiting_for_the_end(
    normalized_stream: OnlineInput,
) -> None:
    stream = normalized_stream
    stream.packets.put([0, 1])
    # No finish or future packet is necessary for the first complete input IDs.
    assert stream.read() == [0]
    stream.packets.put([2])
    stream.packets.put([3])
    stream.packets.put([4])
    stream.packets.put(None)
    assert stream.read() == [5]
    assert stream.read() == [6]
    # EOF flushes the final tail immediately.
    assert stream.read() == [4]
    assert stream.read() is None
    assert stream.normalized_packets == 1
    assert stream.normalizer.packets == ["a", " x你", "20元", "123"]


def test_cancel_does_not_wait_for_the_pending_token_hold(
    normalized_stream: OnlineInput,
) -> None:
    # A pending BPE tail must not turn a 500 ms hold into cancellation latency.
    normalized_stream.packets.put([0, 5])
    assert normalized_stream.read() == [0]
    assert normalized_stream.token_stream.pending_since is not None
    check_cancel_unblocks_read(normalized_stream)
