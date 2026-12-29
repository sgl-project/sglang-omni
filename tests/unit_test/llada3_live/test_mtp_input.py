"""MTP ingress boundaries: partial UTF-8, exact fourth-token PAD and cancellation."""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.mtp_runtime import OnlineInput, SpeechCancelled


class Embedding:
    def run(self, inputs):
        return {"text_values": inputs["text_ids"].unsqueeze(-1)}


def consume(packets):
    # Split the first Chinese character across token packets, as a byte BPE can.
    table = [b"\xe4", b"\xbd\xa0", "好".encode(), b"!", b" x"]
    stream = OnlineInput(table, threading.Event(), "chinese", None)
    for packet in packets:
        stream.packets.put(packet)
    stream.packets.put(None)
    runtime = SimpleNamespace(
        device="cpu",
        manifest={"max_text_tokens": 4096},
        stages={"text_embedding": Embedding()},
    )
    chunks = list(iter_values(stream, runtime))
    assert len(chunks) == 1 and chunks[0][0].is_last
    assert chunks[0][0].text == b"".join(
        table[i] for packet in packets for i in packet
    ).decode("utf-8")
    return chunks[0][1]


def iter_values(stream, runtime):
    for chunk in stream:
        yield chunk, [int(v.item()) for v in chunk.values(runtime)]


assert consume([[0], [1, 2, 3]]) == [0, 1, 2, 3, 151671]
assert consume([[0], [1, 2], [3], [4]]) == [0, 1, 2, 3, 151671, 4]
# A sentence boundary inside a single router packet must not be missed.
stream = OnlineInput([b"a", b"."], threading.Event(), "chinese", None)
stream.packets.put([0] * 100 + [1] + [0] * 100 + [1])
stream.packets.put(None)
runtime = SimpleNamespace(
    device="cpu",
    manifest={"max_text_tokens": 4096},
    stages={"text_embedding": Embedding()},
)
chunks = list(iter_values(stream, runtime))
assert [chunk.text for chunk, _ in chunks] == ["a" * 100 + "."] * 2
assert [chunk.is_last for chunk, _ in chunks] == [False, True]
assert all(values.count(151671) == 1 for _, values in chunks)

# Split a dense list on a separator without losing tokens or adding waits.
for sep in ("、", "，", ","):
    stream = OnlineInput(
        ["十".encode(), sep.encode()], threading.Event(), "chinese", None
    )
    for packet in [[0, 1] * 23 + [0], [1] + [0, 1] * 21 + [0], None]:
        stream.packets.put(packet)
    chunks = list(iter_values(stream, runtime))
    assert [c.text for c, _ in chunks] == [("十" + sep) * 24, ("十" + sep) * 21 + "十"]
    assert [c.is_last for c, _ in chunks] == [False, True]
    assert all(values.count(151671) == 1 for _, values in chunks)

stream = OnlineInput([b"a", b","], threading.Event(), "chinese", None)
stream.packets.put([0] * 100 + [1] + [0] * 40)
stream.packets.put(None)
assert len(list(iter_values(stream, runtime))) == 1

stream = OnlineInput([], threading.Event(), "chinese", None)
finished = threading.Event()


def waiting():
    try:
        stream.read()
    except SpeechCancelled:
        finished.set()


thread = threading.Thread(target=waiting)
thread.start()
stream.cancelled.set()
thread.join(timeout=0.3)
assert finished.is_set() and not thread.is_alive()


class PacketTN:
    def __init__(self, language):
        self.packets = []

    def feed(self, text):
        self.packets.append(text)
        return text.replace("20元", "二十元"), "", []

    def flush(self):
        return "", "", []


class Tokenizer:
    def encode(self, text, add_special_tokens):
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


stream = OnlineInput(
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
stream.packets.put([0, 1])
# No finish or future packet is necessary for the first complete input IDs.
assert stream.read() == [0]
stream.packets.put([2])
stream.packets.put([3])
stream.packets.put([4])
stream.packets.put(None)
assert stream.read() == [5]
assert stream.read() == [6]
assert stream.read() == [4]  # EOF flushes the final tail immediately.
assert stream.read() is None
assert stream.normalized_packets == 1
assert stream.normalizer.packets == ["a", " x你", "20元", "123"]

# A pending BPE tail must not turn a 500 ms hold into cancellation latency.
stream = OnlineInput(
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
stream.packets.put([0, 5])
assert stream.read() == [0] and stream.token_stream.pending_since is not None
finished.clear()
thread = threading.Thread(target=waiting)
thread.start()
stream.cancelled.set()
thread.join(timeout=0.3)
assert finished.is_set() and not thread.is_alive()
print("MTP_INPUT_PASS")
