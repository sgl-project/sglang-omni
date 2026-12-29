"""Cross-packet merge, immediate start, bounded tail and byte conservation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.qwen_token_stream import QwenTokenStream

WORDS = ["你", "好", "你好", "今天", "我们", "今天我们", "。", "!"]
TABLE = {i: word.encode() for i, word in enumerate(WORDS)}
TABLE.update({100: b"\xf0\xa0", 101: b"\xae\xb7"})


class Tokenizer:
    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        if text == "𠮷":
            return [100, 101]
        out = []
        while text:
            word = max((w for w in WORDS if text.startswith(w)), key=len)
            out.append(WORDS.index(word))
            text = text[len(word) :]
        return out


t = Tokenizer()
s = QwenTokenStream(t, TABLE)
out = s.feed("你好今天", now=0)
assert out == [2]  # Starts without waiting for another packet or sentence.
out += s.feed("我们", now=0.4)
out += s.feed("。", now=0.8)
out += s.flush(now=0.8)
assert out == t.encode("你好今天我们。", False)
assert s.conflicts == 0 and s.output_tokens == 3

s = QwenTokenStream(t, TABLE)
assert s.feed("你好今天", now=0) == [2]
assert 0 < s.remaining(now=0.49) < 0.02
assert s.flush(now=0.5, deadline=True) == [3]
assert s.deadline_flushes == 1 and s.remaining(now=0.5) is None
# A delayed continuation cannot rewrite already submitted text or lose bytes.
tail = s.feed("我们。", now=0.6) + s.flush(now=0.6)
assert b"".join(TABLE[i] for i in [2, 3] + tail).decode() == "你好今天我们。"
assert s.conflicts == 1

s = QwenTokenStream(t, TABLE)
assert s.feed("今天", now=0) == [3]  # One-token first packets start immediately.
assert s.remaining(now=0) is None
assert s.feed("我们。", now=0.4) + s.flush(now=0.4) == [4, 6]
assert s.conflicts == 1

s = QwenTokenStream(t, TABLE)
assert s.feed("𠮷", now=0) == [100, 101]
assert s.flush(now=0) == []
print("QWEN_TOKEN_STREAM_PASS")
