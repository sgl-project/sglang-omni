"""Stream five-token Thinker chunks into the LLaDA-Live Talker vocabulary.

Input is ordinary Live IDs, never upstream text. Internally, raw token bytes are
reassembled and retokenized with the packaged Qwen BPE tokenizer.
One router shares immutable assets; each utterance needs its own stream.
"""

import codecs
import json
from collections import deque
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

from tokenizers import Tokenizer

from sglang_omni.models.llada3_live.duplex_live.router.qwen_id_router import (
    QwenIdRouter,
)

QWEN_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _byte_alphabet_inverse():
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = [i for i in range(256) if i not in visible]
    inverse = {chr(i): i for i in visible}
    inverse.update({chr(256 + n): i for n, i in enumerate(missing)})
    return inverse


_BYTE_INVERSE = _byte_alphabet_inverse()


def byte_level_bytes(token):
    """Invert the GPT-2/ByteLevel alphabet, without replacement characters."""
    return bytes(_BYTE_INVERSE[c] for c in token)


@dataclass(frozen=True)
class QwenTextChunk:
    """Five text-lane IDs, including TTS EOD/PAD in the final packet only.

    valid_length counts ordinary text plus EOD, excluding transport padding.
    text_length counts only ordinary text. This is NOT an audio attention mask:
    the Talker may continue generating codec frames after text has ended.
    """

    ids: tuple
    text_length: int
    valid_length: int
    is_final: bool

    def to_dict(self):
        return dict(
            qwen_ids=list(self.ids),
            text_length=self.text_length,
            valid_length=self.valid_length,
            is_final=self.is_final,
        )


class QwenChunkRouter:
    def __init__(self, package):
        package = Path(package)
        config = json.loads((package / "stream_config.json").read_text())
        self.router = QwenIdRouter(package / "mapping.json")
        self.tokenizer = Tokenizer.from_file(
            str(package / "qwen_ordinary_tokenizer.json")
        )
        spec = json.loads(self.tokenizer.to_str())
        expected_pre = {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": QWEN_PATTERN},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        }
        if (
            spec["normalizer"] != {"type": "NFC"}
            or spec["pre_tokenizer"] != expected_pre
            or spec["added_tokens"]
            or spec.get("padding")
            or spec.get("truncation")
        ):
            raise ValueError(
                "Unsupported normalization/pretokenization or special-token handling"
            )
        else:
            pass
        model = spec["model"]
        if (
            model["type"] != "BPE"
            or model.get("dropout") is not None
            or model.get("continuing_subword_prefix")
            or model.get("end_of_word_suffix")
            or model.get("byte_fallback")
            or model.get("ignore_merges")
        ):
            raise ValueError("Expected the original deterministic ByteLevel BPE")
        else:
            pass
        vocab = model["vocab"]
        if set(vocab.values()) != set(range(self.router.qwen_ordinary_size)):
            raise ValueError("Ordinary Qwen vocabulary mismatch")
        else:
            pass
        reverse = {i: token for token, i in vocab.items()}
        self.qwen_bytes = tuple(byte_level_bytes(reverse[i]) for i in range(len(vocab)))
        self.live_bytes = tuple(
            b"".join(self.qwen_bytes[i] for i in ids) for ids in self.router.mapping
        )
        # Incoming Live IDs already identify their exact bytes. Re-normalizing
        # individual chunks can change them, and waiting for a normalization
        # boundary would add forbidden lookahead. Keep NFC only on the reference
        # tokenizer used for offline comparisons; stream conversion is byte-exact.
        self.immediate_tokenizer = Tokenizer.from_str(self.tokenizer.to_str())
        self.immediate_tokenizer.normalizer = None
        self.eod_id = self.router.protocol["config_ids"]["tts_eos_token_id"]
        self.pad_id = self.router.protocol["config_ids"]["tts_pad_token_id"]
        self.config = config

    def new_stream(self, *, mode="immediate", lookahead_live_tokens=0):
        return QwenChunkStream(
            self, mode=mode, lookahead_live_tokens=lookahead_live_tokens
        )


class QwenChunkStream:
    """Single-utterance, single-producer/single-consumer state; not thread-safe.

    Every push immediately converts ALL complete UTF-8 characters currently
    received. No complete character, grapheme, word or source token is retained
    for future merges. Only an incomplete UTF-8 suffix (at most 3 bytes) remains.
    Outputs are irreversible and preserve the incoming bytes; canonical
    whole-sentence segmentation / normalization is not promised.

    Output batching is independent: fewer than 5 converted Qwen IDs wait in the
    FIFO until another push or finish(), without any resegmentation/retraction.
    """

    INPUT_SIZE = 5
    OUTPUT_SIZE = 5

    def __init__(self, assets, *, mode, lookahead_live_tokens):
        if mode != "immediate":
            raise ValueError(
                "Only immediate mode is supported: no lookahead or boundary waiting"
            )
        else:
            pass
        if (
            isinstance(lookahead_live_tokens, bool)
            or not isinstance(lookahead_live_tokens, Integral)
            or lookahead_live_tokens != 0
        ):
            raise ValueError("lookahead_live_tokens must be 0: lookahead is disabled")
        else:
            pass
        self.assets, self.mode = assets, mode
        self.lookahead_live_tokens = int(lookahead_live_tokens)
        self._pending = b""
        self._live_lengths = deque()
        self._output = deque()
        self._closed = False
        self.input_tokens = 0
        self.output_text_tokens = 0
        self.emitted_text_tokens = 0

    @property
    def drained(self):
        return self._closed and not self._output

    @property
    def status(self):
        _, used = codecs.utf_8_decode(self._pending, "strict", False)
        return dict(
            mode=self.mode,
            input_live_tokens=self.input_tokens,
            lookahead_live_tokens=0,
            converted_qwen_text_tokens=self.output_text_tokens,
            emitted_qwen_text_tokens=self.emitted_text_tokens,
            pending_source_tokens=len(self._live_lengths),
            pending_bytes=len(self._pending),
            utf8_tail_bytes=len(self._pending) - used,
            queued_ids=len(self._output),
            closed=self._closed,
            drained=self.drained,
        )

    def push(self, live_ids, *, final=False):
        """Accept exactly 5 ordinary IDs; final=True allows 0..5 and appends EOD.

        Invalid input is rejected before state changes. Call read() repeatedly
        after each push: one input packet can produce zero or several outputs.
        For explicit upstream turn-end, call finish() instead of passing its ID.
        """
        if self._closed:
            raise RuntimeError(
                "Stream has ended; create a new stream for the next utterance"
            )
        else:
            pass
        if type(final) is not bool:
            raise TypeError("final must be bool")
        else:
            pass
        raw = [self.assets.router._ordinary_id(i) for i in live_ids]
        if (not final and len(raw) != self.INPUT_SIZE) or (
            final and len(raw) > self.INPUT_SIZE
        ):
            raise ValueError("Expected 5 Live IDs, or 0..5 IDs with final=True")
        else:
            pass
        parts = [self.assets.live_bytes[i] for i in raw]
        pending = self._pending + b"".join(parts)
        lengths = deque(self._live_lengths)
        lengths.extend(map(len, parts))
        # Strict UTF-8 errors (including an incomplete final character) are not
        # converted to U+FFFD or silently dropped. The caller can retry the input.
        text, complete_bytes = codecs.utf_8_decode(pending, "strict", final)
        ids = (
            self.assets.immediate_tokenizer.encode(text, add_special_tokens=False).ids
            if text
            else []
        )
        consumed = complete_bytes
        self._pending = pending[consumed:]
        while consumed and lengths:
            n = min(consumed, lengths[0])
            lengths[0] -= n
            consumed -= n
            if not lengths[0]:
                lengths.popleft()
            else:
                pass
        self._live_lengths = lengths
        self._output.extend(ids)
        self.input_tokens += len(raw)
        self.output_text_tokens += len(ids)
        if final:
            self._output.append(self.assets.eod_id)
            self._closed = True
        else:
            pass
        return self.status

    def finish(self):
        """Explicit turn end; flush text, then exactly one original TTS EOD."""
        return self.push([], final=True)

    def read(self):
        """Return one packet of exactly 5 IDs, or None if more input is needed.

        The final packet contains original TTS EOD followed by original TTS PAD
        as necessary. Never insert a Live control ID, EOS codec ID, or duplicate
        ordinary token for padding. Text EOD does not terminate audio generation.
        """
        if not self._output or (
            len(self._output) < self.OUTPUT_SIZE and not self._closed
        ):
            return None
        else:
            pass
        n = min(self.OUTPUT_SIZE, len(self._output))
        ids = [self._output.popleft() for _ in range(n)]
        is_final = self._closed and not self._output
        text_length = n - int(is_final)  # EOD is always the last queued ID.
        ids.extend([self.assets.pad_id] * (self.OUTPUT_SIZE - n))
        self.emitted_text_tokens += text_length
        return QwenTextChunk(tuple(ids), text_length, n, is_final)
