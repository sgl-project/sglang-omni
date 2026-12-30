"""Online token ingress for the streaming MTP controller.

`LLaDA3LiveTalker.synthesize_units` keeps the delivery's sampling, external
RoPE, acoustic loop and KV reindex. This module supplies its blocking,
cancellable token iterator in place of the full-text iterator.
"""

import codecs
import queue
import time

from sglang_omni.models.llada3_live.duplex_live.qwen_token_stream import QwenTokenStream


class SpeechCancelled(Exception):
    pass


class OnlineInput:
    """Stream normalized Qwen BPE; insert PAD once per acoustic text segment.

    The delivery's zero-hold TN consumes UTF-8 packets immediately. Incremental
    Qwen BPE retains one uncommitted tail token for cross-packet merges, starts
    the first token immediately and bounds idle tail waiting. Acoustic state
    and KV reindex remain the delivery implementation.
    """

    def __init__(
        self,
        byte_table,
        cancelled,
        language,
        reference,
        tokenizer=None,
        token_hold_ms=500,
    ):
        self.packets = queue.Queue(maxsize=512)
        self.byte_table = byte_table
        self.cancelled = cancelled
        self.language = language
        self.reference = reference
        self.pending = None
        self.ended = False
        self.tokenizer = tokenizer
        self.normalizer = (
            reference.StreamingTextNormalizer(language=language)
            if tokenizer is not None
            else None
        )
        self.token_stream = (
            QwenTokenStream(tokenizer, byte_table, token_hold_ms)
            if tokenizer is not None
            else None
        )
        self.input_closed = False
        self.utf8_pending = []
        self.normalized_packets = 0
        self.tn_ms = 0.0

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise SpeechCancelled()
        else:
            pass

    def read(self):
        while True:
            self.check_cancelled()
            if self.input_closed:
                return None
            else:
                pass
            remaining = self.token_stream.remaining() if self.token_stream else None
            try:
                packet = self.packets.get(
                    timeout=min(0.05, remaining) if remaining is not None else 0.05
                )
            except queue.Empty:
                if remaining is not None and self.token_stream.remaining() == 0:
                    ids = self.token_stream.flush(deadline=True)
                    if ids:
                        return ids
                    else:
                        pass
                else:
                    pass
                continue
            if self.normalizer is None:
                return packet
            else:
                pass
            if packet is None:
                if self.utf8_pending:
                    # Never silently discard malformed trailing input.
                    b"".join(self.byte_table[i] for i in self.utf8_pending).decode()
                else:
                    pass
                self.normalizer.flush()
                self.input_closed = True
                return self.token_stream.flush() or None
            else:
                pass
            started = time.perf_counter()
            ids = self.utf8_pending + packet
            decoder = codecs.getincrementaldecoder("utf-8")()
            complete, decoded, text = 0, "", ""
            for index, token in enumerate(ids):
                decoded += decoder.decode(self.byte_table[token])
                if not decoder.getstate()[0]:
                    complete = index + 1
                    text = decoded
                else:
                    pass
            self.utf8_pending = ids[complete:]
            if not complete:
                continue
            else:
                pass
            # feed() does not hold digits or wait for the next packet. final is
            # deliberately False: EOF has not arrived and lookahead would stall.
            normalized, pending, _ = self.normalizer.feed(text)
            if pending:
                raise RuntimeError("MTP zero-hold TN unexpectedly buffered text")
            else:
                pass
            if normalized != text:
                self.normalized_packets += 1
            else:
                pass
            self.tn_ms += (time.perf_counter() - started) * 1000
            ids = self.token_stream.feed(normalized)
            if ids:
                return ids
            else:
                pass

    def __iter__(self):
        while not self.ended:
            packet = self.pending
            self.pending = None
            if packet is None:
                packet = self.read()
            else:
                pass
            if packet is None:
                self.ended = True
                return
            else:
                pass
            yield OnlineChunk(self, packet)


class OnlineChunk:
    def __init__(self, owner, first):
        self.owner = owner
        self.first = first
        self.text = ""
        self.is_last = False

    def check_cancelled(self):
        self.owner.check_cancelled()

    def values(self, rt):
        import torch

        decoder = codecs.getincrementaldecoder("utf-8")()
        count = 0
        packet = self.first
        while True:
            self.check_cancelled()
            ids = []
            remainder = []
            boundary = False
            english = self.owner.language == "english"
            target, maximum = (320, 480) if english else (100, 292)
            for index, token in enumerate(packet):
                self.text += decoder.decode(self.owner.byte_table[token])
                ids.append(token)
                n = len(self.text)
                units = (
                    self.owner.reference.count_spoken_units(self.text, "english")
                    if english
                    else 0
                )
                safe = not decoder.getstate()[0] and (
                    not english
                    or n >= maximum + 80
                    or self.text.endswith((" ", "\n", ".", "!", "?", ";", ","))
                )
                boundary = safe and (
                    n >= maximum
                    or (english and units >= 75)
                    or (n >= target and self.text.endswith(tuple("。！？；.!?;\n")))
                    # Dense lists take more frames than prose. Aim to keep
                    # a whole item group in the recent acoustic KV window.
                    or (
                        not english
                        and n >= 48
                        and self.text.endswith(("、", "，", ","))
                        and sum(self.text.count(c) for c in "、，,") >= 10
                    )
                    or (
                        not english
                        and n >= target + 96
                        and self.text.endswith(tuple("，,、：: "))
                    )
                )
                if boundary:
                    remainder = packet[index + 1 :]
                    break
                else:
                    pass
            if count < 4 <= count + len(ids):
                ids.insert(4 - count, 151671)
            else:
                pass
            count += len(ids)
            if count > rt.manifest["max_text_tokens"]:
                raise ValueError("MTP text segment exceeds max_text_tokens")
            else:
                pass
            values = (
                rt.stages["text_embedding"]
                .run(
                    {
                        "text_ids": torch.tensor(
                            [ids], device=rt.device, dtype=torch.long
                        )
                    }
                )["text_values"]
                .clone()
            )
            for i in range(len(ids)):
                self.check_cancelled()
                yield values[:, i : i + 1]
            packet = remainder or self.owner.read()
            if packet is None:
                self.text += decoder.decode(b"", final=True)
                self.is_last = self.owner.ended = True
                return
            else:
                pass
            if boundary:
                self.owner.pending = packet
                return
            else:
                pass
