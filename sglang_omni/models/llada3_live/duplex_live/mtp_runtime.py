"""Online token ingress for the streaming MTP controller.

Reuse the delivery's sampling, external RoPE, acoustic loop and KV reindex.
Only replace its full-text iterator with a blocking, cancellable token iterator.
The source anchors deliberately fail closed if the delivery changes.
"""

import codecs
import importlib.util
import inspect
import queue
import sys
import textwrap
import time
from pathlib import Path

from .qwen_token_stream import QwenTokenStream


class SpeechCancelled(Exception):
    pass


def load_reference(path):
    spec = importlib.util.spec_from_file_location("duplex_mtp_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    source = textwrap.dedent(
        inspect.getsource(module.LLaDA3LiveTalker.synthesize_stream)
    )

    def replace(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise RuntimeError(f"MTP delivery changed: missing unique anchor {old!r}")
        source = source.replace(old, new)

    replace("text: str,", "chunks,")
    replace(
        "lang = resolve_language(language, text)",
        'lang = resolve_language(language, "")',
    )
    # Offline TN and sentence segmentation require a complete string. Online
    # ingress uses the delivery's zero-hold TN on each incoming packet instead.
    start = source.index("    t0 = time.perf_counter()")
    end = source.index("    rt = self.rt", start)
    source = (
        source[:start]
        + "    t0 = time.perf_counter()\n"
        + "    tn_applied = False\n"
        + "    max_frames = cfg.max_frames_override or lang.max_frames\n"
        + source[end:]
    )
    replace("total_chunks = len(seg_texts)", "total_chunks = 0")
    start = source.index("    for k, stext in enumerate(seg_texts):")
    end = source.index("        seen_mask =", start)
    source = (
        source[:start]
        + """    for k, chunk in enumerate(chunks):
        total_chunks += 1
        is_last = False
        text_done = False
        toks = iter(chunk.values(rt))
"""
        + source[end:]
    )
    start = source.index("        budget_basis =")
    end = source.index("        consec_silence =", start)
    source = (
        source[:start]
        + "        chunk_max_frames = max_frames - global_frame\n"
        + source[end:]
    )
    start = source.index("            if cf < n_tok:")
    end = source.index("            max_pos =", start)
    source = (
        source[:start]
        + """            chunk.check_cancelled()
            if not text_done:
                try:
                    text_add = next(toks)
                except StopIteration:
                    text_done = True
                    is_last = chunk.is_last
                    text_add = eos if is_last else self.seg_text_eos_emb
                    basis = count_spoken_units(chunk.text, lang.canonical_lang) if lang.canonical_lang == "english" else len(chunk.text)
                    chunk_max_frames = min(max_frames - global_frame + cf,
                        max(lang.chunk_max_frames_min, int(basis * lang.chunk_max_frames_mult)))
            else:
                text_add = pad
            if cf >= chunk_max_frames:
                raise RuntimeError(f"MTP chunk frame budget exhausted: chunk={k}, frame={cf}, chars={len(chunk.text)}, global_frames={global_frame}, evictions={evictions}")

"""
        + source[end:]
    )
    namespace = dict(vars(module))
    exec(compile(source, str(Path(path)) + ":online", "exec"), namespace)
    module.LLaDA3LiveTalker.synthesize_units = namespace["synthesize_stream"]
    return module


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

    def read(self):
        while True:
            self.check_cancelled()
            if self.input_closed:
                return None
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
                continue
            if self.normalizer is None:
                return packet
            if packet is None:
                if self.utf8_pending:
                    # Never silently discard malformed trailing input.
                    b"".join(self.byte_table[i] for i in self.utf8_pending).decode()
                self.normalizer.flush()
                self.input_closed = True
                return self.token_stream.flush() or None
            started = time.perf_counter()
            ids = self.utf8_pending + packet
            decoder = codecs.getincrementaldecoder("utf-8")()
            complete, decoded, text = 0, "", ""
            for index, token in enumerate(ids):
                decoded += decoder.decode(self.byte_table[token])
                if not decoder.getstate()[0]:
                    complete = index + 1
                    text = decoded
            self.utf8_pending = ids[complete:]
            if not complete:
                continue
            # feed() does not hold digits or wait for the next packet. final is
            # deliberately False: EOF has not arrived and lookahead would stall.
            normalized, pending, _ = self.normalizer.feed(text)
            if pending:
                raise RuntimeError("MTP zero-hold TN unexpectedly buffered text")
            if normalized != text:
                self.normalized_packets += 1
            self.tn_ms += (time.perf_counter() - started) * 1000
            ids = self.token_stream.feed(normalized)
            if ids:
                return ids

    def __iter__(self):
        while not self.ended:
            packet = self.pending
            self.pending = None
            if packet is None:
                packet = self.read()
            if packet is None:
                self.ended = True
                return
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
            if count < 4 <= count + len(ids):
                ids.insert(4 - count, 151671)
            count += len(ids)
            if count > rt.manifest["max_text_tokens"]:
                raise ValueError("MTP text segment exceeds max_text_tokens")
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
            if boundary:
                self.owner.pending = packet
                return
