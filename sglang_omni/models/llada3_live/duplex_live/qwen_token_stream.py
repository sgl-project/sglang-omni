"""Incremental Qwen BPE with a small, cancellable uncommitted tail.

Re-encode the open pre-token so a future packet can merge its final token.
The first complete token starts speech immediately. An idle deadline bounds
the remaining wait; committed audio is never retracted to repair tokenization.
"""

import time


class QwenTokenStream:
    def __init__(self, tokenizer, byte_table, max_wait_ms=500):
        self.tokenizer, self.byte_table = tokenizer, byte_table
        backend = getattr(tokenizer, "backend_tokenizer", tokenizer)
        self.pre_tokenizer = getattr(backend, "pre_tokenizer", None)
        self.max_wait_s = max_wait_ms / 1000
        self.text = ""
        self.sent = []
        self.sent_bytes = 0
        self.ids = []
        self.started = False
        self.pending_since = None
        self.conflicts = self.deadline_flushes = self.context_resets = 0
        self.input_packets = self.output_tokens = self.max_pending_tokens = 0
        self.cpu_ms = 0.0

    def remaining(self, now=None):
        if self.pending_since is None:
            return None
        else:
            pass
        now = time.monotonic() if now is None else now
        return max(0.0, self.max_wait_s - (now - self.pending_since))

    def _encode(self):
        encoded = self.tokenizer.encode(self.text, add_special_tokens=False)
        self.ids = list(encoded.ids if hasattr(encoded, "ids") else encoded)
        raw = b"".join(self.byte_table[i] for i in self.ids)
        if raw != self.text.encode():
            raise ValueError("Qwen tokenizer changed speech text bytes")
        else:
            pass
        if self.ids[: len(self.sent)] != self.sent:
            # A deadline/first-token commit can precede a later BPE merge. Keep
            # the already submitted prefix and tokenize only its remaining text.
            self.conflicts += 1
            self.text = raw[self.sent_bytes :].decode()
            self.sent, self.sent_bytes = [], 0
            encoded = self.tokenizer.encode(self.text, add_special_tokens=False)
            self.ids = list(encoded.ids if hasattr(encoded, "ids") else encoded)
        else:
            pass

    def _trim(self):
        if self.pre_tokenizer and self.sent_bytes:
            pieces = self.pre_tokenizer.pre_tokenize_str(self.text)
            consumed = len(self.text.encode()[: self.sent_bytes].decode())
            end = max(
                (span[1] for _, span in pieces[:-1] if span[1] <= consumed), default=0
            )
            trim_bytes = len(self.text[:end].encode())
            n, size = 0, 0
            while n < len(self.sent) and size < trim_bytes:
                size += len(self.byte_table[self.sent[n]])
                n += 1
            if size == trim_bytes and n:
                self.text = self.text[end:]
                self.sent = self.sent[n:]
                self.ids = self.ids[n:]
                self.sent_bytes -= size
            else:
                pass
        else:
            pass
        if len(self.text) > 2048 and self.sent_bytes:
            # A very long uninterrupted pre-token must not grow indefinitely.
            self.text = self.text.encode()[self.sent_bytes :].decode()
            self.sent, self.sent_bytes = [], 0
            self.context_resets += 1
            self._encode()
        else:
            pass

    def _take(self, flush, now):
        start = len(self.sent)
        end = len(self.ids) if flush else max(start, len(self.ids) - 1)
        raw = b"".join(self.byte_table[i] for i in self.ids)
        offsets, size = [0], 0
        for token in self.ids:
            size += len(self.byte_table[token])
            offsets.append(size)
        while end > start:
            try:
                raw[: offsets[end]].decode()
                break
            except UnicodeDecodeError:
                end -= 1
        if not self.started and end == start:
            # Do not wait for the next 400 ms frontend chunk to start speaking.
            for end in range(start + 1, len(self.ids) + 1):
                try:
                    raw[: offsets[end]].decode()
                    break
                except UnicodeDecodeError:
                    continue
        else:
            pass
        out = self.ids[start:end]
        self.sent, self.sent_bytes = self.ids[:end], offsets[end]
        if out:
            self.started = True
            self.output_tokens += len(out)
            self.pending_since = now if end < len(self.ids) else None
        elif end < len(self.ids) and self.pending_since is None:
            self.pending_since = now
        else:
            pass
        if end == len(self.ids):
            self.pending_since = None
        else:
            pass
        self.max_pending_tokens = max(self.max_pending_tokens, len(self.ids) - end)
        self._trim()
        return out

    def feed(self, text, now=None):
        now = time.monotonic() if now is None else now
        began = time.perf_counter()
        self.input_packets += 1
        self.text += text
        self._encode()
        out = self._take(False, now)
        self.cpu_ms += (time.perf_counter() - began) * 1000
        return out

    def flush(self, now=None, deadline=False):
        now = time.monotonic() if now is None else now
        began = time.perf_counter()
        self.deadline_flushes += bool(deadline and self.pending_since is not None)
        out = self._take(True, now)
        self.cpu_ms += (time.perf_counter() - began) * 1000
        return out

    def metrics(self):
        return dict(
            conflicts=self.conflicts,
            deadline_flushes=self.deadline_flushes,
            context_resets=self.context_resets,
            max_pending_tokens=self.max_pending_tokens,
            input_packets=self.input_packets,
            output_tokens=self.output_tokens,
            cpu_ms=round(self.cpu_ms, 3),
            max_idle_hold_ms=self.max_wait_s * 1000,
        )
