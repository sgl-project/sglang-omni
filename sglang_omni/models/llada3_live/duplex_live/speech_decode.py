"""Sampling for spoken text in the streaming LLaDA-Live demo, scoped to one answer."""
import os

import torch


class SpeechDecoding:
    def __init__(self, engine):
        self.temperature = float(os.getenv("DUPLEX_SPEECH_TEMPERATURE", "0"))
        self.top_p = float(os.getenv("DUPLEX_SPEECH_TOP_P", "1"))
        self.top_k = int(os.getenv("DUPLEX_SPEECH_TOP_K", "-1"))
        self.penalty = float(os.getenv("DUPLEX_SPEECH_REPETITION_PENALTY", "1"))
        self.window = int(os.getenv("DUPLEX_SPEECH_HISTORY", "128"))
        if not (0 <= self.temperature <= 2 and 0 < self.top_p <= 1
                and (self.top_k == -1 or 1 <= self.top_k <= engine.assigned_vocab)
                and 1 <= self.penalty <= 2 and 1 <= self.window <= 1024):
            raise ValueError("Invalid DUPLEX_SPEECH decoding parameters")
        self.sampling = dict(temperature=self.temperature, top_p=self.top_p, top_k=self.top_k)
        self.stats = dict(**self.sampling, repetition_penalty=self.penalty,
                          history_tokens=self.window, scope="current answer, spoken text only")
        self.active = self.temperature > 0 or self.penalty > 1
        self.histories = {}
        self.states = {engine.ids["response"], engine.ids["backchannel"]}
        self.stop = {engine.ids["turn_eos"], engine.delegation_open, engine.delegation_close}
        self.special = set(engine.special) | set(engine.attributes) | set(engine.ids.values())
        self.special |= self.stop - {None}
        self.control = torch.zeros(engine.vocab, dtype=torch.bool)
        self.control[list(self.special)] = True
        self.control = self.control.to(engine.device)

    def finish(self, sid, state, body, turn, errors):
        if turn or state == "listen" or errors:
            self.histories.pop(sid, None)
        elif self.active and body and state in ("response", "backchannel"):
            self.histories[sid] = (self.histories.get(sid, []) + body)[-self.window:]

    def process(self, row, sid, generated, in_delegation):
        if not self.active:
            return
        # Select state and protocol boundaries from the original distribution.
        best = row.argmax().reshape(1)
        if (not generated or generated[0] not in self.states or in_delegation
                or any(t in self.stop for t in generated)):
            row.fill_(-torch.inf)
            row.index_fill_(0, best, 0.0)
            return
        prefix = [t for t in generated[1:] if t not in self.special]
        recent = (self.histories.get(sid, []) + prefix)[-self.window:]
        if recent and self.penalty != 1:
            ids = torch.tensor(sorted(set(recent)), dtype=torch.long).to(
                row.device, non_blocking=True
            )
            scores = row.index_select(0, ids)
            row.index_copy_(0, ids, torch.where(
                scores < 0, scores * self.penalty, scores / self.penalty
            ))
        # A control winner stays deterministic. Otherwise only speech can be sampled.
        control = self.control[:row.numel()]
        forced = control.index_select(0, best)
        winner = row.index_select(0, best)
        row.masked_fill_(control | forced, -torch.inf)
        row.index_copy_(0, best, winner)
