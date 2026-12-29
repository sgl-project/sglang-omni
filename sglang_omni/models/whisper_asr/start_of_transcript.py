# SPDX-License-Identifier: Apache-2.0
"""The decoder's distribution at <|startoftranscript|>, where Whisper's no-speech and language probabilities are read."""

from __future__ import annotations

import collections
import threading
from dataclasses import dataclass

import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Least recently used goes first; far above the requests in flight and the audios whose encoder slots the KV pool can hold; an entry is a few hundred bytes.
SCORE_CAPACITY = 16384

# The audio fingerprint and the decoder tokens through <|startoftranscript|>, the only inputs the scores depend on.
PromptKey = tuple[str, tuple[int, ...]]


@dataclass(frozen=True, kw_only=True)
class StartOfTranscriptPrompt:
    """Where a request's <|startoftranscript|> sits among its decoder tokens, and the key its scores are kept under."""

    prompt_key: PromptKey
    decoder_position: int


@dataclass(frozen=True, kw_only=True)
class ExtendRows:
    """The requests whose <|startoftranscript|> an extend computes: their batch rows, hidden-state rows and keys."""

    batch_rows: list[int]
    hidden_rows: list[int]
    prompt_keys: list[PromptKey]


@dataclass(frozen=True, kw_only=True)
class RecordedScores:
    """One forward's scores in host memory; copied is None when they never left the host."""

    host_scores: torch.Tensor
    copied: torch.Event | None


class WhisperStartOfTranscript:
    """Scores each request's <|startoftranscript|> row during prefill and keeps the scores for its result.

    A score row is the no-speech token's log-probability over the vocabulary, then the log-probabilities over the language tokens alone, both from the raw logits.
    """

    def __init__(
        self,
        *,
        no_speech_token_id: int,
        language_token_ids: list[int],
        device: torch.device,
    ) -> None:
        self.no_speech_token_id = int(no_speech_token_id)
        sorted_language_token_ids = sorted(
            int(token_id) for token_id in language_token_ids
        )
        self.language_columns = {
            token_id: column
            for column, token_id in enumerate(sorted_language_token_ids)
        }
        self.language_token_index = torch.tensor(
            sorted_language_token_ids, dtype=torch.int64, device=device
        )
        self.lock = threading.Lock()
        self.prompts_by_request_id: collections.OrderedDict[
            str, StartOfTranscriptPrompt
        ] = collections.OrderedDict()
        self.scores_by_prompt_key: collections.OrderedDict[
            PromptKey, tuple[RecordedScores, int]
        ] = collections.OrderedDict()

    def score(
        self, hidden_states: torch.Tensor, lm_head_weight: torch.Tensor
    ) -> torch.Tensor:
        """[rows, 1 + languages] log-probabilities for the final hidden states at <|startoftranscript|>."""
        logits = torch.matmul(hidden_states, lm_head_weight.T).float()
        no_speech = logits[:, self.no_speech_token_id] - torch.logsumexp(logits, dim=-1)
        languages = torch.log_softmax(
            logits.index_select(1, self.language_token_index), dim=-1
        )
        return torch.cat([no_speech.unsqueeze(1), languages], dim=1)

    def expect(self, request_id: str, prompt: StartOfTranscriptPrompt) -> None:
        """Note where a built request's <|startoftranscript|> sits, so its prefill finds the row."""
        with self.lock:
            self.prompts_by_request_id[request_id] = prompt
            self.prompts_by_request_id.move_to_end(request_id)
            while len(self.prompts_by_request_id) > SCORE_CAPACITY:
                self.prompts_by_request_id.popitem(last=False)
            # note (zhumengzhiren): a prefix cache hit computes no scores, so each reuse of a prompt has to keep the ones it will read.
            if prompt.prompt_key in self.scores_by_prompt_key:
                self.scores_by_prompt_key.move_to_end(prompt.prompt_key)
            else:
                pass

    def extend_rows(self, forward_batch: ForwardBatch) -> ExtendRows:
        """The requests whose <|startoftranscript|> this extend computes rather than reads from the prefix cache."""
        rows = ExtendRows(batch_rows=[], hidden_rows=[], prompt_keys=[])
        # note (zhumengzhiren): capture and warm-up batches carry no request ids.
        if forward_batch.rids is None:
            return rows
        else:
            pass
        hidden_row_start = 0
        with self.lock:
            for batch_row, (request_id, prefix_length, extend_length) in enumerate(
                zip(
                    forward_batch.rids,
                    forward_batch.extend_prefix_lens_cpu,
                    forward_batch.extend_seq_lens_cpu,
                )
            ):
                prompt = self.prompts_by_request_id.get(request_id)
                # note (zhumengzhiren): the lengths count decoder tokens; sglang drops the encoder placeholders first.
                if (
                    prompt is not None
                    and prefix_length
                    <= prompt.decoder_position
                    < prefix_length + extend_length
                ):
                    rows.batch_rows.append(batch_row)
                    rows.hidden_rows.append(
                        hidden_row_start + prompt.decoder_position - prefix_length
                    )
                    rows.prompt_keys.append(prompt.prompt_key)
                else:
                    pass
                hidden_row_start += int(extend_length)
        return rows

    def record(self, prompt_keys: list[PromptKey], scores: torch.Tensor) -> None:
        """Keep row i of scores under prompt_keys[i], copied to host behind the forward that computed it."""
        if scores.device.type == "cpu":
            recorded = RecordedScores(host_scores=scores.clone(), copied=None)
        else:
            host_scores = torch.empty(
                scores.shape, dtype=scores.dtype, device="cpu", pin_memory=True
            )
            host_scores.copy_(scores, non_blocking=True)
            copied = torch.Event(device=scores.device)
            copied.record()
            recorded = RecordedScores(host_scores=host_scores, copied=copied)
        with self.lock:
            for row, prompt_key in enumerate(prompt_keys):
                self.scores_by_prompt_key[prompt_key] = (recorded, row)
                self.scores_by_prompt_key.move_to_end(prompt_key)
            while len(self.scores_by_prompt_key) > SCORE_CAPACITY:
                self.scores_by_prompt_key.popitem(last=False)

    def read(self, prompt_key: PromptKey) -> list[float] | None:
        """The scores kept under prompt_key, or None when no prefill has computed them."""
        with self.lock:
            entry = self.scores_by_prompt_key.get(prompt_key)
        if entry is None:
            return None
        elif entry[0].copied is not None:
            # A request reads its scores when it finishes, long after its prefill, so this rarely waits.
            entry[0].copied.synchronize()
        else:
            pass
        recorded, row = entry
        return recorded.host_scores[row].tolist()


__all__ = [
    "PromptKey",
    "StartOfTranscriptPrompt",
    "WhisperStartOfTranscript",
]
