# SPDX-License-Identifier: Apache-2.0
"""Align completed Whisper hypotheses to the original audio using decoder attention."""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import groupby

import numpy as np
import torch
import torch.nn.functional as F
from transformers import WhisperTokenizer
from transformers.models.whisper.generation_whisper import _median_filter
from transformers.models.whisper.tokenization_whisper import (
    TO_LANGUAGE_CODE,
    _split_tokens_on_spaces,
    _split_tokens_on_unicode,
)

from sglang_omni.models.whisper_asr.request_builders import WordAlignmentUnavailable
from sglang_omni.models.whisper_asr.sglang_model import WhisperDecoder
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.types import BeamHypothesis, TranscriptWord

# note (zhumengzhiren): Catch only optional third-party imports. Errors in the alignment implementation must surface.
try:
    import numba
    from whisper.audio import HOP_LENGTH, SAMPLE_RATE, TOKENS_PER_SECOND
    from whisper.timing import WordTiming, dtw_cpu, merge_punctuations
except (ImportError, OSError) as error:
    raise WordAlignmentUnavailable(
        "Word timestamps require openai-whisper and its dependencies"
    ) from error


# note (zhumengzhiren): Each DTW cell depends on its neighbors. Avoid starting a parallel thread pool for array initialization.
if numba.config.DISABLE_JIT:
    align_frames = dtw_cpu
else:
    align_frames = numba.njit(nogil=True)(dtw_cpu.py_func)


@torch.inference_mode()
def alignment_matrices(
    decoder: WhisperDecoder,
    encoder_states: torch.Tensor,
    token_sequences: list[list[int]],
    alignment_heads: list[list[int]],
    frame_count: int,
    median_filter_width: int,
    start_of_transcript_position: int,
    normalization_rows: dict[int, torch.Tensor],
) -> list[torch.Tensor]:
    """Teacher-force the final paths together without reading or writing the serving KV pool."""
    device = encoder_states.device
    sequence_count = len(token_sequences)
    max_tokens = max(map(len, token_sequences))
    input_ids = torch.tensor(
        [sequence + [0] * (max_tokens - len(sequence)) for sequence in token_sequences],
        device=device,
    )
    positions = torch.arange(max_tokens, device=device)
    hidden_states = decoder.embed_input_ids(input_ids, positions).flatten(0, 1)
    matrices = [
        torch.zeros(
            (len(sequence) - start_of_transcript_position, frame_count),
            device=device,
            dtype=torch.float32,
        )
        for sequence in token_sequences
    ]
    last_layer = max(layer_index for layer_index, _ in alignment_heads)
    head_count = decoder.layers[0].self_attn.num_heads

    def split_heads(states: torch.Tensor, rows: int) -> torch.Tensor:
        return states.reshape(
            rows, -1, head_count, states.shape[-1] // head_count
        ).transpose(1, 2)

    for layer_index, layer in enumerate(decoder.layers):
        self_attention = layer.self_attn
        normalized = layer.self_attn_layer_norm(hidden_states)
        query, key, value = self_attention.qkv_proj(normalized).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(
            split_heads(query, sequence_count),
            split_heads(key, sequence_count),
            split_heads(value, sequence_count),
            is_causal=True,
        )
        hidden_states = hidden_states + self_attention.out_proj(
            attended.transpose(1, 2).reshape_as(hidden_states)
        )
        cross_attention = layer.encoder_attn
        projected = cross_attention.q_proj(layer.encoder_attn_layer_norm(hidden_states))
        query = split_heads(projected, sequence_count)
        key, value = cross_attention.kv_proj(encoder_states).chunk(2, dim=-1)
        key = split_heads(key, 1)
        # note (zhumengzhiren): Normalize before averaging heads. Padding on either axis changes word boundaries.
        for selected_layer, head_index in alignment_heads:
            if selected_layer != layer_index:
                continue
            else:
                # note (zhumengzhiren): Previous context conditions the decoder but must not contribute to alignment statistics.
                alignment_query = query[:, head_index, start_of_transcript_position:]
                # note (zhumengzhiren): An unscaled dot product can overflow half precision before the softmax.
                scores = (
                    alignment_query.float() @ key[0, head_index, :frame_count].float().T
                )
                for row, matrix in enumerate(matrices):
                    weights = (
                        scores[row, : matrix.shape[0]] * cross_attention.scaling
                    ).softmax(-1)
                    if row in normalization_rows:
                        samples = weights.index_select(0, normalization_rows[row])
                    else:
                        samples = weights
                    deviation, mean = torch.std_mean(samples, dim=0, unbiased=False)
                    normalized = (weights - mean) / deviation.clamp_min(
                        torch.finfo(weights.dtype).tiny
                    )
                    matrix.add_(
                        _median_filter(normalized.unsqueeze(0), median_filter_width)[0]
                    )
        if layer_index == last_layer:
            break
        else:
            # note (zhumengzhiren): One audio clip supplies K/V for every query across all beams.
            attended = F.scaled_dot_product_attention(
                split_heads(projected, 1), key, split_heads(value, 1)
            )
            hidden_states = hidden_states + cross_attention.out_proj(
                attended.transpose(1, 2).reshape_as(hidden_states)
            )
            normalized = layer.final_layer_norm(hidden_states)
            hidden_states = hidden_states + layer.fc2(
                layer.activation_fn(layer.fc1(normalized))
            )

    return [matrix.div_(len(alignment_heads)) for matrix in matrices]


@dataclass(kw_only=True)
class BeamWordAlignment:
    """Only the host paths and response survive the decode step."""

    result: StagePayload
    engine_start_s: float
    text_sequences: list[list[int]]
    paths: tuple[torch.Tensor, ...]
    copied: torch.cuda.Event | None
    tokenizer: WhisperTokenizer
    language: str

    def wait_for_copy(self) -> None:
        if self.copied is not None:
            self.copied.synchronize()
        else:
            pass

    def finish(self) -> StagePayload:
        """Align the host paths after the result worker has waited for their copy."""
        response = self.result.data
        assert isinstance(response, dict)
        hypotheses = response["n_best"]
        tokenizer = self.tokenizer
        language = self.language
        language_code = TO_LANGUAGE_CODE.get(language, language)
        if language_code in {"zh", "ja", "th", "lo", "my", "yue"}:
            split_tokens = _split_tokens_on_unicode
        else:
            split_tokens = _split_tokens_on_spaces
        for hypothesis, tokens, costs in zip(
            hypotheses, self.text_sequences, self.paths, strict=True
        ):
            if not tokens:
                hypothesis["words"] = []
                continue
            else:
                pass
            token_indices, frame_indices = align_frames(costs.numpy())
            boundary_frames = frame_indices[
                np.searchsorted(token_indices, np.arange(len(tokens) + 1))
            ]
            # note (zhumengzhiren): Merging a standalone space before timing would give the next word the space's start frame.
            words, word_tokens, groups = split_tokens(tokenizer, tokens)
            timings = []
            for word, pieces, group in zip(words, word_tokens, groups, strict=True):
                # note (zhumengzhiren): The space splitter can group a standalone newline with the following English word.
                offset = 0
                if word[:1].isspace() and word.strip():
                    while (
                        offset + 1 < len(pieces)
                        and tokenizer.decode(
                            pieces[: offset + 1], decode_with_timestamps=True
                        ).isspace()
                    ):
                        offset += 1
                else:
                    pass
                timings.append(
                    WordTiming(
                        word=word,
                        tokens=pieces,
                        start=int(boundary_frames[group[offset]]) / TOKENS_PER_SECOND,
                        end=int(boundary_frames[group[-1] + 1]) / TOKENS_PER_SECOND,
                        probability=0.0,
                    )
                )
            # note (zhumengzhiren): Merging punctuation into a standalone newline would give it the newline's start frame.
            for is_separator, group in groupby(
                timings, key=lambda timing: not timing.word.strip()
            ):
                if is_separator:
                    continue
                else:
                    merge_punctuations(
                        list(group), "\"'“¿([{-", "\"'.。,，!！?？:：”)]}、"
                    )
            # note (zhumengzhiren): Preserve separators inside the transcript without giving whitespace its own timestamp.
            aligned_words: list[TranscriptWord] = []
            separator = ""
            for timing in timings:
                if not timing.word.strip():
                    separator += timing.word
                else:
                    aligned_words.append(
                        TranscriptWord(
                            word=separator + timing.word,
                            start=timing.start,
                            end=timing.end,
                        )
                    )
                    separator = ""
            hypothesis["words"] = aligned_words
        if self.engine_start_s:
            elapsed = time.perf_counter() - self.engine_start_s
            response["asr_latency_s"] = elapsed
            response["usage"]["engine_time_s"] = elapsed
        else:
            pass
        return self.result


def prepare_beam_alignment(
    *,
    result: StagePayload,
    engine_start_s: float,
    decoder: WhisperDecoder,
    encoder_states: torch.Tensor,
    tokenizer: WhisperTokenizer,
    prompt_token_ids: list[int],
    start_of_transcript_position: int,
    hypotheses: list[BeamHypothesis],
    language: str,
    audio_duration_s: float,
    alignment_heads: list[list[int]],
    median_filter_width: int,
) -> BeamWordAlignment:
    """Replay generated tokens and stage only the rows that delimit visible words."""
    end_token_id = tokenizer.eos_token_id
    max_tokens = decoder.embed_positions.num_embeddings
    token_sequences: list[list[int]] = []
    text_sequences: list[list[int]] = []
    prediction_rows: list[list[int]] = []
    normalization_rows: dict[int, torch.Tensor] = {}
    first_row = len(prompt_token_ids) - start_of_transcript_position - 1
    for beam_index, hypothesis in enumerate(hypotheses):
        generated = hypothesis.token_ids
        visible = [i for i, token in enumerate(generated) if token < end_token_id]
        text_sequences.append([generated[i] for i in visible])
        # note (zhumengzhiren): The stop row participates in normalization and must not attend to trailing controls.
        replay_tokens = generated[: visible[-1] + 1] if visible else []
        sequence = (prompt_token_ids + replay_tokens + [end_token_id])[:max_tokens]
        token_sequences.append(sequence)
        # note (zhumengzhiren): Control tokens affect later attention but must not receive word boundaries.
        rows = [first_row + i for i in visible]
        rows.append(rows[-1] + 1 if rows else first_row)
        prediction_rows.append(rows)

        # note (zhumengzhiren): A control can predict the next word. Only unused control rows should drop out of the statistics.
        unused_controls = {
            row
            for row, token in enumerate(replay_tokens, start=first_row + 1)
            if token > end_token_id
        }
        unused_controls.difference_update(rows)
        if unused_controls:
            row_count = len(sequence) - start_of_transcript_position
            normalization_rows[beam_index] = torch.tensor(
                [row for row in range(row_count) if row not in unused_controls],
                device=encoder_states.device,
            )
        else:
            pass

    copied = None
    if any(text_sequences):
        frame_count = min(
            encoder_states.shape[0],
            max(1, round(audio_duration_s * SAMPLE_RATE) // (2 * HOP_LENGTH)),
        )
        matrices = alignment_matrices(
            decoder,
            encoder_states,
            token_sequences,
            alignment_heads,
            frame_count,
            median_filter_width,
            start_of_transcript_position=start_of_transcript_position,
            normalization_rows=normalization_rows,
        )
        selected = []
        for matrix, rows in zip(matrices, prediction_rows, strict=True):
            if rows[-1] - rows[0] + 1 == len(rows):
                selected.append(matrix[rows[0] : rows[-1] + 1])
            else:
                selected.append(matrix[rows])
        costs = torch.cat(selected).neg_()
        if costs.is_cuda:
            host_costs = torch.empty_like(costs, device="cpu", pin_memory=True)
            host_costs.copy_(costs, non_blocking=True)
            copied = torch.cuda.current_stream(costs.device).record_event()
        else:
            host_costs = costs.cpu()
        paths = host_costs.split([len(rows) for rows in prediction_rows])
    else:
        paths = tuple(torch.empty(0) for _ in hypotheses)

    return BeamWordAlignment(
        result=result,
        engine_start_s=engine_start_s,
        tokenizer=tokenizer,
        language=language,
        text_sequences=text_sequences,
        paths=paths,
        copied=copied,
    )
