# SPDX-License-Identifier: Apache-2.0
"""Align completed Whisper hypotheses to the original audio using decoder attention."""

from __future__ import annotations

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
from whisper.audio import HOP_LENGTH, SAMPLE_RATE, TOKENS_PER_SECOND
from whisper.timing import WordTiming, dtw_cpu, merge_punctuations

from sglang_omni.models.whisper_asr.sglang_model import WhisperDecoder
from sglang_omni.scheduling.types import BeamHypothesis, TranscriptWord


@torch.inference_mode()
def alignment_matrices(
    decoder: WhisperDecoder,
    encoder_states: torch.Tensor,
    token_sequences: list[list[int]],
    alignment_heads: list[list[int]],
    frame_count: int,
    median_filter_width: int,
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
        torch.zeros((len(sequence), frame_count), device=device, dtype=torch.float32)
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
                scores = query[:, head_index] @ key[0, head_index, :frame_count].T
                for row, matrix in enumerate(matrices):
                    weights = (
                        scores[row, : matrix.shape[0]].float() * cross_attention.scaling
                    ).softmax(-1)
                    deviation, mean = torch.std_mean(weights, dim=0, unbiased=False)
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


def align_beam_words(
    *,
    decoder: WhisperDecoder,
    encoder_states: torch.Tensor,
    tokenizer: WhisperTokenizer,
    prompt_token_ids: list[int],
    hypotheses: list[BeamHypothesis],
    language: str,
    audio_duration_s: float,
    alignment_heads: list[list[int]],
    median_filter_width: int,
) -> list[list[TranscriptWord]]:
    """Map the DTW boundaries of each hypothesis to its own tokenizer word groups."""
    end_token_id = tokenizer.eos_token_id
    text_sequences = [
        [token for token in hypothesis.token_ids if token < end_token_id]
        for hypothesis in hypotheses
    ]
    if not any(text_sequences):
        return [[] for _ in hypotheses]
    else:
        pass
    max_tokens = decoder.embed_positions.num_embeddings
    # note (zhumengzhiren): The last text token supplies the end boundary even at the decoder position limit.
    token_sequences = [
        (prompt_token_ids + tokens + [end_token_id])[:max_tokens]
        for tokens in text_sequences
    ]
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
    )
    # note (zhumengzhiren): The final prompt row predicts the first word. Copy all paths to the host together for DTW.
    first_row = len(prompt_token_ids) - 1
    lengths = [len(tokens) + 1 for tokens in text_sequences]
    paths = (
        torch.cat(
            [
                matrix[first_row : first_row + length]
                for matrix, length in zip(matrices, lengths, strict=True)
            ]
        )
        .neg_()
        .cpu()
        .split(lengths)
    )
    language_code = TO_LANGUAGE_CODE.get(language, language)
    if language_code in {"zh", "ja", "th", "lo", "my", "yue"}:
        split_tokens = _split_tokens_on_unicode
    else:
        split_tokens = _split_tokens_on_spaces
    words_by_hypothesis: list[list[TranscriptWord]] = []
    for tokens, costs in zip(text_sequences, paths, strict=True):
        if not tokens:
            words_by_hypothesis.append([])
            continue
        else:
            pass
        token_indices, frame_indices = dtw_cpu(costs.numpy())
        boundary_frames = frame_indices[
            np.searchsorted(token_indices, np.arange(len(tokens) + 1))
        ]
        # note (zhumengzhiren): Merging a standalone space before timing would give the next word the space's start frame.
        words, word_tokens, groups = split_tokens(tokenizer, tokens)
        timings = [
            WordTiming(
                word=word,
                tokens=pieces,
                start=int(boundary_frames[group[0]]) / TOKENS_PER_SECOND,
                end=int(boundary_frames[group[-1] + 1]) / TOKENS_PER_SECOND,
                probability=0.0,
            )
            for word, pieces, group in zip(words, word_tokens, groups, strict=True)
        ]
        merge_punctuations(timings, "\"'“¿([{-", "\"'.。,，!！?？:：”)]}、")
        # note (zhumengzhiren): Preserve separators inside the transcript without giving whitespace its own timestamp.
        aligned_words: list[TranscriptWord] = []
        separator = ""
        for timing in timings:
            if not timing.word.strip():
                separator += timing.word
            else:
                aligned_words.append(
                    TranscriptWord(
                        word=separator + timing.word, start=timing.start, end=timing.end
                    )
                )
                separator = ""
        words_by_hypothesis.append(aligned_words)
    return words_by_hypothesis
