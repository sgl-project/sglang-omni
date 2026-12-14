# SPDX-License-Identifier: Apache-2.0
"""Chinese RoBERTa features for the text-to-semantic model, one vector per phone."""

from __future__ import annotations

from pathlib import Path

import torch
from tokenizers import Tokenizer
from transformers import BertModel

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.encoders.bert_graph import (
    BertGraph,
    FastBertEncoder,
    FastChineseBertTokenizer,
    bert_hidden_states,
    host_int64_tensor,
    supports_fast_bert,
)
from sglang_omni.models.gpt_sovits.frontend.g2pw import context_batches
from sglang_omni.models.gpt_sovits.frontend.text_frontend import TextSegment


class ChineseBertEncoder:
    """Output of encoder layer 22 of chinese-roberta-wwm-ext-large, repeated per character's phones."""

    def __init__(
        self, *, tokenizer: Tokenizer, model: BertModel, device: torch.device
    ) -> None:
        self.tokenizer = tokenizer
        self.fast_tokenizer: FastChineseBertTokenizer | None = (
            FastChineseBertTokenizer(tokenizer)
            if isinstance(tokenizer, Tokenizer)
            else None
        )
        self.model = model
        self.graphs: list[BertGraph] = []
        self.fast_encoder: FastBertEncoder | None = (
            FastBertEncoder(model) if supports_fast_bert(model) else None
        )
        self.device = device

    @classmethod
    def from_directory(
        cls, directory: Path, *, device: torch.device, dtype: torch.dtype
    ) -> ChineseBertEncoder:
        tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        model = BertModel.from_pretrained(
            directory, dtype=dtype, add_pooling_layer=False
        )
        return cls(tokenizer=tokenizer, model=model.to(device).eval(), device=device)

    @CUDNN_ATTENTION_OFF
    @torch.no_grad()
    def phone_features(self, segments: list[TextSegment]) -> torch.Tensor:
        """[hidden_size, total_phones] float32: BERT features for Chinese segments, zeros otherwise."""
        config = self.model.config
        chinese_indices = [
            index for index, segment in enumerate(segments) if segment.language == "zh"
        ]
        if not chinese_indices:
            return torch.zeros(
                config.hidden_size,
                sum(len(s.phone_ids) for s in segments),
                dtype=torch.float32,
                device=self.device,
            )
        elif self.fast_encoder is not None:
            return self.fast_phone_features(segments, chinese_indices)
        else:
            pass
        chinese_texts = [segments[index].normalized_text for index in chinese_indices]
        if isinstance(self.tokenizer, Tokenizer):
            tokens = [
                encoding.ids for encoding in self.tokenizer.encode_batch(chinese_texts)
            ]
        else:
            tokens = [self.tokenizer.encode(text).ids for text in chinese_texts]
        token_counts = [len(row) for row in tokens]
        max_width = max(token_counts)
        if max_width > config.max_position_embeddings:
            raise ValueError(
                f"Chinese text of {max_width} tokens exceeds the BERT limit of {config.max_position_embeddings}"
            )
        else:
            pass
        features: dict[int, torch.Tensor] = {}
        for batch in context_batches(token_counts, config.max_position_embeddings):
            rows = [tokens[index] for index in batch]
            lengths = [token_counts[index] for index in batch]
            width = max(lengths)
            if min(lengths) == width:
                mask = None
            else:
                mask = (torch.arange(width) < torch.tensor(lengths)[:, None]).to(
                    self.device, non_blocking=True
                )
                rows = [
                    row + [config.pad_token_id] * (width - len(row)) for row in rows
                ]
            hidden = bert_hidden_states(
                self.model,
                self.graphs,
                input_ids=torch.tensor(rows).to(self.device, non_blocking=True),
                attention_mask=mask,
            )
            for row, chinese_index in enumerate(batch):
                index = chinese_indices[chinese_index]
                segment = segments[index]
                word_to_phone_counts = segment.word_to_phone_counts
                assert word_to_phone_counts is not None
                assert len(word_to_phone_counts) == len(segment.normalized_text)
                assert lengths[row] >= len(word_to_phone_counts) + 2
                character_features = hidden[
                    row, 1 : 1 + len(word_to_phone_counts)
                ].float()
                features[index] = torch.repeat_interleave(
                    character_features,
                    torch.tensor(word_to_phone_counts).to(
                        self.device, non_blocking=True
                    ),
                    dim=0,
                    output_size=sum(word_to_phone_counts),
                ).T
        return torch.cat(
            [
                (
                    features[index]
                    if segment.language == "zh"
                    else torch.zeros(
                        config.hidden_size,
                        len(segment.phone_ids),
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                for index, segment in enumerate(segments)
            ],
            dim=1,
        )

    def fast_phone_features(
        self, segments: list[TextSegment], chinese_indices: list[int]
    ) -> torch.Tensor:
        """Deduplicate Chinese spans, run packed varlen BERT once, and gather per-phone vectors on GPU."""
        assert self.fast_encoder is not None
        config = self.model.config
        unique_texts = list(
            dict.fromkeys(segments[index].normalized_text for index in chinese_indices)
        )
        if self.fast_tokenizer is not None:
            unique_token_rows, _ = self.fast_tokenizer.encode_ids_batch(unique_texts)
        else:
            unique_token_rows = [
                self.tokenizer.encode(text).ids for text in unique_texts
            ]
        unique_lengths = [len(row) for row in unique_token_rows]
        max_width = max(unique_lengths)
        if max_width > config.max_position_embeddings:
            raise ValueError(
                f"Chinese text of {max_width} tokens exceeds the BERT limit of {config.max_position_embeddings}"
            )
        else:
            pass
        flat_hidden_states, row_offsets = self.fast_encoder.encode_packed(
            unique_token_rows
        )
        text_locations = {
            text: (row_offsets[index], unique_lengths[index])
            for index, text in enumerate(unique_texts)
        }
        has_non_chinese = len(chinese_indices) < len(segments)
        gather_positions: list[int] = []
        destination_positions: list[int] = []
        total_phone_count = 0
        for segment in segments:
            if segment.language == "zh":
                word_to_phone_counts = segment.word_to_phone_counts
                assert word_to_phone_counts is not None
                assert len(word_to_phone_counts) == len(segment.normalized_text)
                row_offset, token_length = text_locations[segment.normalized_text]
                assert token_length >= len(word_to_phone_counts) + 2
                segment_phone_count = 0
                for character_offset, repeat_count in enumerate(word_to_phone_counts):
                    token_position = row_offset + 1 + character_offset
                    segment_phone_count += repeat_count
                    if repeat_count == 2:
                        gather_positions.append(token_position)
                        gather_positions.append(token_position)
                    elif repeat_count == 1:
                        gather_positions.append(token_position)
                    else:
                        gather_positions.extend([token_position] * repeat_count)
                if has_non_chinese:
                    destination_positions.extend(
                        range(
                            total_phone_count, total_phone_count + segment_phone_count
                        )
                    )
                else:
                    pass
                total_phone_count += segment_phone_count
            else:
                total_phone_count += len(segment.phone_ids)
        gather_index_tensor = host_int64_tensor(gather_positions).to(
            self.device, non_blocking=True
        )
        gathered_features = flat_hidden_states.index_select(
            0, gather_index_tensor
        ).float()
        if not has_non_chinese:
            return gathered_features.T.contiguous()
        else:
            output = torch.zeros(
                (total_phone_count, config.hidden_size),
                dtype=torch.float32,
                device=self.device,
            )
            destination_index_tensor = host_int64_tensor(destination_positions).to(
                self.device, non_blocking=True
            )
            output.index_copy_(0, destination_index_tensor, gathered_features)
            return output.T.contiguous()
