# SPDX-License-Identifier: Apache-2.0
"""G2PW polyphone classifier: a BERT encoder with character-conditioned label weights."""

from __future__ import annotations

import torch
from torch import nn
from transformers import BertConfig, BertModel, BertPreTrainedModel

from sglang_omni.models.gpt_sovits.encoders.bert_graph import (
    BertGraph,
    FastBertEncoder,
    bert_hidden_states,
    supports_fast_bert,
)


class G2PWModel(BertPreTrainedModel):
    """Predicts one pronunciation label per queried character of a tokenized text.

    config is a BertConfig that also holds num_pronunciation_labels, num_characters and num_part_of_speech_tags.
    """

    def __init__(self, config: BertConfig) -> None:
        super().__init__(config)
        self.num_part_of_speech_tags: int = config.num_part_of_speech_tags
        self.bert = BertModel(config, add_pooling_layer=False)
        self.graphs: list[BertGraph] = []
        self.fast_encoder: FastBertEncoder | None = None
        self.pos_classifier = nn.Linear(
            config.hidden_size, config.num_part_of_speech_tags
        )
        self.classifier = nn.Linear(config.hidden_size, config.num_pronunciation_labels)
        self.descriptor_bias = nn.Embedding(1, config.num_pronunciation_labels)
        self.char_descriptor = nn.Embedding(
            config.num_characters, config.num_pronunciation_labels
        )
        self.second_order_descriptor = nn.Embedding(
            config.num_characters * config.num_part_of_speech_tags,
            config.num_pronunciation_labels,
        )
        self.post_init()

    def enable_fast_encoder(self) -> None:
        """Install the fused varlen BERT encoder when the model resides on SM80+ CUDA FP16."""
        if supports_fast_bert(self.bert):
            self.fast_encoder = FastBertEncoder(self.bert)
        else:
            self.fast_encoder = None

    def classify_hidden_states(
        self,
        query_hidden_states: torch.Tensor,
        query_character_ids: torch.Tensor,
        candidate_label_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Predict pronunciation label ids from gathered [queries, hidden_size] BERT states."""
        part_of_speech_tag_ids = self.pos_classifier(query_hidden_states).argmax(dim=-1)
        label_affinities = (
            self.descriptor_bias.weight[0]
            + self.char_descriptor(query_character_ids)
            + self.second_order_descriptor(
                query_character_ids * self.num_part_of_speech_tags
                + part_of_speech_tag_ids
            )
        )
        # note (XXXXRT666): float32 keeps the weights of unlikely labels from underflowing to zero in half precision.
        label_weights = candidate_label_masks * torch.sigmoid(label_affinities.float())
        logits = self.classifier(query_hidden_states).float()
        weighted_scores = (
            torch.exp(logits - logits.amax(dim=-1, keepdim=True)) * label_weights
        )
        return weighted_scores.argmax(dim=-1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text_indices: torch.Tensor,
        query_token_positions: torch.Tensor,
        query_character_ids: torch.Tensor,
        candidate_label_masks: torch.Tensor,
    ) -> torch.Tensor:
        """Returns the label id of each query, a (text row, token) pick from [texts, tokens] inputs.

        candidate_label_masks is [queries, labels] bool: the labels each query's character can take.
        """
        hidden_states = bert_hidden_states(
            self.bert, self.graphs, input_ids, attention_mask
        )
        query_hidden_states = hidden_states[text_indices, query_token_positions]
        return self.classify_hidden_states(
            query_hidden_states, query_character_ids, candidate_label_masks
        )
