# SPDX-License-Identifier: Apache-2.0
"""Qwen cache banks indexed by conversation slot and token position."""

import torch
from transformers import Qwen3Model
from transformers.cache_utils import Cache


class DecoderSlots(Cache):
    """Store each session's keys and values at its own row and absolute positions."""

    def __init__(self, model: Qwen3Model, capacity: int, max_tokens: int) -> None:
        super().__init__()
        self.model = model
        self.max_tokens = max_tokens
        config = model.config
        weight = model.norm.weight
        shape = (
            config.num_hidden_layers,
            capacity,
            max_tokens,
            config.num_key_value_heads,
            config.head_dim,
        )
        self.keys = weight.new_zeros(shape)
        self.values = torch.zeros_like(self.keys)
        self.slots = torch.empty(0, device=weight.device, dtype=torch.long)
        self.positions = torch.empty_like(self.slots)
        self.visible_tokens = 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return max(0, self.visible_tokens - 1)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keys, values = self.keys[layer_idx], self.values[layer_idx]
        keys[self.slots, self.positions] = key_states[:, :, 0]
        values[self.slots, self.positions] = value_states[:, :, 0]
        return (
            keys[:, : self.visible_tokens].index_select(0, self.slots).transpose(1, 2),
            values[:, : self.visible_tokens]
            .index_select(0, self.slots)
            .transpose(1, 2),
        )

    def prefill(self, slot: int, prompt_ids: torch.Tensor) -> int:
        prompt_tokens = prompt_ids.shape[1]
        if prompt_tokens >= self.max_tokens:
            raise ValueError("context_exhausted: instructions fill the Awaken context")
        else:
            prefix = self.model(input_ids=prompt_ids, use_cache=True).past_key_values
        for layer, (keys, values) in enumerate(prefix):
            self.keys[layer, slot, :prompt_tokens] = keys[0].transpose(0, 1)
            self.values[layer, slot, :prompt_tokens] = values[0].transpose(0, 1)
        return prompt_tokens

    def step(
        self, slots: list[int], positions: list[int], embeddings: torch.Tensor
    ) -> torch.Tensor:
        self.slots = torch.tensor(slots, device=embeddings.device)
        self.positions = torch.tensor(positions, device=embeddings.device)
        self.visible_tokens = max(positions) + 1
        columns = torch.arange(self.visible_tokens, device=embeddings.device)
        mask = embeddings.new_zeros((len(slots), 1, 1, self.visible_tokens))
        mask.masked_fill_(
            columns > self.positions[:, None, None, None],
            torch.finfo(embeddings.dtype).min,
        )
        return self.model(
            inputs_embeds=embeddings[:, None],
            position_ids=self.positions[:, None],
            attention_mask=mask,
            past_key_values=self,
            cache_position=self.positions[:1],
            use_cache=True,
        ).last_hidden_state[:, 0]
