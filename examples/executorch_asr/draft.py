"""DFlash speculative decoding as static programs, so that a whole round runs without the host."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
from modules import (
    Decoder,
    DecoderConfig,
    DecoderLayer,
    KeyValueCache,
    RMSNorm,
    load_weights,
    merge_projections,
)
from safetensors.torch import load_file


class Draft(nn.Module):
    """The draft's layers, which attend to projections of the target's hidden states."""

    def __init__(self, checkpoint: Path, cache_length: int) -> None:
        super().__init__()
        config = json.loads((checkpoint / "config.json").read_text())
        weights = load_file(checkpoint / "model.safetensors")
        layer_config = DecoderConfig.from_checkpoint(config["transformer_layer_config"])
        size, eps = layer_config.hidden_size, layer_config.rms_norm_eps
        self.target_layers: list[int] = config["aux_hidden_state_layer_ids"]
        self.block_size: int = config["block_size"]
        self.mask_token_id: int = config["mask_token_id"]
        self.fc = nn.Linear(size * len(self.target_layers), size, bias=False)
        self.hidden_norm, self.norm = RMSNorm(size, eps), RMSNorm(size, eps)
        self.layers = nn.ModuleList(
            DecoderLayer(layer_config, cache_length)
            for _ in range(layer_config.num_hidden_layers)
        )
        self.lm_head = nn.Linear(size, config["draft_vocab_size"], bias=False)
        offsets = weights.pop("d2t").long()
        weights.pop("t2d")
        load_weights(self, merge_projections(weights)).to(torch.bfloat16)
        self.register_buffer("target_token_ids", offsets + torch.arange(len(offsets)))


class SpeculativeProgram(nn.Module):
    def __init__(self, decoder: Decoder, draft: Draft) -> None:
        super().__init__()
        self.decoder = decoder
        self.draft = draft

    def run_target(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        """Run the target's layers and store what the draft attends to at the same positions."""
        filled_rows = positions[-1:] + 1
        layer_inputs = []
        for i, layer in enumerate(self.decoder.layers):
            if i in self.draft.target_layers:
                layer_inputs.append(hidden_states)
            hidden_states = layer(hidden_states, positions, cos, sin, filled_rows)
        context = self.draft.hidden_norm(self.draft.fc(torch.cat(layer_inputs, -1)))
        for layer in self.draft.layers:
            layer.self_attn.store(layer.input_layernorm(context), positions, cos, sin)
        return hidden_states


class Prefill(SpeculativeProgram):
    """Token ids [1, n], audio [m, hidden size], audio row or -1 per position [n], positions [n] and output rows [k] to the token after each output row [k]."""

    def forward(
        self,
        token_ids: torch.Tensor,
        audio: torch.Tensor,
        audio_rows: torch.Tensor,
        positions: torch.Tensor,
        output_rows: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = self.decoder.cos[positions], self.decoder.sin[positions]
        embeddings = self.decoder.embed(token_ids, audio, audio_rows)
        hidden_states = self.run_target(embeddings, positions, cos, sin)
        return self.decoder.predict(hidden_states[:, output_rows])[0]


class Round(SpeculativeProgram):
    """The last token [1] and its position [1] to [accepted count, the target's tokens]; the first count + 1 tokens hold.

    Rejected rows stay in both caches. The next round starts right after the last accepted token and writes a whole block, so it overwrites every row it could read.
    """

    def forward(self, last_token: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
        decoder, draft = self.decoder, self.draft
        positions = position + torch.arange(draft.block_size, device=position.device)
        cos, sin = decoder.cos[positions], decoder.sin[positions]
        masks = torch.full_like(positions[1:], draft.mask_token_id)
        hidden_states = decoder.embed_tokens(torch.cat((last_token, masks))[None])
        for layer in draft.layers:
            hidden_states = layer(
                hidden_states, positions, cos, sin, positions[-1:] + 1
            )
        proposals = draft.lm_head(draft.norm(hidden_states[:, 1:])).argmax(-1)[0]
        proposed = draft.target_token_ids[proposals]
        embeddings = decoder.embed_tokens(torch.cat((last_token, proposed))[None])
        predicted = decoder.predict(self.run_target(embeddings, positions, cos, sin))[0]
        accepted = (proposed == predicted[:-1]).long().cumprod(0).sum()
        return torch.cat((accepted[None], predicted))


class Exchange(SpeculativeProgram):
    """Exchange the keys and values at positions [n] with those of a second cache, so that two prompts stay filled with the weights loaded once."""

    def __init__(self, decoder: Decoder, draft: Draft, spare_length: int) -> None:
        super().__init__(decoder, draft)
        caches = [layer.self_attn.cache for layer in (*decoder.layers, *draft.layers)]
        self.spares = nn.ModuleList(
            KeyValueCache(cache.keys.shape[1], spare_length, cache.keys.shape[3])
            for cache in caches
        )

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        layers = (*self.decoder.layers, *self.draft.layers)
        for layer, spare in zip(layers, self.spares, strict=True):
            cache = layer.self_attn.cache
            kept = cache.keys[:, :, positions], cache.values[:, :, positions]
            cache.update(
                positions, spare.keys[:, :, positions], spare.values[:, :, positions]
            )
            spare.update(positions, *kept)
        return positions[-1:]
