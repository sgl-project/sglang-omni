"""Nemotron's streaming encoder, whose rows see a number of rows before their chunk and the chunk itself."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from conformer import (
    MEL_BINS,
    SUBSAMPLING,
    ConformerConfig,
    ConformerLayer,
    Subsampling,
    sinusoids,
)
from features import NemoFeatures

# note (XXXXRT): rows whose frames come before those of a chunk, because its first rows are computed from them too.
LOOKBACK_ROWS = 2


class StreamingLayer(ConformerLayer):
    """A layer with what the next chunk of each stream needs of the rows before it."""

    def __init__(
        self, config: ConformerConfig, earlier_rows: int, streams: int
    ) -> None:
        super().__init__(config)
        half = dict(dtype=torch.bfloat16)
        shape = (streams, config.heads, earlier_rows, config.size // config.heads)
        self.register_buffer("keys", torch.zeros(shape, **half))
        self.register_buffer("values", torch.zeros(shape, **half))
        history = torch.zeros(streams, config.kernel_size - 1, config.size, **half)
        self.register_buffer("history", history)

    def run_chunks(
        self,
        x: torch.Tensor,
        windows: torch.Tensor,
        distances: torch.Tensor,
        is_visible: torch.Tensor,
        row_count: torch.Tensor,
        stream: torch.Tensor,
        is_first: torch.Tensor,
    ) -> torch.Tensor:
        """x [1, chunks * chunk rows, size]; windows [chunks, rows seen]: the kept and new rows that each chunk sees."""
        x = self.feed_forward1(x)
        queries, keys, values = self.attention.project(x)
        chunks, heads = windows.shape[0], queries.shape[1]
        chunk_rows = x.shape[1] // chunks
        keys = torch.cat((self.keys[stream], keys), 2)
        values = torch.cat((self.values[stream], values), 2)
        attended = self.attention.attend(
            queries.view(heads, chunks, chunk_rows, -1).transpose(0, 1),
            keys[0, :, windows].transpose(0, 1),
            values[0, :, windows].transpose(0, 1),
            distances,
            is_visible,
        )
        x = x + attended.reshape(x.shape)
        history = torch.where(is_first.bool(), 0, self.history[stream])
        gated = torch.cat((history, self.convolution.gate(x)), 1)
        x = x + self.convolution.convolve(gated)
        kept = row_count + torch.arange(self.keys.shape[2], device=x.device)
        self.keys.index_copy_(0, stream, keys[:, :, kept])
        self.values.index_copy_(0, stream, values[:, :, kept])
        kept = row_count + torch.arange(history.shape[1], device=x.device)
        self.history.index_copy_(0, stream, gated[:, kept])
        return self.norm_out(self.feed_forward2(x))


class StreamingEncoder(nn.Module):
    """Chunks of one of several streams that follow each other, all at once.

    samples: 201 before those of the first frame and then 1280 * (chunks * chunk_rows + LOOKBACK_ROWS) + 40.
    frame_count [1]: how many frames of these hold. first_row and row_count [1]: which rows are new. prompt [1]: the
    language. stream [1]: which one it is. is_first [1]: whether it begins here.
    """

    def __init__(
        self,
        config: ConformerConfig,
        earlier_rows: int,
        max_chunk_rows: int,
        prompts: int,
        prompt_size: int,
        streams: int,
    ) -> None:
        super().__init__()
        self.earlier_rows, self.max_chunk_rows = earlier_rows, max_chunk_rows
        self.features = NemoFeatures(MEL_BINS, is_normalized=False)
        self.subsampling = Subsampling(config)
        self.layers = nn.ModuleList(
            StreamingLayer(config, earlier_rows, streams) for _ in range(config.layers)
        )
        self.prompt1 = nn.Linear(config.size + prompts, prompt_size)
        self.prompt2 = nn.Linear(prompt_size, config.size)
        self.register_buffer("kept_rows", torch.zeros(streams, dtype=torch.long))
        farthest = earlier_rows + max_chunk_rows
        positions = torch.arange(farthest - 1, -max_chunk_rows, -1)
        self.register_buffer("distances", sinusoids(positions, config.size))

    def forward(
        self,
        samples: torch.Tensor,
        frame_count: torch.Tensor,
        first_row: torch.Tensor,
        row_count: torch.Tensor,
        prompt: torch.Tensor,
        stream: torch.Tensor,
        is_first: torch.Tensor,
        chunk_rows: int,
    ) -> torch.Tensor:
        chunks = (samples.shape[0] - 241 - 1280 * LOOKBACK_ROWS) // (1280 * chunk_rows)
        rows, device = chunks * chunk_rows, samples.device
        frames = SUBSAMPLING * (rows + LOOKBACK_ROWS)
        mel = self.features(samples, frames, frame_count).to(torch.bfloat16)
        x = self.subsampling(mel, frame_count)
        x = x[:, first_row + torch.arange(rows, device=device)]

        starts = chunk_rows * torch.arange(chunks, device=device)
        seen = torch.arange(self.earlier_rows + chunk_rows, device=device)
        windows = starts[:, None] + seen
        kept_rows = torch.where(is_first.bool(), 0, self.kept_rows[stream])
        is_visible = (windows >= self.earlier_rows - kept_rows) & (
            windows < self.earlier_rows + row_count
        )
        first = self.max_chunk_rows - chunk_rows
        distances = self.distances[first : len(self.distances) - first]
        for layer in self.layers:
            x = layer.run_chunks(
                x,
                windows,
                distances,
                is_visible[:, None, None],
                row_count,
                stream,
                is_first,
            )
        kept_rows = (kept_rows + row_count).clamp(max=self.earlier_rows)
        self.kept_rows.index_copy_(0, stream, kept_rows)
        # note (XXXXRT): the language is a one-hot input beside x, so that it adds a column of the weight.
        size = x.shape[2]
        weight = self.prompt1.weight
        conditioned = F.linear(x, weight[:, :size], self.prompt1.bias)
        conditioned = conditioned + weight[:, size + prompt].T
        return self.prompt2(F.relu(conditioned))[0]
