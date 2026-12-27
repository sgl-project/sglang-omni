"""Whisper and Cohere Transcribe: an encoder whose output a decoder reads, with greedy decoding as a static program of several tokens."""

from __future__ import annotations

import executorch.backends.cuda.triton.kernels.sdpa  # noqa: F401  (registers torch.ops.triton.sdpa)
import torch
import torch.nn as nn
import torch.nn.functional as F
from conformer import ConformerConfig, ConformerEncoder, sinusoids
from features import WhisperFeatures
from modules import EncoderConfig, EncoderLayer, KeyValueCache

# note (XXXXRT): tokens that one round decodes.
STEPS = 8


class ReadingAttention(nn.Module):
    """Attention to the encoder's rows, whose keys and values are computed once per recording."""

    def __init__(self, size: int, heads: int, max_rows: int) -> None:
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(size, size)
        self.key_value = nn.Linear(size, 2 * size)
        self.out = nn.Linear(size, size)
        self.cache = KeyValueCache(heads, max_rows, size // heads)

    def store(self, encoded: torch.Tensor) -> None:
        rows = encoded.shape[1]
        projected = self.key_value(encoded).view(1, rows, 2 * self.heads, -1)
        keys, values = projected.transpose(1, 2).chunk(2, 1)
        self.cache.update(torch.arange(rows, device=encoded.device), keys, values)

    def forward(self, x: torch.Tensor, encoded_rows: torch.Tensor) -> torch.Tensor:
        batch, rows, size = x.shape
        queries = self.query(x).view(batch, rows, self.heads, -1).transpose(1, 2)
        attended = torch.ops.triton.sdpa(
            queries,
            self.cache.keys,
            self.cache.values,
            None,
            0.0,
            False,
            0.0,
            False,
            encoded_rows,
        )
        return self.out(attended.transpose(1, 2).reshape(batch, rows, size))


class WritingAttention(nn.Module):
    """Causal attention to the tokens so far."""

    def __init__(self, size: int, heads: int, cache_length: int) -> None:
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(size, 3 * size)
        self.out = nn.Linear(size, size)
        self.cache = KeyValueCache(heads, cache_length, size // heads)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        batch, rows, size = x.shape
        projected = self.qkv(x).view(batch, rows, 3 * self.heads, -1).transpose(1, 2)
        queries, keys, values = projected.chunk(3, 1)
        keys, values = self.cache.update(positions, keys, values)
        attended = torch.ops.triton.sdpa(
            queries, keys, values, None, 0.0, True, 0.0, False, positions[-1:] + 1
        )
        return self.out(attended.transpose(1, 2).reshape(batch, rows, size))


class ReadingDecoderLayer(nn.Module):
    def __init__(
        self,
        size: int,
        heads: int,
        cache_length: int,
        max_rows: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.writing_norm = nn.LayerNorm(size)
        self.writing = WritingAttention(size, heads, cache_length)
        self.reading_norm = nn.LayerNorm(size)
        self.reading = ReadingAttention(size, heads, max_rows)
        self.feed_forward_norm = nn.LayerNorm(size)
        self.linear1 = nn.Linear(size, 4 * size)
        self.linear2 = nn.Linear(4 * size, size)
        self.activate = {"gelu": F.gelu, "relu": F.relu}[activation]

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, encoded_rows: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.writing(self.writing_norm(x), positions)
        x = x + self.reading(self.reading_norm(x), encoded_rows)
        hidden = self.activate(self.linear1(self.feed_forward_norm(x)))
        return x + self.linear2(hidden)


class ReadingDecoder(nn.Module):
    """biases[rule] is added to the scores of all tokens, for tokens that must not come."""

    def __init__(
        self,
        *,
        size: int,
        heads: int,
        layers: int,
        vocabulary: int,
        cache_length: int,
        max_rows: int,
        activation: str,
        has_embedding_norm: bool,
        biases: torch.Tensor,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocabulary, size)
        self.positions = nn.Parameter(torch.empty(cache_length, size))
        self.embedding_norm = nn.LayerNorm(size) if has_embedding_norm else None
        self.layers = nn.ModuleList(
            ReadingDecoderLayer(size, heads, cache_length, max_rows, activation)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(size)
        self.head = nn.Linear(size, vocabulary)
        self.register_buffer("biases", biases)

    def store(self, encoded: torch.Tensor) -> None:
        for layer in self.layers:
            layer.reading.store(encoded)

    def predict(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        encoded_rows: torch.Tensor,
        rule: int,
    ) -> torch.Tensor:
        """Token ids [n] at positions [n] to the token after the last [1]."""
        x = self.embed(token_ids[None]) + self.positions[positions]
        if self.embedding_norm is not None:
            x = self.embedding_norm(x)
        for layer in self.layers:
            x = layer(x, positions, encoded_rows)
        scores = self.head(self.norm(x[:, -1:]))[0].float()
        return (scores + self.biases[rule]).argmax(-1)


class Read(nn.Module):
    """Samples of one recording: fills what the decoder reads and returns the number of its rows."""

    def __init__(self, encoder: nn.Module, decoder: ReadingDecoder) -> None:
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    def forward(self, samples: torch.Tensor, *lengths: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(samples, *lengths)
        self.decoder.store(encoded)
        return torch.full((1,), encoded.shape[1], device=encoded.device)


class Begin(nn.Module):
    """The first token ids [n] and the number of encoded rows [1] to the token after them [1]."""

    def __init__(self, decoder: ReadingDecoder) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(
        self, token_ids: torch.Tensor, encoded_rows: torch.Tensor
    ) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[0], device=token_ids.device)
        return self.decoder.predict(token_ids, positions, encoded_rows, 0)


class Continue(nn.Module):
    """The last token [1], its position [1] and the number of encoded rows [1] to the next STEPS tokens; those after the end mean nothing."""

    def __init__(self, decoder: ReadingDecoder) -> None:
        super().__init__()
        self.decoder = decoder

    def forward(
        self, token: torch.Tensor, position: torch.Tensor, encoded_rows: torch.Tensor
    ) -> torch.Tensor:
        last_position = self.decoder.positions.shape[0] - 1
        tokens = [token]
        for step in range(STEPS):
            place = (position + step).clamp(max=last_position)
            tokens.append(self.decoder.predict(tokens[-1], place, encoded_rows, -1))
        return torch.cat(tokens[1:])


class WhisperEncoder(nn.Module):
    """A window of 30 s to [1, 1500, size].

    The samples start 200 before those of the window, as their mirror image, and end with zeros: 480240 of them.
    """

    def __init__(self, config: EncoderConfig, mel_bins: int) -> None:
        super().__init__()
        size = config.d_model
        self.features = WhisperFeatures(mel_bins)
        self.conv1 = nn.Conv1d(mel_bins, size, 3, 1, 1)
        self.conv2 = nn.Conv1d(size, size, 3, 2, 1)
        self.embed_positions = nn.Embedding(1500, size)
        self.layers = nn.ModuleList(
            EncoderLayer(config, has_key_bias=False)
            for _ in range(config.encoder_layers)
        )
        self.layer_norm = nn.LayerNorm(size)

    def forward(self, samples: torch.Tensor) -> torch.Tensor:
        mel = self.features(samples).to(torch.bfloat16).T[None]
        x = F.gelu(self.conv2(F.gelu(self.conv1(mel)))).transpose(1, 2)
        x = x + self.embed_positions.weight
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


class CohereEncoder(nn.Module):
    def __init__(
        self, config: ConformerConfig, decoder_size: int, max_rows: int
    ) -> None:
        super().__init__()
        self.conformer = ConformerEncoder(config, max_rows)
        self.bridge = nn.Linear(config.size, decoder_size)

    def forward(
        self, samples: torch.Tensor, valid_frames: torch.Tensor
    ) -> torch.Tensor:
        return self.bridge(self.conformer(samples, valid_frames))


def fixed_positions(length: int, size: int) -> torch.Tensor:
    return sinusoids(torch.arange(length), size) / size**0.5
