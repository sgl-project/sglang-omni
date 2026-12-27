"""Greedy decoding of Parakeet's and Nemotron's transducers as a static program, so that a round of several tokens runs without the host."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# note (XXXXRT): steps of a round and rows that one step looks ahead for the next token, which are a power of two.
STEPS = 16
AHEAD = 8


class LongShortTermMemory(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(2 * size, 4 * size)

    def forward(
        self, x: torch.Tensor, hidden: torch.Tensor, cell: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gates = self.linear(torch.cat((x, hidden), -1)).float().chunk(4, -1)
        forget, keep = gates[1].sigmoid(), gates[0].sigmoid()
        cell = forget * cell + keep * gates[2].tanh()
        return (gates[3].sigmoid() * cell.tanh()).to(hidden.dtype), cell


class Transducer(nn.Module):
    """The prediction and the joint network, with the state of the decoding as buffers, one for each of the streams.

    durations are the rows to move on by, one for each class after the blank; without them only a blank moves on, by one.
    """

    def __init__(
        self,
        *,
        size: int,
        vocabulary: int,
        layers: int,
        encoder_size: int,
        durations: list[int],
        max_symbols: int,
        max_rows: int,
        streams: int = 1,
    ) -> None:
        super().__init__()
        self.blank, self.max_symbols = vocabulary, max_symbols
        self.embed = nn.Embedding(vocabulary + 1, size)
        self.cells = nn.ModuleList(LongShortTermMemory(size) for _ in range(layers))
        self.encoder_projection = nn.Linear(encoder_size, size)
        self.prediction_projection = nn.Linear(size, size)
        self.joint = nn.Linear(size, vocabulary + 1 + len(durations))
        self.most_rows = max([1, *durations])
        half = dict(dtype=torch.bfloat16)
        self.register_buffer("durations", torch.tensor(durations, dtype=torch.long))
        self.register_buffer("numbers", torch.arange(AHEAD + self.most_rows))
        self.register_buffer("rows", torch.zeros(max_rows, size, **half))
        # note (XXXXRT): where the next step looks, how many rows there are and the tokens since the last move.
        self.register_buffer("place", torch.zeros(3, dtype=torch.long))
        self.register_buffer("prediction", torch.zeros(streams, 1, size, **half))
        self.register_buffer("hidden", torch.zeros(streams, layers, size, **half))
        self.register_buffer("memory", torch.zeros(streams, layers, size))
        self.register_buffer("first_prediction", torch.zeros(1, size, **half))
        self.register_buffer("first_hidden", torch.zeros(layers, size, **half))
        self.register_buffer("first_memory", torch.zeros(layers, size))

    def compute_first_state(self) -> None:
        """What the prediction network says before any token, which is the same for every recording."""
        x = torch.zeros_like(self.first_prediction)
        state = self.predict(x, self.first_hidden, self.first_memory)
        first = (self.first_prediction, self.first_hidden, self.first_memory)
        for buffer, value in zip(first, state, strict=True):
            buffer.copy_(value)

    def predict(
        self, x: torch.Tensor, hidden: torch.Tensor, memory: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        states = []
        for i, cell in enumerate(self.cells):
            x, new_memory = cell(x, hidden[i : i + 1], memory[i : i + 1])
            states.append((x, new_memory))
        hidden = torch.cat([state[0] for state in states])
        memory = torch.cat([state[1] for state in states])
        return self.prediction_projection(x), hidden, memory

    def start(
        self,
        encoded: torch.Tensor,
        valid_rows: torch.Tensor,
        stream: torch.Tensor,
        is_first: torch.Tensor,
    ) -> None:
        """Take over the encoder's rows [rows, encoder size], which follow the stream's earlier ones unless is_first."""
        numbers = torch.arange(encoded.shape[0], device=encoded.device)
        self.rows.index_copy_(0, numbers, self.encoder_projection(encoded))
        zero = torch.zeros_like(valid_rows)
        self.place.copy_(torch.cat((zero, valid_rows, zero)))
        for state, first in (
            (self.prediction, self.first_prediction),
            (self.hidden, self.first_hidden),
            (self.memory, self.first_memory),
        ):
            started = torch.where(is_first.bool(), first, state[stream])
            state.index_copy_(0, stream, started)

    def decide(
        self, row: torch.Tensor, prediction: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The classes of the next AHEAD rows and how far each moves on."""
        ahead = torch.arange(AHEAD, device=row.device)
        rows = self.rows[(row + ahead).clamp(max=self.rows.shape[0] - 1)]
        scores = self.joint(F.relu(rows + prediction))
        tokens = scores[:, : self.blank + 1].argmax(-1)
        if len(self.durations):
            moves = self.durations[scores[:, self.blank + 1 :].argmax(-1)]
        else:
            moves = (tokens == self.blank).long()
        return tokens, moves

    def find_token(self, tokens: torch.Tensor, moves: torch.Tensor) -> torch.Tensor:
        """How many rows on the next token is [1]; AHEAD or more, the first row to look at next, if there is none in these."""
        jumps = torch.where(tokens == self.blank, moves.clamp(min=1), 0)
        reached = self.numbers + F.pad(jumps, (0, self.most_rows))
        # note (XXXXRT): each time, a row's jump and that of the row that it reaches become one.
        for _ in range(AHEAD.bit_length() - 1):
            reached = reached[reached]
        return reached[:1]

    def forward(self, stream: torch.Tensor) -> torch.Tensor:
        """One round for the stream that started last: [rows left to decode, then for each step a token or -1, its row and how far it moves on]."""
        row, count, symbols = self.place.split(1)
        states = (self.prediction, self.hidden, self.memory)
        prediction, hidden, memory = (state[stream][0] for state in states)
        steps = []
        for _ in range(STEPS):
            tokens, moves = self.decide(row, prediction)
            distance = self.find_token(tokens, moves)
            row = row + distance
            is_found = (distance < AHEAD) & (row < count)
            chosen = distance.clamp(max=AHEAD - 1)
            token = torch.where(is_found, tokens[chosen], -1)
            move = torch.where(is_found, moves[chosen], 0)
            steps.append(torch.cat((token, row, move)))
            symbols = torch.where(distance > 0, 0, symbols) + is_found
            is_stuck = is_found & (move == 0) & (symbols >= self.max_symbols)
            row = row + move + is_stuck
            symbols = torch.where((move > 0) | is_stuck, 0, symbols)
            x = self.embed(token.clamp(min=0))
            updated = self.predict(x, hidden, memory)
            prediction, hidden, memory = (
                torch.where(is_found, new, old)
                for new, old in zip(updated, (prediction, hidden, memory), strict=True)
            )
        self.place.copy_(torch.cat((row, count, symbols)))
        for state, value in zip(states, (prediction, hidden, memory), strict=True):
            state.index_copy_(0, stream, value[None])
        return torch.cat((count - row, *steps))


def transducer_weights(source: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The weights of a Transducer from one of the converted checkpoints."""
    result = {"embed.weight": source["decoder.prediction.embed.weight"]}
    layer = 0
    while (name := f"decoder.prediction.dec_rnn.lstm.{layer}") + ".Wx" in source:
        weight = torch.cat((source[f"{name}.Wx"], source[f"{name}.Wh"]), 1)
        result[f"cells.{layer}.linear.weight"] = weight
        result[f"cells.{layer}.linear.bias"] = source[f"{name}.bias"]
        layer += 1
    for ours, theirs in (
        ("encoder_projection", "joint.enc"),
        ("prediction_projection", "joint.pred"),
        ("joint", "joint.joint_net.2"),
    ):
        for kind in ("weight", "bias"):
            result[f"{ours}.{kind}"] = source[f"{theirs}.{kind}"]
    return result
