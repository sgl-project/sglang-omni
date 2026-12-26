# SPDX-License-Identifier: Apache-2.0
"""Prefills as two launches: a kernel that takes the new rows from pinned memory, and one captured graph from their phones to their first draws.

The engine thread shares the GIL with the frontend and the vocoder, and every PyTorch call gives it up, so a prefill costs the host by the number of its calls.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from functools import cache
from typing import Protocol

import cuda.bindings.driver as cuda
import cutlass
import torch
import tvm_ffi
from cutlass import cute

from sglang_omni.models.gpt_sovits.cutedsl.compiler import (
    compile_host,
    current_stream,
    fake_tensor,
    fake_view,
)
from sglang_omni.models.gpt_sovits.cutedsl.decode_steps import SamplerState
from sglang_omni.models.gpt_sovits.cutedsl.prompt import (
    ENTRY_WORDS,
    FEATURE_TILE,
    FEATURES,
    THREADS,
    TOKEN_TILE,
    VOCABULARY,
    WIDTH,
    Entry,
    admit_kernel,
    embed_prompt_kernel,
    gather_features_kernel,
)
from sglang_omni.models.gpt_sovits.cutedsl.sampling import sample_kernel
from sglang_omni.models.gpt_sovits.payload_types import TextToSemanticState
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel

BLOCK = (THREADS, 1, 1)
# note (XXXXRT666): two prefills can be in flight, and the host fills a third.
HOST_BLOCKS = 3


class PrefixLayers(Protocol):
    """The decoder layers over joined prompts, down to the logits after each."""

    def __call__(
        self,
        hidden: torch.Tensor,
        slots: torch.Tensor,
        starts: torch.Tensor,
        lengths: torch.Tensor,
        phones: torch.Tensor,
        capacity: int,
    ) -> torch.Tensor: ...


@cute.jit
def admit_host(
    host_entries: cutlass.Int64,
    count: cutlass.Int32,
    cache_slots: cute.Tensor,
    entries: cute.Tensor,
    locations: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: cute.Tensor,
    phone_counts: cute.Tensor,
    generated_counts: cute.Tensor,
    max_new_tokens: cute.Tensor,
    finished: cute.Tensor,
    seen: cute.Tensor,
    knobs: cute.Tensor,
    top_ks: cute.Tensor,
    seeds: cute.Tensor,
    seeded: cute.Tensor,
    tokens: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    admit_kernel(
        host_entries,
        count,
        cache_slots,
        entries,
        locations,
        lengths,
        pool_rows,
        phone_counts,
        generated_counts,
        max_new_tokens,
        finished,
        seen,
        knobs,
        top_ks,
        seeds,
        seeded,
        tokens,
    ).launch(grid=(pool_rows.shape[0], 1, 1), block=BLOCK, stream=stream)


@cute.jit
def gather_features_host(
    entries: cute.Tensor,
    features: cute.Tensor,
    tokens: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    gather_features_kernel(entries, features, tokens).launch(
        grid=(FEATURES // FEATURE_TILE, entries.shape[0], 1),
        block=BLOCK,
        stream=stream,
    )


@cute.jit
def embed_prompt_host(
    entries: cute.Tensor,
    projected: cute.Tensor,
    text_embedding: cute.Tensor,
    audio_embedding: cute.Tensor,
    position_table: cute.Tensor,
    text_position_alpha: cute.Tensor,
    audio_position_alpha: cute.Tensor,
    output: cute.Tensor,
    tokens: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    embed_prompt_kernel(
        entries,
        projected,
        text_embedding,
        audio_embedding,
        position_table,
        text_position_alpha,
        audio_position_alpha,
        output,
        tokens,
    ).launch(
        grid=(cute.ceil_div(tokens, TOKEN_TILE), entries.shape[0], 1),
        block=BLOCK,
        stream=stream,
    )


@cute.jit
def first_draw_host(
    logits: cute.Tensor,
    pool_rows: cute.Tensor,
    seen: cute.Tensor,
    knobs: cute.Tensor,
    top_ks: cute.Tensor,
    seeds: cute.Tensor,
    seeded: cute.Tensor,
    counts: cute.Tensor,
    rng_counter: cute.Tensor,
    output: cute.Tensor,
    eos: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    sample_kernel(
        logits,
        pool_rows,
        seen,
        knobs,
        top_ks,
        seeds,
        seeded,
        counts,
        rng_counter,
        output,
        eos,
    ).launch(grid=(pool_rows.shape[0], 1, 1), block=BLOCK, stream=stream)


@dataclass(frozen=True)
class PromptKernels:
    admit: tvm_ffi.Function
    gather_features: tvm_ffi.Function
    embed_prompt: tvm_ffi.Function
    first_draw: tvm_ffi.Function


@cache
def compile_prompt_kernels() -> PromptKernels:
    rows, cells, table_rows, pool_size = (cutlass.sym_int64() for _ in range(4))
    half, integer, word = cutlass.Float16, cutlass.Int64, cutlass.Int32
    entries = fake_tensor(integer, rows, ENTRY_WORDS)
    pool_state = fake_tensor(integer, pool_size)
    pool_flag = fake_tensor(cutlass.Uint8, pool_size)
    seen = fake_tensor(cutlass.Uint8, pool_size, VOCABULARY)
    knobs = fake_tensor(cutlass.Float32, 3, pool_size)
    hidden = fake_tensor(half, cells, WIDTH)
    zero = cutlass.Int32(0)

    def table() -> cute.Tensor:
        return fake_tensor(half, cutlass.sym_int64(), WIDTH)

    return PromptKernels(
        admit=compile_host(
            admit_host,
            cutlass.Int64(0),
            zero,
            fake_view(integer, cutlass.sym_int64(), alignment=8),
            entries,
            fake_tensor(integer, cells),
            fake_view(word, 2, rows, alignment=4),
            fake_tensor(integer, rows),
            fake_tensor(integer, table_rows),
            pool_state,
            pool_state,
            pool_flag,
            seen,
            knobs,
            pool_state,
            pool_state,
            pool_flag,
            zero,
            constants=(),
        ),
        gather_features=compile_host(
            gather_features_host,
            entries,
            fake_tensor(half, cells, FEATURES),
            zero,
            constants=(),
        ),
        embed_prompt=compile_host(
            embed_prompt_host,
            entries,
            hidden,
            table(),
            table(),
            table(),
            fake_tensor(half, 1),
            fake_tensor(half, 1),
            hidden,
            zero,
            constants=(),
        ),
        first_draw=compile_host(
            first_draw_host,
            fake_tensor(cutlass.Float32, rows, VOCABULARY),
            fake_tensor(integer, rows),
            seen,
            knobs,
            pool_state,
            pool_state,
            pool_flag,
            pool_state,
            fake_tensor(integer, 1),
            fake_tensor(integer, rows),
            zero,
            constants=(),
        ),
    )


@dataclass(frozen=True, kw_only=True)
class PromptRow:
    """A sentence that enters pool_row. Its KV slots start at first_slot of the batch's."""

    state: TextToSemanticState
    pool_row: int
    first_slot: int
    max_new_tokens: int
    temperature: float

    @property
    def token_count(self) -> int:
        return self.state.phone_ids.shape[0] + self.state.prompt_semantic_ids.shape[0]

    def words(self) -> tuple[int, ...]:
        state = self.state
        penalty_and_top_p, temperature = struct.unpack(
            "<qi",
            struct.pack(
                "<fff", state.repetition_penalty, state.top_p, self.temperature
            ),
        )
        values = {
            Entry.POOL_ROW: self.pool_row,
            Entry.PHONES: state.phone_ids.shape[0],
            Entry.HISTORY: state.prompt_semantic_ids.shape[0],
            Entry.FIRST_SLOT: self.first_slot,
            Entry.MAX_NEW_TOKENS: self.max_new_tokens,
            Entry.TOP_K: state.top_k,
            Entry.SEED: 0 if state.seed is None else state.seed,
            Entry.HAS_SEED: int(state.seed is not None),
            Entry.PHONE_IDS: state.phone_ids.data_ptr(),
            Entry.BERT_FEATURES: state.bert_features.data_ptr(),
            Entry.BERT_FEATURE_STRIDE: state.bert_features.stride(0),
            Entry.SEMANTIC_IDS: state.prompt_semantic_ids.data_ptr(),
            Entry.PENALTY_AND_TOP_P: penalty_and_top_p,
            Entry.TEMPERATURE: temperature,
        }
        return tuple(values[entry] for entry in Entry)


class HostBlock:
    """The pinned description of one prefill, which also keeps the tensors it points to until the device has read them."""

    def __init__(self, rows: int) -> None:
        self.memory = torch.zeros(
            rows, ENTRY_WORDS, dtype=torch.int64, device="cpu", pin_memory=True
        )
        self.address = self.memory.data_ptr()
        self.words = self.memory.numpy()
        self.finished = torch.cuda.Event()
        self.rows: list[PromptRow] = []


class PromptSteps:
    """The captured prefills of one runner, by row and token capacity."""

    @torch.no_grad()
    def __init__(
        self,
        model: GPTSoVITSTextToSemanticModel,
        sampler: SamplerState,
        run_layers: PrefixLayers,
        *,
        max_new_tokens: torch.Tensor,
        finished: torch.Tensor,
        output: torch.Tensor,
        row_capacities: tuple[int, ...],
        token_capacities: tuple[int, ...],
    ) -> None:
        self.model, self.sampler, self.run_layers = model, sampler, run_layers
        self.max_new_tokens, self.finished = max_new_tokens, finished
        self.output = output
        self.row_capacities = tuple(sorted(row_capacities))
        self.token_capacities = tuple(sorted(token_capacities))
        self.kernels = compile_prompt_kernels()
        device = output.device
        rows, cells = (
            self.row_capacities[-1],
            self.row_capacities[-1] * self.token_capacities[-1],
        )
        self.entries = torch.zeros(rows, ENTRY_WORDS, dtype=torch.int64, device=device)
        self.locations = torch.zeros(cells, dtype=torch.int64, device=device)
        self.lengths = torch.zeros(2, rows, dtype=torch.int32, device=device)
        self.pool_rows = torch.zeros(rows, dtype=torch.int64, device=device)
        self.features = torch.zeros(cells, FEATURES, dtype=torch.float16, device=device)
        self.embeddings = torch.zeros(cells, WIDTH, dtype=torch.float16, device=device)
        self.blocks = [HostBlock(rows) for _ in range(HOST_BLOCKS)]
        self.next_block = 0
        stream = torch.cuda.Stream(device=device)
        pool = torch.cuda.graph_pool_handle()
        # note (XXXXRT666): empty rows draw for the scratch pool row, so warming up leaves the state of every request alone.
        self.pool_rows.fill_(sampler.counts.shape[0] - 1)
        self.graphs = {
            (count, tokens): self.capture(count, tokens, stream, pool)
            for count in reversed(self.row_capacities)
            for tokens in reversed(self.token_capacities)
        }

    def capture(
        self, rows: int, tokens: int, stream: torch.cuda.Stream, pool: tuple[int, int]
    ) -> torch.cuda.CUDAGraph:
        current = torch.cuda.current_stream(self.output.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self.prefill(rows, tokens)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        # note (XXXXRT666): the other stages share the process, so only this thread's capture is checked.
        with torch.cuda.graph(
            graph, stream=stream, pool=pool, capture_error_mode="thread_local"
        ):
            self.prefill(rows, tokens)
        return graph

    def prefill(self, rows: int, tokens: int) -> None:
        """Embed the prompts of entries, run them and draw each row's first semantic id into output."""
        model, sampler, stream = self.model, self.sampler, current_stream()
        entries, cells = self.entries[:rows], rows * tokens
        features, embeddings = self.features[:cells], self.embeddings[:cells]
        self.kernels.gather_features(entries, features, tokens, stream)
        self.kernels.embed_prompt(
            entries,
            model.bert_projection(features),
            model.text_embedding.weight,
            model.audio_embedding.weight,
            model.position_table,
            model.text_position_alpha.view(1),
            model.audio_position_alpha.view(1),
            embeddings,
            tokens,
            stream,
        )
        lengths, phones = self.lengths[:, :rows].unbind()
        starts = torch.arange(rows, dtype=torch.int32, device=lengths.device) * tokens
        logits = self.run_layers(
            embeddings,
            self.locations[:cells].view(rows, tokens),
            starts,
            lengths,
            phones,
            tokens,
        )
        self.kernels.first_draw(
            logits,
            self.pool_rows[:rows],
            sampler.seen.view(torch.uint8),
            sampler.knobs,
            sampler.top_ks,
            sampler.seeds,
            sampler.seeded.view(torch.uint8),
            sampler.counts,
            sampler.rng_counter,
            self.output[:rows],
            model.config.eos_token_id,
            stream,
        )

    def shape(self, states: list[TextToSemanticState]) -> tuple[int, int] | None:
        """The capacities of the captured prefill that holds these prompts, if there is one."""
        longest = max(
            state.phone_ids.shape[0] + state.prompt_semantic_ids.shape[0]
            for state in states
        )
        if (
            len(states) > self.row_capacities[-1]
            or longest > self.token_capacities[-1]
            or any(
                state.bert_features.dtype != torch.float16
                or state.bert_features.stride(1) != 1
                for state in states
            )
        ):
            return None
        else:
            return (
                next(rows for rows in self.row_capacities if len(states) <= rows),
                next(tokens for tokens in self.token_capacities if longest <= tokens),
            )

    def launch(
        self, shape: tuple[int, int], rows: list[PromptRow], cache_slots: torch.Tensor
    ) -> torch.Tensor:
        """The first semantic id [rows] of new rows whose prompts, joined, take the KV slots cache_slots."""
        capacity, tokens = shape
        block = self.blocks[self.next_block]
        self.next_block = (self.next_block + 1) % HOST_BLOCKS
        block.finished.synchronize()
        for index, row in enumerate(rows):
            block.words[index, : len(Entry)] = row.words()
        block.rows = rows
        sampler = self.sampler
        self.kernels.admit(
            block.address,
            len(rows),
            cache_slots,
            self.entries[:capacity],
            self.locations,
            self.lengths[:, :capacity],
            self.pool_rows[:capacity],
            self.model.request_phone_counts,
            sampler.counts,
            self.max_new_tokens,
            self.finished,
            sampler.seen.view(torch.uint8),
            sampler.knobs,
            sampler.top_ks,
            sampler.seeds,
            sampler.seeded.view(torch.uint8),
            tokens,
            current_stream(),
        )
        self.graphs[shape].replay()
        block.finished.record()
        return self.output[: len(rows)]
