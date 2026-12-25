# SPDX-License-Identifier: Apache-2.0
"""DSpark rounds replayed back to back, without a host round trip between them.

SGLang's draft and verify graphs are replayed as captured. What the worker otherwise does
on the host between them, sampling state included, runs in one more graph per batch size,
so a burst is a run of graph launches and one copy of the tokens it committed. The state
lives on the device, one slot per request, so a burst can launch before the host has read
the one before it.
"""

from __future__ import annotations

import bisect
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple, Protocol

import numpy as np
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache import allocation_sizing
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

from sglang_omni.models.fun_cosyvoice3.dspark_draft import (
    DECODE_BURST_ROUNDS,
    MASK_TOKEN_ID,
    fill_draft_block_noise,
)
from sglang_omni.models.fun_cosyvoice3.dspark_sampling import (
    TOP_K_BOUND,
    DraftSamplingState,
    ExactAccept,
    recent_token_window,
)
from sglang_omni.models.fun_cosyvoice3.exact_draft_graph import ExactDraftGraphSampler
from sglang_omni.models.fun_cosyvoice3.model_runner import COSYVOICE3_RAS_WINDOW_SIZE
from sglang_omni.models.fun_cosyvoice3.sglang_model import TOTAL_VOCAB_SIZE, VOCAB_SIZE
from sglang_omni.models.fun_cosyvoice3.solve_graph_capture import (
    CAPTURE_WARMUP_RUNS,
    StagedUploads,
)
from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph
from sglang_omni.sampling.seed import SAMPLING_SEED_MASK, derive_sampling_seed
from sglang_omni.sampling.speculative_noise import seeded_verify_noise

# Request slot 0 is SGLang's padding row: its KV locations are all the padding slot.
PADDING_SLOT = 0
# How a row's request gets its state: from its slot, or from the staged state, its slot
# holding either none of its output or, after a retraction, the output it had.
LOADED, STARTED, RESTARTED = 0, 1, 2


def reserve_burst_kv() -> None:
    """Have SGLang keep KV allocated for whole bursts past a request's committed tokens.
    Call before it sizes the pools and before OmniScheduler is imported: its admission
    checks take the reserve by name."""
    round_reserve = allocation_sizing.get_decode_reserve
    if hasattr(round_reserve, "burst_rounds"):
        return
    else:
        pass

    def burst_reserve() -> int:
        # SGLang's own reserve is for one round and one the host has not read.
        return round_reserve() * DECODE_BURST_ROUNDS

    burst_reserve.burst_rounds = DECODE_BURST_ROUNDS
    allocation_sizing.get_decode_reserve = burst_reserve


class SamplingKind(NamedTuple):
    is_seeded: bool
    is_top_k_bounded: bool

    @classmethod
    def of(cls, requests: Sequence[Req]) -> SamplingKind:
        parameters = [request.sampling_params for request in requests]
        is_seeded = any(values.sampling_seed is not None for values in parameters)
        # note (YifanLi3): the two top-k paths can round and break ties differently, and a seeded draw must not depend on its neighbors' top_k, so a seeded batch keeps the full sort.
        return cls(
            is_seeded,
            not is_seeded and max(values.top_k for values in parameters) <= TOP_K_BOUND,
        )


SAMPLING_KINDS = (
    SamplingKind(False, True),
    SamplingKind(True, False),
    SamplingKind(False, False),
)


class WriteDraftKV(Protocol):
    def __call__(
        self,
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None: ...


class IntegerRow(IntEnum):
    """The rows of integers, in a RequestState and in the staged vector alike."""

    # The host leaves these two zero: a prefill gives them on the device.
    SEQUENCE_LENGTH = 0
    LAST_TOKEN = 1
    OUTPUT_LENGTH = 2
    MIN_NEW_TOKENS = 3
    SEED = 4
    TOP_K = 5


class RealRow(IntEnum):
    """The rows of reals, in a RequestState and in the staged vector alike."""

    REPETITION_PENALTY = 0
    TEMPERATURE = 1
    TOP_P = 2


@dataclass(kw_only=True)
class RequestState:
    """What a round reads and advances of each request: a column each in integers and
    reals, a row each in the others."""

    integers: torch.Tensor
    reals: torch.Tensor
    recent_tokens: torch.Tensor
    # the tokens in the output, the last one included
    presence: torch.Tensor

    @classmethod
    def zeros(cls, count: int, device: torch.device) -> RequestState:
        return cls(
            integers=torch.zeros(
                (len(IntegerRow), count), dtype=torch.int64, device=device
            ),
            reals=torch.ones((len(RealRow), count), dtype=torch.float32, device=device),
            recent_tokens=torch.zeros(
                (count, COSYVOICE3_RAS_WINDOW_SIZE), dtype=torch.int64, device=device
            ),
            presence=torch.zeros(
                (count, TOTAL_VOCAB_SIZE), dtype=torch.bool, device=device
            ),
        )


@dataclass(kw_only=True, frozen=True)
class CapturedRound:
    """load puts a batch in place for its first round; finish accepts a round's drafts
    and puts the next round in place."""

    load: ReplayableGraph
    finish: ReplayableGraph


def staged_size(rows: int) -> int:
    """The int64 values staged for rows: each one's slot, start, integers, reals as
    float64 and recent tokens."""
    return rows * (2 + len(IntegerRow) + len(RealRow) + COSYVOICE3_RAS_WINDOW_SIZE)


def split_staged(
    staged: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    row_slots, starts, integers, reals, recent_tokens = staged[
        : staged_size(rows)
    ].split(
        [
            rows,
            rows,
            rows * len(IntegerRow),
            rows * len(RealRow),
            rows * COSYVOICE3_RAS_WINDOW_SIZE,
        ]
    )
    return (
        row_slots,
        starts,
        integers.reshape(-1, rows),
        reals.reshape(-1, rows),
        recent_tokens.reshape(rows, -1),
    )


class DecodeBurstRunner:
    def __init__(
        self,
        *,
        target_runner: DecodeCudaGraphRunner,
        draft_runner: DecodeCudaGraphRunner,
        draft_sampler: ExactDraftGraphSampler,
        accept: ExactAccept,
        write_draft_kv: WriteDraftKV,
        req_to_token: torch.Tensor,
        backend: DeviceGraphBackend,
        metrics_reporter: SchedulerMetricsReporter,
        rounds: int = DECODE_BURST_ROUNDS,
    ) -> None:
        self.target_runner = target_runner
        self.draft_runner = draft_runner
        self.draft_sampler = draft_sampler
        self.accept = accept
        self.write_draft_kv = write_draft_kv
        self.req_to_token = req_to_token
        self.backend = backend
        self.metrics_reporter = metrics_reporter
        self.rounds = rounds
        self.device = req_to_token.device
        self.draft_count = draft_sampler.gamma
        self.width = self.draft_count + 1
        self.batch_sizes = sorted(target_runner.capture_bs)
        # note (XXXXRT): both runners key their graphs alike and read one set of input buffers, the target's.
        self.verify_outputs = {
            key.size: (key, output)
            for key, output in target_runner.backend._outputs.items()  # noqa: leading-underscore  # SGLang's captured outputs
        }
        max_rows = self.batch_sizes[-1]
        slot_count = req_to_token.shape[0]
        self.slots = RequestState.zeros(slot_count, self.device)
        self.rows = RequestState.zeros(max_rows, self.device)
        self.start_lengths = torch.ones(max_rows, dtype=torch.int64, device=self.device)
        self.start_tokens = torch.zeros_like(self.start_lengths)
        self.top_ks = torch.ones(max_rows, dtype=torch.int32, device=self.device)
        self.block_offsets = torch.arange(self.width, device=self.device)
        self.window_offsets = torch.arange(
            COSYVOICE3_RAS_WINDOW_SIZE, device=self.device
        )
        self.tokens = torch.zeros(
            (max_rows, rounds * self.width), dtype=torch.int64, device=self.device
        )
        self.token_counts = torch.zeros_like(self.start_lengths)
        self.round_counts = torch.zeros(
            (max_rows, rounds), dtype=torch.int64, device=self.device
        )
        # The bursts whose tokens the host has not counted, at most one read late.
        self.uncounted: deque[tuple[list[Req], GenerationBatchResult]] = deque(maxlen=2)
        # The output each slot's request had when a prefill took it, until a burst loads
        # the slot.
        self.prefilled_outputs: list[list[int] | None] = [None] * slot_count
        self.uploads = StagedUploads(staged_size(max_rows), self.device)
        self.captured: dict[tuple[int, SamplingKind], CapturedRound] = {}

    def load_batch(self, rows: int, kind: SamplingKind) -> None:
        """Put the batch in rows, each request from its slot or, when a prefill has just
        sampled its next token, from the staged state and that token."""
        row_slots, starts, integers, reals, recent_tokens = split_staged(
            self.uploads.device_vector, rows
        )
        is_start = starts != LOADED
        start_tokens = self.start_tokens[:rows]
        slots = self.slots
        state = self.rows
        integers = integers.clone()
        # A padding row's block must stay inside its page table row.
        integers[IntegerRow.SEQUENCE_LENGTH] = torch.where(
            row_slots == PADDING_SLOT, 1, self.start_lengths[:rows]
        )
        integers[IntegerRow.LAST_TOKEN] = start_tokens
        state.integers[:, :rows] = torch.where(
            is_start, integers, slots.integers[:, row_slots]
        )
        state.reals[:, :rows] = torch.where(
            is_start, reals.view(torch.float64).float(), slots.reals[:, row_slots]
        )
        slots.reals.index_copy_(1, row_slots, state.reals[:, :rows])
        state.recent_tokens[:rows] = torch.where(
            is_start.unsqueeze(1),
            torch.cat([recent_tokens[:, 1:], start_tokens.unsqueeze(1)], dim=1),
            slots.recent_tokens[row_slots],
        )
        presence = slots.presence[row_slots] & (starts != STARTED).unsqueeze(1)
        state.presence[:rows] = torch.where(
            is_start.unsqueeze(1),
            presence.scatter(1, start_tokens.unsqueeze(1), True),
            presence,
        )
        self.token_counts[:rows] = 0
        self.top_ks[:rows] = state.integers[IntegerRow.TOP_K, :rows]
        sampler = self.draft_sampler
        sampler.repetition_penalties[:rows] = state.reals[
            RealRow.REPETITION_PENALTY, :rows
        ]
        sampler.temperatures[:rows] = state.reals[RealRow.TEMPERATURE, :rows]
        sampler.min_new_tokens[:rows] = state.integers[IntegerRow.MIN_NEW_TOKENS, :rows]
        sampler.greedy[:rows] = state.integers[IntegerRow.TOP_K, :rows] == 1
        self.target_runner.buffers.req_pool_indices[:rows] = row_slots
        self.place_round(rows, kind)

    def place_round(self, rows: int, kind: SamplingKind) -> None:
        """Fill the draft graph's inputs from the rows' state."""
        buffers = self.target_runner.buffers
        state = self.rows
        sequence_lengths = state.integers[IntegerRow.SEQUENCE_LENGTH, :rows]
        output_lengths = state.integers[IntegerRow.OUTPUT_LENGTH, :rows]
        positions = sequence_lengths.unsqueeze(1) + self.block_offsets
        slots = buffers.req_pool_indices[:rows]
        token_count = rows * self.width
        buffers.seq_lens[:rows] = sequence_lengths
        buffers.positions[:token_count] = positions.view(-1)
        buffers.out_cache_loc[:token_count] = self.req_to_token[
            slots.unsqueeze(1), positions
        ].view(-1)
        block_ids = buffers.input_ids[:token_count].view(rows, self.width)
        block_ids.fill_(MASK_TOKEN_ID)
        block_ids[:, 0] = state.integers[IntegerRow.LAST_TOKEN, :rows]
        sampler = self.draft_sampler
        sampler.presence_mask[:rows] = state.presence[:rows]
        sampler.output_lengths[:rows] = output_lengths
        fill_draft_block_noise(
            sampler.exponential_noise[:rows],
            DraftSamplingState(
                presence_mask=sampler.presence_mask[:rows],
                repetition_penalties=sampler.repetition_penalties[:rows],
                output_lengths=output_lengths,
                min_new_tokens=sampler.min_new_tokens[:rows],
                temperatures=sampler.temperatures[:rows],
                greedy=sampler.greedy[:rows],
                seeds=(
                    state.integers[IntegerRow.SEED, :rows] if kind.is_seeded else None
                ),
            ),
        )

    def finish_round(self, rows: int, kind: SamplingKind) -> None:
        """Accept the verified drafts, commit them to the draft's KV and every state, and
        place the next round."""
        buffers = self.target_runner.buffers
        sampler = self.draft_sampler
        state = self.rows
        token_count = rows * self.width
        output: LogitsProcessorOutput = self.verify_outputs[rows][1]
        slots = buffers.req_pool_indices[:rows]
        draft_tokens = sampler.out[: rows * self.draft_count].view(rows, -1).long()
        if kind.is_seeded:
            uniform_noise, exponential_noise = seeded_verify_noise(
                state.integers[IntegerRow.SEED, :rows],
                state.integers[IntegerRow.OUTPUT_LENGTH, :rows],
                draft_count=self.draft_count,
                vocab_size=TOTAL_VOCAB_SIZE,
            )
        else:
            uniform_noise = torch.rand(draft_tokens.shape, device=self.device)
            exponential_noise = torch.empty(
                (rows, TOTAL_VOCAB_SIZE), device=self.device
            ).exponential_()
        accepted, next_tokens = self.accept(
            output.next_token_logits,
            sampler.step_logits[:rows],
            draft_tokens,
            sampler.presence_mask[:rows],
            sampler.repetition_penalties[:rows],
            sampler.output_lengths[:rows],
            sampler.min_new_tokens[:rows],
            sampler.temperatures[:rows],
            sampler.greedy[:rows],
            self.top_ks[:rows],
            state.reals[RealRow.TOP_P, :rows],
            state.recent_tokens[:rows],
            uniform_noise,
            exponential_noise,
            kind.is_top_k_bounded,
        )
        accepted, next_tokens = accepted.long(), next_tokens.long().unsqueeze(1)
        tokens = torch.cat([draft_tokens, next_tokens], dim=1).scatter(
            1, accepted.unsqueeze(1), next_tokens
        )
        # A padding row commits nothing, so it writes no KV and never moves.
        committed = torch.where(slots == PADDING_SLOT, 0, accepted + 1)
        self.write_draft_kv(
            target_hidden=output.hidden_states,
            positions=buffers.positions[:token_count],
            cache_loc_2d=buffers.out_cache_loc[:token_count].view(rows, -1),
            commit_lens=committed.int(),
        )
        # What follows a block's committed tokens is overwritten by the next block.
        token_counts = self.token_counts[:rows]
        self.tokens[:rows].scatter_(
            1, token_counts.unsqueeze(1) + self.block_offsets, tokens
        )
        token_counts += committed
        self.round_counts[:rows] = torch.cat(
            [self.round_counts[:rows, 1:], committed.unsqueeze(1)], dim=1
        )
        state.integers[IntegerRow.SEQUENCE_LENGTH, :rows] += committed
        state.integers[IntegerRow.LAST_TOKEN, :rows] = next_tokens.squeeze(1)
        state.integers[IntegerRow.OUTPUT_LENGTH, :rows] += committed
        history = torch.cat([state.recent_tokens[:rows], tokens], dim=1)
        state.recent_tokens[:rows] = history.gather(
            1, committed.unsqueeze(1) + self.window_offsets
        )
        is_committed = self.block_offsets < committed.unsqueeze(1)
        state.presence[:rows].scatter_(
            1, torch.where(is_committed, tokens, tokens[:, :1]), True
        )
        self.slots.integers.index_copy_(1, slots, state.integers[:, :rows])
        self.slots.recent_tokens.index_copy_(0, slots, state.recent_tokens[:rows])
        self.slots.presence.index_copy_(0, slots, state.presence[:rows])
        self.place_round(rows, kind)

    @torch.no_grad()
    def capture(self) -> None:
        """Largest batch first, so the smaller ones reuse the pool's memory."""
        device_module = torch.get_device_module(self.device)
        pool = self.backend.graph_pool_handle()
        stream = device_module.Stream(device=self.device)
        for rows in reversed(self.batch_sizes):
            for kind in SAMPLING_KINDS:
                self.stage(rows, [])
                graphs: list[ReplayableGraph] = []
                for step in (self.load_batch, self.finish_round):
                    device_module.synchronize(self.device)
                    with device_module.stream(stream):
                        for _ in range(CAPTURE_WARMUP_RUNS):
                            step(rows, kind)
                    device_module.synchronize(self.device)
                    with self.backend.capture(
                        pool=pool, stream=stream, thread_local_errors=True
                    ) as graph:
                        step(rows, kind)
                    graphs.append(graph)
                self.captured[(rows, kind)] = CapturedRound(
                    load=graphs[0], finish=graphs[1]
                )

    def note_prefill(self, requests: Sequence[Req]) -> None:
        """Requests whose next token a prefill is about to sample on the device."""
        for request in requests:
            self.prefilled_outputs[request.kv.req_pool_idx] = list(request.output_ids)

    def stage(self, rows: int, requests: Sequence[Req]) -> None:
        """Upload the batch's slots and what the host knows of its new requests."""
        size = staged_size(rows)
        staged = self.uploads.next_host_vector()[:size]
        staged[:] = 0
        row_slots, starts, integers, reals, recent_tokens = (
            part.numpy() for part in split_staged(torch.from_numpy(staged), rows)
        )
        reals = reals.view(np.float64)
        # A padding row starts greedy with neutral parameters.
        starts[:] = STARTED
        integers[IntegerRow.TOP_K] = 1
        reals[:] = 1.0
        for row, request in enumerate(requests):
            slot = request.kv.req_pool_idx
            row_slots[row] = slot
            output_ids = self.prefilled_outputs[slot]
            if output_ids is None:
                starts[row] = LOADED
                continue
            else:
                self.prefilled_outputs[slot] = None
            if output_ids:
                starts[row] = RESTARTED
                self.hold_presence(slot, output_ids)
            else:
                pass
            values = request.sampling_params
            seed = (
                # note (YifanLi3): as in plain decode, an unseeded request in a seeded batch hashes its id.
                derive_sampling_seed("sglang-omni-unseeded-row", request.rid)
                if values.sampling_seed is None
                else values.sampling_seed
            )
            integers[IntegerRow.OUTPUT_LENGTH, row] = len(output_ids) + 1
            integers[IntegerRow.MIN_NEW_TOKENS, row] = values.min_new_tokens
            integers[IntegerRow.SEED, row] = seed & SAMPLING_SEED_MASK
            integers[IntegerRow.TOP_K, row] = min(values.top_k, TOTAL_VOCAB_SIZE)
            is_filtered = values.top_p < 1.0 or values.top_k < TOTAL_VOCAB_SIZE
            reals[RealRow.REPETITION_PENALTY, row] = values.repetition_penalty
            reals[RealRow.TEMPERATURE, row] = values.temperature
            # The stage samples the full softmax when a request filters no tokens.
            reals[RealRow.TOP_P, row] = values.top_p if is_filtered else np.inf
            recent_tokens[row] = recent_token_window(output_ids)
        self.uploads.upload(size)

    def hold_presence(self, slot: int, output_ids: list[int]) -> None:
        presence = self.slots.presence[slot]
        presence.fill_(False)
        presence.index_fill_(
            0,
            torch.tensor(output_ids, pin_memory=True).to(
                self.device, non_blocking=True
            ),
            True,
        )

    @torch.no_grad()
    def run(self, batch: ScheduleBatch) -> GenerationBatchResult:
        """A burst over the batch, each request's tokens as one accepted run."""
        requests = batch.reqs
        count = len(requests)
        rows = self.batch_sizes[bisect.bisect_left(self.batch_sizes, count)]
        self.start_lengths[:count].copy_(batch.seq_lens)
        self.start_tokens[:count].copy_(batch.spec_info.bonus_tokens.view(-1))
        self.stage(rows, requests)
        captured = self.captured[(rows, SamplingKind.of(requests))]
        graph_key = self.verify_outputs[rows][0]
        # The first column keeps each row's last token.
        verify_drafts = self.target_runner.buffers.input_ids[: rows * self.width].view(
            rows, self.width
        )[:, 1:]
        drafts = self.draft_sampler.out[: rows * self.draft_count].view(rows, -1)
        captured.load.replay()
        for _ in range(self.rounds):
            self.draft_runner.backend.replay(graph_key, None)
            verify_drafts.copy_(drafts)
            self.target_runner.backend.replay(graph_key, None)
            captured.finish.replay()
        # note (XXXXRT): the next burst rewrites these buffers, maybe before the host copy runs, so the result owns its tensors.
        integers = self.rows.integers[:, :count].clone()
        # The counts of each round follow a request's tokens, past the accepted ones.
        output = torch.cat([self.tokens[:count], self.round_counts[:count]], dim=1)
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=output.view(-1),
            accept_lens=self.token_counts[:count].int(),
            can_run_cuda_graph=True,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=integers[IntegerRow.LAST_TOKEN],
                new_seq_lens=integers[IntegerRow.SEQUENCE_LENGTH],
            ),
            speculative_num_draft_tokens=self.width,
            speculative_output_stride=output.shape[1],
            num_non_draft_tokens_per_req=self.rounds,
            new_seq_lens=integers[IntegerRow.SEQUENCE_LENGTH],
        )
        self.uncounted.append((list(requests), result))
        return result

    def count_rounds(self, correct_drafts: list[int]) -> None:
        """Record the burst the host is reading in its requests' statistics, all but each
        one's last round, whose count is left in correct_drafts: SGLang records the
        result as one verify. A request's last round is the one that ends it."""
        requests, result = self.uncounted.popleft()
        # The server's counters take the tokens of every row and round.
        self.metrics_reporter.spec_num_forward_ct += (self.rounds - 1) * len(requests)
        output = result.next_token_ids.view(len(requests), -1).tolist()
        for row, (request, values) in enumerate(zip(requests, output, strict=True)):
            if request.finished():
                continue
            else:
                pass
            remaining = request.sampling_params.max_new_tokens - len(request.output_ids)
            start = 0
            rounds: list[int] = []
            for count in values[-self.rounds :]:
                rounds.append(count - 1)
                tokens = values[start : start + count]
                start += count
                if start >= remaining or max(tokens) >= VOCAB_SIZE:
                    break
                else:
                    pass
            *earlier, correct_drafts[row] = rounds
            request.spec_verify_ct += len(earlier)
            request.spec_num_correct_drafts += sum(earlier)
            for count in earlier:
                request.update_spec_correct_drafts_histogram(count)
