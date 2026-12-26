# SPDX-License-Identifier: Apache-2.0
"""Decode bursts against rounds whose state the host rebuilds every time."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.fun_cosyvoice3.decode_burst import DecodeBurstRunner, IntegerRow
from sglang_omni.models.fun_cosyvoice3.dspark_draft import fill_draft_block_noise
from sglang_omni.models.fun_cosyvoice3.dspark_sampling import (
    DraftSamplingState,
    exact_accept,
    recent_token_window,
    sample_draft_block,
)
from sglang_omni.models.fun_cosyvoice3.sglang_model import TOTAL_VOCAB_SIZE, VOCAB_SIZE
from sglang_omni.platforms import current_platform
from sglang_omni.sampling.seed import SAMPLING_SEED_MASK, derive_sampling_seed
from sglang_omni.sampling.speculative_noise import seeded_verify_noise

pytestmark = [
    pytest.mark.accelerator,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]
DRAFTS = 7
WIDTH = DRAFTS + 1
ROUNDS = 3
MAX_ROWS = 4
ROW_WIDTH = 512


class TableModel:
    """Logits fixed by a position's token and place, as a decoder's are by its history."""

    def __init__(self, seed: int) -> None:
        generator = torch.Generator("cuda").manual_seed(seed)
        self.by_token, self.by_place = (
            torch.randn(count, TOTAL_VOCAB_SIZE, device="cuda", generator=generator) * 3
            for count in (TOTAL_VOCAB_SIZE, 64)
        )

    def __call__(self, tokens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.by_token[tokens] + self.by_place[positions % 64]


MODELS: dict[str, TableModel] = {}


@pytest.fixture(scope="module", autouse=True)
def table_models() -> Iterator[None]:
    # note (XXXXRT): Every pytest process imports this module, so building the models
    # at import would hold 700 MiB of GPU memory during other modules' tests.
    MODELS.update(target=TableModel(1), draft=TableModel(2))
    yield
    MODELS.clear()
    torch.cuda.empty_cache()


def draw_drafts(
    last_tokens: torch.Tensor,
    sequence_lengths: torch.Tensor,
    noise: torch.Tensor,
    state: DraftSamplingState,
) -> tuple[torch.Tensor, torch.Tensor]:
    places = sequence_lengths.unsqueeze(1) + torch.arange(DRAFTS, device="cuda")
    markov = torch.zeros(TOTAL_VOCAB_SIZE, 1, device="cuda")
    return sample_draft_block(
        MODELS["draft"](last_tokens.unsqueeze(1).expand_as(places), places),
        last_tokens,
        noise,
        markov,
        markov,
        state.presence_mask,
        state.repetition_penalties,
        state.output_lengths,
        state.min_new_tokens,
        state.temperatures,
        state.greedy,
    )


def make_burst(committed_places: torch.Tensor) -> DecodeBurstRunner:
    """A runner over eager stand-ins for SGLang's graphs. Its draft KV write leaves every
    committed position's place at its KV location."""

    def zeros(*shape: int, dtype: torch.dtype = torch.int64) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device="cuda")

    buffers = SimpleNamespace(
        input_ids=zeros(MAX_ROWS * WIDTH),
        positions=zeros(MAX_ROWS * WIDTH),
        out_cache_loc=zeros(MAX_ROWS * WIDTH),
        req_pool_indices=zeros(MAX_ROWS),
        seq_lens=zeros(MAX_ROWS),
    )
    sampler = SimpleNamespace(
        gamma=DRAFTS,
        out=zeros(MAX_ROWS * DRAFTS),
        step_logits=zeros(MAX_ROWS, DRAFTS, TOTAL_VOCAB_SIZE, dtype=torch.float32),
        exponential_noise=zeros(
            MAX_ROWS, DRAFTS, TOTAL_VOCAB_SIZE, dtype=torch.float32
        ),
        presence_mask=zeros(MAX_ROWS, TOTAL_VOCAB_SIZE, dtype=torch.bool),
        repetition_penalties=zeros(MAX_ROWS, dtype=torch.float32),
        output_lengths=zeros(MAX_ROWS),
        min_new_tokens=zeros(MAX_ROWS),
        temperatures=zeros(MAX_ROWS, dtype=torch.float32),
        greedy=zeros(MAX_ROWS, dtype=torch.bool),
        seeds=None,
    )
    outputs = {
        ShapeKey(size=rows): SimpleNamespace(
            next_token_logits=zeros(
                rows * WIDTH, TOTAL_VOCAB_SIZE, dtype=torch.float32
            ),
            hidden_states=zeros(rows * WIDTH, 1),
        )
        for rows in (1, 2, MAX_ROWS)
    }

    def replay_draft(key: ShapeKey, batch: None) -> None:
        rows = key.size
        state = SimpleNamespace(
            **{
                name: value[:rows]
                for name, value in vars(sampler).items()
                if isinstance(value, torch.Tensor)
            }
        )
        tokens, logits = draw_drafts(
            buffers.input_ids[: rows * WIDTH].view(rows, WIDTH)[:, 0],
            buffers.seq_lens[:rows],
            state.exponential_noise,
            state,
        )
        sampler.out[: rows * DRAFTS] = tokens.view(-1)
        sampler.step_logits[:rows] = logits

    def replay_verify(key: ShapeKey, batch: None) -> None:
        output = outputs[key]
        count = key.size * WIDTH
        output.next_token_logits.copy_(
            MODELS["target"](buffers.input_ids[:count], buffers.positions[:count])
        )

    def write_draft_kv(
        *,
        target_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        is_committed = torch.arange(WIDTH, device="cuda") < commit_lens.unsqueeze(1)
        places = torch.where(
            is_committed.view(-1), positions, committed_places[cache_loc_2d.view(-1)]
        )
        committed_places.index_copy_(0, cache_loc_2d.view(-1), places)

    req_to_token = torch.arange((MAX_ROWS + 1) * ROW_WIDTH, device="cuda").int()
    req_to_token[:ROW_WIDTH] = 0
    backend = current_platform.get_device_graph_backend(torch.device("cuda:0"))
    assert backend is not None
    metrics_reporter = object.__new__(SchedulerMetricsReporter)
    metrics_reporter.reset_metrics()
    burst = DecodeBurstRunner(
        target_runner=SimpleNamespace(
            capture_bs=[1, 2, MAX_ROWS],
            buffers=buffers,
            backend=SimpleNamespace(_outputs=outputs, replay=replay_verify),
        ),
        draft_runner=SimpleNamespace(backend=SimpleNamespace(replay=replay_draft)),
        draft_sampler=sampler,
        accept=exact_accept,
        write_draft_kv=write_draft_kv,
        req_to_token=req_to_token.view(MAX_ROWS + 1, ROW_WIDTH),
        backend=backend,
        metrics_reporter=metrics_reporter,
        rounds=ROUNDS,
    )
    burst.capture()
    return burst


def make_request(
    name: str,
    slot: int,
    *,
    prompt: int,
    output_ids: list[int],
    seed: int | None = None,
    top_k: int = 25,
    top_p: float = 0.8,
    temperature: float = 1.0,
) -> SimpleNamespace:
    """A request whose last output token its prefill sampled."""
    histogram: list[int] = []
    return SimpleNamespace(
        rid=name,
        prompt=prompt,
        output_ids=output_ids,
        kv=SimpleNamespace(req_pool_idx=slot),
        finished=lambda: False,
        spec_verify_ct=0,
        spec_num_correct_drafts=0,
        histogram=histogram,
        update_spec_correct_drafts_histogram=histogram.append,
        sampling_params=SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=1.2,
            min_new_tokens=9,
            max_new_tokens=256,
            sampling_seed=seed,
        ),
    )


def start(burst: DecodeBurstRunner, *requests: SimpleNamespace) -> None:
    burst.note_prefill(
        [
            SimpleNamespace(kv=request.kv, output_ids=request.output_ids[:-1])
            for request in requests
        ]
    )


def launch(
    burst: DecodeBurstRunner, requests: list[SimpleNamespace]
) -> SimpleNamespace:
    def column(values: list[int]) -> torch.Tensor:
        return torch.tensor(values, device="cuda")

    return burst.run(
        SimpleNamespace(
            reqs=requests,
            seq_lens=column(
                [request.prompt + len(request.output_ids) - 1 for request in requests]
            ),
            spec_info=SimpleNamespace(
                bonus_tokens=column([request.output_ids[-1] for request in requests])
            ),
        )
    )


def read(
    burst: DecodeBurstRunner, requests: list[SimpleNamespace], result: SimpleNamespace
) -> list[list[int]]:
    """The result's tokens, its verifies recorded as SGLang records them."""
    counts = result.accept_lens.tolist()
    correct_drafts = [count - result.num_non_draft_tokens_per_req for count in counts]
    correct_draft_count = sum(correct_drafts)
    burst.count_rounds(correct_drafts)
    burst.metrics_reporter.update_spec_metrics(
        len(requests), correct_draft_count, num_accept_tokens=sum(counts)
    )
    for request, count in zip(requests, correct_drafts, strict=True):
        request.spec_verify_ct += 1
        request.spec_num_correct_drafts += count
        request.histogram.append(count)
    rows = result.next_token_ids.view(len(counts), result.speculative_output_stride)
    return [row[:count] for row, count in zip(rows.tolist(), counts, strict=True)]


def host_round(request: SimpleNamespace, output_ids: list[int]) -> list[int]:
    """One round of a seeded batch for a request alone, from its host output."""

    def one(value: float, dtype: torch.dtype) -> torch.Tensor:
        return torch.tensor([value], dtype=dtype, device="cuda")

    values = request.sampling_params
    seed = (
        derive_sampling_seed("sglang-omni-unseeded-row", request.rid)
        if values.sampling_seed is None
        else values.sampling_seed
    )
    presence = torch.zeros(1, TOTAL_VOCAB_SIZE, dtype=torch.bool, device="cuda")
    presence[0, output_ids] = True
    state = DraftSamplingState(
        presence_mask=presence,
        repetition_penalties=one(values.repetition_penalty, torch.float32),
        output_lengths=one(len(output_ids), torch.int64),
        min_new_tokens=one(values.min_new_tokens, torch.int64),
        temperatures=one(values.temperature, torch.float32),
        greedy=one(values.top_k == 1, torch.bool),
        seeds=one(seed & SAMPLING_SEED_MASK, torch.int64),
    )
    noise = torch.empty(1, DRAFTS, TOTAL_VOCAB_SIZE, device="cuda")
    fill_draft_block_noise(noise, state)
    length = one(request.prompt + len(output_ids) - 1, torch.int64)
    drafts, draft_logits = draw_drafts(
        one(output_ids[-1], torch.int64), length, noise, state
    )
    block = torch.cat([one(output_ids[-1], torch.int64), drafts[0]])
    accepted, next_token = exact_accept(
        MODELS["target"](block, length + torch.arange(WIDTH, device="cuda")),
        draft_logits,
        drafts,
        presence,
        state.repetition_penalties,
        state.output_lengths,
        state.min_new_tokens,
        state.temperatures,
        state.greedy,
        one(min(values.top_k, TOTAL_VOCAB_SIZE), torch.int32),
        one(values.top_p, torch.float32),
        torch.tensor([recent_token_window(output_ids)], device="cuda"),
        *seeded_verify_noise(
            state.seeds,
            state.output_lengths,
            draft_count=DRAFTS,
            vocab_size=TOTAL_VOCAB_SIZE,
        ),
        False,
    )
    return drafts[0, : int(accepted)].tolist() + [int(next_token)]


@torch.no_grad()
def test_bursts_decode_what_rounds_with_a_host_step_between_them_decode() -> None:
    """Requests that join, change rows, take a used slot with output of their own, and
    whose next burst launches before the host has read the last."""
    committed_places = torch.full(((MAX_ROWS + 1) * ROW_WIDTH,), -1, device="cuda")
    burst = make_burst(committed_places)
    committed_places.fill_(-1)
    first = make_request("first", 2, prompt=11, output_ids=[17], seed=3)
    second = make_request("second", 4, prompt=40, output_ids=[4000], top_k=1)
    third = make_request("third", 1, prompt=23, output_ids=[5], seed=8, top_k=300)
    fourth = make_request(
        "fourth", 2, prompt=9, output_ids=list(range(60, 73)), seed=3, temperature=0.6
    )
    for joining, batch, launches in (
        ([first, second], [first, second], 1),
        ([third], [second, third, first], 2),
        ([fourth], [fourth, third], 1),
        ([], [third], 2),
    ):
        start(burst, *joining)
        held = [list(request.output_ids) for request in batch]
        launched = [launch(burst, batch) for _ in range(launches)]
        results = [read(burst, batch, result) for result in launched]
        for row, (request, output_ids) in enumerate(zip(batch, held, strict=True)):
            correct_drafts = []
            for tokens in (result[row] for result in results):
                expected: list[int] = []
                for _ in range(ROUNDS):
                    committed = host_round(request, output_ids + expected)
                    # A round after a stop token is not one of the request's.
                    if all(token < VOCAB_SIZE for token in expected):
                        correct_drafts.append(len(committed) - 1)
                    else:
                        pass
                    expected += committed
                assert tokens == expected, (request.rid, len(output_ids))
                output_ids += tokens
            assert request.histogram[-len(correct_drafts) :] == correct_drafts
            assert request.spec_num_correct_drafts == sum(request.histogram)
            assert request.spec_verify_ct == len(request.histogram)
            request.output_ids.extend(output_ids[len(request.output_ids) :])
            begin = request.prompt + len(request.output_ids) - 1
            slot = request.kv.req_pool_idx * ROW_WIDTH
            places = committed_places[slot : slot + ROW_WIDTH].tolist()
            solved = begin - sum(len(result[row]) for result in results)
            assert places[solved:begin] == list(range(solved, begin))
    assert committed_places[0] == -1


@pytest.mark.parametrize("top_k", [25, 300])
@torch.no_grad()
def test_unseeded_bursts_leave_the_state_their_tokens_imply(top_k: int) -> None:
    burst = make_burst(torch.zeros((MAX_ROWS + 1) * ROW_WIDTH, device="cuda").long())
    requests = [
        make_request(str(slot), slot, prompt=slot, output_ids=[slot], top_k=top_k)
        for slot in (3, 1, 4)
    ]
    start(burst, *requests)
    draws = set()
    for _ in range(3):
        result = launch(burst, requests)
        for request, tokens in zip(
            requests, read(burst, requests, result), strict=True
        ):
            assert ROUNDS <= len(tokens) <= ROUNDS * WIDTH
            request.output_ids.extend(tokens)
            draws.add(tuple(tokens))
        assert result.new_seq_lens.tolist() == [
            request.prompt + len(request.output_ids) - 1 for request in requests
        ]
        assert result.next_draft_input.bonus_tokens.tolist() == [
            request.output_ids[-1] for request in requests
        ]
    assert len(draws) == 9
    for request in requests:
        slot = request.kv.req_pool_idx
        assert burst.slots.recent_tokens[slot].tolist() == recent_token_window(
            request.output_ids
        )
        assert set(burst.slots.presence[slot].nonzero().view(-1).tolist()) == set(
            request.output_ids
        )
        assert burst.slots.integers[IntegerRow.OUTPUT_LENGTH, slot] == len(
            request.output_ids
        )


@torch.no_grad()
def test_the_servers_statistics_count_every_round_of_a_burst() -> None:
    burst = make_burst(torch.zeros((MAX_ROWS + 1) * ROW_WIDTH, device="cuda").long())
    requests = [
        make_request(str(slot), slot, prompt=slot, output_ids=[slot]) for slot in (1, 2)
    ]
    start(burst, *requests)
    launched = [launch(burst, requests) for _ in range(2)]
    tokens = [read(burst, requests, result) for result in launched]

    reporter = burst.metrics_reporter
    assert reporter.spec_num_forward_ct == 2 * ROUNDS * len(requests)
    assert reporter.spec_num_accept_tokens == sum(
        len(row) for result in tokens for row in result
    )
    # Each verify commits its accepted drafts and one token of its own.
    assert (
        reporter.spec_num_accept_tokens - reporter.spec_num_correct_drafts
        == reporter.spec_num_forward_ct
    )


@pytest.mark.parametrize(
    ("counts", "stop_at", "max_new_tokens", "recorded"),
    [
        ([3, 2, 5], None, 256, [2, 1, 4]),
        ([3, 2, 5], 1, 256, [2]),
        ([3, 2, 5], 4, 256, [2, 1]),
        ([3, 2, 5], None, 14, [2, 1]),
    ],
)
@torch.no_grad()
def test_a_requests_statistics_end_with_the_round_that_ends_it(
    counts: list[int], stop_at: int | None, max_new_tokens: int, recorded: list[int]
) -> None:
    burst = make_burst(torch.zeros((MAX_ROWS + 1) * ROW_WIDTH, device="cuda").long())
    live, finished = (
        make_request(name, 1, prompt=4, output_ids=[7] * 9) for name in ("live", "done")
    )
    live.sampling_params.max_new_tokens = max_new_tokens
    finished.finished = lambda: True
    tokens = [1] * (ROUNDS * WIDTH)
    if stop_at is not None:
        tokens[stop_at] = VOCAB_SIZE
    else:
        pass
    burst.uncounted.append(
        (
            [live, finished],
            SimpleNamespace(next_token_ids=torch.tensor([tokens + counts] * 2)),
        )
    )
    correct_drafts = [sum(counts) - ROUNDS] * 2
    burst.count_rounds(correct_drafts)
    *earlier, last = recorded
    assert live.histogram == earlier and correct_drafts[0] == last
    assert live.spec_verify_ct == len(earlier)
    assert live.spec_num_correct_drafts == sum(earlier)
    assert finished.spec_verify_ct == 0 and finished.histogram == []
