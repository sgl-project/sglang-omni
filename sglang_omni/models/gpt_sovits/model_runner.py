# SPDX-License-Identifier: Apache-2.0
"""GPT-SoVITS text-to-semantic runner: prompt embeddings for prefill, then the GPT-SoVITS sampler and stop rule at every step.

Each request's sampling state lives on the GPU in its request-pool row (the semantic ids it has seen, its generated count, its knobs), written at prefill and advanced after each draw.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import partial
from itertools import product
from typing import Protocol

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.sampler import multinomial_with_seed
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.gpt_sovits.cutedsl.runtime import (
    HAS_CUTE_DSL,
    MAX_DECODE_ROWS,
    supports_cute_dsl,
)
from sglang_omni.models.gpt_sovits.decode_kernels import (
    CUTE_BURSTS,
    DECODE_BURST_STEPS,
    HAS_TRITON_GDC,
    MAX_GDC_ROWS,
    MAX_GEMV_ROWS,
    SPLITK_DOWN_SPLITS,
    SPLITK_OUT_SPLITS,
    TRITON_BURSTS,
    advance_burst_decode,
    batched_decode_projection,
    decode_attention,
    decode_projection,
    embed_decode_fused,
    normalized_projection,
    prepare_burst_decode,
    splitk_residual_norm,
    supports_fused_attention,
    supports_pdl,
    warm_burst_decode_kernels,
    write_prefix_attention,
)
from sglang_omni.models.gpt_sovits.payload_types import TextToSemanticState
from sglang_omni.models.gpt_sovits.sglang_model import GPTSoVITSTextToSemanticModel
from sglang_omni.models.gpt_sovits.top_k import SEMANTIC_VOCAB_SIZE, draw_top_k
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerOutput, SchedulerRequest

if HAS_CUTE_DSL:
    from sglang_omni.models.gpt_sovits.cutedsl.decode_steps import (
        DecodeSteps,
        SamplerState,
    )
    from sglang_omni.models.gpt_sovits.cutedsl.prompt import FEATURES
    from sglang_omni.models.gpt_sovits.cutedsl.prompt_steps import (
        PromptRow,
        PromptSteps,
    )
else:
    pass

# note (XXXXRT666): temperatures are floored at this so a zero temperature still divides
MIN_TEMPERATURE = 1e-5
REPETITION_PENALTY_ROW = 0
TOP_P_ROW = 1
TEMPERATURE_ROW = 2
SAMPLING_KNOB_ROWS = 3
# note (XXXXRT666): dynamic shapes still specialize a batch of one, so warming 1 and 2 covers every batch size
SAMPLER_WARMUP_REQUEST_COUNTS = (1, 2)
SAMPLER_WARMUP_TOP_K = 15
# note (XXXXRT666): a compiled int argument of 1 specializes and recompiles, so the top-k pass keeps at least two values; each row still cuts at its own top_k
MIN_TOP_K_WIDTH = 2
# note (XXXXRT666): each captured sampler graph is warmed this many times on its capture stream first, which compiles the sampler for its batch size
SAMPLER_GRAPH_WARMUP_RUNS = 2
# note (XXXXRT666): Independent WAV refills usually bring six rows, and document refills often exceed eight.
PREFILL_ROW_CAPACITIES = (1, 2, 4, 6, 8, 12)
# note (XXXXRT666): typical split prompts fit 320 tokens. An eight-row prefill on H200 took 4.82 ms at 320 versus 5.48 ms at 384.
PREFILL_TOKEN_CAPACITIES = (320, 384)


class CapturedPass(Protocol):
    """A pass over the first batch_size rows of the runner's fixed buffers."""

    def __call__(self, batch_size: int) -> None: ...


@dataclass
class GPTSoVITSRequestData(SGLangARRequestData):
    """SGLang state of one sentence. The first row carries its siblings until admission."""

    text_to_semantic: TextToSemanticState | None = None
    other_sentences: tuple[GPTSoVITSRequestData, ...] = ()


def semantic_probabilities(
    logits: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    max_top_k: int,
    applies_top_p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The draw distribution [requests, vocab] and the argmax [requests] of the penalized logits, which stops a request on EOS.

    In order: repetition penalty over every seen semantic id, top-p on the penalized logits, temperature, top-k with ties kept, softmax. EOS stays drawable from the first step.
    """
    repetition_penalties = sampling_knobs[REPETITION_PENALTY_ROW, :, None]
    penalized = torch.where(
        logits < 0, logits * repetition_penalties, logits / repetition_penalties
    )
    logits = torch.where(seen_semantic_ids, penalized, logits)
    penalized_argmax = logits.argmax(dim=-1)
    if applies_top_p:
        top_ps = sampling_knobs[TOP_P_ROW, :, None]
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probabilities = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        sorted_removed = (cumulative_probabilities > top_ps) & (top_ps < 1.0)
        sorted_removed[:, 0] = False
        removed = sorted_removed.scatter(1, sorted_indices, sorted_removed)
        logits = logits.masked_fill(removed, float("-inf"))
    else:
        pass
    logits = logits / sampling_knobs[TEMPERATURE_ROW, :, None]
    top_values = logits.topk(min(max_top_k, logits.shape[1]), dim=-1).values
    pivots = top_values.gather(1, (top_ks.clamp(max=top_values.shape[1]) - 1)[:, None])
    logits = logits.masked_fill(logits < pivots, float("-inf"))
    return logits.softmax(dim=-1), penalized_argmax


def pool_row_semantic_probabilities(
    logits: torch.Tensor,
    pool_rows: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    max_top_k: int,
    applies_top_p: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """semantic_probabilities of the requests in pool_rows, reading their rows of the per-pool-row sampling state."""
    return semantic_probabilities(
        logits,
        seen_semantic_ids[pool_rows],
        sampling_knobs[:, pool_rows],
        top_ks[pool_rows],
        max_top_k=max_top_k,
        applies_top_p=applies_top_p,
    )


def sorted_semantic_probabilities(
    logits: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """semantic_probabilities with no per-batch choice, so one captured graph serves every request mix.

    The top-p sort is always taken (a top_p of 1 keeps every id) and gives each row's top-k pivot too: the top_k-th largest penalized logit, compared before temperature, which keeps the same ids except where dividing by a temperature other than 1 rounds a smaller logit onto the pivot.
    """
    repetition_penalties = sampling_knobs[REPETITION_PENALTY_ROW, :, None]
    penalized = torch.where(
        logits < 0, logits * repetition_penalties, logits / repetition_penalties
    )
    logits = torch.where(seen_semantic_ids, penalized, logits)
    penalized_argmax = logits.argmax(dim=-1)
    top_ps = sampling_knobs[TOP_P_ROW, :, None]
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probabilities = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    sorted_removed = (cumulative_probabilities > top_ps) & (top_ps < 1.0)
    sorted_removed[:, 0] = False
    removed = sorted_removed.scatter(1, sorted_indices, sorted_removed)
    pivots = sorted_logits.gather(1, (top_ks.clamp(max=logits.shape[1]) - 1)[:, None])
    logits = logits.masked_fill(removed | (logits < pivots), float("-inf"))
    logits = logits / sampling_knobs[TEMPERATURE_ROW, :, None]
    return logits.softmax(dim=-1), penalized_argmax


def pool_row_sorted_semantic_probabilities(
    logits: torch.Tensor,
    pool_rows: torch.Tensor,
    seen_semantic_ids: torch.Tensor,
    sampling_knobs: torch.Tensor,
    top_ks: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """sorted_semantic_probabilities of the requests in pool_rows, reading their rows of the per-pool-row sampling state."""
    return sorted_semantic_probabilities(
        logits,
        seen_semantic_ids[pool_rows],
        sampling_knobs[:, pool_rows],
        top_ks[pool_rows],
    )


def prefill_rows(
    model: GPTSoVITSTextToSemanticModel,
    kv_pool: MHATokenToKVPool,
    hidden: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    phones: torch.Tensor,
    capacity: int,
) -> torch.Tensor:
    """Run independent prefixes, keeping just the logits that start each semantic continuation."""
    attended = torch.zeros_like(hidden)
    for index, layer in enumerate(model.layers):
        write_prefix_attention(
            layer.qkv_projection(hidden),
            kv_pool.get_key_buffer(index),
            kv_pool.get_value_buffer(index),
            slots,
            starts,
            lengths,
            phones,
            attended,
            capacity,
        )
        hidden = layer.close_block(hidden, attended)
    return model.compute_logits(hidden[starts + (lengths - 1).clamp_min(0)])


class PrefillGraph:
    """Replay full prefix attention while writing only each sentence's actual tokens to its own KV slots."""

    @torch.no_grad()
    def __init__(
        self,
        model: GPTSoVITSTextToSemanticModel,
        kv_pool: MHATokenToKVPool,
        rows: int,
        token_capacity: int,
        stream: torch.cuda.Stream,
        pool: tuple[int, int],
    ) -> None:
        config = model.config
        device = model.position_table.device
        self.embeddings = model.position_table.new_zeros(
            rows, token_capacity, config.hidden_size
        )
        self.locations = torch.zeros(
            rows, token_capacity, dtype=torch.int64, device=device
        )
        self.counts = torch.zeros(2, rows, dtype=torch.int32, device=device)
        self.starts = (
            torch.arange(rows, dtype=torch.int32, device=device) * token_capacity
        )

        def prefill() -> torch.Tensor:
            lengths, phones = self.counts.unbind()
            return prefill_rows(
                model,
                kv_pool,
                self.embeddings.flatten(0, 1),
                self.locations,
                self.starts,
                lengths,
                phones,
                token_capacity,
            )

        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            prefill()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.graph, stream=stream, pool=pool, capture_error_mode="thread_local"
        ):
            self.logits = prefill()

    def replay(
        self,
        embeddings: list[torch.Tensor],
        phone_counts: list[int],
        sequence_lengths: list[int],
        kv_locations: torch.Tensor,
    ) -> torch.Tensor:
        unused = self.embeddings.shape[0] - len(embeddings)
        # note (XXXXRT666): zero lengths keep unused rows from writing stale locations left by the previous replay.
        counts = torch.tensor(
            [sequence_lengths + [0] * unused, phone_counts + [0] * unused],
            dtype=torch.int32,
            device="cpu",
        )
        self.counts.copy_(counts, non_blocking=True)
        for row, (hidden, slots) in enumerate(
            zip(embeddings, kv_locations.split(sequence_lengths), strict=True)
        ):
            self.embeddings[row, : hidden.shape[0]].copy_(hidden)
            self.locations[row, : slots.numel()].copy_(slots)
        self.graph.replay()
        return self.logits[: len(embeddings)].clone()


class GPTSoVITSModelRunner(ModelRunner[GPTSoVITSRequestData]):
    """Prefill composes phone and semantic embeddings; every step draws with the GPT-SoVITS sampler on the GPU."""

    def __init__(
        self,
        model_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        model: GPTSoVITSTextToSemanticModel,
        compile_sampler: bool,
        sampler_graph_batch_sizes: tuple[int, ...],
    ) -> None:
        super().__init__(model_worker, output_processor)
        self.text_to_semantic_model = model
        config = model.config
        self.eos_token_id = config.eos_token_id
        device = model.position_table.device
        # note (XXXXRT666): one row past the request pool is scratch; padded rows of a captured sampler batch read and advance it
        self.scratch_pool_row = model.request_phone_counts.shape[0]
        pool_row_count = self.scratch_pool_row + 1
        self.seen_semantic_ids = torch.zeros(
            (pool_row_count, config.vocab_size), dtype=torch.bool, device=device
        )
        self.seeded_rows = torch.zeros(pool_row_count, dtype=torch.bool, device=device)
        self.generated_counts = torch.zeros(
            pool_row_count, dtype=torch.int64, device=device
        )
        self.max_new_tokens = torch.zeros(
            pool_row_count, dtype=torch.int64, device=device
        )
        self.row_finished = torch.zeros(
            pool_row_count, dtype=torch.uint8, device=device
        )
        # note (XXXXRT666): initialized with a random offset so unseeded in-kernel draws stay stochastic across server restarts.
        self.unseeded_rng_counter = torch.randint(
            1, 1 << 31, (1,), dtype=torch.int64, device=device
        )
        self.use_pdl = supports_pdl(device)
        self.last_burst_steps = 1
        self.sampling_knobs = torch.ones(
            (SAMPLING_KNOB_ROWS, pool_row_count), dtype=torch.float32, device=device
        )
        self.top_ks = torch.ones(pool_row_count, dtype=torch.int64, device=device)
        self.seeds = torch.zeros(pool_row_count, dtype=torch.int64, device=device)
        self.row_increments = torch.ones(
            pool_row_count, dtype=torch.int64, device=device
        )
        self.seen_marker = torch.ones((), dtype=torch.bool, device=device)
        self.sampler_graph_batch_sizes = tuple(sorted(sampler_graph_batch_sizes))
        self.sampler_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.top_k_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.decode_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.burst_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.prefill_graphs: dict[tuple[int, int], PrefillGraph] = {}
        self.uses_cute_steps = (
            compile_sampler
            and bool(self.sampler_graph_batch_sizes)
            and config.vocab_size == SEMANTIC_VOCAB_SIZE
            and supports_cute_dsl(device)
            # note (XXXXRT666): the prefill kernels have the width of the released BERT features built in.
            and config.bert_feature_size == FEATURES
        )
        self.prompt_steps: PromptSteps | None = None
        self.prefill_pool: MHATokenToKVPool | None = None
        kv_pool = model_worker.model_runner.token_to_kv_pool
        # note (XXXXRT666): decode_norm is installed only for NVIDIA FP16 with model graphs enabled. The prefix writer requires the standard NHD pool.
        if (
            model.decode_norm is not None
            and isinstance(kv_pool, MHATokenToKVPool)
            and kv_pool.kv_cache_layout == "nhd"
            and kv_pool.dtype == torch.float16
            and supports_fused_attention(config, model_worker.model_runner.attn_backend)
        ):
            self.prefill_pool = kv_pool
            if not self.uses_cute_steps:
                capture_stream = torch.cuda.Stream(device=device)
                pool = torch.cuda.graph_pool_handle()
                self.prefill_graphs = {
                    (rows, tokens): PrefillGraph(
                        model, kv_pool, rows, tokens, capture_stream, pool
                    )
                    for rows in reversed(PREFILL_ROW_CAPACITIES)
                    for tokens in reversed(PREFILL_TOKEN_CAPACITIES)
                }
            else:
                pass
        else:
            pass
        if self.sampler_graph_batch_sizes:
            self.draw_distribution = pool_row_semantic_probabilities
            self.sorted_draw_distribution = (
                torch.compile(pool_row_sorted_semantic_probabilities, dynamic=True)
                if compile_sampler
                else pool_row_sorted_semantic_probabilities
            )
            self.capture_sampler_graphs(config.vocab_size, device, compile_sampler)
        else:
            # note (XXXXRT666): the eager distribution is about 25 small launches a step, which leaves the GPU waiting on the host
            self.draw_distribution = (
                torch.compile(pool_row_semantic_probabilities, dynamic=True)
                if compile_sampler
                else pool_row_semantic_probabilities
            )
            if compile_sampler:
                self.warm_sampler(config.vocab_size, device)
            else:
                pass

    def capture_sampler_graphs(
        self, vocab_size: int, device: torch.device, compile_sampler: bool
    ) -> None:
        """Capture each draw over static logits and pool-row buffers, largest first, sharing one memory pool."""
        largest = self.sampler_graph_batch_sizes[-1]
        self.graph_logits = torch.zeros(
            (largest, vocab_size), dtype=torch.float32, device=device
        )
        # note (XXXXRT666): the sampler also reads row zero when replayed outside the decode graph.
        self.decode_inputs = torch.zeros((4, largest), dtype=torch.int64, device=device)
        self.graph_pool_rows = self.decode_inputs[0]
        self.graph_pool_rows.fill_(self.scratch_pool_row)
        self.graph_next_token_ids = torch.zeros(
            largest, dtype=torch.int64, device=device
        )
        self.burst_tokens = torch.empty(
            largest * DECODE_BURST_STEPS, dtype=torch.int64, device=device
        )
        self.burst_last_tokens = torch.zeros(largest, dtype=torch.int64, device=device)
        self.burst_slots = torch.zeros_like(self.burst_tokens)
        self.burst_host_buffers = [
            torch.empty(
                largest * DECODE_BURST_STEPS,
                dtype=torch.int64,
                device="cpu",
                pin_memory=True,
            )
            for _ in range(2)
        ]
        self.burst_host_slot = 0
        self.decode_steps: DecodeSteps | None = None
        self.burst_plan = TRITON_BURSTS
        memory_pool = torch.cuda.graph_pool_handle()
        capture_stream = torch.cuda.Stream(device=device)
        # note (XXXXRT666): the top-k kernel applies every top_k and top_p, so the sorted sampler is captured only where the kernel is not
        if compile_sampler and vocab_size == SEMANTIC_VOCAB_SIZE:
            draws = [(self.top_k_graphs, self.draw_top_k_rows)]
            if self.prefill_pool is not None:
                draws.append((self.decode_graphs, self.decode_top_k_rows))
                if self.uses_cute_steps:
                    model = self.text_to_semantic_model
                    sampler = SamplerState(
                        seen=self.seen_semantic_ids,
                        knobs=self.sampling_knobs,
                        top_ks=self.top_ks,
                        seeds=self.seeds,
                        seeded=self.seeded_rows,
                        counts=self.generated_counts,
                        rng_counter=self.unseeded_rng_counter,
                    )
                    self.decode_steps = DecodeSteps(model, sampler)
                    self.burst_plan = CUTE_BURSTS
                    self.prompt_steps = PromptSteps(
                        model,
                        sampler,
                        partial(prefill_rows, model, self.prefill_pool),
                        max_new_tokens=self.max_new_tokens,
                        finished=self.row_finished,
                        output=self.graph_next_token_ids,
                        row_capacities=tuple(
                            rows for rows in PREFILL_ROW_CAPACITIES if rows <= largest
                        ),
                        token_capacities=PREFILL_TOKEN_CAPACITIES,
                    )
                else:
                    pass
            else:
                pass
        else:
            draws = [(self.sampler_graphs, self.draw_graph_rows)]

        def capture(run: CapturedPass, batch_size: int) -> torch.cuda.CUDAGraph:
            capture_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(capture_stream):
                for _ in range(SAMPLER_GRAPH_WARMUP_RUNS):
                    run(batch_size)
            torch.cuda.current_stream(device).wait_stream(capture_stream)
            graph = torch.cuda.CUDAGraph()
            # note (XXXXRT666): the other stages share the process, so only this thread's capture is checked
            with torch.cuda.graph(
                graph,
                pool=memory_pool,
                stream=capture_stream,
                capture_error_mode="thread_local",
            ):
                run(batch_size)
            return graph

        with torch.no_grad():
            for batch_size, (graphs, draw) in product(
                reversed(self.sampler_graph_batch_sizes), draws
            ):
                graphs[batch_size] = capture(draw, batch_size)
        if self.decode_graphs:
            warm_burst_decode_kernels(
                self.tp_worker.model_runner.req_to_token_pool.req_to_token,
                self.row_finished,
                self.generated_counts,
                self.max_new_tokens,
                self.decode_inputs,
                self.graph_next_token_ids,
                self.burst_tokens,
                self.burst_last_tokens,
                max_batch_size=largest,
                scratch_pool_row=self.scratch_pool_row,
                eos_token_id=self.eos_token_id,
            )
            with torch.no_grad():
                for batch_size, steps in product(
                    reversed(self.sampler_graph_batch_sizes),
                    reversed(self.burst_plan.lengths),
                ):
                    self.burst_graphs[batch_size, steps] = capture(
                        partial(self.decode_burst_rows, steps=steps), batch_size
                    )
        else:
            pass

    def decode_burst_rows(self, batch_size: int, *, steps: int) -> None:
        """Every step of a burst, whose rows prepare_burst_decode has written to decode_inputs and whose KV slots are in burst_slots [batch_size, steps]."""
        for step in range(steps):
            self.decode_top_k_rows(batch_size)
            advance_burst_decode(
                self.decode_inputs,
                self.graph_next_token_ids,
                self.burst_slots,
                self.burst_tokens,
                self.burst_last_tokens,
                self.row_finished,
                self.generated_counts,
                self.max_new_tokens,
                batch_size,
                step,
                steps,
                self.scratch_pool_row,
                self.eos_token_id,
            )

    def decode_top_k_rows(self, batch_size: int) -> None:
        """Capture one full step over SGLang's live request table, without repacking KV indices."""
        runner = self.tp_worker.model_runner
        pool = runner.token_to_kv_pool
        indices = runner.req_to_token_pool.req_to_token
        if self.decode_steps is not None and batch_size <= MAX_DECODE_ROWS:
            self.decode_steps.launch(
                self.decode_inputs[:, :batch_size],
                pool,
                indices,
                self.graph_logits[:batch_size],
                self.graph_next_token_ids[:batch_size],
            )
            return
        else:
            pass
        model = self.text_to_semantic_model
        tokens, lengths, slots = self.decode_inputs[1:, :batch_size].unbind()
        use_pdl = self.use_pdl
        use_splitk = batch_size > MAX_GEMV_ROWS
        use_gdc = (
            use_pdl and HAS_TRITON_GDC and use_splitk and batch_size <= MAX_GDC_ROWS
        )
        # note (XXXXRT666): the sampler's scratch row is one past the request table. Padded rows never write a physical slot.
        hidden, offsets = embed_decode_fused(
            tokens,
            lengths,
            self.graph_pool_rows[:batch_size],
            model.request_phone_counts,
            model.audio_embedding.weight,
            model.position_table,
            model.audio_position_alpha,
            max_row=self.scratch_pool_row - 1,
            req_stride=indices.stride(0),
            launch_pdl=use_pdl,
            use_gdc=use_gdc,
        )
        if use_splitk:
            projected = batched_decode_projection(
                hidden,
                model.layers[0].qkv_projection,
                launch_pdl=use_pdl,
                use_gdc=use_gdc,
            )
            hidden_size = model.config.hidden_size
            out_partials = torch.empty(
                (SPLITK_OUT_SPLITS, batch_size, hidden_size),
                dtype=torch.float32,
                device=hidden.device,
            )
            down_partials = torch.empty(
                (SPLITK_DOWN_SPLITS, batch_size, hidden_size),
                dtype=torch.float32,
                device=hidden.device,
            )
        else:
            projected = decode_projection(
                hidden, model.layers[0].qkv_projection, launch_pdl=use_pdl
            )
            out_partials = None
            down_partials = None
        for layer_id, layer in enumerate(model.layers):
            attended = decode_attention(
                projected,
                pool.get_key_buffer(layer_id),
                pool.get_value_buffer(layer_id),
                slots,
                offsets,
                lengths,
                indices,
                launch_pdl=use_pdl,
                use_gdc=use_gdc,
            )
            last = layer_id + 1 == len(model.layers)
            if use_splitk:
                assert out_partials is not None and down_partials is not None
                hidden = splitk_residual_norm(
                    hidden,
                    attended,
                    layer.output_projection,
                    layer.attention_norm,
                    out_partials,
                    splits=SPLITK_OUT_SPLITS,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                activated = batched_decode_projection(
                    hidden,
                    layer.up_projection,
                    relu=True,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                hidden = splitk_residual_norm(
                    hidden,
                    activated,
                    layer.down_projection,
                    layer.feed_forward_norm,
                    down_partials,
                    splits=SPLITK_DOWN_SPLITS,
                    launch_pdl=use_pdl,
                    use_gdc=use_gdc,
                )
                if not last:
                    projected = batched_decode_projection(
                        hidden,
                        model.layers[layer_id + 1].qkv_projection,
                        launch_pdl=use_pdl,
                        use_gdc=use_gdc,
                    )
                else:
                    pass
                continue
            else:
                pass
            attention_update = decode_projection(
                attended, layer.output_projection, launch_pdl=use_pdl
            )
            hidden, activated = normalized_projection(
                hidden,
                attention_update,
                layer.attention_norm,
                layer.up_projection,
                relu=True,
                launch_pdl=use_pdl,
            )
            update = decode_projection(
                activated, layer.down_projection, launch_pdl=use_pdl
            )
            if last:
                assert model.decode_norm is not None
                hidden = model.decode_norm(hidden, update, layer.feed_forward_norm)
            else:
                hidden, projected = normalized_projection(
                    hidden,
                    update,
                    layer.feed_forward_norm,
                    model.layers[layer_id + 1].qkv_projection,
                    launch_pdl=use_pdl,
                )
        model.compute_logits(hidden, out=self.graph_logits[:batch_size])
        self.draw_top_k_rows(batch_size, launch_pdl=use_pdl, use_gdc=use_gdc)

    def draw_top_k_rows(
        self,
        batch_size: int,
        *,
        launch_pdl: bool = False,
        use_gdc: bool = False,
    ) -> None:
        logits = self.graph_logits[:batch_size]
        draw_top_k(
            logits,
            self.graph_pool_rows[:batch_size],
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
            self.seeds,
            self.seeded_rows,
            self.generated_counts,
            None,
            self.graph_next_token_ids,
            self.eos_token_id,
            rng_counter=self.unseeded_rng_counter,
            launch_pdl=launch_pdl,
            use_gdc=use_gdc,
        )

    def draw_graph_rows(self, batch_size: int) -> None:
        """The captured draw: both the seeded and the unseeded draw for every row, picked per row by its seeded flag on the GPU."""
        pool_rows = self.graph_pool_rows[:batch_size]
        probabilities, penalized_argmax = self.sorted_draw_distribution(
            self.graph_logits[:batch_size],
            pool_rows,
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
        )
        seeded_ids = multinomial_with_seed(
            probabilities.log(),
            self.seeds[pool_rows],
            self.generated_counts[pool_rows],
        ).view(-1)
        race_times = torch.empty_like(probabilities).exponential_(1)
        raced_ids = (probabilities / race_times).argmax(dim=-1)
        sampled_ids = torch.where(self.seeded_rows[pool_rows], seeded_ids, raced_ids)
        next_token_ids = torch.where(
            penalized_argmax == self.eos_token_id, self.eos_token_id, sampled_ids
        )
        self.seen_semantic_ids.index_put_((pool_rows, next_token_ids), self.seen_marker)
        self.generated_counts.index_add_(0, pool_rows, self.row_increments[:batch_size])
        self.graph_next_token_ids[:batch_size].copy_(next_token_ids)

    def warm_sampler(self, vocab_size: int, device: torch.device) -> None:
        """Compile the sampler at startup: the distribution with and without top-p, and the compiled seeded draw, each at batch 1 and a symbolic batch."""
        with torch.no_grad():
            for request_count in SAMPLER_WARMUP_REQUEST_COUNTS:
                logits = torch.zeros(
                    (request_count, vocab_size), dtype=torch.float32, device=device
                )
                pool_rows = torch.zeros(request_count, dtype=torch.int64, device=device)
                for applies_top_p in (False, True):
                    probabilities, _ = self.draw_distribution(
                        logits,
                        pool_rows,
                        self.seen_semantic_ids,
                        self.sampling_knobs,
                        self.top_ks,
                        max_top_k=SAMPLER_WARMUP_TOP_K,
                        applies_top_p=applies_top_p,
                    )
                multinomial_with_seed(
                    probabilities.log(),
                    self.seeds[pool_rows],
                    self.generated_counts[pool_rows],
                )

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult:
        """Write each request's sampling state to its pool row, then prefill; a retracted request re-prefills its generated ids too."""
        self.last_burst_steps = 1
        if forward_batch is None:
            return self.launch_prompts(schedule_batch, requests)
        else:
            pass
        model = self.text_to_semantic_model
        device = model.position_table.device
        embeddings = []
        phone_counts = []
        sequence_lengths = []
        semantic_histories = []
        generated_counts = []
        for scheduler_request in requests:
            request = scheduler_request.data.req
            state = scheduler_request.data.text_to_semantic
            assert state is not None
            semantic_ids = state.prompt_semantic_ids
            if request.output_ids:
                generated_ids = torch.tensor(request.output_ids, dtype=torch.int64)
                semantic_ids = torch.cat(
                    [semantic_ids, generated_ids.to(device, non_blocking=True)]
                )
            else:
                pass
            phone_count = state.phone_ids.shape[0]
            sequence_length = phone_count + semantic_ids.shape[0]
            assert request.prefix_len == 0 and request.extend_len == sequence_length, (
                f"{request.rid}: prefill covers {request.extend_len} of "
                f"{sequence_length} tokens from {request.prefix_len}"
            )
            embeddings.append(
                model.embed_prompt(state.phone_ids, state.bert_features, semantic_ids)
            )
            phone_counts.append(phone_count)
            sequence_lengths.append(sequence_length)
            semantic_histories.append(semantic_ids)
            generated_counts.append(len(request.output_ids))
        states = [
            scheduler_request.data.text_to_semantic for scheduler_request in requests
        ]
        pool_rows = forward_batch.req_pool_indices[: len(requests)]
        # note (XXXXRT666): send one buffer per dtype. Keep 63-bit seeds out of the float32 sampling parameters.
        history_lengths = [history.numel() for history in semantic_histories]
        phones, generated, max_tokens, lengths, top_ks, seeds, seeded = (
            host_values_on_device(
                [
                    phone_counts,
                    generated_counts,
                    [
                        scheduler_request.data.req.sampling_params.max_new_tokens
                        for scheduler_request in requests
                    ],
                    history_lengths,
                    [state.top_k for state in states],
                    [0 if state.seed is None else state.seed for state in states],
                    [int(state.seed is not None) for state in states],
                ],
                torch.int64,
                device,
            ).unbind()
        )
        model.request_phone_counts[pool_rows] = phones
        self.generated_counts[pool_rows] = generated
        self.max_new_tokens[pool_rows] = max_tokens
        self.row_finished.index_fill_(0, pool_rows, 0)
        self.seen_semantic_ids.index_fill_(0, pool_rows, False)
        if len(semantic_histories) == 1:
            history_rows = pool_rows
            history_ids = semantic_histories[0]
        else:
            history_rows = pool_rows.repeat_interleave(
                lengths, output_size=sum(history_lengths)
            )
            history_ids = torch.cat(semantic_histories)
        self.seen_semantic_ids.index_put_((history_rows, history_ids), self.seen_marker)
        self.sampling_knobs[:, pool_rows] = host_values_on_device(
            [
                [state.repetition_penalty for state in states],
                [state.top_p for state in states],
                [max(state.temperature, MIN_TEMPERATURE) for state in states],
            ],
            torch.float32,
            device,
        )
        self.top_ks[pool_rows] = top_ks
        self.seeds[pool_rows] = seeds
        self.seeded_rows[pool_rows] = seeded.bool()
        kv_pool = self.tp_worker.model_runner.token_to_kv_pool
        count = len(embeddings)
        rows = next((n for n in PREFILL_ROW_CAPACITIES if count <= n), count)
        longest = max(sequence_lengths)
        tokens = next((n for n in PREFILL_TOKEN_CAPACITIES if longest <= n), longest)
        graph = self.prefill_graphs.get((rows, tokens))
        if graph is not None and self.prefill_pool is kv_pool:
            logits = graph.replay(
                embeddings, phone_counts, sequence_lengths, forward_batch.out_cache_loc
            )
            used_graph = True
        elif self.prefill_pool is not None and self.prefill_pool is kv_pool:
            # note (XXXXRT666): larger batches keep packed input order, with no padded copies or quadratic attention mask. Use int32 metadata to reuse PrefillGraph's compiled kernel.
            prompt_lengths = (lengths + phones).to(torch.int32)
            starts = prompt_lengths.cumsum(0, dtype=torch.int32) - prompt_lengths
            logits = prefill_rows(
                model,
                kv_pool,
                torch.cat(embeddings),
                forward_batch.out_cache_loc,
                starts,
                prompt_lengths,
                phones.to(torch.int32),
                longest,
            )
            used_graph = False
        else:
            logits = model.prefill(
                torch.cat(embeddings),
                phone_counts,
                sequence_lengths,
                kv_pool,
                forward_batch.out_cache_loc,
            )
            used_graph = False
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=logits),
            can_run_cuda_graph=used_graph,
        )

    def prompt_shape(self, requests: list[SchedulerRequest]) -> tuple[int, int] | None:
        """The captured prefill for a batch of new rows. A retracted request also embeds what it has generated, which no capture does."""
        if self.prompt_steps is None or any(
            scheduler_request.data.req.output_ids for scheduler_request in requests
        ):
            return None
        else:
            return self.prompt_steps.shape(
                [
                    scheduler_request.data.text_to_semantic
                    for scheduler_request in requests
                ]
            )

    def launch_prompts(
        self, schedule_batch: ScheduleBatch, requests: list[SchedulerRequest]
    ) -> GenerationBatchResult:
        """Admit new rows, prefill them and draw their first semantic ids without a ForwardBatch."""
        shape = self.prompt_shape(requests)
        assert self.prompt_steps is not None and shape is not None
        rows = []
        first_slot = 0
        for scheduler_request in requests:
            request = scheduler_request.data.req
            state = scheduler_request.data.text_to_semantic
            row = PromptRow(
                state=state,
                pool_row=request.kv.req_pool_idx,
                first_slot=first_slot,
                max_new_tokens=request.sampling_params.max_new_tokens,
                temperature=max(state.temperature, MIN_TEMPERATURE),
            )
            assert request.prefix_len == 0 and request.extend_len == row.token_count, (
                f"{request.rid}: prefill covers {request.extend_len} of "
                f"{row.token_count} tokens from {request.prefix_len}"
            )
            first_slot += row.token_count
            rows.append(row)
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=None),
            next_token_ids=self.prompt_steps.launch(
                shape, rows, schedule_batch.out_cache_loc
            ),
            can_run_cuda_graph=True,
        )

    def build_forward_batch(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[ForwardBatch | None, ScheduleBatch, bool] | None:
        batch = scheduler_output.batch_data
        if (
            batch is not None
            and self.decode_graphs
            and batch.forward_mode.is_decode()
            and 0 < len(scheduler_output.requests) <= self.sampler_graph_batch_sizes[-1]
        ):
            # note (XXXXRT666): the execution bridge has already resolved input_ids. The graph consumes the scheduler tensors directly and owns position and attention metadata.
            torch.cuda.set_device(self.device)
            if batch.seq_lens_sum is None and batch.seq_lens_cpu is not None:
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            else:
                pass
            return None, batch, False
        elif (
            batch is not None
            and batch.forward_mode.is_extend()
            and self.prompt_shape(scheduler_output.requests) is not None
        ):
            torch.cuda.set_device(self.device)
            return None, batch, True
        else:
            return super().build_forward_batch(scheduler_output)

    def custom_decode_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        self.last_burst_steps = 1
        if forward_batch is not None:
            return None
        else:
            count = len(requests)
        index = bisect.bisect_left(self.sampler_graph_batch_sizes, count)
        capacity = self.sampler_graph_batch_sizes[index]
        if (
            schedule_batch.out_cache_loc is not None
            and schedule_batch.out_cache_loc.ndim == 2
        ):
            burst_slots = schedule_batch.out_cache_loc.contiguous()
            burst_steps = burst_slots.shape[1]
            self.last_burst_steps = burst_steps
            prepare_burst_decode(
                schedule_batch.req_pool_indices,
                schedule_batch.input_ids,
                schedule_batch.seq_lens,
                burst_slots,
                self.row_finished,
                self.generated_counts,
                self.max_new_tokens,
                self.decode_inputs,
                capacity,
                self.scratch_pool_row,
                self.eos_token_id,
            )
            self.burst_slots[: count * burst_steps].copy_(burst_slots.view(-1))
            self.burst_graphs[capacity, burst_steps].replay()
            return GenerationBatchResult(
                logits_output=LogitsProcessorOutput(
                    next_token_logits=self.graph_logits[:count]
                ),
                next_token_ids=self.burst_last_tokens[:count],
                can_run_cuda_graph=True,
            )
        else:
            pass
        torch.stack(
            (
                schedule_batch.req_pool_indices,
                schedule_batch.input_ids,
                schedule_batch.seq_lens,
                schedule_batch.out_cache_loc,
            ),
            out=self.decode_inputs[:, :count],
        )
        if count < capacity:
            self.graph_pool_rows[count:capacity].fill_(self.scratch_pool_row)
            self.decode_inputs[3, count:capacity].zero_()
        else:
            pass
        self.decode_graphs[capacity].replay()
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=self.graph_logits[:count]
            ),
            next_token_ids=self.graph_next_token_ids[:count],
            can_run_cuda_graph=True,
        )

    def next_input_token_ids(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor | None:
        if self.last_burst_steps > 1:
            return self.burst_last_tokens[: len(requests)]
        else:
            return super().next_input_token_ids(result, forward_batch, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch, schedule_batch
        if self.last_burst_steps > 1 and requests:
            count = len(requests)
            total = count * self.last_burst_steps
            result.next_token_ids = (
                self.burst_tokens[:total].view(count, self.last_burst_steps).cpu()
            )
        else:
            pass

    def post_decode_launch(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor | None:
        if self.last_burst_steps > 1 and requests:
            count = len(requests)
            total = count * self.last_burst_steps
            host_buffer = self.burst_host_buffers[self.burst_host_slot][:total].view(
                count, self.last_burst_steps
            )
            self.burst_host_slot ^= 1
            host_buffer.copy_(
                self.burst_tokens[:total].view(count, self.last_burst_steps),
                non_blocking=True,
            )
            return host_buffer
        else:
            return super().post_decode_launch(result, forward_batch, requests)

    def sample_next_token_ids(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        """Draw each request's next semantic id; EOS when the penalized argmax or the draw is EOS, which the scheduler stops on."""
        request_count = len(requests)
        pool_rows = forward_batch.req_pool_indices[:request_count]
        graph_index = bisect.bisect_left(self.sampler_graph_batch_sizes, request_count)
        if graph_index < len(self.sampler_graph_batch_sizes):
            batch_size = self.sampler_graph_batch_sizes[graph_index]
            self.graph_logits[:request_count].copy_(
                logits_output.next_token_logits[:request_count]
            )
            self.graph_pool_rows[:request_count].copy_(pool_rows)
            if request_count < batch_size:
                self.graph_pool_rows[request_count:batch_size].fill_(
                    self.scratch_pool_row
                )
            else:
                pass
            if self.top_k_graphs:
                self.top_k_graphs[batch_size].replay()
            else:
                self.sampler_graphs[batch_size].replay()
            return self.graph_next_token_ids[:request_count]
        else:
            pass
        states = [
            scheduler_request.data.text_to_semantic for scheduler_request in requests
        ]
        probabilities, penalized_argmax = self.draw_distribution(
            logits_output.next_token_logits[:request_count],
            pool_rows,
            self.seen_semantic_ids,
            self.sampling_knobs,
            self.top_ks,
            max_top_k=max(MIN_TOP_K_WIDTH, *(state.top_k for state in states)),
            applies_top_p=any(state.top_p < 1.0 for state in states),
        )
        seeded_rows = [state.seed is not None for state in states]
        if all(seeded_rows):
            sampled_ids = multinomial_with_seed(
                probabilities.log(),
                self.seeds[pool_rows],
                self.generated_counts[pool_rows],
            ).view(-1)
        else:
            race_times = torch.empty_like(probabilities).exponential_(1)
            sampled_ids = (probabilities / race_times).argmax(dim=-1)
            if any(seeded_rows):
                sampled_ids = torch.where(
                    self.seeded_rows[pool_rows],
                    multinomial_with_seed(
                        probabilities.log(),
                        self.seeds[pool_rows],
                        self.generated_counts[pool_rows],
                    ).view(-1),
                    sampled_ids,
                )
            else:
                pass
        next_token_ids = torch.where(
            penalized_argmax == self.eos_token_id, self.eos_token_id, sampled_ids
        )
        self.seen_semantic_ids.index_put_((pool_rows, next_token_ids), self.seen_marker)
        self.generated_counts.index_add_(
            0, pool_rows, self.row_increments[:request_count]
        )
        return next_token_ids


def host_values_on_device(
    values: list[list[int]] | list[list[float]],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Host values copied to the device on the current stream without waiting for the copy."""
    return torch.tensor(values, dtype=dtype, device="cpu").to(device, non_blocking=True)
