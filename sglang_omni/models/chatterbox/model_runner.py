# SPDX-License-Identifier: Apache-2.0
"""Chatterbox AR sampling on top of SGLang's forward: CFG synthesis, penalty and filtering.

The sampling order matches upstream T3.inference: CFG synthesis, repetition penalty,
temperature, min_p, top_p, then a multinomial draw over the softmax.
"""

from dataclasses import dataclass, field

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.chatterbox.payload_types import ChatterboxState
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.types import SchedulerRequest

GUIDANCE_SUFFIX = "-cfg"

SPEECH_EOS_TOKEN_ID = 6562

# note: half-window of the suffix-repetition guard below, in speech tokens.
# 20 tokens is roughly 0.8 seconds of audio at 75 tokens/second.
REPETITION_HALF_WINDOW = 20

# note: probe length of the phrase-repetition guard below, in speech tokens.
# An exact re-emission of a 24-token phrase (~0.3 seconds) inside one utterance
# stands in for the attention-alignment branch of the upstream analyzer: when
# the model starts reading the same phrase again instead of sampling EOS, the
# repeated probe shows up in the earlier history and the guard cuts in.
REPETITION_PROBE_PHRASE = 24


def phrase_repeats(history: list[int], probe_len: int) -> bool:
    """Tell whether the closing phrase re-emits an earlier phrase of the stream.

    The probe is matched exactly against every earlier position, so a loop that
    restarts a sentence and then drifts is still caught, unlike the adjacent
    suffix check that only sees verbatim back-to-back repeats.
    """
    if len(history) < probe_len + 1:
        return False
    else:
        pass
    probe = history[-probe_len:]
    prefix = history[: -probe_len]
    head = probe[0]
    for start in range(len(prefix) - probe_len + 1):
        if prefix[start] == head and prefix[start : start + probe_len] == probe:
            return True
        else:
            pass
    return False


def force_eos_logits(logits: torch.Tensor) -> None:
    """Rewrite one logits row so the next draw is the speech EOS token.

    Upstream's AlignmentStreamAnalyzer forces an EOS the same way once its
    repetition heuristics fire; the ±2**15 magnitude is safe for all 16-bit
    dtypes. The attention-map branches of the analyzer are not reproducible
    under FlashInfer attention (no attn weights), so only the token-level
    repetition branch is carried over here.
    """
    logits[:] = -(2**15)
    logits[..., SPEECH_EOS_TOKEN_ID] = 2**15


def guidance_request_id(request_id: str) -> str:
    return f"{request_id}{GUIDANCE_SUFFIX}"


def public_request_id(request_id: str) -> str:
    """The client-visible id behind an internal guidance row id."""
    if request_id.endswith(GUIDANCE_SUFFIX):
        return request_id.removesuffix(GUIDANCE_SUFFIX)
    else:
        return request_id


@dataclass
class ChatterboxRequestData(SGLangARRequestData):
    """Per-row state: the conditioning tensors and the CFG pairing."""

    state: ChatterboxState | None = None
    text_token_ids: "torch.Tensor | None" = None
    speaker_emb: "torch.Tensor | None" = None
    cond_prompt_tokens: "torch.Tensor | None" = None
    exaggeration: float = 0.5
    temperature: float = 0.8
    top_p: float = 1.0
    min_p: float = 0.05
    repetition_penalty: float = 1.2
    seed: int | None = None
    prompt_len: int = 0
    cfg_scale: float = 1.0
    cfg_uncond: "ChatterboxRequestData | None" = None
    is_cfg_uncond: bool = False
    generated_tokens: int = field(default=0)


@dataclass(frozen=True, eq=False)
class SamplingRow:
    """One sampled row: its conditional batch row and, under CFG, its twin's row."""

    conditional_row_index: int
    unconditional_row_index: int | None
    request_data: ChatterboxRequestData


def sampling_rows(requests: list[SchedulerRequest]) -> list[SamplingRow]:
    # note: SGLang reorders the batch when it retracts requests, so twins are matched by identity.
    positions = {id(request.data): index for index, request in enumerate(requests)}
    rows: list[SamplingRow] = []
    for index, request in enumerate(requests):
        data: ChatterboxRequestData = request.data
        if data.is_cfg_uncond:
            pass
        elif data.cfg_uncond is None:
            rows.append(SamplingRow(index, None, data))
        elif id(data.cfg_uncond) in positions:
            rows.append(SamplingRow(index, positions[id(data.cfg_uncond)], data))
        else:
            raise RuntimeError(
                f"Chatterbox request {request.request_id} lost its CFG row in "
                "this batch"
            )
    twin_count = sum(row.unconditional_row_index is not None for row in rows)
    if len(rows) + twin_count != len(requests):
        raise RuntimeError("Chatterbox CFG row without its request in this batch")
    else:
        pass
    return rows


def rewind_sampling(data: ChatterboxRequestData, output_ids: list[int]) -> None:
    """Set a row's sampling step back to its committed token count after a retract."""
    data.generated_tokens = len(output_ids)


def to_device(values: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a small host tensor without blocking the stream on CUDA."""
    if device.type == "cuda":
        return values.pin_memory().to(device, non_blocking=True)
    else:
        return values.to(device)


def repetition_penalty_(
    logits: torch.Tensor, token_ids: torch.Tensor, penalty: float
) -> None:
    """HF's rule in place: seen tokens divide a positive score and multiply a negative one."""
    if token_ids.numel() == 0:
        return
    else:
        pass
    scores = logits[0, token_ids]
    logits[0, token_ids] = torch.where(scores < 0, scores * penalty, scores / penalty)


def min_p_filter_(logits: torch.Tensor, min_p: float) -> None:
    """Drop tokens whose softmax probability is below min_p times the row's best."""
    if min_p <= 0.0:
        return
    else:
        pass
    probabilities = torch.softmax(logits, dim=-1)
    threshold = probabilities.max(dim=-1, keepdim=True).values * min_p
    logits[probabilities < threshold] = -torch.inf


def top_p_filter_(logits: torch.Tensor, top_p: float) -> None:
    """Keep the smallest set of the most likely tokens whose mass reaches top_p."""
    if top_p >= 1.0:
        return
    else:
        pass
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumulative > top_p
    # note: the token that crosses top_p stays, so the filter never empties the row.
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    candidates = sorted_indices[remove]
    logits[0, candidates] = -torch.inf


class ChatterboxModelRunner(ModelRunner[ChatterboxRequestData]):
    """Sample every Chatterbox row itself so CFG twins receive their request's token."""

    tp_worker: ModelWorker

    def custom_prefill_forward(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> GenerationBatchResult | None:
        """Compose each row's cond+text+BOS embeds, then run the standard prefill."""
        del schedule_batch
        assert forward_batch is not None
        input_embeds = self.build_prefill_input_embeds(forward_batch, requests)
        if forward_batch.input_ids.device.type == "cuda":
            # note: the standard forward takes the embeddings as model inputs; the
            # sidecar keeps them off upstream's prefill-graph admission fields.
            attach_omni_prefill_inputs(
                forward_batch, OmniPrefillInputs(input_embeds=input_embeds)
            )
            return None
        else:
            return self.forward_with_input_embeds(forward_batch, input_embeds)

    def build_prefill_input_embeds(
        self, forward_batch: ForwardBatch, requests: list[SchedulerRequest]
    ) -> torch.Tensor:
        """One packed tensor covering exactly the batch's extend-window tokens."""
        model = self.model
        device = forward_batch.input_ids.device
        dtype = next(model.parameters()).dtype
        pieces = []
        prompt_lengths = []
        for sched_request in requests:
            data: ChatterboxRequestData = sched_request.data
            req = data.req
            assert data.text_token_ids is not None
            prompt_embeds = model.embed_prefix(
                data.speaker_emb.to(device),
                (
                    None
                    if data.cond_prompt_tokens is None
                    else data.cond_prompt_tokens.to(device)
                ),
                data.exaggeration,
                data.text_token_ids.to(device),
                is_uncond=data.is_cfg_uncond,
            )[0]
            if req.prefix_len != 0:
                raise RuntimeError(
                    f"Chatterbox prefill requires the whole prompt for {req.rid}"
                )
            else:
                pass
            pieces.append(prompt_embeds)
            row_count = prompt_embeds.shape[0]
            if req.output_ids:
                # note: a retracted row re-prefills its output; the generated token at
                # sequence position prompt_len + j carries speech PE index j + 1.
                generated = to_device(
                    torch.tensor([req.output_ids], dtype=torch.long), device
                )
                pieces.append(model.embed_speech_tokens(generated, start_index=1)[0])
                row_count += generated.shape[0]
            else:
                pass
            if row_count != req.extend_len:
                raise RuntimeError(
                    f"Chatterbox prefill row mismatch for {req.rid}: have {row_count} "
                    f"rows, need {req.extend_len} (prompt={data.prompt_len}, "
                    f"generated={len(req.output_ids)})"
                )
            else:
                pass
            prompt_lengths.append(data.prompt_len)
        pool_rows = forward_batch.req_pool_indices[: len(requests)]
        model.prompt_lengths[pool_rows] = to_device(
            torch.tensor(prompt_lengths, dtype=torch.long), device
        )
        return torch.cat(pieces, dim=0).to(device=device, dtype=dtype)

    def forward_with_input_embeds(
        self,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor,
    ) -> GenerationBatchResult:
        """Non-CUDA path: run the model forward directly with the composed embeds."""
        model_runner = self.tp_worker.model_runner
        model_dtype = next(self.model.parameters()).dtype
        model_runner.attn_backend.init_forward_metadata(forward_batch)
        positions = forward_batch.positions
        if forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
        else:
            pass
        input_embeds = input_embeds.to(
            device=forward_batch.input_ids.device, dtype=model_dtype
        )
        logits_output = self.model(
            input_ids=forward_batch.input_ids,
            positions=positions,
            forward_batch=forward_batch,
            input_embeds=input_embeds,
        )
        return GenerationBatchResult(
            logits_output=logits_output, can_run_cuda_graph=False
        )

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch
        if schedule_batch.is_prefill_only or not requests:
            return
        else:
            self.sample(result, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch, schedule_batch
        if requests:
            self.sample(result, requests)
        else:
            pass

    def sample(
        self, result: GenerationBatchResult, requests: list[SchedulerRequest]
    ) -> None:
        """CFG-synthesize the paired logits, then draw one token per request."""
        logits = result.logits_output.next_token_logits
        if logits.shape[0] != len(requests):
            raise RuntimeError(
                f"Chatterbox expected one logits row per request, got "
                f"{logits.shape[0]} for {len(requests)}"
            )
        else:
            pass
        device = logits.device
        rows = sampling_rows(requests)
        guided = [
            position
            for position, row in enumerate(rows)
            if row.unconditional_row_index is not None
        ]
        if guided:
            conditional_rows = to_device(
                torch.tensor(
                    [row.conditional_row_index for row in rows], dtype=torch.long
                ),
                device,
            )
            guided_rows = to_device(torch.tensor(guided, dtype=torch.long), device)
            twin_rows = to_device(
                torch.tensor(
                    [rows[position].unconditional_row_index for position in guided],
                    dtype=torch.long,
                ),
                device,
            )
            scales = to_device(
                torch.tensor(
                    [rows[position].request_data.cfg_scale for position in guided],
                    dtype=logits.dtype,
                ),
                device,
            )[:, None]
            combined = logits.index_select(0, conditional_rows)
            conditional = combined.index_select(0, guided_rows)
            unconditional = logits.index_select(0, twin_rows)
            combined.index_copy_(
                0, guided_rows, conditional + scales * (conditional - unconditional)
            )
        else:
            combined = logits
        sampled = torch.empty(len(rows), dtype=torch.long, device=device)
        for position, row in enumerate(rows):
            data = row.request_data
            history = data.req.output_ids
            # note: upstream forces an EOS when the last two generated speech
            # tokens repeat (token_repetition branch of the stream analyzer).
            guard = len(history) >= 2 and history[-1] == history[-2]
            # note: the analyzer's attention-based repetition branch is not
            # reproducible under FlashInfer attention (no attn weights), so a
            # suffix check approximates it: an exact repeat of the last 20
            # tokens cannot be legitimate speech.
            if not guard and len(history) >= 2 * REPETITION_HALF_WINDOW:
                half = history[-REPETITION_HALF_WINDOW:]
                guard = half == history[-2 * REPETITION_HALF_WINDOW : -REPETITION_HALF_WINDOW]
            else:
                pass
            # note: an earlier occurrence of the current closing phrase means
            # the model is re-reading material it already spoke, the pattern
            # the analyzer's attention branch cuts short with a forced EOS.
            if not guard:
                guard = phrase_repeats(history, REPETITION_PROBE_PHRASE)
            else:
                pass
            if guard:
                force_eos_logits(combined[position])
            else:
                pass
            sampled[position] = self.sample_row(combined[position], data, device)
        if guided:
            next_token_ids = torch.empty(len(requests), dtype=torch.long, device=device)
            next_token_ids.index_copy_(0, conditional_rows, sampled)
            next_token_ids.index_copy_(
                0, twin_rows, sampled.index_select(0, guided_rows)
            )
            result.next_token_ids = next_token_ids
        else:
            result.next_token_ids = sampled
        for row in rows:
            row.request_data.generated_tokens += 1

    def sample_row(
        self,
        logits: torch.Tensor,
        data: ChatterboxRequestData,
        device: torch.device,
    ) -> torch.Tensor:
        """One row's draw: penalty, temperature, min_p, top_p and a multinomial."""
        row = logits.reshape(1, -1).clone()
        history = data.req.output_ids
        if data.repetition_penalty != 1.0 and history:
            token_ids = to_device(torch.tensor(history, dtype=torch.long), device)
            repetition_penalty_(row, token_ids, data.repetition_penalty)
        else:
            pass
        if data.temperature != 1.0:
            row /= data.temperature
        else:
            pass
        min_p_filter_(row, data.min_p)
        top_p_filter_(row, data.top_p)
        probabilities = torch.softmax(row, dim=-1)
        if data.seed is None:
            return torch.multinomial(probabilities, 1).reshape(())
        else:
            generator = torch.Generator(device="cpu")
            generator.manual_seed((data.seed + data.generated_tokens) & 0x7FFFFFFF)
            draw = torch.multinomial(
                probabilities.cpu(), 1, generator=generator
            ).reshape(())
            return draw.to(device)
