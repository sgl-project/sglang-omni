# SPDX-License-Identifier: Apache-2.0
"""Beam search with N-best output on SGLang's leader-plus-member-row beam groups."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from threading import RLock
from typing import Literal

import msgspec
import torch
from sglang.srt.beam_search import batch_tail
from sglang.srt.beam_search.beam_group import (
    BeamGroup,
    BeamGroupState,
    BeamResult,
    CompletedBeam,
)
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.beam_search.fork import (
    MEMBER_LENGTH_MARGIN,
    StagedOrphans,
    free_member_rows,
)
from sglang.srt.beam_search.history import BeamNode
from sglang.srt.beam_search.joint_select import FinalSelect, SelectResult
from sglang.srt.beam_search.logits_capture import BeamLogitsCapture
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers import schedule_batch as schedule_batch_module
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_memory, get_parallel, get_schedule
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils import async_h2d

from sglang_omni.scheduling.beam_host_copy import (
    HostCopyQueue,
    HostValues,
    StagedHostCopy,
)
from sglang_omni.scheduling.hybrid_state_slots import (
    beam_group_state_slots,
    request_state_slots_needed,
    state_slot_capacity,
    state_storage_of_table,
)
from sglang_omni.scheduling.types import (
    MAX_BEAM_LENGTH_PENALTY,
    MAX_BEAM_WIDTH,
    BeamHypothesis,
    BeamLogitRules,
    BeamSearchSettings,
    DiversityMode,
)


def compact_by_slot(
    values: torch.Tensor, slots: torch.Tensor, size: int
) -> torch.Tensor:
    """Fixed-shape compaction: values[i] lands at slots[i]; slot size collects the dropped values."""
    compacted = values.new_zeros(size + 1)
    compacted.scatter_(0, slots, values)
    return compacted[:size]


class OmniSelectResult(SelectResult):
    """One expansion step's fixed-shape outputs, including each candidate's single-step log-prob."""

    next_token_logprobs: torch.Tensor
    fin_token_logprobs: torch.Tensor


class OmniFinalSelect(FinalSelect):
    """Top beam_width candidates of a length-terminated step, with single-step log-probs."""

    token_logprobs: torch.Tensor


class BeamStateSlotsExhausted(RuntimeError):
    """A beam spawn found fewer recurrent state slots than it needs."""


class OmniBeamNode(BeamNode):
    """One generated token and its single-step log-prob along a beam path."""

    token_logprob: float = 0.0


class OmniBeamResult(BeamResult):
    """One output sequence of a finished beam group, with per-token log-probs."""

    token_logprobs: list[float]


def materialize_beam(leaf: BeamNode | None) -> tuple[list[int], list[float]]:
    """Walk leaf to root and return token IDs and single-step log-probs in generation order."""
    tokens: list[int] = []
    token_logprobs: list[float] = []
    node = leaf
    while node is not None:
        assert isinstance(node, OmniBeamNode)
        tokens.append(node.token)
        token_logprobs.append(node.token_logprob)
        node = node.parent
    tokens.reverse()
    token_logprobs.reverse()
    return tokens, token_logprobs


def rank_beam_candidates(
    cumulative_logprobs: torch.Tensor,
    candidate_logprobs: torch.Tensor,
    candidate_token_ids: torch.Tensor,
    beam_width: int,
    diversity_rate: float,
    diversity_mode: DiversityMode = "parent",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank the frontier's candidates and keep the best 2 * beam_width.

    candidate_logprobs and candidate_token_ids hold each frontier row's top 2 * beam_width tokens, best first. The ranking adds a diversity bonus; the returned step and cumulative log-probs do not. With diversity_mode "parent" the bonus is diversity_rate * the index of the candidate's parent row, which is the parent beam's rank since frontier rows follow the previous step's ranking. With "rank" it is diversity_rate * (rank within parent % beam_width).

    Returns:
        Token ids, parent rows, raw cumulative log-probs, and single-step log-probs, in ranking order.
    """
    candidates_per_row = candidate_logprobs.shape[1]
    if diversity_mode == "parent":
        bonus_index = torch.arange(
            cumulative_logprobs.shape[0], device=candidate_logprobs.device
        )[:, None]
    else:
        bonus_index = (
            torch.arange(candidates_per_row, device=candidate_logprobs.device)
            % beam_width
        )
    cumulative = cumulative_logprobs[:, None] + candidate_logprobs
    ranking_scores = cumulative + diversity_rate * bonus_index
    order = ranking_scores.reshape(-1).topk(candidates_per_row).indices
    return (
        candidate_token_ids.reshape(-1)[order],
        order // candidates_per_row,
        cumulative.reshape(-1)[order],
        candidate_logprobs.reshape(-1)[order],
    )


def select_beam_candidates(
    cumulative_logprobs: torch.Tensor,
    candidate_logprobs: torch.Tensor,
    candidate_token_ids: torch.Tensor,
    stop_token_ids: torch.Tensor,
    beam_width: int,
    diversity_rate: float,
    diversity_mode: DiversityMode = "parent",
) -> OmniSelectResult:
    """One beam step with Hugging Face generate's rules: the first beam_width non-stop candidates survive, and a stop candidate finishes only within the top beam_width ranks.

    A candidate the logit rules masked to -inf neither survives nor finishes. Slots left without a survivor repeat the first survivor at -inf, so their rows keep decoding but never rank.
    """
    token_ids, parent_rows, cumulative, step_logprobs = rank_beam_candidates(
        cumulative_logprobs,
        candidate_logprobs,
        candidate_token_ids,
        beam_width,
        diversity_rate,
        diversity_mode,
    )
    is_allowed = cumulative > -math.inf
    # note (zhumengzhiren): if the rules masked every candidate, all of them count, so the group still ends with a hypothesis.
    is_allowed = is_allowed | ~is_allowed.any()
    is_stop = torch.isin(token_ids, stop_token_ids)
    is_live = is_allowed & ~is_stop
    live_rank = is_live.long().cumsum(0)
    is_survivor = is_live & (live_rank <= beam_width)
    is_finished = (
        is_allowed
        & is_stop
        & (torch.arange(token_ids.shape[0], device=token_ids.device) < beam_width)
    )
    finished_rank = is_finished.long().cumsum(0)
    survivor_slots = torch.where(is_survivor, live_rank - 1, beam_width)
    finished_slots = torch.where(is_finished, finished_rank - 1, beam_width)
    num_survivors = is_survivor.long().sum()
    is_padding = torch.arange(beam_width, device=token_ids.device) >= num_survivors
    next_tokens = compact_by_slot(token_ids, survivor_slots, beam_width)
    parent_idx = compact_by_slot(parent_rows, survivor_slots, beam_width)
    return OmniSelectResult(
        next_tokens=torch.where(is_padding, next_tokens[:1], next_tokens),
        parent_idx=torch.where(is_padding, parent_idx[:1], parent_idx),
        new_cum_logprobs=compact_by_slot(
            cumulative, survivor_slots, beam_width
        ).masked_fill(is_padding, -math.inf),
        num_survivors=num_survivors,
        fin_tokens=compact_by_slot(token_ids, finished_slots, beam_width),
        fin_parent_idx=compact_by_slot(parent_rows, finished_slots, beam_width),
        fin_cum_logprobs=compact_by_slot(cumulative, finished_slots, beam_width),
        num_finished=is_finished.long().sum(),
        next_token_logprobs=compact_by_slot(
            step_logprobs, survivor_slots, beam_width
        ).masked_fill(is_padding, -math.inf),
        fin_token_logprobs=compact_by_slot(step_logprobs, finished_slots, beam_width),
    )


def select_final_beam_candidates(
    cumulative_logprobs: torch.Tensor,
    candidate_logprobs: torch.Tensor,
    candidate_token_ids: torch.Tensor,
    beam_width: int,
    diversity_rate: float,
    diversity_mode: DiversityMode = "parent",
) -> OmniFinalSelect:
    """The step that reaches max_new_tokens: the top beam_width candidates finish, and the group's commit drops the masked ones."""
    token_ids, parent_rows, cumulative, step_logprobs = rank_beam_candidates(
        cumulative_logprobs,
        candidate_logprobs,
        candidate_token_ids,
        beam_width,
        diversity_rate,
        diversity_mode,
    )
    return OmniFinalSelect(
        tokens=token_ids[:beam_width],
        parent_idx=parent_rows[:beam_width],
        cum_logprobs=cumulative[:beam_width],
        token_logprobs=step_logprobs[:beam_width],
    )


class BeamRepetitionPenalty:
    """The repetition penalty of TensorRT-LLM's beam search and of Hugging Face generate's: applied to log-probs, a token already in a row's sequence, decoder prompt included, has its log-prob multiplied by the penalty, and the row is not renormalized."""

    def __init__(
        self, penalty: float, prompt_token_ids: Sequence[int], device: torch.device
    ) -> None:
        self.penalty = penalty
        # note (zhumengzhiren): kept on the host, so the first step drops ids past the vocabulary without a boolean mask on the device, which waits for the stream.
        self.prompt_token_ids = [int(token_id) for token_id in prompt_token_ids]
        self.device = device
        # [rows, vocab]: the tokens each row's sequence holds, made at the first step, when the vocabulary size is known.
        self.seen: torch.Tensor | None = None

    def apply(self, logprobs: torch.Tensor) -> None:
        """Penalize log-probs [rows, vocab] in place; with the kernels' rule a negative value is multiplied and a positive one divided."""
        if self.seen is None:
            vocab_size = logprobs.shape[-1]
            in_vocabulary_token_ids = [
                token_id for token_id in self.prompt_token_ids if token_id < vocab_size
            ]
            self.seen = torch.zeros(
                logprobs.shape, dtype=torch.bool, device=self.device
            )
            self.seen.index_fill_(
                1,
                async_h2d(
                    in_vocabulary_token_ids, dtype=torch.int64, device=self.device
                ),
                True,
            )
        else:
            pass
        penalized = torch.where(
            logprobs < 0, logprobs * self.penalty, logprobs / self.penalty
        )
        logprobs.copy_(torch.where(self.seen, penalized, logprobs))

    def advance(
        self, parent_indices: torch.Tensor, next_token_ids: torch.Tensor
    ) -> None:
        """Follow the survivors: row i continues row parent_indices[i] with next_token_ids[i]."""
        self.seen = self.seen[parent_indices]
        # note (zhumengzhiren): scatter_ passes True to the kernel, where an indexed assignment of True copies it to the device and waits for the stream.
        self.seen.scatter_(1, next_token_ids.unsqueeze(1), True)


@dataclass(frozen=True, kw_only=True)
class StagedRead:
    """The host copy a commit reads for a selection or a KV remap, queued when the step launched."""

    source: SelectResult | FinalSelect | StagedOrphans
    host_copy: StagedHostCopy


class OmniBeamGroup(BeamGroup):
    """A beam group with Hugging Face generate's finish rules: the best beam_width finished hypotheses, with early stopping."""

    def __init__(
        self,
        *,
        beam_width: int,
        stop_token_ids: list[int],
        max_new_tokens: int,
        diversity_rate: float,
        logit_rules: BeamLogitRules | None,
        device: torch.device,
        host_copies: HostCopyQueue,
        diversity_mode: DiversityMode = "parent",
        length_penalty: float = 1.0,
        early_stopping: bool | Literal["never"] = False,
        repetition_penalty: BeamRepetitionPenalty | None = None,
    ) -> None:
        super().__init__(
            beam_width=beam_width,
            length_penalty=length_penalty,
            stop_token_ids=stop_token_ids,
            max_new_tokens=max_new_tokens,
            device=device,
        )
        self.diversity_rate = diversity_rate
        self.diversity_mode = diversity_mode
        self.early_stopping = early_stopping
        self.logit_rules = logit_rules
        self.repetition_penalty = repetition_penalty
        self.stop_token_id_set = frozenset(stop_token_ids)
        self.host_copies = host_copies
        # Keyed by id(source); each entry holds its source, so the id stays unique while the entry waits.
        self.staged_reads: dict[int, StagedRead] = {}
        # Recurrent-state slots for hybrid models. The group owns two slot sets
        # (active and scratch) because a selection gather can alias row slots.
        self.state_sub_pool: str | None = None
        self.owned_state_slots: torch.Tensor | None = None
        self.active_state_slots: torch.Tensor | None = None
        self.scratch_state_slots: torch.Tensor | None = None
        # note (0xtoward): parent rows of the final selection, kept so speech can pair
        # the winner token with its row's hidden state.
        self.last_final_parent_idx: torch.Tensor | None = None

    def stage_read(
        self,
        source: SelectResult | FinalSelect | StagedOrphans,
        *tensors: torch.Tensor,
    ) -> None:
        """Queue the host copy of tensors that the commit of source reads."""
        self.staged_reads[id(source)] = StagedRead(
            source=source, host_copy=self.host_copies.stage(*tensors)
        )

    def read_staged(
        self, source: SelectResult | FinalSelect | StagedOrphans
    ) -> list[HostValues]:
        return self.host_copies.read(self.staged_reads.pop(id(source)).host_copy)

    def discard_staged_reads(self) -> None:
        """Release the copies of the steps a finished group never commits."""
        for staged in self.staged_reads.values():
            self.host_copies.discard(staged.host_copy)
        self.staged_reads.clear()

    def advance_frontier(self, sel: OmniSelectResult, tick: int = 0) -> None:
        super().advance_frontier(sel, tick)
        self.stage_read(
            sel,
            sel.num_survivors,
            sel.num_finished,
            sel.fin_tokens,
            sel.fin_parent_idx,
            sel.fin_cum_logprobs,
            sel.fin_token_logprobs,
            sel.new_cum_logprobs,
            sel.next_tokens,
            sel.parent_idx,
            sel.next_token_logprobs,
        )

    def advance_final_frontier(self, sel: OmniFinalSelect, tick: int = 0) -> None:
        super().advance_final_frontier(sel, tick)
        self.stage_read(
            sel,
            sel.tokens,
            sel.parent_idx,
            sel.cum_logprobs,
            sel.token_logprobs,
        )

    def keep_best_completed(self) -> None:
        self.completed = sorted(
            self.completed,
            key=lambda beam: self.beam_score(beam.cum_logprob, beam.num_tokens),
            reverse=True,
        )[: self.beam_width]

    def stops_early(
        self, best_running_cumulative_logprob: float, generated_length: int
    ) -> bool:
        """Hugging Face's early stop, which needs beam_width finished hypotheses.

        early_stopping=True stops then. False scores the best running beam at its current length, and "never" at max_new_tokens when length_penalty > 0; both stop when that score is not above the worst kept hypothesis's.
        """
        if len(self.completed) < self.beam_width:
            return False
        elif self.early_stopping is True:
            return True
        else:
            worst = self.completed[-1]
            length = (
                self.max_new_tokens
                if self.early_stopping == "never" and self.length_penalty > 0.0
                else generated_length
            )
            return self.beam_score(best_running_cumulative_logprob, length) <= (
                self.beam_score(worst.cum_logprob, worst.num_tokens)
            )

    def finalize(self) -> list[OmniBeamResult]:
        """Materialize the top beam_width sequences and per-token log-probs, best score first."""
        assert self.state == BeamGroupState.FINISHED
        results: list[OmniBeamResult] = []
        for beam in self.completed:
            tokens, token_logprobs = materialize_beam(beam.leaf)
            results.append(
                OmniBeamResult(
                    tokens=tokens,
                    cum_logprob=beam.cum_logprob,
                    beam_score=self.beam_score(beam.cum_logprob, beam.num_tokens),
                    matched_token=beam.matched_token,
                    token_logprobs=token_logprobs,
                )
            )
        results.sort(key=lambda result: result.beam_score, reverse=True)
        return results[: self.beam_width]

    def _commit_step(  # noqa: leading-underscore  # SGLang BeamGroup commit hook
        self, sel: OmniSelectResult
    ) -> bool:
        (
            (num_survivors,),
            (num_finished,),
            finished_token_ids,
            finished_parent_rows,
            finished_cumulative_logprobs,
            finished_token_logprobs,
            survivor_cumulative_logprobs,
            next_token_ids,
            parent_rows,
            next_token_logprobs,
        ) = self.read_staged(sel)
        generated_length = self.num_committed + 1
        for token_id, parent_row, cumulative_logprob, token_logprob in zip(
            finished_token_ids[:num_finished],
            finished_parent_rows[:num_finished],
            finished_cumulative_logprobs[:num_finished],
            finished_token_logprobs[:num_finished],
        ):
            self.completed.append(
                CompletedBeam(
                    OmniBeamNode(token_id, self.leaves[parent_row], token_logprob),
                    cumulative_logprob,
                    generated_length,
                    matched_token=token_id,
                )
            )
        self.keep_best_completed()
        # The next step's parent indices name rows, so every row stays a leaf, the -inf repeats included.
        self.leaves = [
            OmniBeamNode(token_id, self.leaves[parent_row], token_logprob)
            for token_id, parent_row, token_logprob in zip(
                next_token_ids, parent_rows, next_token_logprobs
            )
        ]
        self.num_committed = generated_length
        if num_survivors == 0:
            self.leaves = []
            self.state = BeamGroupState.FINISHED
            return True
        elif self.stops_early(
            max(survivor_cumulative_logprobs[:num_survivors]), generated_length
        ):
            self.leaves = []
            self.state = BeamGroupState.FINISHED
            return True
        else:
            return False

    def _commit_final(  # noqa: leading-underscore  # SGLang BeamGroup commit hook
        self, sel: OmniFinalSelect
    ) -> bool:
        generated_length = self.num_committed + 1
        token_ids, parent_rows, cumulative_logprobs, token_logprobs = self.read_staged(
            sel
        )
        assert not parent_rows or max(parent_rows) < len(
            self.leaves
        ), "beam commit consumed an unsynced or misordered step"
        candidates = list(
            zip(token_ids, parent_rows, cumulative_logprobs, token_logprobs)
        )
        allowed_candidates = [
            (token_id, parent_row, cumulative_logprob, token_logprob)
            for token_id, parent_row, cumulative_logprob, token_logprob in candidates
            if cumulative_logprob > -math.inf
        ]
        # As in select_beam_candidates, masked candidates count only when the rules masked every one.
        for token_id, parent_row, cumulative_logprob, token_logprob in (
            allowed_candidates or candidates
        ):
            self.completed.append(
                CompletedBeam(
                    OmniBeamNode(token_id, self.leaves[parent_row], token_logprob),
                    cumulative_logprob,
                    generated_length,
                    matched_token=(
                        token_id if token_id in self.stop_token_id_set else None
                    ),
                )
            )
        self.keep_best_completed()
        self.leaves = []
        self.num_committed = generated_length
        self.state = BeamGroupState.FINISHED
        return True


def beam_hypotheses(group: OmniBeamGroup) -> list[BeamHypothesis]:
    """The finished group's N-best, best first."""
    return [
        BeamHypothesis(
            token_ids=list(result.tokens),
            token_logprobs=list(result.token_logprobs),
            cumulative_logprob=result.cum_logprob,
            score=result.beam_score,
            finish_reason="stop" if result.matched_token is not None else "length",
        )
        for result in group.final_results
    ]


class OmniBeamCoordinator(BeamCoordinator):
    """Beam groups for omni runners, which sample and relay next tokens themselves."""

    host_copies: HostCopyQueue = msgspec.field(default_factory=HostCopyQueue)
    # Live groups by identity, for pending state-slot accounting and teardown.
    live_groups: dict[int, OmniBeamGroup] = msgspec.field(default_factory=dict)
    state_slot_lock: object = msgspec.field(default_factory=RLock)

    @property
    def has_live_groups(self) -> bool:
        return (
            self._num_live_groups > 0
        )  # noqa: leading-underscore  # SGLang BeamCoordinator counter

    def pending_state_slots(self, exclude_ids: set[int] = frozenset()) -> int:
        """State slots live beam groups still need on top of allocated slots.

        A group whose member and scratch slots are allocated owns them already,
        so only a group that has not spawned contributes: its leader's own
        pending slots plus the member and scratch slots it will take.
        exclude_ids skips groups already charged in the calling pass.
        """
        state = state_storage_of_table(self.req_to_token_pool)
        if state is None:
            return 0
        else:
            pass
        with self.state_slot_lock:
            groups = list(self.live_groups.values())
        pending = 0
        for group in groups:
            if id(group) in exclude_ids or group.retired:
                continue
            else:
                pass
            if group.owned_state_slots is not None:
                continue
            else:
                pass
            leader = group.leader
            if leader is not None and id(leader) in exclude_ids:
                continue
            else:
                pass
            # A leader still in the waiting queue has not been admitted, so its
            # group must not reserve slots against other waiting candidates.
            kv = getattr(leader, "kv", None) if leader is not None else None
            if (
                kv is not None
                and not getattr(kv, "holds_kv", True)
                and getattr(kv, "req_pool_idx", None) is None
            ):
                continue
            else:
                pass
            leader_slots = (
                request_state_slots_needed(self.req_to_token_pool, leader)
                if leader is not None
                else 0
            )
            pending += leader_slots + beam_group_state_slots(group.beam_width)
        return pending

    def abort_group(self, req: Req) -> None:
        """End req's group outside the commit path; call it before the leader's own KV is released.

        It frees the member rows and the decode KV the rows share (both read the leader's KV lengths), then retires the group.
        """
        group = req.beam_group
        if group is None or group.retired:
            return
        else:
            pass
        self._free_member_rows(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
            group
        )
        self.retire_group(req)

    def beam_request_error(self, req: Req, settings: BeamSearchSettings) -> str | None:
        """Why req cannot run as a beam request on this server, or None."""
        sampling_params = req.sampling_params
        beam_width = settings.beam_width
        max_new_tokens = self.beam_max_new_tokens(req)
        feature_conflicts = (
            ("speculative decoding", not self.spec_algorithm.is_none()),
            ("pipeline parallelism", get_parallel().pp_size > 1),
            ("dp attention", is_dp_attention_enabled()),
            ("hierarchical cache", bool(get_memory().enable_hierarchical_cache)),
            ("hisparse", bool(get_memory().enable_hisparse)),
            ("SWA caches", self.tree_cache.supports_swa()),
            (
                "mamba caches without per-row state slots or with radix cache",
                self.tree_cache.supports_mamba()
                and (
                    not getattr(self.req_to_token_pool, "holds_state_slots", False)
                    or not get_memory().disable_radix_cache
                ),
            ),
            ("diffusion decoding", self.dllm_enabled),
            ("sessions", req.session_id is not None),
            ("LoRA", req.lora_id is not None),
            ("logprobs", req.return_logprob),
            ("return_hidden_states", req.return_hidden_states),
            (
                "constrained decoding",
                any(
                    grammar is not None
                    for grammar in (
                        sampling_params.json_schema,
                        sampling_params.regex,
                        sampling_params.ebnf,
                        sampling_params.structural_tag,
                    )
                ),
            ),
            (
                "stop strings",
                bool(sampling_params.stop_strs or sampling_params.stop_regex_strs),
            ),
            ("min_new_tokens", sampling_params.min_new_tokens > 0),
        )
        conflicts = [name for name, is_set in feature_conflicts if is_set]
        if beam_width > MAX_BEAM_WIDTH:
            return f"beam_width must be at most {MAX_BEAM_WIDTH}, got {beam_width}."
        elif not math.isfinite(settings.diversity_rate):
            return (
                "beam_width > 1 needs a finite beam_search_diversity_rate, "
                f"got {settings.diversity_rate}."
            )
        elif not (
            -MAX_BEAM_LENGTH_PENALTY
            <= settings.length_penalty
            <= MAX_BEAM_LENGTH_PENALTY
        ):
            return (
                "beam_width > 1 needs a beam_search_length_penalty from "
                f"{-MAX_BEAM_LENGTH_PENALTY:g} to {MAX_BEAM_LENGTH_PENALTY:g}, "
                f"got {settings.length_penalty}."
            )
        elif conflicts:
            return f"beam_width > 1 does not support {', '.join(conflicts)}."
        elif get_schedule().page_size > 1:
            return "beam_width > 1 requires page_size 1."
        elif 2 * beam_width > self.model_config.vocab_size:
            return f"beam_width {beam_width} is too large for the vocabulary."
        elif beam_width > self.req_to_token_pool.size:
            return (
                f"beam_width {beam_width} needs {beam_width} request slots but the "
                f"server holds {self.req_to_token_pool.size}; raise max_running_requests."
            )
        elif max_new_tokens < 1:
            return (
                "beam_width > 1 needs at least one generated token within the "
                f"context budget (prompt_len={len(req.origin_input_ids)}, "
                f"max_req_len={self.max_req_len})."
            )
        else:
            state = state_storage_of_table(self.req_to_token_pool)
            if state is not None:
                leader_state_slots = request_state_slots_needed(
                    self.req_to_token_pool, req
                )
                needed_state_slots = leader_state_slots + beam_group_state_slots(
                    beam_width
                )
                capacity = state_slot_capacity(state)
                if capacity is not None and needed_state_slots > capacity:
                    return (
                        f"beam_width {beam_width} needs {needed_state_slots} "
                        "recurrent state slots (the leader, its member rows and "
                        f"scratch work), but the server holds only {capacity}; "
                        "raise --max-mamba-cache-size or lower "
                        "--max-running-requests."
                    )
                else:
                    pass
            else:
                pass
        return None

    def beam_max_new_tokens(self, req: Req) -> int:
        """The generation budget that keeps member rows inside the request's row width."""
        requested = req.sampling_params.max_new_tokens
        return min(
            requested if requested is not None else self.max_req_len,
            self.max_req_len - len(req.origin_input_ids) - 2 - MEMBER_LENGTH_MARGIN,
        )

    def attach_group(self, req: Req, settings: BeamSearchSettings) -> None:
        """Turn req into a beam leader; call only after beam_request_error returned None."""
        user_params = req.sampling_params
        max_new_tokens = self.beam_max_new_tokens(req)
        group = OmniBeamGroup(
            beam_width=settings.beam_width,
            stop_token_ids=self._collect_stop_token_ids(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                req, user_params, vocab_size=self.model_config.vocab_size
            ),
            max_new_tokens=max_new_tokens,
            diversity_rate=settings.diversity_rate,
            logit_rules=settings.logit_rules,
            device=self.req_to_token_pool.device,
            host_copies=self.host_copies,
            diversity_mode=settings.diversity_mode,
            length_penalty=settings.length_penalty,
            early_stopping=settings.early_stopping,
            repetition_penalty=(
                BeamRepetitionPenalty(
                    settings.repetition_penalty,
                    settings.prompt_token_ids,
                    self.req_to_token_pool.device,
                )
                if settings.repetition_penalty != 1.0
                else None
            ),
        )
        group.leader = req
        group.prompt_len = len(req.origin_input_ids)
        # note (zhumengzhiren): the leader row's own sample is discarded; greedy params keep a greedy batch on the argmax sampler.
        leader_params = SamplingParams(
            max_new_tokens=max_new_tokens + MEMBER_LENGTH_MARGIN,
            temperature=0.0,
            ignore_eos=True,
            skip_special_tokens=user_params.skip_special_tokens,
            spaces_between_special_tokens=user_params.spaces_between_special_tokens,
            no_stop_trim=user_params.no_stop_trim,
        )
        leader_params.normalize(tokenizer=None)
        req.sampling_params = leader_params
        req.custom_logit_processor = None
        req.beam_group = group
        # The leader's decode suffix is a beam path, never a radix tree entry.
        req.skip_radix_cache_insert = True
        with self.state_slot_lock:
            self.live_groups[id(group)] = group
            self._num_live_groups += (  # noqa: leading-underscore  # SGLang BeamCoordinator counter
                1
            )

    @staticmethod
    def candidate_logprobs(
        group: OmniBeamGroup, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Each frontier row's top 2 * beam_width tokens by log_softmax(logits), after the group's repetition penalty and masks; like Hugging Face and TensorRT-LLM's beam search, neither renormalizes."""
        scores = logits.to(torch.float32, copy=True)
        log_normalizers = torch.logsumexp(scores, dim=-1, keepdim=True)
        if group.repetition_penalty is not None:
            # note (zhumengzhiren): Hugging Face penalizes the log-probs before the suppress and timestamp rules, so the rule that forces a timestamp compares penalized scores.
            scores -= log_normalizers
            log_normalizers.zero_()
            group.repetition_penalty.apply(scores)
        else:
            pass
        if group.logit_rules is not None:
            group.logit_rules.mask_scores(scores, group.num_generated)
        else:
            pass
        candidates = (scores - log_normalizers).topk(group.num_candidates, dim=-1)
        return candidates.values, candidates.indices

    def select_group_step(
        self, group: OmniBeamGroup, logits: torch.Tensor, tick: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Launch half of one step: select on device and stage the result for commit.

        Returns:
            The next token of every frontier row, and each row's parent, which is None on the final step.
        """
        candidate_logprobs, candidate_token_ids = self.candidate_logprobs(group, logits)
        if group.next_step_is_final():
            final_selection = select_final_beam_candidates(
                group.frontier_cum_logprobs,
                candidate_logprobs,
                candidate_token_ids,
                group.beam_width,
                group.diversity_rate,
                group.diversity_mode,
            )
            group.last_final_parent_idx = final_selection.parent_idx
            group.advance_final_frontier(final_selection, tick)
            return final_selection.tokens, None
        else:
            selection = select_beam_candidates(
                group.frontier_cum_logprobs,
                candidate_logprobs,
                candidate_token_ids,
                group.stop_token_ids,
                group.beam_width,
                group.diversity_rate,
                group.diversity_mode,
            )
            group.advance_frontier(selection, tick)
            if group.logit_rules is not None:
                group.logit_rules.advance(selection.parent_idx, selection.next_tokens)
            else:
                pass
            if group.repetition_penalty is not None:
                group.repetition_penalty.advance(
                    selection.parent_idx, selection.next_tokens
                )
            else:
                pass
            return selection.next_tokens, selection.parent_idx

    def select_leader_prefill(
        self,
        req: Req,
        pos: int,
        logits_output: LogitsProcessorOutput,
        tick: int = 0,
    ) -> None:
        group = req.beam_group
        is_final = group.next_step_is_final()
        next_token_ids, _ = self.select_group_step(
            group, logits_output.beam.leader_logits[pos : pos + 1], tick
        )
        if is_final:
            # A one-token budget spawns no members; the relay slot still needs a token.
            rows = async_h2d(
                [req.kv.req_pool_idx],
                dtype=torch.int64,
                device=self.req_to_token_pool.device,
            )
            self._stash_next_tokens(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                rows, next_token_ids[:1]
            )
        else:
            try:
                self._spawn_member_rows(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                    group, req
                )
            except BeamStateSlotsExhausted as exc:
                # note (MayDomine): A concurrent request took the state slots admission counted as free; abort in commit_prefill instead of spawning a half-built group.
                req.to_finish = FINISH_ABORT(str(exc))
                req.omni_abort_error = exc  # noqa: leading-underscore  # OmniScheduler emits it during abort cleanup
                return
            else:
                pass
            req.output_ids.append(0)
            self._stash_next_tokens(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                group.all_rows, next_token_ids
            )

    def _reclaim_orphans(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        self, group: OmniBeamGroup, up_to_tick: int | None = None
    ) -> None:
        """Free the KV slots the remaps through up_to_tick (all when None) left unreferenced, read from their staged copies."""
        if up_to_tick is None:
            reclaimed, group.pending_orphans = group.pending_orphans, []
        else:
            reclaimed = [
                remap for remap in group.pending_orphans if remap.tick <= up_to_tick
            ]
            group.pending_orphans = [
                remap for remap in group.pending_orphans if remap.tick > up_to_tick
            ]
        for remap in reclaimed:
            old_slots, new_slots = group.read_staged(remap)
            orphan_slots = sorted(set(old_slots).difference(new_slots))
            if orphan_slots:
                group.slots_freed += len(orphan_slots)
                self._storage().free_tokens(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                    async_h2d(
                        orphan_slots,
                        dtype=remap.old_mapping.dtype,
                        device=remap.old_mapping.device,
                    )
                )
            else:
                pass

    @staticmethod
    def state_slot_spawn_error(group: OmniBeamGroup) -> str:
        needed = beam_group_state_slots(group.beam_width)
        return (
            "beam member spawn needs recurrent state slots for member rows and "
            f"scratch work ({needed} slots for beam width {group.beam_width}) "
            "but found too few free; raise --max-mamba-cache-size or lower "
            "--max-running-requests"
        )

    def _spawn_member_rows(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        self, group: OmniBeamGroup, leader: Req
    ) -> None:
        super()._spawn_member_rows(group, leader)
        if state_storage_of_table(self.req_to_token_pool) is None:
            return
        else:
            pass
        storage = self._storage()  # noqa: leading-underscore
        sub_pool = self.req_to_token_pool.state_sub_pool
        member_count = group.member_rows.numel()
        member_state_slots = None
        scratch_state_slots = None
        try:
            member_state_slots = storage.take_state_slots(sub_pool, member_count)
            if member_state_slots is None:
                raise BeamStateSlotsExhausted(self.state_slot_spawn_error(group))
            else:
                pass
            scratch_state_slots = storage.take_state_slots(sub_pool, group.beam_width)
            if scratch_state_slots is None:
                raise BeamStateSlotsExhausted(self.state_slot_spawn_error(group))
            else:
                pass
            mapping = self.req_to_token_pool.req_index_to_mamba_index_mapping
            leader_state_slot = mapping[leader.kv.req_pool_idx].to(torch.int64)
            if int(leader_state_slot.item()) == 0:
                raise BeamStateSlotsExhausted(
                    "beam member spawn needs the leader's recurrent state slot, "
                    "but the leader has none"
                )
            else:
                pass
            storage.copy_state(
                sub_pool,
                leader_state_slot.reshape(1).repeat(member_count),
                member_state_slots,
            )
        except Exception as exc:
            taken = [
                slots
                for slots in (member_state_slots, scratch_state_slots)
                if slots is not None and slots.numel() > 0
            ]
            if taken:
                storage.free_state_slots(sub_pool, torch.cat(taken))
            else:
                pass
            free_member_rows(group, storage)
            if isinstance(exc, BeamStateSlotsExhausted):
                raise
            else:
                raise BeamStateSlotsExhausted(
                    "beam member spawn failed while copying the leader's state "
                    f"to its member rows: {exc}"
                ) from exc
        else:
            pass
        mapping = self.req_to_token_pool.req_index_to_mamba_index_mapping
        mapping[group.member_rows] = member_state_slots.to(mapping.dtype)
        group.state_sub_pool = sub_pool
        group.active_state_slots = torch.cat(
            [leader_state_slot.reshape(1), member_state_slots]
        )
        group.scratch_state_slots = scratch_state_slots
        group.owned_state_slots = torch.cat(
            [leader_state_slot.reshape(1), member_state_slots, scratch_state_slots]
        )

    def _apply_survivors(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        self,
        group: OmniBeamGroup,
        next_tokens: torch.Tensor,
        parent_idx: torch.Tensor | None,
        tick: int,
    ) -> None:
        remaps_before = len(group.pending_orphans)
        super()._apply_survivors(group, next_tokens, parent_idx, tick)
        for remap in group.pending_orphans[remaps_before:]:
            group.stage_read(remap, remap.old_mapping, remap.new_mapping)
        if parent_idx is None or group.active_state_slots is None:
            return
        else:
            pass
        active = group.active_state_slots
        scratch = group.scratch_state_slots
        self._storage().copy_state(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
            group.state_sub_pool, active[parent_idx], scratch
        )
        mapping = self.req_to_token_pool.req_index_to_mamba_index_mapping
        mapping[group.all_rows] = scratch.to(mapping.dtype)
        group.active_state_slots, group.scratch_state_slots = scratch, active

    def release_owned_state_slots(self, group: OmniBeamGroup) -> None:
        owned_state_slots = group.owned_state_slots
        active_state_slots = group.active_state_slots
        state_sub_pool = group.state_sub_pool
        leader = group.leader
        if owned_state_slots is None:
            return
        else:
            pass
        if active_state_slots is not None and active_state_slots.numel() > 0:
            leader_state_slot = active_state_slots[0]
            # note (MayDomine): SGLang stores a 0-d device tensor here and releases it with .unsqueeze(0); an int would break mamba state release.
            if leader is not None and getattr(leader, "kv", None) is not None:
                leader.kv.mamba_pool_idx = leader_state_slot
            else:
                pass
            kept = owned_state_slots != leader_state_slot
            slots_to_free = owned_state_slots[kept]
        else:
            slots_to_free = owned_state_slots
        if slots_to_free.numel() > 0:
            self._storage().free_state_slots(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                state_sub_pool, slots_to_free
            )
        else:
            pass
        group.owned_state_slots = None
        group.active_state_slots = None
        group.scratch_state_slots = None
        group.state_sub_pool = None

    def _free_member_rows(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        self, group: OmniBeamGroup
    ) -> None:
        try:
            super()._free_member_rows(group)
        finally:
            self.release_owned_state_slots(group)

    def _retire_group(  # noqa: leading-underscore  # SGLang BeamCoordinator hook
        self, group: OmniBeamGroup
    ) -> None:
        was_retired = group.retired
        super()._retire_group(group)
        if was_retired:
            return
        else:
            pass
        with self.state_slot_lock:
            self.live_groups.pop(id(group), None)
        group.discard_staged_reads()
        self.release_owned_state_slots(group)

    def select_and_relay_decode(
        self, batch: ScheduleBatch, logits_output: LogitsProcessorOutput
    ) -> None:
        tail = batch.beam_tail
        if tail is None:
            return
        else:
            pass
        capture = logits_output.beam
        for entry_index, entry in enumerate(tail.entries):
            group = entry.group
            if group.retired or group.state != BeamGroupState.DECODING:
                continue
            else:
                pass
            logits = torch.cat(
                [
                    capture.leader_logits[entry_index : entry_index + 1],
                    capture.tail_logits[entry.start : entry.end],
                ]
            )
            is_final = group.next_step_is_final()
            next_token_ids, parent_indices = self.select_group_step(
                group, logits, batch.forward_iter
            )
            self._apply_survivors(  # noqa: leading-underscore  # SGLang BeamCoordinator helper
                group, next_token_ids, parent_indices, batch.forward_iter
            )
            self.select_leader_hidden(
                entry,
                logits_output,
                parent_indices if not is_final else group.last_final_parent_idx,
            )

    @staticmethod
    def select_leader_hidden(
        entry: object,
        logits_output: LogitsProcessorOutput,
        parent_indices: torch.Tensor | None,
    ) -> None:
        """Pair a beam leader's emitted token with the hidden row that produced it.

        A non-leader frontier row may win the step, so the member rows' hidden
        states must survive capture and replace the leader's own row.
        """
        hidden = getattr(logits_output, "hidden_states", None)
        tail_hidden = getattr(logits_output, "beam_hidden_tail", None)
        if hidden is None or tail_hidden is None or parent_indices is None:
            return
        else:
            pass
        parent = parent_indices[:1].to(device=tail_hidden.device, dtype=torch.long)
        start, end = entry.start, entry.end
        if end <= start:
            return
        else:
            pass
        tail_row = (parent + (start - 1)).clamp(min=start, max=end - 1)
        member_hidden = tail_hidden.index_select(0, tail_row)
        leader_hidden = hidden[entry.leader_idx : entry.leader_idx + 1].to(
            device=tail_hidden.device
        )
        broadcast_shape = (1,) + (1,) * (leader_hidden.dim() - 1)
        selected = torch.where(
            (parent == 0).view(broadcast_shape), leader_hidden, member_hidden
        )
        hidden[entry.leader_idx : entry.leader_idx + 1] = selected.to(
            device=hidden.device, dtype=hidden.dtype
        )


def append_encoder_beam_tail(batch: ScheduleBatch) -> None:
    """Append every live group's member rows after the request rows; each takes its leader's lengths, encoder length included."""
    assert batch.beam_tail is None
    entries: list[batch_tail.BeamTailEntry] = []
    member_rows: list[torch.Tensor] = []
    member_rows_cpu: list[torch.Tensor] = []
    # The leader row of every member row, in tail order.
    leader_rows: list[int] = []
    for leader_row, req in enumerate(batch.reqs):
        group = req.beam_group
        if group is None or group.member_rows is None or group.retired:
            continue
        else:
            pass
        start = len(leader_rows)
        leader_rows.extend([leader_row] * group.num_member_rows)
        entries.append(
            batch_tail.BeamTailEntry(group, leader_row, start, len(leader_rows))
        )
        member_rows.append(group.member_rows)
        member_rows_cpu.append(group.member_rows_cpu)
    if not entries:
        return
    else:
        pass
    # note (zhumengzhiren): one gather per tensor; repeat_interleave on the device reads its repeat counts back to size the output, which waits for the stream.
    leader_rows_device = async_h2d(leader_rows, dtype=torch.int64, device=batch.device)
    leader_rows_cpu = torch.tensor(leader_rows, dtype=torch.int64)
    batch.req_pool_indices = torch.cat([batch.req_pool_indices, *member_rows])
    batch.req_pool_indices_cpu = torch.cat(
        [batch.req_pool_indices_cpu, *member_rows_cpu]
    )
    batch.seq_lens = torch.cat([batch.seq_lens, batch.seq_lens[leader_rows_device]])
    if batch.seq_lens_cpu is not None:
        batch.seq_lens_cpu = torch.cat(
            [batch.seq_lens_cpu, batch.seq_lens_cpu[leader_rows_cpu]]
        )
    else:
        pass
    batch.orig_seq_lens = torch.cat(
        [batch.orig_seq_lens, batch.orig_seq_lens[leader_rows_device]]
    )
    batch.seq_lens_sum = None
    multimodal_inputs = getattr(batch, "multimodal_inputs", None)
    if multimodal_inputs is not None:
        extended_mm_inputs = list(multimodal_inputs)
        for entry in entries:
            extended_mm_inputs.extend(
                [multimodal_inputs[entry.leader_idx]] * (entry.end - entry.start)
            )
        batch.multimodal_inputs = extended_mm_inputs
    else:
        pass
    batch.beam_tail = batch_tail.BeamTail(
        num_base_rows=len(batch.reqs), entries=entries
    )
    if batch.model_config.is_encoder_decoder:
        batch.encoder_lens = torch.cat(
            [batch.encoder_lens, batch.encoder_lens[leader_rows_device]]
        )
        batch.encoder_lens_cpu = batch.encoder_lens_cpu + [
            batch.encoder_lens_cpu[row] for row in leader_rows
        ]
    else:
        pass


def strip_encoder_beam_tail(batch: ScheduleBatch) -> None:
    """Restore the one-row-per-request layout, encoder lengths included."""
    tail = batch.beam_tail
    if tail is not None and batch.model_config.is_encoder_decoder:
        batch.encoder_lens = batch.encoder_lens[: tail.num_base_rows]
        batch.encoder_lens_cpu = batch.encoder_lens_cpu[: tail.num_base_rows]
    else:
        pass
    if tail is not None and getattr(batch, "multimodal_inputs", None) is not None:
        batch.multimodal_inputs = batch.multimodal_inputs[: tail.num_base_rows]
    else:
        pass
    batch_tail.strip_beam_tail(batch)


def capture_beam_logits(
    batch: ScheduleBatch,
    forward_batch: ForwardBatch,
    logits_output: LogitsProcessorOutput | None,
) -> None:
    """Keep the beam rows' logits that sampling rewrites; a decode batch also splits its member rows off the request rows."""
    if logits_output is None or logits_output.next_token_logits is None:
        return
    elif batch.beam_tail is not None:
        num_base_rows = batch.beam_tail.num_base_rows
        logits = logits_output.next_token_logits
        logits_output.next_token_logits = logits[:num_base_rows]
        # note (zhumengzhiren): index_select with a pinned index copies the rows without the blocking copy a list index takes.
        leader_index = async_h2d(
            [entry.leader_idx for entry in batch.beam_tail.entries],
            dtype=torch.int64,
            device=logits.device,
        )
        normalizer = logits_output.beam_normalizer
        logits_output.beam = BeamLogitsCapture(
            leader_logits=logits.index_select(0, leader_index),
            tail_logits=logits[num_base_rows:],
            leader_normalizer=(
                normalizer.index_select(0, leader_index)
                if normalizer is not None
                else None
            ),
            tail_normalizer=(
                normalizer[num_base_rows:].clone() if normalizer is not None else None
            ),
        )
        logits_output.beam_normalizer = None
        if logits_output.hidden_states is not None:
            hidden_states = logits_output.hidden_states
            logits_output.hidden_states = hidden_states[:num_base_rows]
            logits_output.beam_hidden_tail = hidden_states[num_base_rows:]
        else:
            pass
        forward_batch.positions = forward_batch.positions[:num_base_rows]
    elif forward_batch.forward_mode.is_extend():
        leader_rows = [
            row for row, req in enumerate(batch.reqs) if req.beam_group is not None
        ]
        if leader_rows:
            leader_index = async_h2d(
                leader_rows,
                dtype=torch.int64,
                device=logits_output.next_token_logits.device,
            )
            normalizer = logits_output.beam_normalizer
            logits_output.beam = BeamLogitsCapture(
                leader_logits=logits_output.next_token_logits.index_select(
                    0, leader_index
                ),
                leader_rows=leader_rows,
                leader_normalizer=(
                    normalizer.index_select(0, leader_index)
                    if normalizer is not None
                    else None
                ),
            )
            logits_output.beam_normalizer = None
        else:
            pass
    else:
        pass


def install_encoder_beam_tail() -> None:
    # note (zhumengzhiren): ScheduleBatch calls these module functions directly, and decode allocation reads encoder_lens for every row.
    schedule_batch_module.append_beam_tail = append_encoder_beam_tail
    schedule_batch_module.strip_beam_tail = strip_encoder_beam_tail


__all__ = [
    "OmniBeamCoordinator",
    "OmniBeamGroup",
    "beam_hypotheses",
    "capture_beam_logits",
    "install_encoder_beam_tail",
    "select_beam_candidates",
    "select_final_beam_candidates",
    "strip_encoder_beam_tail",
]
