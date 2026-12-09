# SPDX-License-Identifier: Apache-2.0
"""Tests for the target worker SGLang's draft workers call."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
import torch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from sglang_omni.speculative.target_worker import SpeculativeTargetWorker


class TargetRunner:
    """Narrows the hidden states each forward hands the draft, as a runner sharing the capture does."""

    def __init__(self, model_worker: SimpleNamespace) -> None:
        self.tp_worker = model_worker
        self.hook_calls: list[
            tuple[SimpleNamespace, SimpleNamespace | None, list[str]]
        ] = []

    def prepare_and_forward(
        self,
        forward_batch: SimpleNamespace,
        batch: SimpleNamespace,
        requests: list[SimpleNamespace],
        is_prefill: bool,
    ) -> GenerationBatchResult:
        return GenerationBatchResult(
            logits_output=SimpleNamespace(hidden_states=torch.zeros(2, 4)),
            next_token_ids=torch.tensor([7, 8]),
        )

    def post_speculative_target_forward(
        self,
        result: GenerationBatchResult,
        forward_batch: SimpleNamespace,
        schedule_batch: SimpleNamespace | None,
        requests: list[SimpleNamespace],
    ) -> None:
        self.hook_calls.append(
            (
                forward_batch,
                schedule_batch,
                [request.request_id for request in requests],
            )
        )
        result.logits_output.hidden_states = result.logits_output.hidden_states[..., :2]


def test_every_target_forward_runs_the_runner_hook_before_the_draft_reads_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the hook on prefill the talker's prompt rows are never stored, and
    without it on verify the draft reads the talker's layer as one of its own."""
    prefill_forward_batch = SimpleNamespace(iteration_ids=None)
    monkeypatch.setattr(
        ForwardBatch,
        "init_new",
        staticmethod(lambda batch, model_runner, **options: prefill_forward_batch),
    )
    model_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            forward=lambda forward_batch: SimpleNamespace(
                logits_output=SimpleNamespace(
                    hidden_states=torch.zeros(3, 4), next_token_logits=None
                ),
                can_run_graph=False,
                expert_distribution_metrics=None,
                routed_experts_output=None,
                indexer_topk_output=None,
                kv_weight_version_record=None,
            )
        ),
        model_config=None,
        device="cpu",
        random_seed=0,
    )
    target_worker = SpeculativeTargetWorker(model_worker, SpeculativeAlgorithm.DFLASH)
    runner = TargetRunner(model_worker)
    target_worker.attach_runner(runner)
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(rid="request-a", omni_data=None),
            SimpleNamespace(rid="request-b", omni_data=None),
        ],
        is_prefill_only=False,
    )
    verify_forward_batch = SimpleNamespace(
        iteration_ids=None,
        apply_deprecated_skip_attn_backend_init=lambda skip_attn_backend_init: None,
        ragged_verify_layout=None,
    )

    prefill = target_worker.forward_batch_generation(batch)
    verify = target_worker.forward_batch_generation(
        None, forward_batch=verify_forward_batch, is_verify=True
    )

    assert runner.hook_calls == [
        (prefill_forward_batch, batch, ["request-a", "request-b"]),
        (verify_forward_batch, None, []),
    ]
    assert prefill.logits_output.hidden_states.shape == (2, 2)
    assert verify.logits_output.hidden_states.shape == (3, 2)


def test_prefill_hands_the_draft_its_kv_location_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draft workers ask the target prefill for its KV location plan; the adapter
    refused the keyword, so every draft failed on its first request."""
    iteration_ids = SimpleNamespace()
    forward_batch = SimpleNamespace(iteration_ids=iteration_ids)
    monkeypatch.setattr(
        ForwardBatch,
        "init_new",
        staticmethod(lambda batch, model_runner, **options: forward_batch),
    )
    model_worker = SimpleNamespace(
        model_runner=None, model_config=None, device="cpu", random_seed=0
    )
    target_worker = SpeculativeTargetWorker(model_worker, SpeculativeAlgorithm.DFLASH)
    target_worker.attach_runner(TargetRunner(model_worker))
    batch = SimpleNamespace(
        reqs=[
            SimpleNamespace(rid="request-a", omni_data=None),
            SimpleNamespace(rid="request-b", omni_data=None),
        ],
        is_prefill_only=False,
    )

    planned = target_worker.forward_batch_generation(batch, return_iteration_ids=True)
    unplanned = target_worker.forward_batch_generation(batch)

    assert planned.iteration_ids is iteration_ids
    assert unplanned.iteration_ids is None
    assert planned.next_token_ids.tolist() == [7, 8]


class VerifyRunner:
    def __init__(
        self,
        model_worker: SimpleNamespace,
        takes_logits_hooks: bool,
        repetition_penalty_owner: Literal["draft_worker", "verify_logits"] | None,
        masks_min_p: bool = False,
    ) -> None:
        self.tp_worker = model_worker
        self.speculative_verify_takes_logits_hooks = takes_logits_hooks
        self.speculative_repetition_penalty_owner = repetition_penalty_owner
        self.speculative_verify_masks_min_p = masks_min_p
        self.applied_hooks: list[str] = []

    def apply_speculative_verify_logits(
        self,
        logits_output: SimpleNamespace,
        requests: list[SimpleNamespace],
        rows_per_request: int,
    ) -> None:
        self.applied_hooks.append(f"logits hooks, {rows_per_request} rows per request")

    def apply_speculative_repetition_penalty(
        self,
        verify_logits: torch.Tensor,
        verify_batch: SimpleNamespace,
        requests: list[SimpleNamespace],
    ) -> None:
        self.applied_hooks.append(f"repetition penalty on {tuple(verify_logits.shape)}")

    def apply_speculative_min_p(
        self, verify_logits: torch.Tensor, requests: list[SimpleNamespace]
    ) -> None:
        self.applied_hooks.append(f"min_p mask on {tuple(verify_logits.shape)}")

    def post_speculative_target_forward(
        self,
        result: GenerationBatchResult,
        forward_batch: SimpleNamespace,
        schedule_batch: None,
        requests: list[SimpleNamespace],
    ) -> None:
        pass


@pytest.mark.parametrize(
    (
        "takes_logits_hooks",
        "repetition_penalty_owner",
        "verify_rows",
        "ragged_verify_layout",
        "applied_hooks",
    ),
    [
        (True, None, 6, None, ["logits hooks, 3 rows per request"]),
        (False, "verify_logits", 6, None, ["repetition penalty on (2, 3, 5)"]),
        (False, "draft_worker", 6, None, []),
        # A compact verify packs 2 and 3 rows and pads them to a 7-row graph tier.
        (True, "verify_logits", 7, SimpleNamespace(), []),
    ],
)
def test_verify_rows_take_only_the_hooks_their_runner_opted_into(
    takes_logits_hooks: bool,
    repetition_penalty_owner: Literal["draft_worker", "verify_logits"] | None,
    verify_rows: int,
    ragged_verify_layout: SimpleNamespace | None,
    applied_hooks: list[str],
) -> None:
    """A runner whose draft worker applies the penalty must not get the shared one too, and the penalty sees one block per request.

    A compact verify takes no hooks: its graph epilogue copies the logits first, so
    the scheduler admits only requests whose hooks would change nothing.
    """
    verify_output = SimpleNamespace(
        logits_output=SimpleNamespace(next_token_logits=torch.zeros(verify_rows, 5)),
        can_run_graph=False,
        expert_distribution_metrics=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
    )
    model_worker = SimpleNamespace(
        model_runner=SimpleNamespace(forward=lambda forward_batch: verify_output),
        model_config=None,
        device="cpu",
        random_seed=0,
    )
    target_worker = SpeculativeTargetWorker(model_worker, SpeculativeAlgorithm.DFLASH)
    runner = VerifyRunner(model_worker, takes_logits_hooks, repetition_penalty_owner)
    target_worker.attach_runner(runner)
    target_worker.verify_requests = [SimpleNamespace(), SimpleNamespace()]
    verify_batch = SimpleNamespace(
        apply_deprecated_skip_attn_backend_init=lambda skip_attn_backend_init: None,
        iteration_ids=None,
        ragged_verify_layout=ragged_verify_layout,
    )

    target_worker.forward_batch_generation(None, verify_batch, is_verify=True)

    assert runner.applied_hooks == applied_hooks


@pytest.mark.parametrize(
    ("algorithm", "keeps_relaxed_penalty"),
    [(SpeculativeAlgorithm.EAGLE, False), (SpeculativeAlgorithm.DFLASH, True)],
)
def test_an_eagle_verify_leaves_repetition_penalty_to_the_exact_one(
    algorithm: SpeculativeAlgorithm, keeps_relaxed_penalty: bool
) -> None:
    """SGLang's EAGLE sampler scales verify rows by its relaxed penalty, so the exactly penalized rows drop it."""
    verify_output = SimpleNamespace(
        logits_output=SimpleNamespace(next_token_logits=torch.zeros(6, 5)),
        can_run_graph=False,
        expert_distribution_metrics=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
    )
    model_worker = SimpleNamespace(
        model_runner=SimpleNamespace(forward=lambda forward_batch: verify_output),
        model_config=None,
        device="cpu",
        random_seed=0,
    )
    target_worker = SpeculativeTargetWorker(model_worker, algorithm)
    runner = VerifyRunner(model_worker, False, "verify_logits")
    target_worker.attach_runner(runner)
    target_worker.verify_requests = [SimpleNamespace(), SimpleNamespace()]
    relaxed_penalty = torch.full((2, 5), 1.2)
    verify_batch = SimpleNamespace(
        apply_deprecated_skip_attn_backend_init=lambda skip_attn_backend_init: None,
        iteration_ids=None,
        ragged_verify_layout=None,
        sampling_info=SimpleNamespace(acc_scaling_penalties=relaxed_penalty),
    )

    target_worker.forward_batch_generation(None, verify_batch, is_verify=True)

    assert runner.applied_hooks == ["repetition penalty on (2, 3, 5)"]
    if keeps_relaxed_penalty:
        assert verify_batch.sampling_info.acc_scaling_penalties is relaxed_penalty
    else:
        assert verify_batch.sampling_info.acc_scaling_penalties is None


def test_a_verify_masks_min_p_after_the_penalty_it_scales_by() -> None:
    """Plain sampling applies min_p to the penalized distribution, so the mask comes last."""
    verify_output = SimpleNamespace(
        logits_output=SimpleNamespace(next_token_logits=torch.zeros(6, 5)),
        can_run_graph=False,
        expert_distribution_metrics=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
    )
    model_worker = SimpleNamespace(
        model_runner=SimpleNamespace(forward=lambda forward_batch: verify_output),
        model_config=None,
        device="cpu",
        random_seed=0,
    )
    target_worker = SpeculativeTargetWorker(model_worker, SpeculativeAlgorithm.EAGLE3)
    runner = VerifyRunner(model_worker, True, "verify_logits", masks_min_p=True)
    target_worker.attach_runner(runner)
    target_worker.verify_requests = [SimpleNamespace(), SimpleNamespace()]
    verify_batch = SimpleNamespace(
        apply_deprecated_skip_attn_backend_init=lambda skip_attn_backend_init: None,
        iteration_ids=None,
        ragged_verify_layout=None,
        sampling_info=SimpleNamespace(acc_scaling_penalties=None),
    )

    target_worker.forward_batch_generation(None, verify_batch, is_verify=True)

    assert runner.applied_hooks == [
        "logits hooks, 3 rows per request",
        "repetition penalty on (2, 3, 5)",
        "min_p mask on (2, 3, 5)",
    ]
