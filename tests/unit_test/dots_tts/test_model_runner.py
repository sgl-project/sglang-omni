# SPDX-License-Identifier: Apache-2.0
"""Standalone and session request lifecycles in the acoustic runner."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock, patch

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from torch import nn

from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
    get_omni_prefill_inputs,
)
from sglang_omni.models.dots_tts.flow_head import DotsFlowStep, DotsTTSFlowHead
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.payload_types import DotsTTSState
from sglang_omni.models.dots_tts.request_builders import (
    build_incremental_dots_tts_request,
)
from sglang_omni.models.dots_tts.streaming import DotsSessionAdapter
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity
from sglang_omni.scheduling.sglang_backend.ar_session import ARSessionBridge
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan
from tests.unit_test.fixtures.accelerator import require_cuda
from tests.unit_test.fixtures.ar_session import ar_session_scheduler


def make_runner() -> DotsTTSModelRunner:
    worker = SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=None))
    with patch(
        "sglang_omni.model_runner.base.current_platform.get_device",
        return_value=torch.device("cpu"),
    ):
        return DotsTTSModelRunner(worker, Mock())


def test_dots_stale_close_cannot_release_reopened_turn() -> None:
    scheduler = ar_session_scheduler()
    scheduler.max_running_requests = 1
    scheduler.session_controller.open.return_value = SimpleNamespace(success=True)
    runner = Mock(spec=DotsTTSModelRunner)
    adapter = DotsSessionAdapter(runner)
    bridge = ARSessionBridge(scheduler, adapter)
    scheduler.session_bridge = bridge
    first = SessionIdentity("turn")
    second = SessionIdentity("turn", open_index=2)
    adapter.open_session(bridge, first)
    adapter.close_session(bridge, first)
    adapter.open_session(bridge, second)
    with pytest.raises(ValueError, match="stale"):
        adapter.close_session(bridge, first)
    runner.release_session.assert_called_once_with("turn")
    adapter.close_session(bridge, second)
    assert runner.release_session.call_count == 2


def test_dots_abort_callback_clears_flow_state() -> None:
    flow_state = SimpleNamespace(slot=0)
    released: list[SimpleNamespace] = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
        is_incremental_session=False,
    )
    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.reset_request("req-1")
    runner.reset_request("req-1")

    assert not request_data.pending_feedback_queue
    assert not runner.request_data
    assert request_data.flow_state is None
    assert released == [flow_state]


def test_dots_finish_callback_releases_flow_state_once() -> None:
    flow_state = SimpleNamespace(slot=0)
    released: list[SimpleNamespace] = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
        is_incremental_session=False,
    )
    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.on_request_finished("req-1", request_data)
    runner.reset_request("req-1")

    assert not runner.request_data
    assert request_data.flow_state is None
    assert released == [flow_state]


def test_dots_post_prefill_skips_prefill_only_batch() -> None:
    runner = make_runner()

    runner.post_prefill(
        result=object(),
        forward_batch=object(),
        schedule_batch=SimpleNamespace(is_prefill_only=True),
        requests=[object()],
    )


def test_dots_prefill_batches_request_embeddings_in_scheduler_order() -> None:
    old_flow_state = SimpleNamespace(slot=0)
    suspended: list[SimpleNamespace] = []
    restored_rng: list[int | torch.Tensor | None] = []

    class Flow:
        def suspend_request(self, state: SimpleNamespace) -> torch.Tensor:
            suspended.append(state)
            return torch.tensor([7], dtype=torch.uint8)

        def new_request(
            self,
            *,
            max_audio_patch_count: int,
            prompt_latents: torch.Tensor | None,
            speaker_embedding: torch.Tensor | None,
            speaker_scale: float,
            rng: int | torch.Tensor | None,
        ) -> tuple[SimpleNamespace, torch.Tensor | None]:
            restored_rng.append(rng)
            prompt = torch.full((1, 1, 4), speaker_scale)
            return SimpleNamespace(slot=1), prompt

        def replay_feedback(
            self, state: SimpleNamespace, decoded_latent_patches: list[torch.Tensor]
        ) -> torch.Tensor:
            return torch.full((len(decoded_latent_patches), 4), 33.0)

    model = SimpleNamespace(
        flow=Flow(),
        get_input_embeddings=lambda: nn.Embedding.from_pretrained(
            torch.arange(40, dtype=torch.float32).reshape(10, 4)
        ),
    )
    runner = make_runner()
    runner.model = model

    def request(request_id: str, speaker_scale: float) -> SimpleNamespace:
        retracted = request_id == "a"
        data = SimpleNamespace(
            is_incremental_session=False,
            flow_state=old_flow_state if retracted else None,
            generation_schedule=torch.tensor([[1, 2, 3]]),
            span_positions=torch.tensor([1, 2]),
            prompt_span_positions=torch.tensor([1]),
            prefill_end=3,
            pending_feedback_queue=deque(),
            decoded_latent_patches=([torch.full((1, 2, 2), 5.0)] if retracted else []),
            req=SimpleNamespace(
                prefix_len=0,
                extend_len=4 if retracted else 3,
                output_ids=[3] if retracted else [],
                is_retracted=retracted,
            ),
            state=SimpleNamespace(
                prompt_latents=torch.zeros(1, 4, 2),
                speaker_embedding=torch.zeros(1, 8),
                speaker_scale=speaker_scale,
                seed=42,
            ),
        )
        return SimpleNamespace(request_id=request_id, data=data)

    requests = [request("a", 11.0), request("b", 22.0)]
    runner.request_data = {"a": requests[0].data}
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3, 3, 1, 2, 3]),
        input_embeds=None,
        replace_embeds=None,
        mm_inputs=None,
    )

    runner.retain_prefill_input_embeds = True

    def forward(batch: SimpleNamespace) -> SimpleNamespace:
        assert batch.input_embeds is None
        assert batch.mm_inputs is None
        assert get_omni_prefill_inputs(batch) is not None
        return SimpleNamespace()

    runner.tp_worker = SimpleNamespace(forward_batch_generation=forward)
    runner.prepare_and_forward(
        forward_batch, SimpleNamespace(is_prefill_only=True), requests, is_prefill=True
    )

    assert get_omni_prefill_inputs(forward_batch) is None
    embeddings = runner.retained_prefill_input_embeds
    assert embeddings is not None
    assert embeddings.shape == (7, 4)
    torch.testing.assert_close(embeddings[1], torch.full((4,), 11.0))
    torch.testing.assert_close(embeddings[3], torch.full((4,), 33.0))
    torch.testing.assert_close(embeddings[5], torch.full((4,), 22.0))
    assert suspended == [old_flow_state]
    torch.testing.assert_close(restored_rng[0], torch.tensor([7], dtype=torch.uint8))
    assert restored_rng[1] == 42


def test_dots_prefill_failure_releases_materialized_slots() -> None:
    flow_state = SimpleNamespace(slot=0)
    released: list[SimpleNamespace] = []

    class Flow:
        calls = 0

        def new_request(
            self,
            *,
            max_audio_patch_count: int,
            prompt_latents: torch.Tensor | None,
            speaker_embedding: torch.Tensor | None,
            speaker_scale: float,
            rng: int | torch.Tensor | None,
        ) -> tuple[SimpleNamespace, torch.Tensor | None]:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("materialize failed")
            else:
                return flow_state, None

        release_request = released.append

    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=Flow(),
        get_input_embeddings=lambda: nn.Embedding(10, 4),
    )

    def request(request_id: str) -> SimpleNamespace:
        data = SimpleNamespace(
            flow_state=None,
            is_incremental_session=False,
            generation_schedule=torch.tensor([[1, 2, 3]]),
            span_positions=torch.tensor([1]),
            prompt_span_positions=None,
            prefill_end=3,
            pending_feedback_queue=deque(),
            decoded_latent_patches=[],
            req=SimpleNamespace(
                prefix_len=0,
                extend_len=3,
                output_ids=[],
                is_retracted=False,
            ),
            state=SimpleNamespace(
                prompt_latents=None,
                speaker_embedding=None,
                speaker_scale=1.0,
                seed=42,
            ),
        )
        return SimpleNamespace(request_id=request_id, data=data)

    requests = [request("a"), request("b")]
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2, 3, 1, 2, 3]), input_embeds=None
    )

    with pytest.raises(RuntimeError, match="materialize failed"):
        runner.before_prefill(forward_batch, object(), requests)

    assert released == [flow_state]
    assert requests[0].data.flow_state is None


def decode_request(request_id: str, fill: float) -> SimpleNamespace:
    feedback = torch.full((1, 4), fill)
    return SimpleNamespace(
        request_id=request_id,
        data=SimpleNamespace(pending_feedback_queue=deque([feedback])),
    )


def test_dots_before_decode_writes_graph_feedback_buffer_in_batch_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = torch.zeros(4, 4)
    stack = Mock(wraps=torch.stack)
    monkeypatch.setattr(torch, "stack", stack)
    runner = make_runner()
    runner.model = SimpleNamespace(
        graph_feedback_buffer=buffer,
        parameters=lambda: iter([torch.zeros(1, dtype=torch.float32)]),
    )
    forward_batch = SimpleNamespace(input_ids=torch.tensor([0, 0]), input_embeds=None)

    runner.before_decode(
        forward_batch, object(), [decode_request("a", 5.0), decode_request("b", 6.0)]
    )

    torch.testing.assert_close(buffer[0], torch.full((4,), 5.0))
    torch.testing.assert_close(buffer[1], torch.full((4,), 6.0))
    torch.testing.assert_close(buffer[2], torch.zeros(4))
    assert stack.call_count == 1
    assert stack.call_args.kwargs["out"].data_ptr() == buffer.data_ptr()
    assert forward_batch.input_embeds is None


def test_dots_before_decode_without_buffer_sets_forward_batch_embeds() -> None:
    runner = make_runner()
    runner.model = SimpleNamespace(
        graph_feedback_buffer=None,
        parameters=lambda: iter([torch.zeros(1, dtype=torch.float32)]),
    )
    forward_batch = SimpleNamespace(input_ids=torch.tensor([0]), input_embeds=None)

    runner.before_decode(forward_batch, object(), [decode_request("a", 9.0)])

    torch.testing.assert_close(forward_batch.input_embeds, torch.full((1, 4), 9.0))


def test_dots_post_decode_resolve_applies_batched_eos_finish() -> None:
    finished_token = object()

    class Flow:
        is_batched = True

        decode_batch = Mock(
            return_value=[
                DotsFlowStep(
                    feedback_embedding=torch.zeros(4),
                    latent_patch=torch.zeros(1, 2, 2),
                    finished=False,
                    emit=True,
                ),
                DotsFlowStep(
                    feedback_embedding=torch.ones(4),
                    latent_patch=torch.ones(1, 2, 2),
                    finished=False,
                    emit=True,
                ),
            ]
        )

        def resolve_batched_eos(self) -> list[bool]:
            return [False, True]

    runner = make_runner()
    runner.model = SimpleNamespace(flow=Flow())

    def request(request_id: str, control_token_id: int) -> SimpleNamespace:
        return SimpleNamespace(
            request_id=request_id,
            data=SimpleNamespace(
                flow_state=SimpleNamespace(slot=0),
                is_incremental_session=False,
                pending_feedback_queue=deque(),
                decoded_latent_patches=[],
                latent_patches=[],
                latest_latent_patch=None,
                control_token_id=control_token_id,
                state=SimpleNamespace(
                    num_steps=2,
                    ode_method="euler",
                    guidance_scale=1.0,
                    eos_threshold=0.5,
                ),
                req=SimpleNamespace(finished_reason=None),
            ),
        )

    requests = [request("a", 7), request("b", 9)]
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.zeros(2, 4)),
        next_token_ids=None,
    )

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(
            "sglang_omni.models.dots_tts.model_runner.FINISH_MATCHED_TOKEN",
            lambda token_id: (finished_token, token_id),
        )
        runner.post_decode(result, object(), object(), requests)

    assert requests[0].data.req.finished_reason is None
    assert requests[1].data.req.finished_reason == (finished_token, 9)
    assert result.next_token_ids.tolist() == [7, 9]
    assert len(requests[0].data.pending_feedback_queue) == 1
    assert len(requests[1].data.latent_patches) == 1


def test_dots_post_decode_resolve_uses_step_finished_for_single_request() -> None:
    finished_token = object()

    class Flow:
        is_batched = False

        decode_batch = Mock(
            return_value=[
                DotsFlowStep(
                    feedback_embedding=torch.zeros(4),
                    latent_patch=torch.zeros(1, 2, 2),
                    finished=True,
                    emit=True,
                )
            ]
        )

        def resolve_batched_eos(self) -> list[bool]:
            raise AssertionError("single-request path must not resolve batched EOS")

    runner = make_runner()
    runner.model = SimpleNamespace(flow=Flow())
    request = SimpleNamespace(
        request_id="a",
        data=SimpleNamespace(
            flow_state=SimpleNamespace(slot=0),
            is_incremental_session=False,
            pending_feedback_queue=deque(),
            decoded_latent_patches=[],
            latent_patches=[],
            latest_latent_patch=None,
            control_token_id=3,
            state=SimpleNamespace(
                num_steps=2,
                ode_method="euler",
                guidance_scale=1.0,
                eos_threshold=0.5,
            ),
            req=SimpleNamespace(finished_reason=None),
        ),
    )
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.zeros(1, 4)),
        next_token_ids=None,
    )

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(
            "sglang_omni.models.dots_tts.model_runner.FINISH_MATCHED_TOKEN",
            lambda token_id: (finished_token, token_id),
        )
        runner.post_decode(result, object(), object(), [request])

    assert request.data.req.finished_reason == (finished_token, 3)


HIDDEN_SIZE = 4


class SessionFlow(DotsTTSFlowHead):
    """Batched flow head stand-in: the EOS probability is sigmoid(hidden[0])."""

    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.prepare_batched_eos_staging(2, torch.device("cpu"))
        self.eos_proj = nn.Linear(HIDDEN_SIZE, 2)
        with torch.no_grad():
            self.eos_proj.weight.zero_()
            self.eos_proj.weight[1, 0] = 1.0
            self.eos_proj.bias.zero_()
        self.tail = SimpleNamespace(note_decode_cycle=lambda: None)
        self.slots_created = 0
        self.released: list[SimpleNamespace] = []
        self.seeds: list[int | torch.Tensor | None] = []

    def new_batched_request(
        self,
        *,
        prompt_latents: torch.Tensor | None,
        speaker_embedding: torch.Tensor | None,
        speaker_scale: float,
        rng: int | torch.Tensor | None,
    ) -> tuple[SimpleNamespace, torch.Tensor | None]:
        self.seeds.append(rng)
        self.slots_created += 1
        return SimpleNamespace(slot=self.slots_created - 1), None

    def sample_patches(
        self,
        slots: list[int],
        *,
        hidden_states: torch.Tensor,
        guidance_scales: list[float],
        preroll_patches: dict[int, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        samples = torch.ones(len(slots), 2, 2)
        for row, patch in (preroll_patches or {}).items():
            samples[row] = patch
        return samples

    def encode_patches(
        self, slots: list[int], normalized_patches: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return normalized_patches * 10.0, normalized_patches.reshape(len(slots), -1)

    def release_request(self, state: SimpleNamespace) -> None:
        self.released.append(state)


def session_runner() -> tuple[DotsTTSModelRunner, SessionFlow]:
    flow = SessionFlow()
    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=flow,
        get_input_embeddings=lambda: nn.Embedding.from_pretrained(
            torch.arange(64, dtype=torch.float32).reshape(16, HIDDEN_SIZE)
        ),
        parameters=lambda: iter([torch.zeros(1)]),
    )
    return runner, flow


def session_unit(
    request_id: str,
    input_ids: list[int],
    fill_ids: list[int],
    *,
    check_eos: bool = False,
    preroll_patches: tuple[torch.Tensor, ...] = (),
    session_id: str = "session",
) -> SimpleNamespace:
    state = DotsTTSState(vocab_size=16, eos_threshold=0.5, guidance_scale=1.0, seed=37)
    data = build_incremental_dots_tts_request(
        StagePayload(
            request_id=request_id,
            request=OmniRequest(inputs={}, params={}),
            data={},
        ),
        session_id=session_id,
        input_ids=input_ids,
        vocab_size=16,
        control_token_id=9,
        max_new_tokens=4,
        state=state,
        check_eos=check_eos,
        preroll_patches=preroll_patches,
        max_audio_patches=64,
    )
    # The scheduler owns the session history that precedes this unit's tokens.
    data.req = SimpleNamespace(
        get_fill_ids=lambda: list(fill_ids), finished_reason=None
    )
    return SimpleNamespace(request_id=request_id, data=data)


def prefill_unit(
    runner: DotsTTSModelRunner,
    request: SimpleNamespace,
    *,
    prefix_len: int,
    eos_logit: float,
) -> SimpleNamespace:
    extend_len = len(request.data.req.get_fill_ids()) - prefix_len
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor(request.data.req.get_fill_ids()[prefix_len:]),
        input_embeds=None,
        replace_embeds=None,
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
    )
    runner.before_prefill(forward_batch, None, [request])
    hidden = torch.zeros(extend_len, HIDDEN_SIZE)
    hidden[-1, 0] = eos_logit
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=hidden), next_token_ids=None
    )
    runner.post_prefill(result, forward_batch, None, [request])
    return result


def decode_unit(
    runner: DotsTTSModelRunner, request: SimpleNamespace, *, eos_logit: float
) -> SimpleNamespace:
    hidden = runner.model.flow.eos_proj.weight.new_zeros((1, HIDDEN_SIZE))
    hidden[0, 0] = eos_logit
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=hidden), next_token_ids=None
    )
    runner.post_decode(result, None, None, [request])
    return result


@pytest.mark.parametrize(
    ("incremental", "failure"),
    [
        (True, "sample_patches"),
        (True, "encode_patches"),
        (True, "feedback"),
        (False, "feedback"),
    ],
)
def test_failed_launch_releases_only_its_own_eos(
    incremental: bool, failure: str
) -> None:
    runner, flow = session_runner()
    flow.tail.spec = SimpleNamespace(patch_capacity=64)

    def request(name: str) -> SimpleNamespace:
        unit = session_unit(name, [1], [1], check_eos=True, session_id=name)
        unit.data.is_incremental_session = incremental
        unit.data.flow_state = SimpleNamespace(
            slot=0,
            suppress_first_eos_check=False,
            decoded_patches=0,
            drop_regenerated_prompt_patch=False,
        )
        return unit

    failed = request("failed")
    flow.batched_nfe = failed.data.state.num_steps
    flow.stage_batched_eos(torch.tensor([True]))
    with pytest.raises(RuntimeError, match="before resolve_batched_eos"):
        decode_unit(runner, failed, eos_logit=-10.0)
    assert flow.resolve_batched_eos() == [True]

    with pytest.MonkeyPatch.context() as patcher:
        error = RuntimeError("launch failed")
        if failure == "feedback":
            failed.data.pending_feedback_queue = Mock()
            failed.data.pending_feedback_queue.append.side_effect = error
        else:
            patcher.setattr(flow, failure, Mock(side_effect=error))
        with pytest.raises(RuntimeError, match="launch failed"):
            decode_unit(runner, failed, eos_logit=-10.0)
    assert not flow.has_pending_batched_eos
    following = request("following")
    decode_unit(runner, following, eos_logit=10.0)
    assert following.data.req.finished_reason is not None
    assert not flow.has_pending_batched_eos


def test_incremental_eos_keeps_float_probability_near_threshold() -> None:
    runner, flow = session_runner()
    flow.eos_proj.to(torch.bfloat16)
    request = session_unit("eos", [1], [1], check_eos=True)
    request.data.state.eos_threshold = 0.5005
    prefill_unit(runner, request, prefix_len=0, eos_logit=0.003)
    assert request.data.eos_reached


def test_session_units_share_one_flow_slot_until_eos() -> None:
    """push, push, push, repeat, EOS: preroll fills the first patches and only EOS frees the slot."""
    runner, flow = session_runner()
    preroll = (torch.full((2, 2), 3.0), torch.full((2, 2), 4.0))

    first = session_unit("u1", [1], [1], preroll_patches=preroll)
    result = prefill_unit(runner, first, prefix_len=0, eos_logit=8.0)
    assert result.next_token_ids.tolist() == [9]
    assert first.data.req.finished_reason is None
    runner.on_request_finished("u1", first.data)

    second = session_unit("u2", [2], [1, 9, 2], preroll_patches=preroll)
    prefill_unit(runner, second, prefix_len=2, eos_logit=8.0)
    decode_unit(runner, second, eos_logit=8.0)
    runner.on_request_finished("u2", second.data)

    third = session_unit("u3", [3], [1, 9, 2, 9, 9, 3])
    prefill_unit(runner, third, prefix_len=5, eos_logit=8.0)
    runner.on_request_finished("u3", third.data)

    repeat = session_unit("u4", [], [1, 9, 2, 9, 9, 3, 9], check_eos=True)
    repeat.data.session_embedding_spans = [
        EmbeddingSpan(start=6, end=7, input_embeds=torch.ones(1, HIDDEN_SIZE))
    ]
    prefill_unit(runner, repeat, prefix_len=6, eos_logit=-8.0)
    assert repeat.data.req.finished_reason is None
    decode_unit(runner, repeat, eos_logit=8.0)

    assert flow.slots_created == 1
    assert flow.seeds == [37]
    torch.testing.assert_close(
        first.data.latent_patches[0], torch.full((1, 2, 2), 30.0)
    )
    torch.testing.assert_close(
        second.data.latent_patches[0], torch.full((1, 2, 2), 40.0)
    )
    torch.testing.assert_close(
        second.data.latent_patches[1], torch.full((1, 2, 2), 10.0)
    )
    assert second.data.decode_input_embeds is not None
    torch.testing.assert_close(
        torch.stack(second.data.decode_input_embeds),
        torch.stack([torch.full((HIDDEN_SIZE,), 4.0), torch.ones(HIDDEN_SIZE)]),
    )
    assert third.data.session_patch_index == 4
    # A unit without check_eos never finishes on EOS probability.
    assert third.data.eos_reached is False
    assert flow.released == []
    assert repeat.data.eos_reached is True
    assert repeat.data.req.finished_reason is not None

    runner.on_request_finished("u4", repeat.data)

    assert len(flow.released) == 1
    assert repeat.data.flow_state is None


@pytest.mark.parametrize("release_path", ["eos", "reset", "release_session"])
def test_session_slot_release_paths(
    release_path: Literal["eos", "reset", "release_session"],
) -> None:
    runner, flow = session_runner()
    unit = session_unit("u1", [1], [1], check_eos=release_path == "eos")
    prefill_unit(runner, unit, prefix_len=0, eos_logit=8.0)

    if release_path == "eos":
        runner.on_request_finished("u1", unit.data)
    elif release_path == "reset":
        runner.reset_request("u1")
    else:
        runner.release_session("session")

    assert len(flow.released) == 1
    next_unit = session_unit("u2", [2], [2])
    prefill_unit(runner, next_unit, prefix_len=0, eos_logit=-8.0)
    assert flow.slots_created == 2
    assert next_unit.data.session_patch_index == 1


@pytest.mark.parametrize(
    ("prefix_len", "spans", "expected_rows"),
    [
        (2, [], [[8.0, 9.0, 10.0, 11.0]]),
        (
            1,
            [
                EmbeddingSpan(start=0, end=1, input_embeds=torch.zeros(1, 4)),
                EmbeddingSpan(start=1, end=2, input_embeds=torch.full((1, 4), 7.0)),
            ],
            [[7.0, 7.0, 7.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
        ),
        (
            0,
            [EmbeddingSpan(start=1, end=2, input_embeds=torch.full((1, 4), 7.0))],
            [[4.0, 5.0, 6.0, 7.0], [7.0, 7.0, 7.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
        ),
    ],
    ids=["token_window", "feedback_and_token", "projected_spans"],
)
def test_session_prefill_embeds_the_batch_extend_window(
    prefix_len: int, spans: list[EmbeddingSpan], expected_rows: list[list[float]]
) -> None:
    runner, _flow = session_runner()
    unit = session_unit("u1", [2], [1, 0, 2])
    unit.data.session_embedding_spans = spans
    extend_len = 3 - prefix_len
    forward_batch = SimpleNamespace(
        input_ids=torch.tensor(unit.data.req.get_fill_ids()[prefix_len:]),
        input_embeds=None,
        replace_embeds=None,
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
    )

    runner.before_prefill(forward_batch, None, [unit])

    assert forward_batch.input_embeds is None
    inputs = get_omni_prefill_inputs(forward_batch)
    assert inputs is not None
    torch.testing.assert_close(inputs.input_embeds, torch.tensor(expected_rows))


@pytest.mark.parametrize("session_first", [False, True])
def test_decode_rejects_mixed_request_modes(session_first: bool) -> None:
    runner = make_runner()
    requests = [
        SimpleNamespace(data=SimpleNamespace(is_incremental_session=flag))
        for flag in (session_first, not session_first)
    ]
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.zeros(2, HIDDEN_SIZE))
    )
    with pytest.raises(
        ValueError, match="cannot batch session units with standalone requests"
    ):
        runner.post_decode_launch(result, None, requests)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.accelerator)]
)
def test_incremental_batch_only_projects_and_reads_eos_when_requested(
    device: str,
) -> None:
    if device == "cuda":
        require_cuda()
    else:
        pass
    runner, flow = session_runner()
    flow.to(device)
    flow.prepare_batched_eos_staging(2, torch.device(device))
    units = [
        session_unit(name, [1], [1], session_id=name) for name in ("first", "second")
    ]
    batch = SimpleNamespace(
        input_ids=torch.tensor([1, 1]),
        replace_embeds=None,
        extend_prefix_lens_cpu=[0, 0],
        extend_seq_lens_cpu=[1, 1],
    )
    runner.before_prefill(batch, None, units)
    result = SimpleNamespace(
        logits_output=SimpleNamespace(
            hidden_states=torch.ones(2, HIDDEN_SIZE, device=device)
        )
    )
    with patch.object(flow.eos_proj, "forward", wraps=flow.eos_proj.forward) as project:
        with (
            patch.object(
                torch.Tensor,
                "cpu",
                side_effect=AssertionError("unexpected host transfer"),
            ),
            patch.object(
                torch.Tensor,
                "tolist",
                side_effect=AssertionError("unexpected host read"),
            ),
        ):
            runner.post_decode(result, None, None, units)
        project.assert_not_called()
        assert [unit.data.eos_reached for unit in units] == [False, False]
        units[0].data.state.guidance_scale = 1.5
        for unit in units:
            unit.data.preroll_patches = (torch.zeros(2, 2), torch.full((2, 2), 3.0))
        units[1].data.check_eos = True
        with (
            patch.object(
                torch.Tensor,
                "cpu",
                side_effect=AssertionError("unexpected host transfer"),
            ),
            patch.object(flow, "sample_patches", wraps=flow.sample_patches) as sample,
        ):
            launch = runner.post_decode_launch(result, None, units)
        assert sample.call_args.kwargs["guidance_scales"] == [1.5, 1.0]
        assert set(sample.call_args.kwargs["preroll_patches"]) == {0}
        torch.testing.assert_close(
            units[0].data.latest_latent_patch, torch.full((1, 2, 2), 30.0)
        )
        torch.testing.assert_close(
            units[1].data.latest_latent_patch, torch.full((1, 2, 2), 10.0)
        )
        project.assert_called_once()
        assert flow.has_pending_batched_eos
        assert all(not unit.data.eos_reached for unit in units)
        assert all(unit.data.req.finished_reason is None for unit in units)
        with pytest.raises(RuntimeError, match="overwritten"):
            runner.post_decode_launch(result, None, units)
        runner.post_decode_resolve(launch, result, None, None, units)
    assert not flow.has_pending_batched_eos
    assert units[0].data.req.finished_reason is None
    assert units[1].data.req.finished_reason is not None
    assert [unit.data.eos_reached for unit in units] == [False, True]
    assert result.next_token_ids.tolist() == [9, 9]
    units[0].data.check_eos = True
    decode_unit(runner, units[0], eos_logit=0.0)
    assert units[0].data.req.finished_reason is None


@pytest.mark.parametrize("width", [1, 2], ids=["repeat", "push"])
def test_session_decode_replays_preserve_causal_kv_and_prefill_rows(width: int) -> None:
    runner, _flow = session_runner()
    prefixes = [1, 3]
    token_rows = [[9, 3][:width], [9, 4][:width]]
    units = [
        session_unit(str(i), tokens[1:], [0] * prefix + tokens, session_id=str(i))
        for i, (prefix, tokens) in enumerate(zip(prefixes, token_rows, strict=True))
    ]
    for i, unit in enumerate(units):
        unit.data.session_embedding_spans = [
            EmbeddingSpan(
                start=prefixes[i],
                end=prefixes[i] + 1,
                input_embeds=torch.full((1, HIDDEN_SIZE), 20.0 + i),
            )
        ]
    lengths = torch.tensor(prefixes) + width
    locations = torch.tensor([[8, 1][:width], [3, 6][:width]]).flatten()
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.tensor(token_rows).flatten(),
        req_pool_indices=torch.tensor([2, 0]),
        positions=torch.stack(
            [torch.arange(prefix, prefix + width) for prefix in prefixes]
        ).flatten(),
        seq_lens=lengths,
        seq_lens_cpu=lengths,
        seq_lens_sum=int(lengths.sum()),
        extend_seq_lens_cpu=[width, width],
        extend_prefix_lens_cpu=prefixes,
        out_cache_loc=locations,
    )
    runner.before_prefill(batch, None, units)
    expected_inputs = torch.tensor(
        [
            [[20.0] * 4, [12.0, 13.0, 14.0, 15.0]][:width],
            [[21.0] * 4, [16.0, 17.0, 18.0, 19.0]][:width],
        ]
    )
    expected_hidden = expected_inputs.cumsum(dim=1)
    feedback = torch.zeros(2, HIDDEN_SIZE)
    runner.model.graph_feedback_buffer = feedback
    runner.tp_worker.model_runner.decode_cuda_graph_runner = Mock(
        can_run_graph=Mock(return_value=True)
    )
    runner.tp_worker.model_runner.runner_ids = Mock()
    cache = torch.zeros(10, HIDDEN_SIZE)
    output_buffer = torch.zeros_like(feedback)
    calls = 0

    def forward(decode: ForwardBatch) -> SimpleNamespace:
        nonlocal calls
        assert decode.forward_mode == ForwardMode.DECODE
        torch.testing.assert_close(decode.req_pool_indices, batch.req_pool_indices)
        expected_lengths = torch.tensor(prefixes) + calls + 1
        torch.testing.assert_close(decode.seq_lens, expected_lengths)
        torch.testing.assert_close(decode.seq_lens_cpu, expected_lengths)
        torch.testing.assert_close(decode.positions, expected_lengths - 1)
        torch.testing.assert_close(decode.input_ids, torch.tensor(token_rows)[:, calls])
        assert decode.seq_lens_sum == int(expected_lengths.sum())
        assert decode.max_seq_len_host == int(expected_lengths.max())
        if calls:
            output_buffer.copy_(cache[locations[::width]])
        output_buffer.add_(feedback)
        cache[decode.out_cache_loc] = output_buffer
        calls += 1
        return SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=output_buffer),
            can_run_cuda_graph=True,
        )

    runner.tp_worker.forward_batch_generation = forward
    result = runner.custom_prefill_forward(batch, None, units)
    assert calls == width and result.can_run_cuda_graph
    torch.testing.assert_close(cache[locations], expected_hidden.flatten(0, 1))
    torch.testing.assert_close(
        result.logits_output.hidden_states, expected_hidden.flatten(0, 1)
    )
    assert batch.forward_mode == ForwardMode.EXTEND


@pytest.mark.parametrize(
    ("lengths", "prefixes", "session", "captured"),
    [
        ([1, 1], [1, 1], False, True),
        ([2, 2], [0, 3], True, True),
        ([2, 1], [1, 3], True, True),
        ([1, 1], [2, 2], True, False),
    ],
)
def test_session_prefill_keeps_ineligible_batches_eager(
    lengths: list[int], prefixes: list[int], session: bool, captured: bool
) -> None:
    runner = make_runner()
    runner.model = SimpleNamespace(graph_feedback_buffer=torch.zeros(2, 4))
    runner.tp_worker.model_runner.decode_cuda_graph_runner = Mock(
        can_run_graph=Mock(return_value=captured)
    )
    batch = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=2,
        input_ids=torch.zeros(sum(lengths), dtype=torch.long),
        req_pool_indices=torch.arange(2),
        seq_lens=torch.tensor(lengths) + torch.tensor(prefixes),
        seq_lens_sum=sum(lengths) + sum(prefixes),
        out_cache_loc=torch.arange(sum(lengths)),
        positions=torch.zeros(sum(lengths)),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens_cpu=prefixes,
    )
    attach_omni_prefill_inputs(batch, OmniPrefillInputs(torch.zeros(sum(lengths), 4)))
    units = [
        SimpleNamespace(data=SimpleNamespace(is_incremental_session=session))
        for _ in lengths
    ]
    assert runner.custom_prefill_forward(batch, None, units) is None
