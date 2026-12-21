# SPDX-License-Identifier: Apache-2.0
"""Request lifecycles in the acoustic runner."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs
from sglang_omni.models.dots_tts.flow_head import DotsFlowStep
from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner


def make_runner() -> DotsTTSModelRunner:
    worker = SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=None))
    with patch(
        "sglang_omni.model_runner.base.current_platform.get_device",
        return_value=torch.device("cpu"),
    ):
        return DotsTTSModelRunner(worker, Mock())


def test_dots_abort_callback_clears_flow_state() -> None:
    flow_state = SimpleNamespace(slot=0)
    released: list[SimpleNamespace] = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
    )
    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.reset_request("req-1")
    runner.reset_request("req-1")

    assert not runner.request_data
    assert not request_data.pending_feedback_queue
    assert request_data.flow_state is None
    assert released == [flow_state]


def test_dots_finish_callback_releases_flow_state_once() -> None:
    flow_state = SimpleNamespace(slot=0)
    released: list[SimpleNamespace] = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
    )
    runner = make_runner()
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.on_request_finished("req-1", request_data)
    runner.reset_request("req-1")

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
    assert not runner.request_data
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
        batched_tail = SimpleNamespace(
            spec=SimpleNamespace(num_slots=2), slot_rng_state=lambda slot: None
        )
        eos = SimpleNamespace()
        retire_batched_eos = Mock()

        decode_batch_with_eos = Mock(
            return_value=(
                [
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
                ],
                eos,
            )
        )

        def resolve_batched_eos(self, handle: SimpleNamespace) -> list[bool]:
            assert handle is self.eos
            return [False, True]

    runner = make_runner()
    runner.model = SimpleNamespace(flow=Flow())

    def request(request_id: str, control_token_id: int) -> SimpleNamespace:
        return SimpleNamespace(
            request_id=request_id,
            data=SimpleNamespace(
                flow_state=SimpleNamespace(slot=0),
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
                req=SimpleNamespace(
                    finished_reason=None, is_retracted=False, finished=lambda: False
                ),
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
        batched_tail = None

        decode_batch_with_eos = Mock(
            return_value=(
                [
                    DotsFlowStep(
                        feedback_embedding=torch.zeros(4),
                        latent_patch=torch.zeros(1, 2, 2),
                        finished=True,
                        emit=True,
                    )
                ],
                None,
            )
        )

        def resolve_batched_eos(self) -> list[bool]:
            raise AssertionError("single-request path must not resolve batched EOS")

    runner = make_runner()
    runner.model = SimpleNamespace(flow=Flow())
    request = SimpleNamespace(
        request_id="a",
        data=SimpleNamespace(
            flow_state=SimpleNamespace(slot=0),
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
            req=SimpleNamespace(
                finished_reason=None, is_retracted=False, finished=lambda: False
            ),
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


def test_dots_lookahead_eligible_guards_batched_mode_and_kv_headroom() -> None:
    tail = SimpleNamespace(
        spec=SimpleNamespace(unit_len=5, dit_cache_tokens=50),
        fm_sequence_lengths=[40],
        encoder_block=4,
        encoder_seq_len=[16],
        encoder_k=torch.empty(1, 1, 1, 24, 1),
    )
    runner = make_runner()
    runner.model = SimpleNamespace(flow=SimpleNamespace(batched_tail=tail))
    data = SimpleNamespace(
        flow_state=SimpleNamespace(slot=0),
        pending_feedback_queue=deque([torch.zeros(4)]),
    )
    runner.request_data = {"a": data}
    batch = SimpleNamespace(reqs=[SimpleNamespace(rid="a")])

    assert runner.lookahead_eligible(batch) is True

    tail.fm_sequence_lengths[0] = 45
    assert runner.lookahead_eligible(batch) is False

    tail.fm_sequence_lengths[0] = 40
    tail.encoder_seq_len[0] = 20
    assert runner.lookahead_eligible(batch) is False

    tail.encoder_seq_len[0] = 16
    runner.model.flow.batched_tail = None
    assert runner.lookahead_eligible(batch) is False
