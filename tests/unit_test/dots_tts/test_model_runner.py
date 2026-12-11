# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang_omni.models.dots_tts.model_runner import DotsTTSModelRunner
from sglang_omni.models.dots_tts.payload_types import DotsTTSState
from sglang_omni.models.dots_tts.request_builders import (
    build_incremental_dots_tts_request,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.sglang_backend.request_data import EmbeddingSpan


def test_dots_abort_callback_clears_flow_state() -> None:
    flow_state = object()
    released = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
    )
    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.reset_request("req-1")
    runner.reset_request("req-1")

    assert runner.request_data == {}
    assert not request_data.pending_feedback_queue
    assert request_data.flow_state is None
    assert released == [flow_state]


def test_dots_finish_callback_releases_flow_state_once() -> None:
    flow_state = object()
    released = []
    request_data = SimpleNamespace(
        pending_feedback_queue=deque([object()]),
        flow_state=flow_state,
    )
    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(
        flow=SimpleNamespace(release_request=released.append)
    )
    runner.request_data = {"req-1": request_data}

    runner.on_request_finished("req-1", request_data)
    runner.reset_request("req-1")

    assert request_data.flow_state is None
    assert released == [flow_state]


def test_dots_post_prefill_skips_prefill_only_batch() -> None:
    runner = object.__new__(DotsTTSModelRunner)

    runner.post_prefill(
        result=object(),
        forward_batch=object(),
        schedule_batch=SimpleNamespace(is_prefill_only=True),
        requests=[object()],
    )


def test_dots_prefill_batches_request_embeddings_in_scheduler_order() -> None:
    old_flow_state = object()
    suspended = []
    restored_rng = []

    class Flow:
        def suspend_request(self, state):
            suspended.append(state)
            return torch.tensor([7], dtype=torch.uint8)

        def new_request(self, *, speaker_scale: float, rng, **_kwargs):
            restored_rng.append(rng)
            prompt = torch.full((1, 1, 4), speaker_scale)
            return object(), prompt

        def replay_feedback(self, state, decoded_latent_patches):
            return torch.full((len(decoded_latent_patches), 4), 33.0)

    model = SimpleNamespace(
        flow=Flow(),
        get_input_embeddings=lambda: nn.Embedding.from_pretrained(
            torch.arange(40, dtype=torch.float32).reshape(10, 4)
        ),
    )
    runner = object.__new__(DotsTTSModelRunner)
    runner.model = model

    def request(request_id: str, speaker_scale: float):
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
        input_ids=torch.tensor([1, 2, 3, 1, 2, 3]), input_embeds=None
    )

    runner.before_prefill(forward_batch, object(), requests)

    assert forward_batch.input_embeds.shape == (7, 4)
    torch.testing.assert_close(forward_batch.input_embeds[1], torch.full((4,), 11.0))
    torch.testing.assert_close(forward_batch.input_embeds[3], torch.full((4,), 33.0))
    torch.testing.assert_close(forward_batch.input_embeds[5], torch.full((4,), 22.0))
    assert suspended == [old_flow_state]
    torch.testing.assert_close(restored_rng[0], torch.tensor([7], dtype=torch.uint8))
    assert restored_rng[1] == 42


def test_dots_prefill_failure_releases_materialized_slots() -> None:
    flow_state = object()
    released = []

    class Flow:
        calls = 0

        def new_request(self, **_kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("materialize failed")
            return flow_state, None

        release_request = released.append

    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(
        flow=Flow(),
        get_input_embeddings=lambda: nn.Embedding(10, 4),
    )
    runner.request_data = {}

    def request(request_id: str):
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
    assert runner.request_data == {}
    assert requests[0].data.flow_state is None


def decode_request(request_id: str, fill: float):
    feedback = torch.full((1, 4), fill)
    return SimpleNamespace(
        request_id=request_id,
        data=SimpleNamespace(pending_feedback_queue=deque([feedback])),
    )


def test_dots_before_decode_writes_graph_feedback_buffer_in_batch_order(
    monkeypatch,
) -> None:
    buffer = torch.zeros(4, 4)
    stack_outputs = []
    stack = torch.stack

    def record_stack(values, *args, **kwargs):
        stack_outputs.append(kwargs.get("out"))
        return stack(values, *args, **kwargs)

    monkeypatch.setattr(torch, "stack", record_stack)
    runner = object.__new__(DotsTTSModelRunner)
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
    assert len(stack_outputs) == 1
    assert stack_outputs[0].data_ptr() == buffer.data_ptr()
    assert forward_batch.input_embeds is None


def test_dots_before_decode_without_buffer_sets_forward_batch_embeds() -> None:
    runner = object.__new__(DotsTTSModelRunner)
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

        def decode_batch(self, *args, **_kwargs):
            return [
                SimpleNamespace(
                    feedback_embedding=torch.zeros(4),
                    latent_patch=torch.zeros(1, 2, 2),
                    finished=False,
                    emit=True,
                ),
                SimpleNamespace(
                    feedback_embedding=torch.ones(4),
                    latent_patch=torch.ones(1, 2, 2),
                    finished=False,
                    emit=True,
                ),
            ]

        def resolve_batched_eos(self):
            return [False, True]

    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(flow=Flow())

    def request(request_id: str, control_token_id: int):
        return SimpleNamespace(
            request_id=request_id,
            data=SimpleNamespace(
                flow_state=object(),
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

        def decode_batch(self, *args, **_kwargs):
            return [
                SimpleNamespace(
                    feedback_embedding=torch.zeros(4),
                    latent_patch=torch.zeros(1, 2, 2),
                    finished=True,
                    emit=True,
                )
            ]

        def resolve_batched_eos(self):
            raise AssertionError("single-request path must not resolve batched EOS")

    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(flow=Flow())
    request = SimpleNamespace(
        request_id="a",
        data=SimpleNamespace(
            flow_state=object(),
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


class SessionFlow(nn.Module):
    """Batched flow head stand-in: the EOS probability is sigmoid(hidden[0])."""

    def __init__(self) -> None:
        super().__init__()
        self.eos_proj = nn.Linear(HIDDEN_SIZE, 2)
        with torch.no_grad():
            self.eos_proj.weight.zero_()
            self.eos_proj.weight[1, 0] = 1.0
            self.eos_proj.bias.zero_()
        self.tail = SimpleNamespace(note_decode_cycle=lambda: None)
        self.slots_created = 0
        self.released: list[SimpleNamespace] = []
        self.sampled_noise: list[torch.Tensor | None] = []

    def new_request(self, **_kwargs):
        self.slots_created += 1
        return SimpleNamespace(slot=self.slots_created - 1), None

    def sample_patches(self, slots, *, hidden_states, noise_patches, guidance_scales):
        self.sampled_noise.append(noise_patches)
        if noise_patches is not None:
            return noise_patches.clone()
        else:
            pass
        return torch.full((len(slots), 2, 2), 1.0)

    def commit_patches(self, slots, normalized_patches):
        return normalized_patches * 10.0, normalized_patches.reshape(len(slots), -1)

    def release_request(self, state) -> None:
        self.released.append(state)


def session_runner() -> tuple[DotsTTSModelRunner, SessionFlow]:
    flow = SessionFlow()
    runner = object.__new__(DotsTTSModelRunner)
    runner.model = SimpleNamespace(
        flow=flow,
        get_input_embeddings=lambda: nn.Embedding.from_pretrained(
            torch.arange(64, dtype=torch.float32).reshape(16, HIDDEN_SIZE)
        ),
        parameters=lambda: iter([torch.zeros(1)]),
    )
    runner.request_data = {}
    return runner, flow


def session_unit(
    request_id: str,
    input_ids: list[int],
    fill_ids: list[int],
    *,
    check_eos: bool = False,
    preroll_patches: tuple[torch.Tensor, ...] = (),
    release_flow_on_finish: bool = False,
    noise_patches: tuple[torch.Tensor, ...] = (),
) -> SimpleNamespace:
    state = DotsTTSState(vocab_size=16, eos_threshold=0.5, guidance_scale=1.0)
    data = build_incremental_dots_tts_request(
        StagePayload(
            request_id=request_id,
            request=OmniRequest(inputs={}, params={}),
            data={},
        ),
        session_id="session",
        input_ids=input_ids,
        vocab_size=16,
        control_token_id=9,
        max_new_tokens=4,
        state=state,
        check_eos=check_eos,
        preroll_patches=preroll_patches,
        release_flow_on_finish=release_flow_on_finish,
        record_raw_latents=True,
        noise_patches=noise_patches,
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
        input_ids=torch.zeros(extend_len, dtype=torch.long),
        input_embeds=None,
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
    hidden = torch.zeros(1, HIDDEN_SIZE)
    hidden[0, 0] = eos_logit
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=hidden), next_token_ids=None
    )
    runner.post_decode(result, None, None, [request])
    return result


def test_session_units_share_one_flow_slot_until_eos() -> None:
    """push, push, push, repeat, EOS: preroll fills the first patches and only EOS frees the slot."""
    runner, flow = session_runner()
    preroll = (torch.full((2, 2), 3.0), torch.full((2, 2), 4.0))
    noise = torch.full((2, 2), 6.0)

    first = session_unit("u1", [1], [1], preroll_patches=preroll)
    result = prefill_unit(runner, first, prefix_len=0, eos_logit=8.0)
    assert result.next_token_ids.tolist() == [9]
    assert first.data.req.finished_reason is None
    runner.on_request_finished("u1", first.data)

    second = session_unit(
        "u2", [2], [1, 9, 2], preroll_patches=preroll, noise_patches=(noise,)
    )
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
    assert first.data.emitted_preroll_flags == [True]
    assert second.data.emitted_preroll_flags == [True, False]
    torch.testing.assert_close(
        first.data.latent_patches[0], torch.full((1, 2, 2), 30.0)
    )
    torch.testing.assert_close(
        second.data.latent_patches[0], torch.full((1, 2, 2), 40.0)
    )
    # The queued noise drives the first sample even when a preroll patch replaces it.
    torch.testing.assert_close(
        torch.cat(second.data.raw_latent_patches),
        torch.stack([torch.full((2, 2), 6.0), torch.ones(2, 2)]),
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
    assert len(repeat.data.eos_probs) == 2
    assert repeat.data.eos_probs[0] < 0.5 < repeat.data.eos_probs[1]

    runner.on_request_finished("u4", repeat.data)

    assert len(flow.released) == 1
    assert repeat.data.flow_state is None
    assert runner.session_flow_store() == {}
    assert runner.session_patch_count_store() == {}
    assert runner.request_data == {}


@pytest.mark.parametrize("release_path", ["finish_flag", "reset", "release_session"])
def test_session_slot_release_paths(release_path: str) -> None:
    runner, flow = session_runner()
    unit = session_unit(
        "u1", [1], [1], release_flow_on_finish=release_path == "finish_flag"
    )
    prefill_unit(runner, unit, prefix_len=0, eos_logit=-8.0)

    if release_path == "finish_flag":
        runner.on_request_finished("u1", unit.data)
    elif release_path == "reset":
        runner.reset_request("u1")
    else:
        runner.release_session("session")

    assert len(flow.released) == 1
    assert runner.session_flow_store() == {}
    next_unit = session_unit("u2", [2], [2])
    prefill_unit(runner, next_unit, prefix_len=0, eos_logit=-8.0)
    assert flow.slots_created == 2
    assert next_unit.data.session_patch_index == 1


@pytest.mark.parametrize(
    ("prefix_len", "spans", "expected_rows"),
    [
        (2, [], [[8.0, 9.0, 10.0, 11.0]]),
        (
            0,
            [EmbeddingSpan(start=1, end=2, input_embeds=torch.full((1, 4), 7.0))],
            [[4.0, 5.0, 6.0, 7.0], [7.0, 7.0, 7.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
        ),
    ],
    ids=["token_window", "projected_spans"],
)
def test_session_prefill_embeds_the_batch_extend_window(
    prefix_len: int, spans: list[EmbeddingSpan], expected_rows: list[list[float]]
) -> None:
    runner, _flow = session_runner()
    unit = session_unit("u1", [2], [1, 0, 2])
    unit.data.session_embedding_spans = spans
    extend_len = 3 - prefix_len
    forward_batch = SimpleNamespace(
        input_ids=torch.zeros(extend_len, dtype=torch.long),
        input_embeds=None,
        extend_prefix_lens_cpu=[prefix_len],
        extend_seq_lens_cpu=[extend_len],
    )

    runner.before_prefill(forward_batch, None, [unit])

    torch.testing.assert_close(forward_batch.input_embeds, torch.tensor(expected_rows))
