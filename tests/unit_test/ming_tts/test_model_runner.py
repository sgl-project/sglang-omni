# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)

from sglang_omni.models.ming_tts.engine_io import MingTTSSGLangRequestData
from sglang_omni.models.ming_tts.model_runner import (
    MingTTSModelRunner,
    MingTTSRequestState,
    MingTTSTPStepUpdate,
)
from sglang_omni.models.ming_tts.payload_types import MingTTSState
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


def test_ming_tts_entry_tail_failure_is_published_before_reraise() -> None:
    runner = object.__new__(MingTTSModelRunner)
    runner.tp_rank = 0
    runner.model = SimpleNamespace(
        decode_input_embedding=SimpleNamespace(weight=torch.empty(1, 4))
    )
    published = []

    def fail_tail(*_, is_prefill):
        raise RuntimeError("tail failed")

    runner.run_entry_tail_step = fail_tail
    runner.broadcast_tp_step_update = published.append
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.ones(2, 1, 4))
    )

    with pytest.raises(RuntimeError, match="tail failed"):
        runner.collect_ming_tts_step(
            result,
            forward_batch=None,
            schedule_batch=SimpleNamespace(),
            requests=[SimpleNamespace(), SimpleNamespace()],
            is_prefill=False,
        )

    assert len(published) == 1
    assert published[0].tail_failed.tolist() == [1, 1]
    assert torch.count_nonzero(published[0].feedback_embeddings).item() == 0


def test_ming_tts_follower_rejects_tail_failure() -> None:
    runner = object.__new__(MingTTSModelRunner)
    update = MingTTSTPStepUpdate.empty_for_broadcast(
        batch_size=1,
        hidden_size=4,
        device=torch.device("cpu"),
        feedback_dtype=torch.float32,
    )
    update.tail_failed.fill_(1)

    with pytest.raises(RuntimeError, match="acoustic tail failed"):
        runner.apply_follower_step_update(update, [SimpleNamespace()])


def run_ming_tts_tail_step(
    *,
    stop_prob: float,
    generation_steps: int,
    max_new_tokens: int,
    is_streaming: bool,
) -> tuple[SimpleNamespace, MingTTSRequestState, MingTTSTPStepUpdate]:
    runner = object.__new__(MingTTSModelRunner)
    runner.model = SimpleNamespace(
        decode_input_embedding=SimpleNamespace(weight=torch.empty(1, 4)),
        compute_stop_prob=lambda hidden_states: torch.tensor([stop_prob]),
        run_tail_step=lambda inputs: SimpleNamespace(
            sampled=torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]),
            feedback_embeddings=torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        ),
    )
    runner.stop_prob_event = None
    request_state = MingTTSRequestState(latent_history=torch.zeros(1, 2, 3))
    runner.request_states = {"req-ming-tts": request_state}
    request = SimpleNamespace(
        request_id="req-ming-tts",
        data=SimpleNamespace(
            generation_steps=generation_steps,
            max_new_tokens=max_new_tokens,
            is_streaming=is_streaming,
            pending_stream_patches=[],
            generated_latents=None,
            stop_step=None,
            audio_patch_token_id=7,
            audio_eos_token_id=8,
            state=SimpleNamespace(cfg=2.0, sigma=0.25, temperature=0.0),
        ),
    )
    step_update = MingTTSTPStepUpdate.empty_for_broadcast(
        batch_size=1,
        hidden_size=4,
        device=torch.device("cpu"),
        feedback_dtype=torch.float32,
    )

    host_token_ids = runner.run_entry_tail_step(
        torch.ones(1, 1, 4), [request], step_update, is_prefill=False
    )
    assert host_token_ids.tolist() == step_update.next_token_ids.tolist()

    return request.data, request_state, step_update


def test_ming_tts_streaming_length_limit_marks_terminal_patch() -> None:
    data, request_state, step_update = run_ming_tts_tail_step(
        stop_prob=0.0,
        generation_steps=3,
        max_new_tokens=4,
        is_streaming=True,
    )

    assert len(data.pending_stream_patches) == 1
    assert data.pending_stream_patches[0].is_last is True
    assert torch.equal(
        data.pending_stream_patches[0].latent,
        torch.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]),
    )
    assert data.stop_step is None
    assert request_state.generated_latents == []
    assert request_state.feedback_embeddings == []
    assert data.generated_latents is None
    assert step_update.next_token_ids.tolist() == [7]


def test_ming_tts_streaming_stop_head_marks_terminal_patch() -> None:
    data, request_state, step_update = run_ming_tts_tail_step(
        stop_prob=0.9,
        generation_steps=4,
        max_new_tokens=256,
        is_streaming=True,
    )

    assert len(data.pending_stream_patches) == 1
    assert data.pending_stream_patches[0].is_last is True
    assert data.stop_step == 4
    assert request_state.generated_latents == []
    assert data.generated_latents is None
    assert step_update.next_token_ids.tolist() == [8]


def test_ming_tts_streaming_mid_generation_patch_is_not_terminal() -> None:
    data, request_state, step_update = run_ming_tts_tail_step(
        stop_prob=0.1,
        generation_steps=4,
        max_new_tokens=256,
        is_streaming=True,
    )

    assert len(data.pending_stream_patches) == 1
    assert data.pending_stream_patches[0].is_last is False
    assert len(request_state.feedback_embeddings) == 1
    assert torch.equal(
        request_state.latent_history,
        torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]),
    )
    assert step_update.feedback_mask.tolist() == [1]
    assert step_update.feedback_embeddings.tolist() == [[1.0, 2.0, 3.0, 4.0]]
    assert step_update.next_token_ids.tolist() == [7]


def test_ming_tts_streaming_stop_head_is_gated_until_step_four() -> None:
    data, request_state, step_update = run_ming_tts_tail_step(
        stop_prob=0.9,
        generation_steps=3,
        max_new_tokens=256,
        is_streaming=True,
    )

    assert len(data.pending_stream_patches) == 1
    assert data.pending_stream_patches[0].is_last is False
    assert step_update.next_token_ids.tolist() == [7]


def test_ming_tts_non_streaming_step_buffers_latents_without_stream_patch() -> None:
    data, request_state, step_update = run_ming_tts_tail_step(
        stop_prob=0.9,
        generation_steps=4,
        max_new_tokens=256,
        is_streaming=False,
    )

    assert data.pending_stream_patches == []
    assert len(request_state.generated_latents) == 1
    assert data.stop_step == 4
    assert data.generated_latents.dtype == torch.float32
    assert torch.equal(
        data.generated_latents,
        torch.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]]),
    )


def test_ming_tts_tail_history_releases_finished_neighbor() -> None:
    """A continuing request retained the latents and feedback of a finished neighbor."""
    runner = MingTTSModelRunner.__new__(MingTTSModelRunner)
    runner.stop_prob_event = None
    runner.tp_rank = 0
    runner.tp_size = 1
    runner.model = SimpleNamespace(
        decode_input_embedding=SimpleNamespace(weight=torch.empty(2, 4)),
        compute_stop_prob=lambda hidden_states: torch.zeros(2),
        run_tail_step=lambda inputs: SimpleNamespace(
            sampled=torch.arange(12.0).reshape(2, 2, 3),
            feedback_embeddings=inputs.hidden_states.squeeze(1),
        ),
    )
    requests = [
        SchedulerRequest(
            request_id=request_id,
            data=MingTTSSGLangRequestData(
                input_ids=torch.tensor([1]),
                state=MingTTSState(),
                max_new_tokens=limit,
                is_streaming=streaming,
            ),
        )
        for request_id, limit, streaming in [("short", 1, True), ("long", 2, False)]
    ]
    runner.request_states = {
        request.request_id: MingTTSRequestState(latent_history=torch.zeros(1, 2, 3))
        for request in requests
    }
    result = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=torch.arange(8.0).reshape(2, 4))
    )
    runner.collect_ming_tts_step(result, None, None, requests, is_prefill=False)
    assert requests[0].data.pending_stream_patches[0].is_last
    runner.reset_request("short")

    history = runner.request_states["long"]
    latent, feedback = history.generated_latents[0], history.feedback_embeddings[0]
    torch.testing.assert_close(latent, torch.arange(6.0, 12.0).reshape(2, 3))
    torch.testing.assert_close(feedback, torch.arange(4.0, 8.0))
    assert latent.untyped_storage().nbytes() == latent.nbytes
    assert feedback.untyped_storage().nbytes() == feedback.nbytes


def test_prefill_forward_publishes_sglang_forward_context() -> None:
    runner = MingTTSModelRunner.__new__(MingTTSModelRunner)
    attn_backend = SimpleNamespace(init_forward_metadata=lambda batch: None)
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=attn_backend)
    )

    seen = []

    def model(**kwargs):
        seen.append(get_forward_context().attn_backend)
        return "logits"

    model.decode_input_embedding = SimpleNamespace(
        weight=torch.zeros(1, dtype=torch.float32)
    )
    runner.model = model
    forward_batch = SimpleNamespace(
        positions=torch.tensor([0]),
        mrope_positions=None,
        input_ids=torch.tensor([1]),
    )

    assert not has_forward_context()
    result = runner.forward_with_input_embeds(forward_batch, torch.ones(1, 2))

    assert seen == [attn_backend]
    assert result.logits_output == "logits"


@pytest.mark.parametrize("is_cuda", [True, False])
def test_ming_tts_prefill_hands_embeddings_to_the_graphed_forward(
    monkeypatch, is_cuda: bool
) -> None:
    from sglang_omni.model_runner.prefill_inputs import get_omni_prefill_inputs

    runner = MingTTSModelRunner.__new__(MingTTSModelRunner)
    embeds = torch.ones(1, 2)

    def model(**kwargs):
        return kwargs["input_embeds"]

    model.decode_input_embedding = SimpleNamespace(
        weight=torch.zeros((1, 2), dtype=torch.float32)
    )
    runner.model = model
    runner.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            attn_backend=SimpleNamespace(init_forward_metadata=lambda batch: None)
        )
    )
    runner.build_prefill_input_embeds = lambda batch, requests: embeds
    monkeypatch.setattr(
        "sglang_omni.models.ming_tts.model_runner.current_platform",
        SimpleNamespace(is_cuda=lambda: is_cuda),
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.zeros(1, dtype=torch.long),
        positions=torch.tensor([0]),
        mrope_positions=None,
        replace_embeds=None,
    )

    result = runner.custom_prefill_forward(
        forward_batch=forward_batch, schedule_batch=None, requests=[]
    )

    if is_cuda:
        assert result is None
        assert get_omni_prefill_inputs(forward_batch).input_embeds is embeds
    else:
        assert result.logits_output is embeds
        assert get_omni_prefill_inputs(forward_batch) is None


def test_ming_tts_prefill_replays_prompt_and_generated_feedback() -> None:
    def fail_token_embedding(_input_ids: torch.Tensor) -> torch.Tensor:
        raise AssertionError("continuous rows must not use token embeddings")

    runner = MingTTSModelRunner.__new__(MingTTSModelRunner)
    runner.model = SimpleNamespace(
        decode_input_embedding=SimpleNamespace(
            weight=torch.empty((1, 2), dtype=torch.float32)
        ),
        get_input_embeddings=lambda: fail_token_embedding,
    )
    runner.request_states = {
        "req-ming-tts": MingTTSRequestState(
            prefill_input_embeds=torch.tensor(
                [[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]]
            ),
            feedback_embeddings=[
                torch.tensor([40.0, 41.0]),
                torch.tensor([50.0, 51.0]),
            ],
        )
    }
    request = SimpleNamespace(
        request_id="req-ming-tts",
        data=SimpleNamespace(
            input_ids=torch.tensor([1, 2, 3]),
            req=SimpleNamespace(prefix_len=0, extend_len=5),
        ),
    )
    forward_batch = SimpleNamespace(input_ids=torch.zeros(5, dtype=torch.long))

    actual = runner.build_prefill_input_embeds(forward_batch, [request])

    assert torch.equal(
        actual,
        torch.tensor(
            [
                [10.0, 11.0],
                [20.0, 21.0],
                [30.0, 31.0],
                [40.0, 41.0],
                [50.0, 51.0],
            ]
        ),
    )


def test_runner_reads_tp_size_from_the_published_parallel_bag(monkeypatch) -> None:
    from sglang.srt.runtime_context import get_context

    monkeypatch.setattr(
        "sglang_omni.model_runner.base.current_platform.get_device",
        lambda _device_id: torch.device("cpu"),
    )
    tp_worker = SimpleNamespace(
        gpu_id=0,
        tp_rank=1,
        model_runner=SimpleNamespace(model=object()),
    )
    with get_context().override_server_args(tp_size=2):
        runner = MingTTSModelRunner(tp_worker, output_processor=SGLangOutputProcessor())

    assert runner.tp_rank == 1
    assert runner.tp_size == 2
