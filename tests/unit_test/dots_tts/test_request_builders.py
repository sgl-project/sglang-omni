# SPDX-License-Identifier: Apache-2.0
"""Generation budgets, incremental request state, and streamed output."""

import pytest
import torch

from sglang_omni.models.dots_tts.payload_types import DotsTTSState
from sglang_omni.models.dots_tts.request_builders import (
    apply_latent_result,
    build_incremental_dots_tts_request,
    build_sglang_dots_tts_request,
    build_stream_output,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.streaming_vocoder import vocoder_decode_stream_priority
from tests.unit_test.fixtures.accelerator import require_cuda


def make_payload(state: DotsTTSState) -> StagePayload:
    return StagePayload(
        request_id="rid",
        request=OmniRequest(inputs={"text": "hello"}, params={}),
        data=state.to_dict(),
    )


def test_request_budget_is_remaining_schedule_spans() -> None:
    state = DotsTTSState(
        generation_schedule=torch.tensor([[1, 2, 99, 99, 99, 99]]),
        audio_span_token_ids=[99],
        latent_patch_size=4,
        vocab_size=128,
        prompt_latents=torch.zeros(1, 8, 3),
    )
    data = build_sglang_dots_tts_request(make_payload(state))

    assert data.prefill_end == 4
    assert data.prompt_span_positions.tolist() == [2, 3]
    assert data.req.origin_input_ids == [1, 2, 99, 99]
    assert data.req.sampling_params.max_new_tokens == 2
    assert data.control_token_id == 99


def test_public_budget_counts_only_emitted_post_prompt_patches() -> None:
    state = DotsTTSState(
        generation_schedule=torch.tensor([[1, 2, 99, 99, 99, 99, 99]]),
        audio_span_token_ids=[99],
        latent_patch_size=4,
        vocab_size=128,
        prompt_latents=torch.zeros(1, 8, 3),
        max_new_tokens=1,
    )

    data = build_sglang_dots_tts_request(make_payload(state))

    # The first decoded patch regenerates the prompt tail and is not emitted.
    assert data.req.sampling_params.max_new_tokens == 2


def test_prompt_schedule_requires_a_patch_after_regeneration() -> None:
    state = DotsTTSState(
        generation_schedule=torch.tensor([[1, 2, 99, 99, 99]]),
        audio_span_token_ids=[99],
        latent_patch_size=4,
        vocab_size=128,
        prompt_latents=torch.zeros(1, 8, 3),
    )

    with pytest.raises(ValueError, match="at least one payload patch"):
        build_sglang_dots_tts_request(make_payload(state))


def test_result_and_stream_use_pipeline_state(monkeypatch: pytest.MonkeyPatch) -> None:
    state = DotsTTSState(
        stream=True,
        generation_schedule=torch.tensor([[1, 99]]),
        audio_span_token_ids=[99],
        vocab_size=128,
    )
    data = build_sglang_dots_tts_request(make_payload(state))
    patch = torch.ones(1, 4, 3)
    data.latest_latent_patch = patch
    data.latent_patches = [patch]
    data.engine_start_s = 10.0
    monkeypatch.setattr(
        "sglang_omni.models.dots_tts.request_builders.time.perf_counter",
        lambda: 12.5,
    )

    [message] = list(build_stream_output("rid", data, None))
    payload = apply_latent_result(data)

    assert message.metadata == {
        "modality": "audio_latents",
        "stream": True,
        "chunk_id": 0,
    }
    restored = DotsTTSState.from_dict(payload.data)
    assert data.state.generated_latents is patch
    assert restored.generated_latents.shape == (1, 4, 3)
    assert restored.prompt_tokens == 1
    assert restored.completion_tokens == 1
    assert restored.engine_time_s == 2.5


@pytest.mark.accelerator
def test_concatenated_latents_are_ready_before_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_cuda()
    delay_cycles = 100_000_000
    state = DotsTTSState(
        generation_schedule=torch.tensor([[1, 99, 99]]),
        audio_span_token_ids=[99],
        vocab_size=128,
    )
    data = build_sglang_dots_tts_request(make_payload(state))
    producer = torch.cuda.Stream()
    decode_stream = torch.cuda.Stream(
        priority=vocoder_decode_stream_priority(torch.cuda)
    )
    expected = torch.arange(24, dtype=torch.float32).reshape(1, 8, 3)
    data.latent_patches = list(expected.cuda().chunk(2, dim=1))
    producer.wait_stream(torch.cuda.current_stream())
    monkeypatch.setattr(
        "sglang_omni.models.dots_tts.request_builders.store_dots_tts_state",
        lambda payload, state: payload,
    )

    with torch.cuda.stream(producer):
        torch.cuda._sleep(delay_cycles)  # noqa: leading-underscore  # upstream name
        apply_latent_result(data)
    with torch.cuda.stream(decode_stream):
        actual = data.state.generated_latents.cpu()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("input_ids", [[42], []], ids=["push", "repeat"])
def test_incremental_unit_carries_session_fields(input_ids: list[int]) -> None:
    state = DotsTTSState(vocab_size=128, seed=73)
    preroll = (torch.full((2, 3), 7.0),)

    data = build_incremental_dots_tts_request(
        make_payload(state),
        session_id="session-1",
        input_ids=input_ids,
        vocab_size=128,
        control_token_id=99,
        max_new_tokens=3,
        state=state,
        max_audio_patches=64,
        check_eos=True,
        preroll_patches=preroll,
    )

    assert data.is_incremental_session is True
    assert data.session_id == "session-1"
    assert data.req.origin_input_ids == input_ids
    assert data.req.sampling_params.max_new_tokens == 3
    assert not data.req.sampling_params.stop_token_ids
    assert tuple(data.input_ids.shape) == (1, len(input_ids))
    assert data.control_token_id == 99
    assert data.max_audio_patches == 64
    assert data.state.seed == 73
    assert data.check_eos is True
    assert data.preroll_patches == preroll
    assert data.input_embeds_are_projected is True
