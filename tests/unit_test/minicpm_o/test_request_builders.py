# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o thinker request construction."""

from __future__ import annotations

import pytest
import torch
from sglang.srt.sampling.sampling_params import TOP_K_ALL

from sglang_omni.client.client import Client
from sglang_omni.models.minicpm_o.payload_types import MiniCPMOPipelineState
from sglang_omni.models.minicpm_o.request_builders import build_sglang_thinker_request
from sglang_omni.serve.openai_api import (
    build_chat_generate_request,
    build_rollout_generate_request,
)
from sglang_omni.serve.protocol import ChatCompletionRequest, RolloutGenerateRequest

VOCAB_SIZE = 256


def build(params: dict) -> None:
    build_sglang_thinker_request(
        MiniCPMOPipelineState(prompt={"input_ids": torch.tensor([1, 2, 3])}),
        params=params,
        tokenizer=None,
        vocab_size=32000,
    )


def test_chat_request_without_sampling_fields_samples_the_thinker_at_one() -> None:
    gen_req = build_chat_generate_request(
        ChatCompletionRequest(
            model="minicpmo", messages=[{"role": "user", "content": "hello"}]
        )
    )

    sampling = build_sglang_thinker_request(
        MiniCPMOPipelineState(prompt={"input_ids": torch.tensor([1, 2, 3])}),
        params=Client.build_omni_request(gen_req).params,
        tokenizer=None,
        vocab_size=32000,
    ).req.sampling_params

    assert (
        sampling.temperature,
        sampling.top_p,
        sampling.top_k,
        sampling.min_p,
        sampling.repetition_penalty,
    ) == (1.0, 1.0, TOP_K_ALL, 0.0, 1.0)


def thinker_params(length_penalty: object) -> dict:
    return {"stage_params": {"thinker": {"length_penalty": length_penalty}}}


def test_chat_request_carries_presence_penalty_to_the_thinker() -> None:
    """The field reaches the thinker's sampling params, so a draft server can apply it exactly."""
    gen_req = build_chat_generate_request(
        ChatCompletionRequest(
            model="minicpmo",
            messages=[{"role": "user", "content": "hello"}],
            presence_penalty=0.5,
        )
    )

    sampling = build_sglang_thinker_request(
        MiniCPMOPipelineState(prompt={"input_ids": torch.tensor([1, 2, 3])}),
        params=Client.build_omni_request(gen_req).params,
        tokenizer=None,
        vocab_size=32000,
    ).req.sampling_params

    assert sampling.presence_penalty == 0.5


@pytest.mark.parametrize(
    "params",
    [{}, {"stage_params": {"thinker": None}}, thinker_params(1.3)],
)
def test_missing_or_positive_length_penalty_builds(params: dict) -> None:
    build(params)


@pytest.mark.parametrize(
    ("length_penalty", "error"),
    [
        (None, TypeError),
        ("1.3", TypeError),
        (0, ValueError),
        (float("nan"), ValueError),
    ],
)
def test_invalid_length_penalty_fails_at_build(
    length_penalty: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        build(thinker_params(length_penalty))


def test_prompt_ids_are_checked_before_media_placeholders_are_remapped() -> None:
    media_state = MiniCPMOPipelineState(
        prompt={"input_ids": torch.tensor([10, 255, 255, 11])},
        mm_inputs={
            "image": {"bounds": torch.tensor([[1, 3]]), "cache_key": "image:cache"}
        },
        thinker_inputs={"model_inputs": {"pixel_values": torch.ones(1)}},
    )
    text_state = MiniCPMOPipelineState(
        prompt={"input_ids": torch.tensor([VOCAB_SIZE - 1, VOCAB_SIZE])}
    )

    media_request = build_sglang_thinker_request(
        media_state,
        params={"max_new_tokens": 3},
        tokenizer=None,
        vocab_size=VOCAB_SIZE,
        request_id="minicpm-o-media",
    )
    with pytest.raises(ValueError, match=f"token id {VOCAB_SIZE} at position 1"):
        build_sglang_thinker_request(
            text_state,
            params={"max_new_tokens": 3},
            tokenizer=None,
            vocab_size=VOCAB_SIZE,
            request_id="minicpm-o-text",
        )

    assert media_request.req.origin_input_ids[1] >= VOCAB_SIZE


def build_beam_request(params: dict) -> object:
    return build_sglang_thinker_request(
        MiniCPMOPipelineState(prompt={"input_ids": torch.tensor([1, 2, 3])}),
        params=params,
        tokenizer=None,
        vocab_size=32000,
    )


def test_chat_request_num_beams_builds_thinker_beam_settings() -> None:
    gen_req = build_chat_generate_request(
        ChatCompletionRequest(
            model="minicpmo",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0,
            max_tokens=16,
            repetition_penalty=1.2,
            num_beams=3,
        )
    )
    params = Client.build_omni_request(gen_req).params

    data = build_beam_request(params)

    assert params["beam_width"] == 3
    assert data.temperature == 0.0
    assert data.max_new_tokens == 16
    beam_search = data.beam_search
    assert beam_search is not None
    assert beam_search.beam_width == 3
    assert beam_search.diversity_rate == 0.0
    assert beam_search.diversity_mode == "parent"
    assert beam_search.length_penalty == 1.0
    assert beam_search.early_stopping is False
    assert beam_search.logit_rules is None
    assert beam_search.repetition_penalty == 1.2
    assert beam_search.prompt_token_ids == (1, 2, 3)
    assert data.req.sampling_params.repetition_penalty == 1.2


def test_chat_request_beam_width_is_an_alias_for_num_beams() -> None:
    gen_req = build_chat_generate_request(
        ChatCompletionRequest(
            model="minicpmo",
            messages=[{"role": "user", "content": "hello"}],
            temperature=0,
            beam_width=3,
        )
    )

    params = Client.build_omni_request(gen_req).params

    assert params["beam_width"] == 3
    assert build_beam_request(params).beam_search.beam_width == 3


def test_chat_request_forwards_beam_search_options() -> None:
    gen_req = build_chat_generate_request(
        ChatCompletionRequest(
            model="minicpmo",
            messages=[{"role": "user", "content": "hello"}],
            num_beams=3,
            temperature=0,
            beam_search_diversity_rate=0.4,
            beam_search_diversity_mode="rank",
            beam_search_length_penalty=0.7,
            beam_search_early_stopping="never",
        )
    )

    params = Client.build_omni_request(gen_req).params
    beam_search = build_beam_request(params).beam_search

    assert params["beam_search_diversity_rate"] == 0.4
    assert params["beam_search_diversity_mode"] == "rank"
    assert params["beam_search_length_penalty"] == 0.7
    assert params["beam_search_early_stopping"] == "never"
    assert beam_search.beam_width == 3
    assert beam_search.diversity_rate == 0.4
    assert beam_search.diversity_mode == "rank"
    assert beam_search.length_penalty == 0.7
    assert beam_search.early_stopping == "never"


def test_generate_request_forwards_beam_search_options() -> None:
    gen_req = build_rollout_generate_request(
        RolloutGenerateRequest(
            prompt="hello",
            return_logprob=False,
            sampling_params={
                "num_beams": 3,
                "beam_search_diversity_rate": 0.4,
                "beam_search_diversity_mode": "rank",
                "beam_search_length_penalty": 0.7,
                "beam_search_early_stopping": "never",
            },
        )
    )

    params = Client.build_omni_request(gen_req).params
    beam_search = build_beam_request(params).beam_search

    assert params["beam_width"] == 3
    assert params["return_logprob"] is False
    assert params["beam_search_diversity_rate"] == 0.4
    assert params["beam_search_diversity_mode"] == "rank"
    assert params["beam_search_length_penalty"] == 0.7
    assert params["beam_search_early_stopping"] == "never"
    assert beam_search.diversity_rate == 0.4
    assert beam_search.diversity_mode == "rank"
    assert beam_search.length_penalty == 0.7
    assert beam_search.early_stopping == "never"


def test_chat_request_rejects_conflicting_num_beams_and_beam_width() -> None:
    with pytest.raises(ValueError, match="must agree"):
        ChatCompletionRequest(
            model="minicpmo",
            messages=[{"role": "user", "content": "hello"}],
            num_beams=2,
            beam_width=3,
        )


@pytest.mark.parametrize("params", [{}, {"beam_width": 1}, {"num_beams": 1}])
def test_greedy_and_single_beam_requests_keep_no_beam_settings(params: dict) -> None:
    data = build_beam_request(params)

    assert data.beam_search is None


def test_beam_request_defaults_to_temperature_zero() -> None:
    data = build_beam_request({"beam_width": 3})

    assert data.temperature == 0.0
    assert data.beam_search.beam_width == 3
    assert data.beam_search.repetition_penalty == 1.0


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"beam_width": 0}, "beam_width must be at least 1"),
        ({"beam_width": 1.5}, "beam_width must be an integer"),
        ({"beam_width": True}, "beam_width must be an integer"),
        ({"beam_width": 3, "temperature": 0.7}, "needs temperature 0"),
        ({"beam_width": 3, "stream": True}, "final text only"),
        ({"beam_width": 3, "stop": ["</s>"]}, "does not support stop strings"),
        ({"beam_width": 3, "return_logprob": True}, "does not support logprobs"),
        (
            {"beam_width": 3, "beam_search_diversity_rate": "wide"},
            "beam_search_diversity_rate must be a number",
        ),
        (
            {"beam_width": 3, "beam_search_length_penalty": True},
            "beam_search_length_penalty must be a number",
        ),
        (
            {"beam_width": 3, "beam_search_diversity_mode": "sibling"},
            'beam_search_diversity_mode must be "parent" or "rank"',
        ),
        (
            {"beam_width": 3, "beam_search_early_stopping": "sometimes"},
            "beam_search_early_stopping must be true, false or",
        ),
    ],
)
def test_beam_request_rejects_invalid_or_unsupported_options(
    params: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_beam_request(params)
