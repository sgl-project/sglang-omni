# SPDX-License-Identifier: Apache-2.0
"""Client sampling parameter construction and transport."""

from __future__ import annotations

import dataclasses
from copy import deepcopy

import pytest

from sglang_omni.client.client import Client
from sglang_omni.client.types import GenerateRequest, SamplingParams
from sglang_omni.models.moss_tts.request_builders import build_generation_kwargs
from sglang_omni.pipeline.control_plane import deserialize_message, serialize_message
from sglang_omni.proto.messages import CompleteMessage, SubmitMessage
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.serve.openai_errors import generation_error_status_code

# The order as of the release that introduced presence_penalty. A field added anywhere but the
# end shifts every slot after it, so a caller's stop list would silently land on another field.
POSITIONAL_ORDER = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "epsilon_cutoff",
    "repetition_penalty",
    "stop",
    "stop_token_ids",
    "seed",
    "max_new_tokens",
)


def test_a_new_field_goes_after_the_established_positional_slots() -> None:
    """Red when a field is inserted in the middle, which would resolve a caller's argument to the wrong name."""
    names = [field.name for field in dataclasses.fields(SamplingParams)]

    assert tuple(names[: len(POSITIONAL_ORDER)]) == POSITIONAL_ORDER


def test_positional_construction_still_fills_the_same_fields() -> None:
    """A caller that passes seven positional values still gets the seventh into stop."""
    params = SamplingParams(0.7, 0.9, 50, 0.0, None, 1.1, ["</s>"])

    assert params.stop == ["</s>"]
    assert params.presence_penalty is None


def test_client_preserves_native_seeds_for_non_dflash_models() -> None:
    """Generic client leaves full seeds intact so native models keep their semantics."""
    wide_seed = 2**31 + 7
    request = Client.build_omni_request(
        GenerateRequest(
            prompt="sample",
            sampling=SamplingParams(seed=wide_seed),
            stage_sampling={"thinker": SamplingParams(seed=0)},
        )
    )
    assert request.params["seed"] == wide_seed
    assert request.params["stage_sampling"]["thinker"]["seed"] == 0
    resolved = build_generation_kwargs(request.params, tts_params={})
    assert resolved["seed"] == wide_seed

    negative_request = Client.build_omni_request(
        GenerateRequest(prompt="sample", sampling=SamplingParams(seed=-1))
    )
    assert negative_request.params["seed"] == -1
    with pytest.raises(ValueError, match="non-negative integer"):
        build_generation_kwargs(negative_request.params, tts_params={})


def test_extra_params_override_both_seed_names_without_truncation() -> None:
    request = Client.build_omni_request(
        GenerateRequest(
            prompt="sample",
            sampling=SamplingParams(seed=7),
            extra_params={"seed": 2**63 - 1, "sampling_seed": -1, "top_k": 5},
        )
    )
    assert request.params["seed"] == 2**63 - 1
    assert request.params["sampling_seed"] == -1
    assert request.params["top_k"] == 5

    with pytest.raises(ValueError, match="seed must be an integer, got bool"):
        Client.build_omni_request(
            GenerateRequest(prompt="sample", sampling=SamplingParams(seed=True))
        )
    with pytest.raises(ValueError, match="seed must be an integer, got bool"):
        Client.build_omni_request(
            GenerateRequest(prompt="sample", extra_params={"sampling_seed": False})
        )


def test_direct_submissions_preserve_64bit_seeds_and_reject_wire_overflow() -> None:
    """MessagePack-representable seeds pass untouched; out-of-range seeds fail instead of silently masking."""
    request = OmniRequest(
        inputs="sample",
        params={
            "seed": 2**64 - 1,
            "sampling_seed": -(2**63),
            "stage_params": {"generation": {"seed": 2**31 + 7}},
            "stage_sampling": {"thinker": {"sampling_seed": -1}},
        },
        metadata={"tts_params": {"seed": 0, "sampling_seed": 2**64 - 1}},
    )
    original = deepcopy(request)
    message = SubmitMessage("sample", StagePayload("sample", request, {}))
    received = deserialize_message(serialize_message(message))
    assert received.data.request.params == request.params
    assert (
        received.data.request.metadata["tts_params"] == request.metadata["tts_params"]
    )
    assert request == original

    for bad_request in (
        OmniRequest(inputs="sample", params={"seed": -(2**63) - 1}),
        OmniRequest(inputs="sample", params={"sampling_seed": 2**64}),
        OmniRequest(
            inputs="sample",
            params={"stage_params": {"generation": {"seed": 2**64 + 3}}},
        ),
        OmniRequest(
            inputs="sample",
            params={"stage_sampling": {"thinker": {"sampling_seed": -(2**63) - 1}}},
        ),
        OmniRequest(
            inputs="sample",
            metadata={"tts_params": {"seed": -(2**63) - 1}},
        ),
        OmniRequest(inputs={"prompt": "sample", "seed": 2**64}),
        OmniRequest(
            inputs="sample",
            params={"diffusion": {"seed": 2**64}},
        ),
        OmniRequest(
            inputs="sample",
            params={"sampling": {"seed": 2**64}},
        ),
        OmniRequest(
            inputs="sample",
            metadata={"audio_config": {"seed": 2**64}},
        ),
        OmniRequest(
            inputs="sample",
            params={"stage_sampling": {"thinker": {"seed": [2**64]}}},
        ),
    ):
        with pytest.raises(ValueError, match="MessagePack range") as error:
            serialize_message(
                SubmitMessage("sample", StagePayload("sample", bad_request, {}))
            )
        assert generation_error_status_code(error.value) == 400


def test_result_integer_overflow_is_not_a_bad_request() -> None:
    with pytest.raises(OverflowError) as error:
        serialize_message(CompleteMessage("sample", "thinker", True, {"count": 2**64}))
    assert generation_error_status_code(error.value) == 500
