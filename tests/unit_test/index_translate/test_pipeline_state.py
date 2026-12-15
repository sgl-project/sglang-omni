# SPDX-License-Identifier: Apache-2.0
"""Typed payload, routing, projection and merge helpers."""

from __future__ import annotations

import pytest
import torch

from sglang_omni.models.index_translate.omni.merge import merge_for_thinker
from sglang_omni.models.index_translate.omni.payload_types import (
    AUDIO_STAGE,
    IMAGE_STAGE,
    MM_AGGREGATE_STAGE,
    IndexOmniPipelineState,
)
from sglang_omni.models.index_translate.omni.request_builders import (
    project_encoder_to_mm_aggregate,
    project_preprocessing_to_audio_encoder,
    project_preprocessing_to_image_encoder,
    project_preprocessing_to_mm_aggregate,
    resolve_mm_aggregate_wait_sources,
    resolve_preprocessing_next_stages,
)
from sglang_omni.proto import OmniRequest, StagePayload


def make_payload(state: IndexOmniPipelineState) -> StagePayload:
    return StagePayload(
        request_id="req-1",
        request=OmniRequest(inputs=None, params={"max_new_tokens": 16}),
        data=state.to_dict(),
    )


def text_state() -> IndexOmniPipelineState:
    return IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "prompt_text": "hello",
        },
        generation={"max_new_tokens": 16, "temperature": 0.0},
        response={"target_language": "en", "duration_s": 0.0, "kind": "text"},
    )


def media_state(kind: str) -> IndexOmniPipelineState:
    if kind == "image":
        encoder_inputs = {
            IMAGE_STAGE: {
                "pixel_values": torch.zeros(4, 24),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }
        }
        media = {
            "image": {
                "identity": "11" * 32,
                "offsets": [(1, 4)],
                "num_tokens": 1,
                "token_id": 10,
                "cache_key": "image-key",
                "modality": "image",
            }
        }
    else:
        encoder_inputs = {
            AUDIO_STAGE: {
                "input_features": torch.zeros(8, 100),
                "audio_feature_lengths": torch.tensor([100]),
            }
        }
        media = {
            "audio": {
                "identity": "22" * 32,
                "offsets": [(1, 13)],
                "num_tokens": 13,
                "token_id": 33,
                "cache_key": "audio-key",
                "modality": "audio",
            }
        }
    return IndexOmniPipelineState(
        prompt={
            "input_ids": torch.tensor([1, 2, 3, 4], dtype=torch.long),
            "prompt_text": "",
            "mrope_positions": torch.zeros(3, 4, dtype=torch.long),
            "mrope_position_delta": torch.zeros(1, 1, dtype=torch.long),
        },
        media=media,
        encoder_inputs=encoder_inputs,
        generation={"max_new_tokens": 16, "temperature": 0.0},
        response={"target_language": "en", "duration_s": 1.0, "kind": kind},
    )


def test_preprocessing_routing_and_wait_sources():
    text_payload = make_payload(text_state())
    image_payload = make_payload(media_state("image"))
    audio_payload = make_payload(media_state("audio"))

    assert resolve_preprocessing_next_stages("req", text_payload) == [
        MM_AGGREGATE_STAGE
    ]
    assert resolve_preprocessing_next_stages("req", image_payload) == [
        IMAGE_STAGE,
        MM_AGGREGATE_STAGE,
    ]
    assert resolve_preprocessing_next_stages("req", audio_payload) == [
        AUDIO_STAGE,
        MM_AGGREGATE_STAGE,
    ]

    text_projected = project_preprocessing_to_mm_aggregate(text_payload)
    image_projected = project_preprocessing_to_mm_aggregate(image_payload)
    audio_projected = project_preprocessing_to_mm_aggregate(audio_payload)
    assert resolve_mm_aggregate_wait_sources(
        "req", "preprocessing", text_projected
    ) == ["preprocessing"]
    assert resolve_mm_aggregate_wait_sources(
        "req", "preprocessing", image_projected
    ) == ["preprocessing", IMAGE_STAGE]
    assert resolve_mm_aggregate_wait_sources(
        "req", "preprocessing", audio_projected
    ) == ["preprocessing", AUDIO_STAGE]
    assert (
        resolve_mm_aggregate_wait_sources("req", "image_encoder", image_payload) is None
    )


def test_preprocessing_and_encoder_projections_strip_heavy_payloads():
    image_payload = make_payload(media_state("image"))
    image_projection = project_preprocessing_to_image_encoder(image_payload)
    projected_state = IndexOmniPipelineState.from_dict(image_projection.data)
    assert set(projected_state.encoder_inputs) == {IMAGE_STAGE}
    assert projected_state.prompt is None
    assert projected_state.media == {}
    assert "pixel_values" in projected_state.encoder_inputs[IMAGE_STAGE]

    audio_payload = make_payload(media_state("audio"))
    audio_projection = project_preprocessing_to_audio_encoder(audio_payload)
    audio_projected_state = IndexOmniPipelineState.from_dict(audio_projection.data)
    assert set(audio_projected_state.encoder_inputs) == {AUDIO_STAGE}
    assert "input_features" in audio_projected_state.encoder_inputs[AUDIO_STAGE]

    aggregate_projection = project_preprocessing_to_mm_aggregate(image_payload)
    aggregate_state = IndexOmniPipelineState.from_dict(aggregate_projection.data)
    assert aggregate_state.encoder_inputs == {IMAGE_STAGE: {}}
    assert aggregate_state.prompt["input_ids"].tolist() == [1, 2, 3, 4]
    assert aggregate_state.media["image"]["token_id"] == 10
    assert aggregate_state.generation["max_new_tokens"] == 16
    assert aggregate_state.response["kind"] == "image"

    encoder_payload = make_payload(
        IndexOmniPipelineState(
            encoder_outs={
                IMAGE_STAGE: {
                    "image_embeds": torch.ones(1, 8),
                    "image_grid_thw": torch.tensor([[1, 2, 2]]),
                }
            }
        )
    )
    encoder_projection = project_encoder_to_mm_aggregate(encoder_payload)
    encoder_state = IndexOmniPipelineState.from_dict(encoder_projection.data)
    assert set(encoder_state.encoder_outs) == {IMAGE_STAGE}
    assert encoder_state.encoder_outs[IMAGE_STAGE]["image_embeds"].shape == (1, 8)


def test_merge_for_thinker_builds_model_inputs_and_clears_stage_state():
    image_payload = make_payload(media_state("image"))
    preprocessing = project_preprocessing_to_mm_aggregate(image_payload)
    encoder_payload = make_payload(
        IndexOmniPipelineState(
            encoder_outs={IMAGE_STAGE: {"image_embeds": torch.ones(1, 8)}}
        )
    )
    encoder = project_encoder_to_mm_aggregate(encoder_payload)
    merged = merge_for_thinker({"preprocessing": preprocessing, IMAGE_STAGE: encoder})
    state = IndexOmniPipelineState.from_dict(merged.data)
    assert state.thinker_inputs["model_inputs"]["image_embeds"].shape == (1, 8)
    assert state.thinker_inputs["media"]["image"]["identity"] == "11" * 32
    assert state.media == {}
    assert state.encoder_inputs == {}
    assert state.encoder_outs == {}
    assert state.prompt["input_ids"].tolist() == [1, 2, 3, 4]
    assert state.generation["max_new_tokens"] == 16
    assert state.response["kind"] == "image"


def test_merge_for_thinker_text_only_and_mixed_rejection():
    text_payload = make_payload(text_state())
    preprocessing = project_preprocessing_to_mm_aggregate(text_payload)
    merged = merge_for_thinker({"preprocessing": preprocessing})
    state = IndexOmniPipelineState.from_dict(merged.data)
    assert state.thinker_inputs["model_inputs"] == {}
    assert state.thinker_inputs["media"] == {}

    image_preprocessing = project_preprocessing_to_mm_aggregate(
        make_payload(media_state("image"))
    )
    image_encoder = project_encoder_to_mm_aggregate(
        make_payload(
            IndexOmniPipelineState(
                encoder_outs={IMAGE_STAGE: {"image_embeds": torch.ones(1, 8)}}
            )
        )
    )
    audio_encoder = project_encoder_to_mm_aggregate(
        make_payload(
            IndexOmniPipelineState(
                encoder_outs={AUDIO_STAGE: {"audio_embeds": torch.ones(13, 8)}}
            )
        )
    )
    with pytest.raises(ValueError):
        merge_for_thinker(
            {
                "preprocessing": image_preprocessing,
                IMAGE_STAGE: image_encoder,
                AUDIO_STAGE: audio_encoder,
            }
        )
