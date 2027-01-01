# SPDX-License-Identifier: Apache-2.0
"""Verify the image encoder stage accepts a preprocessing-supplied cache hit."""

from __future__ import annotations

from functools import lru_cache

import pytest
import torch

from sglang_omni.models.minicpm_o import stages
from sglang_omni.models.minicpm_o.payload_types import (
    ImageEncoderInputs,
    MiniCPMOPipelineState,
)
from sglang_omni.models.minicpm_o.request_builders import build_encoder_request
from sglang_omni.models.minicpm_o.routing import (
    IMAGE_STAGE,
    project_preprocessing_to_encoder,
    resolve_preprocessing_next_stages,
    resolve_thinker_wait_sources,
)
from sglang_omni.models.minicpm_o.stages import create_encoder_executor
from sglang_omni.models.minicpm_o.video_frontend import VideoDecodeCache
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.stage_cache import (
    StageCacheRegistry,
    StageOutputCache,
    stage_cache_scope,
)

STAGE_NAME = "cached_image_encoder"


class CountingEncoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.forward_calls: int = 0

    def forward(
        self, *, pixel_values: list[torch.Tensor], tgt_sizes: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        self.forward_calls += 1
        return {"image_embeds": torch.zeros(2, 3)}


def build_payload(
    stage_inputs: ImageEncoderInputs, stage_name: str = STAGE_NAME
) -> StagePayload:
    return StagePayload(
        request_id="cached-image",
        request=OmniRequest(inputs=[]),
        data=MiniCPMOPipelineState(encoder_inputs={stage_name: stage_inputs}).to_dict(),
    )


def test_cached_result_skips_the_encoder_forward() -> None:
    encoder = CountingEncoder()
    executor = create_encoder_executor(
        encoder,
        stage_name=STAGE_NAME,
        max_batch_size=1,
        max_batch_wait_ms=0,
        max_batch_mel_frames=None,
    )
    cached_result = {"image_embeds": torch.ones(2, 3)}

    output = executor.fn(
        build_payload(
            {"_active": True, "cache_key": "image-key", "cached_result": cached_result}
        )
    )

    assert encoder.forward_calls == 0
    state = MiniCPMOPipelineState.from_dict(output.data)
    torch.testing.assert_close(
        state.encoder_outs[STAGE_NAME]["image_embeds"],
        torch.ones(2, 3),
        rtol=0,
        atol=0,
    )


def test_build_encoder_request_keeps_cached_result_out_of_model_inputs() -> None:
    state = MiniCPMOPipelineState(
        encoder_inputs={
            STAGE_NAME: {
                "_active": True,
                "cache_key": "image-key",
                "cached_result": {"image_embeds": torch.zeros(2, 3)},
            }
        }
    )

    request = build_encoder_request(state, stage_name=STAGE_NAME)

    assert request.model_inputs == {}
    assert request.skip_result is not None


def test_preprocessing_executor_uses_the_encoder_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preprocessing can only hit the cache the encoder stage writes."""
    created_image_caches: list[StageOutputCache[dict[str, torch.Tensor]] | None] = []

    class RecordingPreprocessor:
        def __init__(
            self,
            model_path: str,
            *,
            speech_enabled: bool = False,
            device: torch.device = torch.device("cpu"),
            video_decode_threads: int,
            downsample_mode: str = "16x",
            image_cache: StageOutputCache[dict[str, torch.Tensor]] | None = None,
            video_decode_cache: VideoDecodeCache | None = None,
        ) -> None:
            created_image_caches.append(image_cache)

    def resolve_cpu_device(
        device: str | None = None, gpu_id: int | None = None
    ) -> torch.device:
        return torch.device("cpu")

    monkeypatch.setattr(stages, "MiniCPMOPreprocessor", RecordingPreprocessor)
    monkeypatch.setattr(stages, "register_minicpm_o_hf_config", lambda: None)
    monkeypatch.setattr(stages, "resolve_concrete_device", resolve_cpu_device)

    stages.create_preprocessing_executor("checkpoint", max_concurrency=1)

    assert len(created_image_caches) == 1
    assert created_image_caches[0] is stages.encoder_output_cache(IMAGE_STAGE)


def test_projection_copies_the_cached_result_container() -> None:
    """A shared container would send the payload through the relay, not a handoff."""
    cached_result = {"image_embeds": torch.ones(2, 3)}
    payload = build_payload(
        {"_active": True, "cache_key": "image-key", "cached_result": cached_result},
        stage_name=IMAGE_STAGE,
    )

    projected = project_preprocessing_to_encoder(payload, stage_name=IMAGE_STAGE)
    stage_inputs = MiniCPMOPipelineState.from_dict(projected.data).encoder_inputs[
        IMAGE_STAGE
    ]

    assert stage_inputs["cached_result"] == cached_result
    assert stage_inputs["cached_result"] is not cached_result


@pytest.mark.parametrize(
    "stage_inputs,expected_dispatch,expected_wait",
    [
        (
            {
                "_active": True,
                "cache_key": "image-key",
                "cached_result": {"image_embeds": torch.zeros(2, 3)},
            },
            ["image_encoder", "thinker"],
            ["preprocessing", "image_encoder"],
        ),
        (
            {
                "cache_key": "image-key",
                "pixel_values": [torch.zeros(3, 4, 4)],
                "tgt_sizes": torch.zeros(1, 2),
            },
            ["image_encoder", "thinker"],
            ["preprocessing", "image_encoder"],
        ),
        (
            {"cache_key": "image-key"},
            ["thinker"],
            ["preprocessing"],
        ),
    ],
    ids=["cache-hit", "cache-miss", "no-image"],
)
def test_image_branch_is_dispatched_without_pixel_values(
    stage_inputs: ImageEncoderInputs,
    expected_dispatch: list[str],
    expected_wait: list[str],
) -> None:
    """A hit ships no pixel values, so _active has to keep the branch scheduled."""
    payload = build_payload(stage_inputs, stage_name=IMAGE_STAGE)

    assert (
        resolve_preprocessing_next_stages("cached-image", payload) == expected_dispatch
    )
    assert (
        resolve_thinker_wait_sources("cached-image", "preprocessing", payload)
        == expected_wait
    )


@pytest.mark.parametrize("construction_order", ["preprocessing_first", "encoder_first"])
def test_shared_encoder_cache_registers_at_process_scope_for_both_orders(
    monkeypatch: pytest.MonkeyPatch,
    construction_order: str,
) -> None:
    """Both stage construction orders share one process-scoped cache that flushes cleanly."""
    created_image_caches: list[StageOutputCache[dict[str, torch.Tensor]] | None] = []

    class RecordingPreprocessor:
        def __init__(
            self,
            model_path: str,
            *,
            speech_enabled: bool = False,
            device: torch.device = torch.device("cpu"),
            video_decode_threads: int,
            downsample_mode: str = "16x",
            image_cache: StageOutputCache[dict[str, torch.Tensor]] | None = None,
            video_decode_cache: VideoDecodeCache | None = None,
        ) -> None:
            created_image_caches.append(image_cache)

    def resolve_cpu_device(
        device: str | None = None, gpu_id: int | None = None
    ) -> torch.device:
        return torch.device("cpu")

    process_caches = StageCacheRegistry()
    preprocessing_stage_caches = StageCacheRegistry()
    encoder_stage_caches = StageCacheRegistry()
    encoder = CountingEncoder()

    isolated_cache_factory = lru_cache(maxsize=None)(
        stages.encoder_output_cache.__wrapped__
    )
    monkeypatch.setattr(stages, "PROCESS_STAGE_CACHES", process_caches)
    monkeypatch.setattr(stages, "encoder_output_cache", isolated_cache_factory)
    monkeypatch.setattr(stages, "MiniCPMOPreprocessor", RecordingPreprocessor)
    monkeypatch.setattr(stages, "register_minicpm_o_hf_config", lambda: None)
    monkeypatch.setattr(stages, "resolve_concrete_device", resolve_cpu_device)

    if construction_order == "preprocessing_first":
        with stage_cache_scope(preprocessing_stage_caches):
            stages.create_preprocessing_executor("checkpoint", max_concurrency=1)
        with stage_cache_scope(encoder_stage_caches):
            executor = create_encoder_executor(
                encoder,
                stage_name=IMAGE_STAGE,
                max_batch_size=1,
                max_batch_wait_ms=0,
                max_batch_mel_frames=None,
            )
    else:
        with stage_cache_scope(encoder_stage_caches):
            executor = create_encoder_executor(
                encoder,
                stage_name=IMAGE_STAGE,
                max_batch_size=1,
                max_batch_wait_ms=0,
                max_batch_mel_frames=None,
            )
        with stage_cache_scope(preprocessing_stage_caches):
            stages.create_preprocessing_executor("checkpoint", max_concurrency=1)

    assert len(created_image_caches) == 1
    shared_cache = created_image_caches[0]
    assert shared_cache is stages.encoder_output_cache(IMAGE_STAGE)

    executor.fn(
        build_payload(
            {
                "cache_key": "shared-image-key",
                "pixel_values": [torch.zeros(3, 4, 4)],
                "tgt_sizes": torch.zeros(1, 2),
            },
            stage_name=IMAGE_STAGE,
        )
    )
    assert encoder.forward_calls == 1
    assert shared_cache.get("shared-image-key") is not None

    assert preprocessing_stage_caches.cache_stats() == {}
    assert encoder_stage_caches.cache_stats() == {}
    expected_cache_id = f"{IMAGE_STAGE}_outputs:1"
    stats_before = process_caches.cache_stats()
    assert list(stats_before) == [expected_cache_id]
    assert stats_before[expected_cache_id]["entries"] == 1

    cleared, busy = process_caches.clear()
    assert cleared == [expected_cache_id]
    assert busy == []
    assert shared_cache.get("shared-image-key") is None
    assert process_caches.cache_stats()[expected_cache_id]["entries"] == 0
