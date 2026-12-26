# SPDX-License-Identifier: Apache-2.0
"""Opt-in Cosmos3 Edge visual generation, action prediction, and UMM interleaving on CUDA."""

import asyncio
import base64
import hashlib
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

import imageio.v3 as iio
import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.client.client import Client
from sglang_omni.client.types import (
    CompletionResult,
    GenerateRequest,
    UMMCompletionResult,
)
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import PipelineConfig
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner
from sglang_omni.utils.checkpoint import resolve_checkpoint
from tests.unit_test.fixtures.accelerator import require_cuda

pytestmark = [pytest.mark.benchmark, pytest.mark.accelerator]

EDGE_MODEL_PATH = "nvidia/Cosmos3-Edge@a9d944e2c6a1bf9f48b92ad16348e70c5f1836ba"
EDGE_POLICY_DROID_MODEL_PATH = (
    "nvidia/Cosmos3-Edge-Policy-DROID@68b17b3c959ccd0999de9a972c5f7c8b57112f86"
)
# note (Yixiao Zeng): Measured on DGX Spark (121 GiB), where Reasoner (0.4) and Edge DiT coexist within 80 GiB.
MIN_SINGLE_GPU_UMM_BYTES = 80 * 1024**3
# note (Yixiao Zeng): Measured Edge frames exceed 20.0 spatial uint8 deviation; 1.0 rejects solid-color frames.
MIN_SPATIAL_PIXEL_DEVIATION = 1.0
REASONER_MEMORY_FRACTION = 0.4
GENERATION_MEMORY_FRACTION = 0.5
LAYERWISE_RESIDENT_LAYERS = 4
SERVER_TIMEOUT_SECONDS = 900
STOP_TIMEOUT_SECONDS = 90

VisualCaseName = Literal[
    "t2i_landscape",
    "t2i_portrait",
    "t2v_53",
    "t2v_121",
    "i2v_53",
    "i2v_121",
    "video_continuation_53",
]
ActionMode = Literal["inverse_dynamics", "policy"]
ObservationField = Literal["video_path", "image_path"]
ResidencyMode = Literal["resident", "layerwise-offload"]
PixelHashes = dict[VisualCaseName, str]


class GenerationServerOverrides(TypedDict):
    attention_backend: Literal["torch_sdpa"]
    warmup_mode: Literal["off"]
    component_residency: dict[Literal["transformer"], ResidencyMode]
    layerwise_resident_layers: NotRequired[dict[Literal["transformer"], int]]


@dataclass(frozen=True)
class VisualCase:
    width_pixels: int
    height_pixels: int
    frame_count: int
    conditioning_field: ObservationField | None = None
    asset_filename: str = ""
    control_case: VisualCaseName | None = None
    prompt_override: str | None = None


@dataclass(frozen=True)
class ActionCase:
    domain_name: str
    observation_field: ObservationField
    asset_filename: str
    frames_per_second: int
    expected_action_shape: tuple[int, int]
    raw_action_dimensions: int | None = None


VISUAL_CASES: dict[VisualCaseName, VisualCase] = {
    "t2i_landscape": VisualCase(448, 256, 1, prompt_override="A red ceramic mug."),
    "t2i_portrait": VisualCase(256, 448, 1, prompt_override="A tall potted plant."),
    "t2v_53": VisualCase(448, 256, 53),
    "t2v_121": VisualCase(832, 480, 121),
    "i2v_53": VisualCase(448, 256, 53, "image_path", "example_i2v_input.jpg", "t2v_53"),
    "i2v_121": VisualCase(
        832, 480, 121, "image_path", "example_i2v_input.jpg", "t2v_121"
    ),
    "video_continuation_53": VisualCase(
        448, 256, 53, "video_path", "example_action_id_av_0_input.mp4", "t2v_53"
    ),
}
ACTION_CASES: dict[ActionMode, ActionCase] = {
    "inverse_dynamics": ActionCase(
        "av", "video_path", "example_action_id_av_0_input.mp4", 10, (16, 9)
    ),
    "policy": ActionCase(
        "droid_lerobot", "image_path", "example_i2v_input.jpg", 5, (16, 8), 8
    ),
}


def require_edge_generation_checkpoint() -> tuple[str, Path]:
    if os.environ.get("RUN_COSMOS3_EDGE_TESTS") != "1":
        pytest.skip("Set RUN_COSMOS3_EDGE_TESTS=1 to load the official Edge checkpoint")
    else:
        require_cuda()
    edge_model_path = os.environ.get("COSMOS3_EDGE_MODEL", EDGE_MODEL_PATH)
    return edge_model_path, Path(resolve_checkpoint(edge_model_path)) / "assets"


def generation_server_overrides(
    should_offload_layers: bool,
) -> GenerationServerOverrides:
    residency: ResidencyMode = (
        "layerwise-offload" if should_offload_layers else "resident"
    )
    overrides: GenerationServerOverrides = {
        "attention_backend": "torch_sdpa",
        "warmup_mode": "off",
        "component_residency": {"transformer": residency},
    }
    if should_offload_layers:
        overrides["layerwise_resident_layers"] = {
            "transformer": LAYERWISE_RESIDENT_LAYERS
        }
    else:
        pass
    return overrides


async def run_pipeline_requests(
    pipeline_config: PipelineConfig,
    requests: tuple[tuple[str, GenerateRequest], ...],
) -> list[CompletionResult]:
    runner = MultiProcessPipelineRunner(pipeline_config)
    try:
        await runner.start(timeout=SERVER_TIMEOUT_SECONDS)
        client = Client(runner.coordinator)
        return [
            await asyncio.wait_for(
                client.completion(request, request_id=request_id),
                timeout=SERVER_TIMEOUT_SECONDS,
            )
            for request_id, request in requests
        ]
    finally:
        await asyncio.wait_for(runner.stop(), timeout=STOP_TIMEOUT_SECONDS)


async def run_visual_residency(
    model_path: str,
    assets_directory: Path,
    residency_directory: Path,
    selected_cases: tuple[VisualCaseName, ...],
    should_offload_layers: bool,
) -> PixelHashes:
    negative_prompt = (assets_directory / "negative_prompt.json").read_text()
    video_prompt = (
        (assets_directory / "example_i2v_prompt.json").read_text()
        if any(VISUAL_CASES[name].prompt_override is None for name in selected_cases)
        else ""
    )
    pipeline_config = ConfigManager.from_model_path(model_path).config
    generation_factory = pipeline_config.stage_named("generation").factory
    generation_factory.server_args_overrides = dict(
        generation_server_overrides(should_offload_layers)
    )
    generation_factory.output_dir = str(residency_directory / "media")
    requests: list[tuple[str, GenerateRequest]] = []
    for case_name in selected_cases:
        visual_case = VISUAL_CASES[case_name]
        conditioning: dict[str, str] = {}
        if visual_case.conditioning_field is not None:
            conditioning[visual_case.conditioning_field] = str(
                assets_directory / visual_case.asset_filename
            )
            if visual_case.conditioning_field == "video_path":
                conditioning["condition_video_keep"] = "first"
            else:
                pass
        else:
            pass
        visual_request = GenerateRequest(
            prompt={
                "prompt": visual_case.prompt_override or video_prompt,
                "negative_prompt": negative_prompt,
                "width": visual_case.width_pixels,
                "height": visual_case.height_pixels,
                "num_frames": visual_case.frame_count,
                "num_inference_steps": 20,
                "output_compression": 100,
                "use_guardrails": False,
                "seed": 0,
                **conditioning,
            },
            stream=False,
        )
        requests.append((case_name, visual_request))
    completions = await run_pipeline_requests(pipeline_config, tuple(requests))
    pixel_hashes: PixelHashes = {}
    for case_name, completion in zip(selected_cases, completions, strict=True):
        visual_case = VISUAL_CASES[case_name]
        assert completion.finish_reason == "stop"
        assert completion.media and len(completion.media) == 1
        raw_media_path = completion.media[0].get("path")
        assert isinstance(raw_media_path, str)
        pixel_array = iio.imread(Path(raw_media_path))
        if pixel_array.ndim == 3:
            pixel_array = pixel_array[None]
        else:
            pass
        expected_pixel_shape = (
            visual_case.frame_count,
            visual_case.height_pixels,
            visual_case.width_pixels,
            3,
        )
        assert pixel_array.shape == expected_pixel_shape
        assert pixel_array.dtype == np.uint8
        frame_deviations = pixel_array.std(axis=(1, 2)).max(axis=-1)
        assert frame_deviations.min() > MIN_SPATIAL_PIXEL_DEVIATION
        pixel_hashes[case_name] = hashlib.sha256(pixel_array.tobytes()).hexdigest()
    return pixel_hashes


@pytest.fixture(scope="module")
def visual_runs(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> tuple[PixelHashes, PixelHashes]:
    edge_model_path, assets_directory = require_edge_generation_checkpoint()
    requested_cases = {
        test_node.callspec.params["visual_case"]
        for test_node in request.session.items
        if isinstance(test_node, pytest.Function)
        and test_node.obj is test_visual_residency_preserves_decoded_pixels
    }
    needed_cases = requested_cases | {
        VISUAL_CASES[name].control_case for name in requested_cases
    }
    selected_cases = tuple(name for name in VISUAL_CASES if name in needed_cases)
    output_directory = Path(
        os.environ.get("COSMOS3_TEST_OUTPUT")
        or tmp_path_factory.mktemp("cosmos3-edge-generation")
    ).resolve()
    resident_hashes, offloaded_hashes = [
        asyncio.run(
            run_visual_residency(
                edge_model_path,
                assets_directory,
                output_directory / arm_name,
                selected_cases,
                should_offload,
            )
        )
        for arm_name, should_offload in (
            ("baseline", False),
            ("layerwise_offload", True),
        )
    ]
    return resident_hashes, offloaded_hashes


@pytest.mark.parametrize("visual_case", tuple(VISUAL_CASES))
def test_visual_residency_preserves_decoded_pixels(
    visual_runs: tuple[PixelHashes, PixelHashes], visual_case: VisualCaseName
) -> None:
    """Layerwise offload must preserve decoded pixels across visual tasks on one CUDA GPU."""
    resident_hashes, offloaded_hashes = visual_runs
    assert offloaded_hashes[visual_case] == resident_hashes[visual_case]
    control_case = VISUAL_CASES[visual_case].control_case
    if control_case is not None:
        assert resident_hashes[visual_case] != resident_hashes[control_case]
    else:
        pass


@pytest.mark.parametrize("action_mode", tuple(ACTION_CASES))
@pytest.mark.asyncio
async def test_edge_action_prediction(action_mode: ActionMode, tmp_path: Path) -> None:
    """SDK action generation must save finite caller-owned predictions on one CUDA GPU."""
    edge_model_path, assets_directory = require_edge_generation_checkpoint()
    action_case = ACTION_CASES[action_mode]
    target_model_path = (
        os.environ.get("COSMOS3_EDGE_POLICY_MODEL", EDGE_POLICY_DROID_MODEL_PATH)
        if action_mode == "policy"
        else edge_model_path
    )
    pipeline_config = ConfigManager.from_model_path(target_model_path).config
    generation_factory = pipeline_config.stage_named("generation").factory
    generation_factory.output_dir = str(tmp_path / "actions")
    generation_factory.server_args_overrides = dict(generation_server_overrides(True))
    extra_dimensions = (
        {"raw_action_dim": action_case.raw_action_dimensions}
        if action_case.raw_action_dimensions is not None
        else {}
    )
    action_request = GenerateRequest(
        prompt={
            "action_mode": action_mode,
            "domain_name": action_case.domain_name,
            action_case.observation_field: str(
                assets_directory / action_case.asset_filename
            ),
            "num_frames": 17,
            "fps": action_case.frames_per_second,
            "num_inference_steps": 10,
            "guidance_scale": 1.0,
            "use_guardrails": False,
            "seed": 0,
            **extra_dimensions,
        },
        stream=False,
    )
    (completion,) = await run_pipeline_requests(
        pipeline_config, ((f"action-{action_mode}", action_request),)
    )
    assert completion.finish_reason == "stop"
    assert completion.media and len(completion.media) == 1
    media_entry = completion.media[0]
    assert media_entry.get("modality") == "action"
    raw_action_path = media_entry.get("path")
    assert isinstance(raw_action_path, str)
    action_response = json.loads(Path(raw_action_path).read_text())
    assert action_response["object"] == "action.generation"
    assert len(action_response["data"]) == 1
    assert action_response["usage"]["batch_size"] == 1
    action_payload = action_response["data"][0]["action"]
    assert action_payload["action_mode"] == action_mode
    expected_shape = action_case.expected_action_shape
    assert tuple(action_payload["shape"]) == expected_shape
    assert action_response["usage"]["action_horizon"] == expected_shape[0]
    action_values = np.asarray(action_payload["values"])
    assert np.issubdtype(action_values.dtype, np.floating)
    assert action_values.shape == expected_shape
    assert np.isfinite(action_values).all()


@pytest.mark.asyncio
async def test_edge_interleaved_image_feedback(tmp_path: Path) -> None:
    """Interleaved Edge UMM must emit a valid image then text on two CUDA GPUs or one 80+ GiB GPU."""
    if os.environ.get("RUN_COSMOS3_EDGE_UMM_TESTS") != "1":
        pytest.skip("Set RUN_COSMOS3_EDGE_UMM_TESTS=1 to run the Edge UMM pipeline")
    else:
        require_cuda()
    if (
        torch.cuda.device_count() < 2
        and torch.cuda.get_device_properties(0).total_memory < MIN_SINGLE_GPU_UMM_BYTES
    ):
        pytest.skip("Edge UMM requires two CUDA GPUs or one 80+ GiB GPU")
    else:
        pass
    edge_model_path = os.environ.get("COSMOS3_EDGE_MODEL", EDGE_MODEL_PATH)
    pipeline_config = ConfigManager.from_model_path(edge_model_path, "umm").config
    generation_stage = pipeline_config.stage_named("generation")
    if torch.cuda.device_count() == 1:
        reasoner_stage = pipeline_config.stage_named("reasoner")
        reasoner_stage.gpu = 0
        reasoner_stage.gpu_memory_fraction = REASONER_MEMORY_FRACTION
        generation_stage.gpu_memory_fraction = GENERATION_MEMORY_FRACTION
    else:
        pass
    generation_stage.factory.output_dir = str(tmp_path / "media")
    # note (Yixiao Zeng): One generation turn between two Reasoner turns bounds the smoke test to three dispatches.
    pipeline_config.stage_named("orchestrator").factory.max_dispatches = 3
    prompt_text = "Generate a red cube on a table, then describe it in one sentence."
    generation_options = dict(
        width=448, height=256, num_inference_steps=20, use_guardrails=False, seed=7
    )
    interleaved_request = GenerateRequest(
        prompt=prompt_text, stage_params={"generation": generation_options}, stream=True
    )
    (completion,) = await run_pipeline_requests(
        pipeline_config, (("edge-feedback", interleaved_request),)
    )
    assert isinstance(completion, UMMCompletionResult)
    segments = completion.segments
    assert [segment.kind for segment in segments[-2:]] == ["image", "text"]
    final_text = segments[-1].data
    assert isinstance(final_text, str) and final_text.strip()
    image_payload = segments[-2].data
    assert isinstance(image_payload, dict)
    image_url = image_payload["url"]
    assert isinstance(image_url, str)
    image_bytes = base64.b64decode(image_url.split(",", 1)[1], validate=True)
    assert hashlib.sha256(image_bytes).hexdigest() == image_payload["sha256"]
    with Image.open(io.BytesIO(image_bytes)) as decoded_image:
        decoded_image.load()
        assert decoded_image.size == (448, 256)
