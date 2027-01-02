"""Exercise reference preprocessing, native editing and sequential outputs."""

import dataclasses
import pickle
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock, Mock, patch

import pytest

pytest.importorskip("sglang")

import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api
from sglang.multimodal_gen.runtime.entrypoints.openai import utils as image_api_utils
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload_components import (
    RESIDENCY_LIFETIME_PERMANENT,
    RESIDENCY_LIFETIME_STAGE,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from sglang.multimodal_gen.runtime.platforms import current_platform

from sglang_omni.models.sensenova_u1.native import generation
from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.image_edit import SenseNovaU1InputStage
from sglang_omni.models.sensenova_u1.native.pipeline_config import (
    SenseNovaU1PipelineConfig,
)
from sglang_omni.models.sensenova_u1.native.sampling import (
    MAX_REFERENCE_COUNT,
    SenseNovaU1SamplingParams,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel


@pytest.mark.parametrize("explicit_size", [False, True])
def test_reference_preparation_preserves_alpha_and_size_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit_size: bool
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    reference_path = tmp_path / "reference.png"
    reference = Image.new("RGBA", (1024, 512), (0, 0, 0, 0))
    reference.putpixel((0, 0), (255, 0, 0, 255))
    reference.save(reference_path)
    sampling = SenseNovaU1SamplingParams(
        prompt="change the background",
        image_path=str(reference_path),
        **({"width": 64, "height": 64} if explicit_size else {}),
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.extra["explicit_fields"] = ["width", "height"] if explicit_size else []
    stage = SenseNovaU1InputStage()
    request.condition_image = stage.load_condition_image(str(reference_path))
    stage.preprocess_condition_image(request, None, 64, 32)
    prepared = request.condition_image[0]
    assert prepared.size == (1024, 512)
    assert prepared.getpixel((0, 0)) == (255, 0, 0)
    assert prepared.getpixel((1, 0)) == (255, 255, 255)
    assert (request.width, request.height) == (
        (64, 64) if explicit_size else (2048, 2048)
    )


def test_reference_order_is_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="combine the images",
        image_path=["red.png", "blue.png"],
        width=64,
        height=64,
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.extra["explicit_fields"] = ["width", "height"]
    request.condition_image = [
        Image.new("RGB", (64, 64), color) for color in ["red", "blue"]
    ]
    SenseNovaU1InputStage().preprocess_condition_image(request, None, 64, 64)
    assert [image.size for image in request.condition_image] == [(512, 512)] * 2
    assert [image.getpixel((0, 0)) for image in request.condition_image] == [
        (255, 0, 0),
        (0, 0, 255),
    ]
    assert (request.width, request.height) == (64, 64)


def test_reference_pixel_overflow_is_rejected_before_resize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Aligned reference sizes could exceed the total budget before generation."""
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="combine the images", image_path=["reference.png"] * 60
    )
    request = Req(sampling_params=sampling)
    references = [Image.new("RGB", (32, 64)) for _ in range(60)]
    request.condition_image = references
    with patch.object(
        Image.Image, "resize", autospec=True, side_effect=Image.Image.resize
    ) as resize:
        with pytest.raises(ValueError, match="exceeding the total limit"):
            SenseNovaU1InputStage().preprocess_condition_image(request, None, 64, 64)
        resize.assert_not_called()
    assert request.condition_image is references


def test_reference_pixel_budget_allows_exact_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="combine the images", image_path=["reference.png"] * 64
    )
    request = Req(sampling_params=sampling)
    request.condition_image = [Image.new("RGB", (64, 64)) for _ in range(64)]
    SenseNovaU1InputStage().preprocess_condition_image(request, None, 64, 64)
    assert len(request.condition_image) == 64
    assert all(image.size == (512, 512) for image in request.condition_image)
    assert (
        sum(image.width * image.height for image in request.condition_image) == 4096**2
    )


@pytest.mark.parametrize(
    "parameters",
    [
        {"img_cfg_scale": -1},
        {"img_cfg_scale": float("nan")},
    ],
)
def test_invalid_edit_parameters_are_rejected(
    parameters: dict[str, float | int | str]
) -> None:
    with pytest.raises(ValidationError):
        SenseNovaU1SamplingParams(
            prompt="edit", image_path="reference.png", **parameters
        )


@pytest.mark.parametrize(
    "prompt",
    [
        "edit",
        "<image> edit",
        "<image><image> edit",
        "Write <img> on the sign",
        "Write </img> on the sign",
    ],
)
def test_edit_accepts_implicit_and_explicit_references(prompt: str) -> None:
    SenseNovaU1SamplingParams(prompt=prompt, image_path=["first.png", "second.png"])


def test_edit_reference_count_limit() -> None:
    image_path = [f"reference{index}.png" for index in range(MAX_REFERENCE_COUNT + 1)]
    with pytest.raises(ValueError, match="at most 64 reference images"):
        SenseNovaU1SamplingParams(prompt="edit", image_path=image_path)
    with pytest.raises(ValueError, match="more image placeholders than reference"):
        SenseNovaU1SamplingParams(prompt="<image><image> edit", image_path="ref.png")


@pytest.mark.parametrize(
    "device_type,prompt,error_message",
    [
        (
            "cuda",
            "<image><image> edit",
            "Prompt has more image placeholders than reference images",
        ),
        (
            "cuda",
            "Write <IMG_CONTEXT> on the sign",
            "SenseNova editing prompts must not contain <IMG_CONTEXT>; "
            "use <image> to reference an input image",
        ),
        (
            "xpu",
            "Change the background to blue.",
            "input_reference is not supported for T2I models.",
        ),
        (
            "cpu",
            "Change the background to blue.",
            "input_reference is not supported for T2I models.",
        ),
    ],
)
def test_edit_api_rejects_invalid_requests_before_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_type: Literal["cuda", "xpu", "cpu"],
    prompt: str,
    error_message: str,
) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: device_type == "xpu")
    monkeypatch.setattr(current_platform, "is_cpu", lambda: device_type == "cpu")
    server_args = SimpleNamespace(
        model_path=str(tmp_path),
        pipeline_class_name="SenseNovaU1Pipeline",
        pipeline_config=SenseNovaU1PipelineConfig(),
        input_save_path=None,
        output_path=None,
        comfyui_mode=False,
        revision=None,
    )
    monkeypatch.setattr(image_api, "get_global_server_args", lambda: server_args)
    monkeypatch.setattr(image_api_utils, "get_global_server_args", lambda: server_args)
    dispatch = AsyncMock()
    monkeypatch.setattr(image_api.async_scheduler_client, "forward", dispatch)
    image_bytes = BytesIO()
    Image.new("RGB", (32, 32)).save(image_bytes, format="PNG")
    app = FastAPI()
    app.include_router(image_api.router)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/v1/images/edits",
            data={"prompt": prompt, "generator_device": "cpu"},
            files={"image": ("reference.png", image_bytes.getvalue(), "image/png")},
        )
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == error_message
    dispatch.assert_not_called()


def test_t2i_skips_unused_edit_guidance() -> None:
    """T2I requests ignore edit-only guidance and keep its default out of pickles."""
    SenseNovaU1SamplingParams(prompt="a landscape", img_cfg_scale=-1)
    sampling = SenseNovaU1SamplingParams(prompt="a landscape")
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    assert request.image_path is None
    assert b"img_cfg_scale" not in pickle.dumps(request)
    edit = dataclasses.replace(
        SenseNovaU1SamplingParams(prompt="a landscape", img_cfg_scale=2.5),
        image_path="reference.png",
    )
    assert edit.img_cfg_scale == 2.5


@pytest.mark.parametrize(
    "output_count,free_memory_bytes,reserved_memory_bytes",
    [(1, 4096, 1024), (2, 2048, 3072)],
)
def test_edit_parameters_reach_each_sequential_output(
    monkeypatch: pytest.MonkeyPatch,
    output_count: int,
    free_memory_bytes: int,
    reserved_memory_bytes: int,
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="edit",
        image_path="reference.png",
        width=64,
        height=32,
        img_cfg_scale="1.5",
        negative_prompt="watermark",
        seed=7,
        num_outputs_per_prompt=output_count,
        generator_device="cpu",
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (64, 32))]
    edit = Mock(return_value=torch.zeros(1, 3, 32, 64))
    monkeypatch.setattr(generation, "it2i_generate", edit)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", Mock(return_value=(free_memory_bytes, 8192))
    )
    monkeypatch.setattr(
        torch.cuda, "memory_reserved", Mock(return_value=reserved_memory_bytes)
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", Mock(return_value=1024))
    model = Mock(device=torch.device("cuda", 0))
    server_args = SimpleNamespace(pipeline_config=SenseNovaU1PipelineConfig())
    generation_stage = SenseNovaU1GenerationStage(model, Mock())
    expanded_requests = list(
        SenseNovaU1InputStage().iter_sequential_requests(request, server_args)
    )
    assert len(expanded_requests) == output_count
    for output_index, expanded_request in enumerate(expanded_requests):
        assert expanded_request.num_outputs_per_prompt == 1
        assert expanded_request.image_path == "reference.png"
        output = generation_stage.forward(expanded_request, server_args)
        assert edit.call_args.args[3] is request.condition_image
        assert edit.call_args.kwargs["memory_budget_bytes"] == 4096
        assert edit.call_args.kwargs["img_cfg_scale"] == 1.5
        assert edit.call_args.kwargs["negative_prompt"] == "watermark"
        assert edit.call_args.kwargs["image_size"] == (64, 32)
        assert edit.call_args.kwargs["seed"] == 7 + output_index
        assert output.output[0].shape == (3, 32, 64)
        assert torch.equal(output.output[0], torch.full((3, 32, 64), 0.5))
    assert edit.call_count == output_count
    model.t2i_generate.assert_not_called()


@pytest.mark.parametrize(
    ("prefetch_size", "resident_layers", "residency_lifetime", "expected_budget_bytes"),
    [
        (1, 0, RESIDENCY_LIFETIME_STAGE, 1280),
        (2, 1, RESIDENCY_LIFETIME_STAGE, 512),
        (2, 1, RESIDENCY_LIFETIME_PERMANENT, 896),
    ],
)
def test_edit_budget_reserves_weights_not_yet_on_gpu(
    monkeypatch: pytest.MonkeyPatch,
    prefetch_size: int,
    resident_layers: int,
    residency_lifetime: str,
    expected_budget_bytes: int,
) -> None:
    """Offloaded edits reserve the decoder layers the prefix pass streams in.

    Admitting the edit against free memory alone lets the prefix pass run out
    of memory once prefetched layers arrive. Permanent resident layers are
    already on the device, so they add nothing to the reservation.
    """
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="edit", image_path="reference.png", generator_device="cpu"
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (64, 32))]
    edit = Mock(return_value=torch.zeros(1, 3, 32, 64))
    monkeypatch.setattr(generation, "it2i_generate", edit)
    monkeypatch.setattr(torch.cuda, "mem_get_info", Mock(return_value=(1536, 8192)))
    monkeypatch.setattr(torch.cuda, "memory_reserved", Mock(return_value=1536))
    monkeypatch.setattr(torch.cuda, "memory_allocated", Mock(return_value=1024))

    layer_path = "language_model.model.layers"
    layer_weight_bytes = (128, 256, 256, 256, 384, 512)
    # note (Wes): SGLang places permanent layers, the leading ones by default, on the device at load and keeps no host copy of them.
    permanent_layer_count = (
        resident_layers if residency_lifetime == RESIDENCY_LIFETIME_PERMANENT else 0
    )
    host_weights = {
        f"{layer_path}.{layer_index}.weight": torch.empty(
            weight_bytes, dtype=torch.uint8
        )
        for layer_index, weight_bytes in enumerate(layer_weight_bytes)
        if layer_index >= permanent_layer_count
    }
    device_weights = dict.fromkeys(host_weights, torch.empty(1))
    first_streamed_weight = f"{layer_path}.{permanent_layer_count}.weight"
    device_weights[first_streamed_weight] = host_weights[first_streamed_weight]
    offload_manager = SimpleNamespace(
        enabled=True,
        layers_attr_str=layer_path,
        num_layers=len(layer_weight_bytes),
        prefetch_size=prefetch_size,
        residency_lifetime=residency_lifetime,
        resident_layers=resident_layers,
        iter_cpu_weights=host_weights.items,
        get_target_with_name=device_weights.__getitem__,
    )
    model = Mock(
        spec=NEOChatModel,
        device=torch.device("cuda", 0),
        language_model=SimpleNamespace(model=Mock()),
        layerwise_offload_managers=[offload_manager],
    )
    server_args = SimpleNamespace(pipeline_config=SenseNovaU1PipelineConfig())
    SenseNovaU1GenerationStage(model, Mock()).forward(request, server_args)

    assert edit.call_args.kwargs["memory_budget_bytes"] == expected_budget_bytes


def test_edit_memory_budget_uses_npu_device_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="edit",
        image_path="reference.png",
        width=64,
        height=32,
        seed=7,
        generator_device="cpu",
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (64, 32))]
    edit = Mock(return_value=torch.zeros(1, 3, 32, 64))
    monkeypatch.setattr(generation, "it2i_generate", edit)
    npu_device = SimpleNamespace(type="npu", index=1)
    npu_module = SimpleNamespace(
        mem_get_info=Mock(return_value=(4096, 8192)),
        memory_reserved=Mock(return_value=3072),
        memory_allocated=Mock(return_value=1024),
    )
    get_device_module = Mock(return_value=npu_module)
    monkeypatch.setattr(torch, "get_device_module", get_device_module)
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        Mock(side_effect=AssertionError("NPU editing must not query torch.cuda")),
    )
    model = SimpleNamespace(
        device=npu_device, language_model=SimpleNamespace(model=Mock())
    )
    server_args = SimpleNamespace(pipeline_config=SenseNovaU1PipelineConfig())
    output = SenseNovaU1GenerationStage(model, Mock()).forward(request, server_args)
    get_device_module.assert_called_once_with(npu_device)
    npu_module.mem_get_info.assert_called_once_with(npu_device)
    npu_module.memory_reserved.assert_called_once_with(npu_device)
    npu_module.memory_allocated.assert_called_once_with(npu_device)
    assert edit.call_args.kwargs["memory_budget_bytes"] == 6144
    assert output.output[0].shape == (3, 32, 64)


def test_pipeline_overrides_preserve_edit_task_routing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    config = SenseNovaU1PipelineConfig()
    config.update_pipeline_config(
        {"supported_task_types": ["T2I"], "model_precision": "fp32"}
    )
    assert config.model_precision == "fp32"
    assert config.resolve_task_type(has_image=True).name == "TI2I"
    assert config.resolve_task_type(has_image=False).name == "T2I"


def test_edit_requests_are_not_dynamically_batched() -> None:
    config = SenseNovaU1PipelineConfig()
    sampling = SenseNovaU1SamplingParams(prompt="edit", image_path="reference.png")
    request = Req(sampling_params=sampling)
    assert not config.supports_dynamic_batching_for_request(request)


@pytest.mark.parametrize(
    "reference_size,reference_count,expected_size",
    [
        ((512, 384), 1, (608, 448)),
        ((1024, 768), 2, (1024, 768)),
        ((2560, 2048), 5, (2016, 1632)),
    ],
)
def test_reference_pixels_match_native_preprocessing(
    monkeypatch: pytest.MonkeyPatch,
    reference_size: tuple[int, int],
    reference_count: int,
    expected_size: tuple[int, int],
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    reference = Image.linear_gradient("L").resize(reference_size).convert("RGB")
    sampling = SenseNovaU1SamplingParams(
        prompt="edit",
        image_path=["reference.png"] * reference_count,
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.extra["explicit_fields"] = ["width", "height"]
    request.condition_image = [reference] * reference_count
    SenseNovaU1InputStage().preprocess_condition_image(request, None, *reference_size)
    # note (Wes): Sizes were checked against native SGLang baa9befa; native resize uses Pillow's default interpolation.
    expected = reference.resize(expected_size)
    for prepared in request.condition_image:
        assert prepared.size == expected.size
        assert prepared.tobytes() == expected.tobytes()
