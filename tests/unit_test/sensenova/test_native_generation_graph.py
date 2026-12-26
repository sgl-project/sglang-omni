# SPDX-License-Identifier: Apache-2.0
"""Compare SenseNova denoising through breakable CUDA graphs with eager denoising."""

from collections.abc import Iterator
from dataclasses import dataclass
from types import FunctionType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang")
pytest.importorskip("cache_dit")

import torch
from PIL import Image
from sglang.multimodal_gen.runtime.breakable_cuda_graph.runner import (
    BaseBreakableCudaGraphRunner,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.memory_occupation_controller import (
    _release_cuda_graphs,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    breakable_cuda_graph,
)

from sglang_omni.models.sensenova_u1.native import generation
from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.vendor.sensenova_u1.configuration_neo_chat import NEOMoELLMConfig
from sglang_omni.vendor.sensenova_u1.modeling_qwen3_moe import Qwen3MoeModel
from tests.unit_test.fixtures.sensenova import (
    mock_cpu_device_memory,
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
    torch_fused_op_backend,
)

DECODER_LAYERS = 2
STEPS = 3
GUIDANCE_BRANCHES = 2
REPLAYS_PER_REQUEST = STEPS * GUIDANCE_BRANCHES
SHORT_PROMPT = "a red apple"
LONG_PROMPT = "a red apple on a wooden table in natural window light"


@dataclass
class GraphCalls:
    capture: Mock
    replay: Mock


@pytest.fixture(autouse=True)
def stage_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )


@pytest.fixture
def graph_calls(monkeypatch: pytest.MonkeyPatch) -> Iterator[GraphCalls]:
    """Run the real capture context with CPU tensors and replay the decoder eagerly."""
    device_graph = Mock()
    monkeypatch.setattr(torch.cpu, "graph_pool_handle", lambda: (0, 1), raising=False)
    monkeypatch.setattr(torch.cpu, "Stream", Mock())
    monkeypatch.setattr(breakable_cuda_graph, "get_device_module", lambda: torch.cpu)
    monkeypatch.setattr(breakable_cuda_graph, "_device_graph_cls", lambda: device_graph)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    mock_cpu_device_memory(monkeypatch)
    with (
        patch.object(
            BaseBreakableCudaGraphRunner,
            "replay",
            autospec=True,
            side_effect=lambda runner, entry, inputs: runner.transformer(**inputs),
        ) as replay,
        torch_fused_op_backend(),
    ):
        yield GraphCalls(device_graph.return_value.capture_begin, replay)


def new_stage(
    *, enable_breakable_cuda_graph: bool = True, device: str = "cpu"
) -> SenseNovaU1GenerationStage:
    return SenseNovaU1GenerationStage(
        tiny_sensenova_model(DECODER_LAYERS).to(device, torch.bfloat16),
        tiny_sensenova_tokenizer(),
        enable_breakable_cuda_graph=enable_breakable_cuda_graph,
    )


def generate(
    stage: SenseNovaU1GenerationStage,
    prompts: list[str],
    *,
    size: int = 64,
    is_warmup: bool = False,
    is_edit: bool = False,
    think_mode: bool = False,
    enable_cache_dit: bool = False,
) -> torch.Tensor:
    sampling = SenseNovaU1SamplingParams(
        prompt=prompts[0],
        image_path="reference.png" if is_edit else None,
        width=size,
        height=size,
        num_inference_steps=STEPS,
        guidance_scale=4.0,
        seed=7,
        generator_device="cpu",
        think_mode=think_mode,
        enable_cache_dit=enable_cache_dit,
    )
    request = Req(sampling_params=sampling, is_warmup=is_warmup)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (32, 32), "red")] if is_edit else None
    if len(prompts) > 1:
        request.prompt = prompts
        request.extra["dynamic_batch_seeds"] = list(range(len(prompts)))
    else:
        pass
    images = torch.stack(stage.forward(request, None).output)
    if stage.cache_dit.active_key is not None:
        stage.cache_dit.unmount(stage.model.language_model.model)
    else:
        pass
    return images


@pytest.mark.parametrize(
    "prompts,options,expected_replays",
    [
        ([LONG_PROMPT], {}, REPLAYS_PER_REQUEST),
        ([SHORT_PROMPT], {"think_mode": True}, REPLAYS_PER_REQUEST),
        ([SHORT_PROMPT], {"size": 96}, 0),
        ([SHORT_PROMPT, LONG_PROMPT], {}, 0),
        ([SHORT_PROMPT], {"is_edit": True}, 0),
        ([SHORT_PROMPT], {"enable_cache_dit": True}, 0),
    ],
    ids=["prompt_length", "think_mode", "resolution", "batch", "edit", "cache_dit"],
)
def test_warmed_stage_matches_eager(
    graph_calls: GraphCalls,
    prompts: list[str],
    options: dict[str, bool | int],
    expected_replays: int,
) -> None:
    """Graphs from one short warmup prompt never change the image of a later request."""
    stage = new_stage()
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    graph_calls.replay.reset_mock()
    images = generate(stage, prompts, **options)
    assert graph_calls.replay.call_count == expected_replays
    eager_stage = new_stage(enable_breakable_cuda_graph=False)
    assert torch.equal(images, generate(eager_stage, prompts, **options))


@pytest.mark.parametrize(
    "owner,name,value",
    [
        ("stage", "enable_breakable_cuda_graph", False),
        ("stage", "tp_group", Mock()),
        ("generation", "is_layerwise_offloaded_module", lambda model: True),
        ("generation", "spans_multiple_devices", lambda decoder: True),
        ("platform", "is_cuda", lambda: False),
    ],
)
def test_unsupported_deployment_captures_nothing(
    graph_calls: GraphCalls,
    monkeypatch: pytest.MonkeyPatch,
    owner: str,
    name: str,
    value: bool | Mock | FunctionType,
) -> None:
    stage = new_stage()
    owners = {"stage": stage, "generation": generation, "platform": current_platform}
    monkeypatch.setattr(owners[owner], name, value)
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    graph_calls.capture.assert_not_called()


def test_moe_skips_capture(graph_calls: GraphCalls) -> None:
    stage = new_stage()
    config = NEOMoELLMConfig(
        **stage.model.language_model.model.config.to_dict(),
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        attn_implementation="eager",
    )
    stage.model.language_model.model = Qwen3MoeModel(config).eval().to(torch.bfloat16)
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    graph_calls.capture.assert_not_called()


def test_failed_request_removes_the_graph_view(graph_calls: GraphCalls) -> None:
    """A failed replay must release the prefix cache and detach the graph view."""
    stage = new_stage()
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    graph_calls.replay.side_effect = RuntimeError("replay failed")
    with pytest.raises(RuntimeError, match="replay failed"):
        generate(stage, [LONG_PROMPT])
    assert stage.model.language_model.model.generation_blocks is None
    assert stage.graph_blocks.captured_decoder.past_key_values is None


@pytest.mark.parametrize("sleep", [False, True], ids=["weights_changed", "sleep"])
def test_dropped_graphs_are_not_replayed(graph_calls: GraphCalls, sleep: bool) -> None:
    """Release graphs before moving or replacing the weights they reference."""
    stage = new_stage()
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    runner = stage.graph_blocks.graph_runner
    graph_calls.replay.reset_mock()
    if sleep:
        _release_cuda_graphs(stage.model)
    else:
        stage.drop_breakable_cuda_graphs("weights changed")
    assert not runner.entries
    generate(stage, [SHORT_PROMPT])
    graph_calls.replay.assert_not_called()


@pytest.mark.accelerator
def test_cuda_graph_replay_matches_eager() -> None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA graph capture")
    else:
        pass
    stage = new_stage(device="cuda")
    eager_stage = new_stage(enable_breakable_cuda_graph=False, device="cuda")
    generate(stage, [SHORT_PROMPT], is_warmup=True)
    (graph_entry,) = stage.graph_blocks.graph_runner.entries.values()
    assert graph_entry.num_segments == DECODER_LAYERS + 1
    with patch.object(
        BaseBreakableCudaGraphRunner,
        "replay",
        autospec=True,
        side_effect=BaseBreakableCudaGraphRunner.replay,
    ) as replay:
        for prompt in (LONG_PROMPT, SHORT_PROMPT):
            images = generate(stage, [prompt])
            assert torch.equal(images, generate(eager_stage, [prompt]))
        assert replay.call_count == 2 * REPLAYS_PER_REQUEST
