"""Exercise native model discovery and T2I request conversion."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
from argparse import Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang")

import torch
from accelerate import dispatch_model
from huggingface_hub.utils import filter_repo_objects
from PIL import Image
from safetensors.torch import save_file
from sglang.multimodal_gen.registry import get_model_info
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
    ResidencyState,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
    LayerwiseOffloadStrategy,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    configure_layerwise_offload_modules,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from sglang_omni.models.sensenova_u1 import config as sensenova_config
from sglang_omni.models.sensenova_u1.config import SenseNovaU1PipelineConfig
from sglang_omni.models.sensenova_u1.native import cache_dit as sensenova_cache_dit
from sglang_omni.models.sensenova_u1.native import generation, loader
from sglang_omni.models.sensenova_u1.native import options as loader_options
from sglang_omni.models.sensenova_u1.native import pipeline, pipeline_config
from sglang_omni.models.sensenova_u1.native import sampling as sampling_module
from sglang_omni.models.sensenova_u1.native.generation import SenseNovaU1GenerationStage
from sglang_omni.models.sensenova_u1.native.pipeline import SenseNovaU1Pipeline
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.vendor.sensenova_u1 import modeling_neo_chat
from sglang_omni.vendor.sensenova_u1.configuration_neo_chat import (
    NEOChatConfig,
    NEOMoELLMConfig,
)
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import Qwen3MLP
from tests.unit_test.fixtures.sensenova import (
    single_device_server_args,
    tiny_sensenova_model,
    tiny_sensenova_tokenizer,
)

ALLOCATOR_CONF_ENV_KEYS = (
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_NPU_ALLOC_CONF",
    "PYTORCH_ALLOC_CONF",
)
# note (Wes): Language backbone widths of the released SenseNova-U1.5-8B-MoT checkpoint.
RELEASED_LANGUAGE_WIDTHS: dict[str, int] = {
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "intermediate_size": 12288,
    "vocab_size": 151936,
}
StartupOptionValue = int | bool | dict[str, str]


def test_external_package_in_fresh_process(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps({"model_type": "neo_chat", "architectures": ["NEOChatModel"]})
    )
    script = textwrap.dedent(
        """
        import sys
        import importlib.abc
        from importlib.machinery import ModuleSpec
        from types import ModuleType

        class BlockBuiltin(importlib.abc.MetaPathFinder):
            def find_spec(
                self, fullname: str, path: list[str] | None,
                target: ModuleType | None = None,
            ) -> ModuleSpec | None:
                if fullname.startswith((
                    "sglang.multimodal_gen.runtime.models.sensenova_u1",
                    "sglang.multimodal_gen.runtime.pipelines.sensenova_u1",
                )):
                    raise ModuleNotFoundError(fullname, name=fullname)
                else:
                    return None

        sys.meta_path.insert(0, BlockBuiltin())
        from sglang.multimodal_gen.registry import get_model_info
        from transformers import AutoConfig

        model_info = get_model_info(sys.argv[1], backend="sglang")
        prefix = "sglang_omni.models.sensenova_u1.native."
        assert model_info.pipeline_cls.__module__.startswith(prefix)
        assert model_info.pipeline_config_cls.__module__.startswith(prefix)
        assert model_info.sampling_param_cls.__module__.startswith(prefix)
        config = AutoConfig.for_model("neo_chat")
        assert type(config).__module__.startswith("sglang_omni.vendor.sensenova_u1.")
    """
    )
    config = SenseNovaU1PipelineConfig(model_path=str(checkpoint))
    environment = os.environ | config.resolved_stage_env_defaults("generation")
    result = subprocess.run(
        [sys.executable, "-c", script, str(checkpoint)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_native_generation_preserves_request_and_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling_params = SenseNovaU1SamplingParams(
        prompt="a red apple",
        negative_prompt="watermark",
        width=64,
        height=64,
        num_inference_steps=2,
        think_mode=True,
        seed=42,
        cfg_norm="channel",
        timestep_shift=2.0,
        enable_timestep_shift=False,
        cfg_interval=(0.25, 0.75),
        t_eps=0.05,
    )
    pixels = torch.tensor([[[[-1.0, 0.0, 1.0]]]])
    model = Mock(device=torch.device("xpu:0"))
    model.t2i_generate.return_value = (pixels, "reasoning")
    tokenizer = Mock()
    stage = SenseNovaU1GenerationStage(model, tokenizer)
    request = Req(sampling_params=sampling_params)
    sampling_params.apply_request_extra(request)
    output = stage.forward(request, None)
    generation_arguments = model.t2i_generate.call_args.kwargs
    assert generation_arguments["negative_prompt"] == "watermark"
    assert generation_arguments["seed"] == 42
    assert generation_arguments["image_size"] == (64, 64)
    assert generation_arguments["think_mode"] is True
    assert generation_arguments["num_steps"] == 2
    assert generation_arguments["cfg_norm"] == "channel"
    assert generation_arguments["timestep_shift"] == 2.0
    assert generation_arguments["enable_timestep_shift"] is False
    assert generation_arguments["cfg_interval"] == (0.25, 0.75)
    assert generation_arguments["t_eps"] == 0.05
    torch.testing.assert_close(output.output[0], torch.tensor([[[0.0, 0.5, 1.0]]]))
    assert output.usage == {"think_text": "reasoning"}


def test_think_mode_attention_keeps_the_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Think Mode image attention covers the reasoning appended to the prompt cache."""
    prompt_length, cache_length = 5, 12

    class Cache:
        layers = [
            SimpleNamespace(
                keys=torch.zeros(1, 1, cache_length, 2),
                values=torch.zeros(1, 1, cache_length, 2),
            )
        ]

        def get_seq_length(self) -> int:
            return cache_length

    class Model:
        concat_time_token_num = 0
        downsample_ratio = 0.5
        patch_size = 16
        config = SimpleNamespace()
        _build_t2i_image_indexes = (  # noqa: leading-underscore -- the model method t2i_generate calls.
            modeling_neo_chat.NEOChatModel._build_t2i_image_indexes
        )

        def _build_t2i_query(self, *args: object, **kwargs: object) -> str:
            return "query"

        def _build_t2i_text_inputs(self, *args: object) -> tuple:
            return (
                torch.zeros(1, prompt_length, dtype=torch.long),
                torch.zeros(1, 3, prompt_length, dtype=torch.long),
                None,
                None,
                torch.tensor([prompt_length]),
            )

        def _think_prefix_forward(self, **kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(past_key_values=Cache(), logits=torch.zeros(1, 1, 2))

        def _generate_think(self, tokenizer, outputs, cache, t_index, image_start):
            return cache, t_index + cache_length - prompt_length, "reasoning"

    class Prepared(Exception):
        pass

    def prepare(cache, current_len, batch_size, prefix_lengths) -> None:
        raise Prepared(prefix_lengths.tolist())

    monkeypatch.setattr(modeling_neo_chat, "prepare_flash_kv_cache", prepare)
    with pytest.raises(Prepared) as prepared:
        modeling_neo_chat.NEOChatModel.t2i_generate(
            Model(), None, "a cat", image_size=(32, 32), think_mode=True
        )
    assert prepared.value.args == ([cache_length],)


def test_npu_startup_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(current_platform, "is_npu", lambda: True)
    monkeypatch.setattr(
        sensenova_config,
        "current_platform",
        SimpleNamespace(is_npu=lambda: True),
    )
    native_config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    native_config.validate_server_args(single_device_server_args())
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ALLOCATOR_CONF_ENV_KEYS
    }
    monkeypatch.setattr(os, "environ", environment)
    omni_config = SenseNovaU1PipelineConfig(model_path="/models/sensenova")
    stage_env = omni_config.resolved_stage_env_defaults("generation")
    assert (
        stage_env["SGLANG_EXTERNAL_MODEL_PACKAGE"]
        == "sglang_omni.models.sensenova_u1.native"
    )
    assert stage_env["PYTORCH_NPU_ALLOC_CONF"] == "expandable_segments:True"

    overridden_config = SenseNovaU1PipelineConfig(
        model_path="/models/sensenova",
        env_defaults={"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"},
    )
    assert (
        overridden_config.resolved_stage_env_defaults("generation")[
            "PYTORCH_NPU_ALLOC_CONF"
        ]
        == "expandable_segments:False"
    )

    stage_overridden_config = SenseNovaU1PipelineConfig(model_path="/models/sensenova")
    stage_overridden_config.stage_named("generation").env[
        "PYTORCH_ALLOC_CONF"
    ] = "expandable_segments:False"
    stage_overridden_env = stage_overridden_config.resolved_stage_env_defaults(
        "generation"
    )
    assert "PYTORCH_NPU_ALLOC_CONF" not in stage_overridden_env
    assert stage_overridden_env["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"

    monkeypatch.setattr(
        os,
        "environ",
        environment | {"PYTORCH_ALLOC_CONF": "expandable_segments:False"},
    )
    assert "PYTORCH_NPU_ALLOC_CONF" not in omni_config.resolved_stage_env_defaults(
        "generation"
    )

    monkeypatch.setattr(
        os,
        "environ",
        environment | {"PYTORCH_NPU_ALLOC_CONF": "expandable_segments:False"},
    )
    assert "PYTORCH_NPU_ALLOC_CONF" not in omni_config.resolved_stage_env_defaults(
        "generation"
    )


@pytest.fixture(scope="module")
def released_checkpoint_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    checkpoint = tmp_path_factory.mktemp("sensenova_released_config")
    NEOChatConfig(
        llm_config={"architectures": ["Qwen3ForCausalLM"]} | RELEASED_LANGUAGE_WIDTHS
    ).save_pretrained(checkpoint)
    return checkpoint


def startup_server_args(
    checkpoint: Path,
    num_gpus: int,
    overrides: dict[str, StartupOptionValue],
) -> SimpleNamespace:
    options: dict[str, StartupOptionValue] = {
        "tp_size": num_gpus,
        "dp_size": 1,
        "sp_degree": 1,
        "batching_max_size": 1,
        "use_fsdp_inference": False,
    } | overrides
    return SimpleNamespace(
        num_gpus=num_gpus,
        model_path=str(checkpoint),
        trust_remote_code=False,
        revision=None,
        enable_torch_compile=False,
        lora_path=None,
        is_arg_explicitly_set=lambda option: option in overrides,
        **options,
    )


@pytest.mark.parametrize(
    ("device_type", "num_gpus", "overrides", "error"),
    [
        ("cuda", 1, {"batching_max_size": 2}, None),
        ("cuda", 2, {"batching_max_size": 2}, "batching_max_size=1"),
        ("cuda", 2, {"use_fsdp_inference": False}, None),
        (
            "cuda",
            2,
            {"component_residency": {"model": "layerwise-offload"}},
            "CUDA or Ascend NPU with tp_size=1",
        ),
        ("npu", 2, {}, None),
        (
            "npu",
            2,
            {"component_residency": {"model": "layerwise-offload"}},
            "CUDA or Ascend NPU with tp_size=1",
        ),
        ("cuda", 4, {}, None),
        ("cuda", 8, {}, None),
        ("cuda", 4, {"tp_size": 2}, "num_gpus=tp_size"),
        ("cuda", 4, {"dp_size": 2}, "dp_size=1"),
        ("cuda", 4, {"sp_degree": 2}, "sp_degree=1"),
        ("cuda", 1, {"use_fsdp_inference": True}, "--use-fsdp-inference"),
        ("cuda", 3, {}, r"tp_size=3 .* supports tp_size in \[1, 2, 4, 8\]"),
        ("xpu", 1, {}, None),
        ("xpu", 2, {}, "Intel XPU requires tp_size=1"),
    ],
)
def test_native_parallel_startup_options(
    released_checkpoint_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    device_type: Literal["cuda", "npu", "xpu"],
    num_gpus: int,
    overrides: dict[str, StartupOptionValue],
    error: str | None,
) -> None:
    """Startup validation enforces SenseNova TP topology, batching, offload and platform rules."""
    monkeypatch.setattr(current_platform, "is_xpu", lambda: device_type == "xpu")
    monkeypatch.setattr(current_platform, "is_cuda", lambda: device_type == "cuda")
    monkeypatch.setattr(current_platform, "is_npu", lambda: device_type == "npu")
    config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    server_args = startup_server_args(released_checkpoint_dir, num_gpus, overrides)
    if error is None:
        config.validate_server_args(server_args)
    else:
        with pytest.raises(ValueError, match=error):
            config.validate_server_args(server_args)


@pytest.mark.parametrize(
    ("tp_size", "intermediate_size", "vocab_size", "supported_sizes"),
    [
        pytest.param(2, 12289, 151936, r"\[1\]", id="odd-mlp-width"),
        pytest.param(3, 96, 96, r"\[1, 2\]", id="padded-embedding-rows"),
        pytest.param(4, 12288, 98, r"\[1, 2\]", id="unpadded-lm-head-rows"),
    ],
)
def test_tensor_parallel_startup_checks_mlp_and_vocabulary_splits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    intermediate_size: int,
    vocab_size: int,
    supported_sizes: str,
) -> None:
    """Startup rejects TP degrees that fail to divide MLP, padded embedding or unpadded LM head rows."""
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    NEOChatConfig(
        llm_config={
            "architectures": ["Qwen3ForCausalLM"],
            "num_attention_heads": 8 * tp_size,
            "num_key_value_heads": 2 * tp_size,
            "intermediate_size": intermediate_size,
            "vocab_size": vocab_size,
        }
    ).save_pretrained(tmp_path)
    config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    server_args = startup_server_args(tmp_path, tp_size, {})
    with pytest.raises(
        ValueError, match=rf"tp_size={tp_size} .* supports tp_size in {supported_sizes}"
    ):
        config.validate_server_args(server_args)


def test_tensor_parallel_startup_rejects_moe_backbone() -> None:
    with pytest.raises(ValueError, match="dense language backbone"):
        pipeline_config.check_tensor_parallel_size(NEOMoELLMConfig(num_experts=8), 2)


def test_tensor_parallel_startup_rejects_tied_embeddings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tied checkpoints can omit the LM head weight required by the TP loader."""
    monkeypatch.setattr(current_platform, "is_xpu", lambda: False)
    NEOChatConfig(
        llm_config={"architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": True}
        | RELEASED_LANGUAGE_WIDTHS
    ).save_pretrained(tmp_path)
    server_args = startup_server_args(tmp_path, 2, {})
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        pipeline_config.SenseNovaU1PipelineConfig().validate_server_args(server_args)


@pytest.mark.parametrize("explicit_offload", [False, True])
def test_offload_default_is_reset_but_explicit_request_is_rejected(
    explicit_offload: bool,
) -> None:
    config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    server_args = single_device_server_args()
    server_args.dit_cpu_offload = True
    server_args.is_arg_explicitly_set = (
        lambda option: explicit_offload and option == "dit_cpu_offload"
    )
    if explicit_offload:
        with pytest.raises(ValueError, match="DiT CPU offload"):
            config.validate_server_args(server_args)
        assert server_args.dit_cpu_offload is True
    else:
        config.validate_server_args(server_args)
        assert server_args.dit_cpu_offload is False


@pytest.mark.parametrize(
    (
        "device_type",
        "residency_mode",
        "expected_device_type",
        "expected_component_uses",
    ),
    [
        ("cuda", "resident", "meta", []),
        ("cuda", "layerwise-offload", "cpu", [ComponentUse("generation", "model")]),
        ("npu", "layerwise-offload", "cpu", [ComponentUse("generation", "model")]),
    ],
)
def test_decoder_residency_controls_model_loading_and_stage_use(
    device_type: Literal["cuda", "npu"],
    residency_mode: Literal["resident", "layerwise-offload"],
    expected_device_type: str,
    expected_component_uses: list[ComponentUse],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Offloaded decoder weights load on the host before stage setup."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: device_type == "cuda")
    monkeypatch.setattr(current_platform, "is_npu", lambda: device_type == "npu")
    tiny_sensenova_model(num_hidden_layers=2).save_pretrained(tmp_path)
    tiny_sensenova_tokenizer().save_pretrained(tmp_path)
    server_args = ServerArgs(
        model_path=str(tmp_path),
        pipeline_config=pipeline_config.SenseNovaU1PipelineConfig(
            model_precision="fp32"
        ),
        component_residency=[f"model={residency_mode}"],
    )
    # note (wes): a CPU host resolves every component to resident, so stand in for an accelerator
    monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(loader, "get_local_torch_device", lambda: torch.device("meta"))
    monkeypatch.setattr(current_platform, "set_device", lambda device: None)
    monkeypatch.setattr(stage_base, "get_global_server_args", lambda: server_args)
    stage = SenseNovaU1GenerationStage(
        **loader.load_model_and_tokenizer(str(tmp_path), server_args)
    )
    assert {parameter.device.type for parameter in stage.model.parameters()} == {
        expected_device_type
    }
    assert stage.component_uses(server_args, "generation") == expected_component_uses
    (layer_path,) = stage.model.layer_names
    assert (
        stage.model.get_submodule(layer_path) is stage.model.language_model.model.layers
    )


@pytest.mark.parametrize(
    ("component_name", "residency_mode", "device_type"),
    [
        ("tokenizer", "layerwise-offload", "cuda"),
        ("model", "component-offload", "cuda"),
        ("tokenizer", "layerwise-offload", "npu"),
        ("model", "layerwise-offload", "xpu"),
    ],
)
def test_unsupported_residency_rejected(
    component_name: str,
    residency_mode: str,
    device_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: device_type == "cuda")
    monkeypatch.setattr(current_platform, "is_npu", lambda: device_type == "npu")
    server_args = single_device_server_args()
    server_args.component_residency = {component_name: residency_mode}
    server_args.is_arg_explicitly_set = lambda option: option == "component_residency"
    with pytest.raises(
        ValueError, match=f"component residency {component_name}={residency_mode}"
    ):
        pipeline_config.SenseNovaU1PipelineConfig().validate_server_args(server_args)


def build_layerwise_offload_model(tmp_path: Path) -> tuple[NEOChatModel, ServerArgs]:
    if current_platform.is_cuda():
        dtype = torch.float16
    elif current_platform.is_npu():
        dtype = torch.bfloat16
    else:
        pytest.skip("SenseNova layerwise offload requires CUDA or Ascend NPU")
    # note (Wes): The 8B head dimension satisfies Ascend fused attention's 16-element alignment.
    model = tiny_sensenova_model(num_hidden_layers=3, head_dim=128).to(dtype=dtype)
    model.save_pretrained(tmp_path)
    server_args = ServerArgs(
        model_path=str(tmp_path),
        pipeline_config=pipeline_config.SenseNovaU1PipelineConfig(),
        component_residency=["model=layerwise-offload"],
    )
    return model, server_args


@contextmanager
def layerwise_offload(model: NEOChatModel, server_args: ServerArgs) -> Iterator[None]:
    model.cpu()
    assert configure_layerwise_offload_modules({"model": model}, server_args) == [
        "model"
    ]
    component_use = ComponentUse("generation", "model")
    residency_state = ResidencyState()
    offload_strategy = LayerwiseOffloadStrategy()
    offload_strategy.prepare_for_use(model, component_use, residency_state)
    try:
        yield
    finally:
        offload_strategy.finish_use(model, component_use, residency_state)


@contextmanager
def check_npu_weight_packing(model: NEOChatModel) -> Iterator[None]:
    if not current_platform.is_npu() or not hasattr(torch.ops.npu, "npu_swiglu"):
        yield
    else:
        layers = model.language_model.model.layers
        with patch.object(
            Qwen3MLP,
            "_pack_npu_gate_up_weights",  # noqa: leading-underscore  # vendor
            autospec=True,
            side_effect=Qwen3MLP._pack_npu_gate_up_weights,  # noqa: leading-underscore  # vendor
        ) as pack_weights:
            yield
        pack_weights.assert_any_call(layers[0].mlp)
        pack_weights.assert_any_call(layers[0].mlp_mot_gen)
        assert all(
            mlp._npu_gate_up_weight is None  # noqa: leading-underscore  # vendor
            for layer in layers
            for mlp in (layer.mlp, layer.mlp_mot_gen)
        )


@pytest.mark.accelerator
def test_layerwise_offload_preserves_generation(tmp_path: Path) -> None:
    model, server_args = build_layerwise_offload_model(tmp_path)
    tokenizer = tiny_sensenova_tokenizer()
    generation_options = dict(image_size=(64, 64), num_steps=2, cfg_scale=4, seed=42)
    resident_image = model.to(current_platform.device_type).t2i_generate(
        tokenizer, "a red apple", **generation_options
    )
    with layerwise_offload(model, server_args), check_npu_weight_packing(model):
        offloaded_image = model.t2i_generate(
            tokenizer, "a red apple", **generation_options
        )
    torch.testing.assert_close(offloaded_image, resident_image, rtol=0, atol=0)


@pytest.mark.accelerator
def test_layerwise_offload_preserves_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Editing reserves memory for layers the offload manager streams in later.

    The reservation parses layer indices from the manager's weight names, so a
    name format the parser misreads would fail every offloaded edit request.
    """
    model, server_args = build_layerwise_offload_model(tmp_path)
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    estimate_additional_layer_weight_bytes = Mock(
        wraps=generation.estimate_additional_layer_weight_bytes
    )
    monkeypatch.setattr(
        generation,
        "estimate_additional_layer_weight_bytes",
        estimate_additional_layer_weight_bytes,
    )
    tokenizer = tiny_sensenova_tokenizer()

    def edit_image() -> torch.Tensor:
        sampling = SenseNovaU1SamplingParams(
            prompt="make it blue",
            image_path="reference.png",
            width=64,
            height=64,
            num_inference_steps=2,
            seed=42,
            enable_cache_dit=False,
        )
        request = Req(sampling_params=sampling)
        sampling.apply_request_extra(request)
        request.condition_image = [Image.new("RGB", (32, 32), "red")]
        output = SenseNovaU1GenerationStage(model, tokenizer).forward(
            request, server_args
        )
        return output.output[0]

    model.to(current_platform.device_type)
    resident_image = edit_image()
    estimate_additional_layer_weight_bytes.assert_not_called()
    with layerwise_offload(model, server_args), check_npu_weight_packing(model):
        offloaded_image = edit_image()
    estimate_additional_layer_weight_bytes.assert_called_once()
    torch.testing.assert_close(offloaded_image, resident_image, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("device_type", "configured", "expected"),
    [
        ("cuda", {}, ["expandable_segments:True"]),
        ("cuda", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}, []),
        ("cuda", {"PYTORCH_ALLOC_CONF": "expandable_segments:False"}, []),
        ("xpu", {}, []),
        ("npu", {}, []),
    ],
)
def test_worker_enables_expandable_segments_unless_configured(
    monkeypatch: pytest.MonkeyPatch,
    device_type: str,
    configured: dict[str, str],
    expected: list[str],
) -> None:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in ALLOCATOR_CONF_ENV_KEYS
    } | configured
    monkeypatch.setattr(os, "environ", environment)
    monkeypatch.setattr(pipeline, "is_xpu", lambda: device_type == "xpu")
    monkeypatch.setattr(current_platform, "is_npu", lambda: device_type == "npu")
    set_allocator_settings = Mock()
    monkeypatch.setattr(
        torch._C,  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        "_accelerator_setAllocatorSettings",
        set_allocator_settings,
    )
    launcher_environment = dict(environment)
    config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    config.validate_server_args(single_device_server_args())
    assert environment == launcher_environment
    modules = {"model": Mock(), "tokenizer": Mock()}
    assert SenseNovaU1Pipeline.load_modules(Mock(), Mock(), modules) is modules
    assert [call.args[0] for call in set_allocator_settings.call_args_list] == expected


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"width": 65, "height": 64}, "divisible"),
        ({"timestep_shift": 0.0}, "timestep_shift"),
        ({"timestep_shift": float("inf")}, "timestep_shift"),
        ({"t_eps": float("nan")}, "t_eps"),
    ],
)
def test_invalid_sampling_values_are_rejected(
    overrides: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        SenseNovaU1SamplingParams(**overrides)


def test_negative_prompt_cli_override() -> None:
    cli_args = SenseNovaU1SamplingParams.get_cli_args(
        Namespace(negative_prompt="watermark")
    )
    assert SenseNovaU1SamplingParams(**cli_args).negative_prompt == "watermark"


@pytest.mark.parametrize(
    "negative_prompt", [123, ["blur"], "<image>", "<img>", "</img>", "<IMG_CONTEXT>"]
)
def test_invalid_negative_prompt_is_rejected(
    negative_prompt: str | int | list[str],
) -> None:
    with pytest.raises(ValueError, match="negative_prompt"):
        SenseNovaU1SamplingParams(negative_prompt=negative_prompt)


@pytest.mark.parametrize("think_mode", [False, True])
def test_dynamic_batching_excludes_think_requests(think_mode: bool) -> None:
    config = get_model_info(
        "sensenova/SenseNova-U1.5-8B-MoT", backend="sglang"
    ).pipeline_config_cls()
    sampling_params = SenseNovaU1SamplingParams(
        width=64, height=64, think_mode=think_mode
    )
    request = Req(sampling_params=sampling_params)
    sampling_params.apply_request_extra(request)
    assert config.supports_dynamic_batching_for_request(request) is (not think_mode)


def test_warmup_generation_uses_native_extra_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing model extras use native defaults rather than sampling_params overrides."""
    monkeypatch.setattr(
        stage_base,
        "get_global_server_args",
        lambda: SimpleNamespace(comfyui_mode=False),
    )
    sampling_params = SenseNovaU1SamplingParams(
        prompt="a red apple",
        width=64,
        height=64,
        num_inference_steps=2,
        seed=42,
        cfg_norm="channel",
        timestep_shift=2.0,
        enable_timestep_shift=False,
        cfg_interval=(0.25, 0.75),
        t_eps=0.05,
        think_mode=True,
    )
    request = Req(sampling_params=sampling_params)
    request.set_as_warmup(warmup_steps=1)
    pixels = torch.tensor([[[[-1.0, 0.0, 1.0]]]])
    model = Mock()
    model.t2i_generate.return_value = pixels
    stage = SenseNovaU1GenerationStage(model, Mock())
    output = stage.forward(request, None)
    generation_arguments = model.t2i_generate.call_args.kwargs
    assert generation_arguments["cfg_norm"] == "none"
    assert generation_arguments["num_steps"] == 1
    assert generation_arguments["timestep_shift"] == 3.0
    assert generation_arguments["enable_timestep_shift"] is True
    assert generation_arguments["cfg_interval"] == (0.0, 1.0)
    assert generation_arguments["t_eps"] == 0.02
    assert generation_arguments["think_mode"] is False
    assert output.usage is None


def test_tp_loader_downloads_weights_when_only_config_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached config without model weights must still download the checkpoint shards."""
    cached_snapshot = tmp_path / "cached"
    cached_snapshot.mkdir()
    (cached_snapshot / "config.json").write_text("{}")
    full_snapshot = tmp_path / "downloaded"
    full_snapshot.mkdir()
    shard = full_snapshot / "model-00001-of-00001.safetensors"
    save_file({"weight": torch.ones(1)}, str(shard))
    (full_snapshot / "extra.safetensors").touch()
    (full_snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": shard.name}})
    )
    filtered_snapshot = tmp_path / "filtered"

    def fake_snapshot_download(
        repo_id: str,
        *,
        ignore_patterns: str | list[str] | None = None,
        allow_patterns: str | list[str] | None = None,
        local_dir: str | Path | None = None,
        local_files_only: bool = False,
        max_workers: int = 8,
        revision: str | None = None,
    ) -> str:
        if local_files_only:
            return str(cached_snapshot)
        else:
            filtered_snapshot.mkdir(exist_ok=True)
            for filename in filter_repo_objects(
                (source.name for source in full_snapshot.iterdir()),
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            ):
                shutil.copy2(full_snapshot / filename, filtered_snapshot / filename)
            return str(filtered_snapshot)

    monkeypatch.setattr(hf_diffusers_utils, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(loader.AutoConfig, "from_pretrained", Mock())
    monkeypatch.setattr(loader.AutoTokenizer, "from_pretrained", Mock())
    monkeypatch.setattr(loader, "get_local_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(current_platform, "set_device", Mock())
    load_weights = Mock()
    monkeypatch.setattr(loader, "maybe_load_fsdp_model", load_weights)
    server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(model_precision="fp32"),
        trust_remote_code=False,
        revision=None,
        tp_size=2,
        residency_mode=lambda component: "resident",
    )
    loader.load_model_and_tokenizer("sensenova/SenseNova-U1.5-8B-MoT", server_args)
    assert load_weights.call_args.kwargs["weight_dir_list"] == [
        str(filtered_snapshot / shard.name)
    ]


@pytest.mark.parametrize(
    ("free_gib_by_device", "has_index", "expected_device_indexes"),
    [
        ((96, 96, 96, 96, 96), True, None),
        ((24, 24, 24, 24, 24), True, (1, 2)),
        ((12, 12, 12, 12, 12), True, (1, 2, 3, 4)),
        ((24, 24, 24, 24, 24), False, None),
        ((0, 40, 1, 24, 24), True, None),
        ((0, 1, 24, 24, 24), True, (2, 3)),
        ((0, 24, 1, 24, 24), True, (1, 3)),
        ((0, 36, 1, 1, 1), True, None),
    ],
)
def test_backbone_spans_only_as_many_devices_as_the_weights_need(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    free_gib_by_device: tuple[int, ...],
    has_index: bool,
    expected_device_indexes: tuple[int, ...] | None,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    if has_index:
        (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
            json.dumps({"metadata": {"total_size": 33 * 2**30}, "weight_map": {}})
        )
    else:
        pass
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: len(free_gib_by_device),
            mem_get_info=lambda device_index: (
                free_gib_by_device[device_index] * 2**30,
                0,
            ),
        ),
    )

    device_map = loader.build_spanning_device_map(
        str(checkpoint),
        SimpleNamespace(num_hidden_layers=42, vocab_size=151936, hidden_size=4096),
        torch.bfloat16,
        torch.bfloat16,
        torch.device("xpu", 1),
        None,
    )

    if expected_device_indexes is None:
        assert device_map is None
    else:
        assert {device.index for device in device_map.values()} == set(
            expected_device_indexes
        )
        last_device = torch.device("xpu", expected_device_indexes[-1])
        assert device_map["fm_modules"] == last_device
        assert device_map["language_model.model.norm"] == last_device
        assert device_map["language_model.model.embed_tokens"] == torch.device(
            "xpu", expected_device_indexes[0]
        )
        placed_layers = [
            device_map[f"language_model.model.layers.{layer_index}"].index
            for layer_index in range(42)
        ]
        assert placed_layers == sorted(placed_layers)
        assert set(placed_layers) == set(expected_device_indexes)


def test_spanning_refuses_when_no_device_set_holds_the_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 33 * 2**30}, "weight_map": {}})
    )
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 1,
            mem_get_info=lambda device_index: (24 * 2**30, 0),
        ),
    )

    with pytest.raises(RuntimeError, match="hold only"):
        loader.build_spanning_device_map(
            str(checkpoint),
            SimpleNamespace(num_hidden_layers=42, vocab_size=151936, hidden_size=4096),
            torch.bfloat16,
            torch.bfloat16,
            torch.device("xpu", 0),
            None,
        )


def test_spanning_is_refused_for_the_moe_backbone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 33 * 2**30}, "weight_map": {}})
    )
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 4,
            mem_get_info=lambda device_index: (24 * 2**30, 0),
        ),
    )
    moe_config = NEOMoELLMConfig(
        num_hidden_layers=42, vocab_size=151936, hidden_size=4096, num_experts=128
    )

    with pytest.raises(RuntimeError, match="mixes dense and sparse"):
        loader.build_spanning_device_map(
            str(checkpoint),
            moe_config,
            torch.bfloat16,
            torch.bfloat16,
            torch.device("xpu", 0),
            None,
        )


@pytest.mark.parametrize("narrowed", [None, "false", "true"])
def test_spanning_needs_the_stage_to_own_its_visible_devices(
    narrowed: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 33 * 2**30}, "weight_map": {}})
    )
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 4,
            mem_get_info=lambda device_index: (24 * 2**30, 0),
        ),
    )
    monkeypatch.setenv(
        loader.PLATFORM_SPEC_ENV, "sglang_omni.platforms.xpu.XpuPlatform"
    )
    if narrowed is None:
        monkeypatch.delenv(loader.NATIVE_GPUS_NARROWED_ENV, raising=False)
    else:
        monkeypatch.setenv(loader.NATIVE_GPUS_NARROWED_ENV, narrowed)

    def build() -> dict[str, torch.device] | None:
        return loader.build_spanning_device_map(
            str(checkpoint),
            SimpleNamespace(num_hidden_layers=42, vocab_size=151936, hidden_size=4096),
            torch.bfloat16,
            torch.bfloat16,
            torch.device("xpu", 0),
            None,
        )

    if narrowed == "true":
        assert {device.index for device in build().values()} == {0, 1}
    else:
        with pytest.raises(RuntimeError, match="only outside an Omni stage"):
            build()


def build_small_dense_model() -> tuple[NEOChatModel, PreTrainedTokenizerFast]:
    torch.manual_seed(0)
    config = NEOChatConfig(
        vision_config={
            "hidden_size": 32,
            "llm_hidden_size": 32,
            "patch_size": 16,
            "max_position_embeddings_vision": 64,
        },
        llm_config={
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 2048,
            "max_position_embeddings_hw": 64,
        },
        template="neo1_0",
        use_pixel_head=False,
        fm_head_layers=2,
        concat_time_token_num=0,
        noise_scale=1.0,
        noise_scale_mode="constant",
        noise_scale_base_image_seq_len=1,
        add_noise_scale_embedding=True,
        noise_scale_max_value=10.0,
    )
    vocabulary = {"[PAD]": 0, "[UNK]": 1, "<img>": 2, "</img>": 3, "<IMG_CONTEXT>": 4}
    tokenizer_backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        additional_special_tokens=["<img>", "</img>", "<IMG_CONTEXT>"],
    )
    return NEOChatModel(config).eval(), tokenizer


@pytest.mark.accelerator
@pytest.mark.multi_gpu
def test_dispatched_denoising_spans_two_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    device_type = current_platform.device_type
    device_module = torch.get_device_module(device_type)
    if device_module.device_count() < 2:
        pytest.skip(f"needs two {device_type} devices")
    else:
        pass

    model, tokenizer = build_small_dense_model()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 4 * 2**30}, "weight_map": {}})
    )
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 2,
            mem_get_info=lambda device_index: (5 * 2**29, 0),
        ),
    )
    device_map = loader.build_spanning_device_map(
        str(checkpoint),
        model.config.llm_config,
        torch.bfloat16,
        torch.bfloat16,
        torch.device(device_type, 0),
        None,
    )
    assert {device.index for device in device_map.values()} == {0, 1}

    model = dispatch_model(
        model,
        device_map={
            name: torch.device(device_type, device.index)
            for name, device in device_map.items()
        },
    )
    head_device = next(model.fm_modules["fm_head"].parameters()).device
    assert head_device == model.language_model.model.norm.weight.device

    cache_devices: list[torch.device] = []
    original_prepare = modeling_neo_chat.prepare_flash_kv_cache

    def recording_prepare(
        past_key_values, current_len, batch_size, prefix_lengths=None
    ):
        cache_devices.extend(
            layer_cache.keys.device for layer_cache in past_key_values.layers
        )
        return original_prepare(
            past_key_values, current_len, batch_size, prefix_lengths
        )

    monkeypatch.setattr(modeling_neo_chat, "prepare_flash_kv_cache", recording_prepare)

    decoder = model.language_model.model
    assert sensenova_cache_dit.spans_multiple_devices(decoder)
    assert (
        sensenova_cache_dit.resolve_cache_dit_switch(
            None, branch_count=2, cfg_interval=(0.0, 1.0), decoder=decoder
        )
        is False
    )
    with pytest.raises(ValueError, match="spanned across devices"):
        sensenova_cache_dit.resolve_cache_dit_switch(
            True, branch_count=2, cfg_interval=(0.0, 1.0), decoder=decoder
        )

    assert next(decoder.layers[-1].parameters()).device == torch.device(device_type, 1)

    images = model.t2i_generate(
        tokenizer,
        "a red apple",
        image_size=(32, 32),
        cfg_scale=4.0,
        num_steps=2,
        seed=0,
    )
    device_module.synchronize()

    assert cache_devices[:2] == [
        device_map["language_model.model.layers.0"],
        device_map["language_model.model.layers.1"],
    ]
    assert images.shape == (1, 3, 32, 32)
    assert images.device == head_device
    assert torch.isfinite(images).all().item()


def test_checkpoint_dtype_falls_back_to_the_shard_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save_file(
        {
            "language_model.model.layers.0.mlp.gate_proj.weight": torch.zeros(
                4, 4, dtype=torch.bfloat16
            )
        },
        checkpoint / "model-00001-of-00001.safetensors",
    )
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps(
            {
                "metadata": {"total_size": 33 * 2**30},
                "weight_map": {
                    "language_model.model.layers.0.mlp.gate_proj.weight": (
                        "model-00001-of-00001.safetensors"
                    )
                },
            }
        )
    )
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 4,
            mem_get_info=lambda device_index: (24 * 2**30, 0),
        ),
    )

    device_map = loader.build_spanning_device_map(
        str(checkpoint),
        SimpleNamespace(num_hidden_layers=42, vocab_size=151936, hidden_size=4096),
        None,
        torch.float32,
        torch.device("xpu", 0),
        None,
    )

    assert {device.index for device in device_map.values()} == {0, 1, 2, 3}


@pytest.mark.parametrize(
    ("request_switch", "expected_enabled", "expected_enabled_by_request"),
    [(None, True, False), (True, True, True), (False, False, False)],
)
def test_server_switch_records_whether_the_request_asked_for_cache_dit(
    monkeypatch: pytest.MonkeyPatch,
    request_switch: bool | None,
    expected_enabled: bool,
    expected_enabled_by_request: bool,
) -> None:
    monkeypatch.setenv("SGLANG_CACHE_DIT_ENABLED", "true")
    sampling = SenseNovaU1SamplingParams(
        prompt="a red apple",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=4.0,
        enable_cache_dit=request_switch,
    )
    monkeypatch.setattr(
        sampling_module,
        "checkpoint_decoder_layer_count",
        lambda model_path, revision: 2,
    )

    sampling.resolve_cache_dit("checkpoint", None)

    assert sampling.enable_cache_dit is expected_enabled
    assert sampling.cache_dit_enabled_by_request is expected_enabled_by_request
    extra = sampling.build_request_extra()[
        loader_options.SENSENOVA_U1_REQUEST_EXTRA_KEY
    ]
    assert extra["cache_dit_enabled_by_request"] is expected_enabled_by_request


@pytest.mark.parametrize(
    ("request_switch", "is_rejected"),
    [(None, False), (True, True), (False, False)],
)
def test_spanned_model_rejects_only_an_explicit_cache_dit_request(
    monkeypatch: pytest.MonkeyPatch, request_switch: bool | None, is_rejected: bool
) -> None:
    monkeypatch.setenv("SGLANG_CACHE_DIT_ENABLED", "true")
    monkeypatch.setattr(
        sampling_module,
        "checkpoint_decoder_layer_count",
        lambda model_path, revision: 2,
    )
    sampling = SenseNovaU1SamplingParams(
        prompt="a red apple",
        width=64,
        height=64,
        num_inference_steps=2,
        guidance_scale=4.0,
        enable_cache_dit=request_switch,
    )
    sampling.resolve_cache_dit("checkpoint", None)
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    decoder = SimpleNamespace(
        layers=[
            SimpleNamespace(parameters=lambda: iter([torch.zeros(1, device="cpu")])),
            SimpleNamespace(parameters=lambda: iter([torch.zeros(1, device="meta")])),
        ]
    )
    cache_dit = sensenova_cache_dit.SenseNovaCacheDit()

    if is_rejected:
        with pytest.raises(ValueError, match="spanned across devices"):
            cache_dit.prepare(decoder, request, branch_count=2, cfg_interval=(0.0, 1.0))
    else:
        cache_dit.prepare(decoder, request, branch_count=2, cfg_interval=(0.0, 1.0))
    assert cache_dit.active_key is None


def test_devices_drawing_on_host_memory_keep_single_device_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / loader.CHECKPOINT_INDEX_FILE_NAME).write_text(
        json.dumps({"metadata": {"total_size": 33 * 2**30}, "weight_map": {}})
    )
    monkeypatch.setattr(current_platform, "device_shares_host_memory", lambda: True)
    monkeypatch.setattr(
        loader.torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            device_count=lambda: 4,
            mem_get_info=lambda device_index: (1 * 2**30, 0),
        ),
    )

    assert (
        loader.build_spanning_device_map(
            str(checkpoint),
            SimpleNamespace(num_hidden_layers=42, vocab_size=151936, hidden_size=4096),
            torch.bfloat16,
            torch.bfloat16,
            torch.device("xpu", 0),
            None,
        )
        is None
    )
