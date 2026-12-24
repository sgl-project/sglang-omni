# SPDX-License-Identifier: Apache-2.0
"""Compare native SenseNova LoRA against dense weights on CPU and two Gloo ranks."""

import os
import re
import unittest
from collections.abc import Iterator
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

pytest.importorskip("sglang")

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from sglang.multimodal_gen.runtime import distributed
from sglang.multimodal_gen.runtime.loader import fsdp_load
from sglang.multimodal_gen.runtime.pipelines_core.lora import pipeline as lora_pipeline
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages import base as stage_base
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args
from torch.testing import assert_close
from transformers import PreTrainedTokenizerBase

from sglang_omni.models.sensenova_u1.native import loader
from sglang_omni.models.sensenova_u1.native import pipeline as native
from sglang_omni.models.sensenova_u1.native import pipeline_config
from sglang_omni.models.sensenova_u1.native.sampling import SenseNovaU1SamplingParams
from sglang_omni.vendor.sensenova_u1.image_edit import it2i_generate
from sglang_omni.vendor.sensenova_u1.modeling_neo_chat import NEOChatModel
from sglang_omni.vendor.sensenova_u1.modeling_qwen3 import Qwen3MLP
from tests.unit_test.fixtures import sensenova

STAGE = "sensenova_u1_generation_stage"
LAYER = "language_model.model.layers.0"
ATTENTION = tuple(f"{LAYER}.self_attn.{name}_proj_mot_gen" for name in "qkvo")
MLP = tuple(f"{LAYER}.mlp_mot_gen.{name}_proj" for name in ("gate", "up", "down"))
QUERY, DOWN = ATTENTION[0], MLP[-1]
TOLERANCE = {"rtol": 2e-4, "atol": 2e-4}


@pytest.fixture(autouse=True)
def cpu_runtime(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    for key in [name for name in os.environ if name.startswith("SGLANG_CACHE_DIT_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "")
    monkeypatch.setenv("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(tmp_path))
    # note (Wes): The CPU FP32 merge cache aliases the base weights.
    monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_LORA_MERGE_CACHE", "1")
    cpu = torch.device("cpu")
    for module in (lora_pipeline, loader):
        monkeypatch.setattr(module, "get_local_torch_device", lambda: cpu)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    sensenova.mock_cpu_device_memory(monkeypatch)
    with (
        torch.random.fork_rng(devices=[]),
        sensenova.torch_fused_op_backend(),
        torch.compiler.set_stance("force_eager"),
    ):
        yield


def pair(name: str, down: torch.Tensor, up: torch.Tensor) -> dict[str, torch.Tensor]:
    return {f"{name}.lora_down.weight": down, f"{name}.lora_up.weight": up}


def projection_input(width: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.linspace(-1, 1, 3 * width, dtype=dtype).reshape(1, 3, -1)


def dense_model() -> NEOChatModel:
    config = sensenova.tiny_sensenova_config()
    config.llm_config.vocab_size = 64  # note (Wes): Match TP vocabulary padding.
    torch.manual_seed(0)
    return NEOChatModel(config).eval()


def dense_image(model: NEOChatModel, edit: bool = False) -> torch.Tensor:
    tokenizer = sensenova.tiny_sensenova_tokenizer()
    options = dict(
        image_size=(64, 64), num_steps=8, cfg_scale=1.0, timestep_shift=3.0, seed=42
    )
    if edit:
        source = [Image.new("RGB", (32, 32), "red")]
        options.update(
            steps=range(8), img_cfg_scale=1.0, t_eps=0.02, memory_budget_bytes=1024**3
        )
        pixels = it2i_generate(model, tokenizer, "edit", source, **options)
    else:
        pixels = model.t2i_generate(tokenizer, "a red apple", **options)
    return ((pixels[0] + 1) * 0.5).clamp(0, 1)


class Reference:
    """Apply the seven V1/V2 projections directly, bypassing the LoRA loader."""

    @torch.no_grad()
    def __init__(self, directory: Path) -> None:
        self.model_path = str(directory / "model")
        self.adapter = directory / "distilled.safetensors"
        model = dense_model()
        model.save_pretrained(self.model_path, max_shard_size="2MB")
        sensenova.tiny_sensenova_tokenizer().save_pretrained(self.model_path)
        self.base, self.base_edit = dense_image(model), dense_image(model, True)
        stronger, filtered = dense_model(), dense_model()
        weights = {}
        self.projections: dict[str, torch.Tensor] = {}
        for name in ATTENTION + MLP:
            layer = model.get_submodule(name)
            down = torch.randn(2, layer.in_features) * 0.1
            up = torch.randn(layer.out_features, 2) * 0.1
            weights.update(pair(name, down, up))
            weights[f"{name}.alpha"] = torch.tensor(3.0)
            delta = (up @ down) * (0.25 * 3 / 2)
            layer.weight.add_(delta)
            stronger.get_submodule(name).weight.add_(2 * delta)
            if name in ATTENTION[:3]:
                filtered.get_submodule(name).weight.add_(delta)
            else:
                pass
            self.projections[name] = layer(projection_input(layer.in_features))
        save_file(weights, self.adapter)
        self.adapted, self.edited = dense_image(model), dense_image(model, True)
        self.stronger = dense_image(stronger)
        self.filtered = dense_image(filtered, edit=True)
        mlp = model.get_submodule(f"{LAYER}.mlp_mot_gen").bfloat16()
        self.mlp = mlp(projection_input(mlp.hidden_size, torch.bfloat16))
        assert not torch.allclose(self.base, self.adapted)
        assert not torch.allclose(self.base_edit, self.edited)

    def args(self, bf16: bool = False, **options: str | int | list[str]) -> ServerArgs:
        precision = "bf16" if bf16 else "fp32"
        config = pipeline_config.SenseNovaU1PipelineConfig(model_precision=precision)
        return ServerArgs(
            model_path=self.model_path,
            pipeline_config=config,
            lora_nickname="distilled",
            lora_scale=0.25,
            **options,
        )

    def build(
        self,
        modules: dict[str, torch.nn.Module | PreTrainedTokenizerBase] | None = None,
        **options: str | bool | list[str],
    ) -> native.SenseNovaU1Pipeline:
        args = self.args(**options)
        with patch.object(stage_base, "get_global_server_args", return_value=args):
            return native.SenseNovaU1Pipeline(
                self.model_path, args, loaded_modules=modules, executor=Mock()
            )

    def check_tp(
        self, pipeline: native.SenseNovaU1Pipeline, rank: int, mode: str
    ) -> None:
        assert set(pipeline.lora_layers) == set(self.projections)
        for name, expected in self.projections.items():
            layer = pipeline.lora_layers[name]
            assert layer.merged == (mode != "dynamic")
            inputs = projection_input(layer.base_layer.input_size)
            if isinstance(layer.base_layer, loader.RowParallelProjection):
                inputs = inputs.chunk(2, dim=-1)[rank]
            else:
                expected = expected.chunk(2, dim=-1)[rank]
            assert_close(layer(inputs), expected)
        assert_close(generate(pipeline), self.adapted, **TOLERANCE)
        assert_close(generate(pipeline, True), self.edited, **TOLERANCE)
        if mode == "merge":
            return
        else:
            pipeline.deactivate_lora_weights()
            assert_close(generate(pipeline), self.base, **TOLERANCE)


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> Reference:
    with torch.random.fork_rng(devices=[]), sensenova.torch_fused_op_backend():
        return Reference(tmp_path_factory.mktemp("sensenova"))


@torch.no_grad()
def generate(pipeline: native.SenseNovaU1Pipeline, edit: bool = False) -> torch.Tensor:
    sampling = SenseNovaU1SamplingParams(
        prompt="edit" if edit else "a red apple",
        image_path="reference.png" if edit else None,
        width=64,
        height=64,
        num_inference_steps=8,
        guidance_scale=1.0,
        seed=42,
        generator_device="cpu",
    )
    request = Req(sampling_params=sampling)
    sampling.apply_request_extra(request)
    request.condition_image = [Image.new("RGB", (32, 32), "red")] if edit else None
    return pipeline.get_stage(STAGE).forward(request, pipeline.server_args).output[0]


def test_startup_adapter(reference: Reference) -> None:
    pipeline = reference.build(lora_path=str(reference.adapter))
    model = pipeline.get_stage(STAGE).model
    assert sum(module is model for module in pipeline.modules.values()) == 1
    assert set(pipeline.lora_layers) == set(reference.projections)
    assert all(layer.merged for layer in pipeline.lora_layers.values())
    assert_close(generate(pipeline), reference.adapted)
    assert_close(generate(pipeline, True), reference.edited)
    pipeline.deactivate_lora_weights()
    assert_close(generate(pipeline), reference.base)
    assert_close(generate(pipeline, True), reference.base_edit)


def test_compiled_late_load(reference: Reference) -> None:
    tokenizer = sensenova.tiny_sensenova_tokenizer()
    modules = {"model": dense_model(), "tokenizer": tokenizer}
    pipeline = reference.build(modules)
    assert not torch.allclose(reference.stronger, reference.adapted)
    adapter = str(reference.adapter)
    with torch.compiler.set_stance("default"):
        assert_close(generate(pipeline), reference.base)
        for strength, mode, expected in (
            (0.25, "dynamic", reference.adapted),
            (0.5, "merge", reference.stronger),
            (0.25, "dynamic", reference.adapted),
        ):
            pipeline.set_lora("distilled", adapter, strength=strength, merge_mode=mode)
            merged = mode == "merge"
            layers = pipeline.lora_layers.values()
            assert all(layer.merged == merged for layer in layers)
            assert_close(generate(pipeline), expected)
        pipeline.deactivate_lora_weights()
        assert_close(generate(pipeline), reference.base)
    assert set(modules) == {"model", "tokenizer"}


def test_short_filter_for_edits(reference: Reference, tmp_path: Path) -> None:
    prefix = QUERY.removesuffix("_mot_gen")
    mixed = tmp_path / "mixed.safetensors"
    extra = pair(prefix, torch.ones(2, 32), torch.ones(32, 2))
    save_file(load_file(reference.adapter) | extra, mixed)
    targets = ["q_proj", "k_proj", "v_proj"]
    pipeline = reference.build(lora_target_modules=targets, lora_merge_mode="merge")
    with unittest.TestCase().assertLogs(native.logger, level="WARNING") as logs:
        pipeline.set_lora("mixed", str(mixed), strength=0.25)
    ignored = re.compile(rf"WARNING:.*ignores 1 .*\b{re.escape(prefix)}\b")
    assert any(ignored.search(line) for line in logs.output)
    assert set(pipeline.lora_layers) == set(ATTENTION[:3])
    assert not torch.allclose(reference.filtered, reference.base_edit)
    assert_close(generate(pipeline, True), reference.filtered)
    pipeline.deactivate_lora_weights()
    assert_close(generate(pipeline, True), reference.base_edit)


@pytest.mark.parametrize(
    ("mode", "factor", "merged"),
    [("merge", 171 / 16384, True), ("auto", 1 / 16, True), ("auto", 1 / 256, False)],
    ids=["round-once", "auto-merge", "auto-dynamic"],
)
@torch.no_grad()
def test_bfloat16_merge_and_dynamic_update(
    reference: Reference, tmp_path: Path, mode: str, factor: float, merged: bool
) -> None:
    """Merge must round once, and auto must preserve an update too small to merge."""
    model = dense_model().bfloat16()
    weight = model.get_submodule(QUERY).weight
    original = weight.fill_(1).clone()
    lora_a = torch.zeros(2, 32, dtype=torch.bfloat16)
    lora_b = torch.zeros(32, 2, dtype=torch.bfloat16)
    lora_a[0, 0], lora_b[0, 0] = 1, factor
    adapter_path = tmp_path / "bf16.safetensors"
    weights = pair(QUERY, lora_a, lora_b) | {f"{QUERY}.alpha": torch.tensor(3.0)}
    save_file(weights, adapter_path)
    pipeline = reference.build(
        bf16=True,
        modules={"model": model, "tokenizer": sensenova.tiny_sensenova_tokenizer()},
        lora_path=str(adapter_path),
        lora_merge_mode=mode,
        lora_target_modules=["q_proj_mot_gen"],
    )
    assert set(pipeline.lora_layers) == {QUERY}
    layer = pipeline.lora_layers[QUERY]
    status = pipeline.get_lora_status()["active"]["transformer"][0]
    assert status["mode"] == ("merged" if merged else "unmerged")
    assert layer.merged == merged
    assert layer.lora_active == (not merged)
    # note (Wes): For 171/16384, rounding the delta first gives a half-ULP tie at 1.
    delta = factor * 0.25 * 3 / 2
    expected = original.clone()
    expected[0, 0] = 1 + delta
    assert_close(layer.weight, expected, rtol=0, atol=0)
    # note (Wes): Opposite inputs cancel the base output, exposing even the unmerged update.
    inputs = torch.zeros(1, 32, dtype=torch.bfloat16)
    inputs[0, 0], inputs[0, 1] = 1, -1
    output = torch.zeros_like(inputs)
    output[0, 0] = expected[0, 0] - 1 if merged else delta
    assert_close(layer(inputs), output, rtol=0, atol=0)
    pipeline.deactivate_lora_weights()
    assert not layer.lora_active
    assert_close(layer.weight, original, rtol=0, atol=0)


@torch.no_grad()
def check_npu_mlp_output(
    mlp: Qwen3MLP, *, expect_fusion: bool, expected: torch.Tensor | None = None
) -> None:
    """Compare the Ascend path with ordinary CPU projections."""
    hidden_states = projection_input(mlp.hidden_size, torch.bfloat16)
    expected = mlp(hidden_states) if expected is None else expected
    npu_input = Mock(device=Mock(type="npu"), dtype=hidden_states.dtype)

    def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    fused = Mock(side_effect=swiglu)
    with patch.object(torch.ops.npu, "npu_swiglu", fused, create=True):
        fuse = mlp.can_use_npu_fused_mlp(npu_input)
        with patch.object(mlp, "can_use_npu_fused_mlp", return_value=fuse):
            assert_close(mlp(hidden_states), expected)
        assert fused.called == expect_fusion


@pytest.mark.parametrize("projection", ["gate_proj", "up_proj", "down_proj"])
@patch.object(current_platform, "is_npu", lambda: True)
@torch.no_grad()
def test_npu_mlp_updates(reference: Reference, projection: str) -> None:
    """Packing must not bypass a dynamic gate or up projection."""
    pipeline = reference.build(
        bf16=True,
        lora_path=str(reference.adapter),
        lora_target_modules=[projection],
        lora_merge_mode="merge",
    )
    mlp = pipeline.get_stage(STAGE).model.get_submodule(f"{LAYER}.mlp_mot_gen")
    check_npu_mlp_output(mlp, expect_fusion=True)
    # note (Wes): An unmerge can replace just one projection's storage.
    weight = mlp.get_submodule(projection).weight
    weight.set_(weight.clone())
    pipeline.set_lora("distilled", strength=0.25, merge_mode="dynamic")
    check_npu_mlp_output(mlp, expect_fusion=projection == "down_proj")
    pipeline.deactivate_lora_weights()
    check_npu_mlp_output(mlp, expect_fusion=True)


QUERY_A = torch.ones(2, 32)
OVERSIZED_QUERY = pair(QUERY, QUERY_A, torch.ones(33, 2))
DOWN_A, DOWN_B = torch.ones(2, 64), torch.ones(32, 2)
VALID = pair(DOWN, DOWN_A, DOWN_B)
UNKNOWN = pair(QUERY.replace(".0.", ".99."), QUERY_A, torch.ones(32, 2))
MISSING_B = {f"{QUERY}.lora_down.weight": QUERY_A}
OFFSET = {f"{DOWN}.lora_output_offset": torch.zeros(5)}
SHAPE_ERROR = "incompatible shapes"
DTYPE_ERROR = "floating-point A and B of one dtype"
INVALID = {
    "unknown": (UNKNOWN, "matched no selected projection"),
    "partial": (UNKNOWN | VALID, r"layers\.99\.self_attn\.q_proj_mot_gen"),
    "incomplete": (VALID | MISSING_B, "requires both A and B"),
    "column_output": (OVERSIZED_QUERY, SHAPE_ERROR),
    "row_input": (pair(DOWN, torch.ones(2, 65), DOWN_B), SHAPE_ERROR),
    "rank": (pair(DOWN, DOWN_A, torch.ones(32, 1)), SHAPE_ERROR),
    "zero_rank": (pair(DOWN, DOWN_A[:0], DOWN_B[:, :0]), SHAPE_ERROR),
    "alpha": (VALID | {f"{DOWN}.alpha": torch.ones(2)}, "scalar alpha"),
    "integer": (pair(DOWN, DOWN_A.int(), DOWN_B.int()), DTYPE_ERROR),
    "mixed_dtype": (pair(DOWN, DOWN_A, DOWN_B.bfloat16()), DTYPE_ERROR),
    "offset": (VALID | OFFSET, "output offset shape"),
}


@pytest.mark.parametrize("fault", INVALID)
def test_invalid_replacement(reference: Reference, tmp_path: Path, fault: str) -> None:
    """A failed replacement must not corrupt the loaded adapter or become a cache hit."""
    weights, error = INVALID[fault]
    pipeline = reference.build(lora_path=str(reference.adapter))
    invalid_path = tmp_path / "invalid.safetensors"
    save_file(weights, invalid_path)
    status = pipeline.get_lora_status()
    for _ in range(2):
        with pytest.raises(ValueError, match=error):
            pipeline.set_lora("distilled", str(invalid_path))
    assert pipeline.get_lora_status() == status
    assert_close(generate(pipeline), reference.adapted)
    pipeline.deactivate_lora_weights()
    pipeline.set_lora("distilled", strength=0.25)
    assert_close(generate(pipeline), reference.adapted)


def test_startup_rejects_unmatched_filter(reference: Reference) -> None:
    adapter = str(reference.adapter)
    with pytest.raises(ValueError, match="matched no selected projection"):
        reference.build(lora_path=adapter, lora_target_modules=["missing"])


@patch.object(current_platform, "is_cuda", lambda: True)
def test_layerwise_lora_rejected_before_wrapping(reference: Reference) -> None:
    residency = ["model=layerwise-offload"]
    adapter = str(reference.adapter)
    error = "SenseNova LoRA does not support"
    with pytest.raises(ValueError, match=error):
        reference.args(lora_path=adapter, component_residency=residency)
    pipeline = reference.build(component_residency=residency)
    model = pipeline.get_stage(STAGE).model
    original = dict(model.named_modules())
    with pytest.raises(ValueError, match=error):
        pipeline.set_lora("distilled", adapter)
    assert dict(model.named_modules()) == original


def check_tp_rollback(
    pipeline: native.SenseNovaU1Pipeline, rank: int, adapter: Path, directory: Path
) -> None:
    class LocalReadError(OSError):
        """Worker-local exceptions cannot be pickled by Gloo."""

    resolve = "maybe_download_lora"
    for module, name, failed_rank, error in (
        (native, resolve, 0, LocalReadError("resolve failed")),
        (lora_pipeline, "load_file", 1, LocalReadError("read failed")),
        (lora_pipeline, resolve, 0, FileNotFoundError("adapter removed")),
    ):
        fault = patch.object(module, name, side_effect=error)
        with (
            fault if rank == failed_rank else nullcontext(),
            pytest.raises(RuntimeError, match=str(error)),
        ):
            pipeline.set_lora("candidate", str(adapter))
    with pytest.raises(RuntimeError, match="no recognized weight files"):
        pipeline.set_lora("candidate", str(directory / "empty"))
    with pytest.raises(RuntimeError, match="incompatible shapes"):
        pipeline.set_lora("candidate", str(directory / "invalid.safetensors"))


@torch.no_grad()
def run_tp_rank(rank: int, directory: Path, reference: Reference) -> None:
    torch.set_num_threads(1)
    adapter = reference.adapter
    args = reference.args(
        pipeline_class_name="SenseNovaU1Pipeline",
        num_gpus=2,
        tp_size=2,
        pin_cpu_memory=False,
        lora_path=str(adapter.parent),
        lora_weight_name=adapter.name,
    )
    set_global_server_args(args)
    with (
        pytest.MonkeyPatch.context() as monkeypatch,
        sensenova.torch_fused_op_backend(),
        torch.compiler.set_stance("force_eager"),
    ):
        sensenova.mock_cpu_device_memory(monkeypatch)
        uri = (directory / "rendezvous").as_uri()
        distributed.init_distributed_environment(
            2, rank, uri, rank, backend="gloo", timeout=30
        )
        try:
            distributed.initialize_model_parallel(
                tensor_parallel_degree=2, sequence_parallel_degree=1, backend="gloo"
            )
            with patch.object(fsdp_load, "safetensors_weights_iterator") as full_load:
                pipeline = native.SenseNovaU1Pipeline(reference.model_path, args)
            full_load.assert_not_called()
            loaded = [{"nickname": "distilled", "path": str(adapter.parent)}]
            assert pipeline.get_lora_status()["loaded_adapters"] == loaded
            reference.check_tp(pipeline, rank, "startup")
            check_tp_rollback(pipeline, rank, adapter, directory)
            assert pipeline.get_lora_status()["loaded_adapters"] == loaded
            for mode in ("merge", "dynamic", "auto"):
                path = str(adapter) if mode == "merge" else None
                pipeline.set_lora("distilled", path, strength=0.25, merge_mode=mode)
                reference.check_tp(pipeline, rank, mode)

            args = copy(args)
            args.lora_path = args.lora_weight_name = None
            set_global_server_args(args)
            pipeline = native.SenseNovaU1Pipeline(reference.model_path, args)
            assert not pipeline.lora_layers
            mode = "merge" if rank == 0 else "dynamic"
            pipeline.set_lora("distilled", str(adapter), strength=0.25, merge_mode=mode)
            assert_close(generate(pipeline), reference.adapted, **TOLERANCE)
            model = pipeline.get_stage(STAGE).model
            mlp = model.get_submodule(f"{LAYER}.mlp_mot_gen").bfloat16()
            check_npu_mlp_output(mlp, expect_fusion=rank == 0, expected=reference.mlp)
        finally:
            distributed.cleanup_dist_env_and_memory()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires Gloo")
def test_tp_matches_single_rank(tmp_path: Path, reference: Reference) -> None:
    save_file(OVERSIZED_QUERY, tmp_path / "invalid.safetensors")
    (tmp_path / "empty").mkdir()
    torch.multiprocessing.spawn(run_tp_rank, args=(tmp_path, reference), nprocs=2)
