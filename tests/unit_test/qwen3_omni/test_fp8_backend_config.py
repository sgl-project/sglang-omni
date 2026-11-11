# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
import torch
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)

from sglang_omni.model_runner import model_worker
from sglang_omni.platforms import cuda
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform, expert_config_group
from sglang_omni.utils.misc import model_config_has_moe

cuda_platform = CUDAOmniPlatform()


class StrictServerArgsDouble:
    """Minimal ServerArgs double with the resolved-record mutation guard."""

    def __init__(self, **fields: object) -> None:
        object.__setattr__(self, "_declarations_materialized", False)
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_declarations_materialized", True)

    def __setattr__(self, name: str, value: object) -> None:
        if (
            not name.startswith("_")
            and self._declarations_materialized  # noqa: leading-underscore  # upstream name
            and not getattr(
                self, "_internal_write", False
            )  # noqa: leading-underscore  # upstream name
        ):
            raise AttributeError(f"bare mutation of {name}")
        object.__setattr__(self, name, value)


@dataclass(frozen=True)
class BackendPolicyCase:
    name: str
    model_quantization: str | None
    server_quantization: str | None
    native_fp8_block_quant: bool
    model_arch_override: str | None
    has_moe: bool
    initial_moe_backend: str
    initial_fp8_gemm_backend: str | None
    ep_size: int
    cutlass_supported: bool
    expected_quantization: str | None
    expected_moe_backend: str | None = None
    expected_fp8_gemm_backend: str | None = None
    error_match: str | None = None


def make_server_args(
    *,
    quantization: str | None = None,
    moe_runner_backend: str = "auto",
    fp8_gemm_runner_backend: str | None = "auto",
    ep_size: int = 1,
) -> SimpleNamespace:
    return SimpleNamespace(
        quantization=quantization,
        moe_runner_backend=moe_runner_backend,
        fp8_gemm_runner_backend=fp8_gemm_runner_backend,
        fp4_gemm_runner_backend="auto",
        ep_size=ep_size,
    )


def make_model_config(
    *,
    quantization: str | None,
    native_fp8_block_quant: bool = False,
    has_moe: bool = True,
    pack_quantized: bool = False,
    ignore: list[str] | None = None,
    num_hidden_layers: int = 2,
    architecture: str | None = None,
    config_groups: dict[str, object] | None = None,
) -> SimpleNamespace:
    attrs = {"num_experts_per_tok": 8} if has_moe else {}
    if pack_quantized:
        quantization_config = {
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": config_groups or {"group_0": int4_group(["Linear"])},
            "ignore": list(ignore or []),
        }
    elif native_fp8_block_quant:
        quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    else:
        quantization_config = None
    return SimpleNamespace(
        quantization=quantization,
        num_hidden_layers=num_hidden_layers,
        hf_text_config=SimpleNamespace(**attrs),
        hf_config=SimpleNamespace(
            quantization_config=quantization_config,
            architectures=[architecture] if architecture else [],
        ),
    )


def int4_group(targets: list[str], activations_quantized: bool = False) -> dict:
    """A W4A16 group-32 config group, or W4A8 when the activations are quantized."""
    activations = (
        {"num_bits": 8, "type": "int", "strategy": "token", "dynamic": True}
        if activations_quantized
        else None
    )
    return {
        "targets": targets,
        "weights": {
            "num_bits": 4,
            "type": "int",
            "strategy": "group",
            "group_size": 32,
            "symmetric": True,
            "dynamic": False,
        },
        "input_activations": activations,
    }


def expert_names(layer_index: int, prefix: str = "") -> list[str]:
    return [
        f"{prefix}model.layers.{layer_index}.mlp.experts.0.{projection}"
        for projection in ("gate_proj", "up_proj", "down_proj")
    ]


@pytest.mark.parametrize(
    "case",
    [
        BackendPolicyCase(
            name="bf16_talker_auto_uses_flashinfer_cutlass",
            model_quantization=None,
            server_quantization=None,
            native_fp8_block_quant=False,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization=None,
            expected_moe_backend="flashinfer_cutlass",
            expected_fp8_gemm_backend="auto",
        ),
        BackendPolicyCase(
            name="bf16_talker_explicit_triton_is_preserved",
            model_quantization=None,
            server_quantization=None,
            native_fp8_block_quant=False,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="triton",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization=None,
            expected_moe_backend="triton",
            expected_fp8_gemm_backend="auto",
        ),
        BackendPolicyCase(
            name="fp8_talker_auto_uses_cutlass_moe_and_triton_dense_gemm",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="cutlass",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_thinker_auto_uses_cutlass_moe_and_triton_dense_gemm",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniThinkerForCausalLM",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="cutlass",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="server_fp8_override_without_native_block_quant_stays_auto",
            model_quantization=None,
            server_quantization="fp8",
            native_fp8_block_quant=False,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="auto",
            expected_fp8_gemm_backend="auto",
        ),
        BackendPolicyCase(
            name="fp8_talker_dense_triton_is_independent_of_cutlass_moe_support",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=False,
            expected_quantization="fp8",
            expected_moe_backend="auto",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_talker_dense_triton_does_not_require_moe",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=False,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="auto",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_non_qwen_omni_arch_stays_auto",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="OtherMoEForCausalLM",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="auto",
            expected_fp8_gemm_backend="auto",
        ),
        BackendPolicyCase(
            name="fp8_non_qwen_omni_arch_preserves_flashinfer_cutlass",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="OtherMoEForCausalLM",
            has_moe=True,
            initial_moe_backend="flashinfer_cutlass",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="flashinfer_cutlass",
            expected_fp8_gemm_backend="auto",
        ),
        BackendPolicyCase(
            name="fp8_explicit_moe_triton_still_uses_talker_dense_triton_default",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="triton",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="triton",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_explicit_moe_cutlass_still_uses_talker_dense_triton_default",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="cutlass",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="cutlass",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_talker_explicit_dense_deep_gemm_is_preserved",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="deep_gemm",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="cutlass",
            expected_fp8_gemm_backend="deep_gemm",
        ),
        BackendPolicyCase(
            name="fp8_talker_unset_dense_backend_uses_triton",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend=None,
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_moe_backend="cutlass",
            expected_fp8_gemm_backend="triton",
        ),
        BackendPolicyCase(
            name="fp8_explicit_cutlass_requires_native_block_quant",
            model_quantization=None,
            server_quantization="fp8",
            native_fp8_block_quant=False,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="cutlass",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_fp8_gemm_backend="auto",
            error_match="requires a native serialized block-FP8 checkpoint",
        ),
        BackendPolicyCase(
            name="qwen3_omni_rejects_ep_size_above_one",
            model_quantization=None,
            server_quantization=None,
            native_fp8_block_quant=False,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="auto",
            initial_fp8_gemm_backend="auto",
            ep_size=2,
            cutlass_supported=True,
            expected_quantization=None,
            expected_fp8_gemm_backend="auto",
            error_match="does not support expert parallelism",
        ),
        BackendPolicyCase(
            name="fp8_rejects_flashinfer_cutlass",
            model_quantization="fp8",
            server_quantization=None,
            native_fp8_block_quant=True,
            model_arch_override="Qwen3OmniTalker",
            has_moe=True,
            initial_moe_backend="flashinfer_cutlass",
            initial_fp8_gemm_backend="auto",
            ep_size=1,
            cutlass_supported=True,
            expected_quantization="fp8",
            expected_fp8_gemm_backend="auto",
            error_match="native FP8.*flashinfer_cutlass",
        ),
    ],
    ids=lambda case: case.name,
)
def test_model_worker_backend_policy_precedence(
    monkeypatch: pytest.MonkeyPatch,
    case: BackendPolicyCase,
) -> None:
    """Covers quantization, architecture, MoE, hardware, and explicit override precedence."""
    monkeypatch.setattr(
        model_worker, "current_platform", SimpleNamespace(device_type="cuda")
    )
    monkeypatch.setattr(
        cuda,
        "is_fp8_cutlass_moe_supported",
        lambda: case.cutlass_supported,
    )
    monkeypatch.setattr(cuda, "is_h20_device", lambda: False)
    server_args = make_server_args(
        quantization=case.server_quantization,
        moe_runner_backend=case.initial_moe_backend,
        fp8_gemm_runner_backend=case.initial_fp8_gemm_backend,
        ep_size=case.ep_size,
    )
    model_config = make_model_config(
        quantization=case.model_quantization,
        native_fp8_block_quant=case.native_fp8_block_quant,
        has_moe=case.has_moe,
    )

    if case.error_match:
        with pytest.raises(ValueError, match=case.error_match):
            model_worker.apply_model_worker_backend_common_policy(
                server_args,
                case.model_arch_override,
            )
            cuda_platform.apply_model_worker_backend_policy(
                server_args,
                model_config,
                case.model_arch_override,
            )
        return

    model_worker.apply_model_worker_backend_common_policy(
        server_args,
        case.model_arch_override,
    )
    effective_quantization = cuda_platform.apply_model_worker_backend_policy(
        server_args,
        model_config,
        case.model_arch_override,
    )

    assert effective_quantization == case.expected_quantization
    assert server_args.quantization == case.server_quantization
    assert (
        resolution_result(server_args, "moe_runner_backend")
        == case.expected_moe_backend
    )
    assert (
        resolution_result(server_args, "fp8_gemm_runner_backend")
        == case.expected_fp8_gemm_backend
    )


def test_model_worker_backend_policy_uses_strict_server_args_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cuda,
        "is_fp8_cutlass_moe_supported",
        lambda: True,
    )
    server_args = StrictServerArgsDouble(
        quantization="fp8",
        moe_runner_backend="auto",
        fp8_gemm_runner_backend="auto",
        fp4_gemm_runner_backend="auto",
        ep_size=1,
    )
    model_config = make_model_config(
        quantization="fp8",
        native_fp8_block_quant=True,
        has_moe=True,
    )

    model_worker.apply_model_worker_backend_common_policy(
        server_args,
        "Qwen3OmniTalker",
    )
    effective_quantization = cuda_platform.apply_model_worker_backend_policy(
        server_args,
        model_config,
        "Qwen3OmniTalker",
    )

    assert effective_quantization == "fp8"
    assert resolution_result(server_args, "moe_runner_backend") == "cutlass"
    assert resolution_result(server_args, "fp8_gemm_runner_backend") == "triton"
    assert (
        server_args._resolved_overrides
        == [  # noqa: leading-underscore  # upstream name
            (
                "sglang-omni-qwen3-backend-policy",
                {"moe_runner_backend": "cutlass"},
            ),
            (
                "sglang-omni-qwen3-backend-policy",
                {"fp8_gemm_runner_backend": "triton"},
            ),
        ]
    )


def test_bf16_talker_moe_downgrade_keys_on_device_not_fp8(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bf16 talker's flashinfer_cutlass->triton downgrade must never be gated on
    FP8 CUTLASS availability. Off-CUDA is structural now that the policy hangs off
    CUDAOmniPlatform, so a non-CUDA platform never reaches this kernel choice.
    """
    monkeypatch.setattr(cuda, "is_fp8_cutlass_moe_supported", lambda: False)
    monkeypatch.setattr(cuda, "is_h20_device", lambda: False)

    server_args = make_server_args(moe_runner_backend="auto")
    model_config = make_model_config(quantization=None, has_moe=True)

    effective_quantization = cuda_platform.apply_model_worker_backend_policy(
        server_args,
        model_config,
        "Qwen3OmniTalker",
    )

    assert effective_quantization is None
    assert resolution_result(server_args, "moe_runner_backend") == "flashinfer_cutlass"


@pytest.mark.parametrize("backend", ["flashinfer_cutlass", "cutlass"])
def test_explicit_cutlass_moe_runner_is_rejected_on_xpu(backend: str) -> None:
    """An operator asking for a CUDA-only runner is told, not silently remapped."""
    with pytest.raises(ValueError, match="CUTLASS MoE runners"):
        XPUOmniPlatform().apply_model_worker_backend_policy(
            make_server_args(moe_runner_backend=backend),
            make_model_config(quantization=None, has_moe=True),
            "Qwen3OmniThinkerForCausalLM",
        )


def test_auto_moe_runner_is_left_to_sglang_on_xpu_for_bf16() -> None:
    """A bf16 MoE needs no steering: SGLang's unquantized XPU runner handles it.
    Off-CUDA is structural now: the flashinfer_cutlass choice hangs off
    CUDAOmniPlatform, so the XPU hook never reaches a CUDA kernel selection.
    """
    server_args = make_server_args(moe_runner_backend="auto")

    effective_quantization = XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(quantization=None, has_moe=True),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert effective_quantization is None
    assert resolution_result(server_args, "moe_runner_backend") == "auto"


def test_pack_quantized_moe_selects_triton_on_xpu() -> None:
    """SGLang's weight-only group-packed MoE selector has no XPU branch, so 'auto'
    lands on the Marlin runner, which has no XPU kernel. Omni names Triton."""
    server_args = make_server_args(moe_runner_backend="auto")

    effective_quantization = XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors", has_moe=True, pack_quantized=True
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert effective_quantization == "compressed-tensors"
    assert resolution_result(server_args, "moe_runner_backend") == "triton"


def test_bf16_talker_of_a_pack_quantized_checkpoint_keeps_auto_on_xpu() -> None:
    """A stage whose experts the checkpoint left bf16 keeps fused_experts, not Triton."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors",
            pack_quantized=True,
            ignore=expert_names(0) + expert_names(1),
        ),
        "Qwen3OmniTalker",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "auto"


def test_one_packed_moe_layer_is_enough_to_select_triton_on_xpu() -> None:
    """SGLang picks the scheme per layer, so a single packed layer still needs Triton."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors",
            pack_quantized=True,
            ignore=expert_names(0),
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "triton"


@pytest.mark.parametrize(
    "architecture, stage_prefix, expected",
    [
        ("Qwen3OmniTalker", "talker.", "auto"),
        ("Qwen3OmniThinkerForCausalLM", "thinker.", "triton"),
    ],
    ids=["bf16_talker", "packed_thinker"],
)
def test_stage_decision_reads_the_normalized_checkpoint_names(
    architecture: str, stage_prefix: str, expected: str
) -> None:
    """The checkpoint lists experts under stage prefixes, as the W4A16 Qwen3-Omni build does."""
    model_config = make_model_config(
        quantization="compressed-tensors",
        pack_quantized=True,
        ignore=expert_names(0, "talker.") + expert_names(1, "talker."),
        architecture=architecture,
    )
    server_args = make_server_args(moe_runner_backend="auto")

    model_worker.apply_omni_quantization_adapters(model_config)
    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args, model_config, architecture
    )

    assert resolution_result(server_args, "moe_runner_backend") == expected


def test_activation_quantized_pack_quantized_moe_keeps_auto_on_xpu() -> None:
    """The pack-quantized format also carries W4A8, which SGLang routes away from WNA16."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors",
            pack_quantized=True,
            config_groups={
                "group_0": int4_group(["Linear"], activations_quantized=True)
            },
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "auto"


@pytest.mark.parametrize(
    "experts_activations_quantized, expected",
    [(False, "triton"), (True, "auto")],
    ids=["weight_only_experts", "w4a8_experts"],
)
def test_the_experts_own_group_decides_on_xpu(
    experts_activations_quantized: bool, expected: str
) -> None:
    """A name target outranks Linear, so the experts' group decides, not the attention's."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors",
            pack_quantized=True,
            config_groups={
                "attention": int4_group(
                    ["Linear"], activations_quantized=not experts_activations_quantized
                ),
                "experts": int4_group(
                    [r"re:.*mlp\.experts\..*"],
                    activations_quantized=experts_activations_quantized,
                ),
            },
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == expected


@pytest.mark.parametrize(
    "fused_moe_activations_quantized, linear_activations_quantized, expected",
    [(False, True, "triton"), (True, False, "auto")],
    ids=["w4a16_fused_moe_over_w4a8_linear", "w4a8_fused_moe_over_w4a16_linear"],
)
def test_an_explicit_fused_moe_target_outranks_linear_on_xpu(
    fused_moe_activations_quantized: bool,
    linear_activations_quantized: bool,
    expected: str,
) -> None:
    """Linear stands in for the experts only when no group targets FusedMoE."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors",
            pack_quantized=True,
            config_groups={
                "dense": int4_group(
                    ["Linear"], activations_quantized=linear_activations_quantized
                ),
                "experts": int4_group(
                    ["FusedMoE"],
                    activations_quantized=fused_moe_activations_quantized,
                ),
            },
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == expected


@pytest.mark.parametrize(
    "targets_per_group, expected_group",
    [
        ([["Linear"]], 0),
        ([["Linear"], ["FusedMoE"]], 1),
        ([["FusedMoE"], ["Linear"]], 0),
        ([["Linear"], [r"re:.*mlp\.experts\..*"]], 1),
        ([["Linear"], ["MoE"]], 1),
        ([["re:.*"], ["re:.*experts.*", "re:.*"]], 1),
        ([["Embedding"]], None),
    ],
    ids=[
        "linear_stands_in",
        "fused_moe_target_after_linear",
        "fused_moe_target_before_linear",
        "expert_name_regex",
        "class_name_substring",
        "later_group_overwrites_a_shared_target",
        "no_matching_target",
    ],
)
def test_expert_lookup_agrees_with_sglang(
    targets_per_group: list[list[str]], expected_group: int | None
) -> None:
    """The XPU override must pick the group SGLang's own MoE lookup picks."""
    groups = {}
    for index, targets in enumerate(targets_per_group):
        groups[f"group_{index}"] = int4_group(targets)
        groups[f"group_{index}"]["weights"]["group_size"] = 32 * (index + 1)
    quant_config = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": groups,
        "ignore": [],
    }
    expert = "model.layers.0.mlp.experts.0.gate_proj"
    # SGLang matches the module's class name, so a bare module named FusedMoE stands in.
    moe_layer = type("FusedMoE", (torch.nn.Module,), {})()
    sglang_config = CompressedTensorsConfig.from_config(quant_config)
    sglang_config._add_fused_moe_to_target_scheme_map()  # noqa: leading-underscore  # upstream name

    chosen = expert_config_group(quant_config, expert)

    if expected_group is None:
        with pytest.raises(ValueError, match="Unable to find matching target"):
            sglang_config.get_scheme_dict(moe_layer, expert)
        assert chosen is None
    else:
        expected_size = 32 * (expected_group + 1)
        assert sglang_config.get_scheme_dict(moe_layer, expert)[
            "weights"
        ].group_size == (expected_size)
        assert chosen["weights"]["group_size"] == expected_size


def test_block_fp8_moe_is_left_alone_on_xpu() -> None:
    """Block-FP8 must stay off Triton: SGLang reaches its XPU fused_experts path
    only while the runner is not Triton, so steering here would lose the kernel."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="fp8", has_moe=True, native_fp8_block_quant=True
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "auto"


def test_pack_quantized_dense_model_is_left_alone_on_xpu() -> None:
    """The override is about the MoE runner, so a dense checkpoint keeps 'auto'."""
    server_args = make_server_args(moe_runner_backend="auto")

    XPUOmniPlatform().apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors", has_moe=False, pack_quantized=True
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") == "auto"


def test_pack_quantized_moe_keeps_cuda_default() -> None:
    """The Marlin default is correct on CUDA; the XPU override must not leak."""
    server_args = make_server_args(moe_runner_backend="auto")

    cuda_platform.apply_model_worker_backend_policy(
        server_args,
        make_model_config(
            quantization="compressed-tensors", has_moe=True, pack_quantized=True
        ),
        "Qwen3OmniThinkerForCausalLM",
    )

    assert resolution_result(server_args, "moe_runner_backend") != "triton"


def test_model_config_has_moe_prefers_effective_text_config() -> None:
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(text_config=SimpleNamespace()),
        hf_text_config=SimpleNamespace(num_experts_per_tok=8),
    )

    assert model_config_has_moe(model_config)


@pytest.mark.parametrize(
    (
        "cutlass_supported",
        "sm90_supported",
        "sm100_supported",
        "sm120_supported",
        "expected_supported",
    ),
    [
        pytest.param(True, True, False, False, True, id="h100_h200_h20_supported"),
        pytest.param(True, False, True, False, True, id="sm100_supported"),
        pytest.param(True, False, False, True, True, id="sm120_supported"),
        pytest.param(True, False, False, False, False, id="unsupported_gpu_rejected"),
        pytest.param(False, True, False, False, False, id="cutlass_runtime_rejected"),
    ],
)
def test_fp8_cutlass_moe_support_matches_sglang_0_5_16_contract(
    monkeypatch: pytest.MonkeyPatch,
    cutlass_supported: bool,
    sm90_supported: bool,
    sm100_supported: bool,
    sm120_supported: bool,
    expected_supported: bool,
) -> None:
    """Mirrors upstream's CUTLASS FP8 MoE assertions."""
    install_fake_cutlass_support_modules(
        monkeypatch,
        cutlass_supported=cutlass_supported,
        sm90_supported=sm90_supported,
        sm100_supported=sm100_supported,
        sm120_supported=sm120_supported,
    )

    assert cuda.is_fp8_cutlass_moe_supported() is expected_supported


@pytest.fixture
def backend_globals() -> Iterator[tuple[object, ModuleType, ModuleType]]:
    from sglang.srt.layers.quantization import fp4_utils, fp8_utils
    from sglang.srt.runtime_context import get_context, get_flags

    moe_flags = get_flags().moe
    saved_moe_flags = {
        name: getattr(moe_flags, name) for name in moe_flags.__struct_fields__
    }
    saved_fp8_backend = fp8_utils.FP8_GEMM_RUNNER_BACKEND
    saved_fp4_backend = fp4_utils.FP4_GEMM_RUNNER_BACKEND
    moe_flags.runner_backend = None
    fp8_utils.FP8_GEMM_RUNNER_BACKEND = None
    fp4_utils.FP4_GEMM_RUNNER_BACKEND = None
    published = get_context().override_server_args(
        moe_runner_backend="triton",
        fp8_gemm_runner_backend="triton",
        fp4_gemm_runner_backend="marlin",
    )
    published.install()
    yield moe_flags, fp8_utils, fp4_utils
    published.restore()
    fp4_utils.FP4_GEMM_RUNNER_BACKEND = saved_fp4_backend
    fp8_utils.FP8_GEMM_RUNNER_BACKEND = saved_fp8_backend
    for name, value in saved_moe_flags.items():
        setattr(moe_flags, name, value)


def test_backend_global_initialization_for_fp8_moe_model(backend_globals) -> None:
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.fp8_utils import Fp8GemmRunnerBackend

    moe_flags, fp8_utils, fp4_utils = backend_globals

    model_worker.initialize_model_worker_backend_globals(
        make_model_config(quantization="fp8", native_fp8_block_quant=True),
        "fp8",
    )

    assert moe_flags.runner_backend == MoeRunnerBackend.TRITON
    assert fp8_utils.FP8_GEMM_RUNNER_BACKEND == Fp8GemmRunnerBackend.TRITON
    assert fp4_utils.FP4_GEMM_RUNNER_BACKEND is None


@pytest.mark.parametrize("quantization", ["modelopt_mixed", "modelopt_fp4"])
def test_backend_global_initialization_for_fp4_moe_model(
    backend_globals, quantization: str
) -> None:
    from sglang.srt.layers.moe.utils import MoeRunnerBackend
    from sglang.srt.layers.quantization.fp4_utils import Fp4GemmRunnerBackend

    moe_flags, fp8_utils, fp4_utils = backend_globals

    model_worker.initialize_model_worker_backend_globals(
        make_model_config(quantization=quantization),
        quantization,
    )

    assert moe_flags.runner_backend == MoeRunnerBackend.TRITON
    assert fp8_utils.FP8_GEMM_RUNNER_BACKEND is None
    assert fp4_utils.FP4_GEMM_RUNNER_BACKEND == Fp4GemmRunnerBackend.MARLIN


def test_backend_global_initialization_for_bf16_moe_omits_fp8(backend_globals) -> None:
    from sglang.srt.layers.moe.utils import MoeRunnerBackend

    moe_flags, fp8_utils, fp4_utils = backend_globals

    model_worker.initialize_model_worker_backend_globals(
        make_model_config(quantization=None),
        None,
    )

    assert moe_flags.runner_backend == MoeRunnerBackend.TRITON
    assert fp8_utils.FP8_GEMM_RUNNER_BACKEND is None
    assert fp4_utils.FP4_GEMM_RUNNER_BACKEND is None


@dataclass(frozen=True)
class FullConfigureBackendPolicyCase:
    """Case for full _configure_backend_policy() integration test."""

    name: str
    model_quantization: str | None
    server_quantization: str | None
    native_fp8_block_quant: bool
    model_arch_override: str | None
    has_moe: bool
    initial_moe_backend: str
    initial_fp8_gemm_backend: str | None
    ep_size: int
    cutlass_supported: bool
    expected_moe_backend: str
    expected_fp8_gemm_backend: str


# Test cases covering the ordering issue: the Omni quantization adapters
# run BEFORE apply_model_worker_backend_policy(), so only Qwen3-Omni FP8
# engines with native block quant should get triton GEMM; non-Qwen should
# preserve auto. The adapters are a no-op for FP8 (they only normalize
# stage-local names for methods like AutoRound), so all FP8 backend policy
# stays owned by apply_model_worker_backend_policy().
CONFIGURE_BACKEND_POLICY_CASES = [
    FullConfigureBackendPolicyCase(
        name="talker_fp8_auto_gemm_becomes_triton",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override="Qwen3OmniTalker",
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="auto",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="cutlass",
        expected_fp8_gemm_backend="triton",
    ),
    FullConfigureBackendPolicyCase(
        name="thinker_fp8_auto_gemm_becomes_triton",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override="Qwen3OmniThinkerForCausalLM",
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="auto",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="cutlass",
        expected_fp8_gemm_backend="triton",
    ),
    FullConfigureBackendPolicyCase(
        name="thinker_fp8_explicit_deep_gemm_preserved",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override="Qwen3OmniThinkerForCausalLM",
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="deep_gemm",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="cutlass",
        expected_fp8_gemm_backend="deep_gemm",
    ),
    FullConfigureBackendPolicyCase(
        name="talker_bf16_fp8_gemm_explicit_preserved",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override="Qwen3OmniTalker",
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="triton",  # explicitly set
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="cutlass",
        expected_fp8_gemm_backend="triton",
    ),
    FullConfigureBackendPolicyCase(
        name="non_qwen_fp8_auto_gemm_preserved_as_auto",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override=None,
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="auto",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="auto",  # non-Qwen arch: policy function preserves "auto"
        expected_fp8_gemm_backend="auto",
    ),
    FullConfigureBackendPolicyCase(
        name="talker_no_moe_fp8_auto_gemm_becomes_triton",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=True,
        model_arch_override="Qwen3OmniTalker",
        has_moe=False,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="auto",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="auto",
        expected_fp8_gemm_backend="triton",
    ),
    FullConfigureBackendPolicyCase(
        name="talker_no_native_fp8_fp8_gemm_preserved",
        model_quantization="fp8",
        server_quantization=None,
        native_fp8_block_quant=False,
        model_arch_override="Qwen3OmniTalker",
        has_moe=True,
        initial_moe_backend="auto",
        initial_fp8_gemm_backend="auto",
        ep_size=1,
        cutlass_supported=True,
        expected_moe_backend="auto",
        expected_fp8_gemm_backend="auto",
    ),
]


def install_fake_cutlass_support_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cutlass_supported: bool,
    sm90_supported: bool,
    sm100_supported: bool,
    sm120_supported: bool = False,
) -> None:
    install_fake_module(monkeypatch, "sglang")
    install_fake_module(monkeypatch, "sglang.srt")
    install_fake_module(monkeypatch, "sglang.srt.layers")
    install_fake_module(monkeypatch, "sglang.srt.layers.quantization")
    install_fake_module(
        monkeypatch,
        "sglang.srt.layers.quantization.fp8_utils",
        cutlass_fp8_supported=lambda: cutlass_supported,
    )
    install_fake_module(
        monkeypatch,
        "sglang.srt.utils",
        is_sm90_supported=lambda: sm90_supported,
        is_sm100_supported=lambda: sm100_supported,
        is_sm120_supported=lambda: sm120_supported,
    )


def install_fake_module(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    **attrs: object,
) -> ModuleType:
    module = ModuleType(name)
    module.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, module)
    return module


@pytest.mark.parametrize(
    "case",
    CONFIGURE_BACKEND_POLICY_CASES,
    ids=lambda case: case.name,
)
def test_configure_backend_policy_fp8_gemm_ordering(
    monkeypatch: pytest.MonkeyPatch,
    case: FullConfigureBackendPolicyCase,
) -> None:
    """Regression test: the Omni quantization adapters must not clobber
    fp8_gemm_runner_backend for Thinker.

    The ordering in _configure_backend_policy() is:
        1. _apply_omni_quantization_adapters()  (no-op for FP8)
        2. apply_model_worker_backend_policy()

    Only step 2 (arch-aware) should set fp8_gemm_runner_backend="triton"
    for Qwen3-Omni FP8. Step 1 must NOT touch FP8 backend selection.
    """
    # Install fake modules so we don't need real GPU hardware.
    install_fake_module(monkeypatch, "sglang")
    install_fake_module(monkeypatch, "sglang.srt")
    install_fake_module(monkeypatch, "sglang.srt.layers")
    install_fake_module(
        monkeypatch,
        "sglang.srt.layers.quantization.fp8_utils",
        cutlass_fp8_supported=lambda: case.cutlass_supported,
    )
    install_fake_module(
        monkeypatch,
        "sglang.srt.utils",
        is_sm90_supported=lambda: True,
        is_sm100_supported=lambda: False,
        is_sm120_supported=lambda: False,
    )

    # Patch _is_h20_device so we get deterministic BF16 policy.
    monkeypatch.setattr(cuda, "is_h20_device", lambda: False)

    monkeypatch.setattr(
        model_worker, "current_platform", SimpleNamespace(device_type="cuda")
    )

    # Build mock model config matching the shape ModelConfig expects.
    quant_config_in = (
        {"quant_method": "fp8", "weight_block_size": [128, 128]}
        if case.native_fp8_block_quant
        else None
    )
    text_attrs = {"num_experts_per_tok": 8} if case.has_moe else {}
    text_config = SimpleNamespace(
        quantization_config=quant_config_in,
        num_attention_heads=8,
        num_key_value_heads=2,
        hidden_size=4096,
        num_hidden_layers=32,
        **text_attrs,
    )
    model_config = SimpleNamespace(
        quantization=case.model_quantization,
        hf_text_config=text_config,
        hf_config=SimpleNamespace(
            quantization_config=quant_config_in,
            text_config=text_config,
        ),
    )

    # Build server_args.
    server_args = SimpleNamespace(
        quantization=case.server_quantization,
        moe_runner_backend=case.initial_moe_backend,
        fp8_gemm_runner_backend=case.initial_fp8_gemm_backend,
        fp4_gemm_runner_backend="auto",
        ep_size=case.ep_size,
    )

    # Step 1: run the REAL _apply_omni_quantization_adapters().  Exercising
    # production code (instead of a hand-written stub) is what makes this a
    # genuine regression guard: FP8 must fall through the adapters untouched so
    # that all FP8 backend selection stays with step 2.  This mirrors the exact
    # ordering in _configure_backend_policy().
    model_worker.apply_omni_quantization_adapters(model_config)

    # Step 2: run the REAL apply_model_worker_backend_policy().
    # This is the arch-aware step that sets Talker FP8 Triton.
    model_worker.apply_model_worker_backend_common_policy(
        server_args,
        case.model_arch_override,
    )
    _ = cuda_platform.apply_model_worker_backend_policy(
        server_args,
        model_config,
        case.model_arch_override,
    )

    assert (
        resolution_result(server_args, "moe_runner_backend")
        == case.expected_moe_backend
    )
    assert (
        resolution_result(server_args, "fp8_gemm_runner_backend")
        == case.expected_fp8_gemm_backend
    )


def mixed_quant_config(
    expert_algo: str = "NVFP4",
    dense_algos: tuple[tuple[str, str], ...] = (("q_proj", "NVFP4"),),
) -> dict[str, object]:
    """Build a minimal ModelOpt mixed-precision quantization config."""
    layers: dict[str, dict[str, object]] = {
        "language_model.model.layers.1.mixer.experts": {
            "quant_algo": expert_algo,
            "group_size": 16,
        }
    }
    for proj_name, algo in dense_algos:
        layers[f"language_model.model.layers.5.mixer.{proj_name}"] = {
            "quant_algo": algo,
            "group_size": 16,
        }
    return {
        "quant_method": "modelopt",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }


NVFP4_MIXED_QUANT_CONFIG = mixed_quant_config()


@dataclass(frozen=True)
class Sm100Fp4PolicyCase:
    name: str
    sm100_supported: bool = True
    model_quantization: str | None = "modelopt_mixed"
    server_quantization: str | None = "modelopt_mixed"
    quant_config: dict[str, object] | None = None
    use_default_quant_config: bool = True
    dtype_name: str = "bfloat16"
    hidden_size: int = 2688
    mlp_hidden_act: str = "relu2"
    raw_moe_backend: str = "auto"
    predeclared_moe_backend: str | None = None
    predeclared_spec_moe_backend: str | None = None
    initial_fp4_gemm_backend: str | None = "auto"
    per_token_activation: bool = False
    cutedsl_w4a16: bool = False
    expected_moe_backend: str | None = None
    expected_spec_moe_backend: str | None = None
    expected_fp4_gemm_backend: str | None = None
    error_match: str | None = None


SM100_FP4_POLICY_CASES = [
    Sm100Fp4PolicyCase(
        name="sm100_auto_nemotron_redirects_trtllm_moe_and_dense_fp4",
        predeclared_moe_backend="flashinfer_trtllm",
        predeclared_spec_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_cutlass",
        expected_spec_moe_backend="flashinfer_cutlass",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_explicit_trtllm_moe_rejected_without_per_token_activation",
        raw_moe_backend="flashinfer_trtllm",
        error_match="hidden_size=2688.*SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION=1",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_explicit_trtllm_routed_moe_rejected",
        raw_moe_backend="flashinfer_trtllm_routed",
        error_match="hidden_size=2688.*512",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_explicit_trtllm_allowed_with_per_token_activation",
        raw_moe_backend="flashinfer_trtllm",
        per_token_activation=True,
        expected_moe_backend="flashinfer_trtllm",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_online_modelopt_fp4_rejects_trtllm_even_with_per_token_env",
        model_quantization="modelopt_fp4",
        server_quantization="modelopt_fp4",
        use_default_quant_config=False,
        raw_moe_backend="flashinfer_trtllm",
        per_token_activation=True,
        error_match="hidden_size=2688.*quantization='nvfp4_online'",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_online_modelopt_fp4_auto_redirects_moe_and_keeps_auto_dense",
        model_quantization="modelopt_fp4",
        server_quantization="modelopt_fp4",
        use_default_quant_config=False,
        predeclared_moe_backend="flashinfer_trtllm",
        per_token_activation=True,
        expected_moe_backend="flashinfer_cutlass",
        expected_fp4_gemm_backend="auto",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_fp16_preserves_auto_fp4_gemm",
        dtype_name="float16",
        predeclared_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_cutlass",
        expected_fp4_gemm_backend="auto",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_512_aligned_keeps_trtllm_moe",
        hidden_size=3072,
        predeclared_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_trtllm",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_gated_silu_keeps_trtllm_moe",
        mlp_hidden_act="silu",
        predeclared_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_trtllm",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_mixed_fp8_experts_nvfp4_dense_keeps_trtllm_moe",
        quant_config=mixed_quant_config(expert_algo="FP8"),
        use_default_quant_config=False,
        predeclared_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_trtllm",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_w4a16_only_dense_preserves_auto_fp4_gemm",
        quant_config=mixed_quant_config(
            expert_algo="W4A16_NVFP4",
            dense_algos=(("o_proj", "W4A16_NVFP4"),),
        ),
        use_default_quant_config=False,
        raw_moe_backend="marlin",
        expected_moe_backend="marlin",
        expected_fp4_gemm_backend="auto",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_mixed_w4a4_and_w4a16_dense_selects_trtllm",
        quant_config=mixed_quant_config(
            expert_algo="W4A16_NVFP4",
            dense_algos=(("q_proj", "NVFP4"), ("o_proj", "W4A16_NVFP4")),
        ),
        use_default_quant_config=False,
        raw_moe_backend="marlin",
        expected_moe_backend="marlin",
        expected_fp4_gemm_backend="flashinfer_trtllm",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_cutedsl_w4a16_env_preserves_auto_fp4_gemm",
        predeclared_moe_backend="flashinfer_trtllm",
        cutedsl_w4a16=True,
        expected_moe_backend="flashinfer_cutlass",
        expected_fp4_gemm_backend="auto",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_explicit_dense_fp4_override_preserved",
        raw_moe_backend="flashinfer_cutedsl",
        initial_fp4_gemm_backend="flashinfer_cutlass",
        expected_moe_backend="flashinfer_cutedsl",
        expected_fp4_gemm_backend="flashinfer_cutlass",
    ),
    Sm100Fp4PolicyCase(
        name="non_sm100_leaves_nvfp4_backends_untouched",
        sm100_supported=False,
        predeclared_moe_backend="marlin",
        expected_moe_backend="marlin",
        expected_fp4_gemm_backend="auto",
    ),
    Sm100Fp4PolicyCase(
        name="sm100_modelopt_fp8_untouched",
        model_quantization="modelopt_fp8",
        server_quantization="modelopt_fp8",
        quant_config={"quant_method": "modelopt", "quant_algo": "FP8"},
        use_default_quant_config=False,
        predeclared_moe_backend="flashinfer_trtllm",
        expected_moe_backend="flashinfer_trtllm",
        expected_fp4_gemm_backend="auto",
    ),
]


@pytest.mark.parametrize(
    "case",
    SM100_FP4_POLICY_CASES,
    ids=lambda case: case.name,
)
def test_sm100_nvfp4_backend_policy(
    monkeypatch: pytest.MonkeyPatch,
    case: Sm100Fp4PolicyCase,
) -> None:
    """Covers SM100 non-gated NVFP4 MoE alignment and dense FP4 backend defaults."""
    import torch

    monkeypatch.setattr(
        "sglang.srt.utils.is_sm100_supported", lambda: case.sm100_supported
    )
    if case.per_token_activation:
        monkeypatch.setenv("SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION", "1")
    else:
        monkeypatch.delenv(
            "SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION", raising=False
        )
    if case.cutedsl_w4a16:
        monkeypatch.setenv("SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16", "1")
    else:
        monkeypatch.delenv("SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16", raising=False)

    server_args = StrictServerArgsDouble(
        quantization=case.server_quantization,
        moe_runner_backend=case.raw_moe_backend,
        moe_a2a_backend="none",
        speculative_moe_runner_backend=None,
        fp8_gemm_runner_backend="auto",
        fp4_gemm_runner_backend=case.initial_fp4_gemm_backend,
        ep_size=1,
    )
    if case.predeclared_moe_backend is not None:
        declare_resolution(
            server_args,
            "nemotron_h_overrides",
            moe_runner_backend=case.predeclared_moe_backend,
        )
    if case.predeclared_spec_moe_backend is not None:
        declare_resolution(
            server_args,
            "speculative_moe_runner_default",
            speculative_moe_runner_backend=case.predeclared_spec_moe_backend,
        )

    quant_config = (
        NVFP4_MIXED_QUANT_CONFIG if case.use_default_quant_config else case.quant_config
    )
    text_config = SimpleNamespace(
        num_experts_per_tok=6,
        hidden_size=case.hidden_size,
        mlp_hidden_act=case.mlp_hidden_act,
    )
    model_config = SimpleNamespace(
        quantization=case.model_quantization,
        dtype=getattr(torch, case.dtype_name),
        hidden_size=case.hidden_size,
        hf_text_config=text_config,
        hf_config=SimpleNamespace(quantization_config=quant_config),
    )

    if case.error_match:
        with pytest.raises(ValueError, match=case.error_match):
            cuda_platform.apply_model_worker_backend_policy(
                server_args,
                model_config,
                "NemotronTranscribeForConditionalGeneration",
            )
        return

    effective_quantization = cuda_platform.apply_model_worker_backend_policy(
        server_args,
        model_config,
        "NemotronTranscribeForConditionalGeneration",
    )

    assert effective_quantization == case.model_quantization
    assert (
        resolution_result(server_args, "moe_runner_backend")
        == case.expected_moe_backend
    )
    if case.expected_spec_moe_backend is not None:
        assert (
            resolution_result(server_args, "speculative_moe_runner_backend")
            == case.expected_spec_moe_backend
        )
    assert (
        resolution_result(server_args, "fp4_gemm_runner_backend")
        == case.expected_fp4_gemm_backend
    )
