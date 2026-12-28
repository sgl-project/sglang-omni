# SPDX-License-Identifier: Apache-2.0
"""CPU engine contracts for Hy-SimulMT."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from sglang.srt.layers import vocab_parallel_embedding
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import hunyuan_v3
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import cpu_has_amx_support
from transformers import HYV3Config

from sglang_omni.models.hy_simulmt import sglang_model, stages
from sglang_omni.models.hy_simulmt.sglang_model import HYV3SpeechForCausalLM
from sglang_omni.models.hy_simulmt.stages import HySimulMTEngineBuilder
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.platforms.cuda import CUDAOmniPlatform
from sglang_omni.platforms.xpu import XPUOmniPlatform
from sglang_omni.scheduling.engine_factory import AsrEngineBuilder
from sglang_omni.scheduling.stage_kv_budget import (
    consume_stage_kv_cache_bytes,
    stage_kv_cache_budget,
)

BUILDER_RUNNING_REQUESTS = 16
CONTEXT_LENGTH = 8192


def make_builder() -> HySimulMTEngineBuilder:
    builder = HySimulMTEngineBuilder(
        max_running_requests=BUILDER_RUNNING_REQUESTS,
        max_new_tokens=256,
        mem_fraction_static=None,
        mm_embedding_cache_size_bytes=0,
        tp_rank=0,
        nccl_port=None,
    )
    builder.context_length = CONTEXT_LENGTH
    return builder


@pytest.mark.parametrize(
    ("platform", "overrides", "expected_tokens"),
    [
        (CPUOmniPlatform(), {"max_running_requests": 16}, 16 * CONTEXT_LENGTH),
        (CPUOmniPlatform(), {"max_running_requests": 3}, 3 * CONTEXT_LENGTH),
        (
            CPUOmniPlatform(),
            {"max_running_requests": 16, "max_total_tokens": 4096},
            4096,
        ),
        (CUDAOmniPlatform(), {"max_running_requests": 16}, None),
        (XPUOmniPlatform(), {"max_running_requests": 16}, None),
    ],
    ids=["cpu-default", "cpu-fewer-requests", "cpu-token-budget", "cuda", "xpu"],
)
def test_cpu_kv_pool_holds_a_full_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform | XPUOmniPlatform,
    overrides: dict[str, object],
    expected_tokens: int | None,
) -> None:
    """A CPU server reserved hundreds of GiB of host RAM for a KV pool that 16 short translations never fill."""
    monkeypatch.setattr(stages, "current_platform", platform)

    make_builder().adjust_overrides(overrides)

    assert overrides.get("max_total_tokens") == expected_tokens


def test_cpu_kv_pool_cap_yields_to_a_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator's kv_cache_bytes would be shrunk by a token cap set beside it."""
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())
    overrides: dict[str, object] = {"max_running_requests": 16}

    with stage_kv_cache_budget("asr", 2 * 1024**3):
        make_builder().adjust_overrides(overrides)
        consume_stage_kv_cache_bytes()

    assert overrides == {"max_running_requests": 16}


@pytest.mark.parametrize("dtype", ["float", "float32"])
def test_cpu_server_refuses_a_float32_decoder_at_startup(
    monkeypatch: pytest.MonkeyPatch, dtype: str
) -> None:
    """A float32 CPU server reported ready and then answered every translation with a 500."""
    monkeypatch.setattr(stages, "current_platform", CPUOmniPlatform())

    with pytest.raises(ValueError, match="requires dtype=bfloat16"):
        make_builder().validate_before_infrastructure(SimpleNamespace(dtype=dtype))


@pytest.mark.parametrize(
    ("platform", "dtype"),
    [(CPUOmniPlatform(), "bfloat16"), (CUDAOmniPlatform(), "float32")],
    ids=["cpu-bfloat16", "cuda-float32"],
)
def test_other_decoder_dtypes_reach_the_shared_validation(
    monkeypatch: pytest.MonkeyPatch,
    platform: CPUOmniPlatform | CUDAOmniPlatform,
    dtype: str,
) -> None:
    monkeypatch.setattr(stages, "current_platform", platform)
    validated: list[SimpleNamespace] = []
    monkeypatch.setattr(
        AsrEngineBuilder,
        "validate_before_infrastructure",
        lambda builder, server_args: validated.append(server_args),
    )
    server_args = SimpleNamespace(dtype=dtype)

    make_builder().validate_before_infrastructure(server_args)

    assert validated == [server_args]


@pytest.mark.skipif(
    not cpu_has_amx_support(), reason="needs an AMX CPU and the SGLang CPU kernels"
)
def test_cpu_output_head_scores_tokens_with_the_checkpoint_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CPU server answered 200 with unrelated tokens in many scripts instead of a translation."""
    monkeypatch.setattr(sglang_model, "current_platform", CPUOmniPlatform())
    monkeypatch.setattr(vocab_parallel_embedding, "_is_cpu", True)
    monkeypatch.setattr(
        hunyuan_v3, "HYV3Model", lambda *args, **kwargs: torch.nn.Identity()
    )
    monkeypatch.setattr(
        sglang_model, "HySimulMTAudioTower", lambda config: torch.nn.Identity()
    )
    monkeypatch.setattr(
        hunyuan_v3, "LogitsProcessor", lambda config: torch.nn.Identity()
    )
    generator = torch.Generator().manual_seed(0)
    head_weight = torch.randn(256, 64, generator=generator).bfloat16()
    hidden_states = torch.randn(3, 64, generator=generator).bfloat16()
    config = HYV3Config(vocab_size=256, hidden_size=64, num_experts=1)
    config.enable_lm_head_fp32 = True

    with (
        get_context().parallel.override(tp_rank=0, tp_size=1, pp_group=None),
        set_default_torch_dtype(torch.bfloat16),
    ):
        model = HYV3SpeechForCausalLM(config)
        model.load_weights([("lm_head.weight", head_weight)])
        model.lm_head.quant_method.process_weights_after_loading(model.lm_head)

    logits_processor = SimpleNamespace(
        use_fp32_lm_head=True, use_fp32_lm_head_output=False, rl_on_policy_target=None
    )
    logits = (
        LogitsProcessor._compute_lm_head(  # noqa: leading-underscore  # upstream name
            logits_processor, hidden_states, model.lm_head
        )
    )
    torch.testing.assert_close(logits, hidden_states.float() @ head_weight.float().T)
