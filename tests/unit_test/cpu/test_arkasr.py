# SPDX-License-Identifier: Apache-2.0
"""CPU platform adaptation tests for ARK-ASR-3B."""

from __future__ import annotations

import pytest

from sglang_omni.models.arkasr import engine_builder
from sglang_omni.models.arkasr.engine_builder import ArkasrEngineBuilder

MAX_RUNNING_REQUESTS = 64
CONTEXT_LENGTH = 3000 // 2 + 256 + 8


def make_builder() -> ArkasrEngineBuilder:
    builder = ArkasrEngineBuilder(
        max_running_requests=MAX_RUNNING_REQUESTS,
        encoder_max_batch_size=8,
        max_new_tokens=256,
        enable_async_decode=None,
        async_decode_min_batch_size=1,
        mem_fraction_static=None,
        mm_embedding_cache_size_bytes=0,
        enable_torch_compile=None,
        mm_attention_backend=None,
        request_build_max_workers=None,
        request_build_max_pending=16,
        prefill_coalesce_requests=16,
        prefill_coalesce_wait_ms=None,
        prefill_coalesce_when_idle=True,
        prefill_coalesce_requires_pending_builds=True,
    )
    builder.context_length = CONTEXT_LENGTH
    return builder


@pytest.mark.parametrize("platform", ["cpu", "cuda", "xpu"])
def test_cpu_engine_caps_the_kv_pool_at_a_full_context_per_running_request(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    for name in ("cpu", "cuda", "xpu"):
        monkeypatch.setattr(
            engine_builder.current_platform,
            f"is_{name}",
            lambda name=name: name == platform,
        )
    builder = make_builder()
    overrides: dict[str, object] = {"max_running_requests": MAX_RUNNING_REQUESTS}

    builder.adjust_overrides(overrides)

    if platform == "cpu":
        assert overrides == {
            "max_running_requests": MAX_RUNNING_REQUESTS,
            "max_total_tokens": MAX_RUNNING_REQUESTS * CONTEXT_LENGTH,
        }
    else:
        assert overrides == {"max_running_requests": MAX_RUNNING_REQUESTS}
