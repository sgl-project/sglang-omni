# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest

from sglang_omni.models.ming3_audio import talker


def make_configuration(backend: str = "flash_attn") -> SimpleNamespace:
    return SimpleNamespace(
        aggregator=SimpleNamespace(attn_backend=backend),
        flowmodel=SimpleNamespace(attn_backend=backend),
    )


def patch_platform(monkeypatch: pytest.MonkeyPatch, is_npu: bool) -> None:
    monkeypatch.setattr(talker.current_platform, "is_npu", lambda: is_npu)


def test_ascend_without_flash_attn_selects_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_platform(monkeypatch, is_npu=True)
    monkeypatch.setattr(talker, "is_flash_attn_available", lambda: False)
    configuration = make_configuration()

    talker.apply_attention_backend_fallback(configuration)

    assert configuration.aggregator.attn_backend == "torch"
    assert configuration.flowmodel.attn_backend == "torch"


def test_ascend_with_flash_attn_keeps_the_checkpoint_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_platform(monkeypatch, is_npu=True)
    monkeypatch.setattr(talker, "is_flash_attn_available", lambda: True)
    configuration = make_configuration()

    talker.apply_attention_backend_fallback(configuration)

    assert configuration.aggregator.attn_backend == "flash_attn"
    assert configuration.flowmodel.attn_backend == "flash_attn"


def test_non_ascend_without_flash_attn_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_platform(monkeypatch, is_npu=False)
    monkeypatch.setattr(talker, "is_flash_attn_available", lambda: False)
    configuration = make_configuration()

    talker.apply_attention_backend_fallback(configuration)

    assert configuration.aggregator.attn_backend == "flash_attn"
    assert configuration.flowmodel.attn_backend == "flash_attn"
