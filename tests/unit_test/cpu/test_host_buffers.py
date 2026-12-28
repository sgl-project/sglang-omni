# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.model_runner import base


def test_cpu_host_buffers_alternate_without_pinning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(base, "is_pin_memory_available", lambda device: False)
    owner = SimpleNamespace(buffers=[], slot=0, device="cpu")

    def allocate():
        return base.ModelRunner.pinned_pingpong(
            owner, "buffers", "slot", (4,), torch.int32, realloc_on_grow=True
        )

    first = allocate()
    second = allocate()
    assert not first.is_pinned()
    assert not second.is_pinned()
    assert first is not second
    assert allocate() is first
