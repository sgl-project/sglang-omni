# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import torch

from sglang_omni.model_runner.base import ModelRunner


def test_cpu_host_buffers_alternate_without_pinning():
    owner = SimpleNamespace(device="cpu", buffers=[], slot=0)

    def allocate():
        return ModelRunner.pinned_pingpong(
            owner, "buffers", "slot", (4,), torch.int32, realloc_on_grow=True
        )

    first = allocate()
    second = allocate()
    assert not first.is_pinned()
    assert not second.is_pinned()
    assert first is not second
    assert allocate() is first
