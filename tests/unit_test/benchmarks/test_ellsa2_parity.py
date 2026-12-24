# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from benchmarks.eval.ellsa2_parity import synchronize
from sglang_omni.models.ellsa2.generator import BFLOAT16_DEVICE_TYPES


def test_the_parity_harness_synchronizes_an_accelerator_and_leaves_the_cpu_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronized: list[SimpleNamespace] = []
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device: SimpleNamespace(synchronize=synchronized.append),
    )
    synchronize(SimpleNamespace(type="cpu", index=None))
    assert synchronized == []
    expected = [
        SimpleNamespace(type=device_type, index=0)
        for device_type in BFLOAT16_DEVICE_TYPES
    ]
    for device in expected:
        synchronize(device)
    assert synchronized == expected
