# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from benchmarks.eval.ellsa2_parity import synchronize

STREAM_DEVICE_TYPES = ("cuda", "musa", "npu", "xpu")


def test_the_parity_harness_synchronizes_an_accelerator_and_leaves_the_cpu_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    synchronized: list[SimpleNamespace] = []
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device: SimpleNamespace(synchronize=synchronized.append),
    )
    for device_type in ("cpu", "mps"):
        synchronize(SimpleNamespace(type=device_type, index=None))
    assert synchronized == []
    expected = [
        SimpleNamespace(type=device_type, index=0)
        for device_type in STREAM_DEVICE_TYPES
    ]
    for device in expected:
        synchronize(device)
    assert synchronized == expected
