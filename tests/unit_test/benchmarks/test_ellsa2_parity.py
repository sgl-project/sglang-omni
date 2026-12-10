# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from benchmarks.eval.ellsa2_parity import synchronize

BFLOAT16_DEVICE_TYPES = ("cuda", "xpu")


def test_the_parity_harness_synchronizes_an_accelerator_and_leaves_the_cpu_alone(
    monkeypatch: pytest.MonkeyPatch,
):
    synchronized: list[torch.device] = []
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device: SimpleNamespace(synchronize=synchronized.append),
    )
    synchronize(torch.device("cpu"))
    assert synchronized == []
    for device_type in BFLOAT16_DEVICE_TYPES:
        synchronize(torch.device(device_type, 0))
    assert synchronized == [torch.device(name, 0) for name in BFLOAT16_DEVICE_TYPES]
