"""Test of the Zonos3 Ascend NPU code-draw dispatch."""

from __future__ import annotations

import pytest
import torch


class FakePlatform:
    def __init__(self, cuda: bool, npu: bool) -> None:
        self.cuda = cuda
        self.npu = npu

    def is_cuda(self) -> bool:
        return self.cuda

    def is_npu(self) -> bool:
        return self.npu


def make_stub(tag: str) -> tuple[list, object]:
    """A kernel that records its keyword arguments and returns tag."""
    calls: list = []

    def stub(*args, **kwargs) -> str:
        calls.append(kwargs)
        return tag

    return calls, stub


def sample_code_arguments() -> dict:
    """One request over two slots; the stubs ignore the tensors."""
    return {
        "logits": torch.zeros(1, 1, 4),
        "slots": torch.zeros(1, dtype=torch.long),
        "knobs": torch.zeros(3, 2),
        "top_k": torch.ones(2, dtype=torch.long),
        "seeds": torch.zeros(2, dtype=torch.long),
        "steps": torch.zeros(2, dtype=torch.long),
        "windows": torch.zeros(2, 1, 2, dtype=torch.long),
        "window_counts": torch.zeros(2, 1, 4, dtype=torch.int32),
        "max_top_k": 4,
        "pad_id": 0,
        "codebook_size": 4,
        "softcap": 0.0,
    }


@pytest.mark.parametrize(
    ("cuda", "npu", "expected"),
    [(True, False, "triton"), (False, True, "torch"), (False, False, "triton")],
)
def test_sample_code_rows_dispatches_by_platform(
    monkeypatch, cuda: bool, npu: bool, expected: str
) -> None:
    kernels = pytest.importorskip("sglang_omni.models.zonos3.sampling_kernels")
    triton_calls, triton_stub = make_stub("triton")
    torch_calls, torch_stub = make_stub("torch")
    monkeypatch.setattr(kernels, "current_platform", FakePlatform(cuda=cuda, npu=npu))
    monkeypatch.setattr(kernels, "sample_code_rows_triton", triton_stub)
    monkeypatch.setattr(kernels, "sample_code_rows_torch", torch_stub)

    assert kernels.sample_code_rows(**sample_code_arguments()) == expected
    calls = {"triton": triton_calls, "torch": torch_calls}
    assert len(calls[expected]) == 1
    assert sum(len(recorded) for recorded in calls.values()) == 1
