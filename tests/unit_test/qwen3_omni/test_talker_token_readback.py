# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import sglang_omni.model_runner.base as base_module
from sglang_omni.model_runner.base import ModelRunner


class CountingIds:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.wrapped_tensor = tensor
        self.tolist_calls = 0

    def tolist(self):
        self.tolist_calls += 1
        return self.wrapped_tensor.tolist()

    def __getattr__(self, name):
        return getattr(self.wrapped_tensor, name)


def scheduler_output(n: int) -> SimpleNamespace:
    reqs = [SimpleNamespace(request_id=f"r{i}", data=None) for i in range(n)]
    return SimpleNamespace(requests=reqs, batch_data=None)


def make_processor():
    sglang_backend = pytest.importorskip("sglang_omni.scheduling.sglang_backend")
    return sglang_backend.SGLangOutputProcessor()


def test_process_materializes_once_from_device_tensor():
    proc = make_processor()
    ref = torch.tensor([11, 22, 33, 44])
    counting = CountingIds(ref)
    model_output = SimpleNamespace(next_token_ids=counting)

    outputs = proc.process(model_output, scheduler_output(4))

    assert counting.tolist_calls == 1
    assert [outputs[f"r{i}"].data for i in range(4)] == ref.tolist()


def test_process_prefers_staged_host_copy_and_skips_device_readback():
    proc = make_processor()
    device_ids = CountingIds(torch.tensor([1, 2, 3]))
    host_ref = torch.tensor([91, 92, 93])
    host_copy = CountingIds(host_ref)
    model_output = SimpleNamespace(next_token_ids=device_ids)

    outputs = proc.process(model_output, scheduler_output(3), host_token_ids=host_copy)

    assert device_ids.tolist_calls == 0
    assert host_copy.tolist_calls == 1
    assert [outputs[f"r{i}"].data for i in range(3)] == host_ref.tolist()


def bare_runner(device: str = "cpu") -> ModelRunner:
    runner = ModelRunner.__new__(ModelRunner)
    runner.device = torch.device(device)
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    return runner


def test_stage_token_ids_cpu_passthrough_no_event():
    runner = bare_runner()
    ref = torch.tensor([7, 8, 9])
    result = SimpleNamespace()

    runner.stage_token_ids(result, ref)

    assert result._host_token_ids is ref  # noqa: leading-underscore  # production name
    assert (
        result._host_token_ids_event is None
    )  # noqa: leading-underscore  # production name
    assert runner.resolve_host_token_ids(result).tolist() == ref.tolist()


def finalize_scheduler_output(n: int) -> SimpleNamespace:
    reqs = [
        SimpleNamespace(
            request_id=f"r{i}",
            data=SimpleNamespace(generation_steps=0, extra_model_outputs={}),
        )
        for i in range(n)
    ]
    return SimpleNamespace(requests=reqs, batch_data=None)


def finalize_runner() -> ModelRunner:
    runner = bare_runner()
    runner.output_processor = make_processor()
    return runner


def test_finalize_populates_host_token_ids_when_staged():
    runner = finalize_runner()
    host = torch.tensor([41, 42, 43])
    batch_result = SimpleNamespace(
        next_token_ids=torch.tensor([1, 2, 3]),
        can_run_cuda_graph=False,
        _host_token_ids=host,
        _host_token_ids_event=None,
    )
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    out = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=finalize_scheduler_output(3),
    )

    assert out.host_token_ids is host
    assert [out.outputs[f"r{i}"].data for i in range(3)] == host.tolist()


def test_finalize_host_token_ids_none_without_stage():
    runner = finalize_runner()
    batch_result = SimpleNamespace(
        next_token_ids=torch.tensor([1, 2, 3]),
        can_run_cuda_graph=False,
    )
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    out = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=finalize_scheduler_output(3),
    )

    assert out.host_token_ids is None
    assert [out.outputs[f"r{i}"].data for i in range(3)] == [1, 2, 3]


def test_pingpong_alternates_slots_and_reuses_backing_buffer():
    runner = bare_runner()
    like = torch.zeros(3, dtype=torch.long)

    first = runner.next_token_id_host_buf(like, 3)
    second = runner.next_token_id_host_buf(like, 3)
    third = runner.next_token_id_host_buf(like, 3)

    assert first is not second
    assert third is first


@pytest.mark.parametrize("pin_available", [True, False])
def test_pingpong_pins_host_buffers_only_when_the_platform_supports_it(
    monkeypatch: pytest.MonkeyPatch, pin_available: bool
):
    pin_flags = []
    real_empty = torch.empty

    def recording_empty(*args, **kwargs):
        pin_flags.append(kwargs["pin_memory"])
        return real_empty(*args, **{**kwargs, "pin_memory": False})

    monkeypatch.setattr(
        base_module, "is_pin_memory_available", lambda device: pin_available
    )
    monkeypatch.setattr(base_module.torch, "empty", recording_empty)

    bare_runner().next_token_id_host_buf(torch.zeros(3, dtype=torch.long), 3)

    assert pin_flags == [pin_available, pin_available]


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stage_token_ids_cuda_matches_reference():
    runner = bare_runner("cuda")
    ref = torch.tensor([3, 5, 7, 9], device="cuda")
    result = SimpleNamespace()

    runner.stage_token_ids(result, ref)
    host = runner.resolve_host_token_ids(result)

    assert not host.is_cuda
    assert host.tolist() == ref.cpu().tolist()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_stage_token_ids_reuses_two_events_across_steps():
    runner = bare_runner("cuda")
    results = [SimpleNamespace() for _ in range(4)]
    events = []
    for step, result in enumerate(results):
        runner.stage_token_ids(result, torch.tensor([step, step + 10], device="cuda"))
        events.append(
            result._host_token_ids_event
        )  # noqa: leading-underscore  # production name
        if step > 0:
            previous = runner.resolve_host_token_ids(results[step - 1])
            assert previous.tolist() == [step - 1, step + 9]
        else:
            pass

    assert len({id(event) for event in events}) == 2
