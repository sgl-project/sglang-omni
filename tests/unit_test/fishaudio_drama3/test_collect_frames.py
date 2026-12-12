# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fishaudio_drama3.model_runner import Drama3ModelRunner
from sglang_omni.models.fishaudio_drama3.request_builders import Drama3RequestData
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


@dataclass
class ReadbackCounts:
    frame_transfers: int = 0
    token_rail_readbacks: int = 0


class DeviceTrackedTensor(torch.Tensor):
    counts: ReadbackCounts
    is_token_rail: bool

    @staticmethod
    def wrap(
        tensor: torch.Tensor,
        counts: ReadbackCounts,
        *,
        is_token_rail: bool = False,
    ) -> DeviceTrackedTensor:
        wrapped = tensor.as_subclass(DeviceTrackedTensor)
        wrapped.counts = counts
        wrapped.is_token_rail = is_token_rail
        return wrapped

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if kwargs is None:
            kwargs = {}
        self_arg = args[0] if args else None
        plain_args = tuple(
            arg.as_subclass(torch.Tensor) if isinstance(arg, cls) else arg
            for arg in args
        )
        if func in (torch.Tensor.cpu, torch.Tensor.tolist) and isinstance(
            self_arg, cls
        ):
            if self_arg.is_token_rail:
                self_arg.counts.token_rail_readbacks += 1
            else:
                self_arg.counts.frame_transfers += 1
            return func(*plain_args, **kwargs)
        result = func(*plain_args, **kwargs)
        if isinstance(result, torch.Tensor) and isinstance(self_arg, cls):
            is_rail = self_arg.is_token_rail or result.ndim == 1
            return cls.wrap(result, self_arg.counts, is_token_rail=is_rail)
        return result


def bare_drama3_runner() -> Drama3ModelRunner:
    runner = Drama3ModelRunner.__new__(Drama3ModelRunner)
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.output_processor = SGLangOutputProcessor()
    return runner


def make_requests(
    batch_size: int, initial_rows: list[list[int]] | None = None
) -> tuple[list[SchedulerRequest], SimpleNamespace]:
    requests = [
        SchedulerRequest(
            request_id=f"req-{index}",
            data=Drama3RequestData(
                frame_rows=[list(row) for row in (initial_rows or [])],
                prompt_row_count=len(initial_rows or []),
                generation_steps=0,
                extra_model_outputs={},
            ),
        )
        for index in range(batch_size)
    ]
    return requests, SimpleNamespace(requests=requests, batch_data=None)


def test_collect_frames_stages_host_tokens_and_skips_token_rail_readbacks() -> None:
    runner = bare_drama3_runner()
    counts = ReadbackCounts()
    eos_token_id = 151653
    raw_frames = torch.tensor(
        [
            [101, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            [eos_token_id, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [303, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
        ],
        dtype=torch.int64,
    )
    tracked_frames = DeviceTrackedTensor.wrap(raw_frames, counts)
    requests, scheduler_output = make_requests(
        3, initial_rows=[[10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    )
    batch_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=True)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    runner.collect_frames(batch_result, requests, tracked_frames)

    assert isinstance(batch_result.next_token_ids, DeviceTrackedTensor)
    assert batch_result.next_token_ids.is_token_rail

    mr_output = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )
    scheduler_result = OmniScheduler.make_batch_result(mr_output)
    scheduler_tokens = scheduler_result.next_token_ids.tolist()

    assert counts.frame_transfers == 1
    assert counts.token_rail_readbacks == 0
    assert mr_output.host_token_ids is not None
    assert not isinstance(mr_output.host_token_ids, DeviceTrackedTensor)
    assert [mr_output.outputs[f"req-{i}"].data for i in range(3)] == [
        101,
        eos_token_id,
        303,
    ]
    assert scheduler_tokens == [101, eos_token_id, 303]
    assert [req.data.frame_rows[-1] for req in requests] == raw_frames.tolist()


def test_post_prefill_and_post_decode_isolate_tokens_across_steps() -> None:
    runner = bare_drama3_runner()
    counts = ReadbackCounts()
    prefill_frames = DeviceTrackedTensor.wrap(
        torch.tensor([[21, 1, 2], [22, 3, 4]], dtype=torch.int64), counts
    )
    sampled_buffer = torch.tensor([[31, 5, 6], [32, 7, 8]], dtype=torch.int64)
    runner.prefill_inputs = SimpleNamespace()
    runner.model = SimpleNamespace(
        step_exchange=SimpleNamespace(take_frames=lambda: prefill_frames)
    )
    runner.initialize_state_rows = lambda forward_batch, requests, first_frames: None
    runner.decode_buffers = SimpleNamespace(
        sampled_frames=DeviceTrackedTensor.wrap(sampled_buffer, counts)
    )
    requests, scheduler_output = make_requests(2)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    prefill_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=False)
    runner.post_prefill(prefill_result, None, schedule_batch, requests)
    prefill_output = runner.finalize(
        prefill_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )
    assert runner.prefill_inputs is None

    decode_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=True)
    runner.post_decode(decode_result, None, schedule_batch, requests)
    decode_output = runner.finalize(
        decode_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )

    sampled_buffer.fill_(999)

    assert counts.frame_transfers == 2
    assert counts.token_rail_readbacks == 0
    assert prefill_output.host_token_ids is not None
    assert prefill_output.host_token_ids.tolist() == [21, 22]
    assert decode_output.host_token_ids is not None
    assert decode_output.host_token_ids.tolist() == [31, 32]
    assert decode_output.next_token_ids.as_subclass(torch.Tensor).tolist() == [31, 32]
    assert [req.data.frame_rows for req in requests] == [
        [[21, 1, 2], [31, 5, 6]],
        [[22, 3, 4], [32, 7, 8]],
    ]


def test_collect_frames_empty_batch() -> None:
    runner = bare_drama3_runner()
    counts = ReadbackCounts()
    empty_frames = DeviceTrackedTensor.wrap(
        torch.empty((0, 11), dtype=torch.int64), counts
    )
    requests, scheduler_output = make_requests(0)
    batch_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=False)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    runner.collect_frames(batch_result, requests, empty_frames)
    mr_output = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )

    assert counts.frame_transfers == 1
    assert counts.token_rail_readbacks == 0
    assert mr_output.host_token_ids is not None
    assert mr_output.host_token_ids.tolist() == []


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collect_frames_cuda_keeps_device_rail_and_stages_host_tokens() -> None:
    runner = bare_drama3_runner()
    frames = torch.tensor(
        [[51, 1, 2, 3], [52, 4, 5, 6]], dtype=torch.int64, device="cuda"
    )
    requests, scheduler_output = make_requests(2)
    batch_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=True)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    runner.collect_frames(batch_result, requests, frames)
    mr_output = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )
    scheduler_result = OmniScheduler.make_batch_result(mr_output)

    assert batch_result.next_token_ids.is_cuda
    assert mr_output.host_token_ids is not None
    assert not mr_output.host_token_ids.is_cuda
    assert not scheduler_result.next_token_ids.is_cuda
    assert scheduler_result.next_token_ids.tolist() == [51, 52]
