# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fishaudio_drama3.model_runner import Drama3ModelRunner
from sglang_omni.models.fishaudio_drama3.request_builders import Drama3RequestData
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import SchedulerRequest


class DeviceTrackedTensor(torch.Tensor):
    reads: list[tuple[int, ...]]

    @staticmethod
    def wrap(tensor: torch.Tensor, reads: list[tuple[int, ...]]) -> DeviceTrackedTensor:
        subclass = type("DeviceTrackedTensor", (DeviceTrackedTensor,), {"reads": reads})
        return tensor.as_subclass(subclass)

    def cpu(self, *args, **kwargs) -> torch.Tensor:
        self.reads.append(tuple(self.shape))
        return self.as_subclass(torch.Tensor).cpu(*args, **kwargs)

    def tolist(self) -> list:
        self.reads.append(tuple(self.shape))
        return self.as_subclass(torch.Tensor).tolist()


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


@pytest.mark.parametrize(
    ("raw_frames", "expected_tokens", "allowed_reads"),
    [
        pytest.param(
            torch.tensor(
                [
                    [101, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                    [151653, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [303, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                ],
                dtype=torch.int64,
            ),
            [101, 151653, 303],
            ([(3, 11)],),
            id="non-empty",
        ),
        pytest.param(
            torch.empty((0, 11), dtype=torch.int64),
            [],
            ([], [(0, 11)]),
            id="empty",
        ),
    ],
)
def test_collect_frames_stages_host_tokens_and_skips_token_rail_readbacks(
    raw_frames: torch.Tensor,
    expected_tokens: list[int],
    allowed_reads: tuple[list[tuple[int, ...]], ...],
) -> None:
    runner = bare_drama3_runner()
    reads: list[tuple[int, ...]] = []
    batch_size = raw_frames.shape[0]
    tracked_frames = DeviceTrackedTensor.wrap(raw_frames, reads)
    requests, scheduler_output = make_requests(
        batch_size, initial_rows=[[10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    )
    batch_result = SimpleNamespace(next_token_ids=None, can_run_cuda_graph=True)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    runner.collect_frames(batch_result, requests, tracked_frames)

    if batch_size > 0:
        assert isinstance(batch_result.next_token_ids, DeviceTrackedTensor)
        assert batch_result.next_token_ids.shape == (batch_size,)
    else:
        pass

    mr_output = runner.finalize(
        batch_result,
        forward_batch=None,
        schedule_batch=schedule_batch,
        scheduler_output=scheduler_output,
    )
    scheduler_result = OmniScheduler.make_batch_result(mr_output)
    scheduler_tokens = (
        []
        if scheduler_result.next_token_ids is None
        else scheduler_result.next_token_ids.tolist()
    )

    assert reads in allowed_reads
    if batch_size > 0:
        assert mr_output.host_token_ids is not None
    else:
        pass
    assert not isinstance(mr_output.host_token_ids, DeviceTrackedTensor)
    assert {
        request_id: output.data for request_id, output in mr_output.outputs.items()
    } == {f"req-{index}": token for index, token in enumerate(expected_tokens)}
    assert scheduler_tokens == expected_tokens
    assert [request.data.frame_rows[-1] for request in requests] == (
        raw_frames.tolist()
    )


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
