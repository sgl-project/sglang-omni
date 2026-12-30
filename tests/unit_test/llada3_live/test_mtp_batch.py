# SPDX-License-Identifier: Apache-2.0
"""Batch isolation, scheduler failures and captured shape contracts."""

import concurrent.futures
import queue
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang_omni.models.llada3_live.duplex_live.mtp_batch import (
    BatchStage,
    pack,
    unpack,
)

# Opening flag and KV length of a queued request.
SHORT, LONG, STEADY = (True, 64), (True, 65), (False, 32)


class Event:
    def record(self) -> None:
        pass


class Stage:
    def __init__(self, fail_first: bool = False) -> None:
        self.entries = {}
        self.fail_next = fail_first

    def run(
        self, values: dict[str, torch.Tensor], **kwargs: object
    ) -> dict[str, torch.Tensor]:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("injected stage failure")
        past = values["talker_past_0_k"]
        return dict(
            hidden=values["input_embeds"].clone(),
            talker_present_0_k=torch.cat(
                (past, past.new_ones(past.shape[0], 1, 1, 1)), 2
            ),
        )


@contextmanager
def fake_cuda_events() -> Iterator[None]:
    stream = SimpleNamespace(wait_event=lambda event: None)
    with (
        patch("torch.cuda.Event", Event),
        patch("torch.cuda.current_stream", return_value=stream),
    ):
        yield


def talker_rows() -> list[dict[str, torch.Tensor]]:
    return [
        dict(
            input_embeds=torch.full((1, 1, 2), float(i + 1)),
            talker_past_0_k=torch.full((1, 1, i + 1, 1), float(i + 1)),
            attention_bias=torch.zeros(1, 1, 1, i + 2),
        )
        for i in range(4)
    ]


def run_together(
    adapter: BatchStage, rows: list[dict[str, torch.Tensor]]
) -> list[concurrent.futures.Future]:
    """Submit every row from its own thread at once and wait for all of them."""
    barrier = threading.Barrier(len(rows))

    def call(row: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        barrier.wait(timeout=3)
        return adapter.run(row)

    with concurrent.futures.ThreadPoolExecutor(len(rows)) as executor:
        return [executor.submit(call, row) for row in rows]


def test_failed_batch_reaches_every_caller_and_the_next_batch_is_isolated() -> None:
    rows = talker_rows()
    with fake_cuda_events():
        adapter = BatchStage("talker", Stage(fail_first=True), 4, 100, 8)
        try:
            for future in run_together(adapter, rows):
                with pytest.raises(RuntimeError, match="injected"):
                    future.result(timeout=5)
            for i, future in enumerate(run_together(adapter, rows)):
                result = future.result(timeout=5)
                assert (result["hidden"] == i + 1).all()
                assert result["talker_present_0_k"].shape[2] == i + 2
                assert (result["talker_present_0_k"][:, :, :-1] == i + 1).all()
            assert adapter.counts[4] == 2
            assert adapter.failures == 1
        finally:
            adapter.stop()
    assert not adapter.thread.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        adapter.run(rows[0])


def test_warm_captures_large_opening_batches_only_in_the_shortest_bucket() -> None:
    stage = Stage()
    captured = []

    def capture(values: dict[str, torch.Tensor], pin: bool = False) -> None:
        assert pin
        captured.append(values["talker_past_0_k"].shape)

    adapter = BatchStage("talker", stage, 4, 0, 8)
    try:
        adapter.warm_inputs = talker_rows()[:1]
        with patch.object(stage, "run", capture), patch("torch.cuda.synchronize"):
            adapter.warm()
        assert adapter.warm_inputs is None
        assert adapter.buckets == (64, 192, 384, 512)
        assert [(shape[0], shape[2]) for shape in captured] == [
            (size, bucket) for size in range(1, 5) for bucket in adapter.buckets
        ] + [(size, 64) for size in range(5, 9)]
    finally:
        adapter.stop()


@pytest.mark.parametrize(
    ("requests", "expected"),
    [
        ([SHORT] * 8, [(8, 64)]),
        ([STEADY] * 8, [(4, 64), (4, 64)]),
        ([SHORT] * 5 + [LONG, SHORT, SHORT], [(5, 64), (3, 192)]),
        ([SHORT] * 4 + [STEADY] * 4, [(4, 64), (4, 64)]),
        ([SHORT, STEADY] + [SHORT] * 6, [(4, 64), (4, 64)]),
    ],
)
def test_queued_requests_are_dispatched_in_order_within_batch_limits(
    requests: list[tuple[bool, int]], expected: list[tuple[int, int]]
) -> None:
    # The FIFO is loaded before the loop runs on this thread, so the batches do
    # not depend on worker timing.
    stage = Stage()
    batches = []
    futures = []

    def run(
        values: dict[str, torch.Tensor], **kwargs: object
    ) -> dict[str, torch.Tensor]:
        batches.append(tuple(values["talker_past_0_k"].shape[::2]))
        return stage.run(values, **kwargs)

    with patch.object(threading.Thread, "start"), fake_cuda_events():
        executor = SimpleNamespace(run=run, entries={}, inputs=[])
        worker = BatchStage("talker", executor, 4, 0, 8)
        # Allow one extra slot for the stop sentinel.
        worker.queue = queue.Queue()
        worker.buckets = (64, 192, 384, 512)
        worker.warm_inputs = None
        for i, (pin, length) in enumerate(requests):
            future = concurrent.futures.Future()
            futures.append(future)
            inputs = dict(
                input_embeds=torch.full((1, 1, 2), float(i)),
                talker_past_0_k=torch.ones(1, 1, length, 1),
                attention_bias=torch.zeros(1, 1, 1, length + 1),
            )
            worker.queue.put_nowait((inputs, Event(), future, pin, 0))
        worker.queue.put_nowait(None)
        worker.loop()
    assert batches == expected
    for i, future in enumerate(futures):
        result, _ = future.result(timeout=1)
        assert (result["hidden"] == i).all()
        assert result["talker_present_0_k"].size(2) == requests[i][1] + 1


@pytest.mark.parametrize(
    ("stage_name", "prefix"), [("talker", "talker"), ("acoustic", "mtp")]
)
def test_mixed_length_rows_keep_their_kv_and_mask_the_padding(
    stage_name: str, prefix: str
) -> None:
    # One row still views the private slab of the previous batch, the other is
    # freshly reindexed. No artificial padding may become visible on the next step.
    keys = [f"{prefix}_present_{i}_{kind}" for i in range(2) for kind in ("k", "v")]
    bank = torch.arange(4 * 2 * 2 * 5 * 3).reshape(4, 2, 2, 5, 3).float()
    output = dict(zip(keys, bank.unbind()))
    output[keys[0]].mtp_bank = bank
    views = unpack(output, [2, 4])
    inputs = []
    for i, row in enumerate(views):
        n = (3, 5)[i]
        values = {
            key.replace("_present_", "_past_"): value if i == 0 else value.clone()
            for key, value in row.items()
        }
        if stage_name == "talker":
            values["attention_bias"] = torch.zeros(1, 1, 1, n + 1)
        else:
            values["past_valid"] = torch.ones(1, n, dtype=torch.bool)
            values["past_positions"] = torch.arange(n)[None, :]
        inputs.append(values)
    combined, lengths = pack(stage_name, inputs, 8)
    assert lengths == [3, 5]
    for i, n in enumerate(lengths):
        for key in inputs[i]:
            if "_past_" in key:
                assert torch.equal(combined[key][i : i + 1, :, -n:], inputs[i][key])
                assert not combined[key][i, :, :-n].any()
        if stage_name == "talker":
            assert (combined["attention_bias"][i, ..., : 8 - n] == -1e4).all()
            assert not combined["attention_bias"][i, ..., 8 - n :].any()
        else:
            assert combined["past_valid"][i].sum() == n
            assert not combined["past_valid"][i, : 8 - n].any()
            assert torch.equal(combined["past_positions"][i, -n:], torch.arange(n))
