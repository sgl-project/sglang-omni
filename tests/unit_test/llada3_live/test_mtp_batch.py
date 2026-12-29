"""Batch isolation, scheduler failures and captured shape contracts."""

import concurrent.futures
import queue
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.mtp_batch import BatchStage, pack, unpack


class Stage:
    def __init__(self):
        self.entries = {}
        self.control = [True]

    def run(self, values, **kwargs):
        if self.control[0]:
            self.control[0] = False
            raise RuntimeError("injected stage failure")
        past = values["talker_past_0_k"]
        return dict(
            hidden=values["input_embeds"].clone(),
            talker_present_0_k=torch.cat(
                (past, past.new_ones(past.shape[0], 1, 1, 1)), 2
            ),
        )


stage = Stage()


class Event:
    def record(self):
        pass


stream = SimpleNamespace(wait_event=lambda event: None)
with (
    patch("torch.cuda.Event", Event),
    patch("torch.cuda.current_stream", return_value=stream),
):
    adapter = BatchStage("talker", stage, 4, 100, 8)
    rows = [
        dict(
            input_embeds=torch.full((1, 1, 2), float(i + 1)),
            talker_past_0_k=torch.full((1, 1, i + 1, 1), float(i + 1)),
            attention_bias=torch.zeros(1, 1, 1, i + 2),
        )
        for i in range(4)
    ]
    for failure in (True, False):
        barrier = threading.Barrier(4)

        def call(i):
            barrier.wait(timeout=3)
            return adapter.run(rows[i])

        with concurrent.futures.ThreadPoolExecutor(4) as executor:
            futures = [executor.submit(call, i) for i in range(4)]
            for i, future in enumerate(futures):
                if failure:
                    try:
                        future.result(timeout=5)
                        raise AssertionError("Expected the batch failure")
                    except RuntimeError as error:
                        assert "injected" in str(error)
                else:
                    result = future.result(timeout=5)
                    assert (result["hidden"] == i + 1).all()
                    assert result["talker_present_0_k"].shape[2] == i + 2
                    assert (result["talker_present_0_k"][:, :, :-1] == i + 1).all()
    assert adapter.counts[4] == 2
    assert adapter.failures == 1
    adapter.stop()
    assert not adapter.thread.is_alive()
    try:
        adapter.run(rows[0])
        raise AssertionError("Closed scheduler accepted work")
    except RuntimeError as error:
        assert "closed" in str(error)

# Large opening batches only capture the shortest KV bucket.
adapter = BatchStage("talker", stage, 4, 0, 8)
adapter.warm_inputs = rows[:1]
captured = []
try:

    def capture(values, pin=False):
        assert pin
        captured.append(values["talker_past_0_k"].shape)

    with patch.object(stage, "run", capture), patch("torch.cuda.synchronize"):
        adapter.warm()
    assert adapter.warm_inputs is None
    assert adapter.buckets == (64, 192, 384, 512)
    assert [(shape[0], shape[2]) for shape in captured] == [
        (size, bucket) for size in range(1, 5) for bucket in adapter.buckets
    ] + [(size, 64) for size in range(5, 9)]
finally:
    adapter.stop()


def check_dispatch(requests, expected):
    """Exercise a preloaded FIFO without depending on worker thread timing."""
    batches = []
    futures = []

    def run(values, **kwargs):
        batches.append(tuple(values["talker_past_0_k"].shape[::2]))
        return stage.run(values, **kwargs)

    with (
        patch.object(threading.Thread, "start"),
        patch("torch.cuda.Event", Event),
        patch("torch.cuda.current_stream", return_value=stream),
    ):
        executor = SimpleNamespace(run=run, entries={}, inputs=[])
        worker = BatchStage("talker", executor, 4, 0, 8)
        worker.queue = queue.Queue()  # Allow one extra slot for the stop sentinel.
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


short, long, steady = (True, 64), (True, 65), (False, 32)
check_dispatch([short] * 8, [(8, 64)])
check_dispatch([steady] * 8, [(4, 64), (4, 64)])
check_dispatch([short] * 5 + [long, short, short], [(5, 64), (3, 192)])
check_dispatch([short] * 4 + [steady] * 4, [(4, 64), (4, 64)])
check_dispatch([short, steady] + [short] * 6, [(4, 64), (4, 64)])

# Mixed-length KV, including the steady-state private slab and a fresh
# reindexed row. No artificial padding may become visible on the next step.
for stage_name, prefix in (("talker", "talker"), ("acoustic", "mtp")):
    keys = [f"{prefix}_present_{i}_{kind}" for i in range(2) for kind in ("k", "v")]
    bank = torch.arange(4 * 2 * 2 * 5 * 3).reshape(4, 2, 2, 5, 3).float()
    output = dict(zip(keys, bank.unbind()))
    output[keys[0]]._mtp_bank = bank
    views = unpack(output, [2, 4])
    inputs = []
    for i, row in enumerate(views):
        n = (3, 5)[i]
        values = {
            k.replace("_present_", "_past_"): v if i == 0 else v.clone()
            for k, v in row.items()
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
        for k in inputs[i]:
            if "_past_" in k:
                assert torch.equal(combined[k][i : i + 1, :, -n:], inputs[i][k])
                assert not combined[k][i, :, :-n].any()
        if stage_name == "talker":
            assert (combined["attention_bias"][i, ..., : 8 - n] == -1e4).all()
            assert not combined["attention_bias"][i, ..., 8 - n :].any()
        else:
            assert combined["past_valid"][i].sum() == n
            assert not combined["past_valid"][i, : 8 - n].any()
            assert torch.equal(combined["past_positions"][i, -n:], torch.arange(n))
