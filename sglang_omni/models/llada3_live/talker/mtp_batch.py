# SPDX-License-Identifier: Apache-2.0
"""Bounded microbatching of SGLang MTP decode stages."""

import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from sglang_omni.models.llada3_live.talker.checkpoint import (
    MTP_PAST,
    TALKER_PAST,
    signature,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import ReplayableGraph, batch_capture

TensorMap = dict[str, torch.Tensor]


@dataclass
class GraphEntry:
    graph: ReplayableGraph
    inputs: TensorMap
    result: TensorMap
    bank: torch.Tensor
    keys: list[str]


@dataclass
class BatchItem:
    values: TensorMap
    ready: torch.cuda.Event
    result: Future[tuple[TensorMap, torch.cuda.Event]]
    opening: bool
    enqueued_at: float


def pack(
    name: str, rows: list[TensorMap], bucket: int = 0
) -> tuple[TensorMap, list[int]]:
    key = "talker_past_0_k" if name == "talker" else "mtp_past_0_k"
    lengths = [row[key].shape[2] for row in rows]
    if len(rows) == 1 and not bucket:
        return rows[0], lengths
    else:
        pass
    longest = max(bucket, max(lengths))
    merged = {}
    # note (SolarisAdams): Move all layers of one row together. Padding each layer on its own issues hundreds of small device operations per heterogeneous batch.
    if min(lengths) < longest:
        keys = [
            k for k in (TALKER_PAST if name == "talker" else MTP_PAST) if k in rows[0]
        ]
        first = rows[0][keys[0]]
        bank = first.new_empty(
            len(keys), len(rows), first.size(1), longest, first.size(3)
        )
        bank[:, :, :, : longest - min(lengths)].zero_()
        for i, (row, length) in enumerate(zip(rows, lengths)):
            source = getattr(row[keys[0]], "mtp_bank", None)
            if source is None:
                source = torch.stack([row[key] for key in keys])
            else:
                pass
            bank[:, i : i + 1, :, longest - length :].copy_(source)
        merged.update(zip(keys, bank.unbind()))
    else:
        pass
    for key in rows[0]:
        if key in merged:
            continue
        else:
            pass
        values = []
        for row, length in zip(rows, lengths):
            value, missing = row[key], longest - length
            if missing and name == "talker" and key == "attention_bias":
                value = F.pad(value, (missing, 0), value=-1e4)
            elif (
                missing
                and name == "acoustic"
                and key
                in (
                    "past_positions",
                    "past_valid",
                )
            ):
                value = F.pad(value, (missing, 0))
            else:
                pass
            values.append(value)
        merged[key] = torch.cat(values, dim=0)
    return merged, lengths


def unpack(output: TensorMap, lengths: list[int]) -> list[TensorMap]:
    keys = [k for k in output if k.startswith(("talker_present_", "mtp_present_"))]
    slab = getattr(output[keys[0]], "mtp_bank", None) if keys else None
    rows = []
    for i, length in enumerate(lengths):
        row = {key: value[i : i + 1] for key, value in output.items()}
        if slab is not None:
            # note (SolarisAdams): Each session can outlive the graph replay and every other row in the batch.
            bank = slab[:, i : i + 1, :, -(length + 1) :].clone(
                memory_format=torch.contiguous_format
            )
            row.update(zip(keys, bank.unbind(), strict=True))
            row[keys[0]].mtp_bank = bank
        else:
            for key in keys:
                row[key] = row[key][:, :, -(length + 1) :, :]
        rows.append(row)
    return rows


class BatchStage:
    def __init__(self, name: str, module: nn.Module, capacity: int) -> None:
        self.name, self.module = name, module
        self.inputs, self.outputs = signature(name)
        self.entries: dict[tuple[int, int], GraphEntry] = {}
        self.max_batch = min(4, capacity)
        self.queue: queue.Queue[BatchItem | None] = queue.Queue(maxsize=capacity)
        self.buckets: tuple[int, ...] = ()
        self.closed = False
        self.compact = False
        self.warm_inputs: TensorMap | None = None
        self.opening_batch = min(capacity, 8)
        self.past_key = "talker_past_0_k" if name == "talker" else "mtp_past_0_k"
        self.device = torch.cuda.current_device()
        self.thread = threading.Thread(
            target=self.loop, daemon=True, name=f"mtp-batch-{name}"
        )
        self.thread.start()

    def execute(self, values: TensorMap) -> TensorMap:
        result = self.module(*(values[key] for key in self.inputs))
        return dict(zip(self.outputs, result, strict=True))

    def replay(self, values: TensorMap) -> TensorMap:
        cache = values[self.past_key]
        key = (cache.size(0), cache.size(2))
        entry = self.entries.get(key)
        if entry is None:
            return self.execute(values)
        else:
            pass
        torch._foreach_copy_(  # noqa: leading-underscore
            list(entry.inputs.values()), [values[k] for k in entry.inputs]
        )
        entry.graph.replay()
        # note (SolarisAdams): The serial batch worker copies only live KV rows before its next replay.
        out = {k: v.clone() for k, v in entry.result.items()}
        bank = entry.bank
        out.update(zip(entry.keys, bank.unbind()))
        out[entry.keys[0]].mtp_bank = bank
        return out

    def run(self, values: TensorMap) -> TensorMap:
        pin = values[self.past_key].shape[2] < 64
        if self.name == "talker" and values["input_embeds"].shape[1] != 1:
            return self.execute(values)
        else:
            pass
        if self.closed:
            raise RuntimeError("MTP batch scheduler is closed")
        else:
            pass
        ready = torch.cuda.Event()
        ready.record()
        future: Future[tuple[TensorMap, torch.cuda.Event]] = Future()
        # note (SolarisAdams): All buckets use the same sample to build shape-specific graphs.
        if pin and not self.buckets and self.warm_inputs is None:
            self.warm_inputs = values
        else:
            pass
        self.queue.put_nowait(
            BatchItem(values, ready, future, pin, time.perf_counter())
        )
        output, complete = future.result()
        torch.cuda.current_stream().wait_event(complete)
        return output

    @torch.inference_mode()
    def loop(self) -> None:
        torch.cuda.set_device(self.device)
        pending = None
        while True:
            first = pending if pending is not None else self.queue.get()
            pending = None
            if first is None:
                return
            else:
                pass
            jobs = [first]
            # note (SolarisAdams): Bound collection by the arrival of the oldest queued frame.
            # note (SolarisAdams): Once the queue is backlogged, dispatch immediately.
            end = first.enqueued_at + 0.001
            limit = self.max_batch
            # note (SolarisAdams): Only short opening rows have captures above the steady batch cap.
            if (
                self.buckets
                and first.opening
                and first.values[self.past_key].size(2) <= self.buckets[0]
            ):
                limit = self.opening_batch
            else:
                pass
            while len(jobs) < limit:
                try:
                    timeout = max(0, end - time.perf_counter())
                    # note (SolarisAdams): Give a simultaneous second group a brief chance to join without holding a full four-way call for the entire window.
                    if len(jobs) == self.max_batch:
                        timeout = min(timeout, 0.00035)
                    else:
                        pass
                    job = self.queue.get(timeout=timeout)
                except queue.Empty:
                    break
                if job is None:
                    self.queue.put_nowait(None)
                    break
                else:
                    pass
                if limit > self.max_batch and (
                    not job.opening
                    or job.values[self.past_key].size(2) > self.buckets[0]
                ):
                    if len(jobs) >= self.max_batch:
                        pending = job  # Preserve FIFO order and the original deadline.
                        break
                    else:
                        pass
                    limit = self.max_batch
                else:
                    pass
                jobs.append(job)
            try:
                for job in jobs:
                    torch.cuda.current_stream().wait_event(job.ready)
                inputs = [job.values for job in jobs]
                bucket = 0
                if self.buckets:
                    length = max(row[self.past_key].shape[2] for row in inputs)
                    bucket = next((b for b in self.buckets if b >= length), 0)
                else:
                    pass
                values, lengths = pack(self.name, inputs, bucket)
                if self.compact and bucket and len(jobs) < self.max_batch:
                    # note (SolarisAdams): The unused row is independent and unpack only returns real requests.
                    values = {
                        key: value.expand(self.max_batch, *value.shape[1:])
                        for key, value in values.items()
                    }
                else:
                    pass
                output = self.replay(values)
                rows = unpack(output, lengths)
                complete = torch.cuda.Event()
                complete.record()
                for job, row in zip(jobs, rows):
                    job.result.set_result((row, complete))
            except Exception as error:
                for job in jobs:
                    job.result.set_exception(error)

    @torch.inference_mode()
    def warm(self, compact: bool = False) -> None:
        if not self.warm_inputs:
            raise RuntimeError("Run prefix and first-frame warmup before graph capture")
        else:
            pass
        sample = self.warm_inputs
        self.compact = compact
        if compact:
            # note (SolarisAdams): Capture a single batch width per length on memory-constrained devices.
            self.max_batch = self.opening_batch = min(2, self.max_batch)
            sizes = [self.max_batch]
            buckets = (128, 448)
        else:
            sizes = range(1, self.opening_batch + 1)
            buckets = (64, 192, 384, 512)
        device = sample[self.past_key].device
        backend = current_platform.get_device_graph_backend(device)
        if backend is None:
            raise RuntimeError(f"No graph backend for {device}")
        else:
            pass
        # note (SolarisAdams): Replays are serialized within one stage. Concurrent stages must use separate pools.
        with batch_capture(
            backend, device=device, reclaim_memory=True, freeze_gc=False
        ) as batch:
            for size in sizes:
                for bucket in buckets if size <= self.max_batch else buckets[:1]:
                    data, _ = pack(self.name, [sample] * size, bucket)
                    inputs = {
                        key: data[key].contiguous().clone() for key in self.inputs
                    }
                    self.execute(inputs)
                    self.execute(inputs)
                    with batch.capture() as graph:
                        result = self.execute(inputs)
                        keys = [
                            k
                            for k in result
                            if k.startswith(("talker_present_", "mtp_present_"))
                        ]
                        bank = torch.stack([result.pop(k) for k in keys])
                    self.entries[size, bucket] = GraphEntry(
                        graph, inputs, result, bank, keys
                    )
        torch.cuda.synchronize()
        self.warm_inputs = None
        self.buckets = buckets

    def stop(self) -> None:
        self.closed = True
        self.queue.put(None)
        self.thread.join()
