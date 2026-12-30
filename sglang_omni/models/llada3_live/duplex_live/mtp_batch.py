"""Bounded microbatching of SGLang MTP decode stages."""

import collections
import concurrent.futures
import queue
import threading
import time

import torch
import torch.nn.functional as F


def pack(name, rows, bucket=0):
    key = "talker_past_0_k" if name == "talker" else "mtp_past_0_k"
    lengths = [row[key].shape[2] for row in rows]
    if len(rows) == 1 and not bucket:
        return rows[0], lengths
    else:
        pass
    longest = max(bucket, max(lengths))
    merged = {}
    # Move all layers of one row together. Padding each layer on its own
    # issues hundreds of small device operations per heterogeneous batch.
    if min(lengths) < longest:
        keys = [key for key in rows[0] if key.startswith(("talker_past_", "mtp_past_"))]
        keys.sort(key=lambda key: (int(key.split("_")[-2]), key[-1]))
        first = rows[0][keys[0]]
        bank = first.new_empty(
            len(keys), len(rows), first.size(1), longest, first.size(3)
        )
        bank[:, :, :, : longest - min(lengths)].zero_()
        for i, (row, length) in enumerate(zip(rows, lengths)):
            source = getattr(row[keys[0]], "_mtp_bank", None)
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


def unpack(output, lengths):
    # Graph replay returns a private slab shared by the rows of this batch.
    # Keep only the unpadded session view. Compaction gathers into a new slab.
    keys = [k for k in output if k.startswith(("talker_present_", "mtp_present_"))]
    slab = getattr(output[keys[0]], "_mtp_bank", None) if keys else None
    rows = []
    for i, length in enumerate(lengths):
        row = {}
        for key, value in output.items():
            value = value[i : i + 1]
            if key.startswith(("talker_present_", "mtp_present_")):
                value = value[:, :, -(length + 1) :, :]
            else:
                pass
            row[key] = value
        if slab is not None:
            row[keys[0]]._mtp_bank = slab[:, i : i + 1, :, -(length + 1) :]
        else:
            pass
        rows.append(row)
    return rows


class BatchStage:
    def __init__(self, name, stage, max_batch, wait_ms, capacity):
        self.name, self.stage = name, stage
        self.max_batch, self.wait_s = max_batch, wait_ms / 1000
        self.queue = queue.Queue(maxsize=capacity)
        self.buckets = ()
        self.steady_batches = 0
        self.closed = False
        self.counts = collections.Counter()
        self.failures = 0
        self.wait_ms = self.pack_ms = self.unpack_ms = 0.0
        self.warm_inputs = []
        self.opening_batch = min(capacity, 8)
        self.past_key = "talker_past_0_k" if name == "talker" else "mtp_past_0_k"
        self.opening_rows = self.opening_graph_rows = 0
        self.thread = threading.Thread(
            target=self.loop, daemon=True, name=f"mtp-batch-{name}"
        )
        self.thread.start()

    def run(self, values, pin=False):
        if self.name == "talker" and values["input_embeds"].shape[1] != 1:
            return self.stage.execute(values, pin=pin)
        else:
            pass
        if self.closed:
            raise RuntimeError("MTP batch scheduler is closed")
        else:
            pass
        ready = torch.cuda.Event()
        ready.record()
        future = concurrent.futures.Future()
        # All buckets use the same sample to build shape-specific graphs.
        if pin and self.warm_inputs is not None and not self.warm_inputs:
            self.warm_inputs.append(values)
        else:
            pass
        self.queue.put_nowait((values, ready, future, pin, time.perf_counter()))
        output, complete = future.result()
        torch.cuda.current_stream().wait_event(complete)
        return output

    @torch.inference_mode()
    def loop(self):
        pending = None
        while True:
            first = pending if pending is not None else self.queue.get()
            pending = None
            if first is None:
                return
            else:
                pass
            jobs = [first]
            # Bound collection by the arrival of the oldest queued frame.
            # Once the queue is backlogged, dispatch immediately.
            end = first[4] + (min(0.002, self.wait_s) if first[3] else self.wait_s)
            limit = self.max_batch
            # Only short opening rows have captures above the steady batch cap.
            if (
                self.buckets
                and first[3]
                and first[0][self.past_key].size(2) <= self.buckets[0]
            ):
                limit = self.opening_batch
            else:
                pass
            while len(jobs) < limit:
                try:
                    timeout = max(0, end - time.perf_counter())
                    # Give a simultaneous second group a brief chance to join
                    # without holding a full four-way call for the entire window.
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
                    not job[3] or job[0][self.past_key].size(2) > self.buckets[0]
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
                for _, ready, *_ in jobs:
                    torch.cuda.current_stream().wait_event(ready)
                self.counts[len(jobs)] += 1
                self.wait_ms += sum((time.perf_counter() - j[4]) * 1000 for j in jobs)
                began = time.perf_counter()
                inputs = [j[0] for j in jobs]
                opening = sum(job[3] for job in jobs)
                bucket = 0
                if self.buckets:
                    length = max(row[self.past_key].shape[2] for row in inputs)
                    bucket = next((b for b in self.buckets if b >= length), 0)
                    self.steady_batches += int(bool(bucket))
                else:
                    pass
                values, lengths = pack(self.name, inputs, bucket)
                self.pack_ms += (time.perf_counter() - began) * 1000
                stage = self.stage
                # The executor replays captured shapes automatically. Never
                # capture on live traffic, including mixed-length batches.
                if opening and self.warm_inputs is None:
                    key = tuple((n, tuple(values[n].shape)) for n in stage.inputs)
                    self.opening_rows += opening
                    if stage.entries.get(key, {}).get("graph") is not None:
                        self.opening_graph_rows += opening
                    else:
                        pass
                else:
                    pass
                output = stage.run(values, pin=False)
                began = time.perf_counter()
                rows = unpack(output, lengths)
                self.unpack_ms += (time.perf_counter() - began) * 1000
                complete = torch.cuda.Event()
                complete.record()
                for job, row in zip(jobs, rows):
                    job[2].set_result((row, complete))
            except Exception as error:
                self.failures += 1
                for job in jobs:
                    job[2].set_exception(error)

    def warm(self):
        if not self.warm_inputs:
            raise RuntimeError("Run prefix and first-frame warmup before graph capture")
        else:
            pass
        sample = self.warm_inputs[0]
        buckets = (64, 192, 384, 512)
        for size in range(1, self.opening_batch + 1):
            for bucket in buckets if size <= self.max_batch else buckets[:1]:
                data, _ = pack(self.name, [sample] * size, bucket)
                self.stage.run(data, pin=True)
        torch.cuda.synchronize()
        self.warm_inputs = None
        self.buckets = buckets

    def health(self):
        batches = sum(self.counts.values())
        rows = sum(k * v for k, v in self.counts.items())
        return dict(
            batch_sizes=dict(self.counts),
            opening_rows=self.opening_rows,
            steady_batches=self.steady_batches,
            opening_graph_rows=self.opening_graph_rows,
            mean_queue_wait_ms=self.wait_ms / max(1, rows),
            pack_ms_per_batch=self.pack_ms / max(1, batches),
            unpack_ms_per_batch=self.unpack_ms / max(1, batches),
            failures=self.failures,
            queued=self.queue.qsize(),
            cuda_graphs=len(self.stage.entries),
        )

    def stop(self):
        self.closed = True
        self.queue.put(None)
        self.thread.join()
