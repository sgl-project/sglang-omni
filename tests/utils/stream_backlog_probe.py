# SPDX-License-Identifier: Apache-2.0
"""Measure the stream backlog a consumer stage holds, over real stage processes on CPU.

Run from the repository root: python -m tests.utils.stream_backlog_probe --runtime-dir /tmp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from tests.unit_test.fixtures.stream_backlog import (
    StreamBacklogReport,
    measure_stream_backlog,
    stream_backlog_pipeline,
)

SWEEP_NAMES = ("chunks", "concurrency", "rate", "chunk_size", "limit")
RUN_TIMEOUT_S = 300.0


@dataclass(frozen=True, kw_only=True)
class ProbeCase:
    """One run: a stalled consumer takes nothing until every stream ends, a paced one serves a chunk per service interval."""

    sweep: str
    is_same_process: bool
    concurrent_requests: int
    chunks_per_request: int
    chunk_bytes: int
    step_interval_ms: float
    chunk_service_ms: float
    is_consumer_stalled: bool
    max_unconsumed_chunks: int = 0


def stalled_case(
    sweep: str,
    *,
    is_same_process: bool,
    concurrent_requests: int = 4,
    chunks_per_request: int = 500,
    chunk_bytes: int = 1024,
) -> ProbeCase:
    return ProbeCase(
        sweep=sweep,
        is_same_process=is_same_process,
        concurrent_requests=concurrent_requests,
        chunks_per_request=chunks_per_request,
        chunk_bytes=chunk_bytes,
        step_interval_ms=0.0,
        chunk_service_ms=0.0,
        is_consumer_stalled=True,
    )


def sweep_cases(sweep: str) -> list[ProbeCase]:
    cases: list[ProbeCase] = []
    for is_same_process in (True, False):
        if sweep == "chunks":
            cases.extend(
                stalled_case(
                    sweep,
                    is_same_process=is_same_process,
                    chunks_per_request=chunks_per_request,
                )
                for chunks_per_request in (250, 500, 1000, 2000)
            )
        elif sweep == "concurrency":
            cases.extend(
                stalled_case(
                    sweep,
                    is_same_process=is_same_process,
                    concurrent_requests=concurrent_requests,
                )
                for concurrent_requests in (1, 4, 16, 64)
            )
        elif sweep == "chunk_size":
            cases.extend(
                stalled_case(
                    sweep,
                    is_same_process=is_same_process,
                    chunks_per_request=250,
                    chunk_bytes=chunk_bytes,
                )
                for chunk_bytes in (64, 1024, 16 * 1024, 64 * 1024, 1024 * 1024)
            )
        elif sweep == "limit":
            # The producer emits as fast as it can and the consumer serves about 500 chunks/s; 0 is no limit.
            cases.extend(
                ProbeCase(
                    sweep=sweep,
                    is_same_process=is_same_process,
                    concurrent_requests=4,
                    chunks_per_request=500,
                    chunk_bytes=chunk_bytes,
                    step_interval_ms=0.0,
                    chunk_service_ms=2.0,
                    is_consumer_stalled=False,
                    max_unconsumed_chunks=max_unconsumed_chunks,
                )
                for chunk_bytes in (1024, 64 * 1024)
                for max_unconsumed_chunks in (0, 16, 64, 256)
            )
        else:
            # Four requests on a 4 ms step emit about 1000 chunks/s; the service interval sets the consumer's rate.
            cases.extend(
                ProbeCase(
                    sweep=sweep,
                    is_same_process=is_same_process,
                    concurrent_requests=4,
                    chunks_per_request=500,
                    chunk_bytes=1024,
                    step_interval_ms=4.0,
                    chunk_service_ms=chunk_service_ms,
                    is_consumer_stalled=False,
                )
                for chunk_service_ms in (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
            )
    return cases


async def run_case(case: ProbeCase, runtime_dir: str) -> StreamBacklogReport:
    with tempfile.TemporaryDirectory(dir=runtime_dir) as base_path:
        return await measure_stream_backlog(
            stream_backlog_pipeline(
                base_path=base_path,
                is_same_process=case.is_same_process,
                concurrent_requests=case.concurrent_requests,
                chunk_bytes=case.chunk_bytes,
                chunks_per_request=case.chunks_per_request,
                step_interval_s=case.step_interval_ms / 1000.0,
                chunk_service_s=case.chunk_service_ms / 1000.0,
                should_consumer_await_stream_end=case.is_consumer_stalled,
                max_unconsumed_chunks=case.max_unconsumed_chunks,
            ),
            concurrent_requests=case.concurrent_requests,
            timeout_s=RUN_TIMEOUT_S,
        )


def table_row(case: ProbeCase, report: StreamBacklogReport) -> str:
    total_chunks = case.concurrent_requests * case.chunks_per_request
    produced_per_s = total_chunks / report["emit_seconds"]
    if case.is_consumer_stalled:
        consumer_rate = "stalled"
        predicted_peak = total_chunks
    else:
        # The service time leaves out the scheduler loop's own time per chunk, so this is the consumer's rate ceiling.
        served_per_s = report["consumed_chunks"] / report["service_seconds"]
        consumer_rate = f"{served_per_s:.0f}"
        predicted_peak = round(
            total_chunks * max(0.0, 1.0 - served_per_s / produced_per_s)
        )
    if case.max_unconsumed_chunks:
        # A step that starts one chunk under the limit adds one chunk per request.
        predicted_peak = case.max_unconsumed_chunks - 1 + case.concurrent_requests
    else:
        pass
    if case.is_same_process:
        transport = "local_object"
    else:
        transport = report["traced_read_transports"]
    return (
        f"| {transport} | {case.concurrent_requests} | {case.chunks_per_request} "
        f"| {case.chunk_bytes} | {case.max_unconsumed_chunks or 'none'} "
        f"| {produced_per_s:.0f} | {consumer_rate} "
        f"| {report['peak_queued_chunks']} | {predicted_peak} "
        f"| {report['peak_queued_bytes'] / 2**20:.2f} "
        f"| {report['resident_growth_bytes'] / 2**20:.2f} "
        f"| {report['producer_peak_outbox_messages']} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", choices=("all", *SWEEP_NAMES), default="all")
    parser.add_argument(
        "--runtime-dir",
        default=tempfile.gettempdir(),
        help="Parent of each run's IPC socket directory; pass /tmp on macOS, whose default temporary directory is too long for a socket path.",
    )
    parser.add_argument("--output", type=Path, help="Write every run as JSON here.")
    arguments = parser.parse_args()
    # The stage processes inherit this, so the consumer reports the transport its stage read from.
    os.environ["SGLANG_OMNI_COMM_TRACE"] = "1"
    sweeps = SWEEP_NAMES if arguments.sweep == "all" else (arguments.sweep,)
    runs: list[dict[str, str | int | float | bool]] = []
    for sweep in sweeps:
        print(f"\n### {sweep}\n")
        print(
            "| transport | requests | chunks/request | chunk bytes | limit | produced chunks/s "
            "| consumer chunks/s | peak queued chunks | predicted peak "
            "| peak queued MiB | consumer RSS growth MiB | producer peak outbox |"
        )
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for case in sweep_cases(sweep):
            report = asyncio.run(run_case(case, arguments.runtime_dir))
            print(table_row(case, report), flush=True)
            runs.append({**asdict(case), **report})
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(runs, indent=2))
    else:
        pass


if __name__ == "__main__":
    main()
