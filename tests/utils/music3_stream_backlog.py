# SPDX-License-Identifier: Apache-2.0
"""Drive a MiniMax Music 3 server and rebuild its AR to dit_dav backlog from the server log.

    python -m tests.utils.music3_stream_backlog load --requests 16 --max-new-tokens 3000 --lyric-repeats 4 > load.jsonl
    python -m tests.utils.music3_stream_backlog load --requests 16 --max-new-tokens 3000 --lyric-repeats 4 --cancel-requests 8 --cancel-after-s 60 > load.jsonl
    python -m tests.utils.music3_stream_backlog analyze server.log gpu.csv

The server must run with SGLANG_OMNI_COMM_TRACE=1, and gpu.csv is the output of
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 500.

analyze summarizes one load. server.log is that load's part of the server log, and
gpu.csv holds only the samples taken around that load: the memory before the load is
its first sample and the maximum is its largest, so start the sampler just before the
load and stop it just after.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

CAPTION = "An upbeat indie pop song with bright electric guitars, a driving bass line, steady drums at 120 BPM and warm layered vocals"
LYRICS = """[Verse]
Morning light across the harbor, engines humming low
Every window on the hillside catches morning glow
Count the boats along the water, count the miles to go
Pack the map and leave the anchor, follow where winds blow
[Chorus]
We keep on rolling, rolling through the day
Nothing in the mirror, nothing in the way
Sing it to the skyline, sing it to the bay
We keep on rolling, rolling all the way
[Verse]
Paper cups and radio static, laughter in the car
Every sign along the highway tells us where we are
Chase the evening down the valley, find the brightest star
Hold the wheel and hum the chorus, home is never far
[Bridge]
Slow it down and breathe the night air in
Turn it up and let the song begin
"""
LOG_STAMP = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3})"
WINDOW_EMITTED = re.compile(
    LOG_STAMP + r" .*MiniMax Music 3 AR emitted request=\S+ chunk=\d+ frames=(\d+)"
)
WINDOW_STARTED = re.compile(
    LOG_STAMP + r" .*MiniMax Music 3 acoustic chunk request=\S+ idx=\d+ frames=(\d+)"
)
COMM_TRACE = re.compile(r"COMM_TRACE (\{.*\})")
SCHEDULER_WAIT = re.compile(
    r"resumed after waiting ([\d.]+)s for its stream consumers: total_wait=[\d.]+s peak_unconsumed_chunks=\{.*'dit_dav': (\d+)"
)
ACOUSTIC_STAGE = "dit_dav"
BYTES_PER_GIB = 2**30


@dataclass(frozen=True, kw_only=True)
class LoadOptions:
    port: int
    max_new_tokens: int
    lyric_repeats: int
    seed_base: int
    timeout_s: float
    save_dir: Path | None
    cancel_requests: int
    cancel_after_s: float


@dataclass(frozen=True, kw_only=True)
class RequestRecord:
    index: int
    started_s: float
    seconds: float
    status: int
    response_bytes: int
    response_sha256: str
    error: str


@dataclass(frozen=True, kw_only=True)
class WindowEvent:
    """An AR window leaving the AR stage, or the acoustic stage starting on one."""

    time_s: float
    is_emitted: bool
    frames: int


@dataclass(frozen=True, kw_only=True)
class BacklogSummary:
    windows_emitted: int
    windows_started: int
    emit_seconds: float
    emitted_windows_per_s: float
    started_windows_per_s: float
    peak_waiting_windows: int
    peak_waiting_gib: float
    peak_at_s: float
    window_bytes: int
    sent_transports: list[str]
    gpu_used_mib_before_load: int
    gpu_used_mib_max: int
    out_of_memory_lines: int
    aborted_requests: int
    scheduler_waits: int
    scheduler_wait_seconds: float
    peak_unconsumed_chunks: int


def send_request(index: int, options: LoadOptions) -> RequestRecord:
    """Ask for one song; the record keeps the status and the start of any error body."""
    body = {
        "model": "MiniMaxAI/MiniMax-Music3",
        "input": LYRICS * options.lyric_repeats,
        "instructions": CAPTION,
        "seed": options.seed_base + index,
        "max_new_tokens": options.max_new_tokens,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{options.port}/v1/audio/speech",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started_s = time.time()
    # A request to cancel gives up early; closing its connection is what makes the server abort it.
    timeout_s = (
        options.cancel_after_s if index < options.cancel_requests else options.timeout_s
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status, payload = response.status, response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        try:
            payload = error.read()
        except (OSError, http.client.HTTPException) as read_error:
            payload = repr(read_error).encode()
    except (OSError, http.client.HTTPException) as error:
        # A response cut short raises IncompleteRead, which is not an OSError; unrecorded, its request would vanish from the load's output.
        status, payload = -1, repr(error).encode()
    if options.save_dir is not None and status == 200:
        (options.save_dir / f"seed{options.seed_base + index}.wav").write_bytes(payload)
    else:
        pass
    return RequestRecord(
        index=index,
        started_s=started_s,
        seconds=round(time.time() - started_s, 3),
        status=status,
        response_bytes=len(payload),
        response_sha256=hashlib.sha256(payload).hexdigest(),
        error="" if status == 200 else payload[:400].decode(errors="replace"),
    )


def run_load(requests: int, options: LoadOptions) -> None:
    """Send every request at once and print one JSON record as each ends.

    Raises if a request left no record, so a load whose output is short of a request never exits as a success.
    """
    print_lock = threading.Lock()
    recorded_indexes: set[int] = set()

    def send_and_print(index: int) -> None:
        record = send_request(index, options)
        with print_lock:
            print(json.dumps(asdict(record)), flush=True)
            recorded_indexes.add(index)

    threads = [
        threading.Thread(target=send_and_print, args=(index,))
        for index in range(requests)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    unrecorded_indexes = sorted(set(range(requests)) - recorded_indexes)
    if unrecorded_indexes:
        raise RuntimeError(
            f"{len(unrecorded_indexes)} of {requests} requests left no record: {unrecorded_indexes}"
        )
    else:
        pass


def log_seconds(stamp: str) -> float:
    return datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f").timestamp()


def read_gpu_samples(gpu_csv: Path) -> list[tuple[float, int]]:
    """Sample time and used MiB; nvidia-smi rows that do not parse are skipped."""
    samples: list[tuple[float, int]] = []
    with gpu_csv.open() as rows:
        for row in csv.reader(rows):
            try:
                sampled_s = datetime.strptime(
                    row[0].strip(), "%Y/%m/%d %H:%M:%S.%f"
                ).timestamp()
                samples.append((sampled_s, int(row[1])))
            except (ValueError, IndexError):
                continue
    return samples


def summarize(
    server_log: Path, gpu_csv: Path, series_csv: Path | None
) -> BacklogSummary:
    events: list[WindowEvent] = []
    window_bytes = 0
    sent_transports: set[str] = set()
    out_of_memory_lines = 0
    aborted_requests = 0
    scheduler_waits = 0
    scheduler_wait_seconds = 0.0
    peak_unconsumed_chunks = 0
    with server_log.open(errors="replace") as lines:
        for line in lines:
            if "CUDA out of memory" in line:
                out_of_memory_lines += 1
            elif "Coordinator aborted req=" in line:
                aborted_requests += 1
            else:
                pass
            emitted = WINDOW_EMITTED.search(line)
            started = WINDOW_STARTED.search(line)
            trace = COMM_TRACE.search(line)
            waited = SCHEDULER_WAIT.search(line)
            if waited is not None:
                scheduler_waits += 1
                scheduler_wait_seconds += float(waited.group(1))
                # The peak is the producer's own count since the server started.
                peak_unconsumed_chunks = int(waited.group(2))
            elif emitted is not None:
                events.append(
                    WindowEvent(
                        time_s=log_seconds(emitted.group(1)),
                        is_emitted=True,
                        frames=int(emitted.group(2)),
                    )
                )
            elif started is not None:
                events.append(
                    WindowEvent(
                        time_s=log_seconds(started.group(1)),
                        is_emitted=False,
                        frames=int(started.group(2)),
                    )
                )
            elif trace is not None:
                record = json.loads(trace.group(1))
                if (
                    record["event"] == "comm_stream_send"
                    and record["to_stage"] == ACOUSTIC_STAGE
                ):
                    window_bytes = max(window_bytes, int(record["bytes"]))
                    sent_transports.add(record["transport"])
                else:
                    pass
            else:
                pass
    if not events:
        raise ValueError(f"{server_log} holds no AR window events")
    else:
        pass
    events.sort(key=lambda event: event.time_s)
    gpu_samples = read_gpu_samples(gpu_csv)
    first_s = events[0].time_s
    bytes_per_frame = window_bytes / max(
        event.frames for event in events if event.is_emitted
    )

    emitted_count = started_count = waiting_frames = 0
    peak_windows = peak_frames = 0
    peak_s = last_emit_s = first_start_s = last_start_s = first_s
    series_rows: list[str] = [
        "t_s,emitted,started,waiting_windows,waiting_gib,gpu_used_mib"
    ]
    for event in events:
        if event.is_emitted:
            emitted_count += 1
            waiting_frames += event.frames
            last_emit_s = event.time_s
        else:
            if started_count == 0:
                first_start_s = event.time_s
            else:
                pass
            started_count += 1
            waiting_frames -= event.frames
            last_start_s = event.time_s
        waiting_windows = emitted_count - started_count
        if waiting_windows > peak_windows:
            peak_windows, peak_s = waiting_windows, event.time_s
        else:
            pass
        # A request's last window is shorter, so the most frames can wait at another moment than the most windows.
        peak_frames = max(peak_frames, waiting_frames)
        gpu_used_mib = min(
            gpu_samples, key=lambda sample: abs(sample[0] - event.time_s)
        )[1]
        series_rows.append(
            f"{event.time_s - first_s:.3f},{emitted_count},{started_count},{waiting_windows},"
            f"{waiting_frames * bytes_per_frame / BYTES_PER_GIB:.3f},{gpu_used_mib}"
        )
    if series_csv is not None:
        series_csv.write_text("\n".join(series_rows) + "\n")
    else:
        pass
    emit_seconds = max(last_emit_s - first_s, 1e-9)
    return BacklogSummary(
        windows_emitted=emitted_count,
        windows_started=started_count,
        emit_seconds=round(emit_seconds, 1),
        emitted_windows_per_s=round(emitted_count / emit_seconds, 3),
        started_windows_per_s=round(
            max(started_count - 1, 0) / max(last_start_s - first_start_s, 1e-9), 3
        ),
        peak_waiting_windows=peak_windows,
        peak_waiting_gib=round(peak_frames * bytes_per_frame / BYTES_PER_GIB, 3),
        peak_at_s=round(peak_s - first_s, 1),
        window_bytes=window_bytes,
        sent_transports=sorted(sent_transports),
        gpu_used_mib_before_load=gpu_samples[0][1],
        gpu_used_mib_max=max(used_mib for _, used_mib in gpu_samples),
        out_of_memory_lines=out_of_memory_lines,
        aborted_requests=aborted_requests,
        scheduler_waits=scheduler_waits,
        scheduler_wait_seconds=round(scheduler_wait_seconds, 2),
        peak_unconsumed_chunks=peak_unconsumed_chunks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    load = commands.add_parser("load", help="send concurrent song requests")
    load.add_argument("--requests", type=int, required=True)
    load.add_argument("--max-new-tokens", type=int, required=True)
    load.add_argument("--lyric-repeats", type=int, default=1)
    load.add_argument("--seed-base", type=int, default=1000)
    load.add_argument("--timeout-s", type=float, default=7200.0)
    load.add_argument("--port", type=int, default=8000)
    load.add_argument("--save-dir", type=Path, help="Keep each returned WAV here.")
    load.add_argument(
        "--cancel-requests",
        type=int,
        default=0,
        help="Disconnect this many of the requests, the lowest seeds, part way through.",
    )
    load.add_argument("--cancel-after-s", type=float, default=60.0)
    analyze = commands.add_parser("analyze", help="rebuild the backlog of one run")
    analyze.add_argument("server_log", type=Path)
    analyze.add_argument("gpu_csv", type=Path)
    analyze.add_argument("--series", type=Path, help="Write the time series here.")
    arguments = parser.parse_args()
    if arguments.command == "load":
        if arguments.save_dir is not None:
            arguments.save_dir.mkdir(parents=True, exist_ok=True)
        else:
            pass
        run_load(
            arguments.requests,
            LoadOptions(
                port=arguments.port,
                max_new_tokens=arguments.max_new_tokens,
                lyric_repeats=arguments.lyric_repeats,
                seed_base=arguments.seed_base,
                timeout_s=arguments.timeout_s,
                save_dir=arguments.save_dir,
                cancel_requests=arguments.cancel_requests,
                cancel_after_s=arguments.cancel_after_s,
            ),
        )
    else:
        summary = summarize(arguments.server_log, arguments.gpu_csv, arguments.series)
        print(json.dumps(asdict(summary), indent=1))


if __name__ == "__main__":
    main()
