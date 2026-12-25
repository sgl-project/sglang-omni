# SPDX-License-Identifier: Apache-2.0
"""Measure native Voxtral PCM playback and recovery after a disconnect."""

from __future__ import annotations

import argparse
import http.client
import json
import platform
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmarks.tts_serving.stream_stress.responder import (
    ChunkRecord,
    compute_playback_underrun,
    summarize,
)
from sglang_omni_mlx.native.tests.native_server import SupervisedServer

PROMPTS = (
    "Please remember to bring your passport and boarding pass to the airport.",
    "The last ferry leaves just before sunset. If the weather changes, meet us by the old lighthouse. The path along the shore is easier to follow after the tide goes out.",
)
INTERRUPTED_PROMPT = " ".join(PROMPTS * 6)
PCM_HEADERS = ("audio/pcm", "24000", "1", "16")
PCM_BYTES_PER_SECOND = 24000 * 2
CODEC_FRAME_BYTES = 1920 * 2
STARTUP_BUFFERS_MILLISECONDS = (0, 100)
UNDERRUN_THRESHOLD_SECONDS = 0.005
HTTP_TIMEOUT_SECONDS = 120
READ_BYTES = 256 * 1024


@dataclass(kw_only=True)
class StreamMeasurement:
    submitted_at_seconds: float
    first_audio_at_seconds: float
    prompt_index: int
    audio_duration_seconds: float
    chunks: list[ChunkRecord]

    @property
    def ttfa_seconds(self) -> float:
        return self.first_audio_at_seconds - self.submitted_at_seconds


@dataclass(kw_only=True)
class DisconnectMeasurement:
    idle_ttfa_seconds: float
    close_to_first_audio_seconds: float

    @property
    def excess_over_idle_seconds(self) -> float:
        return self.close_to_first_audio_seconds - self.idle_ttfa_seconds


@contextmanager
def open_stream(
    port: int, prompt: str
) -> Iterator[tuple[http.client.HTTPResponse, float]]:
    request_body = json.dumps(
        {
            "input": prompt,
            "voice": "neutral_female",
            "response_format": "pcm",
            "stream": True,
        }
    ).encode()
    connection = http.client.HTTPConnection(
        "127.0.0.1", port, timeout=HTTP_TIMEOUT_SECONDS
    )
    submitted_at_seconds = time.monotonic()
    try:
        connection.request(
            "POST",
            "/v1/audio/speech",
            body=request_body,
            headers={"Content-Type": "application/json"},
        )
        with connection.getresponse() as response:
            headers = tuple(
                response.getheader(name)
                for name in (
                    "Content-Type",
                    "X-Sample-Rate",
                    "X-Channels",
                    "X-Bit-Depth",
                )
            )
            if response.status != 200 or headers != PCM_HEADERS:
                raise RuntimeError(
                    f"Expected 24 kHz mono PCM16, got HTTP {response.status}, {headers}: {response.read(400)!r}"
                )
            else:
                yield response, submitted_at_seconds
    finally:
        connection.close()


def measure_stream(
    port: int, prompt_index: int, start_gate: threading.Barrier | None = None
) -> StreamMeasurement:
    if start_gate is not None:
        start_gate.wait(timeout=HTTP_TIMEOUT_SECONDS)
    else:
        pass
    chunks: list[ChunkRecord] = []
    with open_stream(port, PROMPTS[prompt_index]) as (response, submitted_at_seconds):
        while pcm := response.read1(READ_BYTES):
            arrival_seconds = time.monotonic() - submitted_at_seconds
            chunks.append(
                ChunkRecord(
                    index=len(chunks),
                    arrival_s=arrival_seconds,
                    raw_bytes=len(pcm),
                    audio_bytes=len(pcm),
                    audio_duration_s=len(pcm) / PCM_BYTES_PER_SECOND,
                    inter_chunk_s=(
                        arrival_seconds - chunks[-1].arrival_s if chunks else None
                    ),
                )
            )
    total_bytes = sum(chunk.audio_bytes for chunk in chunks)
    if not total_bytes or total_bytes % CODEC_FRAME_BYTES:
        raise RuntimeError(
            f"Incomplete Voxtral PCM stream, received {total_bytes} bytes"
        )
    else:
        return StreamMeasurement(
            submitted_at_seconds=submitted_at_seconds,
            first_audio_at_seconds=submitted_at_seconds + chunks[0].arrival_s,
            prompt_index=prompt_index,
            audio_duration_seconds=total_bytes / PCM_BYTES_PER_SECOND,
            chunks=chunks,
        )


def playback_summary(
    streams: list[StreamMeasurement], startup_buffer_milliseconds: int
) -> dict[str, float | int]:
    worst_stalls_seconds = [
        compute_playback_underrun(
            stream.chunks, startup_buffer_seconds=startup_buffer_milliseconds / 1000
        )[0]
        or 0.0
        for stream in streams
    ]
    return {
        "streams_with_underrun": sum(
            stall_seconds > UNDERRUN_THRESHOLD_SECONDS
            for stall_seconds in worst_stalls_seconds
        ),
        "max_underrun_milliseconds": round(max(worst_stalls_seconds) * 1000, 3),
    }


def measure_disconnect(
    server: SupervisedServer, executor: ThreadPoolExecutor, *, already_queued: bool
) -> DisconnectMeasurement:
    server.wait_for_request_states({})
    idle = measure_stream(server.port, 0)
    server.wait_for_request_states({})
    with open_stream(server.port, INTERRUPTED_PROMPT) as (response, _):
        if not response.read1(READ_BYTES) or server.request_states() != {"running": 1}:
            raise RuntimeError(
                "Interrupted request was not running after its first audio"
            )
        else:
            pass
        if already_queued:
            next_stream = executor.submit(measure_stream, server.port, 0)
            server.wait_for_request_states({"running": 1, "queued": 1})
        else:
            pass
    disconnected_at_seconds = time.monotonic()
    if not already_queued:
        next_stream = executor.submit(measure_stream, server.port, 0)
    else:
        pass
    first_audio_at_seconds = next_stream.result().first_audio_at_seconds
    if first_audio_at_seconds < disconnected_at_seconds:
        raise RuntimeError("The queued request began streaming before disconnect")
    else:
        return DisconnectMeasurement(
            idle_ttfa_seconds=idle.ttfa_seconds,
            close_to_first_audio_seconds=first_audio_at_seconds
            - disconnected_at_seconds,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runtime-bin",
        type=Path,
        required=True,
        help="Directory containing voxtral_tts_server",
    )
    parser.add_argument("--model-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON report path")
    parser.add_argument("--rounds", type=int, default=5)
    arguments = parser.parse_args()
    if arguments.rounds < 1:
        parser.error("--rounds must be positive")
    else:
        pass
    server = SupervisedServer(
        arguments.runtime_bin.resolve() / "voxtral_tts_server",
        "voxtral_tts",
        arguments.model_directory.resolve(),
    )
    groups: dict[str, list[StreamMeasurement]] = {
        "concurrency_1": [],
        "concurrency_2_first": [],
        "concurrency_2_queued": [],
    }
    disconnects: dict[str, list[DisconnectMeasurement]] = {
        "queued_before_disconnect": [],
        "submitted_after_disconnect": [],
    }
    try:
        if server.first_event.get("event") != "ready":
            raise RuntimeError(f"Voxtral failed to start: {server.first_event}")
        else:
            pass
        with ThreadPoolExecutor(max_workers=2) as executor:
            for prompt_index in range(len(PROMPTS)):
                measure_stream(server.port, prompt_index)
            for _ in range(arguments.rounds):
                for prompt_index in range(len(PROMPTS)):
                    server.wait_for_request_states({})
                    groups["concurrency_1"].append(
                        measure_stream(server.port, prompt_index)
                    )
                    gate = threading.Barrier(2)
                    pair = [
                        executor.submit(measure_stream, server.port, prompt_index, gate)
                        for _ in range(2)
                    ]
                    server.wait_for_request_states({"running": 1, "queued": 1})
                    first, queued = sorted(
                        (stream.result() for stream in pair),
                        key=lambda stream: stream.first_audio_at_seconds,
                    )
                    groups["concurrency_2_first"].append(first)
                    groups["concurrency_2_queued"].append(queued)
            for _ in range(arguments.rounds):
                for mode, trials in disconnects.items():
                    trials.append(
                        measure_disconnect(
                            server,
                            executor,
                            already_queued=mode == "queued_before_disconnect",
                        )
                    )
    finally:
        server.stop()

    report = {
        "system": platform.platform(),
        "server": server.first_event,
        "prompts": PROMPTS,
        "underrun_threshold_seconds": UNDERRUN_THRESHOLD_SECONDS,
        "streaming": {
            group: {
                "ttfa_milliseconds": summarize(
                    [stream.ttfa_seconds * 1000 for stream in streams]
                ),
                "receive_gap_milliseconds": summarize(
                    [
                        chunk.inter_chunk_s * 1000
                        for stream in streams
                        for chunk in stream.chunks
                        if chunk.inter_chunk_s is not None
                        and chunk.inter_chunk_s >= 0.001
                    ]
                ),
                "playback_by_start_buffer_milliseconds": {
                    buffer_milliseconds: playback_summary(streams, buffer_milliseconds)
                    for buffer_milliseconds in STARTUP_BUFFERS_MILLISECONDS
                },
                "trials": [asdict(stream) for stream in streams],
            }
            for group, streams in groups.items()
        },
        "disconnect": {
            mode: {
                "close_to_first_audio_milliseconds": summarize(
                    [trial.close_to_first_audio_seconds * 1000 for trial in trials]
                ),
                "idle_ttfa_milliseconds": summarize(
                    [trial.idle_ttfa_seconds * 1000 for trial in trials]
                ),
                "excess_over_idle_milliseconds": summarize(
                    [trial.excess_over_idle_seconds * 1000 for trial in trials]
                ),
                "trials": [asdict(trial) for trial in trials],
            }
            for mode, trials in disconnects.items()
        },
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
