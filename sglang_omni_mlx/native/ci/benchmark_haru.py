# SPDX-License-Identifier: Apache-2.0
"""Measure haru_server's realtime path through the public WebSocket API.

Haru is full-duplex, so the model's cost is not a request's latency but a frame's:
after a session starts, every 133 ms input frame costs one model step, which emits
one 133 ms audio frame. This benchmark streams 400 ms native units, reports that
step cost (ms/frame and real-time factor) and the time to the session's first audio
frame, and along the way checks the receipts a full-duplex client relies on: one
accepted per append, one unit receipt per unit, a drained receipt whose consumed and
accepted durations agree, a completed response, and the same seed replaying the same
audio.

The run needs only the native runtime: no Python model code, no MLX bindings.

    python -m sglang_omni_mlx.native.ci.benchmark_haru \
        --runtime-bin <dir with haru_server> \
        --data-root <root with models/higurashi-ai_Haru-4B> \
        --output <report.json>

The benchmark exits non-zero when a check fails, so it doubles as a smoke test of
a machine's realtime path; pass --no-check to only measure.
"""

from __future__ import annotations

import argparse
import array
import base64
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

from websockets.sync.client import connect

from sglang_omni_mlx.native.tests.native_server import SupervisedServer

MODEL_REPO = "higurashi-ai/Haru-4B"
# The model emits 3200-sample frames at 24 kHz, three per 400 ms native unit.
FRAME_SECONDS = 3200 / 24000
UNIT_MILLISECONDS = 400
EVENT_TIMEOUT_SECONDS = 120
# Two sessions with one seed must replay the same audio; compare their digests.
REPEAT_SESSIONS = 2


@dataclass
class Session:
    """What one session sent, what came back, and how long it took."""

    index: int
    update_s: float
    first_audio_s: float
    input_units: int = 0
    deltas: int = 0
    step_seconds: list[float] = field(default_factory=list)
    audio_seconds: float = 0.0
    response_s: float = 0.0
    transcript: str = ""
    audio_sha256: str = ""
    audio_rms: float = 0.0
    drained: dict = field(default_factory=dict)
    checks: dict[str, bool] = field(default_factory=dict)

    @property
    def frames(self) -> int:
        return self.deltas

    @property
    def ms_per_frame(self) -> float:
        return 1000 * statistics.fmean(self.step_seconds) if self.step_seconds else 0.0

    @property
    def real_time_factor(self) -> float:
        # Seconds of compute per second of audio, as benchmarks/metrics/wer.py
        # reports it: below 1 runs faster than real time.
        return self.response_s / self.audio_seconds if self.audio_seconds else 0.0


def unit_samples(sample_rate: int) -> int:
    return sample_rate * UNIT_MILLISECONDS // 1000


def silence_units(count: int, sample_rate: int) -> list[bytes]:
    return [b"\x00\x00" * unit_samples(sample_rate)] * count


def units_from_wav(path: Path, count: int, sample_rate: int) -> list[bytes]:
    """The first count units of a mono 16-bit WAV, looped when it is shorter."""
    with wave.open(str(path)) as reader:
        if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (
            1,
            2,
            sample_rate,
        ):
            raise SystemExit(f"{path} must be {sample_rate} Hz mono 16-bit PCM")
        else:
            pass
        pcm = reader.readframes(reader.getnframes())
    width = unit_samples(sample_rate) * 2
    units = [
        pcm[start : start + width] for start in range(0, len(pcm) - width + 1, width)
    ]
    if not units:
        raise SystemExit(f"{path} is shorter than one {UNIT_MILLISECONDS} ms unit")
    else:
        return [units[index % len(units)] for index in range(count)]


def receive_until(socket, stop_types: set[str]) -> list[dict]:
    """Read events until one of stop_types arrives."""
    received = []
    while True:
        event = json.loads(socket.recv(timeout=EVENT_TIMEOUT_SECONDS))
        received.append(event)
        if event["type"] in stop_types:
            return received


def bytes_pcm16(pcm: bytes) -> array.array:
    samples = array.array("h")
    samples.frombytes(pcm)
    return samples


def rms(samples: array.array) -> float:
    """Root-mean-square of PCM16 samples in the -1..1 range the model emits."""
    if not samples:
        return 0.0
    total = sum(float(sample) ** 2 for sample in samples)
    return math.sqrt(total / len(samples)) / 32768.0


def check_drained(
    drained: dict, accepted_end_ms: float, end_acknowledged: bool
) -> dict[str, bool]:
    return {
        "input_end_is_acknowledged": end_acknowledged,
        "drained_reports_the_same_input": abs(
            float(drained.get("accepted_end_ms", -1)) - accepted_end_ms
        )
        < 1e-6,
        "consumed_matches_accepted": float(drained.get("consumed_ms", -1))
        == float(drained.get("accepted_end_ms", -2)),
        "nothing_discarded": float(drained.get("discarded_ms", -1)) == 0.0,
    }


def run_session(
    server: SupervisedServer,
    index: int,
    seed: int,
    units: list[bytes],
) -> Session:
    """Stream units through one session, one append each."""
    with connect(f"ws://127.0.0.1:{server.port}/v1/realtime", max_size=None) as socket:
        created = json.loads(socket.recv(timeout=EVENT_TIMEOUT_SECONDS))
        assert created["type"] == "session.created", created
        update = {
            "type": "session.update",
            "event_id": f"bench-update-{index}",
            "session": {
                "output_modalities": ["audio"],
                "sglang": {"sampling": {"seed": seed}},
            },
        }
        update_started = time.perf_counter()
        socket.send(json.dumps(update))
        updated = receive_until(socket, {"session.updated"})[-1]
        assert updated["type"] == "session.updated", updated
        update_seconds = time.perf_counter() - update_started

        session = Session(
            index=index,
            update_s=update_seconds,
            first_audio_s=0.0,
            input_units=len(units),
        )
        capabilities = updated["capabilities"]
        session.checks["realtime_capabilities"] = (
            capabilities["native_full_duplex"] is True
            and capabilities["interaction"] == "native"
        )
        session.checks["session_update_is_acknowledged"] = (
            updated.get("client_event_id") == update["event_id"]
        )
        # A session's update costs the prompt prefill, so time it apart from a frame.
        session.checks["update_below_prefill_budget"] = update_seconds < 60.0

        audio = hashlib.sha256()
        samples: list[bytes] = []
        transcript_parts: list[str] = []
        started = time.perf_counter()
        appends = len(units)
        input_ms = appends * float(UNIT_MILLISECONDS)
        for sequence, pcm in enumerate(units):
            socket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "event_id": f"bench-append-{index}-{sequence}",
                        "audio": base64.b64encode(pcm).decode(),
                        "sglang": {
                            "seq": sequence,
                            "t_start_ms": sequence * float(UNIT_MILLISECONDS),
                        },
                    }
                )
            )
        # An input's end drains what the frames above produced, so the received
        # audio is read after it rather than before.
        socket.send(
            json.dumps(
                {
                    "type": "sglang.input_audio.end",
                    "event_id": f"bench-end-{index}",
                    "sglang": {"seq": appends, "t_start_ms": input_ms},
                }
            )
        )

        delta_times: list[float] = []
        accepted_seqs: list[int] = []
        unit_durations_ms: list[float] = []
        accepted_end_ms = 0.0
        drained: dict = {}
        done: dict = {}
        end_acknowledged = False
        while not drained:
            event = json.loads(socket.recv(timeout=EVENT_TIMEOUT_SECONDS))
            kind = event["type"]
            if kind == "response.output_audio.delta":
                delta_times.append(time.perf_counter())
                pcm = base64.b64decode(event["delta"])
                audio.update(pcm)
                samples.append(pcm)
            elif kind == "response.output_audio_transcript.delta":
                transcript_parts.append(event["delta"])
            elif kind == "sglang.input_audio.accepted":
                accepted_seqs.append(event["seq"])
                accepted_end_ms = event["accepted_end_ms"]
            elif kind == "sglang.unit.done":
                unit_durations_ms.append(event["sglang"]["media_time"]["duration_ms"])
            elif kind == "sglang.input_audio.ended":
                end_acknowledged = (
                    abs(float(event["accepted_end_ms"]) - input_ms) < 1e-6
                    and event["tail_policy"] == "pad"
                )
            elif kind == "response.done":
                done = event
            elif kind == "sglang.input_audio.drained":
                drained = event
            elif kind == "error":
                raise RuntimeError(f"session {index} failed: {event}")
        session.response_s = time.perf_counter() - started
        session.drained = drained
        session.first_audio_s = delta_times[0] - started if delta_times else 0.0
        session.deltas = len(delta_times)
        session.step_seconds = [
            later - earlier for earlier, later in zip(delta_times, delta_times[1:])
        ]
        session.audio_seconds = session.deltas * FRAME_SECONDS
        session.audio_sha256 = audio.hexdigest()
        session.audio_rms = rms(bytes_pcm16(b"".join(samples)))
        session.transcript = "".join(transcript_parts)
        session.checks["audio_streams"] = session.deltas > 0
        session.checks["every_append_is_accepted"] = accepted_seqs == list(
            range(appends)
        )
        session.checks["accepted_end_matches_input"] = (
            abs(accepted_end_ms - input_ms) < 1e-6
        )
        session.checks["one_receipt_per_unit"] = unit_durations_ms == [
            float(UNIT_MILLISECONDS)
        ] * len(units)
        session.checks["response_completed"] = bool(done) and (
            done["response"]["status"] == "completed"
            and done["response"]["status_details"]["reason"] == "stop"
        )
        session.checks.update(
            check_drained(session.drained, accepted_end_ms, end_acknowledged)
        )
        return session


def summary(sessions: list[Session]) -> dict:
    warm = [session for session in sessions if session.step_seconds]
    repeats = sessions[:REPEAT_SESSIONS]
    if len(repeats) == REPEAT_SESSIONS:
        deterministic = (
            repeats[0].audio_sha256 == repeats[1].audio_sha256
            and repeats[0].transcript == repeats[1].transcript
        )
    else:
        deterministic = None
    return {
        "session_update_s": {
            "cold": sessions[0].update_s,
            "warm": (
                statistics.fmean(session.update_s for session in sessions[1:])
                if len(sessions) > 1
                else None
            ),
        },
        "first_audio_s": {
            "cold": sessions[0].first_audio_s,
            "warm": (
                statistics.fmean(session.first_audio_s for session in sessions[1:])
                if len(sessions) > 1
                else None
            ),
        },
        "ms_per_frame": (
            statistics.fmean(session.ms_per_frame for session in warm) if warm else None
        ),
        "real_time_factor": statistics.fmean(
            session.real_time_factor for session in sessions
        ),
        "audio_seconds": statistics.fmean(
            session.audio_seconds for session in sessions
        ),
        "transcripts": [session.transcript for session in sessions],
        "same_seed_replays_the_same_audio": deterministic,
    }


def device() -> str:
    named = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return named or platform.machine()


def report(sessions: list[Session], startup_s: float, arguments) -> dict:
    checks = {
        f"session{index}.{name}": passed
        for index, session in enumerate(sessions)
        for name, passed in session.checks.items()
    }
    report_summary = summary(sessions)
    return {
        "device": device(),
        "python": platform.python_version(),
        "model": arguments.model_repo,
        "input_sample_rate": arguments.input_sample_rate,
        "seed": arguments.seed,
        "units_per_session": arguments.units,
        "input": str(arguments.input_wav) if arguments.input_wav else "silence",
        "sessions": [
            {
                "index": session.index,
                "frames": session.frames,
                "input_units": session.input_units,
                "session_update_s": round(session.update_s, 4),
                "first_audio_s": round(session.first_audio_s, 4),
                "ms_per_frame": round(session.ms_per_frame, 2),
                "response_s": round(session.response_s, 4),
                "real_time_factor": round(session.real_time_factor, 4),
                "transcript": session.transcript,
                "audio_rms": round(session.audio_rms, 6),
                "audio_sha256": session.audio_sha256,
                "drained": session.drained,
            }
            for session in sessions
        ],
        "summary": report_summary,
        "startup_s": startup_s,
        "checks": checks,
        "passed": all(checks.values())
        and report_summary["same_seed_replays_the_same_audio"] is not False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-bin", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--model-repo", default=MODEL_REPO)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--input-sample-rate",
        type=int,
        choices=(16000, 24000),
        default=24000,
        help="rate of the audio this script sends",
    )
    parser.add_argument(
        "--units", type=int, default=8, help="400 ms input units per session"
    )
    parser.add_argument(
        "--sessions", type=int, default=3, help="first is cold, the rest warm"
    )
    parser.add_argument(
        "--input-wav",
        type=Path,
        help="mono 16-bit WAV at the input rate to stream; silence when omitted",
    )
    parser.add_argument(
        "--tail-seconds",
        type=float,
        default=2.0,
        help="silence streamed after the input, so the model can take its turn",
    )
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--instructions-file", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--no-check", action="store_true", help="only measure, never fail"
    )
    arguments = parser.parse_args()

    sample_rate = arguments.input_sample_rate
    flags = ["--input-sample-rate", str(sample_rate)]
    if arguments.reference_audio:
        flags += ["--reference-audio", str(arguments.reference_audio)]
    if arguments.instructions_file:
        flags += ["--instructions-file", str(arguments.instructions_file)]
    model_directory = (
        arguments.data_root / "models" / arguments.model_repo.replace("/", "_")
    )
    tail_units = round(arguments.tail_seconds * 1000 / UNIT_MILLISECONDS)
    server = SupervisedServer(
        arguments.runtime_bin / "haru_server", "haru", model_directory, tuple(flags)
    )
    startup_s = float(server.first_event["startup_s"])
    try:
        inputs = (
            units_from_wav(arguments.input_wav, arguments.units, sample_rate)
            if arguments.input_wav
            else silence_units(arguments.units, sample_rate)
        )
        # A turn ends in silence: the model answers once the user stops talking.
        units = inputs + silence_units(tail_units, sample_rate)
        sessions = [
            run_session(server, index, arguments.seed, units)
            for index in range(arguments.sessions)
        ]
    finally:
        server.stop()
    fields = report(sessions, startup_s, arguments)
    text = json.dumps(fields, ensure_ascii=False, indent=2)
    if arguments.output:
        arguments.output.write_text(text + "\n")
    print(text, flush=True)
    if not fields["passed"] and not arguments.no_check:
        sys.exit(1)


if __name__ == "__main__":
    main()
