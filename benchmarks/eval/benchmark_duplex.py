# SPDX-License-Identifier: Apache-2.0
"""Run a replayable continuous native session protocol case against a pinned endpoint."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import wave
from pathlib import Path

import soundfile
from pydantic import JsonValue

from benchmarks.duplex.artifacts import (
    add_server_identity_args,
    replay_run,
    server_identity,
    source_fingerprint,
)
from benchmarks.duplex.client import (
    MAX_TIMEOUT_S,
    PACKET_MS,
    SAMPLE_RATE,
    TRANSPORT,
    run_session,
)
from benchmarks.duplex.profiles import DEFAULT_PROFILE, PROFILES, ProfileName
from benchmarks.duplex.v15_audio import normalize_audio


async def run(
    url: str,
    pcm: bytes,
    server: dict[str, JsonValue],
    *,
    output: Path,
    profile: ProfileName,
    timeout_s: float,
) -> dict[str, JsonValue]:
    input_sample_rate = PROFILES[profile].input_sample_rate
    output.mkdir(parents=True, exist_ok=False)
    (output / "input.pcm").write_bytes(pcm)
    cases = [
        {
            "id": "continuous",
            "scenario": "continuous",
            "trace_file": "continuous.jsonl",
        },
    ]
    manifest = {
        "schema_version": 1,
        "profile": profile,
        "source": source_fingerprint(),
        "server": server,
        "config": {
            "packet_ms": PACKET_MS,
            "paced": True,
            "timeout_s": timeout_s,
            "input_duration_s": len(pcm) / (input_sample_rate * 2),
            "transport": TRANSPORT,
            "unsupported": [
                "response_cancel",
                "session_resume",
                "truncate",
            ],
            "unmeasured": [
                "automatic_speech_interruption",
                "concurrent_native_sessions",
                "semantic_quality",
                "acoustic_speech_onset",
                "audible_stop_time",
                "server_resource_release",
            ],
        },
        "input": {
            "file": "input.pcm",
            "sha256": hashlib.sha256(pcm).hexdigest(),
            "sample_rate": input_sample_rate,
        },
        "cases": cases,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    )
    for case in cases:
        await run_session(
            url,
            pcm,
            trace_path=output / case["trace_file"],
            timeout_s=timeout_s,
            profile=profile,
        )
    report = replay_run(output)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--url", required=True, help="Native /v1/realtime WebSocket URL"
    )
    parser.add_argument(
        "--audio",
        type=Path,
        required=True,
        help="PCM16 mono 16 kHz WAV with trailing silence",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New immutable run directory"
    )
    add_server_identity_args(parser)
    parser.add_argument(
        "--profile",
        choices=[
            name for name, contract in PROFILES.items() if contract.protocol == "native"
        ],
        default=DEFAULT_PROFILE,
    )
    parser.add_argument(
        "--timeout", type=float, default=90.0, help="Whole-session deadline in seconds"
    )
    args = parser.parse_args()
    if not 0 < args.timeout <= MAX_TIMEOUT_S:
        parser.error(f"--timeout must be positive and at most {MAX_TIMEOUT_S} seconds")
    else:
        pass
    try:
        with wave.open(str(args.audio), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                SAMPLE_RATE,
            ):
                parser.error("--audio must be PCM16 mono at 16000 Hz")
            else:
                pass
        pcm, _ = normalize_audio(
            args.audio, sample_rate=PROFILES[args.profile].input_sample_rate
        )
    except (OSError, wave.Error, soundfile.LibsndfileError) as exc:
        parser.error(f"--audio is unreadable: {exc}")
    duration_s = len(pcm) / (PROFILES[args.profile].input_sample_rate * 2)
    if not 0 < duration_s < MAX_TIMEOUT_S:
        parser.error(
            f"--audio duration must be positive and below {MAX_TIMEOUT_S} seconds"
        )
    else:
        pass
    if args.timeout <= duration_s:
        parser.error(
            f"--timeout must exceed the {duration_s:.2f} second paced input duration"
        )
    else:
        pass
    try:
        server = server_identity(
            args.url,
            revision=args.server_revision,
            model=args.model,
            model_revision=args.model_revision,
            runtime=args.runtime,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report = asyncio.run(
        run(
            args.url,
            pcm,
            server,
            output=args.output,
            profile=args.profile,
            timeout_s=args.timeout,
        )
    )
    print(json.dumps(report["summary"], indent=2, allow_nan=False))
    raise SystemExit(
        0 if report["summary"]["passed"] == report["summary"]["selected"] else 1
    )


if __name__ == "__main__":
    main()
else:
    pass
