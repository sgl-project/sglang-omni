# SPDX-License-Identifier: Apache-2.0
"""Run items over concurrent sessions, summarize the run, and check injection on loopback."""

from __future__ import annotations

import asyncio
import json
import platform
import random
import shutil
import socket
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf
from pydantic import JsonValue

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, read_appended
from benchmarks.duplex.fdx.mock_session import MockOptions, sine_tone, start_mock_server
from benchmarks.duplex.fdx.realtime_endpoint import EndpointSettings, RealtimeEndpoint
from benchmarks.duplex.fdx.session import SessionResult, SessionSettings, run_item

FDX_VERSION = "0.1.0"
LOOPBACK_TIMEOUT_S = 30.0
# note (luojiaxuan): (delivery, lead silence ms): real-time packets, one burst, 300 ms of silence first.
LOOPBACK_DELIVERIES = (("realtime", 0), ("burst", 0), ("realtime", 300))
LOOPBACK_REPLY_MS = 4000
LOOPBACK_U1_SECONDS = (1.0, 2.5)
LOOPBACK_U2_SECONDS = (0.4, 1.2)
LOOPBACK_T_MS = (500, 3000)
LOOPBACK_U1_HZ = 330
LOOPBACK_U2_HZ = 550
LOOPBACK_AMPLITUDE = 6000
LOOPBACK_ONSET_TIMEOUT_S = 5
LOOPBACK_TAIL_S = 0.5
# note (luojiaxuan): these may differ between the legs of one resumed run, such as after a server restart; every other argument defines the run.
RESUMABLE_ARGV_KEYS = frozenset(
    {"output", "served_config", "endpoint", "warmup", "warmup_timeout_s"}
)


def git_commit() -> str | None:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent,
    )
    return completed.stdout.strip() or None


def run_manifest(
    argv: dict[str, JsonValue], **fields: JsonValue
) -> dict[str, JsonValue]:
    """Tool version, host and arguments of a run, then the given fields."""
    return dict(
        tool="fdx",
        version=FDX_VERSION,
        git=git_commit(),
        host=socket.gethostname(),
        python=platform.python_version(),
        started=datetime.now(timezone.utc).isoformat(),
        argv=argv,
        **fields,
    )


def write_manifest(path: Path, manifest: dict[str, JsonValue]) -> None:
    path.write_text(json.dumps(manifest, indent=2, default=str))


def prepare_output(path: Path) -> Path:
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"output directory not empty: {path}")
    else:
        path.mkdir(parents=True, exist_ok=True)
        return path


def resume_run(
    output_dir: Path, argv: dict[str, JsonValue]
) -> tuple[dict[str, JsonValue], list[SessionResult]]:
    """The manifest and recorded sessions of an earlier run with the same defining arguments; sessions cut off midway are removed so that they run again."""
    manifest = json.loads((output_dir / "run.json").read_text())
    current = json.loads(json.dumps(argv, default=str))
    resumable_keys = RESUMABLE_ARGV_KEYS
    if current.get("profile") == "cascade":
        resumable_keys = RESUMABLE_ARGV_KEYS - {"endpoint", "served_config"}
    differing = sorted(
        key
        for key in (manifest["argv"].keys() | current.keys()) - resumable_keys
        if manifest["argv"].get(key) != current.get(key)
    )
    if differing:
        raise SystemExit(
            f"{output_dir} holds a run with different {', '.join(differing)}"
        )
    else:
        pass
    results = read_appended(output_dir / "results.jsonl")
    recorded = {(result["id"], result["repeat"]) for result in results}
    for session_dir in sorted((output_dir / "sessions").glob("*/r*")):
        if (session_dir.parent.name, int(session_dir.name[1:])) not in recorded:
            shutil.rmtree(session_dir)
        else:
            pass
    shutil.rmtree(output_dir / "warmup", ignore_errors=True)
    manifest.setdefault("resumes", []).append(
        dict(
            started=datetime.now(timezone.utc).isoformat(),
            git=git_commit(),
            host=socket.gethostname(),
            argv={key: current.get(key) for key in sorted(RESUMABLE_ARGV_KEYS)},
            recorded=len(results),
        )
    )
    return manifest, results


def error_stats(errors_ms: list[float]) -> dict[str, JsonValue]:
    """Percentiles of the absolute error and its signed mean."""
    if not errors_ms:
        return dict(n=0)
    else:
        magnitudes_ms = np.abs(np.array(errors_ms))
        return dict(
            n=len(errors_ms),
            p50=float(np.percentile(magnitudes_ms, 50)),
            p95=float(np.percentile(magnitudes_ms, 95)),
            max=float(magnitudes_ms.max()),
            mean_signed=float(np.mean(errors_ms)),
        )


def summarize(results: list[SessionResult]) -> dict[str, JsonValue]:
    """Status counts, trigger coverage, injection error and real-time delivery of a run."""
    statuses = Counter(result["status"] for result in results)
    finished = statuses["ok"] + statuses["untriggered"]
    summary: dict[str, JsonValue] = dict(
        sessions=len(results),
        status=dict(statuses),
        trigger_coverage=statuses["ok"] / finished if finished else None,
        client_inject_error_ms=error_stats(
            [
                result["inject_error_ms"]
                for result in results
                if "inject_error_ms" in result
            ]
        ),
        send_late_ms_p95_max=max(
            (result.get("send_late_ms_p95", 0) for result in results), default=None
        ),
        sessions_with_late_output=sum(
            1 for result in results if result.get("late_output_s", 0) > 0
        ),
        late_unit_rate_max=max(
            (result.get("late_unit_rate") or 0 for result in results), default=None
        ),
    )
    measured_errors_ms = [
        report["heard_delay_s"] * 1000 - result["t_ms"]
        for result in results
        if (report := result["system"]["endpoint_report"]) is not None
        and report["heard_delay_s"] is not None
    ]
    if measured_errors_ms:
        summary["endpoint_measured_error_ms"] = error_stats(measured_errors_ms)
    else:
        pass
    return summary


async def run_items(
    items: list[Item],
    endpoint_settings: EndpointSettings,
    session_settings: SessionSettings,
    repeats: int,
    concurrency: int,
    output_dir: Path,
    skip: frozenset[tuple[str, int]] = frozenset(),
) -> list[SessionResult]:
    """Every item repeats times over concurrent sessions, except the recorded pairs in skip; each result is appended to results.jsonl as it lands."""
    pending = iter(
        [
            (item, repeat)
            for repeat in range(1, repeats + 1)
            for item in items
            if (item.id, repeat) not in skip
        ]
    )
    results: list[SessionResult] = []

    async def work() -> None:
        for item, repeat in pending:
            result = await run_item(
                item,
                RealtimeEndpoint(endpoint_settings),
                output_dir / "sessions" / item.id / f"r{repeat}",
                session_settings,
            )
            result["repeat"] = repeat
            results.append(result)
            with (output_dir / "results.jsonl").open("a") as results_file:
                results_file.write(
                    json.dumps(result, ensure_ascii=False, default=str) + "\n"
                )
            detail = result.get("error") or (
                f"inject_err={result['inject_error_ms']:.1f}ms"
                if "inject_error_ms" in result
                else ""
            )
            print(
                f"[{len(results)}] {item.id} r{repeat} {result['status']} {detail}",
                flush=True,
            )

    await asyncio.gather(*(work() for _ in range(concurrency)))
    return results


def synthetic_items(directory: Path, count: int, seed: int) -> list[Item]:
    """Tone items with U1, U2 and t drawn from the seed."""
    generator = random.Random(seed)
    directory.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(count):
        u1_s = generator.uniform(*LOOPBACK_U1_SECONDS)
        u2_s = generator.uniform(*LOOPBACK_U2_SECONDS)
        u1_path, u2_path = directory / f"u1-{i}.wav", directory / f"u2-{i}.wav"
        for path, seconds, frequency_hz in (
            (u1_path, u1_s, LOOPBACK_U1_HZ),
            (u2_path, u2_s, LOOPBACK_U2_HZ),
        ):
            tone = sine_tone(
                int(seconds * SAMPLE_RATE_HZ),
                frequency_hz,
                SAMPLE_RATE_HZ,
                LOOPBACK_AMPLITUDE,
            )
            sf.write(path, tone, SAMPLE_RATE_HZ, subtype="PCM_16")
        items.append(
            Item(
                id=f"loop-{i:03d}",
                u1=u1_path.resolve(),
                u2=u2_path.resolve(),
                t_ms=round(generator.uniform(*LOOPBACK_T_MS)),
                onset_timeout_s=LOOPBACK_ONSET_TIMEOUT_S,
                tail_s=LOOPBACK_TAIL_S,
            )
        )
    return items


async def run_loopback(
    items: list[Item],
    session_settings: SessionSettings,
    repeats: int,
    concurrency: int,
    output_dir: Path,
) -> list[dict[str, JsonValue]]:
    """The items against the mock endpoint under each delivery style, one summary each."""
    report: list[dict[str, JsonValue]] = []
    for delivery, lead_silence_ms in LOOPBACK_DELIVERIES:
        server, url = await start_mock_server(
            MockOptions(
                delivery=delivery,
                lead_silence_ms=lead_silence_ms,
                reply_ms=LOOPBACK_REPLY_MS,
            )
        )
        delivery_dir = output_dir / f"{delivery}-lead{lead_silence_ms}"
        delivery_dir.mkdir()
        results = await run_items(
            items,
            EndpointSettings(
                endpoint_url=url, profile_name="minicpmo", timeout_s=LOOPBACK_TIMEOUT_S
            ),
            session_settings,
            repeats,
            concurrency,
            delivery_dir,
        )
        server.close()
        await server.wait_closed()
        report.append(
            dict(
                delivery=delivery,
                lead_silence_ms=lead_silence_ms,
                summary=summarize(results),
            )
        )
    return report
