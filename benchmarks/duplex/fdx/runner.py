# SPDX-License-Identifier: Apache-2.0
"""Run items one session at a time, summarize the run, and check injection on loopback."""

from __future__ import annotations

import json
import platform
import random
import socket
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from pydantic import JsonValue

from benchmarks.duplex.fdx.endpoints import EndpointAdapter
from benchmarks.duplex.fdx.gemini_live import (
    GEMINI_LIVE_MODEL,
    GEMINI_LIVE_URL,
    GeminiLive,
)
from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item
from benchmarks.duplex.fdx.mock_endpoints import start_mock_server
from benchmarks.duplex.fdx.mock_session import MockOptions, sine_tone
from benchmarks.duplex.fdx.openai_live import (
    OPENAI_LIVE_MODEL,
    OPENAI_LIVE_URL,
    OpenAILive,
)
from benchmarks.duplex.fdx.realtime_endpoint import RealtimeEndpoint
from benchmarks.duplex.fdx.session import SessionResult, SessionSettings, run_item

SystemName = Literal["realtime", "openai-live", "gemini-live"]
FDX_VERSION = "0.1.0"
LOOPBACK_TIMEOUT_S = 30.0
LOOPBACK_PROFILE = "sglang-native"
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


@dataclass(frozen=True, kw_only=True)
class EndpointSettings:
    system: SystemName
    endpoint_url: str | None
    profile_name: str | None
    model: str | None
    voice: str | None
    timeout_s: float
    truncate_heard: bool
    turn_detection: dict[str, JsonValue] | None


def create_endpoint(endpoint_settings: EndpointSettings) -> EndpointAdapter:
    """A fresh adapter; the hosted ones fall back to the provider URL and model."""
    if endpoint_settings.system == "realtime":
        assert (
            endpoint_settings.endpoint_url is not None
            and endpoint_settings.profile_name is not None
        )
        return RealtimeEndpoint(
            endpoint_url=endpoint_settings.endpoint_url,
            profile_name=endpoint_settings.profile_name,
            timeout_s=endpoint_settings.timeout_s,
            model=endpoint_settings.model,
            truncate_heard=endpoint_settings.truncate_heard,
            turn_detection=endpoint_settings.turn_detection,
        )
    elif endpoint_settings.system == "openai-live":
        return OpenAILive(
            endpoint_url=endpoint_settings.endpoint_url or OPENAI_LIVE_URL,
            model=endpoint_settings.model or OPENAI_LIVE_MODEL,
            voice=endpoint_settings.voice,
            timeout_s=endpoint_settings.timeout_s,
        )
    else:
        return GeminiLive(
            endpoint_url=endpoint_settings.endpoint_url or GEMINI_LIVE_URL,
            model=endpoint_settings.model or GEMINI_LIVE_MODEL,
            voice=endpoint_settings.voice,
            timeout_s=endpoint_settings.timeout_s,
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
    closed_loop = [
        result
        for result in results
        if result.get("mode") == "closed" and result["status"] in ("ok", "untriggered")
    ]
    summary: dict[str, JsonValue] = dict(
        sessions=len(results),
        status=dict(Counter(result["status"] for result in results)),
        trigger_coverage=(
            (sum(result["status"] == "ok" for result in closed_loop) / len(closed_loop))
            if closed_loop
            else None
        ),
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
    reports = [
        (result, (result.get("system") or {}).get("endpoint_report", {}))
        for result in results
    ]
    measured_errors_ms = [
        (report["heard_delay_s"] - result["t_ms"] / 1000) * 1000
        for result, report in reports
        if report.get("heard_delay_s") is not None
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
    output_dir: Path,
) -> list[SessionResult]:
    """Every item, repeats times, appending each result to results.jsonl as it lands."""
    results: list[SessionResult] = []
    for repeat in range(1, repeats + 1):
        for item in items:
            result = await run_item(
                item,
                create_endpoint(endpoint_settings),
                output_dir / "sessions" / item.id / f"r{repeat}",
                session_settings,
            )
            result["repeat"] = repeat
            results.append(result)
            with (output_dir / "results.jsonl").open("a") as results_file:
                results_file.write(
                    json.dumps(result, ensure_ascii=False, default=str) + "\n"
                )
            inject_note = (
                f" inject_err={result['inject_error_ms']:.1f}ms"
                if "inject_error_ms" in result
                else ""
            )
            detail = result.get("error") or result.get("reason") or ""
            print(
                f"[{len(results)}] {item.id} r{repeat} {result['status']}{inject_note} {detail}",
                flush=True,
            )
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
    output_dir: Path,
) -> list[dict[str, JsonValue]]:
    """The items against the SGLang-Omni mock under each delivery style, one summary each."""
    report: list[dict[str, JsonValue]] = []
    for delivery, lead_silence_ms in LOOPBACK_DELIVERIES:
        server, url = await start_mock_server(
            "sglang",
            MockOptions(
                delivery=delivery,
                lead_silence_ms=lead_silence_ms,
                reply_ms=LOOPBACK_REPLY_MS,
            ),
            port=0,
        )
        delivery_dir = output_dir / f"{delivery}-lead{lead_silence_ms}"
        delivery_dir.mkdir()
        endpoint_settings = EndpointSettings(
            system="realtime",
            endpoint_url=url,
            profile_name=LOOPBACK_PROFILE,
            model=None,
            voice=None,
            timeout_s=LOOPBACK_TIMEOUT_S,
            truncate_heard=True,
            turn_detection=None,
        )
        results = await run_items(
            items, endpoint_settings, session_settings, repeats, delivery_dir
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
