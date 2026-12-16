# SPDX-License-Identifier: Apache-2.0
"""Realtime transcription CI on SeedTTS for the model ASR_REALTIME_CI_MODEL selects.

The test streams SeedTTS EN clips at wall-clock pace through
/v1/realtime?intent=transcription with server VAD, then transcribes the same
clips over /v1/audio/transcriptions on the same server. It gates the realtime
event protocol, scoring coverage, and how far realtime WER falls behind HTTP
WER on the same clips. Absolute WER is gated by the SeedTTS ASR job, and
latency is reported without a gate.

Author:
Jeffro: https://github.com/0xjeffro
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from collections.abc import Iterator
from dataclasses import dataclass

import pytest

from benchmarks.dataset.prepare import DATASETS
from benchmarks.dataset.seedtts import load_seedtts_samples
from benchmarks.eval.benchmark_asr_realtime import run_asr_realtime_once
from benchmarks.tasks.asr import FUN_ASR_MODEL_PATH, QWEN3_ASR_MODEL_PATH
from sglang_omni.utils import find_available_port
from tests.utils import (
    MetricCheckCollector,
    ServerHandle,
    disable_proxy,
    server_log_file,
    start_server_from_cmd,
    stop_server,
)


@dataclass(frozen=True, kw_only=True)
class AsrRealtimeCiPreset:
    model_path: str
    display_name: str
    wer_delta_vs_http_max: float


# note (Jeffro): every setting the thresholds depend on is named here, so a change of benchmark defaults cannot move this stage.
REALTIME_CI_SAMPLES = 200
REALTIME_CI_CONCURRENCY = 8
REALTIME_CI_PACKET_MS = 200
REALTIME_CI_TRAILING_SILENCE_MS = 1000
REALTIME_CI_SESSION_TIMEOUT_S = 120.0
STARTUP_TIMEOUT = 600
RESULTS_BASENAME = "asr_realtime_results.json"

# Absolute WER allowed above the worst measured realtime-minus-HTTP gap; both paths share one server, so the gap does not depend on the GPU.
WER_DELTA_VS_HTTP_SLACK = 0.005
# note (Jeffro): worst of three runs on one H200 with the settings above on 2026-12-08; corpus WER was identical across the Qwen3-ASR runs.
QWEN3_ASR_WER_DELTA_VS_HTTP_MAX = -0.0004
# note (Jeffro): Fun-ASR keeps early partial hypotheses as forced prefixes through the final decode, which is most of this gap; lower it once that is fixed.
FUN_ASR_WER_DELTA_VS_HTTP_MAX = 0.0290

ASR_REALTIME_CI_PRESETS: dict[str, AsrRealtimeCiPreset] = {
    "qwen3": AsrRealtimeCiPreset(
        model_path=QWEN3_ASR_MODEL_PATH,
        display_name="Qwen3-ASR",
        wer_delta_vs_http_max=round(
            QWEN3_ASR_WER_DELTA_VS_HTTP_MAX + WER_DELTA_VS_HTTP_SLACK, 4
        ),
    ),
    "fun": AsrRealtimeCiPreset(
        model_path=FUN_ASR_MODEL_PATH,
        display_name="Fun-ASR",
        wer_delta_vs_http_max=round(
            FUN_ASR_WER_DELTA_VS_HTTP_MAX + WER_DELTA_VS_HTTP_SLACK, 4
        ),
    ),
}
PRESET = ASR_REALTIME_CI_PRESETS[os.environ.get("ASR_REALTIME_CI_MODEL", "qwen3")]


@pytest.fixture(scope="module")
def realtime_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[ServerHandle]:
    port = find_available_port()
    log_file = server_log_file(tmp_path_factory, "asr_realtime_ci_logs")
    command = [
        sys.executable,
        "-m",
        "sglang_omni.cli",
        "serve",
        "--model-path",
        PRESET.model_path,
        "--model-name",
        PRESET.model_path,
        "--enable-realtime",
        "--port",
        str(port),
    ]
    process = start_server_from_cmd(command, log_file, port, timeout=STARTUP_TIMEOUT)
    yield ServerHandle(proc=process, port=port, log_file=log_file)
    stop_server(process)


@pytest.mark.benchmark
def test_realtime_transcription_matches_http_on_seedtts_en(
    realtime_server: ServerHandle,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    samples = load_seedtts_samples(
        DATASETS["seedtts"], max_samples=REALTIME_CI_SAMPLES, split="en"
    )
    with disable_proxy():
        result = asyncio.run(
            run_asr_realtime_once(
                samples,
                host="127.0.0.1",
                port=realtime_server.port,
                concurrency=REALTIME_CI_CONCURRENCY,
                packet_ms=REALTIME_CI_PACKET_MS,
                mode="vad",
                lang="en",
                paced=True,
                trailing_silence_ms=REALTIME_CI_TRAILING_SILENCE_MS,
                timeout_s=REALTIME_CI_SESSION_TIMEOUT_S,
                with_http_baseline=True,
                model_path=PRESET.model_path,
            )
        )
    summary = result["summary"]
    per_sample = result["per_sample"]
    print(f"[ASR realtime CI] {PRESET.display_name} summary:")
    print(json.dumps(summary, indent=2))

    results_path = tmp_path_factory.getbasetemp() / RESULTS_BASENAME
    results_path.write_text(
        json.dumps(
            {
                "model_path": PRESET.model_path,
                "config": result["config"],
                "summary": summary,
                "per_sample": per_sample,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    checks = MetricCheckCollector(f"{PRESET.display_name} realtime transcription")
    total = summary["total"]
    wer_delta_vs_http = summary["corpus_wer_delta_vs_http"]
    violation_lines = [
        f"{record['sample_id']}: {violation}"
        for record in per_sample
        for violation in record["violations"]
    ]
    sessions_without_final = [
        record["sample_id"] for record in per_sample if record["segment_count"] == 0
    ]
    checks.check(
        total == REALTIME_CI_SAMPLES,
        f"Expected {REALTIME_CI_SAMPLES} sessions, got {total}",
    )
    checks.check(
        not violation_lines,
        f"{summary['sessions_with_violations']}/{total} sessions broke the "
        "realtime protocol:\n" + "\n".join(violation_lines),
    )
    checks.check(
        not sessions_without_final,
        f"{len(sessions_without_final)} sessions ended without a final segment: "
        + ", ".join(sessions_without_final),
    )
    checks.check(
        summary["first_partial_latency_s"] is not None,
        "No session received a partial transcription.segment",
    )
    checks.check(
        summary["final_latency_s"] is not None,
        "No final segment followed an input_audio_buffer.committed event",
    )
    checks.check(
        summary["common_evaluated"] == total,
        f"Realtime and HTTP both transcribed only {summary['common_evaluated']}/"
        f"{total} samples",
    )
    checks.check(
        wer_delta_vs_http is not None
        and wer_delta_vs_http <= PRESET.wer_delta_vs_http_max,
        f"Realtime corpus WER is {wer_delta_vs_http} above HTTP on the same "
        f"samples, over {PRESET.wer_delta_vs_http_max:.4f}",
    )
    checks.assert_all()
