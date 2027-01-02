# SPDX-License-Identifier: Apache-2.0
"""The speculative sweep reads server logs and compares a draft against no draft."""

from __future__ import annotations

import json
import wave
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml
from aiohttp import web
from pydantic import JsonValue

from benchmarks.benchmarker import ab as speculative_sweep
from benchmarks.benchmarker import ab_loads as speculative_workloads
from benchmarks.benchmarker import run as benchmark_run
from benchmarks.benchmarker.ab import parse_args, write_side_configs
from benchmarks.benchmarker.ab_loads import (
    AsrWorkload,
    LoadSettings,
    OmniWorkload,
    TranscribeDiarizeWorkload,
    TtsWorkload,
    measure_asr,
    measure_each_concurrency,
    workload_for,
)
from benchmarks.benchmarker.data import RequestResult
from benchmarks.benchmarker.options import RunOptions
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import (
    Distribution,
    InputCounts,
    RepeatResult,
    Results,
    Speed,
    aggregate_repeats,
    write_results,
)
from benchmarks.benchmarker.task import LoadedSamples
from benchmarks.dataset.seedtts import SampleInput
from benchmarks.metrics.speculative import (
    AccuracyMetric,
    DecodeBatchLine,
    Leg,
    LoadMeasurement,
    ServerLogStats,
    compare,
    read_decode_batches,
    read_server_log,
    render,
)
from benchmarks.tasks.asr import build_asr_eval_results
from sglang_omni.config.manager import ConfigManager
from sglang_omni.platforms import current_platform

# Lines from SGLang 0.5.22 servers on H100: MOSS-TD with a DFlash draft, and a Qwen3-ASR server without one that meets the same prompt twice.
DRAFT_SERVER_LOG = """\
2026-11-02 04:22:13,418 [INFO] sglang.srt.mem_cache.memory_pool: KV Cache is allocated. dtype: torch.bfloat16, #tokens: 481423, K size: 25.71 GB, V size: 25.71 GB
2026-11-02 04:22:13,422 [INFO] sglang.srt.mem_cache.memory_pool: KV Cache is allocated. dtype: torch.bfloat16, #tokens: 481423, K size: 4.59 GB, V size: 4.59 GB
2026-11-02 04:23:19,097 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Prefill batch, #new-seq: 1, #new-token: 99, #cached-token: 0, token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 300.04
2026-11-02 04:23:31,527 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 14, #token: 425966, token usage: 0.88, accept len: 5.26, accept rate: 0.61, cuda graph: True, gen throughput (token/s): 220.06, #queue-req: 2
2026-11-02 04:23:33,259 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 14, #token: 431312, token usage: 0.90, accept len: 4.83, accept rate: 0.55, cuda graph: True, gen throughput (token/s): 3111.62, #queue-req: 2
2026-11-02 04:23:49,015 [WARNING] sglang.srt.managers.scheduler: KV cache pool is full. Retract requests. #retracted_reqs: 1, #new_tokens_gained: 3597, #new_token_ratio: 0.0980 -> 0.0645
"""
BASELINE_SERVER_LOG = """\
2026-11-02 18:58:01,875 [INFO] sglang.srt.mem_cache.memory_pool: KV Cache is allocated. dtype: torch.bfloat16, #tokens: 604785, K size: 32.30 GB, V size: 32.30 GB
2026-11-02 18:58:31,258 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Prefill batch, #new-seq: 1, #new-token: 69, #cached-token: 0, token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 10.11
2026-11-02 18:58:31,310 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Prefill batch, #new-seq: 1, #new-token: 1, #cached-token: 68, token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: False, input throughput (token/s): 19.28
"""


def test_server_log_gives_the_pool_usage_retractions_acceptance_and_cached_share() -> (
    None
):
    assert read_server_log(DRAFT_SERVER_LOG) == ServerLogStats(
        kv_pool_tokens=481423,
        token_usage_peak=0.90,
        retracted_requests=1,
        accept_length_mean=pytest.approx(5.045),
        cached_prompt_token_share=0.0,
    )
    assert read_server_log(BASELINE_SERVER_LOG) == ServerLogStats(
        kv_pool_tokens=604785,
        token_usage_peak=0.0,
        retracted_requests=0,
        accept_length_mean=None,
        cached_prompt_token_share=pytest.approx(68 / 138),
    )


# SGLang 1.0.0 on H800, Ming-3.0-asr-tiny with DSpark in cap-accept mode and a 0.25 verify budget fraction.
CAP_ACCEPT_SERVER_LOG = """\
2026-12-26 15:12:57,636 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 1, #full token: 162, full token usage: 0.00, mamba num: 1, mamba usage: 0.12, accept len: 3.00, accept rate: 0.25, cap len: 3.00, block accept len: 9.00, cuda graph: True, gen throughput (token/s): 0.05, #queue-req: 0
"""
# SGLang 1.0.0 on H800, Ming-3.0-asr-tiny without a draft and with SGLANG_LOG_FORWARD_ITERS enabled.
NUMBERED_DECODE_SERVER_LOG = """\
2026-12-26 14:58:23,880 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch [2], #running-req: 1, #full token: 145, full token usage: 0.00, mamba num: 1, mamba usage: 0.12, cuda graph: True, gen throughput (token/s): 0.02, #queue-req: 0
2026-12-26 14:58:23,996 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch [10], #running-req: 1, #full token: 153, full token usage: 0.00, mamba num: 1, mamba usage: 0.12, cuda graph: True, gen throughput (token/s): 325.92, #queue-req: 0
"""
# SGLang 1.0.0 on H800, MOSS-Transcribe-Diarize without a draft after graph capture.
POST_CAPTURE_KV_SERVER_LOG = """\
2026-12-26 14:59:10,682 [INFO] sglang.srt.mem_cache.memory_pool: KV Cache VA upper bound. dtype: torch.bfloat16, #tokens: 533230, K size: 28.48 GB, V size: 28.48 GB
2026-12-26 15:00:33,064 [INFO] sglang.srt.model_executor.model_runner_components.kv_pool_runtime: Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 527250, KV size: 56.33 GB, avail mem=19.74 GB
"""


@pytest.mark.parametrize(
    "server_log",
    [
        CAP_ACCEPT_SERVER_LOG,
        CAP_ACCEPT_SERVER_LOG.replace("Decode batch,", "Decode batch [10],"),
    ],
    ids=["captured", "with-iteration-number"],
)
def test_cap_accept_reports_committed_length_only(server_log: str) -> None:
    """The summary and the decode row should both report the committed length."""
    (batch,) = read_decode_batches(server_log)
    assert batch.accept_length == 3.0
    assert read_server_log(server_log).accept_length_mean == 3.0


def test_post_capture_pool_reports_backed_target_tokens() -> None:
    """The target pool size disappeared when the server resized it after capture."""
    assert read_server_log(POST_CAPTURE_KV_SERVER_LOG).kv_pool_tokens == 527250


def test_decode_batches_with_forward_iteration_numbers() -> None:
    """Logging forward iterations dropped every decode batch from the report."""
    assert read_decode_batches(NUMBERED_DECODE_SERVER_LOG) == [
        DecodeBatchLine(
            running_requests=1,
            accept_length=None,
            used_cuda_graph=True,
            gen_throughput_tokens_per_s=0.02,
        ),
        DecodeBatchLine(
            running_requests=1,
            accept_length=None,
            used_cuda_graph=True,
            gen_throughput_tokens_per_s=325.92,
        ),
    ]


BASELINE_DECODE_LOG = """\
2026-11-02 18:59:10,100 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 14, #token: 425966, token usage: 8.80, cuda graph: True, gen throughput (token/s): 2000.00, #queue-req: 2
2026-11-02 18:59:12,100 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 14, #token: 431312, token usage: 8.90, cuda graph: False, gen throughput (token/s): 2200.00, #queue-req: 2
2026-11-02 18:59:14,100 [INFO] sglang.srt.managers.scheduler_components.metrics_reporter: Decode batch, #running-req: 1, #token: 908, token usage: 8.00, cuda graph: True, gen throughput (token/s): 100.00, #queue-req: 0
"""


def test_decode_parser_reads_a_server_log_without_a_draft() -> None:
    """A no-draft decode line has no accept length."""
    batches = read_decode_batches(BASELINE_DECODE_LOG)

    assert [batch.running_requests for batch in batches] == [14, 14, 1]
    assert [batch.accept_length for batch in batches] == [None] * 3
    assert [batch.used_cuda_graph for batch in batches] == [True, False, True]
    assert [batch.gen_throughput_tokens_per_s for batch in batches] == [
        2000.0,
        2200.0,
        100.0,
    ]


def test_decode_logs_are_bucketed_by_running_batch_size_and_reported() -> None:
    """Batch size must select decode throughput rows, including their boundary sizes."""
    log = "\n".join(
        f"Decode batch, #running-req: {size}, #token: 100, token usage: 0.5, "
        f"accept len: {size / 10:.1f}, cuda graph: {size % 2 == 0}, "
        f"gen throughput (token/s): {size * 10:.1f}"
        for size in (1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 100)
    )
    parsed_batches = read_decode_batches(log)
    baseline_leg = leg("baseline", None, [load(1, 10, 1)])
    draft_leg = leg("draft", 5, [load(1, 20, 1)])
    baseline_leg.decode_batches = [
        DecodeBatchLine(
            running_requests=batch.running_requests,
            accept_length=None,
            used_cuda_graph=batch.used_cuda_graph,
            gen_throughput_tokens_per_s=batch.gen_throughput_tokens_per_s,
        )
        for batch in parsed_batches
    ]
    draft_leg.decode_batches = parsed_batches
    legs = [baseline_leg, draft_leg]

    comparison = compare(legs, k_gain=1.2)
    summary = render(comparison, legs, title="draft")

    assert [
        (row.lowest_running_requests, row.highest_running_requests)
        for row in comparison.decode_rows
    ] == [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, None)]
    assert [row.baseline_lines for row in comparison.decode_rows] == [
        1,
        2,
        2,
        2,
        2,
        2,
        2,
    ]
    assert [row.draft_lines for row in comparison.decode_rows] == [1, 2, 2, 2, 2, 2, 2]
    assert comparison.decode_rows[
        1
    ].baseline_gen_throughput_tokens_per_s == pytest.approx(30)
    assert comparison.decode_rows[1].decode_gain == pytest.approx(1)
    assert comparison.decode_rows[1].draft_accept_length == pytest.approx(0.3)
    assert "| Running | Lines, no draft | Lines, draft |" in summary
    assert "| 2-4 | 2 | 2 | 30.0 | 30.0 | 1.00x | 0.30 |" in summary
    assert "| 65+ | 2 | 2 | 825.0 | 825.0 | 1.00x | 8.25 |" in summary


def test_decode_parser_reads_sglang_speculative_metrics() -> None:
    batches = read_decode_batches(DRAFT_SERVER_LOG)

    assert [batch.running_requests for batch in batches] == [14, 14]
    assert [batch.accept_length for batch in batches] == [5.26, 4.83]
    assert [batch.used_cuda_graph for batch in batches] == [True, True]
    assert [batch.gen_throughput_tokens_per_s for batch in batches] == [
        220.06,
        3111.62,
    ]


def load(
    concurrency: int,
    throughput: float,
    latency_p95_s: float,
    *,
    failed_requests: int = 0,
    first_output_latency_p95_s: float | None = None,
    accuracy: dict[AccuracyMetric, float] | None = None,
) -> LoadMeasurement:
    return LoadMeasurement(
        concurrency=concurrency,
        total_requests=100,
        failed_requests=failed_requests,
        throughput_requests_per_s=throughput,
        latency_p95_s=latency_p95_s,
        first_output_latency_p95_s=first_output_latency_p95_s,
        accuracy={"WER": 0.013} if accuracy is None else accuracy,
        gpu_memory_peak_mib=None,
    )


def leg(
    name: str, accept_length_mean: float | None, loads: list[LoadMeasurement]
) -> Leg:
    return Leg(
        name=name,
        side="draft" if accept_length_mean is not None else "baseline",
        startup_s=60.0,
        server=ServerLogStats(
            kv_pool_tokens=None,
            token_usage_peak=None,
            retracted_requests=0,
            accept_length_mean=accept_length_mean,
            cached_prompt_token_share=None,
        ),
        loads=loads,
    )


def abba(
    baseline_loads: list[LoadMeasurement], draft_loads: list[LoadMeasurement]
) -> list[Leg]:
    return [
        leg("1_baseline", None, baseline_loads),
        leg("2_draft", 5.0, draft_loads),
        leg("3_draft", 5.0, draft_loads),
        leg("4_baseline", None, baseline_loads),
    ]


def test_comparison_reads_gain_k_and_every_load_the_draft_makes_worse() -> None:
    """At c16 the draft still gains throughput but raises p95; at c64 it loses throughput."""
    baseline_loads = [load(1, 10.0, 0.5), load(16, 100.0, 1.5), load(64, 200.0, 3.0)]
    draft_loads = [load(1, 20.0, 0.3), load(16, 120.0, 2.5), load(64, 192.0, 3.0)]
    legs = [
        leg("1_baseline", None, baseline_loads),
        leg("2_draft", 5.0, draft_loads),
        leg("3_draft", 5.5, [load(1, 22.0, 0.3), *draft_loads[1:]]),
        leg("4_baseline", None, [load(1, 12.0, 0.5), *baseline_loads[1:]]),
    ]

    comparison = compare(legs, k_gain=1.2)

    assert [row.gain for row in comparison.rows] == pytest.approx(
        [21.0 / 11.0, 1.2, 0.96]
    )
    assert comparison.k == 16
    assert comparison.worse_concurrencies == [16, 64]
    assert comparison.incomplete_concurrencies == []
    assert comparison.accept_length_mean == pytest.approx(5.25)
    assert "First output" not in render(comparison, legs, title="draft")


def test_a_load_with_failed_requests_keeps_its_numbers_but_qualifies_nothing() -> None:
    """Throughput over the requests that finished can show 2x while half of them failed."""
    legs = abba(
        [load(1, 10.0, 0.5), load(16, 100.0, 1.0)],
        [load(1, 15.0, 0.3), load(16, 200.0, 0.5, failed_requests=50)],
    )

    comparison = compare(legs, k_gain=1.2)

    assert comparison.rows[1].gain == pytest.approx(2.0)
    assert comparison.rows[1].draft.failed_requests == 100
    assert comparison.incomplete_concurrencies == [16]
    assert comparison.k == 1
    assert comparison.worse_concurrencies == []
    roadmap_row = render(comparison, legs, title="draft").splitlines()[-1]
    assert "| 1.50x | – | – | invalid | – | – |" in roadmap_row


@pytest.mark.parametrize("has_complete_load", [True, False])
def test_partial_transcription_is_only_reported_in_the_per_load_detail(
    has_complete_load: bool,
) -> None:
    baseline = [load(4, 10, 1, accuracy={"CER": 0.08})]
    draft = [load(4, 12, 1, accuracy={"CER": 0.00})]
    draft[0].incomplete_reasons.append("99 generated samples were not transcribed")
    if has_complete_load:
        baseline.insert(0, load(1, 10, 1, accuracy={"CER": 0.20}))
        draft.insert(0, load(1, 12, 1, accuracy={"CER": 0.18}))
    else:
        pass
    legs = abba(baseline, draft)
    report = render(compare(legs, k_gain=1.2), legs, title="TTS")
    detail = next(
        line for line in report.splitlines() if line.startswith("| 4 (incomplete)")
    )
    assert "8.00%, 8.00% | 0.00%, 0.00%" in detail
    assert "99 generated samples were not transcribed" in report
    expected_baseline, expected_draft = (
        ("20.00%", "18.00%") if has_complete_load else ("–", "–")
    )
    assert (
        f"no draft {expected_baseline} to {expected_baseline}, draft {expected_draft} to {expected_draft}"
        in report
    )
    assert report.splitlines()[-1].endswith(
        f"| CER {expected_baseline} → {expected_draft} | |"
    )


def test_a_slower_first_output_makes_a_load_worse_even_when_throughput_gains() -> None:
    legs = abba(
        [load(16, 100.0, 1.0, first_output_latency_p95_s=0.20)],
        [load(16, 150.0, 1.0, first_output_latency_p95_s=0.22)],
    )

    comparison = compare(legs, k_gain=1.2)
    summary = render(comparison, legs, title="draft")

    assert comparison.k == 16
    assert comparison.worse_concurrencies == [16]
    row = next(line for line in summary.splitlines() if line.startswith("| 16 "))
    assert "| 0.200 | 0.220 | 10.0% |" in row


def test_the_report_names_each_accuracy_metric_the_workload_measures() -> None:
    """MOSS-TD reports CER and DER, which the table and roadmap row label as such rather than as WER."""
    legs = abba(
        [load(1, 4.0, 0.4, accuracy={"CER": 0.0587, "DER": 0.2111})],
        [load(1, 8.0, 0.2, accuracy={"CER": 0.0582, "DER": 0.2101})],
    )

    summary = render(compare(legs, k_gain=1.2), legs, title="draft")

    header = next(line for line in summary.splitlines() if line.startswith("| c |"))
    assert "| CER, no draft | CER, draft | DER, no draft | DER, draft |" in header
    assert "WER" not in summary
    assert "- DER across legs and concurrencies: no draft 21.11% to 21.11%" in summary
    assert summary.splitlines()[-1].endswith(
        "| CER 5.87% → 5.82%, DER 21.11% → 21.01% | |"
    )


QWEN3_ASR_DFLASH_SETTINGS: dict[str, str | int] = {
    "speculative_algorithm": "DFLASH",
    "speculative_draft_model_path": "wilsonzheng0327/Qwen3-ASR-1.7B-dflash",
    "speculative_draft_model_revision": "d62bd4051e68282e02f93de774036a35f22f1373",
    "speculative_num_draft_tokens": 8,
}


@pytest.mark.parametrize("keep_prefix_cache", [False, True])
@pytest.mark.parametrize(
    "draft_settings",
    [
        pytest.param(
            {
                "stages": {
                    "asr": {
                        "engine": {
                            **QWEN3_ASR_DFLASH_SETTINGS,
                            "mem_fraction_static": 0.7,
                        }
                    }
                }
            },
            id="stage-engine",
        ),
        pytest.param(
            {
                "shared": [
                    {
                        "select": {"stages": ["asr"]},
                        "engine": QWEN3_ASR_DFLASH_SETTINGS,
                    }
                ],
                "stages": {
                    "asr": {
                        "engine": {
                            "speculative_algorithm": "DFLASH",
                            "mem_fraction_static": 0.7,
                        }
                    }
                },
            },
            id="shared-selector",
        ),
        pytest.param(
            {
                "shared": [
                    {
                        "select": {"stages": ["asr"]},
                        "engine": {
                            **QWEN3_ASR_DFLASH_SETTINGS,
                            "mem_fraction_static": 0.7,
                        },
                    }
                ]
            },
            id="shared-selector-without-stages",
        ),
    ],
)
def test_only_the_draft_side_serves_the_draft(
    tmp_path: Path,
    draft_settings: dict[str, JsonValue],
    keep_prefix_cache: bool,
) -> None:
    """A draft set through a shared selector stayed on in the no-draft config, so the sweep compared the draft against itself."""
    draft_config_path = tmp_path / "qwen3_asr_dflash.yaml"
    draft_config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Qwen3ASRPipelineConfig",
                "model_path": "Qwen/Qwen3-ASR-1.7B",
                **draft_settings,
            }
        )
    )
    output_dir = tmp_path / "sweep"
    output_dir.mkdir()

    config_paths = write_side_configs(
        draft_config_path,
        output_dir,
        model_path="Qwen/Qwen3-ASR-1.7B",
        keep_prefix_cache=keep_prefix_cache,
    )

    served = {
        side: ConfigManager.from_file(str(path))
        .config.stage_named("asr")
        .engine.overrides()
        for side, path in config_paths.items()
    }
    assert served["draft"]["speculative_algorithm"] == "DFLASH"
    assert served["draft"]["speculative_num_draft_tokens"] == 8
    assert served["baseline"] == {
        setting: value
        for setting, value in served["draft"].items()
        if not setting.startswith("speculative_")
    }
    assert served["baseline"]["mem_fraction_static"] == 0.7
    assert ("disable_radix_cache" in served["draft"]) is not keep_prefix_cache


def test_a_config_without_a_draft_is_refused(tmp_path: Path) -> None:
    draft_config_path = tmp_path / "qwen3_asr.yaml"
    draft_config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Qwen3ASRPipelineConfig",
                "model_path": "Qwen/Qwen3-ASR-0.6B",
                "stages": {
                    "asr": {
                        "engine": {
                            "mem_fraction_static": 0.7,
                            "disable_speculative_decoding": True,
                        }
                    }
                },
            }
        )
    )

    with pytest.raises(ValueError, match="runs no stage with a draft"):
        write_side_configs(
            draft_config_path,
            tmp_path,
            model_path="Qwen/Qwen3-ASR-0.6B",
            keep_prefix_cache=False,
        )


@pytest.mark.parametrize(
    ("model_path", "drafted"),
    [("Qwen/Qwen3-ASR-1.7B", True), ("/checkpoints/Qwen3-ASR-1.7B", False)],
)
def test_the_launched_model_path_decides_whether_the_default_draft_is_swept(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_path: str, drafted: bool
) -> None:
    """Every leg launches with --model-path, so a file's model_path with a default draft is not what decides it."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    draft_config_path = tmp_path / "qwen3_asr.yaml"
    draft_config_path.write_text(
        yaml.safe_dump(
            {
                "config_cls": "Qwen3ASRPipelineConfig",
                "model_path": "Qwen/Qwen3-ASR-1.7B",
            }
        )
    )
    if drafted:
        config_paths = write_side_configs(
            draft_config_path, tmp_path, model_path=model_path, keep_prefix_cache=True
        )
        baseline = ConfigManager.from_file(str(config_paths["baseline"])).config
        assert baseline.stage_named("asr").engine.disable_speculative_decoding is True
    else:
        with pytest.raises(ValueError, match="runs no stage with a draft"):
            write_side_configs(
                draft_config_path,
                tmp_path,
                model_path=model_path,
                keep_prefix_cache=True,
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("payload", "status", "reference", "failed_per_repeat"),
    [
        ({"text": "hello"}, 200, "hello", 0),
        ({"text": "hello", "finish_reason": "length"}, 200, "hello", 0),
        ({"text": ""}, 200, "hello", 0),
        ({"text": "Mhm."}, 200, "Mhm.", 0),
        ({}, 200, "hello", 2),
        ({"text": None}, 200, "hello", 2),
        ({"error": "unavailable"}, 503, "hello", 2),
    ],
)
async def test_scoring_skips_do_not_fail_a_successful_http_sweep(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    payload: dict[str, str | None],
    status: int,
    reference: str,
    failed_per_repeat: int,
    stream: bool,
) -> None:
    """An unscorable reference must not invalidate successful loads or remove their timings."""
    audio_path = tmp_path / "clip.wav"
    with wave.open(str(audio_path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(bytes(320))
    samples = [
        SampleInput(str(index), text, str(audio_path), text)
        for index, text in enumerate(["Mhm.", reference])
    ]

    async def respond(request: web.Request) -> web.Response:
        await request.read()
        if stream and status == 200:
            event = {"type": "transcript.text.done", **payload}
            return web.Response(
                text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n",
                content_type="text/event-stream",
            )
        else:
            return web.json_response(payload, status=status)

    application = web.Application()
    application.router.add_post("/v1/audio/transcriptions", respond)
    server = web.AppRunner(application)
    await server.setup()
    await web.TCPSite(server, "127.0.0.1", 0).start()
    monkeypatch.setattr(benchmark_run, "fetch_worker_snapshot", lambda base_url: None)
    options = RunOptions(
        base_url=f"http://127.0.0.1:{server.addresses[0][1]}",
        stream=stream,
        monitor=False,
    )
    loaded = LoadedSamples(
        samples=samples,
        unique_count=1,
        dataset_id="example",
        revision=None,
        language="en",
        extra_sample=None,
    )
    records = []
    try:
        repeats = []
        for repeat in range(3):
            result, repeat_records = await benchmark_run.measure_repeat(
                BENCHMARKS["asr/seedtts-en"],
                loaded,
                options,
                model="test-asr",
                concurrency=1,
                warmup=0,
                repeat=repeat,
            )
            repeats.append(result)
            records.extend(repeat_records)
    finally:
        await server.cleanup()
    for repeat in repeats:
        assert repeat.speed.throughput_rps * repeat.wall_s == pytest.approx(
            2 - failed_per_repeat
        )
        assert repeat.failed == failed_per_repeat
        assert repeat.rejected == 0
        if failed_per_repeat:
            assert repeat.speed.latency_s is None
        else:
            assert repeat.speed.latency_s.p95 > 0
    load = aggregate_repeats(1, repeats)
    assert load.failed == 3 * failed_per_repeat
    # note (wilsonzheng0327): a failed request is counted as failed, not also as skipped.
    unscorable = 6 if reference == "Mhm." else 3
    assert load.skipped == (0 if failed_per_repeat else unscorable)
    assert load.scored + load.skipped + load.failed + load.rejected == load.requests
    if reference == "Mhm.":
        assert "accuracy.wer" not in load.aggregate
    elif payload.get("text") == "":
        assert load.aggregate["accuracy.wer"].mean == 1.0
    else:
        pass

    is_partial: list[bool] = []

    def write_client_payload(
        command: list[str], log_path: Path, *, check: bool
    ) -> None:
        write_results(
            Results(
                benchmark="asr/seedtts-en",
                provenance={},
                options={},
                inputs=InputCounts(sent=2, unique=1),
                partial=bool(is_partial),
                loads=[load],
                requests=records,
            ),
            Path(command[command.index("--output-dir") + 1]),
        )

    monkeypatch.setattr(speculative_workloads, "run_client", write_client_payload)
    [measurement] = measure_asr(
        workload_for("asr/seedtts-en", inputs="unique"),
        LoadSettings(
            concurrencies=[1],
            repeats=3,
            warmup=False,
            max_samples=None,
            client_arguments=[],
        ),
        port=8800,
        model_path="test-asr",
        leg_dir=tmp_path,
    )
    comparison = compare(abba([measurement], [measurement]), k_gain=1.0)
    # note (wilsonzheng0327): a client that stopped early has no failed request, and must still not be read as a complete load.
    is_partial.append(True)
    with pytest.raises(RuntimeError, match="stopped before every load finished"):
        measure_asr(
            workload_for("asr/seedtts-en", inputs="unique"),
            LoadSettings(
                concurrencies=[1],
                repeats=3,
                warmup=False,
                max_samples=None,
                client_arguments=[],
            ),
            port=8800,
            model_path="test-asr",
            leg_dir=tmp_path,
        )
    assert comparison.rows[0].baseline.failed_requests == 6 * failed_per_repeat
    assert comparison.rows[0].is_complete is (failed_per_repeat == 0)
    assert comparison.k == (None if failed_per_repeat else 1)
    assert records[0]["is_transcribed"] is (failed_per_repeat == 0)
    assert records[0]["is_success"] is False
    assert records[0]["status"] == ("failed" if failed_per_repeat else "skipped")
    assert records[0]["http_status"] == status
    is_truncated = payload.get("finish_reason") == "length"
    assert records[0]["finish_reason"] == ("length" if is_truncated else "unknown")
    assert (load.max_token_hits, load.finish_reason_observed) == (
        6 if is_truncated else 0,
        None,
    )


def test_missing_results_and_request_errors_are_not_scoring_skips() -> None:
    """Missing responses and request exceptions must remain failures beside an unscorable success."""
    samples = [SampleInput(str(index), "Mhm.", "", "") for index in range(3)]
    report = build_asr_eval_results(
        samples,
        [
            RequestResult(request_id="0", text="Mhm.", is_success=True, latency_s=0.2),
            RequestResult(request_id="1", error="Request timed out"),
        ],
        wall_clock_s=1.0,
        lang="en",
    )
    assert report["summary"]["skipped"] == 3
    assert report["speed"]["throughput_samples_per_s"] == 1.0
    assert report["speed"]["latency_p95_s"] == 0.2
    assert report["speed"]["failed_requests"] == 2


def test_meeting_sweep_reads_each_load_from_the_new_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One run per concurrency, warmed up at its own size; throughput, CER and DER are the mean over its repeats."""
    commands: list[list[str]] = []

    def write_client_files(command: list[str], log_path: Path, *, check: bool) -> None:
        commands.append(command)
        repeats = [
            RepeatResult(
                repeat=index,
                wall_s=wall_s,
                requests=20,
                failed=0,
                rejected=0,
                scored=20,
                skipped=0,
                max_token_hits=0,
                finish_reason_observed=None,
                speed=Speed(throughput_rps=20 / wall_s),
                accuracy={"cer": 0.1395, "der": 0.0999},
            )
            for index, wall_s in enumerate([716.0, 719.0], start=1)
        ]
        write_results(
            Results(
                benchmark="asr/aishell4-long",
                provenance={},
                options={},
                inputs=InputCounts(sent=20, unique=20),
                loads=[aggregate_repeats(4, repeats)],
            ),
            Path(command[command.index("--output-dir") + 1]),
        )

    monkeypatch.setattr(speculative_workloads, "run_client", write_client_files)

    [measurement] = measure_each_concurrency(
        workload_for("asr/aishell4-long"),
        LoadSettings(
            concurrencies=[4],
            repeats=2,
            warmup=True,
            max_samples=None,
            client_arguments=[],
        ),
        port=8800,
        model_path="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        leg_dir=tmp_path,
    )

    [command] = commands
    assert command[:3] == ["benchmarks", "run", "asr/aishell4-long"]
    assert command[command.index("--concurrency") + 1] == "4"
    assert command[command.index("--repeats") + 1] == "2"
    assert command[command.index("--warmup") + 1] == "4"
    assert measurement.throughput_requests_per_s == pytest.approx(
        (20 / 716.0 + 20 / 719.0) / 2
    )
    assert measurement.total_requests == 40
    assert measurement.accuracy == {"CER": 0.1395, "DER": 0.0999}


DRAFT_OPTIONS = ["--draft-config", "d.yaml", "--output-dir", "out"]
REQUIRED = ["asr/seedtts-en", "--inputs", "unique", *DRAFT_OPTIONS]


def test_arguments_after_the_separator_go_to_the_client(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    args = parse_args([*REQUIRED, "--concurrency", "1,16", "--", "--stream"])

    assert args.concurrencies == [1, 16]
    assert args.client_args == ["--stream"]
    assert args.asr_model_path is None and args.asr_concurrency is None


@pytest.mark.parametrize("workload", ["asr/seedtts-en", "asr/movies800times"])
@pytest.mark.parametrize(
    "option", [["--asr-model-path", "Qwen/Qwen3-ASR-1.7B"], ["--asr-concurrency=32"]]
)
def test_only_tts_workloads_accept_evaluator_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    workload: str,
    option: list[str],
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        parse_args([workload, *DRAFT_OPTIONS, *option])
    assert "apply only to TTS workloads" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("visible_gpus", "argv"),
    [
        pytest.param("0,1", REQUIRED, id="two-gpus"),
        pytest.param("", REQUIRED, id="no-gpu-named"),
        pytest.param("0", [*REQUIRED, "--order", "AA"], id="no-draft-leg"),
        pytest.param("0", [*REQUIRED, "--order", "ABC"], id="unknown-leg"),
        pytest.param("0", [*REQUIRED, "--", "--port=9000"], id="client-port"),
        pytest.param("0", [*REQUIRED, "--", "--repeats", "1"], id="client-repeats"),
        pytest.param(
            "0",
            [*REQUIRED, "--", "--concurrency", "16"],
            id="client-concurrency-alias",
        ),
        pytest.param(
            "0",
            [*REQUIRED, "--", "--concurrency=16"],
            id="client-concurrency-alias-equals",
        ),
        pytest.param(
            "0", [*REQUIRED, "--", "--concurr", "16"], id="client-flag-abbreviation"
        ),
        pytest.param(
            "0",
            [*REQUIRED, "--", "--base-url", "http://127.0.0.1:8000"],
            id="client-base-url",
        ),
        pytest.param(
            "0",
            [*REQUIRED, "--", "--base-url=http://127.0.0.1:8000"],
            id="client-base-url-equals",
        ),
        pytest.param("0", [*REQUIRED, "--concurrency", "0"], id="zero-concurrency"),
        pytest.param("0", [*REQUIRED, "--concurrency", "1,1"], id="duplicate-load"),
        pytest.param("0", [*REQUIRED, "--repeats", "0"], id="no-measured-pass"),
        pytest.param("0", [*REQUIRED, "--max-samples", "0"], id="no-samples"),
        pytest.param(
            "0",
            ["tts/seedtts-en", *DRAFT_OPTIONS, "--asr-concurrency", "0"],
            id="no-asr-slots",
        ),
    ],
)
def test_the_sweep_refuses_to_start_on_a_bad_setup(
    monkeypatch, visible_gpus: str, argv: list[str]
) -> None:
    """Between legs the managed server ends every process on every visible GPU, and the sweep owns the load settings and where each leg's requests go."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible_gpus)

    with pytest.raises(SystemExit):
        parse_args(argv)


@pytest.mark.parametrize("first_output", [0.02, None])
def test_omni_sweep_reads_accuracy_over_every_request_and_flags_missing_first_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_output: float | None
) -> None:
    """HTTP failures and unparseable answers stay in the accuracy denominator, and a load without first-text timing is incomplete."""

    def run_client(command: list[str], log_path: Path, *, check: bool) -> None:
        assert command[:3] == ["benchmarks", "run", "omni/mmmu"]
        assert command[command.index("--model") + 1] == "target-model"
        assert command[command.index("--base-url") + 1] == "http://127.0.0.1:18700"
        assert command[command.index("--warmup") + 1] == "1"
        assert "--stream" in command and "--monitor" in command
        repeat = RepeatResult(
            repeat=1,
            wall_s=7.3,
            requests=4,
            failed=2,
            rejected=0,
            scored=2,
            skipped=0,
            max_token_hits=0,
            finish_reason_observed=2,
            speed=Speed(
                throughput_rps=2 / 7.3,
                latency_s=Distribution(p95=0.2),
                first_output_s=(
                    None if first_output is None else Distribution(p95=first_output)
                ),
            ),
            accuracy={"accuracy": 0.25, "unparseable": 0},
        )
        write_results(
            Results(
                benchmark="omni/mmmu",
                provenance={},
                options={},
                inputs=InputCounts(sent=4, unique=4),
                loads=[aggregate_repeats(1, [repeat, repeat])],
            ),
            Path(command[command.index("--output-dir") + 1]),
        )

    monkeypatch.setattr(speculative_workloads, "run_client", run_client)
    settings = LoadSettings(
        concurrencies=[1], repeats=2, warmup=True, max_samples=4, client_arguments=[]
    )
    [load] = measure_each_concurrency(
        workload_for("omni/mmmu"),
        settings,
        port=18700,
        model_path="target-model",
        leg_dir=tmp_path,
    )
    assert (load.total_requests, load.failed_requests) == (8, 4)
    assert load.throughput_requests_per_s == pytest.approx(2 / 7.3)
    assert load.accuracy == {"Accuracy": 0.25}
    assert bool(load.incomplete_reasons) is (first_output is None)


def test_omni_sweep_keeps_shared_gpu_processes_out_of_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The shared-host switch must reach the managed server's cleanup boundary."""
    arguments = Namespace(
        workload=workload_for("omni/mmmu"), output_dir=tmp_path, skip_gpu_cleanup=True
    )
    with (
        patch.object(speculative_sweep, "managed_omni_server") as server,
        patch.object(speculative_sweep, "measure_each_concurrency", return_value=[]),
    ):
        server.return_value.__enter__.side_effect = lambda: (
            tmp_path / "draft/server.log"
        ).write_text("")
        leg = speculative_sweep.run_leg(
            name="draft",
            side="draft",
            port=18700,
            model_path="model",
            server_config=tmp_path / "draft.yaml",
            args=arguments,
            settings=LoadSettings(
                concurrencies=[1],
                repeats=1,
                warmup=False,
                max_samples=4,
                client_arguments=[],
            ),
        )
    assert leg.name == "draft"
    assert server.call_args.kwargs["wait_for_gpu_release"] is False


@pytest.mark.parametrize(
    "baseline_first_output,draft_first_output,is_worse",
    [
        (0.020, 0.024, False),
        (0.020, 0.025, False),
        (0.020, 0.0251, True),
        (0.200, 0.208, False),
        (0.200, 0.210, False),
        (0.200, 0.211, True),
    ],
)
def test_first_output_gate_keeps_the_absolute_and_relative_allowances(
    baseline_first_output: float,
    draft_first_output: float,
    is_worse: bool,
) -> None:
    """A first-text change within either 5 ms or 5 percent must pass the roadmap gate."""
    comparison = compare(
        abba(
            [load(16, 100.0, 1.0, first_output_latency_p95_s=baseline_first_output)],
            [load(16, 150.0, 1.0, first_output_latency_p95_s=draft_first_output)],
        ),
        k_gain=1.2,
    )
    assert comparison.worse_concurrencies == ([16] if is_worse else [])


@pytest.mark.parametrize(
    ("benchmark", "inputs", "expected"),
    [
        (
            "asr/seedtts-en",
            "unique",
            AsrWorkload(
                benchmark="asr/seedtts-en",
                client_arguments=("--inputs", "unique"),
                error_rate="WER",
            ),
        ),
        (
            "asr/seedtts-zh",
            None,
            AsrWorkload(
                benchmark="asr/seedtts-zh", client_arguments=(), error_rate="CER"
            ),
        ),
        (
            "asr/longlibriheavy-30",
            None,
            AsrWorkload(
                benchmark="asr/longlibriheavy-30", client_arguments=(), error_rate="WER"
            ),
        ),
        (
            "asr/movies800times",
            None,
            TranscribeDiarizeWorkload(benchmark="asr/movies800times"),
        ),
        ("omni/mmsu", None, OmniWorkload(benchmark="omni/mmsu")),
        (
            "tts/seedtts-en",
            None,
            TtsWorkload(benchmark="tts/seedtts-en", error_rate="WER"),
        ),
        (
            "tts/seedtts-zh",
            None,
            TtsWorkload(benchmark="tts/seedtts-zh", error_rate="CER"),
        ),
    ],
)
def test_each_benchmark_family_gets_its_workload(
    benchmark: str,
    inputs: str | None,
    expected: AsrWorkload | TranscribeDiarizeWorkload | OmniWorkload | TtsWorkload,
) -> None:
    """A registered id runs as its family does, scored by characters where the language is, and unique inputs reach the ASR client."""
    assert workload_for(benchmark, inputs=inputs) == expected


@pytest.mark.parametrize(
    ("benchmark", "inputs", "refusal"),
    [
        ("omni/seedtts-en", None, "has no comparison yet"),
        ("tts/seedtts-en", "unique", "--inputs applies to the single-speaker ASR"),
        ("omni/mmmu", "unique", "--inputs applies to the single-speaker ASR"),
        ("asr/movies800times", "unique", "--inputs applies to the single-speaker ASR"),
        ("asr/fleurs", None, "needs a language per run"),
    ],
)
def test_benchmarks_a_comparison_cannot_run_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    benchmark: str,
    inputs: str | None,
    refusal: str,
) -> None:
    """The talker benchmarks, unique inputs outside ASR, and an ASR benchmark with no fixed language stop before any server starts."""
    with pytest.raises(ValueError, match=refusal):
        workload_for(benchmark, inputs=inputs)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        parse_args(
            [
                benchmark,
                *DRAFT_OPTIONS,
                *(["--inputs", inputs] if inputs is not None else []),
            ]
        )
    assert refusal in capsys.readouterr().err


PAIR_OPTIONS = ["--config-a", "a.yaml", "--config-b", "b.yaml", "--output-dir", "out"]


def test_two_given_configs_stand_in_for_a_draft_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    args = parse_args(["asr/seedtts-zh", *PAIR_OPTIONS])

    assert args.draft_config is None
    assert (args.config_a, args.config_b) == (Path("a.yaml"), Path("b.yaml"))
    assert args.benchmark == "asr/seedtts-zh"
    assert args.workload == workload_for("asr/seedtts-zh")


@pytest.mark.parametrize(
    ("options", "refusal"),
    [
        pytest.param(["--output-dir", "out"], "name either", id="no-config"),
        pytest.param(
            [*PAIR_OPTIONS, "--draft-config", "d.yaml"], "name either", id="both-forms"
        ),
        pytest.param(
            ["--config-a", "a.yaml", "--output-dir", "out"], "name either", id="only-a"
        ),
        pytest.param(
            ["--config-b", "b.yaml", "--output-dir", "out"], "name either", id="only-b"
        ),
        pytest.param(
            [*DRAFT_OPTIONS, "--config-a", "a.yaml"], "name either", id="draft-and-a"
        ),
        pytest.param(
            [*PAIR_OPTIONS, "--prefix-cache"],
            "--prefix-cache applies to --draft-config",
            id="prefix-cache-with-pair",
        ),
    ],
)
def test_a_comparison_names_exactly_one_form_of_configs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    options: list[str],
    refusal: str,
) -> None:
    """Either a draft config whose baseline is derived, or two configs served as they are, which leaves the prefix cache to them."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(SystemExit):
        parse_args(["asr/seedtts-en", *options])
    assert refusal in capsys.readouterr().err


def test_two_given_configs_are_served_as_they_are(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """No baseline is derived: each file is copied unchanged and its side's legs serve the copy."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    config_a = tmp_path / "sync.yaml"
    config_b = tmp_path / "overlap.yaml"
    config_a.write_text("model_path: test-asr\nstages: {}\n")
    config_b.write_text("model_path: test-asr\nserver_args: [--overlap]\n")
    output_dir = tmp_path / "out"

    def served_leg(*, name: str, side: str, **settings: object) -> Leg:
        return Leg(
            name=name,
            side=side,
            startup_s=1.0,
            server=read_server_log(""),
            loads=[load(1, 100.0, 1.0)],
        )

    with (
        patch.object(speculative_sweep, "run_leg", side_effect=served_leg) as run_leg,
        patch.object(speculative_sweep, "write_side_configs") as derive,
        patch.object(speculative_sweep.ConfigManager, "from_file"),
    ):
        speculative_sweep.main(
            [
                "asr/seedtts-zh",
                "--config-a",
                str(config_a),
                "--config-b",
                str(config_b),
                "--output-dir",
                str(output_dir),
                "--order",
                "AB",
                "--concurrency",
                "1",
            ]
        )

    derive.assert_not_called()
    assert (output_dir / "baseline.yaml").read_text() == config_a.read_text()
    assert (output_dir / "draft.yaml").read_text() == config_b.read_text()
    assert [
        (call.kwargs["name"], call.kwargs["server_config"], call.kwargs["model_path"])
        for call in run_leg.call_args_list
    ] == [
        ("1_baseline", output_dir / "baseline.yaml", "test-asr"),
        ("2_draft", output_dir / "draft.yaml", "test-asr"),
    ]
    summary = (output_dir / "summary.md").read_text()
    assert "sync (A) and overlap (B) on asr/seedtts-zh: B against A" in summary
    assert summary in capsys.readouterr().out
    sweep = json.loads((output_dir / "sweep.json").read_text())
    assert [served["name"] for served in sweep["legs"]] == ["1_baseline", "2_draft"]


def test_a_given_pair_must_serve_one_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every leg launches with one model path, so a pair naming two models would serve B with A's and still call it B."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    config_a = tmp_path / "a.yaml"
    config_b = tmp_path / "b.yaml"
    config_a.write_text("model_path: test-asr\n")
    config_b.write_text("model_path: other-asr\n")
    arguments = [
        "asr/seedtts-en",
        "--config-a",
        str(config_a),
        "--config-b",
        str(config_b),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    with pytest.raises(ValueError, match="make them agree or pass --model-path"):
        speculative_sweep.main(arguments)
    with pytest.raises(FileNotFoundError, match="is not a file"):
        speculative_sweep.main(
            [*arguments[:4], str(tmp_path / "missing.yaml"), *arguments[5:]]
        )
    assert not (tmp_path / "out").exists()


def test_a_given_pair_is_loaded_before_any_leg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A stage typo in B fails before the output directory exists, not after A's legs ran."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    config_a = tmp_path / "a.yaml"
    config_b = tmp_path / "b.yaml"
    for given, stage in ((config_a, "asr"), (config_b, "asrr")):
        given.write_text(
            yaml.safe_dump(
                {
                    "config_cls": "Qwen3ASRPipelineConfig",
                    "model_path": "Qwen/Qwen3-ASR-1.7B",
                    "stages": {stage: {"engine": {"mem_fraction_static": 0.7}}},
                }
            )
        )
    with (
        patch.object(speculative_sweep, "run_leg") as run_leg,
        pytest.raises(ValueError, match="no stage named 'asrr'"),
    ):
        speculative_sweep.main(
            [
                "asr/seedtts-en",
                "--config-a",
                str(config_a),
                "--config-b",
                str(config_b),
                "--output-dir",
                str(tmp_path / "out"),
            ]
        )
    run_leg.assert_not_called()
    assert not (tmp_path / "out").exists()


def test_a_video_set_is_compared_without_streaming() -> None:
    """The video requests have no streamed form, so their comparison must not ask for one."""
    assert workload_for("omni/videomme-ci-50") == OmniWorkload(
        benchmark="omni/videomme-ci-50", stream=False
    )
    assert workload_for("omni/mmmu").stream
