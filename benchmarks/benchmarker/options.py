# SPDX-License-Identifier: Apache-2.0
"""The options every benchmark run takes, and their command-line form."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from benchmarks.tasks.asr import AsrOptions, add_asr_arguments
from benchmarks.tasks.omni_seedtts import TalkerOptions, add_talker_arguments
from benchmarks.tasks.omni_understanding import OmniOptions, add_omni_arguments
from benchmarks.tasks.tts_seedtts import TtsOptions, add_tts_arguments

InputSelection = Literal["unique"]
CacheState = Literal["shared", "warm", "cold"]

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_SERVER_TIMEOUT_S = 1800
LAUNCH_COMMAND_ENV = "SGLANG_OMNI_BENCHMARK_LAUNCH_COMMAND"


@dataclass(kw_only=True)
class RunOptions:
    """One run's settings. None means the benchmark's own default."""

    base_url: str = DEFAULT_BASE_URL
    model: str | None = None
    serve_config: str | None = None
    server_timeout_s: int = DEFAULT_SERVER_TIMEOUT_S

    model_revision: str | None = None
    server_info: dict[str, str] = field(default_factory=dict)
    launch_command: str | None = None
    fingerprint: bool = False

    max_samples: int | None = None
    sample_offset: int = 0
    revision: str | None = None
    dataset_source: str | None = None
    subset: str | None = None
    split: str | None = None
    language: str | None = None

    inputs: InputSelection | None = None
    cache: CacheState = "shared"
    warmup: int | None = None

    concurrency: list[int] | None = None
    request_rate: float | None = None
    arrival_seed: int | None = None
    duration_s: float | None = None
    repeats: int | None = None

    stream: bool = False
    timeout_s: int | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float | None = None
    seed: int | None = None

    asr: AsrOptions = field(default_factory=AsrOptions)
    omni: OmniOptions = field(default_factory=OmniOptions)
    tts: TtsOptions = field(default_factory=TtsOptions)
    talker: TalkerOptions = field(default_factory=TalkerOptions)

    output_dir: Path | None = None
    progress: bool = False

    profile_events: bool = False
    profile_urls: list[str] = field(default_factory=list)
    profile_dir: str = "/tmp/asr_bench_profile"
    profile_event_buffer_capacity: int | None = None
    # note (wilsonzheng0327): None keeps the benchmark's default: on for ASR, off for omni.
    monitor: bool | None = None
    monitor_gpu_index: int = 0
    monitor_pids: list[int] = field(default_factory=list)
    monitor_interval_s: float = 0.2
    monitor_utilization: bool = False
    monitor_utilization_gpus: list[int] = field(default_factory=list)
    monitor_utilization_interval_s: float = 1.0


def positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    else:
        return parsed


def positive_int_list(value: str) -> list[int]:
    tokens = [token.strip() for token in value.split(",")]
    if not tokens or any(not token for token in tokens):
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    else:
        return [positive_int(token) for token in tokens]


def concurrency_list(value: str) -> list[int]:
    tokens = [token.strip() for token in value.split(",")]
    if not tokens or any(not token for token in tokens):
        raise argparse.ArgumentTypeError("expected a non-empty comma-separated list")
    else:
        return [non_negative_int(token) for token in tokens]


def positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected a number, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    else:
        return parsed


def non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected an integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must not be negative")
    else:
        return parsed


def key_value(value: str) -> tuple[str, str]:
    name, separator, setting = value.partition("=")
    if not separator or not name:
        raise argparse.ArgumentTypeError(f"expected name=value, got {value!r}")
    else:
        return name, setting


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the option groups of the run command."""
    server = parser.add_argument_group("server")
    server.add_argument("--base-url", default=DEFAULT_BASE_URL)
    server.add_argument(
        "--model",
        default=None,
        help="Served model name (default: the model of --serve-config, else the first one the server lists).",
    )
    server.add_argument(
        "--serve-config",
        default=None,
        help="Start and stop a managed server from this config, on the port of --base-url.",
    )
    server.add_argument(
        "--server-timeout",
        dest="server_timeout_s",
        type=positive_int,
        default=DEFAULT_SERVER_TIMEOUT_S,
        help="Managed-server startup limit in seconds.",
    )

    provenance = parser.add_argument_group("provenance")
    provenance.add_argument("--model-revision", default=None)
    provenance.add_argument(
        "--server-info",
        type=key_value,
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="A server setting to record, such as dtype=bfloat16; repeat for more.",
    )
    provenance.add_argument(
        "--launch-command",
        default=os.environ.get(LAUNCH_COMMAND_ENV),
        help="Exact server launch command to record.",
    )
    provenance.add_argument(
        "--fingerprint",
        action="store_true",
        help="Record client and server environment fingerprints.",
    )

    data = parser.add_argument_group("data")
    data.add_argument("--max-samples", type=positive_int, default=None)
    data.add_argument(
        "--sample-offset",
        type=non_negative_int,
        default=0,
        help="Skip this many rows before --max-samples, so several clients can each take a disjoint part. TTS benchmarks only, for now.",
    )
    data.add_argument("--revision", default=None, help="Overrides the pinned revision.")
    data.add_argument(
        "--dataset-source",
        default=None,
        help="A local file or another repository in place of the registered source.",
    )
    data.add_argument(
        "--subset",
        default=None,
        help="Dataset config name; for MMSU, MMAU and MMAR, the rows to keep as name=value pairs such as category=reasoning,task=counting.",
    )
    data.add_argument("--split", default=None)
    data.add_argument("--language", default=None)

    inputs = parser.add_argument_group("inputs and caches")
    inputs.add_argument(
        "--inputs",
        choices=["unique"],
        default=None,
        help="unique sends each distinct input once, as its first row, and --max-samples then counts inputs (default: every dataset row).",
    )
    inputs.add_argument(
        "--cache",
        choices=["shared", "warm", "cold"],
        default="shared",
        help="Shared (default) keeps existing caches. Warm also runs one untimed pass over all measured inputs before each load. Cold flushes server caches before each repeat and profiling pass and uses a separate warmup sample.",
    )
    inputs.add_argument(
        "--warmup",
        type=non_negative_int,
        default=None,
        help="Untimed copies of one request before each repeat (default: the benchmark's; under cold, one per concurrent request).",
    )

    load = parser.add_argument_group("load")
    load.add_argument(
        "--concurrency",
        type=concurrency_list,
        default=None,
        metavar="N[,N...]",
        help="Requests in flight per load. 0 lifts the cap for an open-loop TTS load.",
    )
    load.add_argument(
        "--request-rate",
        type=positive_float,
        default=None,
        help="Open loop: Poisson arrivals at this many requests per second, with --concurrency as the cap on requests in flight. Transcribe-diarize, omni and TTS benchmarks only, for now.",
    )
    load.add_argument(
        "--arrival-seed",
        type=int,
        default=None,
        help="Seeds the arrivals of --request-rate, so every run offers the same sequence. TTS benchmarks only, for now.",
    )
    load.add_argument(
        "--duration",
        dest="duration_s",
        type=positive_float,
        default=None,
        help="Hold the load for this many seconds over cycled samples: a soak, or the measured window of a --mixture. TTS benchmarks only, for now.",
    )
    load.add_argument("--repeats", type=positive_int, default=None)

    request = parser.add_argument_group("request")
    request.add_argument("--stream", action="store_true")
    request.add_argument("--timeout", dest="timeout_s", type=positive_int, default=None)
    request.add_argument(
        "--max-tokens",
        type=positive_int,
        default=None,
        help="Token budget sent with each request. Unset, the benchmark's own default applies; transcribe-diarize, omni and TTS benchmarks only, for now.",
    )

    sampling = parser.add_argument_group("sampling")
    sampling.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Omni and TTS benchmarks only, for now.",
    )
    sampling.add_argument("--top-p", type=float, default=None, help="TTS only.")
    sampling.add_argument("--top-k", type=int, default=None, help="TTS only.")
    sampling.add_argument(
        "--repetition-penalty", type=float, default=None, help="TTS only."
    )
    sampling.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampler seed sent with each request; it also shuffles MMSU, MMAU and MMAR before --max-samples. Omni and TTS benchmarks only, for now.",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for results.json and requests.jsonl (default results/<benchmark>/<timestamp>).",
    )
    output.add_argument("--progress", action="store_true", help="Show a progress bar.")

    # note (wilsonzheng0327): a family declares the options only its benchmarks take, in a help group of its own.
    add_asr_arguments(parser.add_argument_group("asr options"))
    add_omni_arguments(parser.add_argument_group("omni options"))
    add_tts_arguments(parser.add_argument_group("tts options"))
    add_talker_arguments(parser.add_argument_group("talker options"))

    observability = parser.add_argument_group("observability")
    observability.add_argument(
        "--profile-events",
        action="store_true",
        help="After each load's repeats, run one extra pass with request event profiling. Needs the server's host.",
    )
    observability.add_argument(
        "--profile-urls",
        type=lambda value: [url.strip() for url in value.split(",") if url.strip()],
        default=[],
        help="Comma-separated server base URLs to profile (default --base-url).",
    )
    observability.add_argument("--profile-dir", default="/tmp/asr_bench_profile")
    observability.add_argument(
        "--profile-event-buffer-capacity",
        type=positive_int,
        default=None,
        help="Events buffered per producer during profiling. Defaults to sizing from the sample count.",
    )
    observability.add_argument(
        "--monitor",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Sample GPU memory during each repeat (default: on for ASR, off for omni).",
    )
    observability.add_argument("--monitor-gpu-index", type=int, default=0)
    observability.add_argument(
        "--monitor-pid",
        dest="monitor_pids",
        type=positive_int,
        action="append",
        default=[],
    )
    observability.add_argument(
        "--monitor-interval", dest="monitor_interval_s", type=float, default=0.2
    )
    observability.add_argument("--monitor-utilization", action="store_true")
    observability.add_argument(
        "--monitor-utilization-gpus",
        type=lambda value: [int(index) for index in value.split(",") if index.strip()],
        default=[],
        help="Comma-separated GPU indices (default all visible).",
    )
    observability.add_argument(
        "--monitor-utilization-interval",
        dest="monitor_utilization_interval_s",
        type=float,
        default=1.0,
    )


def run_options_from_arguments(arguments: argparse.Namespace) -> RunOptions:
    values = vars(arguments)
    options = RunOptions(
        **{
            name: values[name]
            for name in RunOptions.__dataclass_fields__
            if name not in ("server_info", "asr", "omni", "tts", "talker")
        },
        asr=AsrOptions(
            **{name: values[name] for name in AsrOptions.__dataclass_fields__}
        ),
        omni=OmniOptions(
            **{name: values[name] for name in OmniOptions.__dataclass_fields__}
        ),
        tts=TtsOptions(
            **{name: values[name] for name in TtsOptions.__dataclass_fields__}
        ),
        talker=TalkerOptions(
            **{name: values[name] for name in TalkerOptions.__dataclass_fields__}
        ),
    )
    options.server_info = dict(arguments.server_info)
    return options
