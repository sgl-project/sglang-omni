# SPDX-License-Identifier: Apache-2.0
"""Compare two server configs on one benchmark across concurrency: a speculative draft against no draft, or any config A against config B.

With --draft-config, B is that config and A is the same config with disable_speculative_decoding on every stage that runs a draft, so every other engine setting reaches both sides. The serving loader decides which stages run one, so a draft set through a shared selector or a model default is turned off too. Both turn off the prefix cache on the drafted stages unless --prefix-cache is set, because the clients send the same prompts in every pass and cache hits would stand in for prefill. With --config-a and --config-b, the two files are served as they are.

Each leg starts a fresh server, runs the benchmark over every concurrency, and stops the server. Legs run one after another in the order given, ABBA by default, so drift between runs shows as a gap between the two legs of one side.

The summary gives, per concurrency, both sides' throughput, the gain, p95 latency and its change, first-output p95 when the client streams, the benchmark's accuracy metrics and failed requests; then k, the loads where B is worse than A, and per leg the startup time, KV pool, peak token usage, retractions, acceptance length and peak GPU memory. sweep.json holds the same comparison, and baseline.yaml and draft.yaml the configs A and B served.

Set CUDA_VISIBLE_DEVICES to one GPU that nothing else uses. By default each leg cleans up leftover GPU processes and waits for memory release. With --skip-gpu-cleanup it stops only the managed server and skips that wait. Peak GPU memory measures the whole device, including any other processes on it. Arguments after -- go to the benchmark's run command, such as --stream to measure first output.

A TTS benchmark saves generated audio at every load in every leg before one ASR server scores all of it. The ASR server uses the port after the last generation leg. Transcription is outside the TTS performance measurement and uses --asr-model-path and --asr-concurrency.

Usage:

    CUDA_VISIBLE_DEVICES=0 python -m benchmarks ab asr/seedtts-en --inputs unique \\
        --draft-config examples/configs/qwen3_asr_1_7b_dflash.yaml \\
        --output-dir results/ab/qwen3_asr_seedtts_en

    CUDA_VISIBLE_DEVICES=0 python -m benchmarks ab asr/seedtts-zh --inputs unique \\
        --config-a sync.yaml --config-b overlap.yaml --order ABBA \\
        --output-dir results/ab/overlap
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from benchmarks.benchmarker.ab_loads import (
    HOST,
    AsrWorkload,
    LoadSettings,
    OmniWorkload,
    TtsWorkload,
    measure_asr,
    measure_each_concurrency,
    workload_for,
)
from benchmarks.benchmarker.ab_tts import generate_tts, measure_tts
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.metrics.speculative import (
    K_GAIN,
    Leg,
    Side,
    compare,
    read_decode_batches,
    read_server_log,
    render,
)
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from sglang_omni.cli.serve import apply_default_draft_engine_overrides
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.sources import patches_from_model_path_flag

logger = logging.getLogger(__name__)

SIDE_BY_LETTER: dict[str, Side] = {"A": "baseline", "B": "draft"}
SPECULATIVE_SETTING_PREFIX = "speculative_"
DEFAULT_CONCURRENCIES = (1, 2, 4, 8, 16, 32, 64)
DRIVER_CLIENT_FLAGS = (
    "--host",
    "--port",
    "--model",
    "--model-path",
    "--serve-config",
    "--cache",
    "--inputs",
    "--dataset-source",
    "--output",
    "--output-dir",
    "--concurrency",
    "--repeats",
    "--warmup",
    "--max-samples",
    "--dataset",
    "--language",
    # note (wilsonzheng0327): this sends a leg's requests to another server.
    "--base-url",
)
OMNI_DRIVER_CLIENT_FLAGS = (
    "--model",
    "--stream",
    "--monitor",
    "--no-monitor",
    "--request-rate",
)
TTS_DRIVER_CLIENT_FLAGS = (
    "--model",
    "--mixture",
    "--duration",
    "--request-rate",
    "--monitor",
    "--no-monitor",
)
TTS_SERVER_CLIENT_FLAGS = (
    "--max-running-requests",
    "--max-queued-requests",
    "--server-timeout",
)


class StageConfigFile(BaseModel):
    model_config = ConfigDict(extra="allow")

    engine: dict[str, JsonValue] = Field(default_factory=dict)


class ServerConfigFile(BaseModel):
    """The part of a server config YAML the sweep reads; every other key passes through."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    model_path: str | None = None
    stages: dict[str, StageConfigFile] = Field(default_factory=dict)


def write_side_configs(
    draft_config_path: Path,
    output_dir: Path,
    *,
    model_path: str,
    keep_prefix_cache: bool,
) -> dict[Side, Path]:
    """Write the draft config, and the same config with the draft switched off on every stage that runs one.

    Each leg launches with --model-path, so that path, not the file's, decides the draft the model gets by default.
    """
    manager = ConfigManager.from_file(str(draft_config_path))
    resolved_config = apply_default_draft_engine_overrides(
        manager.merge_config(
            {}, extra_patches=patches_from_model_path_flag(model_path, manager.config)
        )
    )
    drafted_stages = [
        stage.name
        for stage in resolved_config.stages
        if stage.engine is not None
        and any(
            setting.startswith(SPECULATIVE_SETTING_PREFIX)
            for setting in stage.engine.overrides()
        )
    ]
    if not drafted_stages:
        raise ValueError(f"{draft_config_path} runs no stage with a draft")
    else:
        pass
    draft_config = ServerConfigFile.model_validate(
        yaml.safe_load(draft_config_path.read_text())
    )
    prefix_cache_settings: dict[str, JsonValue] = (
        {} if keep_prefix_cache else {"disable_radix_cache": True}
    )
    engine_settings: dict[Side, dict[str, JsonValue]] = {
        "baseline": {"disable_speculative_decoding": True, **prefix_cache_settings},
        "draft": prefix_cache_settings,
    }
    config_paths: dict[Side, Path] = {}
    for side, settings in engine_settings.items():
        side_config = draft_config.model_copy(deep=True)
        if settings:
            stages = dict(side_config.stages)
            for name in drafted_stages:
                stage = stages.setdefault(name, StageConfigFile())
                stage.engine = {**stage.engine, **settings}
            side_config.stages = stages
        else:
            pass
        config_paths[side] = output_dir / f"{side}.yaml"
        config_paths[side].write_text(
            yaml.safe_dump(side_config.model_dump(exclude_unset=True), sort_keys=False)
        )
    return config_paths


def run_leg(
    *,
    name: str,
    side: Side,
    port: int,
    model_path: str,
    server_config: Path,
    args: argparse.Namespace,
    settings: LoadSettings,
) -> Leg:
    workload = args.workload
    leg_dir = args.output_dir / name
    leg_dir.mkdir()
    server_log = leg_dir / "server.log"
    started = time.monotonic()
    with managed_omni_server(
        model_path=model_path,
        port=port,
        host=HOST,
        log_file=server_log,
        server_config=str(server_config),
        wait_for_gpu_release=not args.skip_gpu_cleanup,
    ):
        startup_s = time.monotonic() - started
        logger.info(f"{name}: server ready in {startup_s:.1f} s")
        if isinstance(workload, AsrWorkload):
            loads = measure_asr(
                workload, settings, port=port, model_path=model_path, leg_dir=leg_dir
            )
        elif isinstance(workload, TtsWorkload):
            generate_tts(
                workload, settings, port=port, model_path=model_path, leg_dir=leg_dir
            )
            loads = []
        else:
            loads = measure_each_concurrency(
                workload, settings, port=port, model_path=model_path, leg_dir=leg_dir
            )
    server_text = server_log.read_text(errors="replace")
    return Leg(
        name=name,
        side=side,
        startup_s=startup_s,
        server=read_server_log(server_text),
        loads=loads,
        decode_batches=read_decode_batches(server_text),
    )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks ab",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "benchmark",
        choices=list(BENCHMARKS),
        help="The registered benchmark both sides run.",
    )
    parser.add_argument(
        "--draft-config",
        type=Path,
        default=None,
        help="Server config that adds the draft; the no-draft config is derived from it.",
    )
    parser.add_argument(
        "--config-a",
        type=Path,
        default=None,
        help="With --config-b, compare these two server configs as they are, in place of --draft-config.",
    )
    parser.add_argument(
        "--config-b", type=Path, default=None, help="Side B of the given pair."
    )
    parser.add_argument(
        "--inputs",
        choices=["unique"],
        default=None,
        help="ASR benchmarks: send each distinct clip once.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--skip-gpu-cleanup",
        action="store_true",
        help="Stop only the managed server and skip the GPU memory release wait.",
    )
    parser.add_argument(
        "--asr-model-path",
        help="ASR model used to score saved TTS audio after all generation legs finish.",
    )
    parser.add_argument(
        "--asr-concurrency",
        type=int,
        help="Transcription concurrency for TTS quality evaluation.",
    )
    parser.add_argument(
        "--model-path", default=None, help="The config's model_path when omitted."
    )
    parser.add_argument(
        "--concurrency",
        dest="concurrencies",
        type=lambda value: [int(concurrency) for concurrency in value.split(",")],
        default=list(DEFAULT_CONCURRENCIES),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--no-warmup",
        dest="warmup",
        action="store_false",
        help="Skip the discarded warmup before each concurrency.",
    )
    parser.add_argument(
        "--max-samples", type=int, default=None, help="Run a subset, for a smoke test."
    )
    parser.add_argument(
        "--prefix-cache",
        action="store_true",
        help="Keep the prefix cache on, to measure repeated prompts.",
    )
    parser.add_argument(
        "--order", default="ABBA", help="A runs without the draft, B with it."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8700,
        help="The first leg's port; each later leg takes the next. TTS scoring uses the port after the last leg.",
    )
    if "--" in argv:
        separator = argv.index("--")
        args = parser.parse_args(argv[:separator])
        args.client_args = argv[separator + 1 :]
    else:
        args = parser.parse_args(argv)
        args.client_args = []
    visible_gpus = [
        gpu
        for gpu in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if gpu.strip()
    ]
    is_given_pair = args.config_a is not None and args.config_b is not None
    if (args.draft_config is None) == (not is_given_pair) or (
        (args.config_a is None) != (args.config_b is None)
    ):
        parser.error("name either --draft-config, or both --config-a and --config-b")
    elif is_given_pair and args.prefix_cache:
        parser.error(
            "--prefix-cache applies to --draft-config; two given configs are served as they are"
        )
    else:
        pass
    try:
        args.workload = workload_for(args.benchmark, inputs=args.inputs)
    except ValueError as refusal:
        parser.error(str(refusal))
    is_tts = isinstance(args.workload, TtsWorkload)
    if len(visible_gpus) != 1:
        parser.error("set CUDA_VISIBLE_DEVICES to the one GPU the sweep owns")
    elif set(args.order) != set(SIDE_BY_LETTER):
        parser.error("--order needs at least one A and one B, and no other letters")
    elif any(value <= 0 for value in args.concurrencies):
        parser.error("--concurrency must contain positive integers")
    elif len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("--concurrency must not contain duplicates")
    elif args.repeats < 1:
        parser.error("--repeats must be positive")
    elif not is_tts and (
        args.asr_model_path is not None or args.asr_concurrency is not None
    ):
        parser.error(
            "--asr-model-path and --asr-concurrency apply only to TTS workloads"
        )
    elif args.asr_concurrency is not None and args.asr_concurrency < 1:
        parser.error("--asr-concurrency must be positive")
    elif args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    elif isinstance(args.workload, OmniWorkload) and any(
        flag.startswith(argument.split("=")[0])
        for argument in args.client_args
        if argument.startswith("--")
        for flag in OMNI_DRIVER_CLIENT_FLAGS
    ):
        parser.error(
            "Omni client arguments must not override routing, output modality or request load"
        )
    elif is_tts and any(
        flag.startswith(argument.split("=")[0])
        for argument in args.client_args
        if argument.startswith("--")
        for flag in TTS_SERVER_CLIENT_FLAGS
    ):
        parser.error(
            "TTS server options cannot be passed after --. Set engine options in the "
            "--draft-config YAML, or in both given configs, under stages.<stage>.engine. "
            "Server timeout and GPU cleanup are controlled by the comparison."
        )
    elif is_tts and any(
        flag.startswith(argument.split("=")[0])
        for argument in args.client_args
        if argument.startswith("--")
        for flag in TTS_DRIVER_CLIENT_FLAGS
    ):
        parser.error(
            "TTS client arguments must not override sweep routing, workload, load or phase settings"
        )
    elif any(
        # note (wilsonzheng0327): argparse expands an unambiguous prefix, so --concurr would reach the client as --concurrency.
        flag.startswith(argument.split("=")[0])
        for argument in args.client_args
        if argument.startswith("--")
        for flag in DRIVER_CLIENT_FLAGS
        # note (wilsonzheng0327): an omni comparison may name its own dataset for both sides, such as one with repeated prompts for the prefix cache.
        if not (flag == "--dataset-source" and isinstance(args.workload, OmniWorkload))
    ):
        parser.error(
            f"the client may not get {', '.join(DRIVER_CLIENT_FLAGS)} or an abbreviation of one: the sweep sets them itself, or they would change what it measures"
        )
    else:
        pass
    if is_tts:
        args.asr_model_path = (
            QWEN3_ASR_MODEL_PATH if args.asr_model_path is None else args.asr_model_path
        )
        args.asr_concurrency = (
            DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
            if args.asr_concurrency is None
            else args.asr_concurrency
        )
    else:
        pass
    return args


def main(argv: list[str]) -> None:
    args = parse_args(argv)
    # note (wilsonzheng0327): checked before the output directory exists, so a typo leaves nothing behind.
    for given in (args.draft_config, args.config_a, args.config_b):
        if given is not None and not given.is_file():
            raise FileNotFoundError(f"{given} is not a file")
        else:
            pass
    if args.draft_config is None and args.model_path is None:
        models = [
            ServerConfigFile.model_validate(
                yaml.safe_load(given.read_text())
            ).model_path
            for given in (args.config_a, args.config_b)
        ]
        if models[0] != models[1]:
            raise ValueError(
                f"--config-a serves {models[0]} and --config-b {models[1]}; every leg launches one model, so make them agree or pass --model-path"
            )
        else:
            pass
    else:
        pass
    # note (wilsonzheng0327): A is the baseline side and B the draft side, whether B's config was given or derived.
    named_config = args.config_a if args.draft_config is None else args.draft_config
    model_path = (
        args.model_path
        if args.model_path is not None
        else ServerConfigFile.model_validate(
            yaml.safe_load(named_config.read_text())
        ).model_path
    )
    if model_path is None:
        raise ValueError(f"{named_config} names no model_path; pass --model-path")
    else:
        pass
    if args.draft_config is None:
        # note (wilsonzheng0327): a pair is served as given, so the loader checks it here; a typo in B would otherwise fail after A's legs.
        for given in (args.config_a, args.config_b):
            ConfigManager.from_file(str(given))
    else:
        pass
    args.output_dir.mkdir(parents=True)
    # note (wilsonzheng0327): a run over unique clips is named apart from one over every row, since the two are not comparable.
    benchmark_label = args.benchmark + (
        f" ({args.inputs} inputs)" if args.inputs is not None else ""
    )
    if args.draft_config is None:
        config_paths: dict[Side, Path] = {}
        for side, given in (("baseline", args.config_a), ("draft", args.config_b)):
            config_paths[side] = args.output_dir / f"{side}.yaml"
            shutil.copyfile(given, config_paths[side])
        title = f"{args.config_a.stem} (A) and {args.config_b.stem} (B) on {benchmark_label}"
        side_names = ("A", "B")
    else:
        config_paths = write_side_configs(
            args.draft_config,
            args.output_dir,
            model_path=model_path,
            keep_prefix_cache=args.prefix_cache,
        )
        title = f"{args.draft_config.stem} on {benchmark_label}"
        side_names = ("no draft", "draft")
    settings = LoadSettings(
        concurrencies=args.concurrencies,
        repeats=args.repeats,
        warmup=args.warmup,
        max_samples=args.max_samples,
        client_arguments=args.client_args,
    )
    legs = []
    for index, letter in enumerate(args.order):
        side = SIDE_BY_LETTER[letter]
        legs.append(
            run_leg(
                name=f"{index + 1}_{side}",
                side=side,
                port=args.port + index,
                model_path=model_path,
                server_config=config_paths[side],
                args=args,
                settings=settings,
            )
        )
    workload = args.workload
    if isinstance(workload, TtsWorkload):
        asr_port = args.port + len(args.order)
        with managed_omni_server(
            model_path=args.asr_model_path,
            port=asr_port,
            host=HOST,
            log_file=args.output_dir / "asr_server.log",
            wait_for_gpu_release=not args.skip_gpu_cleanup,
        ):
            for leg in legs:
                logger.info(f"{leg.name}: scoring saved TTS audio")
                leg.loads = measure_tts(
                    workload,
                    settings,
                    port=asr_port,
                    model_path=model_path,
                    asr_model_path=args.asr_model_path,
                    asr_concurrency=args.asr_concurrency,
                    leg_dir=args.output_dir / leg.name,
                )
    else:
        pass
    comparison = compare(legs, k_gain=K_GAIN)
    summary = render(comparison, legs, title=title, side_names=side_names)
    (args.output_dir / "summary.md").write_text(summary)
    sweep = {
        "arguments": {
            name: value for name, value in vars(args).items() if name != "workload"
        },
        "model_path": model_path,
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "legs": [
            {"name": leg.name, "startup_s": leg.startup_s, **asdict(leg.server)}
            for leg in legs
        ],
        "loads": {leg.name: [asdict(load) for load in leg.loads] for leg in legs},
        "comparison": asdict(comparison),
    }
    (args.output_dir / "sweep.json").write_text(
        json.dumps(sweep, indent=2, default=str)
    )
    print(summary)
