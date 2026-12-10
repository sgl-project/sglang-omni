# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B latency sweep of two TTS server configs on one GPU.

Build both configs from one template with dotted overrides, so the two sides differ only in the keys named on the command line, or pass two finished configs. Each leg of --order (A B B A A B B A by default) starts a fresh server on its own port, saves SeedTTS EN audio at every concurrency with a fixed seed and warmup, and stops the server, so drift between runs shows as a gap between the two legs of one side. After the last leg, one Qwen3-ASR server scores the saved audio of every leg, outside the timing window.

summary.md compares per concurrency the p50 and p95 latency, mean RTF, audio throughput and device GPU memory peak, plus startup time and WER, with every leg's value and each side's spread; sweep.json holds the same numbers and a.yaml and b.yaml the configs each side served.

Set CUDA_VISIBLE_DEVICES to one GPU that nothing else uses: the memory peak covers the whole device, and by default the sweep kills leftover processes on that GPU after each leg and waits for its memory to be released. Linux only. Arguments after -- go to the TTS client, such as --stream.

Usage, the AuK sampler A/B:

    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eval.config_ab_sweep \\
        --template examples/configs/auk.yaml \\
        --a-label euler-32 \\
        --a-set stages.auk_engine.factory.ode_method=euler \\
        --a-set stages.auk_engine.factory.nfe=32 \\
        --a-set stages.auk_engine.factory.sway_sampling_coef=-1.0 \\
        --b-label ab2-16 \\
        --b-set stages.auk_engine.factory.ode_method=adams_bashforth_2 \\
        --b-set stages.auk_engine.factory.nfe=16 \\
        --b-set stages.auk_engine.factory.sway_sampling_coef=-0.5 \\
        --output-dir results/auk_sampler_ab
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import yaml

from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.eval.speculative_tts import generate_tts, measure_tts
from benchmarks.eval.speculative_workloads import (
    HOST,
    WORKLOADS,
    LoadSettings,
    TtsWorkload,
)
from benchmarks.metrics.config_ab import SIDES, LegRun, Side, render, summarize
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from sglang_omni.config.manager import ConfigManager

logger = logging.getLogger(__name__)

WORKLOAD = "tts-seedtts-en"
DEFAULT_ORDER = "ABBAABBA"
DEFAULT_CONCURRENCIES = (1, 4, 8)
DEFAULT_MAX_SAMPLES = 200
DEFAULT_SAMPLE_OFFSET = 0
DEFAULT_WARMUP = 8
DEFAULT_SEED = 1234
DEFAULT_PORT = 8800
# The driver sets these on every client call; a copy after -- would change what one leg measures.
DRIVER_CLIENT_FLAGS = (
    "--host",
    "--port",
    "--base-url",
    "--model",
    "--model-path",
    "--server-config",
    "--use-existing-server",
    "--skip-gpu-cleanup",
    "--server-timeout",
    "--output-dir",
    "--meta",
    "--testset",
    "--lang",
    "--concurrencies",
    "--concurrency",
    "--max-concurrency",
    "--repeats",
    "--warmup",
    "--max-samples",
    "--sample-offset",
    "--seed",
    "--generate-only",
    "--transcribe-only",
    "--similarity-only",
    "--utmos-only",
    "--measure-gpu-memory",
    "--asr-model-path",
    "--asr-concurrency",
    "--request-rate",
)


def parse_concurrencies(text: str) -> list[int]:
    return [int(value) for value in text.split(",")]


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument(
        "--template",
        type=Path,
        help="Server config both sides start from; --a-set and --b-set change it.",
    )
    sources.add_argument(
        "--a-config", type=Path, help="A finished server config for side A."
    )
    parser.add_argument(
        "--b-config", type=Path, help="A finished server config for side B."
    )
    for side in ("a", "b"):
        parser.add_argument(
            f"--{side}-set",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help=f"Dotted template key for side {side.upper()}, typed as YAML; the key must already be in the template.",
        )
        parser.add_argument(
            f"--{side}-label",
            default=side.upper(),
            help=f"Name of side {side.upper()} in the summary.",
        )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-path", default=None, help="The configs' model_path when omitted."
    )
    parser.add_argument("--order", default=DEFAULT_ORDER)
    parser.add_argument(
        "--concurrencies",
        type=parse_concurrencies,
        default=list(DEFAULT_CONCURRENCIES),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Passes per concurrency on one leg's server; they share the warm server and are averaged.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="Discarded requests before each concurrency.",
    )
    parser.add_argument("--max-samples", type=int, default=DEFAULT_MAX_SAMPLES)
    parser.add_argument("--sample-offset", type=int, default=DEFAULT_SAMPLE_OFFSET)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help="The first leg's port; each later leg takes the next, and scoring the one after the last leg.",
    )
    parser.add_argument(
        "--server-timeout-s",
        type=int,
        default=None,
        help="Startup timeout of each server; the managed-server default when omitted.",
    )
    parser.add_argument("--asr-model-path", default=QWEN3_ASR_MODEL_PATH)
    parser.add_argument(
        "--asr-concurrency", type=int, default=DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
    )
    parser.add_argument(
        "--skip-quality",
        action="store_true",
        help="Skip WER scoring, for a smoke test; such a run is not evidence for a speed claim.",
    )
    parser.add_argument(
        "--skip-gpu-cleanup",
        action="store_true",
        help="Stop only the managed server and skip the GPU memory release wait; the next leg's memory peak may then include this one.",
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
    if len(visible_gpus) != 1:
        parser.error("set CUDA_VISIBLE_DEVICES to the one GPU the sweep owns")
    elif args.template is not None and args.b_config is not None:
        parser.error("--b-config goes with --a-config, not --template")
    elif args.a_config is not None and args.b_config is None:
        parser.error("--a-config needs --b-config")
    elif args.a_config is not None and (args.a_set or args.b_set):
        parser.error("--a-set and --b-set change a --template")
    elif any("=" not in item for item in args.a_set + args.b_set):
        parser.error("--a-set and --b-set take KEY=VALUE")
    elif args.a_label == args.b_label:
        parser.error("--a-label and --b-label must differ")
    elif set(args.order) != set(SIDES):
        parser.error("--order needs at least one A and one B, and no other letters")
    elif any(value <= 0 for value in args.concurrencies):
        parser.error("--concurrencies must contain positive integers")
    elif len(set(args.concurrencies)) != len(args.concurrencies):
        parser.error("--concurrencies must not contain duplicates")
    elif args.repeats < 1:
        parser.error("--repeats must be positive")
    elif args.warmup < 0 or args.sample_offset < 0:
        parser.error("--warmup and --sample-offset must not be negative")
    elif args.max_samples < 1 or args.asr_concurrency < 1:
        parser.error("--max-samples and --asr-concurrency must be positive")
    elif args.output_dir.exists():
        parser.error(f"{args.output_dir} exists; give every sweep a new directory")
    elif any(
        # note (Zhendong Li): argparse expands an unambiguous prefix, so --warm would reach the client as --warmup.
        flag.startswith(argument.split("=")[0])
        for argument in args.client_args
        if argument.startswith("--")
        for flag in DRIVER_CLIENT_FLAGS
    ):
        parser.error(
            f"the client may not get {', '.join(DRIVER_CLIENT_FLAGS)} or an abbreviation of one: the sweep sets them itself, or they would change what it measures"
        )
    else:
        pass
    return args


def apply_overrides(
    config: dict[str, object], assignments: list[str]
) -> dict[str, object]:
    """A copy of config with each KEY=VALUE set; a key the template lacks is refused.

    Factory arguments accept unknown keys, so a misspelt knob would otherwise
    serve the same config on both sides and report no difference.
    """
    result = copy.deepcopy(config)
    for assignment in assignments:
        key, _, text = assignment.partition("=")
        *parents, leaf = key.split(".")
        node = result
        for part in parents:
            child = node.get(part) if isinstance(node, dict) else None
            if not isinstance(child, dict):
                raise ValueError(f"{key}: {part} is not a mapping in the template")
            else:
                pass
            node = child
        if leaf not in node:
            raise ValueError(
                f"{key} is not in the template; add it there with its default first"
            )
        else:
            pass
        node[leaf] = yaml.safe_load(text)
    return result


def config_difference(
    a: object, b: object, prefix: str = ""
) -> dict[str, tuple[object, object]]:
    """The dotted keys whose values differ between two configs."""
    if isinstance(a, dict) and isinstance(b, dict):
        difference: dict[str, tuple[object, object]] = {}
        for key in [*a, *(key for key in b if key not in a)]:
            difference.update(
                config_difference(
                    a.get(key), b.get(key), f"{prefix}.{key}" if prefix else str(key)
                )
            )
        return difference
    elif a != b:
        return {prefix: (a, b)}
    else:
        return {}


def write_side_configs(
    args: argparse.Namespace,
) -> tuple[dict[str, Path], str, dict[str, tuple[object, object]]]:
    """Check both configs, then create the output directory with a.yaml and b.yaml in it.

    Nothing is created when a check fails, so the same command can run again
    once it is fixed. Returns the paths, the model path and the difference.
    """
    if args.template is not None:
        template = yaml.safe_load(args.template.read_text())
        configs = {
            "A": apply_overrides(template, args.a_set),
            "B": apply_overrides(template, args.b_set),
        }
    else:
        configs = {
            "A": yaml.safe_load(args.a_config.read_text()),
            "B": yaml.safe_load(args.b_config.read_text()),
        }
    difference = config_difference(configs["A"], configs["B"])
    model_paths = {side: configs[side].get("model_path") for side in SIDES}
    model_path = args.model_path if args.model_path is not None else model_paths["A"]
    if not difference:
        raise ValueError("the two sides serve the same config")
    elif args.model_path is None and model_paths["A"] != model_paths["B"]:
        raise ValueError(f"the sides serve different models: {model_paths}")
    elif model_path is None:
        raise ValueError("the configs name no model_path; pass --model-path")
    else:
        pass
    texts = {side: yaml.safe_dump(configs[side], sort_keys=False) for side in SIDES}
    with tempfile.TemporaryDirectory() as scratch:
        for side in SIDES:
            check_path = Path(scratch) / f"{side.lower()}.yaml"
            check_path.write_text(texts[side])
            ConfigManager.from_file(str(check_path))
    args.output_dir.mkdir(parents=True)
    paths = {}
    for side in SIDES:
        paths[side] = args.output_dir / f"{side.lower()}.yaml"
        paths[side].write_text(texts[side])
    return paths, model_path, difference


def run_leg(
    index: int,
    side: Side,
    *,
    config_path: Path,
    model_path: str,
    settings: LoadSettings,
    args: argparse.Namespace,
) -> LegRun:
    """Start a fresh server, save every concurrency's audio and timings, and stop it."""
    workload = WORKLOADS[WORKLOAD]
    assert isinstance(workload, TtsWorkload)
    name = f"{index + 1}_{side}"
    leg_dir = args.output_dir / name
    leg_dir.mkdir()
    port = args.port + index
    timeout = (
        {} if args.server_timeout_s is None else {"timeout": args.server_timeout_s}
    )
    started = time.monotonic()
    with managed_omni_server(
        model_path=model_path,
        port=port,
        host=HOST,
        log_file=leg_dir / "server.log",
        server_config=str(config_path),
        wait_for_gpu_release=not args.skip_gpu_cleanup,
        **timeout,
    ):
        startup_s = time.monotonic() - started
        logger.info(f"{name}: server ready in {startup_s:.1f} s")
        generate_tts(
            workload, settings, port=port, model_path=model_path, leg_dir=leg_dir
        )
    return LegRun(name=name, side=side, port=port, startup_s=startup_s)


def score_legs(
    legs: list[LegRun],
    *,
    model_path: str,
    settings: LoadSettings,
    args: argparse.Namespace,
) -> tuple[dict[str, float | None], list[str]]:
    """Score every leg's saved audio on one ASR server, after all legs stopped."""
    workload = WORKLOADS[WORKLOAD]
    assert isinstance(workload, TtsWorkload)
    asr_port = args.port + len(args.order)
    wer_by_leg: dict[str, float | None] = {}
    incomplete: list[str] = []
    with managed_omni_server(
        model_path=args.asr_model_path,
        port=asr_port,
        host=HOST,
        log_file=args.output_dir / "asr_server.log",
        wait_for_gpu_release=not args.skip_gpu_cleanup,
    ):
        for leg in legs:
            logger.info(f"{leg.name}: scoring saved audio")
            loads = measure_tts(
                workload,
                settings,
                port=asr_port,
                model_path=model_path,
                asr_model_path=args.asr_model_path,
                asr_concurrency=args.asr_concurrency,
                leg_dir=args.output_dir / leg.name,
            )
            # note (Zhendong Li): a concurrency scored on only some samples or repeats
            # would compare different subsets across legs, so it counts as unscored.
            rates = [
                load.accuracy[workload.error_rate]
                for load in loads
                if workload.error_rate in load.accuracy and not load.incomplete_reasons
            ]
            # A leg with an unscored concurrency has no WER, rather than the mean of the rest.
            wer_by_leg[leg.name] = (
                sum(rates) / len(rates) if len(rates) == len(loads) else None
            )
            incomplete += [
                f"{leg.name}/{reason}"
                for load in loads
                for reason in load.incomplete_reasons
            ]
    return wer_by_leg, incomplete


def git_head() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    args = parse_args(sys.argv[1:])
    config_paths, model_path, difference = write_side_configs(args)
    settings = LoadSettings(
        concurrencies=args.concurrencies,
        repeats=args.repeats,
        warmup=True,
        max_samples=args.max_samples,
        # note (Zhendong Li): explicit, so a model's client profile cannot pick its own warmup, seed or rows.
        client_arguments=[
            "--warmup",
            str(args.warmup),
            "--seed",
            str(args.seed),
            "--sample-offset",
            str(args.sample_offset),
            *args.client_args,
        ],
    )
    legs = [
        run_leg(
            index,
            side,
            config_path=config_paths[side],
            model_path=model_path,
            settings=settings,
            args=args,
        )
        for index, side in enumerate(args.order)
    ]
    if args.skip_quality:
        wer_by_leg, quality_incomplete = None, []
    else:
        wer_by_leg, quality_incomplete = score_legs(
            legs, model_path=model_path, settings=settings, args=args
        )
    labels = {"A": args.a_label, "B": args.b_label}
    run_settings: dict[str, object] = {
        "workload": WORKLOAD,
        "concurrencies": ",".join(str(value) for value in args.concurrencies),
        "repeats": args.repeats,
        "warmup": args.warmup,
        "samples": f"{args.max_samples} from offset {args.sample_offset}",
        "seed": args.seed,
    }
    summary = summarize(
        legs=legs,
        output_dir=args.output_dir,
        concurrencies=args.concurrencies,
        repeats=args.repeats,
        wer_by_leg=wer_by_leg,
        quality_incomplete=quality_incomplete,
        labels=labels,
        order=args.order,
        model_path=model_path,
        settings=run_settings,
        config_difference=difference,
    )
    text = render(summary)
    (args.output_dir / "summary.md").write_text(text)
    sweep = {
        "arguments": vars(args),
        "command": sys.argv,
        "git_head": git_head(),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "quality_checked": wer_by_leg is not None,
        **asdict(summary),
    }
    (args.output_dir / "sweep.json").write_text(
        json.dumps(sweep, indent=2, default=str)
    )
    print(text)


if __name__ == "__main__":
    main()
