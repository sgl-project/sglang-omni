# SPDX-License-Identifier: Apache-2.0
"""One command for the registered benchmarks.

Usage:

    python -m benchmarks list
    python -m benchmarks compare-asr baseline candidate --concurrency 32
    python -m benchmarks prepare seedtts
    python -m benchmarks run asr/seedtts-en --base-url http://127.0.0.1:8000 \\
        --concurrency 1,2,4,8,16,32,64 --repeats 3
    python -m benchmarks score results/tts/seedtts-en/20261201-1200 --metrics wer
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks ab asr/seedtts-en --inputs unique \\
        --draft-config examples/configs/qwen3_asr_1_7b_dflash.yaml --output-dir results/ab/qwen3_asr

run measures a running server, or with --serve-config one it starts itself, and writes results.json and requests.jsonl to --output-dir. It exits 1 when a measured request failed or was rejected at capacity. Results are saved as each repeat finishes: a run stopped with Ctrl-C keeps them, marked partial, and exits 130.

    # Each distinct clip once, after one untimed pass that fills the server's caches:
    python -m benchmarks run asr/seedtts-zh --inputs unique --cache warm --stream

    # Every load and repeat against a freshly started server:
    python -m benchmarks run asr/seedtts-en --serve-config examples/configs/qwen3_asr.yaml \\
        --max-samples 200 --cache cold --concurrency 1,16

    # Another model, and a dataset that needs a language:
    python -m benchmarks run asr/fleurs --subset ja_jp --language ja \\
        --model openai/whisper-large-v3

    # Multiple-choice accuracy and speed on an omni model, one task of the set:
    python -m benchmarks run omni/mmsu --concurrency 16 --subset task=casual_reasoning
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from benchmarks.benchmarker import ab
from benchmarks.benchmarker.asr_comparison import ComparisonError, compare_asr
from benchmarks.benchmarker.options import add_run_arguments, run_options_from_arguments
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.run import run
from benchmarks.benchmarker.speech import SCORE_METRICS, score
from benchmarks.dataset.prepare import DATASETS, download_dataset
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from benchmarks.tasks.tts_benchmark import TtsSeedttsTask
from sglang_omni.utils.logging import configure_dependency_loggers


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    list_parser = commands.add_parser("list", help="Show the registered benchmarks.")
    list_parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show each benchmark's dataset selection and default options.",
    )
    prepare_parser = commands.add_parser("prepare", help="Download datasets.")
    prepare_parser.add_argument("datasets", nargs="+", choices=list(DATASETS))
    prepare_parser.add_argument("--revision", default=None)
    run_parser = commands.add_parser("run", help="Run one benchmark against a server.")
    run_parser.add_argument("benchmark", choices=list(BENCHMARKS))
    add_run_arguments(run_parser)
    score_parser = commands.add_parser(
        "score", help="Score the audio a speech benchmark saved."
    )
    score_parser.add_argument(
        "results_dir",
        type=Path,
        help="The --output-dir of a tts/... or omni/seedtts-... run.",
    )
    score_parser.add_argument(
        "--metrics",
        type=lambda value: value.split(","),
        default=["wer"],
        help=f"Comma-separated, from {', '.join(SCORE_METRICS)} (default wer).",
    )
    score_parser.add_argument(
        "--asr-base-url",
        default=None,
        help="A running local ASR server for wer (default: start and stop one).",
    )
    score_parser.add_argument("--asr-model", default=QWEN3_ASR_MODEL_PATH)
    score_parser.add_argument(
        "--asr-concurrency", type=int, default=DEFAULT_ASR_TRANSCRIBE_CONCURRENCY
    )
    score_parser.add_argument(
        "--device", default="cuda:0", help="Where similarity and utmos models load."
    )
    score_parser.add_argument("--similarity-checkpoint", default=None)
    score_parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Rate speaker similarity on only the first rows of the dataset; wer and utmos rate every clip (default: every row generated).",
    )
    score_parser.add_argument(
        "--benchmark",
        choices=[
            name
            for name, benchmark in BENCHMARKS.items()
            if isinstance(benchmark.task, TtsSeedttsTask)
        ],
        default=None,
        help="Score a directory that holds one saved pass and no results.json.",
    )
    # note (wilsonzheng0327): ab parses its own arguments, since what follows -- goes to the benchmark's run command.
    commands.add_parser(
        "ab",
        help="Compare two server configs on one benchmark.",
        add_help=False,
    )
    compare_parser = commands.add_parser(
        "compare-asr",
        help="Count paired changes in normalized transcripts and per-sample error rates.",
    )
    compare_parser.add_argument("before", type=Path)
    compare_parser.add_argument("after", type=Path)
    compare_parser.add_argument("--concurrency", required=True, type=int)

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    if sys.argv[1:2] == ["ab"]:
        configure_dependency_loggers()
        ab.main(sys.argv[2:])
        return
    else:
        arguments = parser.parse_args()

    configure_dependency_loggers()
    if arguments.command == "list":
        for benchmark in BENCHMARKS.values():
            dataset = benchmark.dataset
            print(
                f"{benchmark.id:28} {dataset.source}"
                f"{f' [{dataset.subset}]' if dataset.subset else ''} "
                f"@{(dataset.revision or 'unpinned')[:10]}  "
                f"concurrency {','.join(str(level) for level in benchmark.concurrency)} x {benchmark.repeats}"
            )
            if arguments.verbose:
                print(
                    f"    revision {dataset.revision or 'unpinned'}\n"
                    f"    split {dataset.split or '-'}  language {dataset.language or ('-' if benchmark.family == 'omni' else 'set with --language')}\n"
                    f"    repeats {benchmark.repeats}  warmup {'one request per concurrent slot' if benchmark.warmup is None else benchmark.warmup}"
                )
            else:
                pass
    elif arguments.command == "prepare":
        for dataset_key in arguments.datasets:
            download_dataset(DATASETS[dataset_key], revision=arguments.revision)
    elif arguments.command == "compare-asr":
        try:
            counts = compare_asr(
                arguments.before, arguments.after, arguments.concurrency
            )
        except ComparisonError as error:
            parser.error(str(error))
        except (KeyError, OSError, TypeError, ValueError):
            parser.error("missing or invalid ASR artifacts")
        print(json.dumps(counts, sort_keys=True))
    elif arguments.command == "score":
        unknown = sorted(set(arguments.metrics) - set(SCORE_METRICS))
        if unknown:
            parser.error(f"--metrics takes {', '.join(SCORE_METRICS)}, got {unknown}")
        else:
            passes = score(
                arguments.results_dir,
                metrics=arguments.metrics,
                asr_base_url=arguments.asr_base_url,
                asr_model=arguments.asr_model,
                asr_concurrency=arguments.asr_concurrency,
                device=arguments.device,
                similarity_checkpoint=arguments.similarity_checkpoint,
                benchmark_id=arguments.benchmark,
                max_samples=arguments.max_samples,
            )
            # note (wilsonzheng0327): a pass with no transcribed clip has no error rate, so its score failed.
            is_rated = "wer" not in arguments.metrics or all(
                repeat.accuracy.get("wer", repeat.accuracy.get("cer")) is not None
                for repeat in passes
            )
            sys.exit(0 if is_rated else 1)
    else:
        try:
            results = run(arguments.benchmark, run_options_from_arguments(arguments))
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(0 if results.is_complete else 1)


if __name__ == "__main__":
    main()
