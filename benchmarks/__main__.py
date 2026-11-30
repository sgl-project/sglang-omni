# SPDX-License-Identifier: Apache-2.0
"""One command for the registered benchmarks.

Usage:

    python -m benchmarks list
    python -m benchmarks prepare seedtts
    python -m benchmarks run asr/seedtts-en --base-url http://127.0.0.1:8000 \\
        --concurrency 1,2,4,8,16,32,64 --repeats 3

run measures a running server, or with --serve-config one it starts itself, and writes results.json and requests.jsonl to --output-dir. It exits 1 when a measured request failed, was rejected at capacity or could not be scored. Results are saved as each repeat finishes: a run stopped with Ctrl-C keeps them, marked partial, and exits 130.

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
import logging
import sys

from benchmarks.benchmarker.options import add_run_arguments, run_options_from_arguments
from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.run import run
from benchmarks.dataset.prepare import DATASETS, download_dataset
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
    arguments = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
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
    else:
        try:
            results = run(arguments.benchmark, run_options_from_arguments(arguments))
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(0 if results.is_complete else 1)


if __name__ == "__main__":
    main()
