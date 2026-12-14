# SPDX-License-Identifier: Apache-2.0
"""Score the audio a speech benchmark saved: `python -m benchmarks score` transcribes and rates each pass of a run.

Generation and scoring are two commands because scoring needs the GPU the TTS server holds: `run` measures speed, `score` adds WER, speaker similarity and UTMOS to the same results.json.
"""

from __future__ import annotations

import json
import socket
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit

from benchmarks.benchmarker.registry import BENCHMARKS
from benchmarks.benchmarker.results import (
    RESULTS_FILE,
    RepeatResult,
    aggregate_repeats,
    read_results,
    write_results,
)
from benchmarks.benchmarker.utils import managed_omni_server
from benchmarks.tasks.asr import (
    DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    QWEN3_ASR_MODEL_PATH,
)
from benchmarks.tasks.tts import run_seedtts_similarity, run_seedtts_utmos
from benchmarks.tasks.tts_benchmark import speech_repeat
from benchmarks.tasks.tts_seedtts import (
    TtsSeedttsBenchmarkConfig,
    run_tts_seedtts_transcribe,
)

SCORE_METRICS = ("wer", "similarity", "utmos")


def has_saved_audio(directory: Path) -> bool:
    """Whether a pass kept any generated clip; a soak lists its requests without one."""
    generated = directory / "generated.json"
    return generated.is_file() and any(
        entry.get("wav_path") for entry in json.loads(generated.read_text())
    )


def free_local_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def score(
    results_dir: Path,
    *,
    metrics: list[str],
    asr_base_url: str | None = None,
    asr_model: str = QWEN3_ASR_MODEL_PATH,
    asr_concurrency: int = DEFAULT_ASR_TRANSCRIBE_CONCURRENCY,
    device: str = "cuda:0",
    similarity_checkpoint: str | None = None,
    server_timeout_s: int = 1200,
    benchmark_id: str | None = None,
    max_samples: int | None = None,
) -> list[RepeatResult]:
    """Score the saved audio of a run, add each metric to its results.json, and return its passes.

    wer transcribes through an ASR server, one this starts unless asr_base_url names a running one; similarity and utmos load their models in this process. A directory that is one pass with no results.json, as a CI test saves, is scored in place under benchmark_id.
    """
    is_run = (results_dir / RESULTS_FILE).is_file()
    if is_run:
        results = read_results(results_dir)
        benchmark = BENCHMARKS[results.benchmark]
        passes = [
            (repeat, results_dir / repeat.details["output_dir"])
            for load in results.loads
            for repeat in load.repeats
        ]
    elif benchmark_id is None:
        raise ValueError(
            f"{results_dir} has no {RESULTS_FILE}; name its benchmark with --benchmark to score it as one pass"
        )
    else:
        benchmark = BENCHMARKS[benchmark_id]
        saved_pass = json.loads((results_dir / "speed_results.json").read_text())
        passes = [
            (
                speech_repeat(saved_pass, repeat=1, output_dir=results_dir)[0],
                results_dir,
            )
        ]
    unsaved = [
        str(directory) for _, directory in passes if not has_saved_audio(directory)
    ]
    if unsaved:
        raise ValueError(f"no saved audio to score in {unsaved}; a soak saves none")
    else:
        pass

    def pass_config(directory: Path) -> TtsSeedttsBenchmarkConfig:
        """The settings the pass was generated with, read back from what it saved, plus how to score it."""
        saved = json.loads((directory / "speed_results.json").read_text())["config"]
        fields = TtsSeedttsBenchmarkConfig.__dataclass_fields__
        generated_with = {
            name: value
            for name, value in saved.items()
            if name in fields and name not in ("mixture", "max_samples")
        }
        return TtsSeedttsBenchmarkConfig(
            **{
                **generated_with,
                # note (wilsonzheng0327): a mixture or uncapped pass saves no single concurrency.
                "concurrency": saved.get("concurrency") or 0,
                "stream": bool(saved.get("stream")),
                "request_rate": saved.get("request_rate") or float("inf"),
            },
            lang=benchmark.dataset.language,
            output_dir=str(directory),
            asr_model_path=asr_model,
            asr_concurrency=asr_concurrency,
            device=device,
            similarity_checkpoint=similarity_checkpoint,
        )

    def save() -> None:
        """Rewrite results.json, so a metric that fails later loses none of the ones before it."""
        if is_run:
            results.loads = [
                aggregate_repeats(
                    load.concurrency,
                    load.repeats,
                    name=load.name,
                    rejections_expected=load.rejections_expected,
                )
                for load in results.loads
            ]
            write_results(results, results_dir)
        else:
            pass

    def transcribe_all(port: int) -> None:
        for repeat, directory in passes:
            summary = run_tts_seedtts_transcribe(
                pass_config(directory), asr_router_port=port
            )["wer_summary"]
            is_rated = summary["evaluated"] > 0
            error_rate = "cer" if benchmark.dataset.language == "zh" else "wer"
            repeat.accuracy.update(
                {
                    # note (wilsonzheng0327): a pass with no transcribed clip has no error rate, not a perfect one.
                    error_rate: summary["wer_corpus"] if is_rated else None,
                    "per_sample_max": (
                        summary["wer_per_sample_max"] if is_rated else None
                    ),
                    "wer_below_50_corpus": (
                        summary["wer_below_50_corpus"] if is_rated else None
                    ),
                    "n_above_50_pct_wer": summary["n_above_50_pct_wer"],
                }
            )
            # note (wilsonzheng0327): a clip that generated but could not be transcribed is skipped, not scored.
            if "mixture" in repeat.details:
                # note (wilsonzheng0327): a mixture counts the requests of its measured window, and its saved audio also covers the settle and drain around it, so the two do not add up.
                pass
            else:
                repeat.scored = summary["evaluated"]
                repeat.skipped = (
                    repeat.requests - repeat.failed - repeat.rejected - repeat.scored
                )
            repeat.details["wer_summary"] = summary
            save()

    if "wer" in metrics and asr_base_url is not None:
        address = urlsplit(asr_base_url)
        if address.hostname not in ("127.0.0.1", "localhost") or address.port is None:
            raise ValueError(
                "--asr-base-url must be http://127.0.0.1:<port>: the transcription client only reaches a local server"
            )
        else:
            transcribe_all(address.port)
    elif "wer" in metrics:
        port = free_local_port()
        with managed_omni_server(
            model_path=asr_model,
            port=port,
            host="127.0.0.1",
            log_file=results_dir / "asr_server.log",
            timeout=server_timeout_s,
            wait_for_gpu_release=False,
        ):
            transcribe_all(port)
    else:
        pass
    for repeat, directory in passes:
        if "similarity" in metrics:
            # note (wilsonzheng0327): only similarity limits rows; None rates every clip the pass generated, a number only the first rows of the dataset.
            summary = run_seedtts_similarity(
                replace(pass_config(directory), max_samples=max_samples)
            )["summary"]
            repeat.accuracy["speaker_similarity"] = summary["speaker_similarity_mean"]
            repeat.details["similarity_summary"] = summary
            save()
        else:
            pass
        if "utmos" in metrics:
            summary = run_seedtts_utmos(pass_config(directory), log_per_sample=True)[
                "summary"
            ]
            repeat.accuracy["utmos"] = summary["utmos_mean"]
            repeat.details["utmos_summary"] = summary
            save()
        else:
            pass
    for repeat, directory in passes:
        print(
            f"[{directory.name} rep={repeat.repeat}] scored={repeat.scored}/{repeat.requests} "
            + " ".join(f"{name}={value}" for name, value in repeat.accuracy.items())
        )
    return [repeat for repeat, _ in passes]
