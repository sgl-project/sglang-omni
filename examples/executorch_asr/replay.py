"""Measure how long the final text of a dictation takes on one NVIDIA GPU, with previews while the user speaks."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from benchmark import (
    LENGTH_BUCKETS_SECONDS,
    SAMPLE_RATE,
    Recognizer,
    Transcription,
    error_rate,
    gpu_name,
    load_clips,
    spread_by_length,
)


@dataclass(kw_only=True)
class Dictation:
    final: Transcription
    final_latency_ms: float
    preview_ms: list[float]


def dictate(
    recognizer: Recognizer, samples: np.ndarray, interval: float, speed: float
) -> Dictation:
    """Play a recording to the recognizer, with a preview after every interval seconds of new audio."""
    recognizer.forget()
    guess: list[int] = []
    preview_ms: list[float] = []
    end = len(samples) / SAMPLE_RATE
    # note (XXXXRT): both are times in the recording. A preview takes as much of it as at normal speed; only the pauses between previews are shortened.
    now, next_preview = 0.0, interval
    while next_preview < end:
        time.sleep((next_preview - now) / speed)
        heard = samples[: int(next_preview * SAMPLE_RATE)]
        # note (XXXXRT): the end of the recording stops a preview, which could otherwise delay the final text by seconds if the model repeats itself.
        preview = recognizer.transcribe(heard, guess, 1e3 * (end - next_preview))
        tokens = [x for x in preview.tokens if x not in recognizer.stop_token_ids]
        was_stopped = len(tokens) == len(preview.tokens)
        guess = tokens + guess[len(tokens) :] if was_stopped else tokens
        preview_ms.append(preview.total_ms)
        now = next_preview + preview.total_ms / 1e3
        next_preview = max(now, next_preview + interval)
    time.sleep(max(0.0, end - now) / speed)
    final = recognizer.transcribe(samples, guess)
    # note (XXXXRT): a preview only stops between two decoding rounds, and the final text waits for that.
    waited_ms = 1e3 * max(0.0, now - end)
    return Dictation(
        final=final,
        final_latency_ms=waited_ms + final.total_ms,
        preview_ms=preview_ms,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder of the exported programs")
    parser.add_argument(
        "--no-cuda-graph", action="store_true", help="start every kernel separately"
    )
    parser.add_argument(
        "--no-fixed-lengths",
        action="store_true",
        help="run every program at the exact length",
    )
    parser.add_argument("--every", type=int, default=8, help="use every n-th clip")
    parser.add_argument(
        "--speed", type=float, default=8, help="how much faster to play the clips"
    )
    parser.add_argument(
        "--interval", type=float, default=1, help="seconds of audio between previews"
    )
    parser.add_argument("--output", type=Path, help="write every result to this JSONL")
    arguments = parser.parse_args()

    clips = load_clips(arguments.every)
    free_before, _ = torch.cuda.mem_get_info()
    recognizer = Recognizer(
        arguments.folder, not arguments.no_cuda_graph, not arguments.no_fixed_lengths
    )
    for clip in spread_by_length(clips):
        dictate(recognizer, clip.samples, arguments.interval, speed=1e3)

    whole: list[Transcription] = []
    dictations: list[Dictation] = []
    for clip in clips:
        dictations.append(
            dictate(recognizer, clip.samples, arguments.interval, arguments.speed)
        )
        recognizer.forget()
        whole.append(recognizer.transcribe(clip.samples))
    free_after, _ = torch.cuda.mem_get_info()
    if arguments.output:
        with arguments.output.open("w", encoding="utf-8") as file:
            for clip, result, dictation in zip(clips, whole, dictations):
                row = {"clip": clip.path.name, "seconds": clip.seconds}
                row |= {"whole": asdict(result), "dictation": asdict(dictation)}
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n{arguments.folder.name}, {gpu_name()}\n")
    print("| Audio | Clips | Without previews | Final latency | 90th percentile |")
    print("|---|---|---|---|---|")
    for low, high in (*LENGTH_BUCKETS_SECONDS, (0, 100)):
        bucket = [i for i, c in enumerate(clips) if low <= c.seconds < high]
        if not bucket:
            continue
        latencies = [dictations[i].final_latency_ms for i in bucket]
        print(
            f"| {low}-{high} s | {len(bucket)} "
            f"| {statistics.mean(whole[i].total_ms for i in bucket):.1f} ms "
            f"| {statistics.mean(latencies):.1f} ms "
            f"| {np.percentile(latencies, 90):.1f} ms |"
        )
    preview_ms = [ms for dictation in dictations for ms in dictation.preview_ms]
    whole_errors = error_rate(clips, [result.text for result in whole])
    final_errors = error_rate(clips, [x.final.text for x in dictations])
    print(
        f"\nPreview: {statistics.mean(preview_ms):.1f} ms. "
        f"Error rate: {whole_errors:.2f}% without previews, {final_errors:.2f}% with. "
        f"GPU memory: {(free_before - free_after) / 2**20:.0f} MiB."
    )
    fixed_uses = f"{len(recognizer.fixed_prefills)} steps of the prefill"
    if recognizer.is_moss:
        windows = recognizer.thinned_windows.values()
        fixed_steps = sum(window.is_fixed for window in windows)
        fixed_uses += f" and {fixed_steps} of {len(windows)} of the encoder"
    print(f"Fixed lengths in use: {fixed_uses}.")


if __name__ == "__main__":
    main()
