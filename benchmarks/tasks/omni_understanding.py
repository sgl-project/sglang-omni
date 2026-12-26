# SPDX-License-Identifier: Apache-2.0
"""The omni understanding benchmarks as one family: load a dataset's samples, make its send function, score its replies."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import JsonValue

from benchmarks.benchmarker.data import RequestResult
from benchmarks.benchmarker.runner import SendFn
from benchmarks.dataset.mmar import MmarSample, load_mmar_samples
from benchmarks.dataset.mmau import MmauSample, load_mmau_samples
from benchmarks.dataset.mmmu import MMMUSample, load_mmmu_samples
from benchmarks.dataset.mmsu import MmsuSample, load_mmsu_samples
from benchmarks.dataset.videomme import (
    VideoMMESample,
    load_videoamme_samples,
    load_videomme_samples,
)
from benchmarks.metrics.mmmu import compute_mmmu_metrics
from benchmarks.metrics.mmsu import compute_mmsu_metrics
from benchmarks.metrics.video import compute_videomme_metrics
from benchmarks.tasks.audio_understanding import build_mmsu_results, make_mmsu_send_fn
from benchmarks.tasks.video_understanding import (
    VIDEOAMME_REQUEST_TEXT,
    build_videomme_result_records,
    make_video_send_fn,
)
from benchmarks.tasks.visual_understand import (
    build_mmmu_result_records,
    make_mmmu_send_fn,
)

OmniLoader = Literal["mmsu", "mmau", "mmar", "mmmu", "videomme", "videoamme"]
OmniSample = MmsuSample | MmauSample | MmarSample | MMMUSample | VideoMMESample

MMMU_FULL_REPO_ID = "MMMU/MMMU"
AUDIO_LOADERS = ("mmsu", "mmau", "mmar")
VIDEO_LOADERS = ("videomme", "videoamme")
# note (wilsonzheng0327): the row fields --subset can filter on, per dataset.
SUBSET_FIELDS: dict[str, tuple[str, ...]] = {
    "mmsu": ("task", "category"),
    "mmau": ("task", "category"),
    "mmar": ("category", "modality"),
}
VIDEO_OPTIONS = (
    "video_fps",
    "video_max_frames",
    "video_min_pixels",
    "video_max_pixels",
    "video_total_pixels",
)


@dataclass(kw_only=True)
class OmniOptions:
    """Options only the omni benchmarks take. None leaves the benchmark's or the server's default."""

    prompt: str | None = None
    video_fps: float | None = None
    video_max_frames: int | None = None
    video_min_pixels: int | None = None
    video_max_pixels: int | None = None
    video_total_pixels: int | None = None


def add_omni_arguments(group: argparse._ArgumentGroup) -> None:
    group.add_argument(
        "--prompt",
        default=None,
        help="Instruction in place of the benchmark's own (MMSU, MMAU, MMAR, MMMU).",
    )
    group.add_argument("--video-fps", type=float, default=None)
    group.add_argument("--video-max-frames", type=int, default=None)
    group.add_argument("--video-min-pixels", type=int, default=None)
    group.add_argument("--video-max-pixels", type=int, default=None)
    group.add_argument("--video-total-pixels", type=int, default=None)


def parse_subset(subset: str | None, loader: OmniLoader) -> dict[str, list[str]]:
    """Read --subset category=a,category=b,task=c into the values to keep per field."""
    fields = SUBSET_FIELDS.get(loader, ())
    selected: dict[str, list[str]] = {}
    for item in (subset or "").split(","):
        name, separator, value = item.strip().partition("=")
        if not item.strip():
            continue
        elif not fields:
            raise ValueError("this benchmark has no --subset filter")
        elif not separator or name not in fields or not value:
            raise ValueError(
                f"--subset for this benchmark takes name=value with a name in {fields}, got {item!r}"
            )
        else:
            selected.setdefault(name, []).append(value)
    return selected


def check_omni_options(
    loader: OmniLoader, options: OmniOptions, *, stream: bool
) -> None:
    """Refuse an option the benchmark's request cannot carry, before anything loads."""
    video_options = [
        name for name in VIDEO_OPTIONS if getattr(options, name) is not None
    ]
    if loader in VIDEO_LOADERS and (stream or options.prompt is not None):
        raise ValueError("the video benchmarks take no --stream or --prompt")
    elif loader not in VIDEO_LOADERS and video_options:
        raise ValueError(f"only the video benchmarks take {video_options}")
    else:
        pass


def load_omni_samples(
    loader: OmniLoader,
    *,
    source: str,
    split: str | None,
    max_samples: int | None,
    seed: int | None,
    subset: str | None,
    prompt: str | None,
) -> list[OmniSample]:
    """Load one dataset's samples; --seed shuffles MMSU, MMAU and MMAR before --max-samples cuts them."""
    selected = parse_subset(subset, loader)
    if loader == "mmsu":
        return load_mmsu_samples(
            max_samples=max_samples,
            task_names=selected.get("task"),
            categories=selected.get("category"),
            seed=seed,
            repo_id=source,
        )
    elif loader == "mmau":
        return load_mmau_samples(
            max_samples=max_samples,
            categories=selected.get("category"),
            tasks=selected.get("task"),
            seed=seed,
            repo_id=source,
            split=split,
        )
    elif loader == "mmar":
        # note (wilsonzheng0327): a directory as the source is MMAR audio already unpacked there.
        is_audio_root = os.path.isdir(source)
        return load_mmar_samples(
            max_samples=max_samples,
            categories=selected.get("category"),
            modalities=selected.get("modality"),
            seed=seed,
            split=split,
            **({"audio_root": source} if is_audio_root else {"repo_id": source}),
        )
    elif loader == "mmmu":
        return load_mmmu_samples(
            max_samples,
            # note (wilsonzheng0327): the full set has one config per subject, which its loader joins.
            repo_id=None if source == MMMU_FULL_REPO_ID else source,
            instruction_override=prompt,
        )
    elif loader == "videomme":
        return load_videomme_samples(max_samples, repo_id=source, split=split)
    else:
        return load_videoamme_samples(max_samples, repo_id=source, split=split)


def make_omni_send_fn(
    loader: OmniLoader,
    model: str,
    api_url: str,
    *,
    max_tokens: int,
    temperature: float,
    seed: int | None,
    stream: bool,
    prompt: str | None,
    options: OmniOptions,
) -> SendFn:
    if loader in AUDIO_LOADERS:
        return make_mmsu_send_fn(
            model,
            api_url,
            modalities=["text"],
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            stream=stream,
            **({"prompt": prompt} if prompt else {}),
        )
    elif loader == "mmmu":
        return make_mmmu_send_fn(
            model,
            api_url,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            stream=stream,
        )
    else:
        return make_video_send_fn(
            model,
            api_url,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            enable_audio_input=loader == "videoamme",
            fixed_prompt=VIDEOAMME_REQUEST_TEXT if loader == "videoamme" else None,
            **{name: getattr(options, name) for name in VIDEO_OPTIONS},
        )


def score_omni(
    loader: OmniLoader, samples: list[OmniSample], outputs: list[RequestResult]
) -> tuple[dict[str, JsonValue], list[dict[str, JsonValue]], float]:
    """Each dataset's own answer matching: its summary, one record per request, and the accuracy over every request sent."""
    if loader in AUDIO_LOADERS:
        results = build_mmsu_results(outputs, samples, ["text"])
        summary = compute_mmsu_metrics(results)
        return (
            summary,
            [asdict(result) for result in results],
            summary["overall_accuracy"],
        )
    elif loader == "mmmu":
        records = build_mmmu_result_records(samples, outputs)
        summary = compute_mmmu_metrics(records)
    else:
        records = build_videomme_result_records(samples, outputs)
        summary = compute_videomme_metrics(records)
    return summary, [dict(record) for record in records], summary["accuracy"]
