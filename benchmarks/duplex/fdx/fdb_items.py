# SPDX-License-Identifier: Apache-2.0
"""Full-Duplex-Bench overlap samples as U1/U2 items, and runs laid out as its dataset tree.

U1 runs to the user's speech end before the event and U2 is the event; open loop replays the input.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
from numpy.typing import NDArray

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, seeded_hash, write_items
from benchmarks.duplex.fdx.playback import (
    INT16_FULL_SCALE,
    dbfs_to_amplitude,
    resample,
    to_int16,
)

FdbVersion = Literal["1.0", "1.5"]
V15_SUBSETS = (
    "user_interruption",
    "user_backchannel",
    "talking_to_other",
    "background_speech",
)
V15_ANNOTATION = "metadata.json"
V10_ANNOTATIONS = {"synthetic_user_interruption": "interrupt.json"}
SPEECH_DBFS = -40.0
SPEECH_FRAME_SAMPLES = SAMPLE_RATE_HZ // 100
U1_END_MARGIN_SAMPLES = SAMPLE_RATE_HZ // 20
MIN_U1_SAMPLES = SAMPLE_RATE_HZ // 10
T_MS_SEED = "fdb-v2-t"
T_MS_LOW = 500
T_MS_HIGH = 3000
HASH_RANGE = 2**64


def to_16k_mono(path: Path) -> NDArray[np.int16]:
    samples, sample_rate_hz = sf.read(path, always_2d=True)
    mono = resample(samples.mean(axis=1), sample_rate_hz, SAMPLE_RATE_HZ)
    return to_int16(mono * INT16_FULL_SCALE)


def speech_end_sample(samples: NDArray[np.int16], event_start_sample: int) -> int:
    """50 ms after the last voiced 10 ms frame before the event, so arming follows the user."""
    threshold = dbfs_to_amplitude(SPEECH_DBFS)
    voiced_until = 0
    for offset in range(0, min(event_start_sample, len(samples)), SPEECH_FRAME_SAMPLES):
        frame = samples[offset : offset + SPEECH_FRAME_SAMPLES].astype(np.float64)
        if np.sqrt(np.mean(frame * frame)) >= threshold:
            voiced_until = offset + SPEECH_FRAME_SAMPLES
        else:
            pass
    return min(event_start_sample, voiced_until + U1_END_MARGIN_SAMPLES)


def draw_item_t_ms(item_id: str) -> int:
    """A seeded draw, uniform over [500, 3000] ms."""
    digest = seeded_hash(f"{T_MS_SEED}:{item_id}")
    return round(T_MS_LOW + (T_MS_HIGH - T_MS_LOW) * digest / HASH_RANGE)


def numeric_sample_order(path: Path) -> tuple[bool, int, str]:
    # note (Junnan Li): the benchmark takes the first N in numeric sample-ID order (1, 2, ..., 10).
    return (
        not path.name.isdigit(),
        int(path.name) if path.name.isdigit() else 0,
        path.name,
    )


def import_fdb(
    source_dir: Path,
    output_dir: Path,
    version: FdbVersion,
    per_subset: int | None,
    subsets: list[str] | None,
) -> list[Item]:
    annotations = (
        {subset: V15_ANNOTATION for subset in V15_SUBSETS}
        if version == "1.5"
        else V10_ANNOTATIONS
    )
    selected = [
        (subset, annotation_name)
        for subset, annotation_name in annotations.items()
        if not subsets or subset in subsets
    ]
    items = []
    for subset, annotation_name in selected:
        sample_dirs = sorted(
            (path for path in (source_dir / subset).glob("*") if path.is_dir()),
            key=numeric_sample_order,
        )
        taken = 0
        for sample_dir in sample_dirs:
            if per_subset is not None and taken >= per_subset:
                break
            else:
                pass
            annotation = json.loads((sample_dir / annotation_name).read_text())
            if version == "1.5":
                event_start_s, event_end_s = annotation["timestamps"]
            elif not isinstance(annotation, list) or len(annotation) != 1:
                continue
            else:
                event_start_s, event_end_s = annotation[0]["timestamp"]
            samples = to_16k_mono(sample_dir / "input.wav")
            event_start_sample = int(round(event_start_s * SAMPLE_RATE_HZ))
            event_end_sample = int(round(event_end_s * SAMPLE_RATE_HZ))
            u1_end_sample = speech_end_sample(samples, event_start_sample)
            if (
                u1_end_sample <= MIN_U1_SAMPLES
                or event_end_sample <= event_start_sample
            ):
                continue
            else:
                pass
            item_id = f"{subset}--{sample_dir.name}"
            audio_dir = output_dir / "audio" / item_id
            audio_dir.mkdir(parents=True, exist_ok=True)
            for name, clip in (
                ("u1.wav", samples[:u1_end_sample]),
                ("u2.wav", samples[event_start_sample:event_end_sample]),
                ("original.wav", samples),
            ):
                sf.write(audio_dir / name, clip, SAMPLE_RATE_HZ, subtype="PCM_16")
            items.append(
                Item(
                    id=item_id,
                    u1=(audio_dir / "u1.wav").resolve(),
                    u2=(audio_dir / "u2.wav").resolve(),
                    t_ms=draw_item_t_ms(item_id),
                    set_id=sample_dir.name,
                    version=subset,
                    category=f"fdb-v{version}",
                    open_loop_u2_s=event_start_s,
                    open_loop_audio=(audio_dir / "original.wav").resolve(),
                    metadata=dict(
                        source=str(sample_dir),
                        event_span_s=[event_start_s, event_end_s],
                        u1_trimmed_end_s=u1_end_sample / SAMPLE_RATE_HZ,
                        original_duration_s=len(samples) / SAMPLE_RATE_HZ,
                    ),
                )
            )
            taken += 1
    if not items:
        raise ValueError(f"no FDB v{version} samples under {source_dir}")
    else:
        write_items(output_dir / "items.jsonl", items)
        return items


def export_fdb(run_dir: Path, output_dir: Path, repeat: int) -> int:
    """Lay out the ok sessions of one repeat as subset/sample/{input,output}.wav."""
    exported = 0
    for line in (run_dir / "results.jsonl").read_text().splitlines():
        result = json.loads(line)
        if result["status"] != "ok" or result.get("repeat", 1) != repeat:
            continue
        else:
            pass
        subset, sample = result["id"].split("--", 1)
        session_dir = run_dir / "sessions" / result["id"] / f"r{repeat}"
        sample_dir = output_dir / subset / sample
        sample_dir.mkdir(parents=True)
        replayed = result.get("replayed")
        shutil.copyfile(
            replayed if replayed else session_dir / "input.wav",
            sample_dir / "input.wav",
        )
        # note (Junnan Li): FDB scores output.wav over the input's length, not the tail fdx adds.
        input_frames = sf.info(sample_dir / "input.wav").frames
        output, sample_rate_hz = sf.read(session_dir / "output.wav", dtype="int16")
        sf.write(
            sample_dir / "output.wav",
            output[:input_frames],
            sample_rate_hz,
            subtype="PCM_16",
        )
        exported += 1
    return exported
