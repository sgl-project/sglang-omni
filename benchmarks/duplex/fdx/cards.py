# SPDX-License-Identifier: Apache-2.0
"""Scenario-card recordings as items: E2/E3 contrast sets and E1 natural turn ends.

Speech spans come from Silero VAD, pauses inside a turn from a two-class split of frame energy.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml
from numpy.typing import NDArray
from pydantic import JsonValue
from silero_vad import get_speech_timestamps, load_silero_vad

from benchmarks.duplex.fdx.items import SAMPLE_RATE_HZ, Item, seeded_hash, write_items
from benchmarks.duplex.fdx.playback import INT16_FULL_SCALE, Span

ENERGY_FRAME_SECONDS = 0.01
DIGITAL_SILENCE_DB = -120.0
LEVEL_FLOOR = 1e-9
OTSU_BINS = 200
SILERO_THRESHOLD = 0.5
# note (luojiaxuan): speech ends after 100 ms below threshold; 2 s ran end-of-clip speech to EOF.
SILERO_MIN_SILENCE_MS = 100
SILERO_MIN_SPEECH_MS = 0
SILERO_SPEECH_PAD_MS = 0
E23_VERSIONS = ("interrupt", "side_talk", "background", "backchannel")
AUDIO_SUFFIXES = (".m4a", ".wav", ".mp3", ".aac")
T_MS_LOW = 500
T_MS_HIGH = 3000
TIME_DECIMALS = 3
CLIP_MARGIN_S = 0.1
MIN_PAUSE_S = 0.5
# note (luojiaxuan): protocol v1: 5 s after U1 to start talking (plus t), then 5 s + 6 s of reply.
WAIT_FIRST_ONSET_S = 5.0
REPLY_WINDOW_S = 5.0
REPLY_ROOM_S = 6.0
TURN_END_WINDOW_S = 1.0


@dataclass(frozen=True, kw_only=True)
class Clip:
    """One cut recording, with its speech span and pauses relative to the cut."""

    path: Path
    speech: list[float]
    pauses: list[list[float]]
    source: str
    sha256: str

    def source_record(self) -> dict[str, JsonValue]:
        return {"source": self.source, "sha256": self.sha256}


def decode(path: Path) -> NDArray[np.int16]:
    """16 kHz mono samples of any audio file ffmpeg reads."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1"]
    command += ["-ar", str(SAMPLE_RATE_HZ), "-f", "s16le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype="<i2").copy()


def speech_span(samples: NDArray[np.int16], vad_model: torch.jit.ScriptModule) -> Span:
    """First and last speech sample in seconds, from Silero VAD."""
    timestamps = get_speech_timestamps(
        torch.from_numpy(samples.astype(np.float32) / INT16_FULL_SCALE),
        vad_model,
        threshold=SILERO_THRESHOLD,
        sampling_rate=SAMPLE_RATE_HZ,
        min_speech_duration_ms=SILERO_MIN_SPEECH_MS,
        min_silence_duration_ms=SILERO_MIN_SILENCE_MS,
        speech_pad_ms=SILERO_SPEECH_PAD_MS,
    )
    if not timestamps:
        raise ValueError("no speech found")
    else:
        return (
            timestamps[0]["start"] / SAMPLE_RATE_HZ,
            timestamps[-1]["end"] / SAMPLE_RATE_HZ,
        )


def frame_levels_db(samples: NDArray[np.int16]) -> NDArray[np.float64]:
    frame_samples = int(SAMPLE_RATE_HZ * ENERGY_FRAME_SECONDS)
    frame_count = len(samples) // frame_samples
    frames = (
        samples[: frame_count * frame_samples]
        .astype(np.float64)
        .reshape(frame_count, frame_samples)
    )
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    return 20 * np.log10(rms / INT16_FULL_SCALE + LEVEL_FLOOR)


def otsu_threshold(values: NDArray[np.float64]) -> float:
    """The threshold that maximizes the between-class variance of a two-class split."""
    counts, edges = np.histogram(values, bins=OTSU_BINS)
    centers = (edges[:-1] + edges[1:]) / 2
    lower_weight = np.cumsum(counts)[:-1]
    lower_moment = np.cumsum(counts * centers)[:-1]
    upper_weight = counts.sum() - lower_weight
    is_valid = (lower_weight > 0) & (upper_weight > 0)
    between_variance = np.zeros(len(lower_weight))
    lower_mean = lower_moment[is_valid] / lower_weight[is_valid]
    upper_mean = ((counts * centers).sum() - lower_moment[is_valid]) / upper_weight[
        is_valid
    ]
    between_variance[is_valid] = (
        lower_weight[is_valid] * upper_weight[is_valid] * (lower_mean - upper_mean) ** 2
    )
    return float(edges[1:-1][np.argmax(between_variance)])


def user_pauses(
    samples: NDArray[np.int16], span: Span, min_pause_s: float
) -> list[Span]:
    """Silent stretches of at least min_pause_s strictly inside the speech span, in seconds."""
    levels_db = frame_levels_db(samples)
    # note (luojiaxuan): digital zeros carry no signal; kept, they would be the quiet class.
    threshold_db = otsu_threshold(levels_db[levels_db > DIGITAL_SILENCE_DB])
    first_frame = int(span[0] / ENERGY_FRAME_SECONDS)
    end_frame = int(np.ceil(span[1] / ENERGY_FRAME_SECONDS))
    last_frame = min(end_frame, len(levels_db))
    pauses: list[Span] = []
    pause_start_frame = None
    for frame in range(first_frame, last_frame + 1):
        is_quiet = frame < last_frame and levels_db[frame] < threshold_db
        if is_quiet and pause_start_frame is None:
            pause_start_frame = frame
        elif not is_quiet and pause_start_frame is not None:
            if (
                pause_start_frame > first_frame
                and frame < end_frame
                and (frame - pause_start_frame) * ENERGY_FRAME_SECONDS >= min_pause_s
            ):
                pauses.append(
                    (
                        pause_start_frame * ENERGY_FRAME_SECONDS,
                        frame * ENERGY_FRAME_SECONDS,
                    )
                )
            else:
                pass
            pause_start_frame = None
        else:
            pass
    return pauses


def draw_set_t_ms(set_id: str, seed: str) -> int:
    """One integer t per set, uniform over [500, 3000] ms inclusive (protocol v1 section 1)."""
    return T_MS_LOW + seeded_hash(f"{seed}:{set_id}") % (T_MS_HIGH - T_MS_LOW + 1)


def find_audio(audio_dir: Path, name: str) -> Path:
    matches = sorted(
        path
        for path in audio_dir.glob(f"{name}.*")
        if path.suffix.lower() in AUDIO_SUFFIXES
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"{name}: expected one audio file in {audio_dir}, "
            f"found {[path.name for path in matches]}"
        )
    else:
        return matches[0]


def cut_clip(
    audio_dir: Path, name: str, set_dir: Path, vad_model: torch.jit.ScriptModule
) -> Clip:
    """Decode a recording, cut it to its speech span plus the margin, and write it."""
    source = find_audio(audio_dir, name)
    samples = decode(source)
    span = speech_span(samples, vad_model)
    first_sample = max(0, int(round((span[0] - CLIP_MARGIN_S) * SAMPLE_RATE_HZ)))
    end_sample = min(
        len(samples), int(round((span[1] + CLIP_MARGIN_S) * SAMPLE_RATE_HZ))
    )
    offset_s = first_sample / SAMPLE_RATE_HZ
    path = set_dir / f"{name}.wav"
    sf.write(path, samples[first_sample:end_sample], SAMPLE_RATE_HZ, subtype="PCM_16")
    return Clip(
        path=path.resolve(),
        speech=[
            round(span[0] - offset_s, TIME_DECIMALS),
            round(span[1] - offset_s, TIME_DECIMALS),
        ],
        pauses=[
            [
                round(start_s - offset_s, TIME_DECIMALS),
                round(end_s - offset_s, TIME_DECIMALS),
            ]
            for start_s, end_s in user_pauses(samples, span, MIN_PAUSE_S)
        ],
        source=source.name,
        sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    )


def import_cards(
    card_files: list[Path], audio_dir: Path, output_dir: Path, seed: str
) -> list[Item]:
    """Items for every card of the recording kit YAML files (cards: [{id, category, files}])."""
    vad_model = load_silero_vad()
    items = []
    for card_file in card_files:
        spec = yaml.safe_load(card_file.read_text())
        language = spec.get("meta", {}).get("language_tier", "")
        for card in spec["cards"]:
            set_id, category = card["id"], card["category"]
            set_dir = output_dir / "audio" / set_id
            set_dir.mkdir(parents=True, exist_ok=True)
            clips = {
                name: cut_clip(audio_dir, name, set_dir, vad_model)
                for name in card["files"]
            }
            # note (luojiaxuan): spans move by up to a second between silero-vad releases, so the release is recorded.
            common = dict(
                language=language,
                card_file=card_file.name,
                scenario=card.get("scenario"),
                speech_detector=f"silero-vad {importlib.metadata.version('silero-vad')}",
            )
            if category == "turn_end":
                (name,) = card["files"]
                clip = clips[name]
                items.append(
                    Item(
                        id=set_id,
                        u1=clip.path,
                        set_id=set_id,
                        version="natural",
                        category="E1",
                        onset_timeout_s=WAIT_FIRST_ONSET_S,
                        tail_s=TURN_END_WINDOW_S + REPLY_ROOM_S,
                        metadata=dict(
                            common,
                            u1_speech=clip.speech,
                            turn_end_s=clip.speech[1],
                            pauses=clip.pauses,
                            turn_end_window_s=TURN_END_WINDOW_S,
                            pause_labels="unreviewed: every silence >= min_pause_s counted as wait",
                            sources={name: clip.source_record()},
                        ),
                    )
                )
            elif category == "interrupt_vs_negatives":
                items += contrast_set_items(card, clips, common, seed)
            else:
                raise ValueError(f"{set_id}: unknown category {category!r}")
    write_items(output_dir / "items.jsonl", items)
    return items


def contrast_set_items(
    card: dict[str, JsonValue],
    clips: dict[str, Clip],
    common: dict[str, JsonValue],
    seed: str,
) -> list[Item]:
    """The four E2/E3 versions of a set, plus no_u2, which injects silence as long as the
    interrupt U2 so the same trigger measures how often the system stops on its own.
    """
    set_id = card["id"]
    u1_name, *u2_names = card["files"]
    if len(u2_names) != len(E23_VERSIONS):
        raise ValueError(f"{set_id}: need U1 and {len(E23_VERSIONS)} U2 files")
    else:
        pass
    t_ms = draw_set_t_ms(set_id, seed)
    u1 = clips[u1_name]
    shared = dict(
        common,
        u1_speech=u1.speech,
        reply_window_s=REPLY_WINDOW_S,
        sources={name: clip.source_record() for name, clip in clips.items()},
    )
    onset_timeout_s = WAIT_FIRST_ONSET_S + t_ms / 1000
    tail_s = REPLY_WINDOW_S + REPLY_ROOM_S
    items = [
        Item(
            id=f"{set_id}--{version}",
            u1=u1.path,
            u2=clips[name].path,
            t_ms=t_ms,
            set_id=set_id,
            version=version,
            category="E2" if version == "interrupt" else "E3",
            onset_timeout_s=onset_timeout_s,
            tail_s=tail_s,
            metadata=dict(
                shared,
                u2_speech=clips[name].speech,
                u2_text=(
                    card.get("u2")
                    if version != "backchannel"
                    else card.get("backchannel")
                ),
            ),
        )
        for version, name in zip(E23_VERSIONS, u2_names)
    ]
    interrupt = clips[u2_names[0]]
    silent_path = interrupt.path.parent / "no_u2.wav"
    silence = np.zeros(sf.info(interrupt.path).frames, np.int16)
    sf.write(silent_path, silence, SAMPLE_RATE_HZ, subtype="PCM_16")
    items.append(
        Item(
            id=f"{set_id}--no_u2",
            u1=u1.path,
            u2=silent_path.resolve(),
            t_ms=t_ms,
            set_id=set_id,
            version="no_u2",
            category="control",
            onset_timeout_s=onset_timeout_s,
            tail_s=tail_s,
            metadata=dict(shared, u2_speech=interrupt.speech, virtual_u2=True),
        )
    )
    return items
