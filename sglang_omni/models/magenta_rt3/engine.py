# SPDX-License-Identifier: Apache-2.0
# Adapted from magenta/magenta-realtime, Copyright 2026 Google LLC (Apache-2.0).
"""Magenta RealTime 3 streams on one device: the language model and the SpectroStream codec, one row per stream."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from sglang_omni.models.magenta_rt3.architecture import (
    LANGUAGE_MODEL_CHECKPOINT,
    MAGENTA_RT3_REVISION,
    MASKED_TOKEN,
    MRT3_BASE,
    OUTPUT_GAIN,
    SERVING_FILE_PATTERNS,
    SILENT_SPECTROSTREAM_TOKENS,
    SPECTROSTREAM_DIRECTORY,
)
from sglang_omni.models.magenta_rt3.components.depthformer import (
    MagentaRT3LanguageModel,
)
from sglang_omni.models.magenta_rt3.components.frame_graph import MagentaRT3FrameRunner
from sglang_omni.models.magenta_rt3.components.spectrostream import (
    AUDIO_CHANNELS,
    SAMPLES_PER_FRAME,
    SpectroStreamCodec,
    load_spectrostream_codec,
)
from sglang_omni.models.magenta_rt3.components.spectrostream_graph import (
    SpectroStreamSlots,
)
from sglang_omni.models.magenta_rt3.config import MAX_STREAMS
from sglang_omni.models.magenta_rt3.controls import MagentaRT3Controls
from sglang_omni.platforms.npu import validate_npu_graph_environment

# Note (Junnan Li): One fixed row count for every step of every deployment: bfloat16 kernels pick their reduction by row count, so a stream reproduces only at a fixed count, and a step costs nearly the same at one row as at this many.
STEP_ROWS = MAX_STREAMS
# Note (Junnan Li): The precision the language model was checked in against the reference (argmax 96.5% vs reference bfloat16).
LANGUAGE_MODEL_DTYPE = torch.bfloat16
INT16_MAX = 32767


@dataclass(kw_only=True)
class StreamRow:
    """Host-side record of one open stream."""

    controls: MagentaRT3Controls
    frames_received: int = 0
    frames_generated: int = 0
    is_forced_silent: bool = False


class MagentaRT3StreamEngine:
    """Open streams each own one language-model row and the codec slot of the same index.

    Every step runs the codec and the language model on groups of exactly
    STEP_ROWS rows, the chosen streams padded with rows reserved for padding, so
    the kernels, and with them a stream's output, depend neither on the streams
    beside it nor on the deployment's stream count. A stream that is not chosen is
    not touched.
    """

    def __init__(
        self,
        model: MagentaRT3LanguageModel,
        codec: SpectroStreamCodec,
        *,
        max_rows: int,
    ) -> None:
        device = codec.device
        self.model = model
        self.max_rows = max_rows
        self.state = model.allocate_state(max_rows + STEP_ROWS)
        self.slots = SpectroStreamSlots(
            codec,
            num_slots=max_rows + STEP_ROWS,
            graph_batch_size=STEP_ROWS,
            encode_codebook_count=MRT3_BASE.input_audio_codebooks,
            decode_codebook_count=MRT3_BASE.output_codebooks,
        )
        self.padding_rows = [self.slots.acquire() for _ in range(STEP_ROWS)]
        self.runner = MagentaRT3FrameRunner(model, self.state, batch_size=STEP_ROWS)
        self.rows: dict[int, StreamRow] = {}
        self.input_waveform = torch.zeros(
            (STEP_ROWS, SAMPLES_PER_FRAME, AUDIO_CHANNELS), device=device
        )
        self.silent_codes = torch.tensor(SILENT_SPECTROSTREAM_TOKENS, device=device)

    @property
    def device(self) -> torch.device:
        return self.input_waveform.device

    @torch.inference_mode()
    def open_row(self, controls: MagentaRT3Controls) -> int:
        row = self.slots.acquire()
        assert row is not None, "every row is taken"
        self.model.reset_streams(self.state, torch.tensor([row], device=self.device))
        self.rows[row] = StreamRow(controls=controls)
        try:
            self.configure({row: controls})
        except Exception:
            self.close_row(row)
            raise
        return row

    def close_row(self, row: int) -> None:
        self.rows.pop(row)
        self.slots.release(row)

    @torch.inference_mode()
    def configure(self, controls_by_row: dict[int, MagentaRT3Controls]) -> None:
        """Set the controls of open rows; they apply from the rows' next frame."""
        rows = list(controls_by_row)
        controls = list(controls_by_row.values())
        device = self.device
        self.model.configure_streams(
            self.state,
            torch.tensor(rows, device=device),
            style_tokens=torch.tensor(
                [control.style_tokens for control in controls], device=device
            ),
            role=torch.tensor([control.role for control in controls], device=device),
            guidance_scales=torch.tensor(
                [
                    [
                        control.style_guidance_scale,
                        control.audio_guidance_scale,
                        control.role_guidance_scale,
                    ]
                    for control in controls
                ],
                device=device,
            ),
            temperature=torch.tensor(
                [control.temperature for control in controls], device=device
            ),
            top_k=torch.tensor([control.top_k for control in controls], device=device),
            distance_alpha=torch.tensor(
                [control.distance_alpha for control in controls], device=device
            ),
            sampling_seed=torch.tensor(
                [control.seed for control in controls], device=device
            ),
        )
        for row, control in controls_by_row.items():
            self.rows[row].controls = control

    def host_indices(self, indices: list[int]) -> torch.Tensor:
        """Indices on the host, in page-locked memory when the device copies from it asynchronously."""
        return torch.tensor(indices, pin_memory=self.device.type != "cpu")

    def device_indices(self, indices: list[int]) -> torch.Tensor:
        return self.host_indices(indices).to(self.device, non_blocking=True)

    @torch.inference_mode()
    def step(self, rows: list[int], waveform: torch.Tensor) -> torch.Tensor:
        """One frame [B, 1920, 2] of float32 input for B distinct open rows → [B, 1920, 2] output on the device.

        A stream's first frame only primes the encoder, whose first output
        describes no audio, and yields silence: the stream's output lags its
        input by one frame. No host sync.
        """
        assert 0 < len(rows) <= self.max_rows, (len(rows), self.max_rows)
        outputs: list[torch.Tensor] = []
        for group_start in range(0, len(rows), STEP_ROWS):
            group_rows = rows[group_start : group_start + STEP_ROWS]
            group_waveform = waveform[group_start : group_start + STEP_ROWS]
            group_size = len(group_rows)
            padding = self.padding_rows[: STEP_ROWS - group_size]
            self.input_waveform[:group_size].copy_(group_waveform, non_blocking=True)
            audio_codes = self.slots.encode_step(
                self.input_waveform, group_rows + padding
            )
            group_output = torch.zeros(
                (group_size, SAMPLES_PER_FRAME, AUDIO_CHANNELS), device=self.device
            )
            generating = [
                position
                for position, row in enumerate(group_rows)
                if self.rows[row].frames_received > 0
            ]
            if generating:
                generating_rows = [group_rows[position] for position in generating]
                for row in generating_rows:
                    stream = self.rows[row]
                    is_forced_silent = (
                        stream.controls.forced_silence
                        or stream.frames_generated
                        < stream.controls.forced_silence_frames
                    )
                    if is_forced_silent != stream.is_forced_silent:
                        self.state.forced_codes[row] = (
                            self.silent_codes if is_forced_silent else MASKED_TOKEN
                        )
                        stream.is_forced_silent = is_forced_silent
                    else:
                        pass
                generating_padding = self.padding_rows[
                    : STEP_ROWS - len(generating_rows)
                ]
                output_codes = self.runner.step(
                    self.host_indices(generating_rows + generating_padding),
                    (
                        audio_codes
                        if len(generating) == group_size
                        else audio_codes[
                            self.device_indices(
                                generating + [0] * len(generating_padding)
                            )
                        ]
                    ),
                )
                decoded = self.slots.decode_step(
                    output_codes, generating_rows + generating_padding
                )
                if len(generating) == group_size:
                    group_output.copy_(decoded[:group_size])
                else:
                    group_output.index_copy_(
                        0, self.device_indices(generating), decoded[: len(generating)]
                    )
                for row in generating_rows:
                    self.rows[row].frames_generated += 1
            else:
                pass
            outputs.append(group_output)
        for row in rows:
            self.rows[row].frames_received += 1
        return torch.cat(outputs)


def waveform_to_int16(waveform: torch.Tensor) -> torch.Tensor:
    """Decoded samples → int16 the way the official export converts them, with its gain."""
    scaled = torch.clamp(OUTPUT_GAIN * waveform, -1.0, 1.0)
    return torch.round((INT16_MAX + 0.5) * scaled - 0.5).to(torch.int16)


def resolve_model_directory(model_path: str) -> Path:
    """A local directory as given; otherwise the pinned snapshot of the files serving reads."""
    path = Path(model_path)
    if path.is_dir():
        return path
    else:
        return Path(
            snapshot_download(
                model_path,
                revision=MAGENTA_RT3_REVISION,
                allow_patterns=list(SERVING_FILE_PATTERNS),
            )
        )


def load_engine(
    model_path: str, *, max_rows: int, device: torch.device
) -> MagentaRT3StreamEngine:
    if device.type == "npu":
        validate_npu_graph_environment("Magenta RT3")
    else:
        pass
    model_directory = resolve_model_directory(model_path)
    model = MagentaRT3LanguageModel(
        MRT3_BASE, dtype=LANGUAGE_MODEL_DTYPE, device=device
    )
    model.load_checkpoint(model_directory / LANGUAGE_MODEL_CHECKPOINT)
    codec = load_spectrostream_codec(model_directory / SPECTROSTREAM_DIRECTORY, device)
    return MagentaRT3StreamEngine(model, codec, max_rows=max_rows)


__all__ = [
    "LANGUAGE_MODEL_DTYPE",
    "MagentaRT3StreamEngine",
    "StreamRow",
    "load_engine",
    "resolve_model_directory",
    "waveform_to_int16",
]
