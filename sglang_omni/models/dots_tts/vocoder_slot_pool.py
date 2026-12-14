# SPDX-License-Identifier: Apache-2.0
"""Per-slot causal AudioVAE streaming state for dots.tts."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang_omni.models.dots_tts.codec_state_arena import CodecStateArena
from sglang_omni.models.dots_tts.incremental_codec import DotsIncrementalDecoder
from sglang_omni.models.dots_tts.incremental_codec_cuda_graph import (
    IncrementalCodecRunner,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dots_tts.modules.vocoder.vocoder_inference import VocoderInference

    from sglang_omni.models.dots_tts.vocoder_cuda_graph import DotsVocoderGraphRunner
else:
    pass


def append_decoder_input_per_row(
    decoder_input: torch.Tensor,
    window: torch.Tensor,
    valid_frames: torch.Tensor,
) -> torch.Tensor:
    """Append [B, C, T] into [B, C, W] with per-row valid_frames [B].

    Same geometry as upstream _append_stream_decoder_input_tensor, but rows may
    have different ages (upstream takes a scalar valid count).
    """
    if window.dtype != decoder_input.dtype:
        window = window.to(dtype=decoder_input.dtype)
    else:
        pass
    if valid_frames.ndim != 1 or int(valid_frames.shape[0]) != int(window.shape[0]):
        raise ValueError(
            "valid_frames must have shape [batch], "
            f"got {tuple(valid_frames.shape)} for window batch {int(window.shape[0])}"
        )
    else:
        pass
    chunk_size = int(decoder_input.size(-1))
    window_size = int(window.size(-1))
    if chunk_size >= window_size:
        raise ValueError(
            "decoder window size "
            f"{window_size} must be larger than chunk_size {chunk_size}."
        )
    else:
        pass
    batch = int(window.shape[0])
    positions = torch.arange(
        window_size, device=window.device, dtype=valid_frames.dtype
    )
    clipped_valid = valid_frames.clamp(min=0, max=window_size)
    combined = torch.cat(
        [
            window,
            decoder_input.new_zeros(batch, window.size(1), chunk_size),
        ],
        dim=-1,
    )
    insert_index = clipped_valid.unsqueeze(1) + torch.arange(
        chunk_size, device=window.device, dtype=valid_frames.dtype
    ).view(1, -1)
    combined.scatter_(
        -1,
        insert_index.unsqueeze(1).expand_as(decoder_input),
        decoder_input,
    )
    new_valid = (clipped_valid + chunk_size).clamp(max=window_size)
    start = (clipped_valid + chunk_size - window_size).clamp(min=0)
    gather_index = (start.unsqueeze(1) + positions.view(1, -1)).clamp(
        max=combined.size(-1) - 1
    )
    gathered = combined.gather(
        -1,
        gather_index.unsqueeze(1).expand(batch, window.size(1), window_size),
    )
    mask = (positions.view(1, -1) < new_valid.unsqueeze(1)).to(dtype=window.dtype)
    return gathered * mask.unsqueeze(1)


class DotsVocoderSlotPool:
    """Independent causal rows over one AudioVAE; equal-T steps run as one eager batch.

    Upstream VocoderStreamState keeps scalar total_frames / emitted_frames, so
    batch_size=N is lockstep-only. This pool owns per-slot counters instead.
    """

    def __init__(
        self,
        inference: "VocoderInference",
        *,
        num_slots: int,
        chunk_size: int,
        latent_dim: int,
    ) -> None:
        if num_slots < 1:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        else:
            pass
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        else:
            pass
        self.inference = inference
        self.incremental: IncrementalCodecRunner | None = None
        self.arena: CodecStateArena | None = None
        self.graph_runner: DotsVocoderGraphRunner | None = None
        self.num_slots = int(num_slots)
        self.chunk_size = int(chunk_size)
        # note (guozhihao-224): probe shapes through the public stream-state
        # constructor so we stay aligned with upstream window/LSTM layout.
        probe = inference.init_stream_state(batch_size=1, chunk_size=self.chunk_size)
        hidden_h, hidden_c = probe.lstm_hidden
        window = probe.decoder.window
        layers, _, hidden = hidden_h.shape
        _, channels, window_size = window.shape
        self.latent_dim = int(latent_dim)
        self.window_size = int(window_size)
        self.lookahead = int(
            inference._decoder_stream_lookahead()
        )  # noqa: leading-underscore  # AudioVAE API spelling
        self.hop_size = int(inference.vocoder.hop_size)
        self.lstm_h = hidden_h.new_zeros(int(layers), self.num_slots, int(hidden))
        self.lstm_c = hidden_c.new_zeros(int(layers), self.num_slots, int(hidden))
        self.window = window.new_zeros(self.num_slots, int(channels), self.window_size)
        self.total_frames = [0] * self.num_slots
        self.emitted_frames = [0] * self.num_slots
        self.free_slots = list(reversed(range(self.num_slots)))
        self.in_use: set[int] = set()

    @torch.no_grad()
    def enable_incremental(self, step_batch_max: int, patch_size: int) -> None:
        assert self.graph_runner is None and not self.in_use
        try:
            decoder = DotsIncrementalDecoder(self.inference)
            if (
                decoder.warm_frames + self.chunk_size > self.window_size
                or self.window.size(1) != decoder.channels
                or self.window.dtype != self.lstm_h.dtype
            ):
                raise ValueError(
                    "Incompatible AudioVAE stream window or recurrent dtype"
                )
            else:
                runner = IncrementalCodecRunner(decoder, self.chunk_size, patch_size)
                if max(runner.cold_widths) > self.window_size:
                    raise ValueError(
                        "Incremental AudioVAE startup window exceeds stream window size"
                    )
                else:
                    pass
        except (ValueError, NotImplementedError) as error:
            logger.warning(f"dots.tts falling back to window decode: {error}")
            return
        if self.device.type == "cuda":
            runner.capture(min(step_batch_max, self.num_slots))
        else:
            pass
        self.arena = CodecStateArena(self.lstm_h, decoder.history_size)
        self.lstm_h, self.lstm_c = self.arena.lstm_h, self.arena.lstm_c
        self.incremental = runner

    def slot_bytes(self) -> int:
        recurrent_bytes = (
            self.arena.rows.nbytes
            if self.arena is not None
            else self.lstm_h.nbytes + self.lstm_c.nbytes
        )
        return (recurrent_bytes + self.window.nbytes) // self.num_slots

    @property
    def device(self) -> torch.device:
        return self.window.device

    def new_step_inputs(
        self, batch: int, frames: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zeroed (packed, hidden_h, hidden_c, window, valid) laid out for forward()."""
        layers, _, hidden = self.lstm_h.shape
        _, channels, window_size = self.window.shape
        lstm_kwargs = {"dtype": self.lstm_h.dtype, "device": self.device}
        return (
            torch.zeros(batch, self.latent_dim, frames, **lstm_kwargs),
            torch.zeros(layers, batch, hidden, **lstm_kwargs),
            torch.zeros(layers, batch, hidden, **lstm_kwargs),
            torch.zeros(
                batch,
                channels,
                window_size,
                dtype=self.window.dtype,
                device=self.device,
            ),
            torch.zeros(batch, dtype=torch.int64, device=self.device),
        )

    def acquire(self) -> int:
        if not self.free_slots:
            # note (guozhihao-224): slot exhaustion is an admission failure, not a
            # cue to resize the pool under a live request.
            raise RuntimeError(
                "dots.tts streaming vocoder admission failed: ran out of slots "
                f"(num_slots={self.num_slots})"
            )
        else:
            pass
        slot = int(self.free_slots.pop())
        self.reset_slot(slot)
        self.in_use.add(slot)
        return slot

    def release(self, slot: int) -> None:
        slot = int(slot)
        if slot not in self.in_use:
            return
        else:
            pass
        self.reset_slot(slot)
        self.in_use.remove(slot)
        self.free_slots.append(slot)

    @torch.no_grad()
    def step(self, slot_latents: dict[int, torch.Tensor]) -> dict[int, torch.Tensor]:
        """One uniform-T eager step. slot -> [1, T, C] in, slot -> wav out."""
        if not slot_latents:
            return {}
        else:
            pass
        step_lengths = {int(latents.shape[1]) for latents in slot_latents.values()}
        if len(step_lengths) != 1:
            raise ValueError(
                "dots.tts streaming step requires a uniform latent length, "
                f"got {sorted(step_lengths)}"
            )
        else:
            pass
        (step_t,) = step_lengths
        if step_t < 1:
            raise ValueError("dots.tts streaming step length must be positive")
        else:
            pass
        if step_t >= self.window_size:
            raise ValueError(
                f"streaming step length {step_t} must be < window size "
                f"{self.window_size}"
            )
        else:
            pass
        slots = [int(slot) for slot in slot_latents]
        for slot in slots:
            if slot not in self.in_use:
                raise RuntimeError(
                    f"dots.tts streaming step referenced free slot {slot}"
                )
            else:
                pass
            latents = slot_latents[slot]
            if latents.ndim != 3 or int(latents.shape[0]) != 1:
                raise ValueError(
                    "slot latents must have shape [1, frames, latent_dim], "
                    f"got {tuple(latents.shape)} for slot {slot}"
                )
            else:
                pass

        slot_index = torch.tensor(slots, device=self.window.device, dtype=torch.long)
        # note (guozhihao-224): upstream stream kernels take channel-major
        # latents [B, C, T]; Omni chunks arrive as [1, T, C].
        packed = torch.cat(
            [slot_latents[slot].transpose(1, 2).contiguous() for slot in slots],
            dim=0,
        )
        hidden_h = self.lstm_h.index_select(1, slot_index).contiguous()
        hidden_c = self.lstm_c.index_select(1, slot_index).contiguous()
        if self.incremental is not None:
            return self.incremental_step(slots, slot_index, packed, hidden_h, hidden_c)
        else:
            pass
        window = self.window.index_select(0, slot_index).contiguous()
        valid = torch.tensor(
            [min(self.total_frames[slot], self.window_size) for slot in slots],
            device=window.device,
            dtype=torch.int64,
        )

        self.inference._validate_stream_latents(
            packed
        )  # noqa: leading-underscore  # AudioVAE API spelling
        replayed = (
            None
            if self.graph_runner is None
            else self.graph_runner.run(packed, hidden_h, hidden_c, window, valid)
        )
        audio_window, hidden_h, hidden_c, new_window = (
            self.forward(packed, hidden_h, hidden_c, window, valid)
            if replayed is None
            else replayed
        )

        self.lstm_h[:, slot_index, :] = hidden_h
        self.lstm_c[:, slot_index, :] = hidden_c
        self.window[slot_index] = new_window
        out: dict[int, torch.Tensor] = {}
        for row, slot in enumerate(slots):
            self.total_frames[slot] += step_t
            out[slot] = self.slice_audio(slot, audio_window[row : row + 1], final=False)
        return out

    def incremental_step(
        self,
        slots: list[int],
        slot_index: torch.Tensor,
        packed: torch.Tensor,
        hidden_h: torch.Tensor,
        hidden_c: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        runner, arena = self.incremental, self.arena
        assert runner is not None and arena is not None
        decoder = runner.decoder
        frames = packed.size(2)
        if frames > self.chunk_size:
            raise ValueError("Incremental AudioVAE step exceeds configured chunk size")
        else:
            pass
        inputs, (next_h, next_c) = (
            self.inference._decode_stream_latents(  # noqa: leading-underscore  # AudioVAE API
                packed, (hidden_h, hidden_c)
            )
        )
        cold = [
            i
            for i, slot in enumerate(slots)
            if self.total_frames[slot] < decoder.warm_frames
        ]
        if not cold:
            audio, history = runner.run(
                inputs, arena.history.index_select(0, slot_index)
            )
            outputs = {slot: audio[i : i + 1] for i, slot in enumerate(slots)}
        else:
            cold_rows = slot_index.new_tensor(cold)
            cold_slots = slot_index.index_select(0, cold_rows)
            lengths = [self.total_frames[slots[i]] for i in cold]
            valid = slot_index.new_tensor(lengths)
            windows = append_decoder_input_per_row(
                inputs.index_select(0, cold_rows),
                self.window.index_select(0, cold_slots),
                valid,
            )
            audio, history = runner.run_cold(
                windows, valid + frames, max(lengths) + frames
            )
            outputs = {}
            for row, i in enumerate(cold):
                slot = slots[i]
                begin = self.emitted_frames[slot] * self.hop_size
                end = (
                    max(0, self.total_frames[slot] + frames - self.lookahead)
                    * self.hop_size
                )
                outputs[slot] = audio[row : row + 1, :, begin:end]
            if len(cold) < len(slots):
                warm = [
                    i
                    for i, slot in enumerate(slots)
                    if self.total_frames[slot] >= decoder.warm_frames
                ]
                warm_rows = slot_index.new_tensor(warm)
                warm_audio, warm_history = runner.run(
                    inputs.index_select(0, warm_rows),
                    arena.history.index_select(
                        0, slot_index.index_select(0, warm_rows)
                    ),
                )
                for row, i in enumerate(warm):
                    outputs[slots[i]] = warm_audio[row : row + 1]
                combined = history.new_empty(len(slots), decoder.history_size)
                combined.index_copy_(0, cold_rows, history)
                combined.index_copy_(0, warm_rows, warm_history)
                history = combined
            else:
                pass
            self.window.index_copy_(0, cold_slots, windows)

        # note (0xtoward): Publish under the codec lock after both groups succeed.
        arena.commit(slot_index, next_h, next_c, history)
        for slot in slots:
            self.total_frames[slot] += frames
            self.emitted_frames[slot] = max(0, self.total_frames[slot] - self.lookahead)
        return outputs

    @torch.no_grad()
    def forward(
        self,
        packed: torch.Tensor,
        hidden_h: torch.Tensor,
        hidden_c: torch.Tensor,
        window: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # note (lennox): CUDA graph capture boundary; keep slot bookkeeping and
        # anything host-side out of it.
        inference = self.inference
        # note (guozhihao-224): call VocoderInference private eager helpers so
        # rows can age independently; stream_step's scalar counters are
        # lockstep-only. Expect breakage if upstream renames these.
        decoder_input, (hidden_h, hidden_c) = (
            inference._decode_stream_latents(  # noqa: leading-underscore  # AudioVAE API spelling
                packed, (hidden_h, hidden_c)
            )
        )
        new_window = append_decoder_input_per_row(decoder_input, window, valid)
        audio_window = inference._decode_stream_window(
            new_window
        )  # noqa: leading-underscore  # AudioVAE API spelling
        return audio_window, hidden_h, hidden_c, new_window

    @torch.no_grad()
    def flush(self, slot: int) -> torch.Tensor:
        slot = int(slot)
        if slot not in self.in_use:
            raise RuntimeError(f"dots.tts streaming flush referenced free slot {slot}")
        else:
            pass
        if (
            self.incremental is not None
            and self.total_frames[slot] >= self.incremental.decoder.warm_frames
        ):
            assert self.arena is not None
            remaining = self.total_frames[slot] - self.emitted_frames[slot]
            if not remaining:
                return self.window.new_empty(1, 1, 0)
            else:
                padding = self.window.new_zeros(1, self.window.size(1), remaining)
                audio, _ = self.incremental.run(
                    padding, self.arena.history[slot : slot + 1]
                )
                self.emitted_frames[slot] = self.total_frames[slot]
                return audio
        else:
            pass
        audio_window = self.inference._decode_stream_window(  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
            self.window[slot : slot + 1]
        )
        return self.slice_audio(slot, audio_window, final=True)

    def reset_slot(self, slot: int) -> None:
        if self.arena is None:
            self.lstm_h[:, slot].zero_()
            self.lstm_c[:, slot].zero_()
        else:
            self.arena.rows[slot].zero_()
        self.window[slot].zero_()
        self.total_frames[slot] = 0
        self.emitted_frames[slot] = 0

    def slice_audio(
        self, slot: int, audio_window: torch.Tensor, *, final: bool
    ) -> torch.Tensor:
        # note (guozhihao-224): mirrors VocoderInference._slice_stream_audio_window
        # with per-slot total/emitted counters instead of the upstream scalars.
        total = self.total_frames[slot]
        emitted = self.emitted_frames[slot]
        stable_end = total if final else max(0, total - self.lookahead)
        if stable_end <= emitted:
            return audio_window.new_zeros((audio_window.size(0), 1, 0))
        else:
            pass

        valid_frames = min(total, self.window_size)
        window_start = total - valid_frames
        if emitted < window_start:
            raise RuntimeError(
                "Decoder stream window is too short for fixed-graph decoding."
            )
        else:
            pass
        local_start = emitted - window_start
        local_end = stable_end - window_start
        sample_start = local_start * self.hop_size
        sample_end = local_end * self.hop_size
        self.emitted_frames[slot] = stable_end
        return audio_window[..., sample_start:sample_end]


__all__ = ["DotsVocoderSlotPool", "append_decoder_input_per_row"]
