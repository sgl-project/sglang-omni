# SPDX-License-Identifier: Apache-2.0
"""Single-arena slot state and secondary-stream graph runner for VoxCPM AudioVAE."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE
from sglang_omni.platforms.device_graph import DeviceGraphBackend, ReplayableGraph
from sglang_omni.utils.device import device_guard

logger = logging.getLogger(__name__)


class AudioVAEStateArena:
    """Pack every causal decoder convolution history into one slot-indexed GPU table."""

    def __init__(self, vae: AudioVAE, *, slot_count: int) -> None:
        if slot_count < 2:
            raise ValueError("AudioVAEStateArena requires at least two slots")
        else:
            pass
        self.vae = vae
        self.decoder = vae.decoder
        self.slot_count = slot_count
        self.spare_slot = slot_count - 1
        self.layer_shapes = self.decoder.state_shapes()
        self.layer_widths = [
            channels * frames for channels, frames in self.layer_shapes
        ]
        self.total_history_elements = sum(self.layer_widths)
        parameter = next(self.decoder.parameters())
        self.storage = torch.zeros(
            slot_count * self.total_history_elements,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        self.layer_tables: list[torch.Tensor] = []
        offset = 0
        for (channels, frames), width in zip(
            self.layer_shapes, self.layer_widths, strict=True
        ):
            table_size = slot_count * width
            self.layer_tables.append(
                self.storage[offset : offset + table_size].view(
                    slot_count, channels, frames
                )
            )
            offset += table_size

    def reset_slot(self, slot_index: int) -> None:
        for table in self.layer_tables:
            table[slot_index].zero_()

    def reset_all(self) -> None:
        self.storage.zero_()

    @torch.inference_mode()
    def decode_step(
        self, latents_bct: torch.Tensor, slot_indices: torch.Tensor
    ) -> torch.Tensor:
        batch_size = int(latents_bct.shape[0])
        history_slices = [
            table.index_select(0, slot_indices) for table in self.layer_tables
        ]
        if (
            self.decoder.sr_bin_boundaries is not None
            and not self.decoder.is_sample_rate_folded
        ):
            sample_rate_tensor = torch.full(
                (batch_size,),
                int(self.vae.out_sample_rate),
                dtype=torch.int32,
                device=latents_bct.device,
            )
            sample_rate_bins: torch.Tensor | None = torch.bucketize(
                sample_rate_tensor, self.decoder.sr_bin_boundaries
            )
        else:
            sample_rate_bins = None
        waveform, next_histories = self.decoder.forward_step(
            latents_bct.to(dtype=self.storage.dtype),
            history_slices,
            sample_rate_bins=sample_rate_bins,
        )
        for table, next_state in zip(self.layer_tables, next_histories, strict=True):
            table.index_copy_(0, slot_indices, next_state)
        return waveform


@dataclass(kw_only=True)
class AudioVAEGraphEntry:
    graph: ReplayableGraph
    latents_bct: torch.Tensor
    slot_indices: torch.Tensor
    pcm16_samples: torch.Tensor


class AudioVAEGraphRunner:
    """Capture slot-indexed AudioVAE decode and PCM16 quantization on a dedicated stream."""

    def __init__(
        self,
        arena: AudioVAEStateArena,
        *,
        batch_sizes: list[int],
        latent_dim: int,
        patch_size: int,
        audio_sample_count: int,
        backend: DeviceGraphBackend,
    ) -> None:
        self.arena = arena
        self.batch_sizes = sorted({int(size) for size in batch_sizes if int(size) > 0})
        self.device = arena.storage.device
        self.device_module = torch.get_device_module(self.device)
        self.graphs: dict[int, AudioVAEGraphEntry] = {}
        with device_guard(self.device):
            self.stream = self.device_module.Stream(device=self.device)
            self.pool = backend.graph_pool_handle()
            self.capture_graphs(backend, latent_dim, patch_size, audio_sample_count)

    def capture_graphs(
        self,
        backend: DeviceGraphBackend,
        latent_dim: int,
        patch_size: int,
        audio_sample_count: int,
    ) -> None:
        device = self.device
        dtype = self.arena.storage.dtype
        for batch_size in reversed(self.batch_sizes):
            latents_buffer = torch.zeros(
                (batch_size, latent_dim, patch_size), device=device, dtype=dtype
            )
            slot_buffer = torch.full(
                (batch_size,), self.arena.spare_slot, device=device, dtype=torch.long
            )
            pcm16_buffer = torch.empty(
                (batch_size, audio_sample_count), device=device, dtype=torch.int16
            )

            def run_step(
                latents_input: torch.Tensor = latents_buffer,
                slots_input: torch.Tensor = slot_buffer,
                pcm16_output: torch.Tensor = pcm16_buffer,
                size: int = batch_size,
            ) -> None:
                waveform = self.arena.decode_step(latents_input, slots_input)
                pcm16_output.copy_(
                    waveform.reshape(size, -1)
                    .float()
                    .clamp(-1.0, 1.0)
                    .mul_(32767.0)
                    .to(torch.int16)
                )

            self.stream.wait_stream(self.device_module.current_stream(device))
            with self.device_module.stream(self.stream):
                for _ in range(3):
                    run_step()
            self.stream.synchronize()
            self.arena.reset_all()
            with backend.capture(
                pool=self.pool, stream=self.stream, thread_local_errors=True
            ) as graph:
                run_step()
            self.stream.synchronize()
            self.arena.reset_all()
            self.graphs[batch_size] = AudioVAEGraphEntry(
                graph=graph,
                latents_bct=latents_buffer,
                slot_indices=slot_buffer,
                pcm16_samples=pcm16_buffer,
            )
        logger.info(
            f"VoxCPM AudioVAE graphs captured for batch sizes {self.batch_sizes}"
        )

    @property
    def max_batch_size(self) -> int:
        return self.batch_sizes[-1] if self.batch_sizes else 0

    def entry_for(self, batch_size: int) -> AudioVAEGraphEntry:
        bucket = next(size for size in self.batch_sizes if size >= batch_size)
        return self.graphs[bucket]

    def reset_slot(self, slot_index: int) -> None:
        with device_guard(self.device), self.device_module.stream(self.stream):
            self.arena.reset_slot(slot_index)


__all__ = [
    "AudioVAEGraphEntry",
    "AudioVAEGraphRunner",
    "AudioVAEStateArena",
]
