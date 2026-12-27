# SPDX-License-Identifier: Apache-2.0
"""Decode Zonos3 code prefixes as right-padded batches of similar lengths, and slotted streams by their new frames only."""

from __future__ import annotations

import contextlib
import math
import threading
from dataclasses import dataclass

import torch

from sglang_omni.models.zonos3.components.codec import (
    EXTERNAL_RESAMPLE_RATIO,
    FULL_DECODE_BATCH_SIZES,
    HEAD_FRAMES_PER_CODE_FRAME,
    INTERNAL_RESAMPLE_RATIO,
    TO_EXTERNAL_KERNEL_TAPS,
    Zonos3CodecDecoder,
)
from sglang_omni.models.zonos3.components.codec_decoder_kernels import (
    polyphase_resample,
)
from sglang_omni.models.zonos3.components.codec_stream import (
    Zonos3DecoderSlots,
    Zonos3DecoderStream,
)
from sglang_omni.models.zonos3.components.istft_head import (
    ISTFT_FFT_SIZES,
    ISTFT_HOP_SAMPLES,
    ISTFT_MIXER_KERNEL_SIZE,
)
from sglang_omni.platforms.device_graph import ReplayableGraph
from sglang_omni.scheduling.audio_vocoder import (
    group_codec_rows,
    stack_padded_codec_frames,
)

# note (zhaochenyang20): On one H100 a decoder call costs about as much as 50 more padded frames, so prefixes further apart than this decode as separate batches.
MAX_STEP_PADDING_FRAMES = 48
# A resampler block holds INTERNAL_RESAMPLE_RATIO internal and EXTERNAL_RESAMPLE_RATIO external samples.
HEAD_FRAMES_PER_BLOCK = INTERNAL_RESAMPLE_RATIO // ISTFT_HOP_SAMPLES
# note (zhaochenyang20): The iSTFT half window, the mixer's half kernel and the resampler's half width reach 1184 internal samples back, so a slotted stream's tail is synthesized again from two blocks before its first unsent one.
TAIL_CONTEXT_BLOCKS = math.ceil(
    (
        max(ISTFT_FFT_SIZES) // 2
        + ISTFT_MIXER_KERNEL_SIZE // 2
        + (TO_EXTERNAL_KERNEL_TAPS - INTERNAL_RESAMPLE_RATIO) // 2
    )
    / INTERNAL_RESAMPLE_RATIO
)


@dataclass(kw_only=True)
class SynthesisGraph:
    graph: ReplayableGraph
    spectra: list[torch.Tensor]
    frame_counts: torch.Tensor
    waveforms: torch.Tensor


class Zonos3BatchedDecode:
    """The vocoder's codec with its private CUDA stream and the lock that serializes its decodes.

    Waveforms leave scaled by headroom_gain, the codec registry's output headroom, so loud speech does not clip.
    """

    def __init__(
        self,
        decoder: Zonos3CodecDecoder,
        *,
        headroom_gain: float,
        slots: Zonos3DecoderSlots | None,
    ) -> None:
        self.decoder = decoder
        self.headroom_gain = headroom_gain
        self.slots = slots
        self.decode_stream: torch.cuda.Stream | None = None
        self.decode_lock: threading.Lock = threading.Lock()
        self.synthesis_graphs: dict[tuple[int, int], SynthesisGraph] = {}
        if slots is not None:
            self.capture_synthesis(slots)
        else:
            pass

    def synthesize_padded(
        self, spectra: list[torch.Tensor], frame_counts: torch.Tensor
    ) -> torch.Tensor:
        return polyphase_resample(
            self.decoder.head.synthesize_padded(spectra, frame_counts),
            self.decoder.to_external_kernel,
            INTERNAL_RESAMPLE_RATIO,
            EXTERNAL_RESAMPLE_RATIO,
        )

    @torch.inference_mode()
    def capture_synthesis(self, slots: Zonos3DecoderSlots) -> None:
        """Capture the synthesis windows on the slot schedule, including the retained tail."""
        backend = self.decoder.graph_backend
        assert backend is not None
        device = self.decoder.to_external_kernel.device
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        pool = backend.graph_pool_handle()
        tail_frames = TAIL_CONTEXT_BLOCKS * HEAD_FRAMES_PER_BLOCK
        window_sizes = [
            frames * HEAD_FRAMES_PER_CODE_FRAME + tail_frames
            for frames in slots.schedule.pass_frame_buckets
        ]
        max_rows = slots.schedule.row_buckets[-1]
        with torch.cuda.stream(stream):
            # note (XXXXRT666): The decode lock serializes replays, so every shape can read the same buffers.
            buffers = [
                torch.zeros(
                    (max_rows, fft_size // 2 + 1, window_sizes[-1]),
                    dtype=torch.complex64,
                    device=device,
                )
                for fft_size in ISTFT_FFT_SIZES
            ]
            counts = torch.ones(max_rows, dtype=torch.long, device=device)
            for rows in reversed(slots.schedule.row_buckets):
                for frames in reversed(window_sizes):
                    spectra = [buffer[:rows, :, :frames] for buffer in buffers]
                    frame_counts = counts[:rows]
                    self.synthesize_padded(spectra, frame_counts)
                    with backend.capture(
                        pool=pool,
                        stream=stream,
                        thread_local_errors=True,
                        reclaim_memory=False,
                    ) as graph:
                        waveforms = self.synthesize_padded(spectra, frame_counts)
                    self.synthesis_graphs[rows, frames] = SynthesisGraph(
                        graph=graph,
                        spectra=spectra,
                        frame_counts=frame_counts,
                        waveforms=waveforms,
                    )
        stream.synchronize()

    def stream_context(
        self,
    ) -> torch.cuda.StreamContext | contextlib.nullcontext[None]:
        """The private CUDA stream, which carries all of the vocoder's device work from host codes; CPU decodes run inline."""
        device = self.decoder.to_external_kernel.device
        if device.type == "cuda":
            if self.decode_stream is None:
                self.decode_stream = torch.cuda.Stream(device=device)
            else:
                pass
            # note (zhaochenyang20): The stream waits for no other: it reads only host codes and device state made ready by the startup synchronize, while the shared default stream also carries other threads' work; ordering after that stream created an event per decode, and on one H100 serving SeedTTS EN at concurrency 16 an eighth of those calls stalled 6-8 ms (up to 16 ms), mostly behind a reference encoder's pageable copy: 4% of the non-streaming and 11% of the streaming vocoder thread's time.
            return torch.cuda.stream(self.decode_stream)
        else:
            return contextlib.nullcontext()

    def decode_waveforms(
        self,
        prefixes: list[torch.Tensor],
        sample_ranges: list[tuple[int, int]],
        *,
        decoder_streams: list[Zonos3DecoderStream | None],
        prefix_start_frames: list[int] | None = None,
    ) -> list[torch.Tensor]:
        """Host samples [start, stop) of each code prefix [codebooks, frames]; a prefix with a decoder stream runs only its new frames through the stream's slot.

        The others decode as right-padded batches of similar lengths, each row synthesized at its own length.
        """
        frame_counts = [prefix.shape[-1] for prefix in prefixes]
        slotted_indices = [
            index
            for index, decoder_stream in enumerate(decoder_streams)
            if decoder_stream is not None
        ]
        prefix_indices = [
            index
            for index, decoder_stream in enumerate(decoder_streams)
            if decoder_stream is None
        ]
        device = self.decoder.to_external_kernel.device
        chunks: dict[int, torch.Tensor] = {}
        with self.decode_lock, self.stream_context():
            if slotted_indices:
                assert self.slots is not None
                slotted_streams = [decoder_streams[index] for index in slotted_indices]
                # note (shichangs): A failed batch can advance a slot partway through the retained codes. Retry only the unpushed suffix.
                first_frames = prefix_start_frames or [0] * len(prefixes)
                self.slots.advance(
                    slotted_streams,
                    [
                        prefixes[index][
                            :, decoder_stream.pushed_frame_count - first_frames[index] :
                        ]
                        for index, decoder_stream in zip(
                            slotted_indices, slotted_streams, strict=True
                        )
                    ],
                )
                chunks.update(
                    zip(
                        slotted_indices,
                        self.synthesize_streams(
                            slotted_streams,
                            [sample_ranges[index] for index in slotted_indices],
                        ),
                        strict=True,
                    )
                )
            else:
                pass
            # One device-to-host copy serves every request of the step.
            sample_offsets = [0]
            for start_sample, stop_sample in sample_ranges:
                sample_offsets.append(sample_offsets[-1] + stop_sample - start_sample)
            samples = torch.empty(sample_offsets[-1], device=device)
            for index, chunk in chunks.items():
                samples[sample_offsets[index] : sample_offsets[index + 1]].copy_(chunk)
            for group in [
                [prefix_indices[position] for position in group]
                for group in group_codec_rows(
                    [frame_counts[index] for index in prefix_indices],
                    max_padding_frames=MAX_STEP_PADDING_FRAMES,
                )
            ]:
                codes = stack_padded_codec_frames(
                    [prefixes[index] for index in group],
                    padded_frame_count=max(frame_counts[index] for index in group),
                )
                row_count = codes.shape[0]
                padded_row_count = next(
                    (
                        batch_size
                        for batch_size in FULL_DECODE_BATCH_SIZES
                        if batch_size >= row_count
                    ),
                    row_count,
                )
                if padded_row_count > row_count:
                    # Batches pad to a captured row count so batched graphs stay within the decoder's graph budget; each row decodes alone, so the copies of the first row change no real row.
                    codes = torch.cat(
                        [codes, codes[:1].expand(padded_row_count - row_count, -1, -1)]
                    )
                else:
                    pass
                if device.type == "cuda":
                    # A pinned copy queues on the decode stream; a pageable one first waits for that stream to drain.
                    codes = codes.pin_memory().to(device, non_blocking=True)
                else:
                    pass
                waveforms = self.decoder.decode_waveforms(
                    codes,
                    [frame_counts[index] for index in group]
                    + [frame_counts[group[0]]] * (padded_row_count - row_count),
                )
                # Replayed waveforms last only until the next decode, so each row is copied out now.
                for row, index in enumerate(group):
                    start_sample, stop_sample = sample_ranges[index]
                    samples[sample_offsets[index] : sample_offsets[index + 1]].copy_(
                        waveforms[row, start_sample:stop_sample]
                    )
            samples *= self.headroom_gain
            if device.type == "cuda":
                # note (zhaochenyang20): The driver queues a pageable copy behind any other thread's, and a reference encoder's waits for its whole pass; on one H100 serving SeedTTS EN at concurrency 16 a third of the vocoder's copies waited 7-8 ms (up to 17 ms) behind one, 12% of the vocoder thread's time, so the samples land in pinned memory. With the stream wait dropped too, it served 3.9% more requests per second non-streaming (median of 16 ABBA pairs) and 3.9% more streaming with first audio 9 ms earlier (4 pairs), with bit-identical audio.
                host_samples = torch.empty(
                    samples.shape, dtype=samples.dtype, pin_memory=True
                )
                host_samples.copy_(samples, non_blocking=True)
                torch.cuda.current_stream(device).synchronize()
            else:
                host_samples = samples.cpu()
        return list(
            host_samples.split(
                [
                    stop_sample - start_sample
                    for start_sample, stop_sample in sample_ranges
                ]
            )
        )

    @torch.inference_mode()
    def synthesize_streams(
        self,
        decoder_streams: list[Zonos3DecoderStream],
        sample_ranges: list[tuple[int, int]],
    ) -> list[torch.Tensor]:
        """Each stream's external samples [start, stop) from its kept spectra; start and stop lie on resampler blocks.

        Each row contributes only its valid spectra, including the row that sends its last sample.
        """
        window_first_blocks: list[int] = []
        windows: list[list[torch.Tensor]] = []
        for decoder_stream, (start_sample, stop_sample) in zip(
            decoder_streams, sample_ranges, strict=True
        ):
            assert start_sample % EXTERNAL_RESAMPLE_RATIO == 0, start_sample
            window_first_block = max(
                start_sample // EXTERNAL_RESAMPLE_RATIO - TAIL_CONTEXT_BLOCKS, 0
            )
            window_offset = (
                window_first_block * HEAD_FRAMES_PER_BLOCK
                - decoder_stream.spectra_first_head_frame
            )
            assert window_offset >= 0, window_offset
            # The kept spectra start at this call's window, so a call that fails later can be retried from the same start.
            decoder_stream.spectra = [
                spectrum[:, window_offset:] for spectrum in decoder_stream.spectra
            ]
            decoder_stream.spectra_first_head_frame = (
                window_first_block * HEAD_FRAMES_PER_BLOCK
            )
            window_first_blocks.append(window_first_block)
            windows.append(decoder_stream.spectra)
        # note (zhaochenyang20): Slot passes append the same number of head frames to every resolution, so one frame count applies to all spectra in a row.
        window_head_frames = [window[0].shape[-1] for window in windows]
        batch_head_frames = max(window_head_frames)
        shape = min(
            (
                (rows, frames)
                for rows, frames in self.synthesis_graphs
                if rows >= len(windows) and frames >= batch_head_frames
            ),
            default=None,
        )
        padded_rows = len(windows) if shape is None else shape[0]
        frame_counts = torch.tensor(
            window_head_frames + [0] * (padded_rows - len(windows)),
            dtype=torch.long,
            pin_memory=True,
        )
        if shape is None:
            # A single synthesis window can span multiple slot passes.
            spectra = [
                stack_padded_codec_frames(
                    [window[resolution] for window in windows],
                    padded_frame_count=batch_head_frames,
                )
                for resolution in range(len(ISTFT_FFT_SIZES))
            ]
            waveforms = self.synthesize_padded(
                spectra,
                frame_counts.to(
                    self.decoder.to_external_kernel.device, non_blocking=True
                ),
            )
        else:
            captured = self.synthesis_graphs[shape]
            captured.frame_counts.copy_(frame_counts, non_blocking=True)
            for row, window in enumerate(windows):
                for buffer, spectrum in zip(captured.spectra, window, strict=True):
                    buffer[row, :, : spectrum.shape[1]].copy_(spectrum)
            captured.graph.replay()
            waveforms = captured.waveforms
        chunks: list[torch.Tensor] = []
        for row, (start_sample, stop_sample) in enumerate(sample_ranges):
            window_first_sample = window_first_blocks[row] * EXTERNAL_RESAMPLE_RATIO
            chunks.append(
                waveforms[row][
                    start_sample
                    - window_first_sample : stop_sample
                    - window_first_sample
                ]
            )
        return chunks
