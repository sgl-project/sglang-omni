# SPDX-License-Identifier: Apache-2.0
"""Turns prepared Irodori-TTS requests into sampler states: condition encoding, reference latents, lengths, guidance and noise."""

from __future__ import annotations

import dataclasses
import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from sglang_omni.models.irodori_tts.attention import device_tensor
from sglang_omni.models.irodori_tts.checkpoint import IrodoriConfig
from sglang_omni.models.irodori_tts.codec import FRAMES_PER_SECOND, DACVAECodec
from sglang_omni.models.irodori_tts.model import (
    Conditions,
    IrodoriModel,
    ProjectedContext,
)
from sglang_omni.models.irodori_tts.request import (
    CODEC_SAMPLE_RATE,
    DEFAULT_RF_STEPS,
    MIN_SECONDS,
    IrodoriRequest,
)
from sglang_omni.models.irodori_tts.sampler import (
    SEGMENT_IDS,
    FlowBatcher,
    FlowRequest,
    GuidanceSettings,
)

# note (XXXXRT666): entries are (frames, 32) float32 latents on the GPU, 3.2 KB per second of reference
REFERENCE_CACHE_ENTRIES = 256
# note (XXXXRT666): on GPUs without FlashAttention the encoders fall back to masked PyTorch attention, where cuDNN would build a plan for every new shape (about 46 ms of host time on H200); an admission batch brings new text, caption and reference lengths almost every time
ENCODER_ATTENTION_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]


@dataclass(kw_only=True)
class GeneratedLatents:
    """One request's latents (frames, latent_dim) in float32 on the generation device and the samples to keep; ready marks the end of their device work.

    context, for a continuation, is the end of the preceding audio's latents: the decoder decodes it before the clip and drops its audio, so the seam has its left context.
    """

    latents: torch.Tensor
    target_samples: int
    trim_tail: bool
    context: torch.Tensor | None = None
    ready: torch.cuda.Event | None = None


@dataclass(kw_only=True)
class GeneratedSpeech:
    """A speech request's clips in text order; the decoder joins their audio."""

    clips: list[GeneratedLatents]


@dataclass(kw_only=True)
class PreparedFlow:
    flow: FlowRequest
    target_samples: int
    trim_tail: bool
    decode_context: torch.Tensor | None = None


@dataclass(kw_only=True)
class EncodedBatch:
    """A batch's encoded conditions and per-context host lengths; untagged is the transcript without tags as (states, mask) when some row has a tag branch.

    The Duration Predictor reads duration_conditions with its padded token ids and mask on the host: the new text of a continuation in place of its full transcript.
    """

    conditions: Conditions
    untagged: tuple[torch.Tensor, torch.Tensor] | None
    context_lengths: dict[str, list[int]]
    duration_conditions: Conditions
    duration_ids: torch.Tensor
    duration_mask: torch.Tensor


class AdvanceRunningBatch(Protocol):
    def __call__(self) -> None: ...


def copy_to_host(
    values: torch.Tensor, while_waiting: AdvanceRunningBatch | None = None
) -> torch.Tensor:
    """Read a tensor through pinned memory, optionally submitting work while the copy is pending."""
    if values.device.type != "cuda":
        return values
    else:
        # note (XXXXRT666): a copy into pageable memory waits for the GPU inside the driver while holding a lock, so the other stage threads' event creation and kernel loading stall with it (up to 96 ms each at concurrency 32)
        host = torch.empty(values.shape, dtype=values.dtype, pin_memory=True)
        host.copy_(values, non_blocking=True)
        stream = torch.cuda.current_stream(values.device)
        if while_waiting is None:
            stream.synchronize()
        else:
            # note (XXXXRT666): wait only for the copy. The sampler work queued after this event can continue during admission.
            copied = stream.record_event()
            if not copied.query():
                while_waiting()
                copied.synchronize()
            else:
                pass
        return host


def host_token_rows(
    rows: list[list[int]], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Right-padded token ids and mask (B, L) on the host, with each row's length."""
    lengths = [len(row) for row in rows]
    width = max(lengths)
    token_ids = np.full((len(rows), width), pad_id, dtype=np.int64)
    for index, row in enumerate(rows):
        token_ids[index, : len(row)] = row
    mask = np.arange(width) < np.asarray(lengths)[:, None]
    return torch.from_numpy(token_ids), torch.from_numpy(mask), lengths


def pad_token_rows(
    rows: list[list[int]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Right-padded token ids and mask (B, L) on the device via pinned memory, with each row's length."""
    token_ids, mask, lengths = host_token_rows(rows, pad_id)
    return (
        device_tensor(token_ids, torch.long, device),
        device_tensor(mask, torch.bool, device),
        lengths,
    )


def scatter_rows(
    states: torch.Tensor, mask: torch.Tensor, rows: list[int], batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """States and masks of selected rows placed in a batch whose other rows are absent."""
    if batch_size == len(rows) and rows == list(range(batch_size)):
        return states, mask
    else:
        pass
    full_states = states.new_zeros(batch_size, *states.shape[1:])
    full_mask = mask.new_zeros(batch_size, mask.shape[1])
    index = device_tensor(rows, torch.long, states.device)
    full_states[index] = states
    full_mask[index] = mask
    return full_states, full_mask


class LatentGenerator:
    """Builds FlowRequests for the batcher; condition tokens are projected once per request and kept unpadded."""

    def __init__(
        self,
        model: IrodoriModel,
        codec: DACVAECodec,
        config: IrodoriConfig,
        pad_id: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.codec = codec
        self.config = config
        self.pad_id = pad_id
        self.device = device
        self.reference_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.speaker_cache: OrderedDict[tuple[str, ...], torch.Tensor] = OrderedDict()

    def encode_audio(self, waveform: torch.Tensor, fingerprint: str) -> torch.Tensor:
        """Codec latents (frames, latent_dim) of a waveform at the codec rate, cached by its fingerprint."""
        cached = self.reference_cache.get(fingerprint)
        if cached is None:
            cached = self.codec.encode(waveform[None].to(self.device))[0]
            self.reference_cache[fingerprint] = cached
            if len(self.reference_cache) > REFERENCE_CACHE_ENTRIES:
                self.reference_cache.popitem(last=False)
            else:
                pass
        else:
            self.reference_cache.move_to_end(fingerprint)
        return cached

    def reference_latents(self, request: IrodoriRequest) -> torch.Tensor | None:
        pieces = (
            [] if request.reference_latents is None else [request.reference_latents]
        )
        for waveform, fingerprint in zip(
            request.reference_waveforms, request.reference_fingerprints, strict=True
        ):
            pieces.append(self.encode_audio(waveform, fingerprint))
        if not pieces:
            return None
        else:
            max_frames = math.ceil(
                self.config.max_reference_seconds
                * self.codec.sample_rate
                / self.codec.hop_length
            )
            return torch.cat(pieces)[:max_frames]

    def encode_captions(self, requests: list[IrodoriRequest]) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        list[int],
        torch.Tensor | None,
        torch.Tensor | None,
        list[int],
    ]:
        """Encode present voice and style captions together in one caption-backbone pass."""
        batch_size = len(requests)
        voice_rows = [
            index
            for index, request in enumerate(requests)
            if request.voice_ids is not None
        ]
        style_rows = [
            index
            for index, request in enumerate(requests)
            if request.style_ids is not None
        ]
        voice_lengths = [0] * batch_size
        style_lengths = [0] * batch_size
        if not voice_rows and not style_rows:
            return None, None, voice_lengths, None, None, style_lengths
        else:
            combined_rows = [requests[index].voice_ids or [] for index in voice_rows]
            combined_rows.extend(
                requests[index].style_ids or [] for index in style_rows
            )
            token_ids, mask, lengths = pad_token_rows(
                combined_rows, self.pad_id, self.device
            )
        voice_count = len(voice_rows)
        voice_states, style_states = self.model.encode_captions(
            token_ids, mask, lengths, voice_count
        )
        if voice_states is not None:
            voice_width = voice_states.shape[1]
            for position, index in enumerate(voice_rows):
                voice_lengths[index] = lengths[position]
            voice, voice_mask = scatter_rows(
                voice_states, mask[:voice_count, :voice_width], voice_rows, batch_size
            )
        else:
            voice, voice_mask = None, None
        if style_states is not None:
            style_width = style_states.shape[1]
            for position, index in enumerate(style_rows):
                style_lengths[index] = lengths[voice_count + position]
            style, style_mask = scatter_rows(
                style_states, mask[voice_count:, :style_width], style_rows, batch_size
            )
        else:
            style, style_mask = None, None
        return voice, voice_mask, voice_lengths, style, style_mask, style_lengths

    def encode_speakers(
        self, requests: list[IrodoriRequest]
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, list[int]]:
        """Encode each uncached voice once per batch and return speaker states in request order."""
        batch_size = len(requests)
        encoded: dict[int, torch.Tensor] = {}
        pending_rows: dict[tuple[str, ...], list[int]] = {}
        missing_row_groups: list[list[int]] = []
        missing_latents: list[torch.Tensor] = []
        missing_keys: list[tuple[str, ...] | None] = []
        for index, request in enumerate(requests):
            cache_key = (
                tuple(request.reference_fingerprints)
                if request.reference_latents is None and request.reference_fingerprints
                else None
            )
            if cache_key is not None and cache_key in self.speaker_cache:
                self.speaker_cache.move_to_end(cache_key)
                encoded[index] = self.speaker_cache[cache_key]
            elif cache_key is not None and cache_key in pending_rows:
                pending_rows[cache_key].append(index)
            elif request.reference_latents is not None or request.reference_waveforms:
                latents = self.reference_latents(request)
                if latents is not None:
                    request_rows = [index]
                    if cache_key is not None:
                        pending_rows[cache_key] = request_rows
                    else:
                        pass
                    missing_row_groups.append(request_rows)
                    missing_latents.append(latents)
                    missing_keys.append(cache_key)
                else:
                    pass
            else:
                pass
        if missing_row_groups:
            width = max(latents.shape[0] for latents in missing_latents)
            frame_counts = [latents.shape[0] for latents in missing_latents]
            reference_batch = torch.zeros(
                len(missing_row_groups),
                width,
                self.config.latent_dim,
                device=self.device,
            )
            host_mask = torch.arange(width)[None] < torch.tensor(frame_counts)[:, None]
            for position, latents in enumerate(missing_latents):
                reference_batch[position, : latents.shape[0]] = latents
            states, _ = self.model.encode_speaker(
                reference_batch.to(self.model.in_proj.weight.dtype),
                device_tensor(host_mask, torch.bool, self.device),
                frame_counts,
            )
            patch_size = self.config.speaker_patch_size
            for position, (request_rows, count, cache_key) in enumerate(
                zip(missing_row_groups, frame_counts, missing_keys, strict=True)
            ):
                token_count = 1 + -(-count // patch_size)
                row_states = states[position, :token_count].clone()
                for index in request_rows:
                    encoded[index] = row_states
                if cache_key is not None:
                    self.speaker_cache[cache_key] = row_states
                    if len(self.speaker_cache) > REFERENCE_CACHE_ENTRIES:
                        self.speaker_cache.popitem(last=False)
                    else:
                        pass
                else:
                    pass
        else:
            pass
        lengths = [0] * batch_size
        if not encoded:
            return None, None, lengths
        else:
            for index, row_states in encoded.items():
                lengths[index] = int(row_states.shape[0])
        if batch_size == 1:
            row_states = encoded[0]
            return (
                row_states[None],
                torch.ones(
                    (1, row_states.shape[0]), dtype=torch.bool, device=self.device
                ),
                lengths,
            )
        else:
            width = max(lengths)
            sample = next(iter(encoded.values()))
            full_states = sample.new_zeros(batch_size, width, sample.shape[-1])
            for index, row_states in encoded.items():
                full_states[index, : row_states.shape[0]] = row_states
            full_mask = device_tensor(
                torch.arange(width)[None] < torch.tensor(lengths)[:, None],
                torch.bool,
                self.device,
            )
            return full_states, full_mask, lengths

    def conditions(self, requests: list[IrodoriRequest]) -> EncodedBatch:
        """Encode a batch's conditions; transcripts, untagged transcripts and the new text of continuations share one text-backbone pass."""
        batch_size = len(requests)
        text_rows = [request.text_ids for request in requests]
        host_ids, host_mask, text_lengths = host_token_rows(text_rows, self.pad_id)
        untagged_rows = (
            [index for index, request in enumerate(requests) if has_tag_branch(request)]
            if not self.config.is_meanflow
            else []
        )
        duration_rows = [
            index
            for index, request in enumerate(requests)
            if request.duration_ids is not None and request.parameters.seconds is None
        ]
        extra_rows = [requests[index].untagged_ids or [] for index in untagged_rows]
        extra_rows.extend(requests[index].duration_ids or [] for index in duration_rows)
        if extra_rows:
            combined_ids, combined_mask, combined_lengths = pad_token_rows(
                text_rows + extra_rows, self.pad_id, self.device
            )
            combined_states = self.model.encode_text(
                combined_ids, combined_mask, combined_lengths
            )
            text_width = host_ids.shape[1]
            text_states = combined_states[:batch_size, :text_width]
            text_mask = combined_mask[:batch_size, :text_width]
            extra_states = combined_states[batch_size:]
            extra_mask = combined_mask[batch_size:]
            extra_lengths = combined_lengths[batch_size:]
        else:
            text_ids = device_tensor(host_ids, torch.long, self.device)
            text_mask = device_tensor(host_mask, torch.bool, self.device)
            text_states = self.model.encode_text(text_ids, text_mask, text_lengths)
            extra_states, extra_mask, extra_lengths = None, None, []
        untagged_lengths = [0] * batch_size
        if untagged_rows:
            assert extra_states is not None and extra_mask is not None
            count = len(untagged_rows)
            untagged_width = max(extra_lengths[:count])
            for position, index in enumerate(untagged_rows):
                untagged_lengths[index] = extra_lengths[position]
            untagged = scatter_rows(
                extra_states[:count, :untagged_width],
                extra_mask[:count, :untagged_width],
                untagged_rows,
                batch_size,
            )
        else:
            untagged = None
        speaker, speaker_mask, speaker_lengths = self.encode_speakers(requests)
        voice, voice_mask, voice_lengths, style, style_mask, style_lengths = (
            self.encode_captions(requests)
        )
        conditions = Conditions(
            text=text_states,
            text_mask=text_mask,
            speaker=speaker,
            speaker_mask=speaker_mask,
            voice=voice,
            voice_mask=voice_mask,
            style=style,
            style_mask=style_mask,
            prefix=None,
            prefix_mask=None,
            prefix_positions=None,
        )
        context_lengths = {
            "text": text_lengths,
            "speaker": speaker_lengths,
            "voice": voice_lengths,
            "style": style_lengths,
            "untagged": untagged_lengths,
        }
        if duration_rows:
            assert extra_states is not None
            duration_positions = {
                index: len(untagged_rows) + position
                for position, index in enumerate(duration_rows)
            }
            duration_ids, duration_mask, duration_lengths = host_token_rows(
                [
                    (
                        request.duration_ids
                        if index in duration_positions
                        and request.duration_ids is not None
                        else request.text_ids
                    )
                    for index, request in enumerate(requests)
                ],
                self.pad_id,
            )
            duration_states = text_states.new_zeros(
                batch_size, duration_ids.shape[1], text_states.shape[-1]
            )
            for index, length in enumerate(duration_lengths):
                position = duration_positions.get(index)
                duration_states[index, :length] = (
                    extra_states[position, :length]
                    if position is not None
                    else text_states[index, :length]
                )
            duration_conditions = dataclasses.replace(
                conditions,
                text=duration_states,
                text_mask=device_tensor(duration_mask, torch.bool, self.device),
            )
        else:
            duration_conditions = conditions
            duration_ids, duration_mask = host_ids, host_mask
        return EncodedBatch(
            conditions=conditions,
            untagged=untagged,
            context_lengths=context_lengths,
            duration_conditions=duration_conditions,
            duration_ids=duration_ids,
            duration_mask=duration_mask,
        )

    def predicted_frames(
        self,
        requests: list[IrodoriRequest],
        encoded: EncodedBatch,
        while_waiting: AdvanceRunningBatch | None = None,
    ) -> list[float]:
        """The Duration Predictor's frame estimate per request, before duration_scale; zeros when every request sets seconds."""
        if any(request.parameters.seconds is None for request in requests):
            return copy_to_host(
                self.model.predict_frames(
                    encoded.duration_conditions,
                    encoded.duration_ids,
                    encoded.duration_mask,
                ),
                while_waiting,
            ).tolist()
        else:
            return [0.0] * len(requests)

    def target_lengths(
        self,
        requests: list[IrodoriRequest],
        encoded: EncodedBatch,
        predicted: list[float] | None = None,
    ) -> tuple[list[int], list[int]]:
        """Frames to generate and samples to keep per request: the requested seconds, else the Duration Predictor's estimate; a continuation leaves min_frames of the clip to its preceding audio."""
        hop_length = self.codec.hop_length
        min_samples = int(MIN_SECONDS * CODEC_SAMPLE_RATE)
        if predicted is None:
            predicted = self.predicted_frames(requests, encoded)
        else:
            pass
        frames = []
        samples = []
        for request, predicted_frames in zip(requests, predicted, strict=True):
            max_frames = self.config.max_clip_frames - (
                self.config.min_frames
                if request.continuation_waveform is not None
                else 0
            )
            max_samples = max_frames * hop_length
            # note (XXXXRT666): lengths are capped while still floats, so a huge seconds or duration_scale cannot overflow the integer conversion
            if request.parameters.seconds is not None:
                requested = request.parameters.seconds * CODEC_SAMPLE_RATE
                kept = max(min_samples, int(min(requested, max_samples)))
                frames.append(math.ceil(kept / hop_length))
                samples.append(kept)
            else:
                scaled = predicted_frames * request.parameters.duration_scale
                count = max(
                    math.ceil(min_samples / hop_length), round(min(scaled, max_frames))
                )
                frames.append(count)
                samples.append(count * hop_length)
        return frames, samples

    def histories(
        self, requests: list[IrodoriRequest], frames: list[int]
    ) -> list[torch.Tensor | None]:
        """Each continuation's most recent preceding latents, cropped so that they and the target fit in one training clip."""
        histories: list[torch.Tensor | None] = []
        for request, count in zip(requests, frames, strict=True):
            if (
                request.continuation_waveform is None
                or request.continuation_fingerprint is None
            ):
                histories.append(None)
            else:
                latents = self.encode_audio(
                    request.continuation_waveform, request.continuation_fingerprint
                )
                room = min(
                    self.config.max_prefix_frames, self.config.max_clip_frames - count
                )
                histories.append(latents[max(0, latents.shape[0] - room) :])
        return histories

    def encode_histories(
        self, conditions: Conditions, histories: list[torch.Tensor | None]
    ) -> tuple[Conditions, list[int]]:
        """Conditions with the preceding audio of every continuation encoded as prefix patches, and each row's patch count."""
        batch_size = len(histories)
        rows = [index for index, history in enumerate(histories) if history is not None]
        lengths = [0] * batch_size
        if not rows:
            return conditions, lengths
        else:
            frame_counts = [
                history.shape[0] for history in histories if history is not None
            ]
            width = max(frame_counts)
        history_batch = torch.zeros(
            len(rows),
            width,
            self.config.latent_dim,
            device=self.device,
            dtype=self.model.in_proj.weight.dtype,
        )
        for position, index in enumerate(rows):
            history = histories[index]
            assert history is not None
            history_batch[position, : history.shape[0]] = history
        host_mask = torch.arange(width)[None] < torch.tensor(frame_counts)[:, None]
        states, patch_mask, positions = self.model.encode_prefix(
            history_batch,
            device_tensor(host_mask, torch.bool, self.device),
            frame_counts,
        )
        patch_size = self.config.prefix_patch_size
        for index, count in zip(rows, frame_counts, strict=True):
            lengths[index] = -(-count // patch_size)
        prefix, prefix_mask = scatter_rows(states, patch_mask, rows, batch_size)
        return (
            dataclasses.replace(
                conditions,
                prefix=prefix,
                prefix_mask=prefix_mask,
                prefix_positions=positions[:1].expand(batch_size, -1),
            ),
            lengths,
        )

    @torch.inference_mode()
    def prepare(
        self,
        requests: list[IrodoriRequest],
        request_ids: list[str],
        *,
        while_waiting: AdvanceRunningBatch | None = None,
    ) -> list[PreparedFlow | None]:
        """Encode a group of newly admitted requests together and split the result per request; None for a whole text whose estimated length is over its one_pass_max_frames."""
        with sdpa_kernel(ENCODER_ATTENTION_BACKENDS):
            encoded = self.conditions(requests)
            # note (XXXXRT666): the condition projections do not depend on the length, so they are queued before the Duration Predictor's result is read back and run while the host waits for it; only a continuation's prefix needs the length
            context = self.model.project_context(encoded.conditions)
            predicted = self.predicted_frames(requests, encoded, while_waiting)
            frames, samples = self.target_lengths(requests, encoded, predicted)
            histories = self.histories(requests, frames)
            conditions, prefix_lengths = self.encode_histories(
                encoded.conditions, histories
            )
            context_lengths = {**encoded.context_lengths, "latent": prefix_lengths}
            if conditions.prefix is not None:
                context.update(
                    self.model.project_context(conditions, names=("latent",))
                )
            else:
                pass
            if encoded.untagged is not None:
                untagged_states, untagged_mask = encoded.untagged
                untagged = self.model.project_context(
                    Conditions(
                        text=untagged_states,
                        text_mask=untagged_mask,
                        speaker=None,
                        speaker_mask=None,
                        voice=None,
                        voice_mask=None,
                        style=None,
                        style_mask=None,
                        prefix=None,
                        prefix_mask=None,
                        prefix_positions=None,
                    )
                )
            else:
                untagged = None
        projected_parts: dict[str, ProjectedContext | None] = {
            name: context.get(name) for name in ("text", "speaker", "voice", "style")
        }
        projected_parts["untagged"] = (
            untagged.get("text") if untagged is not None else None
        )
        projected_parts["latent"] = context.get("latent")
        prepared: list[PreparedFlow | None] = []
        for row, request in enumerate(requests):
            if (
                request.one_pass_max_frames is not None
                and predicted[row] * request.parameters.duration_scale
                > request.one_pass_max_frames
            ):
                prepared.append(None)
                continue
            else:
                pass
            keys = []
            values = []
            segments = []
            present = {}
            for name, part in projected_parts.items():
                length = context_lengths[name][row]
                if part is None or length == 0:
                    present[name] = False
                    continue
                else:
                    present[name] = True
                keys.append(part.keys[:, row, :length])
                values.append(part.values[:, row, :length])
                segments.append(np.full(length, SEGMENT_IDS[name], dtype=np.int64))
            generator = torch.Generator(device=self.device).manual_seed(request.seed)
            history = histories[row]
            prepared.append(
                PreparedFlow(
                    flow=FlowRequest(
                        request_id=request_ids[row],
                        frames=frames[row],
                        num_steps=request.num_steps,
                        use_nonuniform_steps=(
                            self.device.type == "cuda"
                            and torch.version.cuda is not None
                            and not self.config.is_meanflow
                            and request.num_steps == DEFAULT_RF_STEPS
                            and request.parameters.num_steps is None
                            and not any(
                                name.startswith("cfg_")
                                for name in request.parameters.model_fields_set
                            )
                        ),
                        target_start=0 if history is None else history.shape[0],
                        guidance=(
                            None
                            if self.config.is_meanflow
                            else guidance_settings(request, present)
                        ),
                        keys=torch.cat(keys, dim=1),
                        values=torch.cat(values, dim=1),
                        segments=np.concatenate(segments),
                        noise=torch.randn(
                            frames[row],
                            self.config.latent_dim,
                            generator=generator,
                            device=self.device,
                        ),
                    ),
                    target_samples=samples[row],
                    trim_tail=request.parameters.trim_tail,
                    decode_context=(
                        None
                        if history is None
                        else history[-FRAMES_PER_SECOND:].clone()
                    ),
                )
            )
        return prepared


def has_tag_branch(request: IrodoriRequest) -> bool:
    parameters = request.parameters
    return request.untagged_ids is not None and (
        parameters.cfg_scale_tag != parameters.cfg_scale_text
        or (
            parameters.cfg_scale_text > 0
            and parameters.cfg_min_t_tag > parameters.cfg_min_t
        )
    )


def guidance_settings(
    request: IrodoriRequest, present: dict[str, bool]
) -> GuidanceSettings:
    parameters = request.parameters
    return GuidanceSettings(
        scales={
            "text": parameters.cfg_scale_text,
            "speaker": parameters.cfg_scale_speaker,
            "voice": parameters.cfg_scale_voice,
            "style": parameters.cfg_scale_style,
        },
        start_times={
            "text": parameters.cfg_min_t,
            "speaker": parameters.cfg_min_t,
            "voice": parameters.cfg_min_t_voice,
            "style": parameters.cfg_min_t_style,
        },
        end_time=parameters.cfg_max_t,
        tag_scale=parameters.cfg_scale_tag,
        tag_start_time=max(parameters.cfg_min_t_tag, parameters.cfg_min_t),
        present=present,
        has_tag_branch=present["untagged"],
    )


def run_to_completion(
    generator: LatentGenerator, batcher: FlowBatcher, requests: list[IrodoriRequest]
) -> list[GeneratedLatents]:
    """Admit every request at once and step until all finish; for offline use and tests."""
    request_ids = [str(index) for index in range(len(requests))]
    prepared = generator.prepare(requests, request_ids)
    batcher.admit([item.flow for item in prepared])
    latents: dict[str, torch.Tensor] = {}
    while batcher.active:
        for finished in batcher.step():
            latents[finished.request.request_id] = finished.latents
    return [
        GeneratedLatents(
            latents=latents[request_id],
            target_samples=item.target_samples,
            trim_tail=item.trim_tail,
            context=item.decode_context,
        )
        for request_id, item in zip(request_ids, prepared, strict=True)
    ]
