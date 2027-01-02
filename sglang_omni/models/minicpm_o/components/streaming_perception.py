# SPDX-License-Identifier: Apache-2.0
"""Session-resident streaming perception for MiniCPM-o native duplex."""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from io import BytesIO
from typing import Literal, Protocol, TypedDict

import numpy as np
import torch
from PIL import Image
from transformers import PreTrainedTokenizerBase, WhisperFeatureExtractor

from sglang_omni.models.minicpm_o.components.audio_encoder import (
    MiniCPMOAudioEncoder,
    StreamingAudioChunk,
)
from sglang_omni.models.minicpm_o.components.frame_stacking import stacked_frame
from sglang_omni.models.minicpm_o.components.whisper_encoder import AudioEncoderState
from sglang_omni.proto.session import ResourceUsage
from sglang_omni.scheduling.speaker_cache import estimate_cache_bytes

SAMPLE_RATE = 16000
UNIT_MS = 1000
FIRST_CHUNK_MS = 1035
IMAGE_TOKENS = 64
MAX_FRAME_PIXELS = 4096 * 4096
# note (CuzMi): The checkpoint's high-refresh input pairs the first frame at the session's slice count with an unsliced stacked frame.
STACKED_FRAME_SLICE_NUMS = 1
# note (Junnan Li): The constants below reproduce the checkpoint's exact streaming mel in its duplex configuration.
N_FFT = 400
HOP_LENGTH = 160
UNIT_SAMPLES = UNIT_MS * SAMPLE_RATE // 1000
UNIT_FRAMES = UNIT_SAMPLES // HOP_LENGTH
# note (Junnan Li): The checkpoint aligns the first chunk down to whole frames, so it consumes 1030 ms.
FIRST_CHUNK_SAMPLES = FIRST_CHUNK_MS * SAMPLE_RATE // 1000 // HOP_LENGTH * HOP_LENGTH
# note (Junnan Li): 20 ms of mel frames on each side of a unit feed the encoder's convolutions and are cut before attention.
CONTEXT_FRAMES = 2
# note (Junnan Li): Frames this close to a buffer end see the STFT's reflect padding, so a window starts this many frames early.
EDGE_FRAMES = -(-(N_FFT // 2) // HOP_LENGTH)
EDGE_WINDOW_SAMPLES = 2 * EDGE_FRAMES * HOP_LENGTH
SLIDE_TRIGGER_SAMPLES = 30 * SAMPLE_RATE
SLIDE_STRIDE_SAMPLES = 10 * SAMPLE_RATE
MEL_BUFFER_SAMPLES = SLIDE_TRIGGER_SAMPLES + UNIT_SAMPLES
# note (Junnan Li): Under 5 s of buffer the checkpoint clips log10 mel at a fixed floor, from 5 s on at the buffer's peak minus a fixed range.
DYNAMIC_NORM_MIN_SAMPLES = 5 * SAMPLE_RATE
LOG_FLOOR_DB = -10.0
DYNAMIC_RANGE_DB = 8.0


class ImageEncoder(Protocol):
    def __call__(
        self, *, pixel_values: list[torch.Tensor], tgt_sizes: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        pass


class ImageFeatureBatch(TypedDict):
    pixel_values: list[list[torch.Tensor]]
    tgt_sizes: list[torch.Tensor]


class ProcessorAudioFeatures(TypedDict):
    audio_features: torch.Tensor
    audio_feature_lens: list[torch.Tensor]


class StreamingAudioProcessor(Protocol):
    """The checkpoint processor surface shared by all sessions."""

    def process_image(
        self,
        images: list[Image.Image],
        *,
        max_slice_nums: int,
        downsample_mode: str = "16x",
    ) -> ImageFeatureBatch:
        pass

    def process_audio(
        self, audio: np.ndarray, *, sampling_rate: int
    ) -> ProcessorAudioFeatures:
        pass


class EmbeddingSpanPlan(TypedDict):
    modality: Literal["audio", "image"]
    token_start: int
    token_end: int
    embedding_start: int
    embedding_end: int


class PerceptionStepPlan(TypedDict):
    token_ids: list[int]
    input_embeds: torch.Tensor
    embedding_spans: list[EmbeddingSpanPlan]
    image_bounds: torch.Tensor
    image_tgt_sizes: torch.Tensor
    silence_unit_plan: PerceptionStepPlan | None


@dataclass(kw_only=True)
class AudioFeatureBatch:
    audio_features: torch.Tensor
    audio_feature_lens: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class LogMelFilterBank:
    """Batched STFT and mel projection of the checkpoint feature extractor."""

    mel_filters: torch.Tensor
    window: torch.Tensor

    @classmethod
    def from_feature_extractor(
        cls, feature_extractor: WhisperFeatureExtractor
    ) -> LogMelFilterBank:
        assert (
            feature_extractor.n_fft,
            feature_extractor.hop_length,
            feature_extractor.dither,
        ) == (N_FFT, HOP_LENGTH, 0.0)
        return cls(
            mel_filters=torch.from_numpy(feature_extractor.mel_filters).to(
                torch.float32
            ),
            window=torch.hann_window(N_FFT),
        )

    def log_mel(self, waveforms: torch.Tensor) -> torch.Tensor:
        """Unclipped log10 mel (windows, mels, frames) of (windows, samples) waveforms."""
        stft = torch.stft(
            waveforms,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            window=self.window,
            return_complex=True,
        )
        # note (Junnan Li): Whisper drops the last STFT frame.
        magnitudes = stft[..., :-1].abs() ** 2
        return torch.clamp(self.mel_filters.T @ magnitudes, min=1e-10).log10()


SLOT_TOKEN_NAMES = (
    "user_video_slot_start",
    "user_video_slot_end",
    "user_audio_slot_start",
    "user_audio_slot_end",
    "ai_spoken_slot_start",
    "ai_spoken_slot_end",
)


def optional_slot_token_id(
    tokenizer: PreTrainedTokenizerBase, token: str
) -> int | None:
    try:
        token_id = tokenizer.convert_tokens_to_ids(token)
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(token_id, int) or token_id == getattr(
        tokenizer, "unk_token_id", None
    ):
        return None
    else:
        pass
    return token_id


def fc_prompt_segments(text: str) -> tuple[str, ...]:
    """Keep the tool block's trailing newline separate from the guidelines.

    Encoding both together can merge two newlines into a single BPE token.
    Only split a complete, line-delimited definition block.
    """
    start = text.find("<tools>\n")
    end = text.rfind("\n</tools>\n")
    if start < 0 or end < start or (start and text[start - 1] != "\n"):
        return (text,)
    else:
        pass
    stop = end + len("\n</tools>\n")
    return text[:start], text[start:stop], text[stop:]


@dataclass(kw_only=True)
class PreparedImageFeatures:
    pixel_values: list[torch.Tensor]
    tgt_sizes: torch.Tensor
    slice_tokens: tuple[int, ...] = ()


def decode_frame(encoded_image: bytes) -> Image.Image:
    with Image.open(BytesIO(encoded_image)) as image:
        if image.format not in ("JPEG", "PNG"):
            raise ValueError("unit image must be JPEG or PNG")
        elif image.width * image.height > MAX_FRAME_PIXELS:
            raise ValueError("unit image exceeds pixel limit")
        else:
            return image.convert("RGB")


def audio_feature_batch(processor_output: ProcessorAudioFeatures) -> AudioFeatureBatch:
    return AudioFeatureBatch(
        audio_features=processor_output["audio_features"],
        audio_feature_lens=torch.cat(
            [length.reshape(-1) for length in processor_output["audio_feature_lens"]]
        ),
    )


@dataclass(kw_only=True)
class MiniCPMOPerceptionState:
    """All mutable checkpoint perception state owned by one session."""

    tokenizer: PreTrainedTokenizerBase
    processor: StreamingAudioProcessor
    audio_encoder: MiniCPMOAudioEncoder
    max_slice_nums: int
    stack_frames: int
    image_encoder: ImageEncoder
    mel_filter_bank: LogMelFilterBank
    downsample_mode: Literal["16x", "4x"] = "16x"
    canvas_token_grid: bool = False
    accepts_downsample_mode: bool = field(init=False)
    audio_buffer: np.ndarray = field(
        default_factory=lambda: np.zeros(0, dtype=np.float32)
    )
    audio_chunk_index: int = 0
    audio_encoder_state: AudioEncoderState | None = None
    prefix_token_ids: list[int] = field(default_factory=list)
    prefix_embeds: torch.Tensor | None = None
    prefix_schema: list[tuple[Literal["token", "audio"], int]] = field(
        default_factory=list
    )
    # note (Junnan Li): The checkpoint's streaming mel buffer, the peak log10 mel of each of its frames, and the next unit's first core frame.
    mel_samples: np.ndarray = field(
        default_factory=lambda: np.zeros(MEL_BUFFER_SAMPLES, dtype=np.float32)
    )
    mel_length: int = 0
    frame_maxima: np.ndarray = field(
        default_factory=lambda: np.zeros(
            MEL_BUFFER_SAMPLES // HOP_LENGTH, dtype=np.float32
        )
    )
    core_frame: int = 0
    window_start_frame: int = 0
    unit_token_id: int = field(init=False)
    image_marker_ids: dict[str, int] = field(init=False)
    slot_token_ids: dict[str, int] | None = field(init=False)
    is_open: bool = True
    fc_mode: bool = False

    def __post_init__(self) -> None:
        if self.downsample_mode not in ("16x", "4x"):
            raise ValueError(
                f"downsample_mode must be '16x' or '4x', got {self.downsample_mode!r}"
            )
        else:
            pass
        signature = inspect.signature(self.processor.process_image)
        self.accepts_downsample_mode = "downsample_mode" in signature.parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )
        if self.downsample_mode == "4x" and not self.accepts_downsample_mode:
            raise ValueError(
                "downsample_mode '4x' needs a processor whose process_image accepts downsample_mode"
            )
        else:
            pass
        self.unit_token_id = self.tokenizer.convert_tokens_to_ids("<unit>")
        self.image_marker_ids = {
            marker: self.tokenizer.convert_tokens_to_ids(marker)
            for marker in ("<image>", "</image>", "<slice>", "</slice>")
        }
        slot_tokens = {
            name: optional_slot_token_id(
                self.tokenizer,
                {
                    "user_video_slot_start": "<user_video_slot>",
                    "user_video_slot_end": "</user_video_slot>",
                    "user_audio_slot_start": "<user_audio_slot>",
                    "user_audio_slot_end": "</user_audio_slot>",
                    "ai_spoken_slot_start": "<ai_spoken_slot>",
                    "ai_spoken_slot_end": "</ai_spoken_slot>",
                }[name],
            )
            for name in SLOT_TOKEN_NAMES
        }
        self.slot_token_ids = (
            {
                name: int(value)
                for name, value in slot_tokens.items()
                if value is not None
            }
            if all(value is not None for value in slot_tokens.values())
            else None
        )

    @classmethod
    def open(
        cls,
        *,
        tokenizer: PreTrainedTokenizerBase,
        processor: StreamingAudioProcessor,
        audio_encoder: MiniCPMOAudioEncoder,
        prompt: str,
        reference_embeds: torch.Tensor | None,
        image_encoder: ImageEncoder,
        max_slice_nums: int,
        stack_frames: int,
        mel_filter_bank: LogMelFilterBank,
        post_audio_prompt: str | None = None,
        fc_mode: bool = False,
        downsample_mode: Literal["16x", "4x"] = "16x",
        canvas_token_grid: bool = False,
    ) -> MiniCPMOPerceptionState:
        state = cls(
            tokenizer=tokenizer,
            processor=processor,
            audio_encoder=audio_encoder,
            image_encoder=image_encoder,
            max_slice_nums=max_slice_nums,
            stack_frames=stack_frames,
            mel_filter_bank=mel_filter_bank,
            fc_mode=fc_mode,
            downsample_mode=downsample_mode,
            canvas_token_grid=canvas_token_grid,
        )
        if fc_mode and reference_embeds is None:
            # The FC system prompt can be text-only even when TTS uses a voice.
            for segment in (
                "<|im_start|>system\n",
                prompt,
                *fc_prompt_segments(post_audio_prompt or ""),
                "<|im_end|>",
            ):
                state.prefix_token_ids.extend(
                    tokenizer.encode(segment, add_special_tokens=False)
                )
            state.prefix_schema = [("token", len(state.prefix_token_ids))]
            return state
        else:
            pass
        if post_audio_prompt is None:
            prompt_ids = list(
                tokenizer.encode(
                    f"<|im_start|>system\n{prompt}\n", add_special_tokens=False
                )
            )
            im_end_ids = list(tokenizer.encode("<|im_end|>", add_special_tokens=False))
        else:
            # FC system layering matches the HF reference: <|im_start|>system, optional
            # prefix text, reference audio, then task prompt/tools, <|im_end|>.
            prompt_ids = list(
                tokenizer.encode(
                    f"<|im_start|>system\n{prompt}", add_special_tokens=False
                )
            )
            im_end_ids = list(
                tokenizer.encode(
                    f"{post_audio_prompt}<|im_end|>", add_special_tokens=False
                )
            )
        state.prefix_token_ids = list(prompt_ids)
        state.prefix_token_ids.append(
            tokenizer.convert_tokens_to_ids("<|audio_start|>")
        )
        state.prefix_embeds = reference_embeds
        count = int(state.prefix_embeds.shape[0])
        state.prefix_token_ids.extend([tokenizer.unk_token_id] * count)
        state.prefix_token_ids.append(tokenizer.convert_tokens_to_ids("<|audio_end|>"))
        state.prefix_token_ids.extend(im_end_ids)
        state.prefix_schema = [
            ("token", len(prompt_ids) + 1),
            ("audio", count),
            ("token", 1 + len(im_end_ids)),
        ]
        return state

    def close(self) -> None:
        self.is_open = False
        self.audio_buffer = np.zeros(0, dtype=np.float32)
        self.mel_samples = np.zeros(0, dtype=np.float32)
        self.audio_encoder_state = None
        self.prefix_embeds = None

    def held(self) -> ResourceUsage:
        if not self.is_open:
            return ResourceUsage()
        else:
            size = (
                int(self.audio_buffer.nbytes)
                + int(self.mel_samples.nbytes)
                + (
                    self.audio_encoder_state.nbytes
                    if self.audio_encoder_state is not None
                    else 0
                )
                + estimate_cache_bytes(self.prefix_embeds)
            )
            return ResourceUsage(slots={"perception": 1}, bytes=max(size, 1))

    def prepare_audio(self, waveform: np.ndarray) -> np.ndarray:
        """Consume one unit of audio and return the samples whose STFT holds its new mel frames.

        Only the new frames are computed; the clipping peak is kept per frame.
        """
        # note (Junnan Li): The checkpoint front-pads the first chunk to 1035 ms so the encoder's CNN context is full.
        if self.audio_chunk_index == 0:
            chunk_samples = FIRST_CHUNK_SAMPLES
            padding = max(
                FIRST_CHUNK_MS * SAMPLE_RATE // 1000
                - self.audio_buffer.size
                - waveform.size,
                0,
            )
        else:
            chunk_samples = UNIT_SAMPLES
            padding = 0
        self.audio_buffer = np.concatenate(
            [np.zeros(padding, dtype=np.float32), self.audio_buffer, waveform]
        )
        assert self.audio_buffer.size >= chunk_samples, (
            self.audio_buffer.size,
            chunk_samples,
        )
        self.mel_samples[self.mel_length : self.mel_length + chunk_samples] = (
            self.audio_buffer[:chunk_samples]
        )
        self.mel_length += chunk_samples
        self.audio_buffer = self.audio_buffer[chunk_samples:].copy()
        if self.mel_length >= SLIDE_TRIGGER_SAMPLES:
            self.mel_length -= SLIDE_STRIDE_SAMPLES
            self.mel_samples[: self.mel_length] = self.mel_samples[
                SLIDE_STRIDE_SAMPLES : SLIDE_STRIDE_SAMPLES + self.mel_length
            ]
            dropped_frames = SLIDE_STRIDE_SAMPLES // HOP_LENGTH
            kept_frames = self.mel_length // HOP_LENGTH
            self.frame_maxima[:kept_frames] = self.frame_maxima[
                dropped_frames : dropped_frames + kept_frames
            ]
            self.core_frame -= dropped_frames
            # note (Junnan Li): The new first frames see reflect padding at the new buffer start; once per 10 s, so computed alone.
            edge_mel = self.mel_filter_bank.log_mel(
                torch.from_numpy(self.mel_samples[None, :EDGE_WINDOW_SAMPLES])
            )
            self.frame_maxima[:EDGE_FRAMES] = (
                edge_mel[0, :, :EDGE_FRAMES].amax(dim=0).numpy()
            )
        else:
            pass
        self.window_start_frame = max(self.core_frame - CONTEXT_FRAMES - EDGE_FRAMES, 0)
        return self.mel_samples[self.window_start_frame * HOP_LENGTH : self.mel_length]

    def mel_chunk(self, window_log_mel: torch.Tensor) -> StreamingAudioChunk:
        """Clip the new frames as the checkpoint does for the whole buffer and cut the encoder's chunk, which takes the attention history."""
        emit_start = max(self.core_frame - CONTEXT_FRAMES, 0)
        frame_count = self.mel_length // HOP_LENGTH
        self.frame_maxima[emit_start:frame_count] = (
            window_log_mel[:, emit_start - self.window_start_frame :]
            .amax(dim=0)
            .numpy()
        )
        if self.mel_length < DYNAMIC_NORM_MIN_SAMPLES:
            threshold = np.float32(LOG_FLOOR_DB)
        else:
            threshold = self.frame_maxima[:frame_count].max() - np.float32(
                DYNAMIC_RANGE_DB
            )
        emit_end = self.core_frame + UNIT_FRAMES + CONTEXT_FRAMES
        features = (
            torch.maximum(
                window_log_mel[
                    :,
                    emit_start
                    - self.window_start_frame : emit_end
                    - self.window_start_frame,
                ],
                torch.from_numpy(np.asarray(threshold)),
            )
            + 4.0
        ) / 4.0
        chunk = StreamingAudioChunk(
            audio_features=features[None],
            state=self.audio_encoder_state,
            prefix_extra_frames=self.core_frame - emit_start,
            suffix_extra_frames=CONTEXT_FRAMES,
        )
        self.audio_encoder_state = None
        self.core_frame += UNIT_FRAMES
        return chunk

    def finish_audio(self, audio_encoder_state: AudioEncoderState) -> None:
        """Keep the attention history of the unit the encoder just ran."""
        self.audio_encoder_state = audio_encoder_state
        self.audio_chunk_index += 1

    def unit_images(self, frames: list[Image.Image]) -> list[tuple[Image.Image, int]]:
        """The unit's images in order with their slice counts; a stacking session's frames after the first become one stacked frame."""
        if self.stack_frames > 1 and len(frames) > 1:
            return [
                (frames[0], self.max_slice_nums),
                (stacked_frame(frames[1:]), STACKED_FRAME_SLICE_NUMS),
            ]
        else:
            return [(frame, self.max_slice_nums) for frame in frames]

    def prepare_image(
        self, image: Image.Image, max_slice_nums: int
    ) -> PreparedImageFeatures:
        if self.accepts_downsample_mode:
            processed_image = self.processor.process_image(
                [image],
                max_slice_nums=max_slice_nums,
                downsample_mode=self.downsample_mode,
            )
        else:
            processed_image = self.processor.process_image(
                [image],
                max_slice_nums=max_slice_nums,
            )
        pixel_values = processed_image["pixel_values"][0]
        tgt_sizes = processed_image["tgt_sizes"][0]
        # note (MayDomine): the checkpoint's processor reports each slice's visual-token count.
        # The hybrid vision tower's grid is resolution dependent, so a fixed
        # per-slice count only holds for the square-resampler trajectory.
        source_tokens = processed_image.get("source_image_visual_tokens")
        patch_tokens = processed_image.get("patch_visual_tokens")
        if self.canvas_token_grid:
            # note (MayDomine): the checkpoint's process_image ignores its downsample_mode
            # argument when counting tokens, so the hybrid tower derives them from its grid.
            slice_tokens = tuple(
                self.canvas_slice_tokens(target_size) for target_size in tgt_sizes
            )
        elif source_tokens and source_tokens[0]:
            source_count = int(source_tokens[0][0])
            patch_count = (
                int(patch_tokens[0][0])
                if patch_tokens and patch_tokens[0]
                else source_count
            )
            slice_tokens = (source_count,) + (patch_count,) * (len(pixel_values) - 1)
        else:
            slice_tokens = (IMAGE_TOKENS,) * len(pixel_values)
        return PreparedImageFeatures(
            pixel_values=pixel_values,
            tgt_sizes=tgt_sizes,
            slice_tokens=slice_tokens,
        )

    def canvas_slice_tokens(self, target_size: torch.Tensor) -> int:
        """Visual tokens the hybrid canvas tower emits for one slice of this patch grid."""
        height, width = int(target_size[0]), int(target_size[1])
        if self.downsample_mode == "4x":
            merged_height, merged_width = height, width
        else:
            merged_height, merged_width = height // 2, width // 2
        token_count = (merged_height // 2) * (merged_width // 2)
        if token_count <= 0:
            raise ValueError(
                f"target size {(height, width)} has no visual tokens in {self.downsample_mode} mode"
            )
        else:
            return token_count

    def encode_images(
        self, prepared_image_features: tuple[PreparedImageFeatures, ...]
    ) -> tuple[tuple[torch.Tensor, ...], tuple[tuple[int, ...], ...]]:
        if not prepared_image_features:
            return (), ()
        else:
            pass

        pixel_values = [
            slice_pixel_values
            for prepared_image in prepared_image_features
            for slice_pixel_values in prepared_image.pixel_values
        ]
        tgt_sizes = torch.cat(
            [prepared_image.tgt_sizes for prepared_image in prepared_image_features],
            dim=0,
        )
        image_embeds = self.image_encoder(
            pixel_values=pixel_values,
            tgt_sizes=tgt_sizes,
        )["image_embeds"]
        frame_row_counts = [
            sum(prepared_image.slice_tokens)
            for prepared_image in prepared_image_features
        ]
        assert image_embeds.ndim == 2
        assert image_embeds.shape[0] == sum(frame_row_counts), (
            f"image encoder returned {image_embeds.shape[0]} rows; processor "
            f"token counts sum to {sum(frame_row_counts)}"
        )
        slice_tokens = tuple(
            prepared_image.slice_tokens for prepared_image in prepared_image_features
        )
        return image_embeds.split(frame_row_counts, dim=0), slice_tokens

    def build_step_plan(
        self,
        audio_embeds: torch.Tensor,
        image_embeds: tuple[torch.Tensor, ...] = (),
        image_slice_tokens: tuple[tuple[int, ...], ...] = (),
        image_tgt_sizes: tuple[torch.Tensor, ...] = (),
    ) -> PerceptionStepPlan:
        token_ids: list[int] = []
        embedding_blocks: list[torch.Tensor] = []
        spans: list[EmbeddingSpanPlan] = []

        def add_embeds(
            embeddings: torch.Tensor, modality: Literal["audio", "image"] = "audio"
        ) -> None:
            token_start = len(token_ids)
            row_count = int(embeddings.shape[0])
            embedding_start = sum(int(block.shape[0]) for block in embedding_blocks)
            token_ids.extend([self.tokenizer.unk_token_id] * row_count)
            embedding_blocks.append(embeddings)
            spans.append(
                EmbeddingSpanPlan(
                    modality=modality,
                    token_start=token_start,
                    token_end=token_start + row_count,
                    embedding_start=embedding_start,
                    embedding_end=embedding_start + row_count,
                )
            )

        if self.audio_chunk_index == 1 and self.prefix_token_ids:
            token_cursor = 0
            embedding_cursor = 0
            for segment_kind, segment_length in self.prefix_schema:
                if segment_kind == "token":
                    token_ids.extend(
                        self.prefix_token_ids[
                            token_cursor : token_cursor + segment_length
                        ]
                    )
                else:
                    assert self.prefix_embeds is not None
                    add_embeds(
                        self.prefix_embeds[
                            embedding_cursor : embedding_cursor + segment_length
                        ]
                    )
                    embedding_cursor += segment_length
                token_cursor += segment_length
        else:
            pass

        token_ids.append(self.unit_token_id)
        slot_ids = self.slot_token_ids
        assert len(image_embeds) == len(image_slice_tokens)
        if image_tgt_sizes and len(image_tgt_sizes) != len(image_embeds):
            raise ValueError(
                "image_tgt_sizes needs one target-size tensor per image frame"
            )
        else:
            pass
        image_bounds: list[tuple[int, int]] = []
        image_target_rows: list[torch.Tensor] = []
        if slot_ids is not None and image_embeds:
            token_ids.append(slot_ids["user_video_slot_start"])
        else:
            pass
        for frame_index, (frame_embeds, slice_tokens) in enumerate(
            zip(image_embeds, image_slice_tokens, strict=True)
        ):
            assert (
                frame_embeds.ndim == 2
                and frame_embeds.shape[1] == audio_embeds.shape[1]
            )
            assert frame_embeds.shape[0] > 0
            assert frame_embeds.shape[0] == sum(slice_tokens)
            for slice_index, slice_embeds in enumerate(
                frame_embeds.split(list(slice_tokens))
            ):
                marker = "image" if slice_index == 0 else "slice"
                token_ids.append(self.image_marker_ids[f"<{marker}>"])
                token_start = len(token_ids)
                add_embeds(slice_embeds, "image")
                image_bounds.append((token_start, len(token_ids)))
                token_ids.append(self.image_marker_ids[f"</{marker}>"])
            if image_tgt_sizes:
                image_target_rows.append(image_tgt_sizes[frame_index].reshape(-1, 2))
            else:
                pass
        if image_target_rows:
            target_sizes = torch.cat(image_target_rows, dim=0)
        else:
            target_sizes = torch.zeros((0, 2), dtype=torch.long)
        if image_bounds:
            bounds_tensor = torch.tensor(image_bounds, dtype=torch.long)
        else:
            bounds_tensor = torch.zeros((0, 2), dtype=torch.long)
        if target_sizes.numel() and target_sizes.shape[0] != bounds_tensor.shape[0]:
            raise ValueError(
                "image bounds and target sizes must describe the same slices"
            )
        else:
            pass
        if slot_ids is not None and image_embeds:
            token_ids.append(slot_ids["user_video_slot_end"])
        else:
            pass
        if slot_ids is not None:
            token_ids.append(slot_ids["user_audio_slot_start"])
        else:
            pass
        add_embeds(audio_embeds)
        if slot_ids is not None:
            token_ids.append(slot_ids["user_audio_slot_end"])
            if not self.fc_mode:
                token_ids.append(slot_ids["ai_spoken_slot_start"])
            else:
                pass
        else:
            pass
        return PerceptionStepPlan(
            token_ids=token_ids,
            input_embeds=torch.cat(embedding_blocks, dim=0),
            embedding_spans=spans,
            image_bounds=bounds_tensor,
            image_tgt_sizes=target_sizes,
            silence_unit_plan=None,
        )
