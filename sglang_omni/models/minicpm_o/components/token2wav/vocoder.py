# SPDX-License-Identifier: Apache-2.0
# Adapted from Step-Audio2; see THIRD_PARTY_NOTICES.md.
# Modifications: explicit device ownership and restricted checkpoint loading.
"""Load the MiniCPM-o vocoder and prepare speaker conditioning."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import numpy as np
import onnxruntime
import torch
import torchaudio
import torchaudio.compliance.kaldi as kaldi
import whisper
import yaml
from librosa.filters import mel as librosa_mel

from sglang_omni.models.minicpm_o.components.token2wav.conformer import (
    UpsampleConformerEncoderV2,
)
from sglang_omni.models.minicpm_o.components.token2wav.dit import DiT
from sglang_omni.models.minicpm_o.components.token2wav.flow import (
    CausalConditionalCFM,
    CausalMaskedDiffWithXvec,
)
from sglang_omni.models.minicpm_o.components.token2wav.flow_cuda_graph import (
    FlowCudaGraphRunner,
)
from sglang_omni.models.minicpm_o.components.token2wav.hift import HiFTGenerator
from sglang_omni.models.minicpm_o.components.token2wav.packed_dit_cuda_graph import (
    PackedDiTCudaGraphRunner,
)
from sglang_omni.models.minicpm_o.components.token2wav.speech_tokenizer import (
    S3TokenizerV2,
)
from sglang_omni.models.minicpm_o.routing import validate_speaker_reference_length
from sglang_omni.platforms.device_graph import freeze_gc_for_capture
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeHook,
    ReferenceEncodeKey,
)
from sglang_omni.utils.audio import load_with_torchaudio

# note (Junnan Li): stepaudio2 Token2wav keeps the prompt plus this many frames so positions stay in range.
FLOW_CACHE_TAIL_FRAMES = 100
SILENCE_TOKEN_ID = 4218
MEL_CACHE_FRAMES = 8
SAMPLES_PER_MEL_FRAME = 480
# note (Junnan Li): cuDNN builds a convolution plan per input shape, so HiFT batches are padded to a few repeating sizes.
HIFT_BATCH_GRANULE = 8


def hift_batch_rows(rows: int) -> int:
    if rows <= HIFT_BATCH_GRANULE:
        return 1 << (rows - 1).bit_length()
    else:
        return -(-rows // HIFT_BATCH_GRANULE) * HIFT_BATCH_GRANULE


@dataclass(kw_only=True, frozen=True)
class SpeakerPrompt:
    """Prompt tokens, their lengths, the speaker embedding, and the prompt mel."""

    prompt_tokens: torch.Tensor
    prompt_token_lengths: torch.Tensor
    speaker_embedding: torch.Tensor
    prompt_mel: torch.Tensor


StreamCaches = tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]


def clone_stream_caches(caches: StreamCaches) -> StreamCaches:
    """Return an independent copy of read-only prefilled flow and HiFT caches."""
    flow_cache, hift_cache = caches
    return (
        {name: tensor.clone() for name, tensor in flow_cache.items()},
        {name: tensor.clone() for name, tensor in hift_cache.items()},
    )


def chunk_graph_stream_counts(max_streams: int) -> tuple[int, ...]:
    """Return power-of-two chunk-graph stream buckets up to and including max_streams."""
    return tuple(
        2**power for power in range(max_streams.bit_length()) if 2**power < max_streams
    ) + (max_streams,)


HiftBatchKey = tuple[int, bool, int, int, int, bool]


@dataclass(kw_only=True, frozen=True)
class StreamChunk:
    token_ids: list[int]
    prompt: SpeakerPrompt
    caches: StreamCaches
    is_last_chunk: bool
    noise_generator: torch.Generator | None = None
    # FC turn-start policy (reference O5.5): floor the first mel frames, notch the
    # seam at the silence-prefix boundary, and prepend the 160 ms zero prefix.
    fc_mel_floor_frames: int = 0
    fc_seam_notch: tuple[int, int] | None = None
    fc_gate_pos: int = 0
    fc_left_pad_samples: int = 0


def apply_fc_mel_floor(predicted_mel: torch.Tensor, frames: int) -> torch.Tensor:
    """Replace the leading N mel frames with each channel's chunk minimum."""
    if frames <= 0 or predicted_mel.shape[2] == 0:
        return predicted_mel
    else:
        count = min(frames, predicted_mel.shape[2])
        lowest = predicted_mel.amin(dim=2, keepdim=True)
        floored = predicted_mel.clone()
        floored[:, :, :count] = lowest.expand(-1, -1, count)
        return floored


def apply_fc_turn_start_postprocess(
    speech: np.ndarray,
    *,
    notch_centre: int | None,
    notch_half: int,
    gate_pos: int,
    left_pad_samples: int,
) -> np.ndarray:
    """Apply the reference O5.5 FC turn-start seam notch and first-chunk zero prefix."""
    if notch_centre is not None and notch_half > 0 and speech.shape[-1] > 0:
        length = speech.shape[-1]
        start = gate_pos
        end = start + length
        if start < notch_centre + notch_half and end > notch_centre - notch_half:
            positions = np.arange(start, end, dtype=np.float32)
            distance = np.clip(
                np.abs(positions - notch_centre) / float(notch_half), 0.0, 1.0
            )
            gain = 0.5 - 0.5 * np.cos(np.pi * distance)
            speech = speech * gain
        else:
            pass
    else:
        pass
    if left_pad_samples > 0 and speech.shape[-1] > 0:
        pad_shape = [(0, 0)] * (speech.ndim - 1) + [(left_pad_samples, 0)]
        speech = np.pad(speech, pad_shape, mode="constant")
    else:
        pass
    return speech


FLOW_TYPES = {
    "!new:cosyvoice2.flow.flow.CausalMaskedDiffWithXvec": CausalMaskedDiffWithXvec,
    "!new:cosyvoice2.transformer.upsample_encoder_v2.UpsampleConformerEncoderV2": UpsampleConformerEncoderV2,
    "!new:cosyvoice2.flow.flow_matching.CausalConditionalCFM": CausalConditionalCFM,
    "!new:cosyvoice2.flow.decoder_dit.DiT": DiT,
}


def load_flow(path: Path) -> CausalMaskedDiffWithXvec:
    """Read only the four component tags used by the checkpoint's flow.yaml."""

    class FlowLoader(yaml.SafeLoader):
        pass

    def construct_component(
        loader: FlowLoader, node: yaml.MappingNode
    ) -> torch.nn.Module:
        return FLOW_TYPES[node.tag](**loader.construct_mapping(node, deep=True))

    for tag in FLOW_TYPES:
        FlowLoader.add_constructor(tag, construct_component)
    with path.open() as stream:
        config = yaml.load(stream, Loader=FlowLoader)
    if not isinstance(config, dict) or not isinstance(
        config.get("flow"), CausalMaskedDiffWithXvec
    ):
        raise ValueError("flow.yaml must define a MiniCPM-o flow model")
    else:
        pass
    return config["flow"]


@lru_cache(maxsize=1)
def prompt_mel_filters() -> tuple[torch.Tensor, torch.Tensor]:
    mel = librosa_mel(sr=24000, n_fft=1920, n_mels=80, fmin=0, fmax=8000)
    return torch.from_numpy(mel).float(), torch.hann_window(1920)


def prompt_mel_spectrogram(audio: torch.Tensor) -> torch.Tensor:
    """Compute the checkpoint's 24 kHz, 80-bin, 50 Hz conditioning features."""
    mel, window = prompt_mel_filters()
    audio = torch.nn.functional.pad(
        audio.unsqueeze(1), (720, 720), mode="reflect"
    ).squeeze(1)
    spectrum = torch.view_as_real(
        torch.stft(
            audio,
            1920,
            hop_length=480,
            win_length=1920,
            window=window.to(audio.device),
            center=False,
            pad_mode="reflect",
            normalized=False,
            onesided=True,
            return_complex=True,
        )
    )
    spectrum = torch.sqrt(spectrum.pow(2).sum(-1) + 1e-9)
    return torch.log(
        torch.clamp(torch.matmul(mel.to(audio.device), spectrum), min=1e-5)
    )


class SpeakerReferenceFeatures(TypedDict):
    tokenizer_mel: torch.Tensor
    speaker_embedding: torch.Tensor
    prompt_mel: torch.Tensor


class SpeakerReferenceEncoder(
    ReferenceEncodeHook[
        bytes, SpeakerReferenceFeatures, SpeakerReferenceFeatures, bytes
    ]
):
    """Prepare speaker conditioning on CPU before codec tokens are available."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = str(model_path)
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = (
            onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        options.intra_op_num_threads = 1
        self.speaker_model = onnxruntime.InferenceSession(
            str(model_path / "campplus.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    @torch.inference_mode()
    def __call__(self, source: str | bytes) -> SpeakerReferenceFeatures:
        audio, sample_rate = load_with_torchaudio(
            source, source_name="speaker reference"
        )
        validate_speaker_reference_length(audio.shape[-1], sample_rate)
        if sample_rate != 16000:
            speech = torchaudio.transforms.Resample(sample_rate, 16000)(audio)
        else:
            speech = audio
        # note (MayDomine): tokenizer/voice embedding use channel zero; mel uses mono.
        speech = speech[0]
        tokenizer_mel = whisper.log_mel_spectrogram(speech, n_mels=128).unsqueeze(0)
        fbank_features = kaldi.fbank(
            speech.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        fbank_features = fbank_features - fbank_features.mean(dim=0, keepdim=True)
        speaker_embedding = torch.from_numpy(
            self.speaker_model.run(
                None,
                {
                    self.speaker_model.get_inputs()[0]
                    .name: fbank_features.unsqueeze(0)
                    .numpy()
                },
            )[0]
        )
        audio = audio.mean(dim=0, keepdim=True)
        if sample_rate != 24000:
            audio = torchaudio.transforms.Resample(sample_rate, 24000)(audio)
        else:
            pass
        return SpeakerReferenceFeatures(
            tokenizer_mel=tokenizer_mel,
            speaker_embedding=speaker_embedding,
            prompt_mel=prompt_mel_spectrogram(audio).transpose(1, 2),
        )

    def normalize_input(self, raw_input: bytes) -> bytes:
        return raw_input

    def cache_key(self, reference: bytes) -> ReferenceEncodeKey:
        return ReferenceEncodeKey(
            model_id=self.model_path,
            model_revision="",
            encoder_id="campplus-mel",
            encoder_config_hash="tokenizer-16khz-128bins-prompt-24khz-80bins",
            artifact_kind="speaker_reference_features",
            input_key=hash_bytes(reference),
        )

    def encode_one(self, reference: bytes) -> SpeakerReferenceFeatures:
        return self(reference)

    def store_artifact(
        self, features: SpeakerReferenceFeatures
    ) -> SpeakerReferenceFeatures:
        return features

    def load_artifact(
        self, features: SpeakerReferenceFeatures
    ) -> SpeakerReferenceFeatures:
        return features


class Token2Wav(torch.nn.Module):
    def __init__(
        self,
        model_path: Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
        n_timesteps: int = 10,
        hift_weights_file: str = "hift.pt",
    ) -> None:
        super().__init__()
        if n_timesteps <= 0:
            raise ValueError("n_timesteps must be positive")
        else:
            pass
        self.device = device
        self.dtype = dtype
        self.n_timesteps = n_timesteps
        self.audio_tokenizer = (
            S3TokenizerV2(model_path / "speech_tokenizer_v2_25hz.onnx")
            .to(device)
            .eval()
        )
        self.reference_encoder = SpeakerReferenceEncoder(model_path)
        self.flow = load_flow(model_path / "flow.yaml")
        if dtype != torch.float32:
            self.flow.to(dtype)
        else:
            pass
        flow_weights = torch.load(
            model_path / "flow.pt", map_location="cpu", weights_only=True
        )
        checkpoint_speaker_projection = "spk_embed_affine_layer."
        self.flow.load_state_dict(
            {
                (
                    key.replace(
                        checkpoint_speaker_projection,
                        "speaker_embedding_projection.",
                        1,
                    )
                    if key.startswith(checkpoint_speaker_projection)
                    else key
                ): value
                for key, value in flow_weights.items()
            },
            strict=True,
        )
        self.flow.to(device).eval()
        self.hift = HiFTGenerator()
        weights = torch.load(
            model_path / hift_weights_file, map_location="cpu", weights_only=True
        )
        self.hift.load_state_dict(
            {key.removeprefix("generator."): value for key, value in weights.items()},
            strict=True,
        )
        self.hift.to(device).eval()
        self.mel_cache_len = MEL_CACHE_FRAMES
        self.source_cache_len = MEL_CACHE_FRAMES * SAMPLES_PER_MEL_FRAME
        self.speech_window = torch.from_numpy(np.hamming(2 * self.source_cache_len)).to(
            device
        )

    @torch.inference_mode()
    def capture_flow_graphs(
        self,
        flow_capture_shapes: tuple[tuple[int, int], ...],
        packed_capture_shapes: tuple[tuple[int, int], ...],
    ) -> None:
        """Capture dense steps or compose Flow boundaries around eager packed DiT."""
        decoder = self.flow.decoder
        estimator = decoder.estimator
        with freeze_gc_for_capture():
            if estimator.enable_variable_length and packed_capture_shapes:
                packed_runner = PackedDiTCudaGraphRunner(
                    estimator.run_packed_blocks,
                    device=self.device,
                    hidden_size=estimator.in_proj.out_features,
                    output_channels=estimator.out_channels,
                    convolution_guard_frames=estimator.blocks[0].conv.kernel_size - 1,
                )
                packed_runner.capture(packed_capture_shapes)
                estimator.packed_graph_runner = packed_runner
            else:
                pass
            runner = FlowCudaGraphRunner(
                decoder.euler_step,
                decoder.rand_noise,
                estimator=estimator,
                inference_cfg_rate=decoder.inference_cfg_rate,
            )
            runner.capture(flow_capture_shapes)
            decoder.graph_runner = runner

    @torch.inference_mode()
    def prepare_prompt(self, source: str | bytes) -> SpeakerPrompt:
        return self.prepare_prompt_from_features(self.reference_encoder(source))

    @torch.inference_mode()
    def prepare_prompt_from_features(
        self, features: SpeakerReferenceFeatures
    ) -> SpeakerPrompt:
        mel = features["tokenizer_mel"]
        mel_lengths = torch.tensor(
            [mel.shape[2]], dtype=torch.int32, device=self.device
        )
        prompt_tokens, prompt_token_lengths = self.audio_tokenizer(
            mel.to(self.device), mel_lengths
        )
        speaker_embedding = features["speaker_embedding"].to(self.device)
        prompt_mel = features["prompt_mel"].to(self.device)
        prompt_mel = torch.nn.functional.pad(
            prompt_mel,
            (
                0,
                0,
                0,
                prompt_tokens.shape[1] * self.flow.up_rate - prompt_mel.shape[1],
            ),
            mode="replicate",
        )
        return SpeakerPrompt(
            prompt_tokens=prompt_tokens,
            prompt_token_lengths=prompt_token_lengths,
            speaker_embedding=speaker_embedding,
            prompt_mel=prompt_mel,
        )

    @torch.inference_mode()
    def open_stream(self, prompt: SpeakerPrompt) -> StreamCaches:
        """Return the flow and HiFT caches that start a streaming decode."""
        prompt_speech_tokens = prompt.prompt_tokens
        speaker_embedding = prompt.speaker_embedding
        prompt_mels = prompt.prompt_mel
        right_pad_speech_tokens = torch.full(
            (1, self.flow.pre_lookahead_len),
            SILENCE_TOKEN_ID,
            device=prompt_speech_tokens.device,
            dtype=prompt_speech_tokens.dtype,
        )
        with torch.amp.autocast(
            self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            flow_cache = self.flow.setup_cache(
                torch.cat([prompt_speech_tokens, right_pad_speech_tokens], dim=1),
                prompt_mels,
                speaker_embedding,
                n_timesteps=self.n_timesteps,
            )
        hift_cache = dict(
            mel=torch.zeros(1, prompt_mels.shape[2], 0, device=self.device),
            source=torch.zeros(1, 1, 0, device=self.device),
            speech=torch.zeros(1, 0, device=self.device),
        )
        return flow_cache, hift_cache

    @torch.inference_mode()
    def capture_chunk_graphs(
        self,
        prompt: SpeakerPrompt,
        caches: StreamCaches,
        *,
        stream_counts: tuple[int, ...],
        frame_counts: tuple[int, ...],
        extended_history_capacities: tuple[int, ...] = (),
    ) -> None:
        """Capture the flow's chunk loop for streams that continue this voice, or any voice with a prompt no longer.

        A stream's history never exceeds the prompt plus FLOW_CACHE_TAIL_FRAMES; longer histories run eagerly unless covered by extended_history_capacities.
        """
        flow_cache, _ = caches
        if self.device.type in {"cuda", "npu"}:
            with torch.amp.autocast(
                self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
            ):
                self.flow.decoder.capture_chunk_graphs(
                    stream_counts=stream_counts,
                    frame_counts=frame_counts,
                    history_capacity=prompt.prompt_mel.shape[1]
                    + FLOW_CACHE_TAIL_FRAMES,
                    convolution_cache=flow_cache["estimator_convolution_cache"],
                    attention_cache=flow_cache["estimator_attention_cache"],
                    extended_history_capacities=extended_history_capacities,
                )
        else:
            pass

    @torch.inference_mode()
    def warm_up_vocoder(self, max_rows: int, max_chunk_frames: int) -> None:
        for rows in sorted({hift_batch_rows(rows) for rows in range(1, max_rows + 1)}):
            for frames in range(
                self.flow.up_rate,
                self.mel_cache_len + max_chunk_frames + 1,
                self.flow.up_rate,
            ):
                self.hift(
                    torch.zeros(
                        rows, self.flow.output_size, frames, device=self.device
                    ),
                    torch.zeros(rows, 1, 0, device=self.device),
                )

    def trim_attention_history(
        self,
        chunk: StreamChunk,
        new_frame_count: int,
        flow_cache: dict[str, torch.Tensor],
    ) -> None:
        prompt_mel_frames = chunk.prompt.prompt_mel.shape[1]
        estimator = flow_cache["estimator_attention_cache"]
        prompt_start_frame = estimator.shape[4] - prompt_mel_frames
        # note (goldenfox2025): the estimator prepends windows but keeps rows within each window chronological, so a partial window must keep its suffix.
        window_end_frames = [new_frame_count]
        previous_end_frames = chunk.caches[0].get("estimator_window_ends")
        if previous_end_frames is not None:
            window_end_frames.extend(
                new_frame_count + end_frame
                for end_frame in previous_end_frames.tolist()
            )
        else:
            assert prompt_start_frame == new_frame_count, (
                prompt_start_frame,
                new_frame_count,
            )
        if prompt_start_frame > FLOW_CACHE_TAIL_FRAMES:
            boundary_window_index = bisect_left(
                window_end_frames, FLOW_CACHE_TAIL_FRAMES
            )
            window_start_frame = (
                window_end_frames[boundary_window_index - 1]
                if boundary_window_index
                else 0
            )
            window_end_frame = window_end_frames[boundary_window_index]
            skipped_frame_count = window_end_frame - FLOW_CACHE_TAIL_FRAMES
            flow_cache["estimator_attention_cache"] = torch.cat(
                (
                    estimator[..., :window_start_frame, :],
                    estimator[
                        ...,
                        window_start_frame + skipped_frame_count : window_end_frame,
                        :,
                    ],
                    estimator[..., prompt_start_frame:, :],
                ),
                dim=4,
            )
            window_end_frames = window_end_frames[:boundary_window_index] + [
                FLOW_CACHE_TAIL_FRAMES
            ]
        else:
            pass
        flow_cache["estimator_window_ends"] = torch.tensor(
            window_end_frames, device="cpu"
        )
        conformer = flow_cache["conformer_attention_cache"]
        if conformer.shape[3] > prompt_mel_frames + FLOW_CACHE_TAIL_FRAMES:
            # note (goldenfox2025): lower-rate layers pack repeated whole histories, so trim in token units before repeating.
            stride = self.flow.up_rate
            lower_layers = len(self.flow.encoder.encoders)
            prompt_tokens = prompt_mel_frames // stride
            history_tokens = FLOW_CACHE_TAIL_FRAMES // stride
            lower_history = torch.cat(
                (
                    conformer[:lower_layers, :, :, :prompt_tokens],
                    conformer[:lower_layers, :, :, -history_tokens:],
                ),
                dim=3,
            )
            upper_history = torch.cat(
                (
                    conformer[lower_layers:, :, :, :prompt_mel_frames],
                    conformer[lower_layers:, :, :, -FLOW_CACHE_TAIL_FRAMES:],
                ),
                dim=3,
            )
            flow_cache["conformer_attention_cache"] = torch.cat(
                (lower_history.repeat(1, 1, 1, stride, 1), upper_history)
            )
        else:
            pass

    @torch.inference_mode()
    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, StreamCaches]]:
        """Encode the session runtime's signed 16-bit PCM once at its byte boundary."""
        return [
            ((waveform * 32767.0).astype("<i2").tobytes(), caches)
            for waveform, caches in self.stream_waveforms(chunks)
        ]

    @torch.inference_mode()
    def stream_waveforms(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[np.ndarray, StreamCaches]]:
        """Decode one chunk per stream, keeping float32 samples for downstream audio processing."""
        with torch.amp.autocast(
            self.device.type, dtype=self.dtype, enabled=self.dtype != torch.float32
        ):
            decoded = self.flow.inference_chunks(
                token_ids=[
                    torch.tensor(
                        [chunk.token_ids], dtype=torch.int32, device=self.device
                    )
                    for chunk in chunks
                ],
                speaker_embeddings=torch.cat(
                    [chunk.prompt.speaker_embedding for chunk in chunks]
                ),
                caches=[chunk.caches[0] for chunk in chunks],
                is_last_chunk=[chunk.is_last_chunk for chunk in chunks],
                n_timesteps=self.n_timesteps,
            )
        for index, chunk in enumerate(chunks):
            if chunk.fc_mel_floor_frames > 0:
                predicted_mel, flow_cache = decoded[index]
                decoded[index] = (
                    apply_fc_mel_floor(predicted_mel, chunk.fc_mel_floor_frames),
                    flow_cache,
                )
            else:
                pass
        groups: dict[HiftBatchKey, list[int]] = defaultdict(list)
        for index, (chunk, (predicted_mel, flow_cache)) in enumerate(
            zip(chunks, decoded, strict=True)
        ):
            self.trim_attention_history(chunk, predicted_mel.shape[2], flow_cache)
            hift_cache = chunk.caches[1]
            groups[
                (
                    predicted_mel.shape[2],
                    chunk.is_last_chunk,
                    hift_cache["mel"].shape[2],
                    hift_cache["source"].shape[2],
                    hift_cache["speech"].shape[1],
                    chunk.noise_generator is not None,
                )
            ].append(index)
        gpu_waveforms: dict[int, torch.Tensor] = {}
        next_caches_by_index: dict[int, StreamCaches] = {}
        for indices in groups.values():
            is_last_chunk = chunks[indices[0]].is_last_chunk
            hift_cache = {
                name: torch.cat([chunks[index].caches[1][name] for index in indices])
                for name in ("mel", "source", "speech")
            }
            predicted_mel = torch.cat([decoded[index][0] for index in indices])
            hift_cache_speech = hift_cache["speech"]
            mel = torch.concat([hift_cache["mel"], predicted_mel], dim=2)
            noise_generators = [
                chunks[index].noise_generator
                for index in indices
                if chunks[index].noise_generator is not None
            ]
            assert len(noise_generators) in (0, len(indices))
            padding_rows = hift_batch_rows(len(indices)) - len(indices)
            if padding_rows:
                # note (Junnan Li): Padding rows repeat the last row; HiFT treats rows independently and their output is dropped.
                hift_mel = torch.cat((mel, mel[-1:].expand(padding_rows, -1, -1)))
                hift_source = torch.cat(
                    (
                        hift_cache["source"],
                        hift_cache["source"][-1:].expand(padding_rows, -1, -1),
                    )
                )
            else:
                hift_mel = mel
                hift_source = hift_cache["source"]
            if noise_generators:
                speech, source = self.hift(
                    hift_mel.float(),
                    hift_source,
                    noise_generators=noise_generators,
                )
            else:
                speech, source = self.hift(hift_mel.float(), hift_source)
            if padding_rows:
                speech, source = speech[: len(indices)], source[: len(indices)]
            else:
                pass
            if hift_cache_speech.shape[-1] > 0:
                overlap = min(
                    self.source_cache_len, speech.shape[-1], hift_cache_speech.shape[-1]
                )
                speech = speech.clone()
                speech[..., :overlap] = (
                    speech[..., :overlap] * self.speech_window[:overlap]
                    + hift_cache_speech[..., -overlap:]
                    * self.speech_window[
                        self.source_cache_len : self.source_cache_len + overlap
                    ]
                )
            else:
                pass
            next_hift_cache = dict(
                mel=mel[..., -self.mel_cache_len :],
                source=source[:, :, -self.source_cache_len :],
                speech=speech[:, -self.source_cache_len :],
            )
            if not is_last_chunk:
                speech = speech[:, : -self.source_cache_len]
            else:
                pass
            for position, index in enumerate(indices):
                gpu_waveforms[index] = speech[position].float().reshape(-1)
                next_caches_by_index[index] = (
                    decoded[index][1],
                    {
                        name: value[position : position + 1].clone()
                        for name, value in next_hift_cache.items()
                    },
                )
        # note (goldenfox2025): coalesce host readback once across all HiFT groups so mixed batches avoid inter-group GPU syncs.
        ordered_waveforms = [gpu_waveforms[index] for index in range(len(chunks))]
        sample_counts = [int(waveform.numel()) for waveform in ordered_waveforms]
        if sum(sample_counts) > 0:
            host_waveforms = torch.cat(ordered_waveforms).cpu().numpy()
            offsets = np.cumsum(sample_counts[:-1])
            split_waveforms = list(np.split(host_waveforms, offsets))
        else:
            split_waveforms = [np.zeros(0, dtype=np.float32) for _ in chunks]
        for index, row in enumerate(split_waveforms):
            chunk = chunks[index]
            if chunk.fc_seam_notch is not None or chunk.fc_left_pad_samples:
                row = apply_fc_turn_start_postprocess(
                    row,
                    notch_centre=(
                        chunk.fc_seam_notch[0]
                        if chunk.fc_seam_notch is not None
                        else None
                    ),
                    notch_half=(
                        chunk.fc_seam_notch[1] if chunk.fc_seam_notch is not None else 0
                    ),
                    gate_pos=chunk.fc_gate_pos,
                    left_pad_samples=chunk.fc_left_pad_samples,
                )
            else:
                pass
            split_waveforms[index] = np.clip(row, -1.0, 1.0)
        return [
            (split_waveforms[index], next_caches_by_index[index])
            for index in range(len(chunks))
        ]
