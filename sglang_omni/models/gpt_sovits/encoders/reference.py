# SPDX-License-Identifier: Apache-2.0
"""Reference audio to prompt semantic ids, SoVITS reference spectrogram, speaker embedding and V5 mel prompt."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

import torch
import torchaudio
from safetensors import safe_open
from transformers import HubertModel

from sglang_omni.models.gpt_sovits.attention import CUDNN_ATTENTION_OFF
from sglang_omni.models.gpt_sovits.config import ENCODED_REQUESTS
from sglang_omni.models.gpt_sovits.encoders.speaker_verification import (
    SPEAKER_SAMPLE_RATE,
    ERes2NetV2,
)
from sglang_omni.models.gpt_sovits.sovits.config import (
    SEMANTIC_FRAME_STRIDE,
    SoVITSConfig,
)
from sglang_omni.models.gpt_sovits.sovits.spectrogram import spectrogram
from sglang_omni.models.gpt_sovits.sovits.synthesizer import SemanticCodec
from sglang_omni.models.gpt_sovits.sovits_v5.mel import (
    MEL_SAMPLE_RATE,
    log_mel_spectrogram,
    normalize_mel,
)
from sglang_omni.models.gpt_sovits.sovits_v5.synthesizer import SoVITSV5Config
from sglang_omni.preprocessing.cache_key import hash_bytes, reference_path_cache_key
from sglang_omni.scheduling.reference_encoder import KeyedReferenceEncodeHook
from sglang_omni.utils.audio import decode_audio, load_with_torchaudio

HUBERT_SAMPLE_RATE = 16000
MIN_REFERENCE_SECONDS = 3.0
MAX_REFERENCE_SECONDS = 10.0
# note (XXXXRT666): a long silent tail can make the semantic model stop before speech. Keep 10 ms at HuBERT's input rate.
HUBERT_TRAILING_SILENCE_SAMPLES = HUBERT_SAMPLE_RATE * 10 // 1000
# note (XXXXRT666): HuBERT gives 50 frames per second, so the largest graph holds the longest clip.
HUBERT_GRAPH_FRAMES = (512, 352, 256)
# note (XXXXRT666): a sinc kernel holds about (source / gcd) * (target / gcd) weights; 11025 Hz, the costliest standard rate, needs 564480
MAX_SINC_KERNEL_WEIGHTS = 1 << 20
# note (XXXXRT666): the HuBERT input gets the sharper kaiser_best low-pass (64 zero crossings, this rolloff); torchaudio's default Kaiser beta is already its beta
HUBERT_LOWPASS_FILTER_WIDTH = 64
HUBERT_ROLLOFF = 0.9475937167399596
# note (XXXXRT666): each cache holds one module per reference rate in use, plus the SoVITS rate to 16 kHz
MAX_CACHED_RESAMPLERS = 8


@functools.lru_cache(maxsize=MAX_CACHED_RESAMPLERS)
def windowed_sinc_resampler(
    source_rate: int, target_rate: int, device: torch.device
) -> torchaudio.transforms.Resample:
    """Default torchaudio Resample module; its kernel is built in float64 and stored as float32."""
    return torchaudio.transforms.Resample(source_rate, target_rate).to(device)


@functools.lru_cache(maxsize=MAX_CACHED_RESAMPLERS)
def hubert_resampler(
    source_rate: int, device: torch.device
) -> torchaudio.transforms.Resample:
    """Kaiser-windowed sinc Resample module from source_rate to the 16 kHz HuBERT rate."""
    return torchaudio.transforms.Resample(
        source_rate,
        HUBERT_SAMPLE_RATE,
        resampling_method="sinc_interp_kaiser",
        lowpass_filter_width=HUBERT_LOWPASS_FILTER_WIDTH,
        rolloff=HUBERT_ROLLOFF,
    ).to(device)


@dataclass(kw_only=True)
class HubertGraph:
    """The transformer and semantic codec for [rows, frames, hidden_size] projected features; valid_frames [rows, 1, 1, frames] is the key mask."""

    inputs: torch.Tensor
    valid_frames: torch.Tensor
    semantic_ids: torch.Tensor
    graph: torch.cuda.CUDAGraph


@dataclass(kw_only=True)
class ReferenceFeatures:
    """Semantic ids [frames] int64, spectrogram [1, bins, frames], speaker embedding [1, 20480] and normalized mel [1, 100, frames] float32.

    speaker_embedding is set for v2Pro and v2ProPlus, reference_mel for V5; otherwise each is None.
    """

    prompt_semantic_ids: torch.Tensor
    reference_spectrogram: torch.Tensor
    speaker_embedding: torch.Tensor | None
    reference_mel: torch.Tensor | None
    cache_id: str | None = None


class ReferenceEncoder:
    """Encodes one reference clip into everything the text-to-semantic model and SoVITS read from it."""

    def __init__(
        self,
        *,
        hubert: HubertModel,
        semantic_codec: SemanticCodec,
        sovits_config: SoVITSConfig | SoVITSV5Config,
        speaker_encoder: ERes2NetV2 | None,
        device: torch.device,
    ) -> None:
        if isinstance(sovits_config, SoVITSV5Config):
            assert sovits_config.sampling_rate == MEL_SAMPLE_RATE, sovits_config
        else:
            pass
        self.hubert = hubert
        self.hubert_graphs: dict[tuple[int, int], HubertGraph] = {}
        self.semantic_codec = semantic_codec
        self.sovits_config = sovits_config
        self.speaker_encoder = speaker_encoder
        self.device = device

    @classmethod
    def from_directory(
        cls,
        checkpoint_directory: Path,
        *,
        sovits_config: SoVITSConfig | SoVITSV5Config,
        device: torch.device,
        dtype: torch.dtype,
    ) -> ReferenceEncoder:
        """HuBERT, the SoVITS semantic codec and, for v2Pro and v2ProPlus, speaker verification; dtype is HuBERT's and speaker verification's."""
        hubert = HubertModel.from_pretrained(
            checkpoint_directory / "hubert", dtype=dtype
        )
        with torch.device("meta"):
            semantic_codec = SemanticCodec()
        # note (XXXXRT666): only the codec's tensors are read, the decoder's belong to the vocoder stage; V5 stores them in float16, and the codec runs in float32
        with safe_open(
            checkpoint_directory / "sovits" / "model.safetensors",
            framework="pt",
            device=str(device),
        ) as sovits_weights:
            semantic_codec.load_state_dict(
                {
                    name: sovits_weights.get_tensor(name).float()
                    for name in semantic_codec.state_dict()
                },
                assign=True,
            )
        if (
            isinstance(sovits_config, SoVITSConfig)
            and sovits_config.uses_speaker_embedding
        ):
            speaker_encoder = ERes2NetV2.from_directory(
                checkpoint_directory / "speaker_verification",
                device=device,
                dtype=dtype,
            )
        else:
            speaker_encoder = None
        return cls(
            hubert=hubert.to(device).eval(),
            semantic_codec=semantic_codec.eval().requires_grad_(False),
            sovits_config=sovits_config,
            speaker_encoder=speaker_encoder,
            device=device,
        )

    @CUDNN_ATTENTION_OFF
    @torch.no_grad()
    def capture_graphs(self, stream: torch.cuda.Stream, pool: tuple[int, int]) -> None:
        """Record the reference models on the frontend's serial stream, HuBERT for one clip and for a full batch."""
        if self.speaker_encoder is not None:
            self.speaker_encoder.capture_graphs(stream, pool)
        else:
            pass
        self.hubert_graphs.clear()
        with torch.cuda.stream(stream):
            # note (XXXXRT666): all graphs read the same input storage, and the smaller ones reuse the workspace of the largest.
            buffer = torch.zeros(
                ENCODED_REQUESTS * HUBERT_GRAPH_FRAMES[0],
                self.hubert.config.hidden_size,
                device=self.device,
                dtype=self.hubert.dtype,
            )
            for rows, frames in product((ENCODED_REQUESTS, 1), HUBERT_GRAPH_FRAMES):
                inputs = buffer[: rows * frames].view(rows, frames, -1)
                valid_frames = torch.ones(
                    (rows, 1, 1, frames), dtype=torch.bool, device=self.device
                )
                self.hubert_semantic_ids(inputs, valid_frames)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph, stream=stream, pool=pool, capture_error_mode="thread_local"
                ):
                    semantic_ids = self.hubert_semantic_ids(inputs, valid_frames)
                self.hubert_graphs[rows, frames] = HubertGraph(
                    inputs=inputs,
                    valid_frames=valid_frames,
                    semantic_ids=semantic_ids,
                    graph=graph,
                )

    def hubert_semantic_ids(
        self, inputs: torch.Tensor, valid_frames: torch.Tensor | None
    ) -> torch.Tensor:
        """Projected features [batch, frames, hidden_size] to semantic ids [batch, frames // 2]."""
        encoder = self.hubert.encoder
        if valid_frames is None:
            hidden_states = encoder(inputs).last_hidden_state
        else:
            # note (XXXXRT666): HubertEncoder builds its mask from [batch, frames], which synchronizes the GPU. The layers take the broadcast key mask directly.
            hidden_states = encoder.layer_norm(inputs + encoder.pos_conv_embed(inputs))
            for layer in encoder.layers:
                hidden_states = layer(hidden_states, attention_mask=valid_frames)
        return self.semantic_codec.extract_latent(hidden_states.transpose(1, 2))[:, 0]

    def prompt_semantic_ids(self, inputs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Semantic ids of each clip's projected features [1, frames, hidden_size], from one replay when a graph has this many rows."""
        longest = max(clip.shape[1] for clip in inputs)
        frames = min(size for size in HUBERT_GRAPH_FRAMES if size >= longest)
        captured = self.hubert_graphs.get((len(inputs), frames))
        if captured is None:
            return [self.hubert_semantic_ids(clip, None)[0] for clip in inputs]
        else:
            pass
        # note (XXXXRT666): the positional convolution reads past a clip's end, so its padding must be zero as well as masked.
        captured.inputs.zero_()
        captured.valid_frames.zero_()
        for row, clip in enumerate(inputs):
            captured.inputs[row : row + 1, : clip.shape[1]].copy_(clip)
            captured.valid_frames[row, :, :, : clip.shape[1]].fill_(True)
        captured.graph.replay()
        return [
            captured.semantic_ids[row, : clip.shape[1] // SEMANTIC_FRAME_STRIDE].clone()
            for row, clip in enumerate(inputs)
        ]

    def encode(self, waveform: torch.Tensor, sample_rate: int) -> ReferenceFeatures:
        """Encode float32 audio shaped [samples] or [channels, samples] at its own sample rate."""
        return self.encode_batch([(waveform, sample_rate)])[0]

    @CUDNN_ATTENTION_OFF
    @torch.no_grad()
    def encode_batch(
        self, clips: list[tuple[torch.Tensor, int]]
    ) -> list[ReferenceFeatures]:
        """encode for several clips, which share one HuBERT replay when they fill a graph."""
        prepared = [self.prepare_audio(*clip) for clip in clips]
        semantic_ids = self.prompt_semantic_ids([inputs for _, inputs in prepared])
        return [
            self.reference_features(sovits_audio, clip_ids)
            for (sovits_audio, _), clip_ids in zip(prepared, semantic_ids, strict=True)
        ]

    def prepare_audio(
        self, waveform: torch.Tensor, sample_rate: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The clip at the SoVITS rate [1, samples] and its projected HuBERT features [1, frames, hidden_size]."""
        reference_sample_rate = self.sovits_config.sampling_rate
        rate_divisor = math.gcd(sample_rate, reference_sample_rate)
        sinc_kernel_weights = (sample_rate // rate_divisor) * (
            reference_sample_rate // rate_divisor
        )
        if sample_rate <= 0 or sinc_kernel_weights > MAX_SINC_KERNEL_WEIGHTS:
            raise ValueError(
                f"Unsupported reference sample rate {sample_rate} Hz; use a standard rate such as 16000, 44100 or 48000 Hz"
            )
        elif waveform.ndim not in (1, 2):
            raise ValueError(
                f"Reference audio must be [samples] or [channels, samples], got shape {tuple(waveform.shape)}"
            )
        else:
            pass
        duration_seconds = waveform.shape[-1] / sample_rate
        if not MIN_REFERENCE_SECONDS <= duration_seconds <= MAX_REFERENCE_SECONDS:
            raise ValueError(
                f"Reference audio must be {MIN_REFERENCE_SECONDS:g}-{MAX_REFERENCE_SECONDS:g} seconds long, got {duration_seconds:.4f} s"
            )
        else:
            pass

        audio = waveform.to(device=self.device, dtype=torch.float32, non_blocking=True)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        else:
            audio = audio.mean(dim=0, keepdim=True)

        hubert_audio = hubert_resampler(sample_rate, self.device)(audio)
        silence = torch.zeros(1, HUBERT_TRAILING_SILENCE_SAMPLES, device=self.device)
        hubert_input = torch.cat([hubert_audio, silence], dim=1)
        # note (XXXXRT666): GroupNorm in the convolutions normalizes over time, so each clip runs through them at its own length.
        convolved = self.hubert.feature_extractor(hubert_input.to(self.hubert.dtype))
        sovits_audio = windowed_sinc_resampler(
            sample_rate, reference_sample_rate, self.device
        )(audio)
        return sovits_audio, self.hubert.feature_projection(convolved.transpose(1, 2))

    def reference_features(
        self, sovits_audio: torch.Tensor, prompt_semantic_ids: torch.Tensor
    ) -> ReferenceFeatures:
        reference_sample_rate = self.sovits_config.sampling_rate
        # note (XXXXRT666): the V5 mel prompt is taken before the peak normalization the spectrogram gets
        if isinstance(self.sovits_config, SoVITSV5Config):
            reference_mel = normalize_mel(log_mel_spectrogram(sovits_audio))
        else:
            reference_mel = None
        sovits_audio = sovits_audio / torch.clamp(sovits_audio.abs().max(), min=1.0)
        reference_spectrogram = spectrogram(
            sovits_audio,
            filter_length=self.sovits_config.filter_length,
            hop_length=self.sovits_config.hop_length,
            win_length=self.sovits_config.win_length,
        )

        if self.speaker_encoder is not None:
            speaker_embedding = self.speaker_encoder.embed(
                windowed_sinc_resampler(
                    reference_sample_rate, SPEAKER_SAMPLE_RATE, self.device
                )(sovits_audio)
            )
        else:
            speaker_embedding = None
        return ReferenceFeatures(
            prompt_semantic_ids=prompt_semantic_ids,
            reference_spectrogram=reference_spectrogram,
            speaker_embedding=speaker_embedding,
            reference_mel=reference_mel,
        )


@dataclass(frozen=True, kw_only=True)
class ReferenceAudio:
    """One request's reference clip: a local path, or the bytes its base64 data URI carried; encoded holds its features when a batch of clips has produced them."""

    source: str
    audio_bytes: bytes | None
    encoded: ReferenceFeatures | None = None

    def load(self) -> tuple[torch.Tensor, int]:
        """Float32 samples at the clip's own rate; WAV bytes skip the startup of the general decoder."""
        source_name = "GPT-SoVITS reference"
        if self.audio_bytes is not None:
            return decode_audio(self.audio_bytes, source_name=source_name)
        elif Path(self.source).is_file():
            return decode_audio(Path(self.source).read_bytes(), source_name=source_name)
        else:
            # note (XXXXRT666): decode_audio would download a URL. The general decoder reports the missing file.
            return load_with_torchaudio(self.source, source_name=source_name)


class StoredReferenceFeatures(TypedDict):
    cache_id: str
    prompt_semantic_ids: torch.Tensor
    reference_spectrogram: torch.Tensor
    speaker_embedding: torch.Tensor | None
    reference_mel: torch.Tensor | None


def clone_optional(tensor: torch.Tensor | None) -> torch.Tensor | None:
    return None if tensor is None else tensor.clone()


class ReferenceFeaturesCacheHook(
    KeyedReferenceEncodeHook[
        ReferenceAudio, ReferenceFeatures, StoredReferenceFeatures, ReferenceAudio
    ]
):
    """ReferenceEncoder output keyed by the clip's bytes; entries stay on the encoder's device and each hit gets its own copy."""

    model_id = "gpt_sovits"
    encoder_id = "hubert+semantic_codec+speaker_verification+v5_mel"
    artifact_kind = "reference_features"
    # note (XXXXRT666): each preprocessor owns its caches, so the weights and dtype are fixed and the key carries only the content
    encoder_config_hash = ""

    def __init__(
        self, *, reference_encoder: ReferenceEncoder, model_revision: str
    ) -> None:
        self.reference_encoder = reference_encoder
        self.model_revision = model_revision

    def input_key(self, reference_audio: ReferenceAudio) -> str | None:
        """The content hash; None, which skips the cache, for a source that is not a readable local file."""
        if reference_audio.audio_bytes is not None:
            return f"bytes:{hash_bytes(reference_audio.audio_bytes)}"
        else:
            return reference_path_cache_key(reference_audio.source)

    def encode_one(self, reference_audio: ReferenceAudio) -> ReferenceFeatures:
        if reference_audio.encoded is not None:
            return reference_audio.encoded
        else:
            return self.reference_encoder.encode(*reference_audio.load())

    def encode_batch(self, clips: list[ReferenceAudio]) -> list[ReferenceFeatures]:
        return self.reference_encoder.encode_batch([clip.load() for clip in clips])

    def store_artifact(self, features: ReferenceFeatures) -> StoredReferenceFeatures:
        return StoredReferenceFeatures(
            # note (XXXXRT666): the vocoder can identify copies of the same encoding even if a file at the original path changes.
            cache_id=uuid4().hex,
            prompt_semantic_ids=features.prompt_semantic_ids,
            reference_spectrogram=features.reference_spectrogram,
            speaker_embedding=features.speaker_embedding,
            reference_mel=features.reference_mel,
        )

    def load_artifact(self, stored: StoredReferenceFeatures) -> ReferenceFeatures:
        return ReferenceFeatures(
            cache_id=stored["cache_id"],
            prompt_semantic_ids=stored["prompt_semantic_ids"].clone(),
            reference_spectrogram=stored["reference_spectrogram"].clone(),
            speaker_embedding=clone_optional(stored["speaker_embedding"]),
            reference_mel=clone_optional(stored["reference_mel"]),
        )
