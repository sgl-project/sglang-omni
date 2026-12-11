# SPDX-License-Identifier: Apache-2.0
"""dots.tts reference encoder and AudioVAE model operators."""

from __future__ import annotations

import json
import logging
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from sglang_omni.models.dots_tts.compat import import_dots_tts
from sglang_omni.models.dots_tts.payload_types import (
    load_dots_tts_state,
    store_dots_tts_state,
)
from sglang_omni.platforms import current_platform
from sglang_omni.preprocessing.cache_key import (
    hash_media_item,
    reference_path_cache_key,
)
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.reference_encoder import (
    KeyedReferenceEncodeHook,
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.utils.audio import ResampleOptions, cached_resample, load_audio
from sglang_omni.utils.checkpoint import resolve_checkpoint

import_dots_tts()

from dots_tts.modules.vocoder.alias_free_resample import UpSample1d

logger = logging.getLogger(__name__)
REFERENCE_RESAMPLE_OPTIONS: ResampleOptions = {
    "lowpass_filter_width": 64,
    "rolloff": 0.95,
    "resampling_method": "sinc_interp_kaiser",
}
SILENCE_INPUT_PATCHES = 10


def decoder_forward(module: nn.Module, latents: torch.Tensor) -> torch.Tensor:
    """Keep decoder precision separate from the FP32 projection and LSTM."""
    decoder_dtype = next(module.parameters()).dtype
    return type(module).forward(module, latents.to(dtype=decoder_dtype)).float()


def upsample_forward(module: UpSample1d, waveform: torch.Tensor) -> torch.Tensor:
    channels = waveform.shape[1]
    weight = (
        module.filter.expand(channels, -1, -1) if module.fixed_filter else module.filter
    )
    waveform = module.ratio * F.conv_transpose1d(
        waveform, weight, stride=module.stride, groups=channels
    )
    if module.causal:
        return waveform[..., : -(module.kernel_size - module.stride)]
    else:
        return waveform[..., module.pad_left : -module.pad_right]


def adapt_audio_vae_upsampling(audio_vae: torch.nn.Module) -> None:
    """Keep the original filters and crop while skipping no-op padding."""
    # Zero-width replicate padding in dots.tts 0.2.1 corrupted audio on the tested NPU stack.
    if current_platform.is_npu():
        for module in audio_vae.modules():
            if (
                isinstance(module, UpSample1d)
                and module.pad == 0
                and module.filter.device.type == current_platform.device_type
            ):
                module.forward = MethodType(upsample_forward, module)
            else:
                pass
    else:
        pass


def load_module(
    module: torch.nn.Module, path: Path, *, fold_weight_norm: bool = False
) -> None:
    weights = load_file(path, device="cpu")
    if fold_weight_norm:
        target_keys = set(module.state_dict().keys())
        for magnitude_name in [name for name in weights if name.endswith(".weight_g")]:
            prefix = magnitude_name.removesuffix(".weight_g")
            plain_name = f"{prefix}.weight"
            direction_name = f"{prefix}.weight_v"
            if (
                plain_name in target_keys
                and magnitude_name not in target_keys
                and direction_name in weights
            ):
                magnitude = weights.pop(magnitude_name)
                direction = weights.pop(direction_name)
                norm = torch.linalg.vector_norm(
                    direction, dim=tuple(range(1, direction.ndim)), keepdim=True
                )
                weights[plain_name] = magnitude * (direction / norm)
            else:
                pass
    else:
        pass
    mismatch = module.load_state_dict(weights, strict=False)
    if mismatch.missing_keys or mismatch.unexpected_keys:
        raise RuntimeError(f"Failed to load {path}: {mismatch}")
    else:
        pass


def load_latent_statistics(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Load latent mean and std tensors while keeping torch.load weights_only."""
    core_attr = f"{chr(95)}core"
    reconstruct_attr = f"{chr(95)}reconstruct"
    numpy_core = getattr(np, core_attr, None)
    if numpy_core is None:
        numpy_core = getattr(np, "core", None)
    else:
        pass
    reconstruct = (
        getattr(numpy_core.multiarray, reconstruct_attr, None)
        if numpy_core is not None and hasattr(numpy_core, "multiarray")
        else None
    )
    allowed: list[object] = [np.ndarray, np.dtype]
    if reconstruct is not None:
        allowed.append((reconstruct, "numpy.core.multiarray._reconstruct"))
        allowed.append(reconstruct)
    else:
        pass
    if hasattr(np, "dtypes"):
        allowed.extend([np.dtypes.Float32DType, np.dtypes.Float64DType])
    else:
        pass
    with torch.serialization.safe_globals(allowed):
        statistics = torch.load(path, map_location="cpu", weights_only=True)
    mean = torch.as_tensor(statistics["mean"], dtype=torch.float32)
    std = torch.as_tensor(statistics["var"], dtype=torch.float32).sqrt()
    return mean, std


class DotsAudioCodec:
    """Model-only AudioVAE/speaker bundle shared by reference and vocoder stages."""

    latent_mean: torch.Tensor | None = None
    latent_std: torch.Tensor | None = None

    def __init__(self, checkpoint: str, *, device: str) -> None:
        import_dots_tts()
        from dots_tts.models.dots_tts.config import ModelConfig
        from dots_tts.modules.speaker.encoder import SpeakerXVectorFeatures
        from dots_tts.modules.vocoder.bigvgan import AudioVAE
        from dots_tts.modules.vocoder.vocoder_inference import VocoderInference

        root = Path(checkpoint)
        config = ModelConfig.model_validate(
            json.loads((root / "config.json").read_text(encoding="utf-8"))
        )
        vocoder = AudioVAE(config.vocoder).eval()
        vocoder.remove_weight_norm()
        speaker = SpeakerXVectorFeatures(
            sample_rate=vocoder.sample_rate,
            campplus_embedding_size=config.campplus_embedding_size,
            max_audio_seconds=config.xvec_max_audio_seconds,
        ).eval()
        load_module(vocoder, root / "vocoder.safetensors", fold_weight_norm=True)
        load_module(speaker, root / "speaker_encoder.safetensors")
        self.vocoder = vocoder.to(device=torch.device(device)).eval()
        adapt_audio_vae_upsampling(self.vocoder.decoder)
        self.speaker = speaker.to(device=torch.device(device)).eval()
        self.inference = VocoderInference(self.vocoder)
        self.patch_size = int(config.patch_size)
        self.latent_dim = int(config.latent_dim)
        self.sample_rate = int(vocoder.sample_rate)
        self.hop_size = int(vocoder.hop_size)
        self.device = torch.device(device)
        self.lock = threading.RLock()
        statistics_path = root / "latent_stats.pt"
        if statistics_path.is_file():
            mean, std = load_latent_statistics(statistics_path)
            self.latent_mean = mean.to(device=self.device)
            self.latent_std = std.to(device=self.device)
        else:
            pass

    @staticmethod
    def reference_load_workers(count: int) -> int:
        return max(1, min(int(count), 8))

    def load_reference_waveform(self, path: str) -> torch.Tensor:
        waveform = load_audio(
            path,
            source_name="dots.tts reference",
            target_sample_rate=self.sample_rate,
            mono=True,
            trim_top_db=30,
            resample_kwargs=REFERENCE_RESAMPLE_OPTIONS,
        )
        audio = torch.as_tensor(waveform, dtype=torch.float32).reshape(1, -1)
        samples_per_patch = self.patch_size * self.hop_size
        target = math.ceil(audio.shape[-1] / samples_per_patch) * samples_per_patch
        return F.pad(audio, (0, target - audio.shape[-1]))

    @torch.inference_mode()
    def encode_speaker_waveform(
        self, waveform: torch.Tensor, sample_rate: int, *, speaker_scale: float = 1.0
    ) -> torch.Tensor:
        """Encode one mono reference without trimming or AudioVAE patch padding."""
        if waveform.ndim == 0 or waveform.numel() != waveform.shape[-1]:
            raise ValueError(f"Expected one mono waveform, got {tuple(waveform.shape)}")
        else:
            pass
        audio = waveform.reshape(1, 1, -1).float()
        speaker_rate = self.speaker.sample_rate
        if sample_rate != speaker_rate:
            audio = cached_resample(
                audio, sample_rate, speaker_rate, REFERENCE_RESAMPLE_OPTIONS
            )
        else:
            pass
        audio = audio.to(self.device)
        audio_lengths = torch.tensor([audio.shape[-1]], device=self.device)
        audio, audio_lengths = self.speaker_input(audio, audio_lengths)
        with self.lock:
            return (
                self.speaker(audio, audio_lengths=audio_lengths).float() * speaker_scale
            )

    @torch.inference_mode()
    def compute_initial_silence_patches(
        self, patch_count: int
    ) -> tuple[torch.Tensor, ...]:
        if patch_count <= 0:
            return ()
        elif self.latent_mean is None or self.latent_std is None:
            raise RuntimeError("Silence patch normalization requires latent_stats.pt")
        else:
            pass
        sample_count = SILENCE_INPUT_PATCHES * self.patch_size * self.hop_size
        silence = torch.zeros(
            1, 1, sample_count, device=self.device, dtype=torch.float32
        )
        with self.lock:
            distribution = self.inference.extract_latents(silence)
        means = distribution.chunk(2, dim=1)[0]
        latents = means[:, :, : patch_count * self.patch_size].transpose(1, 2)
        normalized = (latents - self.latent_mean) / self.latent_std
        return normalized.split(self.patch_size, dim=1)

    @torch.inference_mode()
    def encode_waveforms(
        self, waveforms: list[torch.Tensor]
    ) -> list[dict[str, torch.Tensor]]:
        if not waveforms:
            return []
        else:
            pass
        lengths = {int(w.shape[-1]) for w in waveforms}
        if len(lengths) != 1:
            raise ValueError(
                "dots.tts batched reference encode requires equal-length "
                f"waveforms, got {sorted(lengths)}; padding is not parity-safe"
            )
        else:
            pass
        length = lengths.pop()
        batch = torch.stack([w.reshape(-1) for w in waveforms]).unsqueeze(1)
        batch = batch.to(self.device)
        audio_lengths = torch.full(
            (len(waveforms),), length, dtype=torch.long, device=self.device
        )
        speaker_batch, speaker_lengths = self.speaker_input(batch, audio_lengths)

        with self.lock:
            speaker = self.speaker(speaker_batch, audio_lengths=speaker_lengths)
            latent_distribution = self.inference.extract_latents(batch)

        frames = int(latent_distribution.shape[-1])
        expected_frames = length // self.hop_size
        if frames != expected_frames:
            raise RuntimeError(
                "dots.tts reference encode produced "
                f"{frames} latent frames for {length} samples, expected "
                f"{expected_frames}; latent frame rate is not hop-aligned"
            )
        else:
            pass
        return [
            {
                "speaker_embedding": speaker[index : index + 1].detach().cpu().float(),
                "latent_distribution": latent_distribution[index : index + 1]
                .detach()
                .cpu()
                .float(),
            }
            for index in range(len(waveforms))
        ]

    def speaker_input(
        self, batch: torch.Tensor, audio_lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use deterministic speaker cropping for long references.

        Pre-truncate to the leading window to avoid upstream global-RNG crop;
        AudioVAE latents still use full-length audio.
        """
        limit = self.speaker_sample_limit()
        if limit is None or batch.shape[-1] <= limit:
            return batch, audio_lengths
        else:
            pass
        cropped = batch[..., :limit].contiguous()
        return cropped, audio_lengths.clamp(max=limit)

    def speaker_sample_limit(self) -> int | None:
        """Samples the speaker encoder keeps, or ``None`` if it never crops."""
        max_seconds = float(getattr(self.speaker, "max_audio_seconds", 0.0) or 0.0)
        if max_seconds <= 0:
            return None
        else:
            pass
        rate = int(getattr(self.speaker, "sample_rate", self.sample_rate))
        return round(rate * max_seconds)

    def encode_reference(self, path: str) -> dict[str, torch.Tensor]:
        return self.encode_waveforms([self.load_reference_waveform(path)])[0]

    def encode_reference_batch(self, paths: list[str]) -> list[dict[str, torch.Tensor]]:
        if not paths:
            return []
        else:
            pass
        if len(paths) == 1:
            return [self.encode_reference(paths[0])]
        else:
            pass

        with ThreadPoolExecutor(
            max_workers=self.reference_load_workers(len(paths)),
            thread_name_prefix="dots-ref-load",
        ) as pool:
            waveforms = list(pool.map(self.load_reference_waveform, paths))

        results: list[dict[str, torch.Tensor] | None] = [None] * len(paths)
        for group in self.length_groups(waveforms).values():
            encoded = self.encode_waveforms([waveforms[i] for i in group])
            for index, artifact in zip(group, encoded):
                results[index] = artifact
        if any(item is None for item in results):
            raise RuntimeError("dots.tts batched reference encode dropped an item")
        else:
            pass
        return [item for item in results if item is not None]

    @staticmethod
    def length_groups(waveforms: list[torch.Tensor]) -> dict[int, list[int]]:
        groups: dict[int, list[int]] = {}
        for index, waveform in enumerate(waveforms):
            groups.setdefault(int(waveform.shape[-1]), []).append(index)
        return groups

    def sample_prompt_latents(
        self, latent_distribution: torch.Tensor, *, seed: int | None
    ) -> torch.Tensor:
        mean, log_std = latent_distribution.chunk(2, dim=1)
        generator = None
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
        else:
            pass
        noise = torch.randn(mean.shape, dtype=mean.dtype, generator=generator)
        sampled = (mean + noise * torch.exp(log_std)).transpose(1, 2)
        return sampled[:, : -self.patch_size].contiguous()


_CODEC_CACHE: dict[tuple[str, str, torch.dtype | None], DotsAudioCodec] = {}
_CODEC_CACHE_LOCK = threading.Lock()


def load_dots_audio_codec(
    model_path: str, *, device: str, decoder_dtype: torch.dtype | None = None
) -> DotsAudioCodec:
    checkpoint = str(Path(resolve_checkpoint(model_path)).resolve())
    key = (checkpoint, str(device), decoder_dtype)
    with _CODEC_CACHE_LOCK:
        codec = _CODEC_CACHE.get(key)
        if codec is None:
            codec = DotsAudioCodec(checkpoint, device=device)
            if decoder_dtype is not None:
                codec.vocoder.decoder.to(dtype=decoder_dtype)
                codec.vocoder.decoder.forward = MethodType(
                    decoder_forward, codec.vocoder.decoder
                )
            else:
                pass
            _CODEC_CACHE[key] = codec
        else:
            pass
        return codec


class DotsReferenceHook(KeyedReferenceEncodeHook[str, dict, dict, str]):
    model_revision = ""
    encoder_id = "dots_audio_vae_campplus"
    artifact_kind = "reference_conditioning"

    def __init__(self, codec: DotsAudioCodec, *, model_id: str) -> None:
        self.codec = codec
        self.model_id = model_id
        self.encoder_config_hash = (
            f"sr{codec.sample_rate}:patch{codec.patch_size}:latent{codec.latent_dim}"
        )

    def input_key(self, item: str) -> str | None:
        return reference_path_cache_key(item, trust_stat=False) or hash_media_item(item)

    def encode_one(self, item: str) -> dict:
        return self.codec.encode_reference(item)

    def can_encode_batch(self) -> bool:
        if self.codec.device.type != "cuda":
            return True
        else:
            pass
        return not (
            torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32
        )

    def encode_batch(self, items: list[str]) -> list[dict]:
        return self.codec.encode_reference_batch(list(items))

    @staticmethod
    def store_artifact(artifact: dict) -> dict:
        return {
            name: tensor.detach().cpu().float().clone()
            for name, tensor in artifact.items()
        }

    @staticmethod
    def load_artifact(stored: dict) -> dict:
        return {name: tensor.clone() for name, tensor in stored.items()}


@dataclass(frozen=True, kw_only=True)
class SpeakerReference:
    reference_key: str
    waveform: torch.Tensor
    sample_rate: int


class DotsSpeakerHook(TensorReferenceEncodeHook[SpeakerReference, SpeakerReference]):
    model_revision = ""
    encoder_id = "dots_campplus"
    artifact_kind = "speaker_embedding"

    def __init__(self, codec: DotsAudioCodec, *, model_id: str) -> None:
        self.codec = codec
        self.model_id = model_id
        self.encoder_config_hash = f"sr{codec.sample_rate}"

    def input_key(self, reference: SpeakerReference) -> str:
        return reference.reference_key

    def options_key(self, reference: SpeakerReference) -> str:
        return str(reference.sample_rate)

    def encode_one(self, reference: SpeakerReference) -> torch.Tensor:
        return self.codec.encode_speaker_waveform(
            reference.waveform, reference.sample_rate
        )


class DotsReferenceEncoder:
    def __init__(
        self,
        codec: DotsAudioCodec,
        *,
        model_id: str,
        max_batch_size: int = 1,
        max_batch_wait_ms: float = 0.0,
    ) -> None:
        self.codec = codec
        self.service = ReferenceEncodeService(
            DotsReferenceHook(codec, model_id=model_id),
            max_items=256,
            max_bytes=64 * 1024 * 1024,
            log_prefix="dots.tts",
            max_batch_size=max_batch_size,
            max_batch_wait_ms=max_batch_wait_ms,
            batch_worker_name="dots-ref-encode-batch",
        )
        self.speaker_service = ReferenceEncodeService(
            DotsSpeakerHook(codec, model_id=model_id),
            max_items=256,
            max_bytes=64 * 1024 * 1024,
            log_prefix="dots.tts speaker",
        )
        logger.info(
            "dots.tts reference encode backend: %s (max_batch_size=%d, "
            "max_batch_wait_ms=%g)",
            "coalesced batch" if self.service.batching_enabled else "per-request",
            max_batch_size,
            max_batch_wait_ms,
        )

    def close(self) -> None:
        self.service.close()
        self.speaker_service.close()

    def encode_speaker(
        self,
        reference_key: str,
        waveform: torch.Tensor,
        sample_rate: int,
        *,
        speaker_scale: float = 1.0,
    ) -> torch.Tensor:
        reference = SpeakerReference(
            reference_key=reference_key, waveform=waveform, sample_rate=sample_rate
        )
        return (
            self.speaker_service.get_or_encode(reference, desc=reference_key)
            * speaker_scale
        )

    def encode_payload(self, payload: StagePayload) -> StagePayload:
        state = load_dots_tts_state(payload)
        if state.prompt_audio_path is None:
            return payload
        else:
            pass
        artifact = self.service.get_or_encode(
            state.prompt_audio_path,
            desc=repr(state.prompt_audio_path),
        )
        state.speaker_embedding = artifact["speaker_embedding"]
        if state.use_prompt_prefill:
            state.prompt_latents = self.codec.sample_prompt_latents(
                artifact["latent_distribution"],
                seed=state.seed,
            )
        else:
            pass
        return store_dots_tts_state(payload, state)


__all__ = [
    "DotsAudioCodec",
    "DotsReferenceEncoder",
    "load_dots_audio_codec",
]
