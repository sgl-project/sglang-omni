# SPDX-License-Identifier: Apache-2.0
"""Reference audio encoding stage for VoxCPM2."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch

from sglang_omni.models.voxcpm_common.audio_vae import AudioVAE
from sglang_omni.models.voxcpm_common.engine_io import (
    REFERENCE_LATENT_CACHE_CAPACITY,
    PaddingMode,
    decode_reference_samples,
    encode_padded_waveform,
    pad_reference_samples,
    resolve_reference_source,
)
from sglang_omni.models.voxcpm_common.payload_types import VoxCPMState
from sglang_omni.preprocessing.cache_key import hash_bytes
from sglang_omni.proto.request import StagePayload
from sglang_omni.scheduling.pipeline_state import load_state, store_state
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.utils.cuda_staging import new_device_event
from sglang_omni.utils.device import device_guard, has_device_streams


@dataclass(kw_only=True)
class VoxCPMReference:
    source: str | bytes
    content_key: str | None
    padding_mode: PaddingMode


class VoxCPMReferenceEncodeHook(
    TensorReferenceEncodeHook[VoxCPMReference, VoxCPMReference]
):
    model_id = "voxcpm2"
    encoder_id = "audio_vae"
    artifact_kind = "reference_latents"
    storage_dtype = torch.float32
    output_dtype = torch.float32

    def __init__(
        self,
        *,
        vae: AudioVAE,
        device: torch.device,
        patch_size: int,
        feat_dim: int,
        model_revision: str,
    ) -> None:
        self.vae = vae
        self.device = device
        self.patch_size = patch_size
        self.feat_dim = feat_dim
        self.model_revision = model_revision
        self.encoder_config_hash = f"{patch_size}:{feat_dim}"
        self.device_module = torch.get_device_module(device)
        with device_guard(device):
            self.encode_stream = self.device_module.Stream()
            self.encode_stream.wait_stream(self.device_module.current_stream())
        self.encode_done_event = new_device_event(
            device, blocking=has_device_streams(device)
        )
        self.encode_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="voxcpm2-reference-encode"
        )

    def input_key(self, reference: VoxCPMReference) -> str | None:
        return reference.content_key

    def options_key(self, reference: VoxCPMReference) -> str:
        return reference.padding_mode

    def encode_one(self, reference: VoxCPMReference) -> torch.Tensor:
        """Decode on the calling thread, encode on the single thread that uses the device."""
        samples = decode_reference_samples(
            reference.source,
            target_sample_rate=self.vae.sample_rate,
            variant="voxcpm2",
        )
        padded_samples = pad_reference_samples(
            samples,
            alignment_samples=self.patch_size * self.vae.encoder_chunk_size,
            padding_mode=reference.padding_mode,
        )
        encoding = self.encode_executor.submit(self.encode_waveform, padded_samples)
        return encoding.result()

    def encode_waveform(self, padded_samples: np.ndarray) -> torch.Tensor:
        """Encode padded samples on one thread and stream, so that the engine's kernels do not wait."""
        with device_guard(self.device), self.device_module.stream(self.encode_stream):
            waveform = torch.as_tensor(
                padded_samples, dtype=torch.float32, device=self.device
            )
            flat_latents = encode_padded_waveform(
                waveform.reshape(1, -1), vae=self.vae, feat_dim=self.feat_dim
            )
            latents = flat_latents.reshape(-1, self.patch_size, self.feat_dim)
            if has_device_streams(self.device):
                self.encode_done_event.record()
                self.encode_done_event.synchronize()
            else:
                pass
            return latents.cpu()


class VoxCPMReferenceEncoder:
    def __init__(self, encode_hook: VoxCPMReferenceEncodeHook) -> None:
        self.service: ReferenceEncodeService[
            VoxCPMReference, torch.Tensor, torch.Tensor, VoxCPMReference
        ] = ReferenceEncodeService(
            encode_hook,
            max_items=REFERENCE_LATENT_CACHE_CAPACITY,
            log_prefix="VoxCPM2 reference cache",
        )

    def encode_payload(self, payload: StagePayload) -> StagePayload:
        """Replace the request's reference audio with its latents."""
        state = load_state(payload, VoxCPMState)
        assert state.reference_audio is not None
        source = resolve_reference_source(state.reference_audio)
        content_key = hash_bytes(source) if isinstance(source, bytes) else None

        def encode(padding_mode: PaddingMode) -> torch.Tensor:
            reference = VoxCPMReference(
                source=source, content_key=content_key, padding_mode=padding_mode
            )
            return self.service.get_or_encode(
                reference, desc=f"VoxCPM2 reference ({padding_mode})"
            )

        if state.reference_mode == "isolated":
            state.reference_latents = encode("right")
        elif state.reference_mode == "ref_continuation":
            state.isolated_latents = encode("right")
            state.reference_latents = encode("left")
        else:
            state.reference_latents = encode("left")
        state.reference_audio = None
        return store_state(payload, state)


__all__ = ["VoxCPMReferenceEncodeHook", "VoxCPMReferenceEncoder"]
