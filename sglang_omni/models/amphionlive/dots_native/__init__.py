# SPDX-License-Identifier: Apache-2.0
"""Self-contained native dots TTS modules for AmphionLive."""

from sglang_omni.models.amphionlive.dots_native.config import (
    DotsBundlePaths,
    DotsDiTConfig,
    DotsLlmConfig,
    DotsModelConfig,
    DotsPatchEncoderConfig,
    DotsVocoderConfig,
    load_dots_model_config,
    load_latent_stats,
    resolve_dots_bundle_paths,
)
from sglang_omni.models.amphionlive.dots_native.dit import (
    BatchedDiT,
    BatchedPatchEncoder,
    DiTDecodeRequest,
    DiTModel,
    PatchEncodeRequest,
    PatchEncoderModel,
    load_dots_core_weights,
)
from sglang_omni.models.amphionlive.dots_native.llm import (
    BatchedDotsLlm,
    DotsCoreProjections,
    DotsQwen2Model,
)
from sglang_omni.models.amphionlive.dots_native.speaker import (
    CamPlusSpeakerEncoder,
    LeadSilenceTrimmer,
    VoiceConditioningCache,
    load_speaker_encoder,
    spoken_number_words,
    stable_text_length,
)
from sglang_omni.models.amphionlive.dots_native.vocoder import (
    AudioVaeModel,
    BatchVocoder,
    StreamingDecoder,
    StreamingVocoder,
    compute_initial_silence_patches,
    load_audio_vae,
)

__all__ = [
    "AudioVaeModel",
    "BatchedDiT",
    "BatchedDotsLlm",
    "BatchedPatchEncoder",
    "BatchVocoder",
    "CamPlusSpeakerEncoder",
    "DiTDecodeRequest",
    "DiTModel",
    "DotsBundlePaths",
    "DotsCoreProjections",
    "DotsDiTConfig",
    "DotsLlmConfig",
    "DotsModelConfig",
    "DotsPatchEncoderConfig",
    "DotsQwen2Model",
    "DotsVocoderConfig",
    "LeadSilenceTrimmer",
    "PatchEncodeRequest",
    "PatchEncoderModel",
    "StreamingDecoder",
    "StreamingVocoder",
    "VoiceConditioningCache",
    "compute_initial_silence_patches",
    "load_audio_vae",
    "load_dots_core_weights",
    "load_dots_model_config",
    "load_latent_stats",
    "load_speaker_encoder",
    "resolve_dots_bundle_paths",
    "spoken_number_words",
    "stable_text_length",
]
