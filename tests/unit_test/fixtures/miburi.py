# SPDX-License-Identifier: Apache-2.0
"""Tiny MIBURI gesture runtime on any device, release-layout checkpoints, and session driving."""

from __future__ import annotations

import threading

import numpy as np
import torch

from sglang_omni.models.miburi.architecture import GestureLMSpec, MotionCodecSpec
from sglang_omni.models.miburi.components.gesture_model import GestureModel
from sglang_omni.models.miburi.components.motion_codec import MotionCodec
from sglang_omni.models.miburi.formats import (
    EXPRESSION_FEATURES,
    FEATURES_PER_FRAME,
    POSE_FEATURES,
)
from sglang_omni.models.miburi.loading import GestureRuntime, GestureSampling
from sglang_omni.models.miburi.motion import BodyPartMasks
from sglang_omni.models.miburi.stages import GestureHooks
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionContext

CODEBOOK_SIZE = 16
TEXT_VOCAB = 32
AUDIO_VOCAB = 16
TINY_LM = GestureLMSpec(
    codebooks_per_part=(2, 2, 1),
    codebook_size=CODEBOOK_SIZE,
    dim=32,
    codebook_dim=8,
    condition_dim=16,
    text_vocab=TEXT_VOCAB,
    audio_vocab=AUDIO_VOCAB,
    ffn_dim=84,
    temporal_layers=1,
    depth_layers=1,
    num_speakers=4,
)
CODEC_FEATURES = (43 * 6, 9 * 6 + 3 + 4, 6 + 100)
ROOT_TRANSLATION = POSE_FEATURES + EXPRESSION_FEATURES
LOUD = 1.0
SILENT = 0.0

LM_SPEC = GestureLMSpec(
    codebooks_per_part=(2, 2, 1),
    codebook_size=16,
    dim=8,
    codebook_dim=4,
    condition_dim=8,
    text_vocab=8,
    audio_vocab=8,
    ffn_dim=8,
    temporal_layers=1,
    depth_layers=1,
    num_speakers=2,
)
CODEC_SPEC = MotionCodecSpec(
    features=6,
    codebooks=2,
    num_layers=1,
    num_heads=2,
    dim=8,
    codebook_dim=4,
    codebook_size=16,
    ffn_dim=16,
    n_filters=4,
    residual_blocks=1,
)

RELEASE_LM_KEYS = (
    ("text_embedding.", "text_procemb."),
    ("audio_embeddings.", "audio_procemb."),
    ("temporal_condition_projs.", "temp_condproj."),
    ("depth_condition_projs.", "dep_condproj."),
    ("temporal_speaker_embedding.", "spk_tempemb."),
    ("depth_speaker_embeddings.", "spk_depemb."),
    ("temporal_code_embeddings.", "temporal_gemb."),
    ("depth_code_embeddings.", "depformer_gemb."),
    ("temporal_code_projs.", "temporal_gproj."),
    ("depth_code_projs.", "depformer_gproj."),
    ("depth_hidden_projs.", "depformer_in."),
    ("temporal_out_norm.", "out_norm."),
    ("depth_classifiers.", "depformer_classifier."),
    (".query_projs.", ".in_projs."),
    (".value_projs.", ".val_projs."),
    (".cross_attn_norms.", ".norm3."),
    (".memory_fusion.", ".memory_projs.0."),
    (".cross_attn_feed_forward.", ".ca_gating."),
    (".feed_forward.", ".gating."),
)


def tiny_codec(features: int, codebooks: int) -> MotionCodec:
    codec = MotionCodec(
        MotionCodecSpec(
            features=features,
            codebooks=codebooks,
            num_layers=1,
            num_heads=2,
            dim=32,
            codebook_dim=8,
            # Note (Junnan Li): A random LM can sample the pad code on codebook 0, so the codec needs a row for it.
            codebook_size=CODEBOOK_SIZE + 1,
            ffn_dim=64,
            n_filters=8,
            residual_blocks=1,
        )
    )
    for layer in codec.quantizer.vq.layers:
        # Note (Junnan Li): A fresh codebook is all zeros, which would decode every code to the same motion.
        layer.codebook.embedding_sum.normal_()
    return codec


def tiny_gesture(device: torch.device) -> GestureRuntime:
    torch.manual_seed(0)
    return GestureRuntime(
        model=GestureModel(TINY_LM).to(device),
        codecs=tuple(
            tiny_codec(features, codebooks).to(device)
            for features, codebooks in zip(
                CODEC_FEATURES, TINY_LM.codebooks_per_part, strict=True
            )
        ),
        sampling=GestureSampling(
            cfg_coef=1.3,
            temporal_temperature=0.9,
            temporal_top_p=0.8,
            depth_temperature=0.9,
            depth_top_p=0.95,
        ),
        speaker_id=1,
        idle_upper_codes=torch.randint(0, CODEBOOK_SIZE, (1, 2, 30), device=device),
        idle_face_codes=torch.randint(0, CODEBOOK_SIZE, (1, 1, 5), device=device),
        masks=BodyPartMasks.smplx(),
        motion_fps=25.0,
        device=device,
    )


def release_lm_key(key: str) -> str:
    for native, release in RELEASE_LM_KEYS:
        key = key.replace(native, release)
    return key


def release_lm_checkpoint(source: GestureModel) -> dict[str, torch.Tensor]:
    checkpoint = {
        release_lm_key(key): tensor.to(torch.bfloat16)
        for key, tensor in source.state_dict().items()
    }
    unused = [
        "vad_predictor.0.weight",
        "gesture_codec_layers.0._codebook.embedding_sum",
    ]
    unused += [f"depth_transformer.layers.0.norm3.{memory}.weight" for memory in (0, 1)]
    unused += [
        f"depth_transformer.layers.0.cross_attns.{memory}.{name}.{step}.weight"
        for memory in (0, 1)
        for name in ("in_projs", "key_projs")
        for step in range(LM_SPEC.depth_steps)
    ]
    for key in unused:
        checkpoint[key] = torch.randn(3).to(torch.bfloat16)
    for codebook in range(LM_SPEC.depth_steps):
        checkpoint[f"temporal_gemb.{codebook}.weight"] = torch.randn(
            LM_SPEC.codebook_size, LM_SPEC.codebook_dim
        ).to(torch.bfloat16)
    return checkpoint


def release_codec_key(key: str) -> str:
    if key.startswith("transformer."):
        return f"transformer_decoder.{key}".replace(
            ".in_proj.", ".in_projs.0."
        ).replace(".out_proj.", ".out_projs.0.")
    elif key.startswith("decoder."):
        return f"seanet_decoder.model.{key.removeprefix('decoder.')}".replace(
            ".conv.", ".conv.conv."
        ).replace(".convtr.", ".convtr.convtr.")
    else:
        return key.replace(".codebook.", "._codebook.")


def warmed_hooks(gesture: GestureRuntime, max_open_sessions: int) -> GestureHooks:
    hooks = GestureHooks(gesture, max_open_sessions)
    hooks.warm_up_serving_thread()
    return hooks


def agent_frames(seed: int, energies: list[float]) -> list[dict[str, list]]:
    generator = torch.Generator().manual_seed(seed)
    text_ids = torch.randint(0, TEXT_VOCAB, (len(energies),), generator=generator)
    codes = torch.randint(0, AUDIO_VOCAB, (len(energies), 8), generator=generator)
    bounds = [(0, 2)] + [(start, start + 1) for start in range(2, len(energies))]
    return [
        {
            "text_ids": text_ids[start:end].tolist(),
            "audio_codes": codes[start:end].tolist(),
            "audio_energy": energies[start:end],
        }
        for start, end in bounds
    ]


def append(
    hooks: GestureHooks,
    identity: SessionIdentity,
    seq: int,
    frames: dict[str, list],
    emitted: list[TimedChunk],
    *,
    eos: bool = False,
) -> None:
    hooks.append(
        TimedChunk(
            "speech_tokens", 0.0, 80.0 * len(frames["text_ids"]), seq, frames, eos=eos
        ),
        StagePayload(
            request_id=f"{identity.id}-{seq}", request=OmniRequest(inputs=None), data={}
        ),
        SessionContext(
            session_identity=identity, cancelled=threading.Event(), emit=emitted.append
        ),
    )


def run_session(
    hooks: GestureHooks, name: str, seed: int, units: list[dict[str, list]]
) -> list[TimedChunk]:
    identity = SessionIdentity(name)
    hooks.open(identity, OmniRequest(inputs=None, params={"seed": seed}))
    emitted: list[TimedChunk] = []
    for seq, frames in enumerate(units):
        append(hooks, identity, seq, frames, emitted)
    hooks.close(identity)
    return emitted


def rows(chunks: list[TimedChunk]) -> np.ndarray:
    return np.concatenate(
        [
            np.frombuffer(chunk.payload, "<f4").reshape(-1, FEATURES_PER_FRAME)
            for chunk in chunks
        ]
    )
