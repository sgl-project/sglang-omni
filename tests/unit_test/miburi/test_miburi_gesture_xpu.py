# SPDX-License-Identifier: Apache-2.0
"""MIBURI's gesture stage on an accelerator: the frame graph, a session, and weight placement."""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import save_file

from sglang_omni.models.miburi import loading
from sglang_omni.models.miburi.architecture import (
    SPEECH_AUDIO_CODEBOOKS,
    MotionCodecSpec,
)
from sglang_omni.models.miburi.batching import GestureBatch
from sglang_omni.models.miburi.components.gesture_model import GestureModel
from sglang_omni.models.miburi.components.motion_codec import MotionCodec
from sglang_omni.models.miburi.formats import FEATURES_PER_FRAME, MOTION, SMPLX_MOTION
from sglang_omni.models.miburi.loading import GestureRuntime, load_gesture_runtime
from sglang_omni.models.miburi.motion import ROOT_START_POSITION_M
from sglang_omni.platforms import current_platform
from tests.unit_test.fixtures.accelerator import require_device_streams
from tests.unit_test.fixtures.miburi import (
    CODEC_SPEC,
    LM_SPEC,
    LOUD,
    ROOT_TRANSLATION,
    TINY_LM,
    agent_frames,
    release_codec_key,
    release_lm_checkpoint,
    rows,
    run_session,
    tiny_gesture,
    warmed_hooks,
)

FRAMES = 6
EXPERIMENT = "tiny"
SPEAKER_ID = 1
TRANSFORMER_LAYERS = 2
TRANSFORMER_HEADS = 2
CONVBLOCK_LAYERS = 1
FRAME_CHUNK_SIZE = 2
RELEASE_CODEC_PATHS = (
    "codecs/upper.safetensors",
    "codecs/lower.safetensors",
    "codecs/face.safetensors",
)
RELEASE_CODEC_FEATURES = (12, 15, 106)


def release_codec_checkpoint(codec: MotionCodec) -> dict[str, torch.Tensor]:
    checkpoint = {}
    for key, tensor in codec.state_dict().items():
        release = release_codec_key(key)
        if release.startswith("seanet_decoder.") and key.endswith(".weight"):
            stem = release.removesuffix(".weight")
            checkpoint[f"{stem}.weight_v"] = torch.randn_like(tensor)
            checkpoint[f"{stem}.weight_g"] = (
                torch.rand(tensor.shape[0], *[1] * (tensor.dim() - 1)) + 0.5
            )
        else:
            checkpoint[release] = torch.randn_like(tensor)
    return checkpoint


def codec_spec(features: int, codebooks: int, divisor: int) -> MotionCodecSpec:
    return replace(
        CODEC_SPEC,
        features=features,
        codebooks=codebooks,
        num_layers=TRANSFORMER_LAYERS // divisor,
        num_heads=TRANSFORMER_HEADS // divisor,
        residual_blocks=CONVBLOCK_LAYERS,
        upsample_ratio=FRAME_CHUNK_SIZE,
    )


def write_release_checkpoint(root: Path) -> None:
    experiment = root / "experiments" / EXPERIMENT
    (experiment / loading.IDLE_DIR).mkdir(parents=True)
    (root / "codecs").mkdir()
    torch.manual_seed(0)
    save_file(
        {
            key: tensor.contiguous()
            for key, tensor in release_lm_checkpoint(GestureModel(LM_SPEC)).items()
        },
        str(experiment / "last.safetensors"),
    )
    for path, features, codebooks, divisor in zip(
        RELEASE_CODEC_PATHS,
        RELEASE_CODEC_FEATURES,
        LM_SPEC.codebooks_per_part,
        loading.CODEC_DEPTH_DIVISORS,
        strict=True,
    ):
        codec = MotionCodec(codec_spec(features, codebooks, divisor))
        save_file(
            {
                key: tensor.contiguous()
                for key, tensor in release_codec_checkpoint(codec).items()
            },
            str(root / path),
        )
    (experiment / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "motion_fps": 25,
                "test_ckpt": "runs/last.safetensors",
                "upperbodycodec_ckpt": RELEASE_CODEC_PATHS[0],
                "lowerbodycodec_ckpt": RELEASE_CODEC_PATHS[1],
                "facecodec_ckpt": RELEASE_CODEC_PATHS[2],
                "upperlower_nfeats": RELEASE_CODEC_FEATURES[0],
                "lowertrans_nfeats": RELEASE_CODEC_FEATURES[1],
                "face_nfeats": RELEASE_CODEC_FEATURES[2],
                "transformer_layers": TRANSFORMER_LAYERS,
                "transformer_heads": TRANSFORMER_HEADS,
                "convblock_layers": CONVBLOCK_LAYERS,
                "frame_chunk_size": FRAME_CHUNK_SIZE,
                "gestureformer_layers": LM_SPEC.temporal_layers,
                "gestureformer_heads": LM_SPEC.temporal_heads,
                "gestureformer_depformer_layers": LM_SPEC.depth_layers,
                "gestureformer_depformer_heads": LM_SPEC.depth_heads,
            }
        )
    )
    (experiment / "speaker_id_to_index.json").write_text(
        json.dumps({"speaker": SPEAKER_ID})
    )
    for name, codebooks in (
        ("idle_upper_tokens_slices.npz", LM_SPEC.codebooks_per_part[0]),
        ("idle_face_tokens_slices.npz", LM_SPEC.codebooks_per_part[2]),
    ):
        np.savez(
            experiment / loading.IDLE_DIR / name,
            **{"0": np.zeros((1, codebooks, 4), dtype="int64")},
        )


def load_release_runtime(
    root: Path, monkeypatch: pytest.MonkeyPatch, device: torch.device
) -> GestureRuntime:
    monkeypatch.setattr(loading, "GestureLMSpec", functools.partial(replace, LM_SPEC))
    monkeypatch.setattr(
        loading, "MotionCodecSpec", functools.partial(replace, CODEC_SPEC)
    )
    return load_gesture_runtime(
        checkpoint=str(root),
        experiment=EXPERIMENT,
        speaker_id=SPEAKER_ID,
        cfg_coef=1.3,
        temporal_temperature=0.9,
        temporal_top_p=0.8,
        depth_temperature=0.9,
        depth_top_p=0.95,
        device=device,
    )


def session_frames(
    gesture: GestureRuntime, batch: GestureBatch, seed: int
) -> list[tuple[torch.Tensor, ...]]:
    """One seeded session, read back on the host after each frame."""
    device = gesture.device
    generator = torch.Generator(device=device).manual_seed(seed)
    slot = batch.open(generator)
    frames = []
    with torch.no_grad():
        for frame in range(FRAMES):
            condition = torch.full(
                (1, 1 + SPEECH_AUDIO_CODEBOOKS, 1),
                frame % TINY_LM.audio_vocab,
                dtype=torch.long,
                device=device,
            )
            outputs = batch.step(
                [slot],
                condition,
                torch.zeros(1, 1, 1, dtype=torch.bool, device=device),
                gesture.idle_upper_codes[:, :, frame : frame + 1],
                gesture.idle_face_codes[:, :, frame % 5 : frame % 5 + 1],
            )
            torch.get_device_module(device).synchronize(device)
            frames.append(tuple(tensor.to("cpu", torch.float32) for tensor in outputs))
    batch.close(slot)
    return frames


@pytest.mark.accelerator
def test_the_gesture_frame_captures_a_device_graph_and_replays_it_exactly() -> None:
    """The frame is captured through the platform's device graph backend, and a replayed
    frame samples the codes of the eager frame it stands in for."""
    device = require_device_streams()
    graph_backend = current_platform.get_device_graph_backend(device)
    if current_platform.is_xpu():
        assert graph_backend is not None
    elif graph_backend is None:
        pytest.skip(f"{device.type} captures no device graphs")
    gesture = tiny_gesture(device)

    eager = GestureBatch(gesture, 1)
    with patch.object(
        type(current_platform), "get_device_graph_backend", return_value=None
    ):
        with torch.no_grad():
            eager.warm_up()
    assert eager.graphs == {}

    captured = GestureBatch(gesture, 1)
    with torch.no_grad():
        captured.warm_up()
    assert sorted(captured.graphs) == [1]

    for replayed, stepped in zip(
        session_frames(gesture, captured, 17),
        session_frames(gesture, eager, 17),
        strict=True,
    ):
        assert torch.equal(replayed[0], stepped[0])
        for part, reference in zip(replayed[1:], stepped[1:], strict=True):
            torch.testing.assert_close(part, reference, rtol=0, atol=1e-4)


@pytest.mark.accelerator
def test_a_session_on_the_accelerator_emits_one_motion_chunk_per_agent_frame() -> None:
    """The gesture stage serves a session on the accelerator and its chunks carry finite
    SMPL-X rows that start at the root the released demo starts from."""
    device = require_device_streams()
    gesture = tiny_gesture(device)
    hooks = warmed_hooks(gesture, 1)

    emitted = run_session(hooks, "accelerator", 5, agent_frames(5, [LOUD] * 4))

    assert [(chunk.modality, chunk.format) for chunk in emitted] == [
        (MOTION, SMPLX_MOTION)
    ] * 4
    assert [chunk.t_start_ms for chunk in emitted] == [0.0, 80.0, 160.0, 240.0]
    assert [chunk.duration_ms for chunk in emitted] == [80.0] * 4
    motion = rows(emitted)
    # One 80 ms agent frame carries two motion frames at 25 fps.
    assert motion.shape == (2 * len(emitted), FEATURES_PER_FRAME)
    assert np.isfinite(motion).all()
    assert motion.any()
    assert np.allclose(
        motion[0, ROOT_TRANSLATION : ROOT_TRANSLATION + 3], ROOT_START_POSITION_M
    )


@pytest.mark.accelerator
def test_the_loader_puts_every_weight_it_reads_on_the_stage_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the body part masks stay on the host, where the frames are serialized."""
    device = require_device_streams()
    write_release_checkpoint(tmp_path)
    gesture = load_release_runtime(tmp_path, monkeypatch, device)
    placements = {
        tensor.device
        for module in (gesture.model, *gesture.codecs)
        for tensor in (*module.parameters(), *module.buffers())
    }

    assert placements == {device}
    assert gesture.idle_upper_codes.device == device
    assert gesture.idle_face_codes.device == device
    assert gesture.masks.upper.device == torch.device("cpu")
