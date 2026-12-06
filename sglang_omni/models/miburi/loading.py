# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn

from sglang_omni.models.miburi.architecture import GestureLMSpec, MotionCodecSpec
from sglang_omni.models.miburi.components.gesture_model import GestureModel
from sglang_omni.models.miburi.components.motion_codec import MotionCodec
from sglang_omni.models.miburi.formats import MOTION_FPS
from sglang_omni.models.miburi.motion import BodyPartMasks

IDLE_DIR = "tokens_idle_slices"
CHECKPOINT_PREFIX = "module."
CODEC_CONFIG_KEYS = ("upperbodycodec_ckpt", "lowerbodycodec_ckpt", "facecodec_ckpt")
CODEC_FEATURE_KEYS = ("upperlower_nfeats", "lowertrans_nfeats", "face_nfeats")
# Note (Junnan Li): The released face codec has half the transformer layers and heads its experiment config names.
CODEC_DEPTH_DIVISORS = (1, 1, 2)
# Note (Junnan Li): The voice-activity head and codebook copies only train, and the depth stack's one-key memory attention leaves its query side and keys inert.
UNUSED_LM_KEYS = re.compile(
    r"vad_predictor\..*"
    r"|gesture_codec_layers\..*"
    r"|depth_transformer\.layers\.\d+\.norm3\..*"
    r"|depth_transformer\.layers\.\d+\.cross_attns\.\d+\.(in_projs|key_projs)\..*"
)
UNUSED_CODEC_KEYS = re.compile(
    r"seanet_encoder\..*|transformer_encoder\..*|quantizer\.input_proj\..*"
)
LM_KEY_RENAMES = (
    ("text_procemb.", "text_embedding."),
    ("audio_procemb.", "audio_embeddings."),
    ("temp_condproj.", "temporal_condition_projs."),
    ("dep_condproj.", "depth_condition_projs."),
    ("spk_tempemb.", "temporal_speaker_embedding."),
    ("spk_depemb.", "depth_speaker_embeddings."),
    ("temporal_gemb.", "temporal_code_embeddings."),
    ("depformer_gemb.", "depth_code_embeddings."),
    ("temporal_gproj.", "temporal_code_projs."),
    ("depformer_gproj.", "depth_code_projs."),
    ("depformer_in.", "depth_hidden_projs."),
    ("out_norm.", "temporal_out_norm."),
    ("depformer_classifier.", "depth_classifiers."),
    (".in_projs.", ".query_projs."),
    (".val_projs.", ".value_projs."),
    (".norm3.", ".cross_attn_norms."),
    (".memory_projs.0.", ".memory_fusion."),
    (".ca_gating.", ".cross_attn_feed_forward."),
    (".gating.", ".feed_forward."),
)
CODEC_KEY_RENAMES = (
    ("._codebook.", ".codebook."),
    ("transformer_decoder.transformer.", "transformer."),
    (".self_attn.in_projs.0.", ".self_attn.in_proj."),
    (".self_attn.out_projs.0.", ".self_attn.out_proj."),
    ("seanet_decoder.model.", "decoder."),
    (".conv.conv", ".conv"),
    (".convtr.convtr", ".convtr"),
)


@dataclass(frozen=True, kw_only=True)
class GestureSampling:
    cfg_coef: float
    temporal_temperature: float
    temporal_top_p: float
    depth_temperature: float
    depth_top_p: float


@dataclass(kw_only=True)
class GestureRuntime:
    model: GestureModel
    codecs: tuple[MotionCodec, MotionCodec, MotionCodec]
    sampling: GestureSampling
    speaker_id: int
    idle_upper_codes: torch.Tensor
    idle_face_codes: torch.Tensor
    masks: BodyPartMasks
    motion_fps: float
    device: torch.device


def fetch(checkpoint: str, patterns: list[str]) -> Path:
    path = Path(checkpoint)
    if path.is_dir():
        return path
    else:
        return Path(snapshot_download(checkpoint, allow_patterns=patterns))


def read_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        return {
            key.removeprefix(CHECKPOINT_PREFIX): weights.get_tensor(key)
            for key in weights.keys()
        }


def rename_key(key: str, renames: tuple[tuple[str, str], ...]) -> str:
    for old, new in renames:
        key = key.replace(old, new)
    return key


def gesture_lm_state(
    checkpoint: dict[str, torch.Tensor], spec: GestureLMSpec
) -> dict[str, torch.Tensor]:
    state = {
        rename_key(key, LM_KEY_RENAMES): tensor
        for key, tensor in checkpoint.items()
        if UNUSED_LM_KEYS.fullmatch(key) is None
    }
    for codebook in range(spec.depth_steps):
        # Note (Junnan Li): GestureModel ties these tables to the depth path's, so the checkpoint's own temporal tables are never read.
        state[f"temporal_code_embeddings.{codebook}.weight"] = checkpoint[
            f"depformer_gemb.{codebook}.weight"
        ]
    return state


def motion_codec_state(checkpoint: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state = {}
    for key, tensor in checkpoint.items():
        if UNUSED_CODEC_KEYS.fullmatch(key) is not None or key.endswith(".weight_g"):
            pass
        elif key.endswith(".weight_v"):
            stem = key.removesuffix(".weight_v")
            # Note (Junnan Li): Only weight norm's own kernel reproduces the weight bit for bit; dim 0 is the transposed convolution's input channels.
            state[f"{rename_key(stem, CODEC_KEY_RENAMES)}.weight"] = (
                torch._weight_norm(  # noqa: leading-underscore  # torch's weight-norm kernel
                    tensor, checkpoint[f"{stem}.weight_g"], 0
                )
            )
        else:
            state[rename_key(key, CODEC_KEY_RENAMES)] = tensor
    return state


def load_motion_codecs(
    root: Path,
    config: dict[str, object],
    codec_paths: list[str],
    spec: GestureLMSpec,
    device: torch.device,
) -> tuple[MotionCodec, MotionCodec, MotionCodec]:
    codecs = []
    for path, features_key, codebooks, divisor in zip(
        codec_paths,
        CODEC_FEATURE_KEYS,
        spec.codebooks_per_part,
        CODEC_DEPTH_DIVISORS,
        strict=True,
    ):
        codec = MotionCodec(
            MotionCodecSpec(
                features=config[features_key],
                codebooks=codebooks,
                num_layers=config["transformer_layers"] // divisor,
                num_heads=config["transformer_heads"] // divisor,
                residual_blocks=config["convblock_layers"],
                upsample_ratio=config["frame_chunk_size"],
            )
        )
        codec.load_state_dict(motion_codec_state(read_checkpoint(root / path)))
        codecs.append(codec.to(device))
    return tuple(codecs)


def store_linear_weights_transposed(network: nn.Module) -> None:
    for layer in network.modules():
        if (
            isinstance(layer, nn.Linear)
            and layer.bias is None
            and layer.in_features >= layer.out_features
        ):
            # note (ratish): nn.Linear multiplies by its weight's transpose. Stored so that the transpose is contiguous, the product takes 9 microseconds at any row count on an H100; stored as loaded, cuBLAS took 31 from seven rows on, in hundreds of products a step. Widening and biased layers showed no such jump.
            layer.weight.data = layer.weight.data.t().contiguous().t()
        else:
            pass


def load_gesture_runtime(
    *,
    checkpoint: str,
    experiment: str,
    speaker_id: int,
    cfg_coef: float,
    temporal_temperature: float,
    temporal_top_p: float,
    depth_temperature: float,
    depth_top_p: float,
    device: torch.device,
) -> GestureRuntime:
    experiment_dir = f"experiments/{experiment}"
    root = fetch(checkpoint, [f"{experiment_dir}/*"])
    config = yaml.safe_load((root / experiment_dir / "config.yaml").read_text())
    # note (ratish): The port and the page that draws it carry one frame rate, so an experiment trained at another would be stamped at its own and drawn at theirs.
    motion_fps = float(config["motion_fps"])
    if motion_fps != MOTION_FPS:
        raise ValueError(
            f"experiment {experiment} makes motion at {config['motion_fps']} fps, and the smplx_motion port carries {MOTION_FPS} fps"
        )
    else:
        pass
    speakers = json.loads(
        (root / experiment_dir / "speaker_id_to_index.json").read_text()
    )
    if speaker_id not in speakers.values():
        raise ValueError(
            f"speaker_id {speaker_id} is not a speaker of {experiment}: {speakers}"
        )
    else:
        pass
    codec_paths = [config[name] for name in CODEC_CONFIG_KEYS]
    root = fetch(
        checkpoint,
        [f"{experiment_dir}/*"] + [f"{Path(path).parent}/*" for path in codec_paths],
    )
    spec = GestureLMSpec(
        temporal_layers=config["gestureformer_layers"],
        temporal_heads=config["gestureformer_heads"],
        depth_layers=config["gestureformer_depformer_layers"],
        depth_heads=config["gestureformer_depformer_heads"],
    )
    model = GestureModel(spec)
    model.load_state_dict(
        gesture_lm_state(
            read_checkpoint(root / experiment_dir / Path(config["test_ckpt"]).name),
            spec,
        )
    )

    def idle_codes(name: str) -> torch.Tensor:
        with np.load(
            root / experiment_dir / IDLE_DIR / name, allow_pickle=False
        ) as slices:
            return torch.from_numpy(slices["0"]).to(device=device, dtype=torch.long)

    model = model.to(device)
    # note (ratish): Only the gesture model. With it the sampled codes, and so the motion's bytes, came out the same at one to eight Sessions. The codecs run one row a Session; stored this way their features changed in the last bits at one, seven and eight Sessions, to save half a millisecond a step from seven.
    store_linear_weights_transposed(model)

    return GestureRuntime(
        model=model,
        codecs=load_motion_codecs(root, config, codec_paths, spec, device),
        sampling=GestureSampling(
            cfg_coef=cfg_coef,
            temporal_temperature=temporal_temperature,
            temporal_top_p=temporal_top_p,
            depth_temperature=depth_temperature,
            depth_top_p=depth_top_p,
        ),
        speaker_id=speaker_id,
        idle_upper_codes=idle_codes("idle_upper_tokens_slices.npz"),
        idle_face_codes=idle_codes("idle_face_tokens_slices.npz"),
        masks=BodyPartMasks.smplx(),
        motion_fps=motion_fps,
        device=device,
    )


__all__ = [
    "GestureRuntime",
    "GestureSampling",
    "load_gesture_runtime",
]
