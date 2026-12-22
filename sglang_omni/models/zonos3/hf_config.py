# SPDX-License-Identifier: Apache-2.0
"""Zonos3 backbone config from params.json; a Qwen3.5 MoE text config so the runtime allocates the gated delta net state pools."""

from __future__ import annotations

import atexit
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from huggingface_hub import snapshot_download, try_to_load_from_cache
from safetensors import safe_open
from sglang.srt.configs.qwen3_5 import Qwen3_5MoeTextConfig

from sglang_omni.models.zonos3.nvfp4 import (
    EXPERT_NAME_FRAGMENT,
    NVFP4_LOADED_BYTE_CHANGES,
)
from sglang_omni.utils.checkpoint import resolve_checkpoint
from sglang_omni.utils.hf import ZONOS3_LAYOUT_MARKERS

MODEL_TYPE = "zonos3"
ARCHITECTURE = "Zonos3ForCausalLM"
SGLANG_ARCHITECTURE = "Zonos3SGLangModel"
LANGUAGE_MODEL_ROOT = "lm"
SERVING_ROOT = "serving"
PARAMS_FILE_NAME = "params.json"
# A language model directory holds its weights under one of these names.
CHECKPOINT_INDEX_NAME = "model.safetensors.index.json"
CHECKPOINT_FILE_NAMES = (
    "model.safetensors",
    CHECKPOINT_INDEX_NAME,
    "model.pth",
)
ResidualType = Literal["full_attnres", "block_attnres"]
RESIDUAL_TYPES: tuple[ResidualType, ...] = ("full_attnres", "block_attnres")
# Every fourth layer is global attention, the rest are gated delta nets.
ATTENTION_PATTERN = "gdn3_global1"
FULL_ATTENTION_INTERVAL = 4
# Gated delta net geometry of a checkpoint whose params.json names none.
DEFAULT_LINEAR_WIDTH = 512
LINEAR_HEAD_DIMENSION = 128
LINEAR_CONVOLUTION_KERNEL_SIZE = 4
CHAT_FORMAT_VERSION = "v1"
# note (zhaochenyang20): The raw chat export references the Mini codec at this revision but only ships the registries.
COMPANION_CODEC_REPOSITORY_ID = "Zyphra/ZONOS3-Mini"
COMPANION_CODEC_REVISION = "2921b8821772b0bd10a04456863d21abf9d2f283"


class Zonos3Config(Qwen3_5MoeTextConfig):
    """Hybrid backbone geometry plus the frame layout of the audio and text columns.

    context_codebook_count audio columns are embedded at the input; a text head, the compressed context encoder and the chat layout exist only when the checkpoint has them.
    """

    model_type = MODEL_TYPE

    def __init__(
        self,
        *,
        codebook_count: int = 10,
        codebook_size: int = 4096,
        context_codebook_count: int = 10,
        end_of_audio_id: int = 4096,
        audio_pad_id: int = 4097,
        text_pad_id: int = 8196,
        has_text_head: bool = False,
        logit_softcap: float = 15.0,
        expert_latent_size: int = 256,
        dense_intermediate_size: int = 2048,
        residual_type: ResidualType = "full_attnres",
        residual_block_sublayers: int = 0,
        has_split_linear_gates: bool = False,
        context_frames_per_row: int = 0,
        speech_reference_frames_per_row: int = 0,
        input_audio_frames_per_row: int = 0,
        context_latent_size: int = 0,
        context_encoder_size: int = 0,
        context_encoder_layers: int = 0,
        context_encoder_head_dim: int = 0,
        context_encoder_intermediate_size: int = 0,
        context_dequantizer_file: str = "",
        wave_encoder_file: str = "",
        chat_format: str | None = None,
        condition_bucket_counts: list[int] | None = None,
        condition_names: list[str] | None = None,
        condition_edges: dict[str, list[float]] | None = None,
        **kwargs: object,
    ) -> None:
        self.codebook_count = codebook_count
        self.codebook_size = codebook_size
        self.context_codebook_count = context_codebook_count
        self.end_of_audio_id = end_of_audio_id
        self.audio_pad_id = audio_pad_id
        self.text_pad_id = text_pad_id
        self.has_text_head = has_text_head
        self.logit_softcap = logit_softcap
        self.expert_latent_size = expert_latent_size
        self.dense_intermediate_size = dense_intermediate_size
        self.residual_type = residual_type
        self.residual_block_sublayers = residual_block_sublayers
        self.has_split_linear_gates = has_split_linear_gates
        self.context_frames_per_row = context_frames_per_row
        self.speech_reference_frames_per_row = speech_reference_frames_per_row
        # note (gabrielclark3330): transcription and chat input audio; the second decay trains it at 4 frames a row (refcomp_x_asr) while a row still holds up to context_frames_per_row, and a checkpoint without the field reads it at the row width.
        self.input_audio_frames_per_row = (
            input_audio_frames_per_row or context_frames_per_row
        )
        self.context_latent_size = context_latent_size
        self.context_encoder_size = context_encoder_size
        self.context_encoder_layers = context_encoder_layers
        self.context_encoder_head_dim = context_encoder_head_dim
        self.context_encoder_intermediate_size = context_encoder_intermediate_size
        self.context_dequantizer_file = context_dequantizer_file
        # A checkpoint trained with its own wave encoder reads every context clip as that encoder's latents; codes through the dequantizer are then not what it was trained on.
        self.wave_encoder_file = wave_encoder_file
        self.chat_format = chat_format
        self.condition_bucket_counts = condition_bucket_counts or []
        self.condition_names = condition_names or []
        self.condition_edges = condition_edges or {}
        super().__init__(**kwargs)

    @property
    def audio_vocab_size(self) -> int:
        """Codes plus end-of-audio plus pad."""
        return self.codebook_size + 2

    @property
    def frame_width(self) -> int:
        """Audio codebook columns plus the text column."""
        return self.codebook_count + 1


def round_up(value: float, multiple: int) -> int:
    """Smallest multiple of multiple that is at least int(value)."""
    return multiple * ((int(value) + multiple - 1) // multiple)


def zonos3_config_from_params(params: dict[str, object]) -> Zonos3Config:
    """Translate the checkpoint's params.json model section into a Zonos3Config."""
    model = params["model"]
    assert isinstance(model, dict)
    if model["attention_pattern"] != ATTENTION_PATTERN:
        raise NotImplementedError(
            f"attention_pattern {model['attention_pattern']!r} is not supported; "
            f"expected {ATTENTION_PATTERN!r}"
        )
    elif model["residual_type"] not in RESIDUAL_TYPES:
        raise NotImplementedError(
            f"residual_type {model['residual_type']!r} is not supported"
        )
    elif model.get("chat_format") not in (None, CHAT_FORMAT_VERSION):
        raise NotImplementedError(
            f"chat_format {model['chat_format']!r} is not supported"
        )
    elif int(model.get("refcomp_x") or 0) > 0 and (
        model.get("refcomp_encoder") != "transformer"
    ):
        raise NotImplementedError(
            f"refcomp_encoder {model.get('refcomp_encoder')!r} is not supported"
        )
    else:
        pass
    hidden_size = int(model["dim"])
    codebook_count = int(model["n_codebooks"])
    linear_head_dimension = int(model.get("gdn_head_dim") or LINEAR_HEAD_DIMENSION)
    linear_key_head_count = (
        int(model.get("gdn_inner_dim") or DEFAULT_LINEAR_WIDTH) // linear_head_dimension
    )
    context_frames_per_row = int(model.get("refcomp_x") or 0)
    context_encoder_size = int(model.get("refcomp_enc_dim") or 0)
    return Zonos3Config(
        architectures=[SGLANG_ARCHITECTURE],
        codebook_count=codebook_count,
        codebook_size=int(model["codebook_size"]),
        context_codebook_count=int(model.get("context_codebooks") or codebook_count),
        end_of_audio_id=int(model["eoa_id"]),
        audio_pad_id=int(model["audio_pad_id"]),
        text_pad_id=int(model["text_vocab"]),
        has_text_head=float(model.get("text_loss_weight") or 0.0) > 0.0,
        logit_softcap=float(model["loss_softcap"]),
        expert_latent_size=int(hidden_size * float(model["moe_alpha"])),
        dense_intermediate_size=round_up(
            hidden_size * float(model["ffn_dim_multiplier"]), int(model["multiple_of"])
        ),
        residual_type=model["residual_type"],
        residual_block_sublayers=int(model.get("block_attnres_block_size") or 0),
        has_split_linear_gates=bool(model.get("gdn_split_ab")),
        context_frames_per_row=context_frames_per_row,
        speech_reference_frames_per_row=(
            int(model.get("refcomp_x_tts") or 0) or context_frames_per_row
        ),
        input_audio_frames_per_row=int(model.get("refcomp_x_asr") or 0),
        context_latent_size=int(model.get("refcomp_latent_dim") or 0),
        context_encoder_size=context_encoder_size,
        context_encoder_layers=int(model.get("refcomp_enc_layers") or 0),
        context_encoder_head_dim=int(model.get("refcomp_enc_head_dim") or 0),
        # A zero width in params.json means 2.75 times the encoder size rounded up to 64.
        context_encoder_intermediate_size=int(model.get("refcomp_enc_ffn") or 0)
        or round_up(context_encoder_size * 2.75, 64),
        context_dequantizer_file=str(model.get("refcomp_dequantizer") or ""),
        wave_encoder_file=str(model.get("wave_encoder") or ""),
        chat_format=model.get("chat_format"),
        condition_bucket_counts=[
            int(count) for count in model.get("condition_bucket_counts") or []
        ],
        condition_names=[str(name) for name in model.get("condition_names") or []],
        condition_edges={
            str(name): [float(edge) for edge in edges]
            for name, edges in (model.get("condition_edges") or {}).items()
        },
        vocab_size=int(model["text_vocab"]) + 1,
        hidden_size=hidden_size,
        num_hidden_layers=int(model["n_layers"]),
        num_attention_heads=int(model["n_heads"]),
        num_key_value_heads=int(model["n_kv_heads"]),
        head_dim=int(model["head_dim"]),
        max_position_embeddings=int(model["max_seqlen"]),
        rms_norm_eps=float(model["norm_eps"]),
        rope_theta=float(model["rope_theta"]),
        partial_rotary_factor=1.0,
        full_attention_interval=FULL_ATTENTION_INTERVAL,
        linear_conv_kernel_dim=LINEAR_CONVOLUTION_KERNEL_SIZE,
        linear_key_head_dim=linear_head_dimension,
        linear_value_head_dim=linear_head_dimension,
        linear_num_key_heads=linear_key_head_count,
        linear_num_value_heads=int(model.get("gdn_v_heads") or linear_key_head_count),
        num_experts=int(model["moe_n_experts"]),
        num_experts_per_tok=int(model["moe_router_topk"]),
        moe_intermediate_size=round_up(
            hidden_size * float(model["moe_ffn_dim_multiplier"]),
            int(model["moe_multiple_of"]),
        ),
        shared_expert_intermediate_size=0,
        norm_topk_prob=True,
        hidden_act="silu",
        torch_dtype="bfloat16",
        tie_word_embeddings=False,
    )


def language_model_directory(snapshot_directory: str) -> str:
    """The one directory under the snapshot's lm directory that holds params.json."""
    root = os.path.join(snapshot_directory, LANGUAGE_MODEL_ROOT)
    candidates = sorted(
        name
        for name in os.listdir(root)
        if os.path.isfile(os.path.join(root, name, PARAMS_FILE_NAME))
    )
    if len(candidates) != 1:
        raise ValueError(
            f"{root} must hold exactly one language model directory; found {candidates}"
        )
    else:
        return os.path.join(root, candidates[0])


def checkpoint_file(model_directory: str) -> str:
    """The weights file of a language model directory."""
    for file_name in CHECKPOINT_FILE_NAMES:
        path = os.path.join(model_directory, file_name)
        if os.path.isfile(path):
            return path
        else:
            pass
    raise FileNotFoundError(
        f"{model_directory} has none of {list(CHECKPOINT_FILE_NAMES)}"
    )


def checkpoint_shards(index_path: Path) -> list[str]:
    """Sorted, validated shard file names from a safetensors index."""
    checkpoint_index = json.loads(index_path.read_text())
    if (
        not isinstance(checkpoint_index, dict)
        or not isinstance(checkpoint_index.get("weight_map"), dict)
        or not checkpoint_index["weight_map"]
    ):
        raise ValueError(f"Invalid weight map in {index_path}")
    else:
        shard_names: set[str] = set()
    for shard_name in checkpoint_index["weight_map"].values():
        if (
            not isinstance(shard_name, str)
            or Path(shard_name).name != shard_name
            or shard_name in ("", "..")
        ):
            raise ValueError(f"Invalid checkpoint shard {shard_name!r} in {index_path}")
        else:
            shard_names.add(shard_name)
    return sorted(shard_names)


def checkpoint_weight_bytes(weight_directory: Path) -> int | None:
    """Return the weight size as loaded, or None when an unsized index precedes the local shards."""
    checkpoint_path = Path(checkpoint_file(str(weight_directory)))
    if checkpoint_path.suffix == ".safetensors":
        # Experts stored in NVFP4 load as bf16, which changes the bytes of each stored tensor.
        weight_bytes = checkpoint_path.stat().st_size
        with safe_open(checkpoint_path, framework="pt") as weights_file:
            for name in weights_file.keys():
                for suffix, byte_change in NVFP4_LOADED_BYTE_CHANGES.items():
                    if name.endswith(suffix) and EXPERT_NAME_FRAGMENT in name:
                        weight_bytes += byte_change * math.prod(
                            weights_file.get_slice(name).get_shape()
                        )
                    else:
                        pass
        return weight_bytes
    elif checkpoint_path.name != CHECKPOINT_INDEX_NAME:
        return checkpoint_path.stat().st_size
    else:
        checkpoint_index = json.loads(checkpoint_path.read_text())
    if not isinstance(checkpoint_index, dict):
        raise ValueError(f"Invalid checkpoint index in {checkpoint_path}")
    else:
        index_metadata = checkpoint_index.get("metadata")
    if isinstance(index_metadata, dict) and "total_size" in index_metadata:
        total_bytes = index_metadata["total_size"]
        if type(total_bytes) is not int or total_bytes <= 0:
            raise ValueError(f"Invalid metadata.total_size in {checkpoint_path}")
        else:
            return total_bytes
    else:
        shard_names = checkpoint_shards(checkpoint_path)
    try:
        return sum(
            (weight_directory / shard_name).stat().st_size for shard_name in shard_names
        )
    except FileNotFoundError:
        # note (zhaochenyang20): The Hub can return only the index during discovery. The resolver still needs to apply explicit placement.
        return None


def load_params(model_directory: str) -> dict[str, object]:
    """Decoded params.json of the language model directory."""
    with open(os.path.join(model_directory, PARAMS_FILE_NAME)) as params_file:
        return json.load(params_file)


def chat_weights_in_snapshot(snapshot_directory: Path) -> Path | None:
    """A raw export keeps the chat weights at the root and the serving tokenizer under serving/lm."""
    if (snapshot_directory / LANGUAGE_MODEL_ROOT).is_dir():
        metadata_directory = language_model_directory(str(snapshot_directory))
        weight_directory = Path(metadata_directory)
    elif (snapshot_directory / SERVING_ROOT / LANGUAGE_MODEL_ROOT).is_dir():
        metadata_directory = language_model_directory(
            str(snapshot_directory / SERVING_ROOT)
        )
        weight_directory = snapshot_directory
    else:
        return None
    model_parameters = load_params(metadata_directory)["model"]
    if not isinstance(model_parameters, dict):
        raise ValueError(f"Invalid model parameters in {metadata_directory}")
    else:
        pass
    return weight_directory if model_parameters.get("chat_format") is not None else None


def chat_weight_directory(
    model_path: str, *, require_weights: bool = True
) -> Path | None:
    """Return the chat weight directory for a local path or Hub identifier."""
    snapshot_directory = Path(model_path)
    if snapshot_directory.is_dir():
        return chat_weights_in_snapshot(snapshot_directory)
    else:
        repository_id, _, revision = model_path.partition("@")
    # note (zhaochenyang20): Architecture discovery already caches speech parameters. A sharded chat checkpoint also needs its index to size the engine.
    for marker_path in (
        *ZONOS3_LAYOUT_MARKERS,
        f"{SERVING_ROOT}/{LANGUAGE_MODEL_ROOT}/zonos3/{PARAMS_FILE_NAME}",
    ):
        cached_marker_path = try_to_load_from_cache(
            repository_id, marker_path, revision=revision or None
        )
        if isinstance(cached_marker_path, str):
            snapshot_directory = Path(cached_marker_path).parents[
                len(Path(marker_path).parts) - 1
            ]
            weight_directory = chat_weights_in_snapshot(snapshot_directory)
            if (
                not require_weights
                or weight_directory is None
                or any(
                    (weight_directory / file_name).is_file()
                    for file_name in CHECKPOINT_FILE_NAMES
                )
            ):
                return weight_directory
            else:
                break
        else:
            pass
    snapshot_directory = Path(
        snapshot_download(
            repository_id,
            revision=revision or None,
            allow_patterns=[
                f"{LANGUAGE_MODEL_ROOT}/*/{PARAMS_FILE_NAME}",
                f"{LANGUAGE_MODEL_ROOT}/*/{CHECKPOINT_INDEX_NAME}",
                f"{SERVING_ROOT}/{LANGUAGE_MODEL_ROOT}/*/{PARAMS_FILE_NAME}",
                CHECKPOINT_INDEX_NAME,
            ],
        )
    )
    weight_directory = chat_weights_in_snapshot(snapshot_directory)
    if (
        require_weights
        and weight_directory is not None
        and not any(
            (weight_directory / file_name).is_file()
            for file_name in CHECKPOINT_FILE_NAMES
        )
    ):
        # note (zhaochenyang20): A single-file export has no index. Only fetch that file after identifying the chat format.
        snapshot_download(
            repository_id,
            revision=revision or None,
            allow_patterns=[
                str(weight_directory.relative_to(snapshot_directory) / file_name)
                for file_name in CHECKPOINT_FILE_NAMES
            ],
        )
    else:
        pass
    return weight_directory


def serving_checkpoint(model_path: str) -> str:
    """Expose the HF export and its companion codec through a read-only serving layout."""
    snapshot_directory = Path(resolve_checkpoint(model_path)).absolute()
    serving_directory = snapshot_directory / SERVING_ROOT
    if (
        snapshot_directory / LANGUAGE_MODEL_ROOT
    ).is_dir() or not serving_directory.is_dir():
        return str(snapshot_directory)
    else:
        metadata_directory = Path(language_model_directory(str(serving_directory)))
    codec_directory = snapshot_directory / "autoencoder"
    if not codec_directory.is_dir():
        codec_directory = (
            Path(
                snapshot_download(
                    COMPANION_CODEC_REPOSITORY_ID,
                    revision=COMPANION_CODEC_REVISION,
                    allow_patterns="autoencoder/*",
                )
            )
            / "autoencoder"
        )
    else:
        pass
    layout_directory = Path(tempfile.mkdtemp(prefix="zonos3_serving_"))
    atexit.register(shutil.rmtree, layout_directory, ignore_errors=True)
    (layout_directory / "autoencoder").symlink_to(
        codec_directory, target_is_directory=True
    )
    (layout_directory / "registries").symlink_to(
        serving_directory / "registries", target_is_directory=True
    )
    model_directory = layout_directory / LANGUAGE_MODEL_ROOT / metadata_directory.name
    model_directory.mkdir(parents=True)
    for metadata_path in metadata_directory.iterdir():
        (model_directory / metadata_path.name).symlink_to(metadata_path)
    checkpoint_path = Path(checkpoint_file(str(snapshot_directory)))
    (model_directory / checkpoint_path.name).symlink_to(checkpoint_path)
    if checkpoint_path.name == CHECKPOINT_INDEX_NAME:
        for shard_name in checkpoint_shards(checkpoint_path):
            (model_directory / shard_name).symlink_to(snapshot_directory / shard_name)
    else:
        pass
    return str(layout_directory)
