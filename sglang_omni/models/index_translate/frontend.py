# SPDX-License-Identifier: Apache-2.0
"""Index audio and image towers shared by the language decoder."""

import hashlib
import json
import logging
import time
from itertools import accumulate
from pathlib import Path

import torch
import torch.distributed.checkpoint as checkpoint
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transformers import AutoConfig
from transformers.initialization import no_init_weights
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeVisionModel
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)
from transformers.vision_utils import get_vision_cu_seqlens

from sglang_omni.models.index_translate import AUDIO_LIMIT_SECONDS
from sglang_omni.models.index_translate.config import is_bf16_omni_on_cuda
from sglang_omni.models.index_translate.package import OmniPackage
from sglang_omni.models.qwen3_asr.audio_lengths import qwen3_asr_num_audio_tokens
from sglang_omni.models.qwen3_omni.components.audio_encoder import PackedAudioEncoder
from sglang_omni.platforms import current_platform

logger = logging.getLogger(__name__)

# oneDNN builds each tower convolution once per batch size, about 0.2 s for every
# new clip length. Fixed chunk batches leave few enough to warm.
XPU_CONV_CHUNK_BATCH = 16

ECHO_2B_METADATA_SHA256 = (
    "7b701734cae2b7e0d340af9366fc710bfd59c7a283f9a562cf99399f9d3a3550"
)


def load_dubbing_audio(directory: Path) -> dict[str, torch.Tensor]:
    if (directory / "model.safetensors").is_file():
        return load_file(directory / "model.safetensors")
    else:
        pass
    # FileSystemReader unpickles .metadata. Only accept the published 2B manifest.
    digest = hashlib.sha256((directory / ".metadata").read_bytes()).hexdigest()
    if digest != ECHO_2B_METADATA_SHA256:
        raise ValueError("Unrecognized Index-Echo-S2ST-2B checkpoint metadata")
    else:
        reader = checkpoint.FileSystemReader(directory)
    metadata = reader.read_metadata().state_dict_metadata
    weights = {
        name: torch.empty(value.size, dtype=value.properties.dtype)
        for name, value in metadata.items()
        if name.startswith(("audio_model.", "connector."))
    }
    checkpoint.load(weights, storage_reader=reader, no_dist=True)
    return weights


def load_visual_weights(files: list[Path]) -> dict[str, torch.Tensor]:
    weights = {}
    for file in files:
        with safe_open(file, framework="pt") as reader:
            for name in reader.keys():
                if name.startswith("model.visual."):
                    weights[name.removeprefix("model.visual.")] = reader.get_tensor(
                        name
                    )
                else:
                    continue
    return weights


class AudioConnector(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.log_alpha = nn.Parameter(torch.empty(()))
        self.beta = nn.Parameter(torch.empty(()))
        self.w1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.w2 = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        update = self.w2(nn.functional.gelu(self.w1(frames)))
        return self.log_alpha.exp() * (frames + self.beta * update)


class IndexFrontend(nn.Module):
    encode_separately = False

    def __init__(self, root: Path, device: str) -> None:
        super().__init__()
        self.visual: Qwen3_5VisionModel | Qwen3_5MoeVisionModel | None = None
        self.audio_rows: torch.Tensor | None = None
        package = OmniPackage.read(root)
        keep_padding = is_bf16_omni_on_cuda(root)
        if package is not None:
            self.pack_full_clips = keep_padding and package.scale == "2B"
            vision_config = AutoConfig.from_pretrained(
                package.image_processor
            ).vision_config
            vision_model = (
                Qwen3_5MoeVisionModel if package.scale == "35B" else Qwen3_5VisionModel
            )
            with no_init_weights():
                self.visual = vision_model(vision_config)
            self.visual.load_state_dict(
                load_visual_weights(package.visual_files), assign=True
            )
            config_path = package.audio_config
            weights = load_file(package.audio_weights)
            if package.audio_rows is not None:
                rows = load_file(package.audio_rows)
                self.audio_rows = rows["source_audio_input_rows"].to(device)
            else:
                pass
        elif (root / "stlm_llm").is_dir():
            self.pack_full_clips = False
            config_path = root / "stlm_omni/config.json"
            weights = load_dubbing_audio(root / "stlm_ckpt")
        else:
            self.pack_full_clips = current_platform.is_cuda()
            config_path = root / "audio_config.json"
            weights = None
        audio_config = json.loads(config_path.read_text())
        if weights is None:
            tower = load_file(root / "audio_tower.safetensors")
            connector = load_file(root / "connector.safetensors")
        else:
            audio_config = audio_config["thinker_config"]["audio_config"]
            tower = {
                name.removeprefix("audio_model."): weight
                for name, weight in weights.items()
                if name.startswith("audio_model.")
            }
            connector = {
                name.removeprefix("connector."): weight
                for name, weight in weights.items()
                if name.startswith("connector.")
            }
        config = Qwen3OmniMoeAudioEncoderConfig(
            **{
                name: value
                for name, value in audio_config.items()
                if not name.startswith("_")
            }
        )
        # Native SDPA attends across a whole clip, even beyond Qwen's default 8 s.
        config.n_window_infer = AUDIO_LIMIT_SECONDS * 100
        on_xpu = torch.device(device).type == "xpu"
        if on_xpu:
            config.conv_chunksize = XPU_CONV_CHUNK_BATCH
        else:
            pass
        with no_init_weights():
            audio_tower = Qwen3OmniMoeAudioEncoder(config)
        audio_tower.load_state_dict(tower, assign=True)
        audio_tower.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        self.encoder = PackedAudioEncoder(
            audio_tower,
            device=device,
            torch_dtype=torch.bfloat16,
            enable_layer_cuda_graph=True,
            keep_output_padding=keep_padding,
        )
        if "proj.weight" in connector:
            output_size, input_size = connector["proj.weight"].shape
            self.connector = nn.Linear(input_size, output_size, bias=False)
            self.connector.load_state_dict(
                {"weight": connector["proj.weight"]}, assign=True
            )
        else:
            self.connector = AudioConnector(config.output_dim)
            self.connector.load_state_dict(connector, assign=True)
        self.connector.to(dtype=torch.bfloat16)
        self.to(device).eval().requires_grad_(False)
        if on_xpu:
            self.warm_conv_chunk_batches()
        else:
            pass

    @torch.inference_mode()
    def warm_conv_chunk_batches(self) -> None:
        tower = self.encoder.audio_tower
        start = time.perf_counter()
        for chunk_count in range(1, tower.conv_chunksize + 1):
            self.encode_batch(
                [torch.zeros(tower.num_mel_bins, chunk_count * 2 * tower.n_window)]
            )
        logger.info(
            f"audio convolutions warmed for chunk batches 1 to {tower.conv_chunksize} "
            f"in {time.perf_counter() - start:.2f} s"
        )

    def encode_clips(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        # note (Codex): Echo's speech projection is sensitive to convolution and attention batch shapes.
        if self.encode_separately:
            return [self.encode_batch([clip])[0] for clip in features]
        else:
            pass
        # A subsecond clip has no full CNN chunk. Padding it to another clip's
        # width changes the right edge after the second strided convolution.
        width = self.encoder.audio_tower.n_window * 2
        full = [clip for clip in features if clip.shape[1] >= width]
        encoded = iter(self.encode_batch(full) if full else [])
        return [
            next(encoded) if clip.shape[1] >= width else self.encode_batch([clip])[0]
            for clip in features
        ]

    def encode_batch(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        lengths = [clip.shape[1] for clip in features]
        sizes = [qwen3_asr_num_audio_tokens(length) for length in lengths]
        tower = self.encoder.audio_tower
        if (
            self.pack_full_clips
            and min(lengths) >= 2 * tower.n_window
            and max(lengths) <= tower.n_window_infer
        ):
            embeddings = self.encode_full_clips(features, sizes)
        else:
            encoded = self.encoder(
                input_features=torch.cat(features, dim=1),
                audio_feature_lengths=torch.tensor(lengths),
            )
            embeddings = encoded["audio_embeds"]
        # Keep the graph bucket through the row-wise projections. Only the
        # real frames enter the language model.
        frames = self.connector(embeddings)
        if self.encoder.keep_output_padding:
            frames = frames[: sum(sizes)]
        else:
            pass
        clips = frames.split(sizes)
        if self.audio_rows is None:
            return list(clips)
        else:
            # Only audio requests use the 9B checkpoint's start and end embeddings.
            return [
                torch.cat([self.audio_rows[:1], clip, self.audio_rows[1:2]])
                for clip in clips
            ]

    def encode_full_clips(
        self, features: list[torch.Tensor], sizes: list[int]
    ) -> torch.Tensor:
        """Pack CNN chunks on the host, with one attention segment per recording."""
        tower = self.encoder.audio_tower
        width = 2 * tower.n_window
        stride = qwen3_asr_num_audio_tokens(width)
        chunks = []
        lengths = []
        valid = []
        for clip, size in zip(features, sizes, strict=True):
            padding = -clip.shape[1] % width
            padded = nn.functional.pad(clip, (0, padding))
            blocks = padded.unfold(1, width, width).transpose(0, 1)
            chunks.append(blocks)
            # note (Codex): Only the last chunk of each clip can have padded tokens.
            offset = len(lengths) * stride
            valid.extend(range(offset, offset + size))
            lengths.extend([width] * len(blocks))
            lengths[-1] -= padding
        return self.encoder.encode_chunks(
            padded_feature=torch.cat(chunks).to(
                device=self.encoder.device, dtype=tower.dtype, non_blocking=True
            ),
            chunk_lengths=torch.tensor(lengths),
            valid_indices=torch.tensor(valid, dtype=torch.long),
            cu_seqlens=torch.tensor([0, *accumulate(sizes)], dtype=torch.int32),
        )

    def image(self, pixels: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        assert self.visual is not None
        # The tower runs in BF16 on CUDA and NPU; a CUDA autocast target is
        # ignored on NPU and leaves the matmuls in FP32.
        autocast_device = "npu" if self.visual.device.type == "npu" else "cuda"
        with torch.autocast(autocast_device, dtype=torch.bfloat16):
            encoded = self.visual(
                pixels.to(self.visual.device),
                grid_thw=grid.to(self.visual.device),
                # SDPA splits each image on the host. Keep its boundaries there.
                cu_seqlens=get_vision_cu_seqlens(grid),
            )
        return encoded.pooler_output.to(torch.bfloat16)
