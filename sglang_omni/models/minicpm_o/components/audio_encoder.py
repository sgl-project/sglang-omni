# SPDX-License-Identifier: Apache-2.0
"""Whisper audio encoding with chunked-causal attention and MiniCPM projection."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PretrainedConfig

from sglang_omni.models.minicpm_o.components.audio_encoder_cuda_graph import (
    MiniCPMOAudioEncoderCudaGraphRunner,
    mel_frame_buckets,
)
from sglang_omni.models.minicpm_o.components.whisper_encoder import (
    AudioEncoderState,
    MiniCPMWhisperEncoder,
)
from sglang_omni.models.minicpm_o.hf_config import MiniCPMOConfig
from sglang_omni.models.weight_loader import (
    load_weights_by_prefix,
    resolve_dtype,
    resolve_model_path,
)

# note (MayDomine): finite mask values avoid NaNs on fully masked padding rows.
MASK_MIN = -1e9

logger = logging.getLogger(__name__)

AudioBatchKey = tuple[tuple[int, ...], int, int]
# note (Junnan Li): cuDNN attention rebuilds a graph for every new key length, and streaming makes a new one each unit.
STREAMING_ATTENTION_BACKENDS = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


@dataclass(kw_only=True)
class StreamingAudioChunk:
    """One session's mel chunk and the attention history it continues; the forward takes the history."""

    audio_features: torch.Tensor
    state: AudioEncoderState | None
    prefix_extra_frames: int
    suffix_extra_frames: int

    def batch_key(self) -> AudioBatchKey:
        """Chunks with equal keys share one forward; history lengths may differ."""
        return (
            tuple(self.audio_features.shape),
            self.prefix_extra_frames,
            self.suffix_extra_frames,
        )


QKV_SHARDS = {"q_proj": 0, "k_proj": 1, "v_proj": 2}


def audio_config_object(config: PretrainedConfig) -> PretrainedConfig:
    audio_config = config.audio_config
    if isinstance(audio_config, dict):
        return PretrainedConfig.from_dict(audio_config)
    else:
        pass
    return audio_config


def chunked_causal_mask(
    size: int, chunk_size: int, device: torch.device
) -> torch.Tensor:
    """Allow attention within the current chunk and to all preceding chunks."""
    frame = torch.arange(size, device=device)
    visible_end = (frame // chunk_size + 1) * chunk_size
    return frame[None, :] < visible_end[:, None]


def feature_lens_after_conv(input_lengths: torch.Tensor) -> torch.Tensor:
    """Valid frame counts after the encoder's stride-2 conv2."""
    return (input_lengths - 1) // 2 + 1


def feature_lens_after_pooling(
    input_lengths: torch.Tensor, pool_step: int
) -> torch.Tensor:
    """Valid frame counts after pooling."""
    after_cnn = feature_lens_after_conv(input_lengths)
    after_pool = (after_cnn - pool_step) // pool_step + 1
    return after_pool.to(dtype=torch.int32)


def min_mel_frames(pool_step: int) -> int:
    """Fewest mel frames the pooling stage accepts (one pooled frame)."""
    return 2 * pool_step - 1


def validate_audio_feature_lengths(
    audio_feature_lengths: torch.Tensor, pool_step: int
) -> None:
    minimum_mel_frames = min_mel_frames(pool_step)
    if int(audio_feature_lengths.max()) < minimum_mel_frames:
        shortest_mel_frames = int(audio_feature_lengths.min())
        raise ValueError(
            f"MiniCPM-o accepts audio up to {minimum_mel_frames} mel frames "
            f"minimum, but the shortest segment has only {shortest_mel_frames}; "
            "send a longer clip"
        )
    else:
        pass


class MultiModalProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim, bias=True)
        self.linear2 = nn.Linear(out_dim, out_dim, bias=True)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        return self.linear2(F.relu(self.linear1(audio_features)))


def fuse_qkv(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fuse QKV checkpoint projections, filling the absent K bias with zeros."""
    fused: dict[str, torch.Tensor] = {}
    pending: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in state_dict.items():
        stem, _, leaf = name.rpartition(".")
        base, _, projection = stem.rpartition(".")
        if projection in QKV_SHARDS and base.endswith("self_attn"):
            pending.setdefault(f"{base}.qkv_proj.{leaf}", {})[projection] = tensor
        else:
            fused[name] = tensor
    for target, shards in pending.items():
        if target.endswith(".bias") and "k_proj" not in shards:
            shards["k_proj"] = torch.zeros_like(shards["q_proj"])
        else:
            pass
        fused[target] = torch.cat(
            [shards["q_proj"], shards["k_proj"], shards["v_proj"]], dim=0
        )
    return fused


class MiniCPMOAudioEncoder(nn.Module):
    """Encode and pool audio features into thinker embeddings."""

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        dtype: str | torch.dtype | None = None,
    ) -> None:
        super().__init__()
        torch_dtype = resolve_dtype(dtype)
        model_dir = str(resolve_model_path(model_path))
        config = MiniCPMOConfig.from_pretrained(model_dir)
        self.device = torch.device(device)
        self.dtype = torch_dtype

        audio_config = audio_config_object(config)
        self.apm = MiniCPMWhisperEncoder(audio_config)
        apm_state = fuse_qkv(load_weights_by_prefix(model_dir, prefix=("apm.",)))
        self.apm.load_state_dict(apm_state, strict=True)

        projector = MultiModalProjector(
            in_dim=int(audio_config.d_model), out_dim=int(config.hidden_size)
        )
        projector.load_state_dict(
            load_weights_by_prefix(model_dir, prefix=("audio_projection_layer.",)),
            strict=True,
        )
        self.audio_projection_layer = projector

        self.eval()
        self.to(device=self.device, dtype=torch_dtype)

        self.audio_pool_step = int(config.audio_pool_step)
        self.audio_avg_pooler = nn.AvgPool1d(
            self.audio_pool_step, stride=self.audio_pool_step
        )
        # note (MayDomine): stride-2 convolution yields 50 frames per second.
        self.chunk_num_frame = int(float(config.audio_chunk_length) * 50)
        self.chunk_mask_cache: tuple[int, torch.Tensor] | None = None
        self.graph_runner: MiniCPMOAudioEncoderCudaGraphRunner | None = None

    def cached_chunk_mask(self, size: int) -> torch.Tensor:
        if self.chunk_mask_cache is None or self.chunk_mask_cache[0] != size:
            self.chunk_mask_cache = (
                size,
                chunked_causal_mask(size, self.chunk_num_frame, self.device),
            )
        else:
            pass
        return self.chunk_mask_cache[1]

    @torch.no_grad()
    def forward(
        self,
        *,
        audio_features: torch.Tensor | None = None,
        audio_feature_lens: torch.Tensor | None = None,
        original_mel_frame_counts: torch.Tensor | None = None,
        **_: object,
    ) -> dict[str, torch.Tensor]:
        """Return (sum(pooled_lens), hidden) embeddings in audio-chunk order."""
        if (
            audio_features is None
            or audio_features.numel() == 0
            or audio_feature_lens is None
        ):
            return {}
        else:
            pass
        wavforms = audio_features.to(self.device, dtype=self.dtype)
        lens_cpu = audio_feature_lens.to("cpu")
        lens = audio_feature_lens.to(self.device)

        # note (wenyao): a short trailing segment contributes zero pooled tokens.
        validate_audio_feature_lengths(lens_cpu, self.audio_pool_step)

        audio_embeds = None
        if self.graph_runner is not None:
            audio_embeds = self.graph_runner.run(
                wavforms, lens, original_mel_frame_counts
            )
        else:
            pass
        if audio_embeds is None:
            max_seq_len = (wavforms.shape[-1] - 1) // 2 + 1
            audio_embeds = self.encode_padded(
                wavforms,
                lens,
                original_mel_frame_counts,
                self.cached_chunk_mask(max_seq_len),
            )
        else:
            pass

        # note (MayDomine): host-side lengths avoid per-sample device synchronization.
        pooled_lens = feature_lens_after_pooling(lens_cpu, self.audio_pool_step)
        pool_range = torch.arange(audio_embeds.shape[1], device=self.device)
        keep = pool_range[None, :] < pooled_lens.to(self.device)[:, None]
        return {"audio_embeds": audio_embeds[keep]}

    def encode_padded(
        self,
        wavforms: torch.Tensor,
        lens: torch.Tensor,
        original_mel_frame_counts: torch.Tensor | None,
        chunk_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Pooled embeddings [rows, pooled, hidden] for a padded batch, with no host synchronization so it can be captured."""
        _, _, max_mel_seq_len = wavforms.shape
        max_seq_len = (max_mel_seq_len - 1) // 2 + 1

        # note (MayDomine): convolution sees padding before the attention mask does.
        mel_range = torch.arange(max_mel_seq_len, device=self.device)
        wavforms = wavforms.masked_fill(
            mel_range[None, None, :] >= lens[:, None, None], 0.0
        )

        # note (MayDomine): validity lengths must account for convolution stride.
        seq_range = torch.arange(max_seq_len, device=self.device)
        lens_after_conv = feature_lens_after_conv(lens)
        valid = seq_range[None, :] < lens_after_conv[:, None]
        allowed = chunk_mask[None, :, :] & valid[:, None, :]
        attn_mask = torch.where(allowed, 0.0, MASK_MIN).to(self.dtype)
        attn_mask = attn_mask.unsqueeze(1)

        audio_states = self.apm(
            wavforms,
            attn_mask,
            original_mel_frame_counts=original_mel_frame_counts,
        )
        audio_embeds = self.audio_projection_layer(audio_states)

        audio_embeds = audio_embeds.transpose(1, 2)
        audio_embeds = self.audio_avg_pooler(audio_embeds)
        return audio_embeds.transpose(1, 2)

    def enable_cuda_graphs(
        self, *, max_batch_size: int, max_batch_mel_frames: int | None
    ) -> None:
        """Capture the offline forward per (rows, mel frames) bucket at startup; shapes outside the buckets stay eager."""
        max_mel_frames = (
            self.apm.embed_positions.num_embeddings * self.apm.conv2.stride[0]
        )
        # note (Jiaxuan Huang): a graph reads its mask by address, so each frame bucket keeps its own mask rather than the one-slot cache.
        chunk_masks = {
            sequence_length: chunked_causal_mask(
                sequence_length, self.chunk_num_frame, self.device
            )
            for sequence_length in (
                (frames - 1) // 2 + 1 for frames in mel_frame_buckets(max_mel_frames)
            )
        }
        runner = MiniCPMOAudioEncoderCudaGraphRunner(
            self.encode_padded,
            chunk_masks,
            device=self.device,
            dtype=self.dtype,
            num_mel_bins=self.apm.config.num_mel_bins,
            max_batch_size=max_batch_size,
            max_mel_frames=max_mel_frames,
            max_batch_mel_frames=max_batch_mel_frames,
        )
        runner.capture_all()
        self.graph_runner = runner

    @torch.no_grad()
    def forward_streaming_batch(
        self, chunks: list[StreamingAudioChunk]
    ) -> list[tuple[torch.Tensor, AudioEncoderState]]:
        """Encode one mel chunk per session in one forward; histories are left-padded and the padding is masked."""
        first = chunks[0]
        convolution_length = (first.audio_features.shape[-1] + 1) // 2
        states: list[AudioEncoderState] = []
        for chunk in chunks:
            state = AudioEncoderState() if chunk.state is None else chunk.state
            chunk.state = None
            if (
                state.past_length + convolution_length
                >= self.apm.embed_positions.num_embeddings
            ):
                logger.info(f"Resetting audio encoder KV at {state.past_length} frames")
                state = AudioEncoderState()
            else:
                pass
            states.append(state)
        current_length = (
            convolution_length
            - (first.prefix_extra_frames + 1) // 2
            - (first.suffix_extra_frames + 1) // 2
        )
        if current_length < self.audio_pool_step:
            raise ValueError("streaming audio chunk is too short after context removal")
        else:
            pass
        past_lengths = [state.past_length for state in states]
        longest = max(past_lengths)
        attention = self.apm.layers[0].self_attn
        # note (Junnan Li): Zeros, not empty memory: masked keys still multiply their values, and garbage could be NaN.
        key_value_states = torch.zeros(
            (
                len(self.apm.layers),
                2,
                len(chunks),
                attention.num_heads,
                longest + current_length,
                attention.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )
        for row, state in enumerate(states):
            if state.key_value_states is None:
                pass
            else:
                key_value_states[
                    :, :, row, :, longest - state.past_length : longest
                ] = state.key_value_states[:, :, 0]
        # note (Junnan Li): The batch tensor now holds every history, so free the old ones before the forward allocates the new ones.
        del state, states
        # note (Junnan Li): A non-blocking copy from pageable memory is staged at once and does not wait for the GPU.
        device_past_lengths = torch.tensor(past_lengths).to(
            self.device, non_blocking=True
        )
        key_positions = torch.arange(longest + current_length, device=self.device)
        is_padding = key_positions[None, :] < (longest - device_past_lengths)[:, None]
        attention_mask = (
            torch.where(is_padding, MASK_MIN, 0.0)
            .to(self.dtype)[:, None, None, :]
            .expand(-1, 1, current_length, -1)
            .contiguous()
        )
        positions = device_past_lengths[:, None] + torch.arange(
            current_length, device=self.device
        )
        with sdpa_kernel(STREAMING_ATTENTION_BACKENDS):
            hidden_states = self.apm(
                torch.cat([chunk.audio_features for chunk in chunks]).to(
                    self.device, non_blocking=True
                ),
                attention_mask,
                key_value_states,
                positions,
                prefix_extra_frames=first.prefix_extra_frames,
                suffix_extra_frames=first.suffix_extra_frames,
            )
        embeds = self.audio_projection_layer(hidden_states)
        embeds = self.audio_avg_pooler(embeds.transpose(1, 2)).transpose(1, 2)
        if len(chunks) == 1:
            session_states = [AudioEncoderState(key_value_states=key_value_states)]
        else:
            # note (Junnan Li): Copy each session's rows out so its state owns exactly its history and the batch tensor is freed.
            session_states = [
                AudioEncoderState(
                    key_value_states=key_value_states[
                        :, :, row : row + 1, :, longest - past_length :
                    ].clone()
                )
                for row, past_length in enumerate(past_lengths)
            ]
        pooled_length = feature_lens_after_pooling(
            torch.tensor([first.audio_features.shape[-1]]), self.audio_pool_step
        ).item()
        return [
            (embeds[row, :pooled_length], session_state)
            for row, session_state in enumerate(session_states)
        ]
