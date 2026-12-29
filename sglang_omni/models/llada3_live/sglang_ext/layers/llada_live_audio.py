# SPDX-License-Identifier: Apache-2.0
"""LLaDA-Live/Qwen3-Omni audio tower, ported from LLaDA-Live's HF reference.

The 100-frame CNN chunks and per-audio encoder windows preserve the training
layout. SDPA evaluates windows independently, avoiding a quadratic global mask.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import PretrainedConfig
from transformers.activations import ACT2FN


class LLaDA3LiveAudioAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.encoder_attention_heads
        self.head_dim = config.d_model // self.num_heads
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            setattr(self, name, nn.Linear(config.d_model, config.d_model, bias=True))

    def forward(self, hidden_states, cu_seqlens, **kwargs):
        length = hidden_states.shape[0]
        q, k, v = [getattr(self, name)(hidden_states).view(length, self.num_heads, self.head_dim)
                   .transpose(0, 1).unsqueeze(0) for name in ("q_proj", "k_proj", "v_proj")]
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        windows = [torch.split(x, lengths, dim=2) for x in (q, k, v)]
        output = torch.cat([F.scaled_dot_product_attention(qi, ki, vi, dropout_p=0.0)
                            for qi, ki, vi in zip(*windows)], dim=2)
        return self.out_proj(output.squeeze(0).transpose(0, 1).reshape(length, -1))

class LLaDA3LiveAudioEncoderLayer(nn.Module):
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = LLaDA3LiveAudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = ACT2FN[config.activation_function]
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, **kwargs) -> tuple:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states=hidden_states, cu_seqlens=cu_seqlens, **kwargs)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        return (hidden_states,)

class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        self.length = length
        self.channels = channels
        self.max_timescale = max_timescale
        position_embedding = self._compute_embedding()
        self.register_buffer("positional_embedding", position_embedding, persistent=False)

    def _compute_embedding(self):
        log_timescale_increment = np.log(self.max_timescale) / (self.channels // 2 - 1)
        inv_timescales = torch.exp(-log_timescale_increment * torch.arange(self.channels // 2).float())
        scaled_time = torch.arange(self.length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]

def _get_feat_extract_output_lengths(input_lengths, n_window=50):
    chunk_len = n_window * 2
    input_lengths_leave = input_lengths % chunk_len
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    return ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // chunk_len) * 13

def _get_audio_cu_seqlens(chunk_lengths, feature_lens, n_window_infer, n_window):
    aftercnn_lens = _get_feat_extract_output_lengths(feature_lens, n_window)
    feature_lens_after_cnn = _get_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = feature_lens_after_cnn.max().item()

    n_window_ratio = n_window_infer // (n_window * 2)
    window_aftercnn = max_len_after_cnn * n_window_ratio

    cu_chunk_lens = [0]
    for cnn_len in aftercnn_lens:
        cnn_len = cnn_len.item() if hasattr(cnn_len, 'item') else int(cnn_len)
        cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
        remainder = cnn_len % window_aftercnn
        if remainder != 0:
            cu_chunk_lens += [remainder]

    return torch.tensor(cu_chunk_lens, device=feature_lens.device).cumsum(-1, dtype=torch.int32)

class LLaDA3LiveAudioEncoder(nn.Module):
    main_input_name = "input_features"
    _no_split_modules = ["LLaDA3LiveAudioEncoderLayer"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.config = config
        embed_dim = config.d_model
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer

        self.positional_embedding = SinusoidsPositionEmbedding(config.max_position_embeddings, embed_dim)
        self.layers = nn.ModuleList([LLaDA3LiveAudioEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)

        self.conv1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv3 = nn.Conv2d(config.downsample_hidden_size, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv_out = nn.Linear(
            config.downsample_hidden_size * ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2),
            config.d_model,
            bias=False,
        )

        self.gradient_checkpointing = False

    def _init_weights(self, module):
        std = self.config.initializer_range if hasattr(self.config, 'initializer_range') else 0.02
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Conv2d):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, SinusoidsPositionEmbedding):
            module.positional_embedding = module._compute_embedding().to(module.positional_embedding.device)

    @staticmethod
    def _post_cnn_length(lengths: torch.Tensor) -> torch.Tensor:
        for _ in range(3):
            lengths = torch.where(lengths > 0, (lengths - 1) // 2 + 1, torch.zeros_like(lengths))
        return lengths

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        batch_size, num_mel_bins, padded_feature_length = input_features.shape
        chunk_len = self.n_window * 2

        if padded_feature_length % chunk_len != 0:
            raise ValueError(
                f"LLaDA3LiveAudioEncoder expects padded_feature_length to be a multiple of "
                f"n_window * 2 ({chunk_len}), but got {padded_feature_length}."
            )

        num_chunks = padded_feature_length // chunk_len

        feature_lens = input_features_mask.sum(-1).to(torch.long)
        chunk_lengths = (
            input_features_mask.view(batch_size, num_chunks, chunk_len)
            .sum(dim=-1).reshape(-1).to(torch.long)
        )
        cu_seqlens = _get_audio_cu_seqlens(chunk_lengths, feature_lens, self.n_window_infer, self.n_window)

        chunked = (
            input_features.view(batch_size, num_mel_bins, num_chunks, chunk_len)
            .permute(0, 2, 1, 3)
            .reshape(batch_size * num_chunks, 1, num_mel_bins, chunk_len)
        )

        conv_out = F.gelu(self.conv1(chunked))
        conv_out = F.gelu(self.conv2(conv_out))
        conv_out = F.gelu(self.conv3(conv_out))
        total_chunks, conv_channels, freq_bins, time_steps = conv_out.size()
        conv_out = self.conv_out(
            conv_out.permute(0, 3, 1, 2).contiguous().view(total_chunks, time_steps, conv_channels * freq_bins)
        )
        conv_out += self.positional_embedding.positional_embedding[:time_steps].to(conv_out.dtype)

        chunk_post_cnn_lens = self._post_cnn_length(
            input_features_mask.view(batch_size, num_chunks, chunk_len).sum(dim=-1).reshape(-1).to(torch.long)
        )
        valid_mask = torch.arange(time_steps, device=input_features.device) < chunk_post_cnn_lens.unsqueeze(1)
        valid_indices = valid_mask.flatten().nonzero().squeeze(-1)
        hidden_states = torch.index_select(conv_out.reshape(-1, conv_out.shape[-1]), 0, valid_indices)

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(hidden_states, cu_seqlens, **kwargs)
            hidden_states = layer_outputs[0]

        hidden_states = self.layer_norm(hidden_states)
        return hidden_states

class LLaDA3LiveMultiModalProjector(nn.Module):
    """Optional origin projector followed by a configurable alignment MLP."""

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        audio_cfg = config.audio_config

        if audio_cfg.adapter_include_origin_projector:
            self.origin_projector = nn.Sequential(
                nn.Linear(audio_cfg.d_model, audio_cfg.d_model),
                ACT2FN[audio_cfg.adapter_origin_activation],
                nn.Linear(audio_cfg.d_model, audio_cfg.output_dim),
            )
            input_dim = audio_cfg.output_dim
        else:
            self.origin_projector = None
            input_dim = audio_cfg.d_model

        if audio_cfg.adapter_num_layers < 1:
            raise ValueError("AudioAdapter num_layers must be at least 1")
        hidden_dim = audio_cfg.adapter_hidden_dim
        if hidden_dim is None:
            hidden_dim = audio_cfg.adapter_output_dim
        if hidden_dim < 1:
            raise ValueError("AudioAdapter hidden_dim must be positive")
        dims = [input_dim] + [hidden_dim] * (audio_cfg.adapter_num_layers - 1) + [audio_cfg.adapter_output_dim]
        layers = []
        for index, (input_dim, output_dim) in enumerate(zip(dims, dims[1:])):
            if index:
                layers.append(ACT2FN[audio_cfg.adapter_activation])
            layers.append(nn.Linear(input_dim, output_dim))
        self.projector = nn.Sequential(*layers)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        hidden_states = audio_features
        if self.origin_projector is not None:
            hidden_states = self.origin_projector(hidden_states)
        hidden_states = self.projector(hidden_states)
        return hidden_states
