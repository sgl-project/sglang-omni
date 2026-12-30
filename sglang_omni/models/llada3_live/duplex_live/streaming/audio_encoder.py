"""Audio-only subset of the LLaDA-Live modeling module."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.utils.generic import is_flash_attention_requested

from sglang_omni.models.llada3_live.duplex_live.streaming.audio_config import (
    LLaDA3LiveAudioEncoderConfig,
)


def repeat_kv(
    hidden_states: torch.Tensor, n_rep: int, head_first: bool = True
) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). If head_first is True, the hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    if n_rep == 1:
        return hidden_states
    else:
        pass
    if head_first:
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, None, :, :].expand(
            batch, num_key_value_heads, n_rep, slen, head_dim
        )
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
    else:
        batch, slen, num_key_value_heads, head_dim = hidden_states.shape
        hidden_states = hidden_states[:, :, :, None, :].expand(
            batch, slen, num_key_value_heads, n_rep, head_dim
        )
        return hidden_states.reshape(batch, slen, num_key_value_heads * n_rep, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    else:
        pass
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class LLaDA3LiveAudioAttention(nn.Module):
    def __init__(self, config: LLaDA3LiveAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.num_heads = config.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.num_key_value_groups = 1
        self.config = config
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = 0.0
        self.is_causal = False

        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        seq_length, _ = hidden_states.size()
        query_states = self.q_proj(hidden_states).reshape(
            seq_length, self.num_heads, -1
        )
        key_states = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, -1)
        value_states = self.v_proj(hidden_states).reshape(
            seq_length, self.num_heads, -1
        )

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation,  # noqa: leading-underscore, the attribute transformers reads
            eager_attention_forward,
        )

        if is_flash_attention_requested(self.config):
            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2)
                for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.out_proj(attn_output)
        return attn_output


class LLaDA3LiveAudioEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LLaDA3LiveAudioEncoderConfig):
        super().__init__()
        self.embed_dim = config.d_model
        self.self_attn = LLaDA3LiveAudioAttention(config)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = ACT2FN[config.activation_function]
        self.fc1 = nn.Linear(self.embed_dim, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self, hidden_states: torch.Tensor, cu_seqlens: torch.Tensor, **kwargs
    ) -> tuple[torch.Tensor]:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states=hidden_states, cu_seqlens=cu_seqlens, **kwargs
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states

        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(
                hidden_states, min=-clamp_value, max=clamp_value
            )
        else:
            pass

        return (hidden_states,)


class SinusoidsPositionEmbedding(nn.Module):
    def __init__(self, length, channels, max_timescale=10000):
        super().__init__()
        self.length = length
        self.channels = channels
        self.max_timescale = max_timescale
        position_embedding = self.compute_embedding()
        self.register_buffer(
            "positional_embedding", position_embedding, persistent=False
        )

    def compute_embedding(self):
        log_timescale_increment = np.log(self.max_timescale) / (self.channels // 2 - 1)
        inv_timescales = torch.exp(
            -log_timescale_increment * torch.arange(self.channels // 2).float()
        )
        scaled_time = (
            torch.arange(self.length)[:, np.newaxis] * inv_timescales[np.newaxis, :]
        )
        return torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=1)

    def forward(self, seqlen: int):
        return self.positional_embedding[:seqlen, :]


def get_feat_extract_output_lengths(input_lengths, n_window=50):
    chunk_len = n_window * 2
    input_lengths_leave = input_lengths % chunk_len
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    return (
        ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // chunk_len) * 13
    )


def get_audio_cu_seqlens(chunk_lengths, feature_lens, n_window_infer, n_window):
    aftercnn_lens = get_feat_extract_output_lengths(feature_lens, n_window)
    feature_lens_after_cnn = get_feat_extract_output_lengths(chunk_lengths, n_window)
    max_len_after_cnn = feature_lens_after_cnn.max().item()

    n_window_ratio = n_window_infer // (n_window * 2)
    window_aftercnn = max_len_after_cnn * n_window_ratio

    cu_chunk_lens = [0]
    for cnn_len in aftercnn_lens:
        cnn_len = cnn_len.item() if hasattr(cnn_len, "item") else int(cnn_len)
        cu_chunk_lens += [window_aftercnn] * (cnn_len // window_aftercnn)
        remainder = cnn_len % window_aftercnn
        if remainder != 0:
            cu_chunk_lens += [remainder]
        else:
            pass

    return torch.tensor(cu_chunk_lens, device=feature_lens.device).cumsum(
        -1, dtype=torch.int32
    )


# ---------------------------------------------------------------------------
# LLaDA3LiveAudioEncoder
# ---------------------------------------------------------------------------


class LLaDA3LiveAudioEncoder(PreTrainedModel):
    config_class = LLaDA3LiveAudioEncoderConfig
    main_input_name = "input_features"
    _no_split_modules = ["LLaDA3LiveAudioEncoderLayer"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True

    def __init__(self, config: LLaDA3LiveAudioEncoderConfig):
        super().__init__(config)
        embed_dim = config.d_model
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0
        self.n_window = config.n_window
        self.n_window_infer = config.n_window_infer

        self.positional_embedding = SinusoidsPositionEmbedding(
            config.max_position_embeddings, embed_dim
        )
        self.layers = nn.ModuleList(
            [LLaDA3LiveAudioEncoderLayer(config) for _ in range(config.encoder_layers)]
        )
        self.layer_norm = nn.LayerNorm(config.d_model)

        self.conv1 = nn.Conv2d(1, config.downsample_hidden_size, 3, 2, padding=1)
        self.conv2 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )
        self.conv3 = nn.Conv2d(
            config.downsample_hidden_size,
            config.downsample_hidden_size,
            3,
            2,
            padding=1,
        )
        self.conv_out = nn.Linear(
            config.downsample_hidden_size
            * ((((config.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2),
            config.d_model,
            bias=False,
        )

        self.gradient_checkpointing = False
        self.post_init()

    def _init_weights(self, module):  # noqa: leading-underscore, transformers hook
        std = (
            self.config.initializer_range
            if hasattr(self.config, "initializer_range")
            else 0.02
        )
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
            else:
                pass
        elif isinstance(module, nn.Conv2d):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
            else:
                pass
        elif isinstance(module, SinusoidsPositionEmbedding):
            module.positional_embedding = module.compute_embedding().to(
                module.positional_embedding.device
            )
        else:
            pass

    @staticmethod
    def post_cnn_length(lengths: torch.Tensor) -> torch.Tensor:
        for _ in range(3):
            lengths = torch.where(
                lengths > 0, (lengths - 1) // 2 + 1, torch.zeros_like(lengths)
            )
        return lengths

    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: torch.Tensor,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        batch_size, num_mel_bins, padded_feature_length = input_features.shape
        chunk_len = self.n_window * 2

        if padded_feature_length % chunk_len != 0:
            raise ValueError(
                f"LLaDA3LiveAudioEncoder expects padded_feature_length to be a multiple of "
                f"n_window * 2 ({chunk_len}), but got {padded_feature_length}."
            )
        else:
            pass

        num_chunks = padded_feature_length // chunk_len

        feature_lens = input_features_mask.sum(-1).to(torch.long)
        chunk_lengths = (
            input_features_mask.view(batch_size, num_chunks, chunk_len)
            .sum(dim=-1)
            .reshape(-1)
            .to(torch.long)
        )
        cu_seqlens = get_audio_cu_seqlens(
            chunk_lengths, feature_lens, self.n_window_infer, self.n_window
        )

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
            conv_out.permute(0, 3, 1, 2)
            .contiguous()
            .view(total_chunks, time_steps, conv_channels * freq_bins)
        )
        conv_out += self.positional_embedding.positional_embedding[:time_steps].to(
            conv_out.dtype
        )

        chunk_post_cnn_lens = self.post_cnn_length(
            input_features_mask.view(batch_size, num_chunks, chunk_len)
            .sum(dim=-1)
            .reshape(-1)
            .to(torch.long)
        )
        valid_mask = torch.arange(
            time_steps, device=input_features.device
        ) < chunk_post_cnn_lens.unsqueeze(1)
        valid_indices = valid_mask.flatten().nonzero().squeeze(-1)
        hidden_states = torch.index_select(
            conv_out.reshape(-1, conv_out.shape[-1]), 0, valid_indices
        )

        for encoder_layer in self.layers:
            layer_outputs = encoder_layer(hidden_states, cu_seqlens, **kwargs)
            hidden_states = layer_outputs[0]

        hidden_states = self.layer_norm(hidden_states)
        return BaseModelOutputWithPooling(last_hidden_state=hidden_states)


# ---------------------------------------------------------------------------
# Multi-modal projector (adapter)
# ---------------------------------------------------------------------------


class LLaDA3LiveMultiModalProjector(nn.Module):
    """Optional origin projector followed by a configurable alignment MLP."""

    def __init__(self, audio_cfg: LLaDA3LiveAudioEncoderConfig):
        super().__init__()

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
        else:
            pass
        hidden_dim = audio_cfg.adapter_hidden_dim
        if hidden_dim is None:
            hidden_dim = audio_cfg.adapter_output_dim
        else:
            pass
        if hidden_dim < 1:
            raise ValueError("AudioAdapter hidden_dim must be positive")
        else:
            pass
        dims = (
            [input_dim]
            + [hidden_dim] * (audio_cfg.adapter_num_layers - 1)
            + [audio_cfg.adapter_output_dim]
        )
        layers = []
        for index, (input_dim, output_dim) in enumerate(zip(dims, dims[1:])):
            if index:
                layers.append(ACT2FN[audio_cfg.adapter_activation])
            else:
                pass
            layers.append(nn.Linear(input_dim, output_dim))
        self.projector = nn.Sequential(*layers)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        hidden_states = audio_features
        if self.origin_projector is not None:
            hidden_states = self.origin_projector(hidden_states)
        else:
            pass
        hidden_states = self.projector(hidden_states)
        return hidden_states
