# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
import math
from typing import Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.managers.mm_utils import (
    MultiModalityDataPaddingPatternMultimodalTokens,
    general_mm_embed_routine,
)
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from transformers.activations import ACT2FN

from .configuration_fun_asr import FunAsrNanoConfig
from .tool_funcs.audio_lengths import fun_asr_low_frame_rate_length

logger = logging.getLogger(__name__)


def sanm_mask_from_lengths(
    lengths: torch.Tensor, max_len: int, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    # note (guozhihao): SenseVoice pad mask [B, 1, T], 1=valid.
    idx = torch.arange(max_len, device=device).unsqueeze(0)
    return (idx < lengths.unsqueeze(1)).to(dtype=dtype).unsqueeze(1)


def apply_time_mask(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x
    else:
        pass
    return x * mask.transpose(1, 2)


def additive_key_pad_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # note (guozhihao): SenseVoice [B, 1, T] (1=valid) -> SDPA additive [B, 1, 1, T].
    return torch.zeros(
        mask.shape[0], 1, 1, mask.shape[-1], device=mask.device, dtype=dtype
    ).masked_fill(mask.unsqueeze(1).eq(0), torch.finfo(dtype).min)


def fused_qkv_project(
    x: torch.Tensor, attention: MultiHeadedAttentionSANM | MultiHeadedAttention
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # note (guozhihao): keep separate q/k/v Linears for HF checkpoint names;
    # fuse into one GEMM at runtime.
    projections = (attention.q_proj, attention.k_proj, attention.v_proj)
    source_pointers = tuple(projection.weight.data_ptr() for projection in projections)
    # note (jagdish): the stacked copy is built once, before any graph capture, so a replay does not re-concatenate the weights (about 1.4 ms of a 70-layer encoder forward on Arc B60); a reassigned weight rebuilds it.
    if attention.fused_qkv_source_pointers != source_pointers:
        attention.fused_qkv_weight = torch.cat(
            [projection.weight for projection in projections], dim=0
        )
        attention.fused_qkv_bias = (
            torch.cat([projection.bias for projection in projections], dim=0)
            if attention.q_proj.bias is not None
            else None
        )
        attention.fused_qkv_source_pointers = source_pointers
    else:
        pass
    return F.linear(x, attention.fused_qkv_weight, attention.fused_qkv_bias).chunk(
        3, dim=-1
    )


class SinusoidalPositionEncoder(nn.Module):

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, timesteps, input_dim = x.size()
        positions = torch.arange(1, timesteps + 1, device=x.device, dtype=x.dtype)
        log_timescale_increment = math.log(10000.0) / (input_dim / 2 - 1)
        inv_timescales = torch.exp(
            torch.arange(input_dim / 2, device=x.device, dtype=x.dtype)
            * (-log_timescale_increment)
        )
        scaled_time = positions.view(1, -1, 1) * inv_timescales.view(1, 1, -1)
        encoding = torch.cat([torch.sin(scaled_time), torch.cos(scaled_time)], dim=2)
        return x + encoding


class MultiHeadedAttentionSANM(nn.Module):

    def __init__(
        self,
        n_head: int,
        in_feat: int,
        n_feat: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.h = n_head
        self.q_proj = nn.Linear(in_feat, n_feat)
        self.k_proj = nn.Linear(in_feat, n_feat)
        self.v_proj = nn.Linear(in_feat, n_feat)
        self.o_proj = nn.Linear(n_feat, n_feat)
        self.attn_dropout_p = float(dropout_rate)
        self.fused_qkv_weight: torch.Tensor | None = None
        self.fused_qkv_bias: torch.Tensor | None = None
        self.fused_qkv_source_pointers: tuple[int, ...] = ()

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_pad_bias: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Returns (attn_out, v) so FSMN can reuse the same value projection.
        b, t, _ = x.size()
        q, k, v = fused_qkv_project(x, self)
        q_h = q.view(b, t, self.h, self.d_k).transpose(1, 2)
        k_h = k.view(b, t, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(b, t, self.h, self.d_k).transpose(1, 2)

        if key_pad_bias is None and mask is not None:
            key_pad_bias = additive_key_pad_mask(mask, q.dtype)
        else:
            pass
        dropout_p = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=key_pad_bias,
            dropout_p=dropout_p,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.h * self.d_k)
        return self.o_proj(out), v


class FunAsrNanoFSMN(nn.Module):

    def __init__(self, size: int, kernel_size: int, dropout_rate: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            size,
            size,
            kernel_size,
            stride=1,
            padding=0,
            groups=size,
            bias=False,
        )
        left_padding = (kernel_size - 1) // 2
        right_padding = kernel_size - 1 - left_padding
        self.pad = nn.ConstantPad1d((left_padding, right_padding), 0.0)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self, value_states: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # note (guozhihao): zero pad frames before/after the depthwise conv so
        # kernel_size windows cannot leak padded values into valid frames.
        value_states = apply_time_mask(value_states, mask)
        hidden_states = self.conv(self.pad(value_states.transpose(1, 2)))
        hidden_states = hidden_states.transpose(1, 2) + value_states
        hidden_states = self.dropout(hidden_states)
        return apply_time_mask(hidden_states, mask)


class FunAsrNanoMLP(nn.Module):
    def __init__(self, size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, size)


class EncoderLayerSANM(nn.Module):

    def __init__(
        self,
        in_size: int,
        size: int,
        attention_heads: int,
        linear_units: int,
        kernel_size: int,
        dropout_rate: float,
        attention_dropout_rate: float,
        activation_dropout_rate: float,
        activation_function: str,
        layer_norm_eps: float = 1e-5,
        add_norm: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadedAttentionSANM(
            attention_heads, in_size, size, attention_dropout_rate
        )
        self.input_layernorm = nn.LayerNorm(in_size, eps=layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(size, eps=layer_norm_eps)
        self.mlp = FunAsrNanoMLP(size, linear_units)
        self.self_attn.fsmn = FunAsrNanoFSMN(size, kernel_size, attention_dropout_rate)
        self.final_layernorm = (
            nn.LayerNorm(size, eps=layer_norm_eps) if add_norm else nn.Identity()
        )
        self.dropout = nn.Dropout(dropout_rate)
        self.activation_dropout = nn.Dropout(activation_dropout_rate)
        self.activation = ACT2FN[activation_function]
        self.in_size = in_size
        self.size = size

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_pad_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        # note (guozhihao): attn returns v so FSMN does not recompute v_proj.
        attn_out, value_states = self.self_attn(x, mask, key_pad_bias)
        x = self.dropout(attn_out + self.self_attn.fsmn(value_states, mask))
        if self.in_size == self.size:
            x = residual + x
        else:
            pass
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.activation_dropout(self.activation(self.mlp.fc1(x)))
        x = residual + self.dropout(self.mlp.fc2(x))
        if x.dtype == torch.float16:
            clamp_value = torch.finfo(x.dtype).max - 1000
            x = torch.clamp(x, min=-clamp_value, max=clamp_value)
        else:
            pass
        # note (jagdish): pad frames reach valid ones only through the FSMN input, which it masks, and the attention keys, which key_pad_bias masks; the encoder zeroes them once after its last layer.
        return self.final_layernorm(x)


class FunAsrNanoAudioEncoder(nn.Module):

    def __init__(
        self,
        input_size: int = 560,
        output_size: int = 512,
        attention_heads: int = 4,
        linear_units: int = 2048,
        num_blocks: int = 50,
        tp_blocks: int = 20,
        kernel_size: int = 11,
        dropout_rate: float = 0.1,
        attention_dropout_rate: float = 0.1,
        activation_dropout_rate: float = 0.1,
        activation_function: str = "relu",
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self._output_size = output_size  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        self.embed = SinusoidalPositionEncoder()

        if num_blocks < 1 or tp_blocks < 0:
            raise ValueError(
                "Fun-ASR requires positive transcription blocks and nonnegative timestamp blocks"
            )
        else:
            pass

        def make_layer(index: int) -> EncoderLayerSANM:
            return EncoderLayerSANM(
                input_size if index == 0 else output_size,
                output_size,
                attention_heads,
                linear_units,
                kernel_size,
                dropout_rate,
                attention_dropout_rate,
                activation_dropout_rate,
                activation_function,
                layer_norm_eps,
                index in {num_blocks - 1, num_blocks + tp_blocks - 1},
            )

        self.layers = nn.ModuleList(
            [make_layer(i) for i in range(num_blocks + tp_blocks)]
        )

    def output_size(self) -> int:
        return (
            self._output_size
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken

    def forward(
        self, xs: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        xs = xs * (
            self._output_size**0.5
        )  # noqa: leading-underscore  # upstream spelling, or the public name is already taken
        xs = self.embed(xs)
        key_pad_bias = None if mask is None else additive_key_pad_mask(mask, xs.dtype)
        for layer in self.layers:
            xs = layer(xs, mask, key_pad_bias)
        return apply_time_mask(xs, mask)


class MultiHeadedAttention(nn.Module):

    def __init__(
        self,
        n_head: int,
        n_feat: int,
        dropout_rate: float,
    ) -> None:
        super().__init__()
        assert n_feat % n_head == 0
        self.d_k = n_feat // n_head
        self.h = n_head
        self.q_proj = nn.Linear(n_feat, n_feat)
        self.k_proj = nn.Linear(n_feat, n_feat)
        self.v_proj = nn.Linear(n_feat, n_feat)
        self.o_proj = nn.Linear(n_feat, n_feat)
        self.attn_dropout_p = float(dropout_rate)
        self.fused_qkv_weight: torch.Tensor | None = None
        self.fused_qkv_bias: torch.Tensor | None = None
        self.fused_qkv_source_pointers: tuple[int, ...] = ()

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_pad_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, t, _ = x.size()
        q, k, v = fused_qkv_project(x, self)
        q_h = q.view(b, t, self.h, self.d_k).transpose(1, 2)
        k_h = k.view(b, t, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(b, t, self.h, self.d_k).transpose(1, 2)

        if key_pad_bias is None and mask is not None:
            key_pad_bias = additive_key_pad_mask(mask, q.dtype)
        else:
            pass
        dropout_p = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=key_pad_bias,
            dropout_p=dropout_p,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(b, t, self.h * self.d_k)
        return self.o_proj(out)


class AdaptorEncoderLayer(nn.Module):

    def __init__(
        self,
        size: int,
        self_attn: MultiHeadedAttention,
        feed_forward_dim: int,
        dropout_rate: float,
        activation_function: str,
        layer_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.self_attn = self_attn
        self.input_layernorm = nn.LayerNorm(size, eps=layer_norm_eps)
        self.post_attention_layernorm = nn.LayerNorm(size, eps=layer_norm_eps)
        self.mlp = FunAsrNanoMLP(size, feed_forward_dim)
        self.activation = ACT2FN[activation_function]
        self.dropout = nn.Dropout(dropout_rate)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        key_pad_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        x = residual + self.dropout(self.self_attn(x, mask, key_pad_bias))
        x = apply_time_mask(x, mask)
        residual = x
        x = self.post_attention_layernorm(x)
        x = residual + self.dropout(self.mlp.fc2(self.activation(self.mlp.fc1(x))))
        return apply_time_mask(x, mask)


class FunAsrNanoAdaptor(nn.Module):

    def __init__(
        self,
        encoder_dim: int = 512,
        llm_dim: int = 1024,
        ffn_dim: int = 2048,
        num_layers: int = 2,
        attention_heads: int = 8,
        dropout_rate: float = 0.0,
        activation_function: str = "relu",
        intermediate_size: int | None = None,
        layer_norm_eps: float = 1e-5,
        projector_activation_function: str | None = None,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.llm_dim = llm_dim
        self.linear_1 = nn.Linear(encoder_dim, ffn_dim)
        self.act = ACT2FN[projector_activation_function or activation_function]
        self.linear_2 = nn.Linear(ffn_dim, llm_dim)

        ffn_hidden = (
            intermediate_size if intermediate_size is not None else llm_dim // 4
        )
        self.layers = nn.ModuleList(
            [
                AdaptorEncoderLayer(
                    llm_dim,
                    MultiHeadedAttention(attention_heads, llm_dim, dropout_rate),
                    ffn_hidden,
                    dropout_rate,
                    activation_function,
                    layer_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self, x: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        x = apply_time_mask(x, mask)
        key_pad_bias = None if mask is None else additive_key_pad_mask(mask, x.dtype)
        for block in self.layers:
            x = block(x, mask, key_pad_bias)
        return x


class FunAsrNanoForConditionalGeneration(nn.Module):

    default_bitsandbytes_target_modules = [
        ".gate_proj.",
        ".down_proj.",
        ".up_proj.",
        ".q_proj.",
        ".k_proj.",
        ".v_proj.",
        ".o_proj.",
    ]
    bitsandbytes_stacked_params_mapping = {
        "q_proj": ("qkv_proj", 0),
        "k_proj": ("qkv_proj", 1),
        "v_proj": ("qkv_proj", 2),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: FunAsrNanoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        enc_cfg = config.audio_config
        adaptor_cfg = config.adaptor_config

        self.audio_tower = FunAsrNanoAudioEncoder(
            input_size=enc_cfg.input_size,
            output_size=enc_cfg.hidden_size,
            attention_heads=enc_cfg.num_attention_heads,
            linear_units=enc_cfg.intermediate_size,
            num_blocks=enc_cfg.num_hidden_layers
            - enc_cfg.num_timestamp_prediction_layers,
            tp_blocks=enc_cfg.num_timestamp_prediction_layers,
            kernel_size=enc_cfg.fsmn_kernel_size,
            dropout_rate=enc_cfg.hidden_dropout,
            attention_dropout_rate=enc_cfg.attention_dropout,
            activation_dropout_rate=enc_cfg.activation_dropout,
            activation_function=enc_cfg.hidden_act,
            layer_norm_eps=enc_cfg.layer_norm_eps,
        )
        self.multi_modal_projector = FunAsrNanoAdaptor(
            encoder_dim=enc_cfg.hidden_size,
            llm_dim=config.text_config.hidden_size,
            ffn_dim=adaptor_cfg.projector_hidden_size,
            num_layers=adaptor_cfg.num_hidden_layers,
            attention_heads=adaptor_cfg.num_attention_heads,
            dropout_rate=adaptor_cfg.hidden_dropout,
            activation_function=adaptor_cfg.hidden_act,
            intermediate_size=adaptor_cfg.intermediate_size,
            layer_norm_eps=adaptor_cfg.layer_norm_eps,
            projector_activation_function=adaptor_cfg.projector_hidden_act,
        )
        self.language_model = Qwen3ForCausalLM(
            config.text_config,
            quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        self.pattern = MultiModalityDataPaddingPatternMultimodalTokens()

    def get_input_embeddings(self) -> VocabParallelEmbedding:
        return self.language_model.get_input_embeddings()

    @property
    def lm_head(self) -> VocabParallelEmbedding:
        return self.language_model.lm_head

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        self.language_model.set_dflash_layers_to_capture(layer_ids)

    def pad_input_ids(self, input_ids: List[int], mm_inputs: MultimodalInputs):
        return self.pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_audio_feature(self, items: List[MultimodalDataItem]) -> torch.Tensor:
        # note (guozhihao): pad+mask batch-encode to [sum_tokens, llm_dim] in order.
        if not items:
            raise ValueError(
                "Fun-ASR get_audio_feature requires at least one audio item"
            )
        else:
            pass
        device = next(self.audio_tower.parameters()).device
        dtype = next(self.audio_tower.parameters()).dtype

        feats: List[torch.Tensor] = []
        lengths: List[int] = []
        for item in items:
            if item.feature is None:
                raise ValueError(
                    "Fun-ASR audio item is missing feature (input_features); "
                    "cannot encode"
                )
            else:
                pass
            feature = item.feature
            if feature.ndim != 3 or feature.shape[0] != 1:
                raise ValueError(
                    "Fun-ASR expects item.feature shaped [1, input_size, T], "
                    f"got {tuple(feature.shape)}"
                )
            else:
                pass
            mask = getattr(item, "feature_attention_mask", None)
            if mask is not None:
                valid = int(mask.sum().item())
            else:
                valid = int(feature.shape[-1])
            valid = max(valid, 1)
            feats.append(feature[:, :, :valid])
            lengths.append(valid)

        batch_size = len(feats)
        feat_dim = feats[0].shape[1]
        t_max = max(lengths)
        batched = feats[0].new_zeros(batch_size, feat_dim, t_max)
        for i, (feat, length) in enumerate(zip(feats, lengths)):
            batched[i, :, :length] = feat[0, :, :length]

        xs = (
            batched.permute(0, 2, 1)
            .contiguous()
            .to(device=device, dtype=dtype, non_blocking=True)
        )

        adp_out: Optional[torch.Tensor] = None
        graph_runner = getattr(self, "encoder_cuda_graph_runner", None)
        if graph_runner is not None:
            # Bucketed capture/replay; always masked. Returns None when no
            # bucket fits (falls through to the eager path below).
            adp_out = graph_runner.run(xs, lengths)
        else:
            pass

        if adp_out is None:
            # note (guozhihao): skip masking for the common B=1 unpadded path
            # so it stays numerically equivalent to the unmasked encoder
            # forward.
            if batch_size == 1 and lengths[0] == t_max:
                sanm_mask: Optional[torch.Tensor] = None
            else:
                ilens = torch.tensor(lengths, device=device, dtype=torch.long)
                sanm_mask = sanm_mask_from_lengths(
                    ilens, t_max, dtype=xs.dtype, device=device
                )

            enc_out = self.audio_tower(xs, sanm_mask)
            adp_out = self.multi_modal_projector(enc_out, sanm_mask)
        else:
            pass

        embeddings: List[torch.Tensor] = []
        for b, length in enumerate(lengths):
            num_tokens = fun_asr_low_frame_rate_length(length)
            embeddings.append(adp_out[b, :num_tokens, :])
        return torch.cat(embeddings, dim=0)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        **kwargs: object,
    ) -> torch.Tensor:
        hidden_states = general_mm_embed_routine(
            input_ids=input_ids,
            forward_batch=forward_batch,
            language_model=self.language_model,
            data_embedding_funcs={
                Modality.AUDIO: self.get_audio_feature,
            },
            positions=positions,
        )
        return hidden_states

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):

        # Qwen3 LLM: q/k/v → qkv_proj, gate/up → gate_up_proj (sglang stacked).
        llm_stacked_params = [
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        params_dict = dict(self.named_parameters(remove_duplicate=False))

        for name, loaded_weight in weights:
            checkpoint_name = name
            if "rotary_emb.inv_freq" in name:
                continue
            else:
                pass
            if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
                continue
            else:
                pass

            if getattr(self.config.text_config, "tie_word_embeddings", False) and (
                name == "lm_head.weight" or name.endswith(".lm_head.weight")
            ):
                continue
            else:
                pass

            strict_multimodal = False
            if name.startswith("model.audio_tower."):
                name = name.replace("model.", "", 1)
                is_llm = False
                strict_multimodal = True
            elif name.startswith("model.multi_modal_projector."):
                name = name.replace("model.", "", 1)
                is_llm = False
                strict_multimodal = True
            elif name.startswith("model.language_model."):
                name = name.replace("model.language_model.", "language_model.model.", 1)
                is_llm = True
            elif name == "lm_head.weight":
                name = "language_model.lm_head.weight"
                is_llm = True
            else:
                is_llm = False

            if is_llm:
                stacked = False
                for param_name, weight_name, shard_id in llm_stacked_params:
                    if weight_name not in name:
                        continue
                    else:
                        pass
                    name_tmp = name.replace(weight_name, param_name)
                    if name_tmp.endswith(".bias") and name_tmp not in params_dict:
                        continue
                    else:
                        pass
                    if name_tmp not in params_dict:
                        continue
                    else:
                        pass
                    param = params_dict[name_tmp]
                    weight_loader = param.weight_loader
                    weight_loader(param, loaded_weight, shard_id)
                    stacked = True
                    break
                if stacked:
                    continue
                else:
                    pass
            else:
                pass

            if (
                name.endswith(".bias")
                and name not in params_dict
                and not strict_multimodal
            ):
                continue
            else:
                pass
            if name not in params_dict:
                if strict_multimodal:
                    raise ValueError(
                        f"Fun-ASR checkpoint weight {checkpoint_name} has no matching "
                        f"model parameter ({name})"
                    )
                else:
                    pass
                continue
            else:
                pass
            param = params_dict[name]
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, loaded_weight)


EntryClass = FunAsrNanoForConditionalGeneration
