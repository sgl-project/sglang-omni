# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Iterable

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
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen3 import Qwen3ForCausalLM
from sglang.srt.multimodal.modality import Modality
from transformers.activations import ACT2FN

from sglang_omni.modules.sanm import (
    MultiHeadedAttentionSANM as MultiHeadedAttentionSANM,
)
from sglang_omni.modules.sanm import SANMEncoder as FunAsrNanoAudioEncoder
from sglang_omni.modules.sanm import SANMFeedForward as FunAsrNanoMLP
from sglang_omni.modules.sanm import (
    SANMMemory,
    additive_key_pad_mask,
    apply_time_mask,
    fused_qkv_project,
    sanm_mask_from_lengths,
)

from .configuration_fun_asr import FunAsrNanoConfig
from .tool_funcs.audio_lengths import fun_asr_low_frame_rate_length

logger = logging.getLogger(__name__)
FunAsrNanoFSMN = SANMMemory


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

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, t, _ = x.size()
        q, k, v = fused_qkv_project(x, self.q_proj, self.k_proj, self.v_proj)
        q_h = q.view(b, t, self.h, self.d_k).transpose(1, 2)
        k_h = k.view(b, t, self.h, self.d_k).transpose(1, 2)
        v_h = v.view(b, t, self.h, self.d_k).transpose(1, 2)

        attn_mask = None if mask is None else additive_key_pad_mask(mask, q.dtype)
        dropout_p = self.attn_dropout_p if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            attn_mask=attn_mask,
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
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        residual = x
        x = self.input_layernorm(x)
        x = residual + self.dropout(self.self_attn(x, mask))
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
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.linear_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        x = apply_time_mask(x, mask)
        for block in self.layers:
            x = block(x, mask)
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
        quant_config: QuantizationConfig | None = None,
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

    def pad_input_ids(self, input_ids: list[int], mm_inputs: MultimodalInputs):
        return self.pattern.pad_input_tokens(input_ids, mm_inputs)

    def get_audio_feature(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        # note (guozhihao): pad+mask batch-encode to [sum_tokens, llm_dim] in order.
        if not items:
            raise ValueError(
                "Fun-ASR get_audio_feature requires at least one audio item"
            )
        else:
            pass
        device = next(self.audio_tower.parameters()).device
        dtype = next(self.audio_tower.parameters()).dtype

        feats: list[torch.Tensor] = []
        lengths: list[int] = []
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

        adp_out: torch.Tensor | None = None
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
                sanm_mask: torch.Tensor | None = None
            else:
                ilens = torch.tensor(lengths, device=device, dtype=torch.long)
                sanm_mask = sanm_mask_from_lengths(
                    ilens, t_max, dtype=xs.dtype, device=device
                )

            enc_out = self.audio_tower(xs, sanm_mask)
            adp_out = self.multi_modal_projector(enc_out, sanm_mask)
        else:
            pass

        embeddings: list[torch.Tensor] = []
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

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):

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
