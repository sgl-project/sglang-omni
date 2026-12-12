# SPDX-License-Identifier: Apache-2.0
"""Instance-local Mamba2 backend for Ascend Nemotron Transcribe."""

from dataclasses import replace

import torch
from sgl_kernel_npu.mamba.causal_conv1d import causal_conv1d_fn_npu
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendHybridLinearAttnBackend,
    AscendMamba2AttnBackend,
)
from sglang.srt.layers.attention.hybrid_linear_attn_backend import Mamba2AttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import Mamba2Metadata

from sglang_omni.models.nemotron_transcribe.ascend_mamba_ssd import scan_packed_prefill


def native_conv_cache(layer_cache, channels, window):
    history = layer_cache.conv[0]
    if history.shape[-2:] == (window, channels) and history.stride(-1) == 1:
        return replace(layer_cache, conv=[history.transpose(-1, -2)])
    elif history.shape[-2:] == (channels, window) and history.stride(-2) == 1:
        return layer_cache
    else:
        raise RuntimeError(
            f"Unexpected Ascend Mamba2 convolution cache layout: "
            f"shape={history.shape}, stride={history.stride()}"
        )


class NemotronTranscribeAscendMamba2(AscendMamba2AttnBackend, Mamba2AttnBackend):
    """Use the runner's Ascend graph tables and SGLang's Mamba2 metadata."""

    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        metadata = self.forward_metadata
        mixed = metadata.mixed_metadata
        if metadata.num_prefills and mixed.extend_seq_lens_cpu is None:
            # Resolve lengths once per prefill batch, before any mixer runs.
            # Decode graph preparation uses init_forward_metadata_out_graph.
            lengths = metadata.query_start_loc[: metadata.num_prefills + 1].cpu()
            metadata.mixed_metadata = replace(
                mixed, extend_seq_lens_cpu=lengths.diff().tolist()
            )
        else:
            pass

    def forward(
        self,
        mixer,
        hidden_states,
        output,
        layer_id,
        forward_batch,
        mup_vector=None,
        use_triton_causal_conv=False,
    ):
        metadata = self.forward_metadata
        assert isinstance(metadata, Mamba2Metadata)
        if metadata.is_target_verify or forward_batch.mamba_track_mask is not None:
            raise RuntimeError(
                "Ascend Transcribe requires ordinary decoding and no radix cache"
            )
        else:
            layer_cache = native_conv_cache(
                self.state_layer_cache(layer_id),
                mixer.conv1d.weight.size(0),
                mixer.conv1d.weight.size(-1) - 1,
            )
        if metadata.num_prefills == 0:
            result, _, _ = mixer(
                hidden_states=hidden_states,
                output=output,
                layer_cache=layer_cache,
                metadata=metadata,
                mup_vector=mup_vector,
                use_triton_causal_conv=False,
            )
            return result
        else:
            num_prefill_tokens = metadata.num_prefill_tokens
            assert hidden_states.shape[0] >= num_prefill_tokens + metadata.num_decodes
            result = self.prefill(
                mixer,
                hidden_states[:num_prefill_tokens],
                layer_cache,
                metadata,
                mup_vector,
            )
            if hidden_states.shape[0] > num_prefill_tokens:
                # The original mixer owns ordinary single-step updates, including the
                # selective-state-update kernel and post-projection.
                decode_meta = replace(
                    metadata,
                    num_prefills=0,
                    num_prefill_tokens=0,
                    mamba_cache_indices=metadata.mamba_cache_indices[
                        metadata.num_prefills :
                    ],
                    mixed_metadata=None,
                )
                decoded, _, _ = mixer(
                    hidden_states=hidden_states[num_prefill_tokens:],
                    layer_cache=layer_cache,
                    metadata=decode_meta,
                    mup_vector=mup_vector,
                    use_triton_causal_conv=False,
                )
                result = torch.cat((result, decoded), dim=0)
            else:
                pass
            if output is not None:
                output[: result.shape[0]].copy_(result)
            else:
                pass
            return result

    @staticmethod
    def prefill(mixer, hidden_states, layer_cache, metadata, mup_vector):
        mixed = metadata.mixed_metadata
        assert mixed is not None and mixed.extend_seq_lens_cpu is not None
        num_requests = metadata.num_prefills
        token_count = metadata.num_prefill_tokens
        heads = mixer.num_heads // mixer.tp_size
        groups = mixer.n_groups // mixer.tp_size
        inner = mixer.intermediate_size // mixer.tp_size
        group_states = mixer.groups_ssm_state_size // mixer.tp_size

        projected, _ = mixer.in_proj(hidden_states)
        projected = projected * mup_vector if mup_vector is not None else projected
        gate, xbc, dt = projected.split(
            (inner, mixer.conv_dim // mixer.tp_size, heads), dim=-1
        )
        slots = metadata.mamba_cache_indices[:num_requests]
        boundaries = metadata.query_start_loc[: num_requests + 1]
        has_state = mixed.has_initial_states[:num_requests]
        xbc = causal_conv1d_fn_npu(
            xbc.transpose(0, 1),
            mixer.conv1d.weight.squeeze(1),
            mixer.conv1d.bias,
            activation=mixer.activation,
            conv_states=layer_cache.conv[0],
            has_initial_state=has_state,
            cache_indices=slots,
            query_start_loc=boundaries,
            seq_lens_cpu=mixed.extend_seq_lens_cpu,
        ).transpose(0, 1)[:token_count]
        x, b, c = xbc.split((inner, group_states, group_states), dim=-1)
        temporal = layer_cache.temporal
        initial = (
            torch.where(has_state[:, None, None, None], temporal[slots], 0)
            if mixed.prep_initial_states
            else None
        )
        scan, final = scan_packed_prefill(
            x.unflatten(-1, (heads, mixer.head_dim)),
            dt,
            mixer.A,
            b.unflatten(-1, (groups, mixer.ssm_state_size)),
            c.unflatten(-1, (groups, mixer.ssm_state_size)),
            d=mixer.D,
            dt_bias=mixer.dt_bias,
            chunk_size=mixed.chunk_size,
            seq_idx=mixed.seq_idx,
            cu_seqlens=boundaries,
            lengths=mixed.extend_seq_lens_cpu,
            initial_states=initial,
            state_dtype=temporal.dtype,
        )
        temporal[slots] = final.to(temporal.dtype)
        result, _ = mixer.out_proj(mixer.norm(scan.flatten(-2), gate))
        return result


def install_ascend_mamba(model_runner):
    """Replace just this model runner's Mamba backend before graph capture."""
    hybrid = model_runner.attn_backend
    if not isinstance(hybrid, AscendHybridLinearAttnBackend):
        raise RuntimeError(
            "Nemotron Transcribe requires the Ascend hybrid attention backend"
        )
    else:
        old = hybrid.linear_attn_backend
    if isinstance(old, NemotronTranscribeAscendMamba2):
        return
    elif type(old) is not AscendMamba2AttnBackend:
        raise RuntimeError(f"Unexpected Ascend Mamba2 backend: {type(old).__name__}")
    else:
        replacement = NemotronTranscribeAscendMamba2(model_runner)
        replacement.runner_ids = model_runner.runner_ids
        hybrid.linear_attn_backend = replacement
        hybrid.attn_backend_list = [hybrid.full_attn_backend, replacement]
