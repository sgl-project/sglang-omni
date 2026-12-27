# SPDX-License-Identifier: Apache-2.0
"""Nemotron-H's Mamba2 mixer on Intel CPU."""

from __future__ import annotations

from itertools import accumulate

import torch
from sgl_kernel.mamba import causal_conv1d_fn_cpu, causal_conv1d_update_cpu
from sglang.srt.layers.attention.hybrid_linear_attn_backend import Mamba2AttnBackend
from sglang.srt.layers.attention.mamba.mamba import MambaMixer2
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# Bounds the pairwise position tensor of a long prefill; the state carries across chunks.
SCAN_CHUNK_TOKENS = 128


def scan_state_space(
    *,
    inputs: torch.Tensor,
    time_steps: torch.Tensor,
    input_projection: torch.Tensor,
    output_projection: torch.Tensor,
    decay_rates: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Run one sequence through the recurrence, advancing state in place.

    Shapes: inputs [tokens, heads, head_dim], time_steps [tokens, heads], projections [tokens, heads, state_dim], decay_rates [heads], state [heads, head_dim, state_dim].
    """
    if inputs.shape[0] == 1:
        # One token needs no pairwise terms, and every live frame takes this path in each layer.
        state.mul_((time_steps[0] * decay_rates).exp()[:, None, None])
        state.baddbmm_(
            (inputs[0] * time_steps[0, :, None])[:, :, None],
            input_projection[0, :, None, :],
        )
        return (state @ output_projection[0, :, :, None]).squeeze(-1)[None]
    else:
        pass
    output_chunks: list[torch.Tensor] = []
    for start in range(0, inputs.shape[0], SCAN_CHUNK_TOKENS):
        chunk = slice(start, start + SCAN_CHUNK_TOKENS)
        chunk_inputs = inputs[chunk].transpose(0, 1)
        chunk_time_steps = time_steps[chunk].T
        chunk_input_projection = input_projection[chunk].transpose(0, 1)
        chunk_output_projection = output_projection[chunk].transpose(0, 1)
        log_decay = (chunk_time_steps * decay_rates[:, None]).cumsum(-1)

        pairwise_decay = (log_decay[:, :, None] - log_decay[:, None, :]).exp().tril()
        pairwise_projection = chunk_output_projection @ chunk_input_projection.mT
        token_weights = (
            pairwise_decay * pairwise_projection * chunk_time_steps[:, None, :]
        )
        carried_outputs = (chunk_output_projection @ state.mT) * log_decay.exp()[
            :, :, None
        ]
        outputs = token_weights @ chunk_inputs + carried_outputs
        output_chunks.append(outputs.transpose(0, 1))

        input_weights = pairwise_decay[:, -1] * chunk_time_steps
        state.mul_(log_decay[:, -1].exp()[:, None, None])
        state.baddbmm_(
            (chunk_inputs * input_weights[:, :, None]).mT, chunk_input_projection
        )
    return torch.cat(output_chunks)


class VoiceChatCPUMamba2Backend(Mamba2AttnBackend):
    """SGLang's AMX convolution followed by a PyTorch state-space scan."""

    def forward(
        self,
        mixer: MambaMixer2,
        hidden_states: torch.Tensor,
        output: torch.Tensor | None,
        layer_id: int,
        forward_batch: ForwardBatch,
        mup_vector: torch.Tensor | None = None,
        use_triton_causal_conv: bool = False,
    ) -> torch.Tensor:
        assert output is None and mup_vector is None
        assert (
            forward_batch.mamba_track_mask is None
        ), "VoiceChat on CPU does not checkpoint Mamba state"
        metadata = self.forward_metadata
        layer_cache = self.state_layer_cache(layer_id)
        convolution_state, scan_state = layer_cache.conv[0], layer_cache.temporal
        state_slots = metadata.mamba_cache_indices

        projected, _ = mixer.in_proj(hidden_states)
        gate, convolution_input, time_steps = projected.split(
            [mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1
        )
        convolution_input = convolution_input.contiguous()
        convolution_bias = mixer.conv1d.bias.to(convolution_input.dtype)
        if metadata.num_decodes == 0:
            has_initial_states = metadata.mixed_metadata.has_initial_states
            sequence_lengths = metadata.mixed_metadata.extend_seq_lens_cpu
            # SGLang 1.0.0's variable-length convolution ignores the saved state, so a continued sequence replays the inputs it holds.
            replayed_lengths = [
                convolution_state.shape[-1] if continued else 0
                for continued in has_initial_states.tolist()
            ]
            replayed_inputs = [
                torch.cat([convolution_state[slot].T[:replayed], inputs])
                for slot, replayed, inputs in zip(
                    state_slots.tolist(),
                    replayed_lengths,
                    convolution_input.split(sequence_lengths),
                    strict=True,
                )
            ]
            convolution_lengths = [len(inputs) for inputs in replayed_inputs]
            replayed_outputs = causal_conv1d_fn_cpu(
                torch.cat(replayed_inputs).T,
                mixer.conv1d.weight,
                convolution_bias,
                mixer.activation,
                convolution_state,
                has_initial_states,
                state_slots,
                torch.tensor([0, *accumulate(convolution_lengths)], dtype=torch.int32),
                convolution_lengths,
            ).T
            convolved = torch.cat(
                [
                    outputs[replayed:]
                    for outputs, replayed in zip(
                        replayed_outputs.split(convolution_lengths),
                        replayed_lengths,
                        strict=True,
                    )
                ]
            )
            scan_state[state_slots[~has_initial_states]] = 0
        else:
            assert metadata.num_prefills == 0
            sequence_lengths = [1] * metadata.num_decodes
            convolved = causal_conv1d_update_cpu(
                convolution_input,
                convolution_state,
                mixer.conv1d.weight,
                convolution_bias,
                mixer.activation,
                state_slots,
            )

        scan_inputs, input_projection, output_projection = convolved.float().split(
            [
                mixer.intermediate_size,
                mixer.groups_ssm_state_size,
                mixer.groups_ssm_state_size,
            ],
            dim=-1,
        )
        scan_inputs = scan_inputs.unflatten(-1, (mixer.num_heads, mixer.head_dim))
        heads_per_group = mixer.num_heads // mixer.n_groups
        input_projection, output_projection = (
            projection.unflatten(
                -1, (mixer.n_groups, mixer.ssm_state_size)
            ).repeat_interleave(heads_per_group, dim=1)
            for projection in (input_projection, output_projection)
        )
        time_steps = torch.nn.functional.softplus(time_steps.float() + mixer.dt_bias)
        scanned = torch.cat(
            [
                scan_state_space(
                    inputs=sequence_inputs,
                    time_steps=sequence_time_steps,
                    input_projection=sequence_input_projection,
                    output_projection=sequence_output_projection,
                    decay_rates=mixer.A,
                    state=scan_state[slot],
                )
                for slot, sequence_inputs, sequence_time_steps, sequence_input_projection, sequence_output_projection in zip(
                    state_slots.tolist(),
                    scan_inputs.split(sequence_lengths),
                    time_steps.split(sequence_lengths),
                    input_projection.split(sequence_lengths),
                    output_projection.split(sequence_lengths),
                    strict=True,
                )
            ]
        )
        mixed = scanned + scan_inputs * mixer.D[:, None]
        normalized = mixer.norm(mixed.flatten(1).to(hidden_states.dtype), gate)
        return mixer.out_proj(normalized)[0]
