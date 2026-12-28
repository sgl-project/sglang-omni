# SPDX-License-Identifier: Apache-2.0
"""Triton backend for LLaDA2 image-edit CFG padding."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate

import torch
from sglang.srt import server_args
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_omni.models.llada2_uni.config import TRITON_CFG_ATTENTION_BACKEND


class LLaDA2CFGTritonAttnBackend(TritonAttnBackend):
    """Stock Triton plus eager image-edit CFG left-pad masking, for devices without FlashInfer."""

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata(forward_batch)
        if not forward_batch.forward_mode.is_dllm_extend():
            return
        elif not any(forward_batch.dllm_left_pad_lens_cpu):
            return
        else:
            pass
        cached_pad_lengths = []
        kept_prefix_lengths = []
        local_pad_lengths = []
        for pad_length, prefix_length, query_length in zip(
            forward_batch.dllm_left_pad_lens_cpu,
            forward_batch.extend_prefix_lens_cpu,
            forward_batch.extend_seq_lens_cpu,
            strict=True,
        ):
            cached_pad_lengths.append(min(pad_length, prefix_length))
            kept_prefix_lengths.append(prefix_length - cached_pad_lengths[-1])
            local_pad_lengths.append(
                min(max(pad_length - prefix_length, 0), query_length)
            )
        device = forward_batch.seq_lens.device
        metadata = self.forward_metadata
        kept_prefix_lens = torch.tensor(
            kept_prefix_lengths, dtype=forward_batch.seq_lens.dtype, device=device
        )
        kv_indptr = torch.zeros(
            len(kept_prefix_lengths) + 1, dtype=metadata.kv_indptr.dtype, device=device
        )
        kv_indptr[1:] = torch.cumsum(kept_prefix_lens, dim=0)
        kv_indices = torch.empty(
            sum(kept_prefix_lengths), dtype=metadata.kv_indices.dtype, device=device
        )
        self.runner_ids.pack_read_stream(
            forward_batch.iteration_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=kept_prefix_lens,
            indptr=kv_indptr,
            out=kv_indices,
            kv_start_idx=torch.tensor(
                cached_pad_lengths, dtype=forward_batch.seq_lens.dtype, device=device
            ),
        )
        if not any(local_pad_lengths):
            self.forward_metadata = replace(
                metadata, kv_indptr=kv_indptr, kv_indices=kv_indices
            )
            return
        else:
            pass
        request_masks = []
        for kept_prefix_length, local_pad_length, query_length in zip(
            kept_prefix_lengths,
            local_pad_lengths,
            forward_batch.extend_seq_lens_cpu,
            strict=True,
        ):
            request_mask = torch.ones(
                (query_length, kept_prefix_length + query_length), dtype=torch.bool
            )
            request_mask[
                :, kept_prefix_length : kept_prefix_length + local_pad_length
            ] = False
            pad_indices = torch.arange(local_pad_length)
            request_mask[pad_indices, kept_prefix_length + pad_indices] = True
            request_masks.append(request_mask.flatten())
        mask_indptr = torch.tensor(
            [0, *accumulate(request_mask.numel() for request_mask in request_masks)],
            dtype=torch.int64,
            device=device,
        )
        self.forward_metadata = replace(
            metadata,
            kv_indptr=kv_indptr,
            kv_indices=kv_indices,
            custom_mask=torch.cat(request_masks).to(device),
            mask_indptr=mask_indptr,
        )


def register_llada2_cfg_triton_backend() -> None:
    """Register eager DLLM pad masking on the stock Triton backend."""
    ATTENTION_BACKENDS[TRITON_CFG_ATTENTION_BACKEND] = LLaDA2CFGTritonAttnBackend
    if TRITON_CFG_ATTENTION_BACKEND not in server_args.ATTENTION_BACKEND_CHOICES:
        server_args.add_attention_backend_choices([TRITON_CFG_ATTENTION_BACKEND])
    else:
        pass
