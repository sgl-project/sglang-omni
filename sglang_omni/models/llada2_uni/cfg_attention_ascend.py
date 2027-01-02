# SPDX-License-Identifier: Apache-2.0
"""Ascend backend for LLaDA2 image-edit CFG padding."""

from __future__ import annotations

import types

import torch
from sglang.srt.hardware_backend.npu.attention.ascend_backend import AscendAttnBackend
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner

from sglang_omni.models.llada2_uni.bootstrap import ASCEND_ATTENTION_BACKEND


class LLaDA2CFGAscendAttnBackend(AscendAttnBackend):
    """Stock ascend attention plus image-edit CFG left-pad hiding.

    Both padding sites round a companion's left pad up to a page, and
    overrides._dllm_page_size keeps page_size == block_size for dLLM
    models, so the pad of every branch covers whole pages and the first real
    token always starts a page. Hiding the pad is therefore a page table
    rewrite: drop the leading pad / page_size pages and shorten the KV
    length by the same token count. Eager and graph replay share that rewrite,
    and the graph path additionally trims the live batch's seq_lens (see
    install_cfg_npu_replay_hooks).
    """

    def __init__(self, model_runner: ModelRunner) -> None:
        super().__init__(model_runner)
        self.cfg_replay_batch: ForwardBatch | None = None
        self.cfg_replay_untrimmed_seq_lens_cpu: list[int] | None = None

    def rewrite_page_table(
        self,
        block_tables: torch.Tensor,
        req_pool_indices: list[int],
        seq_lens: list[int],
        left_pad_lens: list[int],
    ) -> None:
        """Start each row's page table at the first real token.

        Left pads are whole pages, so dropping them only shifts the row; any
        page past the real length is zeroed so the row keeps its width while
        exposing no stale page to the kernel.
        """
        page_size = self.page_size
        for row, req_index, seq_len, left_pad in zip(
            block_tables[: len(left_pad_lens)],
            req_pool_indices,
            seq_lens,
            left_pad_lens,
            strict=True,
        ):
            left_pad = int(left_pad)
            if left_pad <= 0:
                continue
            else:
                pass
            real_len = int(seq_len) - left_pad
            row.fill_(0)
            if real_len <= 0:
                # A pad longer than the KV of this batch (a chunk that lies
                # fully inside the pad) hides every page, so the row stays
                # empty and the KV length for it drops to zero.
                continue
            else:
                pass
            num_pages = (real_len + page_size - 1) // page_size
            row[:num_pages].copy_(
                self.req_to_token[
                    int(req_index), left_pad : left_pad + real_len : page_size
                ].to(row.dtype)
                // page_size
            )

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        super().init_forward_metadata(forward_batch)
        if not self.is_dllm_model:
            return
        else:
            pass
        if not forward_batch.forward_mode.is_dllm_extend():
            return
        else:
            pass
        left_pad_lens = getattr(forward_batch, "dllm_left_pad_lens_cpu", None)
        if not left_pad_lens or not any(left_pad_lens):
            return
        else:
            pass

        num_rows = len(left_pad_lens)
        seq_lens = forward_batch.seq_lens_cpu
        if seq_lens is None:
            seq_lens = forward_batch.seq_lens.cpu()
        else:
            pass
        self.rewrite_page_table(
            self.forward_metadata.block_tables,
            forward_batch.req_pool_indices[:num_rows].tolist(),
            seq_lens[:num_rows].tolist(),
            list(left_pad_lens),
        )
        # FIA takes the KV length from the metadata, so trim it next to the page
        # table it now indexes.
        left_pad = torch.tensor(
            left_pad_lens, dtype=self.forward_metadata.seq_lens_cpu_int.dtype
        )
        seq_lens_cpu_int = self.forward_metadata.seq_lens_cpu_int[:num_rows]
        seq_lens_cpu_int -= torch.minimum(left_pad, seq_lens_cpu_int)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ) -> None:
        """Plan graph replay metadata with the CFG left pad excluded."""
        super().init_forward_metadata_out_graph(forward_batch, in_capture)
        if in_capture:
            return
        else:
            pass
        batch = self.cfg_replay_batch
        if batch is None:
            return
        else:
            pass
        left_pad_lens = getattr(batch, "dllm_left_pad_lens_cpu", None)
        if not left_pad_lens or not any(left_pad_lens):
            return
        else:
            pass

        num_rows = len(left_pad_lens)
        # The replay hook trims seq_lens before the runner stages it, so the
        # batch reaching this view already excludes the pad. Use the untrimmed
        # snapshot the hook kept, or the pad would be subtracted twice.
        self.rewrite_page_table(
            self.forward_metadata.block_tables,
            forward_batch.req_pool_indices[:num_rows].tolist(),
            self.cfg_replay_untrimmed_seq_lens_cpu[:num_rows],
            list(left_pad_lens),
        )


def register_llada2_cfg_ascend_backend() -> None:
    """Route the ascend backend to the CFG variant for this algorithm only.

    NPU server-argument resolution pins the attention backend to ascend
    before the model overrides run, so a dedicated registry name can never be
    selected. Wrapping the factory keeps the stock backend for other models.
    """
    stock_factory = ATTENTION_BACKENDS.get(ASCEND_ATTENTION_BACKEND)
    if stock_factory is None:
        raise ValueError("The ascend attention backend is not registered")
    else:
        pass
    if getattr(stock_factory, "_llada2_cfg_wrapped", False):  # noqa: leading-underscore
        return
    else:
        pass

    def _create_backend(runner: ModelRunner) -> AscendAttnBackend:
        if runner.server_args.dllm_algorithm != "LowConfidenceCFG":
            return stock_factory(runner)
        else:
            pass
        if runner.use_mla_backend:
            raise ValueError("LLaDA2 CFG attention does not use an MLA backend")
        else:
            pass
        return LLaDA2CFGAscendAttnBackend(runner)

    _create_backend._llada2_cfg_wrapped = True  # noqa: leading-underscore
    ATTENTION_BACKENDS[ASCEND_ATTENTION_BACKEND] = _create_backend


def install_cfg_npu_replay_hooks(model_runner: ModelRunner) -> None:
    """Make NPU decode-graph replay hide the CFG left pad.

    Ascend FIA receives actual_seq_lengths_kv as a host list that the NPU
    graph runner rebinds from forward_batch.seq_lens on every replay, so a
    companion's pad cannot be dropped by attention metadata alone. Shorten the
    live batch's lengths for the duration of the replay and hand the untrimmed
    batch to the backend for the page-table rewrite.
    """
    runner = getattr(model_runner, "decode_cuda_graph_runner", None)
    if runner is None or getattr(runner, "llada2_cfg_replay_hook", False):
        return
    else:
        pass
    original_execute = runner.execute

    def execute(self, forward_batch, pp_proxy_tensors=None):
        left_pad_lens = getattr(forward_batch, "dllm_left_pad_lens_cpu", None)
        seq_lens = forward_batch.seq_lens
        if (
            not left_pad_lens
            or not any(left_pad_lens)
            or len(left_pad_lens) != seq_lens.numel()
        ):
            return original_execute(forward_batch, pp_proxy_tensors)
        else:
            pass
        backend = self.attn_backend
        if not isinstance(backend, LLaDA2CFGAscendAttnBackend):
            return original_execute(forward_batch, pp_proxy_tensors)
        else:
            pass
        left_pad = torch.tensor(
            left_pad_lens, dtype=seq_lens.dtype, device=seq_lens.device
        )
        backend.cfg_replay_batch = forward_batch
        if forward_batch.needs_forward_metadata_init():
            # Only the re-planning step reads these lengths; the replay fast path
            # must stay free of a device-to-host sync.
            backend.cfg_replay_untrimmed_seq_lens_cpu = seq_lens.cpu().tolist()
        else:
            pass
        applied = torch.minimum(left_pad, seq_lens)
        seq_lens.sub_(applied)
        try:
            return original_execute(forward_batch, pp_proxy_tensors)
        finally:
            seq_lens.add_(applied)
            backend.cfg_replay_batch = None
            backend.cfg_replay_untrimmed_seq_lens_cpu = None

    runner.execute = types.MethodType(execute, runner)
    runner.llada2_cfg_replay_hook = True
    install_inline_graph_update(runner)


class CompletedUpdateFuture:
    def result(self) -> None:
        return None


class InlineUpdateExecutor:
    """Run graph.update inline.

    SGLang hands graph.update to a background thread so it can overlap with
    graph.replay. On Ascend the two calls deadlock once a decode batch holds
    more than a few rows, even with per-stream Host task queues enabled, so the
    CFG decode path runs the update before the replay instead.
    """

    def submit(self, fn, /, *args, **kwargs):
        fn(*args, **kwargs)
        return CompletedUpdateFuture()

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        pass


def install_inline_graph_update(runner) -> None:
    backend = getattr(runner, "backend", None)
    executor = getattr(
        backend, "_update_executor", None
    )  # noqa: leading-underscore - sglang private API
    if executor is None or isinstance(executor, InlineUpdateExecutor):
        return
    else:
        pass
    if hasattr(executor, "shutdown"):
        executor.shutdown(wait=False, cancel_futures=True)
    else:
        pass
    backend._update_executor = (
        InlineUpdateExecutor()
    )  # noqa: leading-underscore - sglang private API
