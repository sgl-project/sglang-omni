# SPDX-License-Identifier: Apache-2.0
"""Opt-in shared reference-prefix decode attention for FlashInfer AR models.

Requests that share a voice/reference prefix (same radix-cache ``extra_key``
and matching leading ``origin_input_ids``) share one set of KV pages in the
radix cache, yet plain FlashInfer decode still reads those pages once per
request on every decode step.

With ``SGLANG_OMNI_SHARED_PREFIX_DECODE=<R>`` (where ``R`` is the expected
shared prefix length in prompt tokens), captured decode buckets that pass
``bucket_pays(B, R)`` compute attention in two parts and merge them by
log-sum-exp (``flashinfer.cascade.merge_state``):

* shared part: every query of the bucket attends once against a single copy of
  the group's common prefix via ``BatchPrefillWithPagedKVCacheWrapper``
  (non-causal);
* own part: each request attends against its suffix KV after that prefix via
  the existing decode wrapper planned with ``kv_start_idx``.

Rows outside the chosen group receive ``shared_lse = -inf``, leaving their
plain decode output unchanged. Grouping runs on the host before each decode
forward from request metadata the scheduler already holds, with zero device
synchronization.
"""

from __future__ import annotations

import functools
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

SHARED_PREFIX_DECODE_ENV = "SGLANG_OMNI_SHARED_PREFIX_DECODE"
# H20 whole-step fit (36-layer AR, CUDA graphs, shared voice reference,
# b=64..512, R^2=0.95): shared minus plain decode step =
# FIXED_OVERHEAD_MS - SAVING_MS_PER_ROW_TOKEN * b * R.
SAVING_MS_PER_ROW_TOKEN = 1.726e-5
FIXED_OVERHEAD_MS = 1.53
# Kernel check (60 configs, 36 layers, graph replay): plain decode pays
# PLAIN_MS_PER_ROW_TOKEN per shared token a row reads; the shared part pays
# SHARED_MS_PER_ROW_TOKEN per bucket row and prefix token, members or not.
PLAIN_MS_PER_ROW_TOKEN = 3.34e-5
SHARED_MS_PER_ROW_TOKEN = 1.10e-5
MAX_CACHED_ENTRIES = 4096


def shared_prefix_tokens(environment: Mapping[str, str] | None = None) -> int:
    """Expected shared prefix length in prompt tokens; 0 keeps plain decode."""
    env = os.environ if environment is None else environment
    value = env.get(SHARED_PREFIX_DECODE_ENV, "0").strip() or "0"
    if not value.isdigit():
        raise ValueError(
            f"{SHARED_PREFIX_DECODE_ENV} must be 0 or the expected shared prefix "
            f"length in tokens, got {value!r}"
        )
    else:
        return int(value)


def bucket_pays(
    batch: int,
    prefix_tokens: int,
    *,
    saving_ms_per_row_token: float = SAVING_MS_PER_ROW_TOKEN,
    fixed_overhead_ms: float = FIXED_OVERHEAD_MS,
) -> bool:
    """Return whether a bucket whose rows share ``prefix_tokens`` saves time."""
    return saving_ms_per_row_token * batch * prefix_tokens > fixed_overhead_ms


def group_pays(
    members: int,
    batch: int,
    *,
    plain_ms_per_row_token: float = PLAIN_MS_PER_ROW_TOKEN,
    shared_ms_per_row_token: float = SHARED_MS_PER_ROW_TOKEN,
) -> bool:
    """Return whether the group's saved reads beat the masked one-token part."""
    return plain_ms_per_row_token * members > shared_ms_per_row_token * batch


@dataclass(frozen=True)
class SharedPrefixPlan:
    """One group of batch rows whose first ``prefix_len`` KV entries are identical."""

    leader_pool_idx: int
    prefix_len: int
    member_rows: tuple[int, ...]


def trim_lru(cache: OrderedDict, limit: int) -> None:
    while len(cache) > limit:
        cache.popitem(last=False)


class SharedPrefixPlanner:
    """Pick the group whose shared prefix saves the most KV reads in a batch.

    Requests with equal ``extra_key`` and equal leading ``origin_input_ids``
    have identical KV for those tokens. Each request's common length with the
    first prompt seen for its key is cached once; a group's prefix is the
    minimum over its members, and its saving is ``(members - 1) * prefix_len``.
    """

    def __init__(
        self,
        *,
        min_prefix_tokens: int = 1,
        max_entries: int = MAX_CACHED_ENTRIES,
    ) -> None:
        self.min_prefix_tokens = int(min_prefix_tokens)
        self.max_entries = int(max_entries)
        self.first_prompt: OrderedDict[object, np.ndarray] = OrderedDict()
        self.common_len: OrderedDict[str, tuple[object, int]] = OrderedDict()

    def plan(self, reqs: Sequence[object]) -> SharedPrefixPlan | None:
        groups: dict[object, list[tuple[int, int]]] = {}
        for row, req in enumerate(reqs):
            key, common = self.key_and_common_len(req)
            groups.setdefault(key, []).append((row, common))
        best: tuple[int, int, list[tuple[int, int]]] | None = None
        for members in groups.values():
            if len(members) < 2:
                continue
            else:
                pass
            prefix_len = min(common for _, common in members)
            if prefix_len < self.min_prefix_tokens:
                continue
            else:
                pass
            saving = (len(members) - 1) * prefix_len
            if best is None or saving > best[0]:
                best = (saving, prefix_len, members)
            else:
                pass
        if best is None:
            return None
        else:
            _, prefix_len, members = best
            rows = tuple(row for row, _ in members)
            return SharedPrefixPlan(
                leader_pool_idx=int(reqs[rows[0]].kv.req_pool_idx),
                prefix_len=prefix_len,
                member_rows=rows,
            )

    def key_and_common_len(self, req: object) -> tuple[object, int]:
        cached = self.common_len.get(req.rid)
        if cached is not None:
            self.common_len.move_to_end(req.rid)
            return cached
        else:
            pass
        key = req.extra_key
        tokens = np.asarray(req.origin_input_ids, dtype=np.int64)
        first = self.first_prompt.get(key)
        if first is None:
            first = self.first_prompt[key] = tokens
            trim_lru(self.first_prompt, self.max_entries)
        else:
            self.first_prompt.move_to_end(key)
        n = min(len(tokens), len(first))
        differ = np.flatnonzero(tokens[:n] != first[:n])
        entry = (key, int(differ[0]) if differ.size else n)
        self.common_len[req.rid] = entry
        trim_lru(self.common_len, self.max_entries)
        return entry


def decode_backend(model_runner: object) -> object:
    """Return the active decode attention backend, unwrapping HybridAttnBackend."""
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

    backend = getattr(model_runner, "attn_backend", None)
    if isinstance(backend, HybridAttnBackend):
        return backend.decode_backend
    else:
        return backend


def install(
    model_runner: object,
    *,
    environment: Mapping[str, str] | None = None,
) -> bool:
    """Switch the FlashInfer decode backend to shared-prefix decode before graph capture."""
    tokens = shared_prefix_tokens(environment)
    if not tokens:
        return False
    else:
        pass
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend

    backend = decode_backend(model_runner)
    if type(backend) is not FlashInferAttnBackend:
        raise RuntimeError(
            f"{SHARED_PREFIX_DECODE_ENV} requires the FlashInfer decode backend, "
            f"got {type(backend).__name__}"
        )
    else:
        pass
    if (
        backend.num_wrappers != 1
        or backend.page_size != 1
        or backend.decode_uses_dequant_workspace
        # The shared part reads req_to_token ids as physical KV slots.
        or backend.kv_index_translator.reads_are_translated
    ):
        raise RuntimeError(
            f"{SHARED_PREFIX_DECODE_ENV} supports full attention with page size 1 "
            "and a directly readable KV cache only"
        )
    else:
        pass
    backend.__class__ = shared_prefix_backend_class()
    backend.shared_prefix_plan = None
    backend.shared_prefix_tokens = tokens
    backend.shared_prefix_capture = None
    backend.shared_prefix_wrappers = {}
    return True


class SharedPrefixDecode:
    """Runner-side handle that hands the next decode forward its group plan."""

    def __init__(self, backend: object) -> None:
        self.backend = backend
        self.planner = SharedPrefixPlanner()

    def before_decode(self, reqs: Sequence[object]) -> None:
        self.backend.shared_prefix_plan = self.planner.plan(reqs)


def attach(
    model_runner: object,
    *,
    environment: Mapping[str, str] | None = None,
) -> SharedPrefixDecode | None:
    if not shared_prefix_tokens(environment):
        return None
    else:
        pass
    backend = decode_backend(model_runner)
    if not hasattr(backend, "shared_prefix_plan"):
        raise RuntimeError(
            f"{SHARED_PREFIX_DECODE_ENV} is set but the decode backend was not installed "
            "before graph capture"
        )
    else:
        return SharedPrefixDecode(backend)


@functools.cache
def shared_prefix_backend_class() -> type:
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from flashinfer.cascade import merge_state
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    class SharedPrefixFlashInferAttnBackend(FlashInferAttnBackend):
        def init_cuda_graph_state(self, max_bs, max_num_tokens, kv_indices_buf=None):
            super().init_cuda_graph_state(max_bs, max_num_tokens, kv_indices_buf)
            self.shared_prefix_lens = torch.zeros(
                max_bs, dtype=torch.int64, device="cuda"
            )
            self.shared_prefix_rows = torch.zeros(
                max_bs, dtype=torch.bool, device="cuda"
            )
            self.shared_prefix_kv_indices = torch.zeros(
                self.max_context_len, dtype=torch.int32, device="cuda"
            )

        def init_forward_metadata(self, forward_batch):
            self.shared_prefix_plan = None
            self.shared_prefix_capture = None
            super().init_forward_metadata(forward_batch)

        def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
            plan, self.shared_prefix_plan = self.shared_prefix_plan, None
            self.shared_prefix_capture = None
            super().init_forward_metadata_out_graph(forward_batch, in_capture)
            bs = forward_batch.batch_size
            if (
                not bucket_pays(bs, self.shared_prefix_tokens)
                or not forward_batch.forward_mode.is_decode_or_idle()
            ):
                return
            else:
                pass
            if (
                in_capture
                or forward_batch.seq_lens_cpu is None
                or (plan is not None and not group_pays(len(plan.member_rows), bs))
            ):
                plan = None
            else:
                pass
            wrapper = self.plan_shared_prefix(forward_batch, bs, plan)
            if in_capture:
                self.shared_prefix_capture = (wrapper, self.shared_prefix_rows[:bs])
            else:
                pass

        def plan_shared_prefix(self, forward_batch, bs, plan):
            lens_cpu = torch.zeros(bs, dtype=torch.int64)
            if plan is not None:
                lens_cpu[list(plan.member_rows)] = plan.prefix_len
            else:
                pass
            lens = self.shared_prefix_lens[:bs]
            lens.copy_(lens_cpu, non_blocking=True)
            torch.gt(lens, 0, out=self.shared_prefix_rows[:bs])
            req_to_token = self.req_to_token_pool.req_to_token
            updater = self.indices_updater_decode
            if plan is None:
                # Keep the captured kernel well-defined with a valid 1-token
                # shared part; every row is masked out of it.
                prefix_len = 1
                kv_indices = req_to_token[
                    forward_batch.req_pool_indices[:1], :1
                ].reshape(-1)
            else:
                prefix_len = plan.prefix_len
                kv_indices = req_to_token[plan.leader_pool_idx, :prefix_len]
                own_lens_cpu = forward_batch.seq_lens_cpu[:bs] - lens_cpu
                updater.call_begin_forward(
                    self.decode_cuda_graph_metadata[bs][0],
                    forward_batch.seq_lens[:bs] - lens,
                    int(own_lens_cpu.sum()),
                    self.kv_indptr[0],
                    lens,
                    None,
                    own_lens_cpu,
                    disable_split_kv=self.disable_cuda_graph_kv_split,
                    plan=forward_batch.kv_loc_plan,
                    req_pool_indices=forward_batch.req_pool_indices[:bs],
                )
            wrapper = self.shared_prefix_wrappers.get(bs)
            if wrapper is None:
                wrapper = self.shared_prefix_wrappers[bs] = (
                    BatchPrefillWithPagedKVCacheWrapper(
                        self.workspace_buffer,
                        "NHD",
                        backend=self.prefill_backend,
                        use_cuda_graph=True,
                        qo_indptr_buf=torch.zeros(2, dtype=torch.int32, device="cuda"),
                        paged_kv_indptr_buf=torch.zeros(
                            2, dtype=torch.int32, device="cuda"
                        ),
                        paged_kv_indices_buf=self.shared_prefix_kv_indices,
                        paged_kv_last_page_len_buf=torch.ones(
                            1, dtype=torch.int32, device="cuda"
                        ),
                    )
                )
            else:
                pass
            wrapper.plan(
                torch.tensor([0, bs], dtype=torch.int32),
                torch.tensor([0, prefix_len], dtype=torch.int32),
                kv_indices,
                torch.ones(1, dtype=torch.int32),
                updater.num_qo_heads,
                updater.num_kv_heads,
                updater.head_dim,
                1,
                causal=False,
                q_data_type=updater.q_data_type,
                kv_data_type=updater.data_type,
            )
            return wrapper

        def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
            capture = self.shared_prefix_capture
            if capture is None:
                return super().forward_decode(
                    q, k, v, layer, forward_batch, save_kv_cache
                )
            else:
                pass
            shared_wrapper, rows = capture
            if k is not None and save_kv_cache:
                self.token_to_kv_pool.set_kv_buffer(
                    layer,
                    KVWriteLoc.for_layer(
                        forward_batch,
                        layer,
                        swa_loc=self.forward_metadata.swa_out_cache_loc,
                    ),
                    k,
                    v,
                    *self._kv_write_scales(layer),  # noqa: leading-underscore
                )
            else:
                pass
            kv_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            q = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
            scales = {
                "sm_scale": layer.scaling,
                "logits_soft_cap": layer.logit_cap,
                "k_scale": layer.k_scale_float,
                "v_scale": layer.v_scale_float,
            }
            out, lse = self.forward_metadata.decode_wrappers[0].forward_return_lse(
                q, kv_cache, **scales
            )
            shared_out, shared_lse = shared_wrapper.forward_return_lse(
                q, kv_cache, causal=False, **scales
            )
            shared_lse = shared_lse.masked_fill(~rows[:, None], float("-inf"))
            out, _ = merge_state(out, lse, shared_out, shared_lse)
            return out.view(-1, layer.tp_q_head_num * layer.head_dim)

    return SharedPrefixFlashInferAttnBackend
