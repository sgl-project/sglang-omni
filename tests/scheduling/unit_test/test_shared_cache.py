# SPDX-License-Identifier: Apache-2.0
"""Unit tests for cross-device shared-cache kernels, scheduler, and stage adapter."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import pytest
import torch

from sglang_omni.kernels.shared_cache_triton import (
    apply_rope_offset,
    apply_rope_offset_torch,
    causal_prefill_self_lse,
    fused_multi_seg_decode,
    merge_attn_states,
    merge_attn_states_torch,
    segment_attn_lse,
    segment_attn_lse_torch,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheScheduler,
    SharedCacheView,
    SharedCacheWorkerGroup,
    SimpleFuture,
)
from sglang_omni.scheduling.shared_cache_stage import SharedCacheStageRunner


def _get_test_device() -> torch.device:
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu:0")
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# 1. Pure-logic data structure & lifecycle tests
# ---------------------------------------------------------------------------


def test_simple_future_lifecycle():
    fut = SimpleFuture()
    assert not fut.done()
    fut.set_result(42)
    assert fut.done()
    assert fut.result() == 42
    with pytest.raises(RuntimeError):
        fut.set_result(99)

    efut = SimpleFuture()
    err = ValueError("boom")
    efut.set_exception(err)
    assert efut.done()
    assert efut.exception() is err
    with pytest.raises(ValueError, match="boom"):
        efut.result()


def test_shared_cache_block_paged_lifecycle():
    blk = SharedCacheBlock(device=torch.device("cpu"), page_size=16)
    assert blk.num_tokens == 0
    assert blk.num_pages == 0
    assert blk.free_tail == 0
    assert blk.pages_needed(17) == 2

    # First write spans 2 pages: [16..31] and [64..64]
    assigned = blk.append_with_pages([16, 64], list(range(17)))
    assert assigned == list(range(16, 32)) + [64]
    assert blk.num_tokens == 17
    assert blk.num_pages == 2
    assert blk.free_tail == 15

    # Next 15 tokens reuse free_tail with 0 new pages
    assert blk.pages_needed(15) == 0
    assigned2 = blk.append_with_pages([], list(range(100, 115)))
    assert assigned2 == list(range(65, 80))
    assert blk.num_tokens == 32
    assert blk.free_tail == 0

    # Ref count guards against clearing
    blk.retain()
    with pytest.raises(RuntimeError, match="still referenced"):
        blk.clear()
    blk.release()

    # Rollback to earlier snapshot frees only trailing pages
    freed = blk.truncate_to(16, 1)
    assert freed == [64]
    assert blk.num_tokens == 16
    assert blk.num_pages == 1

    all_freed = blk.clear()
    assert all_freed == [16]
    assert blk.num_tokens == 0


def test_shared_cache_view_write_to_req_row():
    b1 = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    b1.append_slots([10, 11], [1, 2])
    b2 = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    b2.append_slots([5, 6, 7], [3, 4, 5])
    view = SharedCacheView([b2, b1])

    assert view.num_tokens == 5
    assert view.flat_slots() == [5, 6, 7, 10, 11]

    req_to_token = torch.full((4, 8), -1, dtype=torch.int32)
    written = view.write_to_req_row(req_to_token, req_idx=2)
    assert written == 5
    assert req_to_token[2, :5].tolist() == [5, 6, 7, 10, 11]
    assert req_to_token[2, 5:].tolist() == [-1, -1, -1]


def test_worker_group_rejects_duplicate_output_block():
    b1 = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    b2 = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    ctx_a = SharedCacheContext(cache_view=[b1, b2], output_block=b2)
    ctx_b = SharedCacheContext(cache_view=[b2, b1], output_block=b2)
    with pytest.raises(ValueError, match="same block in one step"):
        SharedCacheWorkerGroup([ctx_a, ctx_b])


def test_prefill_group_dependency_splitting():
    sched = object.__new__(SharedCacheScheduler)
    sched.future_factory = SimpleFuture
    from collections import deque

    sched._prefill_queue = deque()
    sched._decode_queue = deque()

    b_p = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    b_a = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    b_b = SharedCacheBlock(device=torch.device("cpu"), page_size=1)

    # b_a and b_b both read b_p -> can share one prefill batch
    sched.submit_prefill([1, 2], write_to=b_a, cache_view=[b_p])
    sched.submit_prefill([3, 4], write_to=b_b, cache_view=[b_p])
    # Next request reads b_a (written by current batch) -> must wait for next tick
    sched.submit_prefill([5, 6], write_to=SharedCacheBlock(torch.device("cpu")), cache_view=[b_a])

    group1 = sched._take_prefill_group()
    assert len(group1) == 2
    assert len(sched._prefill_queue) == 1
    group2 = sched._take_prefill_group()
    assert len(group2) == 1


def test_stage_runner_prompt_lock_avoids_duplicate_prefill():
    async def _run():
        mock_sched = MagicMock()
        mock_sched.has_work = False
        stage = SharedCacheStageRunner(mock_sched)

        prefill_calls = 0

        async def fake_prefill(input_ids, *, cache_view=None, write_to=None, return_logits=False):
            nonlocal prefill_calls
            await asyncio.sleep(0.01)
            prefill_calls += 1
            blk = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
            blk.append_slots(list(range(len(input_ids))), list(input_ids))
            from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheOutput

            logits = torch.tensor([0.0, 1.0, 0.0]) if return_logits else None
            return SharedCacheOutput(logits=logits, block=blk)

        async def fake_gen(ctx, **kwargs):
            yield 1

        stage.llm.prefill_block = fake_prefill  # type: ignore[assignment]
        stage.llm.async_generate = fake_gen  # type: ignore[assignment]
        stage.llm.free_block = MagicMock(side_effect=lambda b: asyncio.sleep(0))  # type: ignore[assignment]
        stage.llm.close = MagicMock(side_effect=lambda: asyncio.sleep(0))  # type: ignore[assignment]

        p1 = StagePayload(
            request_id="r1",
            request=OmniRequest(inputs={}),
            data={
                "session_id": "s1",
                "agent_id": "think",
                "shared_prefix_ids": [1, 2, 3],
                "prompt_ids": [4, 5],
                "max_new_tokens": 2,
            },
        )
        p2 = StagePayload(
            request_id="r2",
            request=OmniRequest(inputs={}),
            data={
                "session_id": "s1",
                "agent_id": "reply",
                "shared_prefix_ids": [1, 2, 3],
                "prompt_ids": [6, 7],
                "max_new_tokens": 2,
            },
        )
        await stage.handle_concurrent([p1, p2])
        # 1 shared prompt + 2 agent prompts = 3 total (NOT 4)
        assert prefill_calls == 3
        await stage.close()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Cross-device Triton kernel numerical equivalence tests
# ---------------------------------------------------------------------------


def test_triton_rope_offset_equivalence():
    dev = _get_test_device()
    torch.manual_seed(0)
    hq, d = 32, 128
    cos = torch.cos(torch.linspace(0, 8, 2048)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    sin = torch.sin(torch.linspace(0, 8, 2048)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    csc = torch.cat([cos, sin], dim=-1).to(device=dev, dtype=torch.float32)
    x = torch.randn((12, hq, d), device=dev, dtype=torch.bfloat16)
    offs = torch.tensor([0, 1, -1, 5, -17, 100, -256, 512, 3, -3, 7, 8], device=dev, dtype=torch.int32)

    out = apply_rope_offset(x, offs, csc, is_neox_style=True)
    ref = apply_rope_offset_torch(x, offs, csc, is_neox_style=True)
    assert (out - ref).abs().max().item() <= 1e-3


def test_triton_merge_attn_states_equivalence():
    dev = _get_test_device()
    torch.manual_seed(1)
    w, m, hq, d = 4, 5, 32, 128
    outs = torch.randn((w, m, hq, d), device=dev, dtype=torch.bfloat16)
    lses = torch.randn((w, m, hq), device=dev, dtype=torch.float32) * 3.0
    lses[0, 3:, :] = float("-inf")
    lses[2, 1:, :] = float("-inf")

    merged = merge_attn_states(outs, lses)
    ref, _ = merge_attn_states_torch(outs, lses)
    assert (merged - ref).abs().max().item() <= 1e-2


def test_triton_segment_attn_lse_equivalence():
    dev = _get_test_device()
    torch.manual_seed(2)
    hq, hkv, d = 32, 4, 128
    total_slots = 1024
    k_cache = torch.randn((total_slots, hkv, d), device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn((total_slots, hkv, d), device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(total_slots, device=dev, dtype=torch.int32)
    lens = torch.tensor([1, 13, 64, 129, 33], device=dev, dtype=torch.int32)
    offs = torch.zeros_like(lens)
    offs[1:] = lens[:-1].cumsum(0)
    slots = perm[: int(lens.sum().item())]
    q = torch.randn((len(lens), hq, d), device=dev, dtype=torch.bfloat16)
    scale = d ** -0.5

    o_tr, l_tr = segment_attn_lse(q, k_cache, v_cache, slots, offs, lens, scale)
    o_ref, l_ref = segment_attn_lse_torch(q, k_cache, v_cache, slots, offs, lens, scale)
    assert (o_tr - o_ref).abs().max().item() <= 1e-2
    assert (l_tr - l_ref).abs().max().item() <= 1e-3


def test_triton_causal_prefill_self_lse_equivalence():
    dev = _get_test_device()
    torch.manual_seed(3)
    hq, hkv, d = 32, 4, 128
    k_cache = torch.randn((512, hkv, d), device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn((512, hkv, d), device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(512, device=dev, dtype=torch.int32)
    r0_len = 5 + 17
    r1_len = 0 + 29
    req_slots = perm[: r0_len + r1_len]
    req_offs = torch.tensor([0, r0_len], device=dev, dtype=torch.int32)
    q_req_id = torch.tensor([0] * 17 + [1] * 29, device=dev, dtype=torch.int32)
    q_causal_len = torch.tensor(
        [5 + t + 1 for t in range(17)] + [t + 1 for t in range(29)],
        device=dev,
        dtype=torch.int32,
    )
    q = torch.randn((17 + 29, hq, d), device=dev, dtype=torch.bfloat16)
    scale = d ** -0.5

    o_tr, l_tr = causal_prefill_self_lse(
        q, k_cache, v_cache, req_slots, req_offs, q_req_id, q_causal_len, scale
    )
    offs_ref = torch.tensor([0] * 17 + [r0_len] * 29, device=dev, dtype=torch.int32)
    o_ref, l_ref = segment_attn_lse_torch(
        q, k_cache, v_cache, req_slots, offs_ref, q_causal_len, scale
    )
    assert (o_tr - o_ref).abs().max().item() <= 1e-2
    assert (l_tr - l_ref).abs().max().item() <= 1e-3


def test_query_rotation_plus_lse_matches_full_sdpa():
    dev = _get_test_device()
    torch.manual_seed(4)
    la, lb = 17, 13
    ltot = la + lb
    hq, hkv, d = 32, 4, 128
    cos = torch.cos(torch.linspace(0, 6, 512)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    sin = torch.sin(torch.linspace(0, 6, 512)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    csc = torch.cat([cos, sin], dim=-1).to(device=dev, dtype=torch.float32)

    q_raw = torch.randn((1, hq, d), device=dev, dtype=torch.bfloat16)
    k_raw = torch.randn((ltot, hkv, d), device=dev, dtype=torch.bfloat16)
    v_raw = torch.randn((ltot, hkv, d), device=dev, dtype=torch.bfloat16)
    scale = d ** -0.5

    k_abs = apply_rope_offset(k_raw, torch.arange(ltot, device=dev, dtype=torch.int32), csc)
    q_abs = apply_rope_offset(q_raw, torch.tensor([ltot - 1], device=dev, dtype=torch.int32), csc)
    k_rep = k_abs.repeat_interleave(hq // hkv, dim=1).to(torch.float32)
    v_rep = v_raw.repeat_interleave(hq // hkv, dim=1).to(torch.float32)
    probs = torch.softmax(torch.einsum("hd,lhd->hl", q_abs[0].to(torch.float32), k_rep) * scale, dim=-1)
    out_gt = torch.einsum("hl,lhd->hd", probs, v_rep).to(torch.bfloat16)

    k_blk_a = apply_rope_offset(k_raw[:la], torch.arange(la, device=dev, dtype=torch.int32), csc)
    k_blk_b = apply_rope_offset(k_raw[la:], torch.arange(lb, device=dev, dtype=torch.int32), csc)
    k_pool = torch.cat([k_blk_a, k_blk_b], dim=0)
    q_seg_rot = apply_rope_offset(
        torch.cat([q_raw, q_raw], dim=0),
        torch.tensor([ltot - 1, lb - 1], device=dev, dtype=torch.int32),
        csc,
    )
    seg_out, seg_lse = segment_attn_lse(
        q_seg_rot,
        k_pool,
        v_raw,
        torch.arange(ltot, device=dev, dtype=torch.int32),
        torch.tensor([0, la], device=dev, dtype=torch.int32),
        torch.tensor([la, lb], device=dev, dtype=torch.int32),
        scale,
    )
    out_sc = merge_attn_states(seg_out.unsqueeze(0), seg_lse.unsqueeze(0))[0]
    cos_sim = torch.nn.functional.cosine_similarity(
        out_sc.to(torch.float32).flatten().unsqueeze(0),
        out_gt.to(torch.float32).flatten().unsqueeze(0),
    ).item()
    assert cos_sim > 0.9999
    assert (out_sc - out_gt).abs().max().item() <= 0.02


def test_triton_fused_multi_seg_decode_equivalence():
    dev = _get_test_device()
    torch.manual_seed(5)
    w, m, hq, hkv, d = 3, 3, 32, 4, 128
    total_slots = 512
    cos = torch.cos(torch.linspace(0, 6, 512)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    sin = torch.sin(torch.linspace(0, 6, 512)[:, None] * torch.linspace(0.01, 1.0, d // 2)[None, :])
    csc = torch.cat([cos, sin], dim=-1).to(device=dev, dtype=torch.float32)

    q = torch.randn((w, hq, d), device=dev, dtype=torch.bfloat16)
    k_cache = torch.randn((total_slots, hkv, d), device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn((total_slots, hkv, d), device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(total_slots, device=dev, dtype=torch.int32)

    # Worker 0 has 3 segs, Worker 1 has 2 segs (1 padded), Worker 2 has 1 seg (2 padded)
    seg_lens = torch.tensor([17, 13, 5, 29, 1, 0, 64, 0, 0], device=dev, dtype=torch.int32)
    seg_offs = torch.zeros_like(seg_lens)
    seg_offs[1:] = seg_lens[:-1].cumsum(0)
    slots = perm[: int(seg_lens.sum().item())]
    seg_q_pos = torch.tensor([34, 17, 4, 29, 0, 0, 63, 0, 0], device=dev, dtype=torch.int32)
    scale = d ** -0.5

    out_fused = fused_multi_seg_decode(
        q, csc, k_cache, v_cache, slots, seg_q_pos, seg_offs, seg_lens,
        max_segments=m, sm_scale=scale, is_neox_style=True,
    )
    sub_q_row = torch.arange(w, dtype=torch.long, device=dev).repeat_interleave(m)
    q_sub_rot = apply_rope_offset(q[sub_q_row], seg_q_pos, csc, is_neox_style=True)
    seg_out, seg_lse = segment_attn_lse_torch(q_sub_rot, k_cache, v_cache, slots, seg_offs, seg_lens, scale)
    out_ref, _ = merge_attn_states_torch(seg_out.view(w, m, hq, d), seg_lse.view(w, m, hq))

    cos_sim = torch.nn.functional.cosine_similarity(
        out_fused.to(torch.float32).flatten().unsqueeze(0),
        out_ref.to(torch.float32).flatten().unsqueeze(0),
    ).item()
    assert cos_sim > 0.99999
    assert (out_fused - out_ref).abs().max().item() <= 1e-2
