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
    import os

    override = os.environ.get("SHARED_CACHE_TEST_DEVICE", "").strip()
    if override:
        return torch.device(override)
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


# ---------------------------------------------------------------------------
# 3. Partial RoPE, 3D mRoPE, GDN state, append_block, sampling, chunked prefill,
#    unified AsyncLLM forward/sample, auto graph buckets, HTTP app tests
# ---------------------------------------------------------------------------


def test_partial_rope_and_mrope_offset():
    from sglang_omni.kernels.shared_cache_triton import (
        apply_mrope_offset,
        apply_rope_offset,
        apply_rope_offset_torch,
    )

    dev = _get_test_device()
    torch.manual_seed(11)
    n, hq, d, rdim = 6, 8, 128, 64
    half = rdim // 2
    cos = torch.cos(torch.linspace(0, 4, 256)[:, None] * torch.linspace(0.05, 1.0, half)[None, :])
    sin = torch.sin(torch.linspace(0, 4, 256)[:, None] * torch.linspace(0.05, 1.0, half)[None, :])
    csc = torch.cat([cos, sin], dim=-1).to(device=dev, dtype=torch.float32)
    x = torch.randn((n, hq, d), device=dev, dtype=torch.bfloat16)
    offs = torch.tensor([0, 3, -5, 12, 1, -1], device=dev, dtype=torch.int32)

    out_tr = apply_rope_offset(x, offs, csc, is_neox_style=True, rotary_dim=rdim)
    out_ref = apply_rope_offset_torch(x, offs, csc, is_neox_style=True, rotary_dim=rdim)
    assert (out_tr - out_ref).abs().max().item() <= 1e-3
    # Unrotated tail must pass through bit-identically
    assert torch.equal(out_tr[..., rdim:], x[..., rdim:])

    # 3D interleaved mRoPE: 1D text broadcast equals uniform 3D positions
    inv_freq = torch.linspace(0.05, 1.0, half, device=dev, dtype=torch.float32)
    mrope_section = (12, 10, 10)
    pos_1d = torch.tensor([0, 2, 5, 9, 10, 11], device=dev, dtype=torch.int64)
    pos_3d_same = pos_1d.unsqueeze(0).expand(3, -1).contiguous()
    y1 = apply_mrope_offset(x, pos_1d, inv_freq, mrope_section, rotary_dim=rdim)
    y3 = apply_mrope_offset(x, pos_3d_same, inv_freq, mrope_section, rotary_dim=rdim)
    assert torch.equal(y1, y3)
    assert torch.equal(y1[..., rdim:], x[..., rdim:])

    # Distinct 3D positions must rotate differently across axes
    pos_3d_img = torch.stack([pos_1d, pos_1d + 3, pos_1d + 7], dim=0)
    y_img = apply_mrope_offset(x, pos_3d_img, inv_freq, mrope_section, rotary_dim=rdim)
    assert (y_img[..., :rdim] - y1[..., :rdim]).abs().max().item() > 1e-3


def test_gdn_affine_state_algebra_and_invalidation():
    from sglang_omni.scheduling.shared_cache_gdn import (
        GDNStateCache,
        GDNStateDict,
        compose_gdn_affine,
        fold_gdn_affine_chain,
        gdn_step_affine,
        merge_gdn_block_states,
        update_rolling_conv_state,
    )

    torch.manual_seed(12)
    h, dk, dv = 4, 8, 6
    s0 = torch.randn((1, h, dv, dk), dtype=torch.float32)
    s_rec = s0.clone()
    steps = []
    for _ in range(5):
        k = torch.nn.functional.normalize(torch.randn((1, h, dk)), dim=-1)
        v = torch.randn((1, h, dv))
        beta = torch.sigmoid(torch.randn((1, h)))
        decay = torch.exp(-torch.rand((1, h)) * 0.2)
        a_step, b_step = gdn_step_affine(k, v, beta, decay)
        steps.append((a_step, b_step))
        # Direct delta-rule recurrence
        bf = beta.unsqueeze(-1).unsqueeze(-1)
        df = decay.unsqueeze(-1).unsqueeze(-1)
        s_rec = df * (s_rec - bf * torch.matmul(torch.matmul(s_rec, k.unsqueeze(-1)), k.unsqueeze(-2))) + bf * (
            v.unsqueeze(-1) * k.unsqueeze(-2)
        )

    s_folded = fold_gdn_affine_chain(steps, init_state=s0)
    assert (s_folded - s_rec).abs().max().item() < 1e-5

    left = compose_gdn_affine(compose_gdn_affine(steps[0], steps[1]), steps[2])
    right = compose_gdn_affine(steps[3], steps[4])
    s_assoc = fold_gdn_affine_chain([left, right], init_state=s0)
    assert (s_assoc - s_rec).abs().max().item() < 1e-5

    # Rolling conv update
    conv = torch.arange(2 * 4, dtype=torch.float32).view(2, 4)
    conv1 = update_rolling_conv_state(conv, torch.tensor([10.0, 20.0]))
    assert conv1[:, -1].tolist() == [10.0, 20.0]
    assert conv1[:, :3].equal(conv[:, 1:])

    # merge_gdn_block_states & GDNStateDict invalidation
    out_aff, out_conv = merge_gdn_block_states({0: left}, {0: conv}, {0: right}, {0: conv1})
    assert torch.equal(out_conv[0], conv1)
    assert (fold_gdn_affine_chain([out_aff[0]], init_state=s0) - s_rec).abs().max().item() < 1e-5

    cache = GDNStateCache()
    d = GDNStateDict(cache)
    cache.prepared = object()
    d[0] = left
    assert cache.prepared is None


def test_append_block_and_self_duplication():
    from types import SimpleNamespace
    from sglang_omni.scheduling.shared_cache_scheduler import SharedCacheScheduler

    dev = torch.device("cpu")
    sched = object.__new__(SharedCacheScheduler)
    sched.device = dev
    sched.page_size = 1
    sched.is_neox_style = True
    sched.head_dim = 8
    sched.rotary_dim = 8
    half = 4
    cos = torch.cos(torch.linspace(0, 4, 64)[:, None] * torch.linspace(0.1, 1.0, half)[None, :])
    sin = torch.sin(torch.linspace(0, 4, 64)[:, None] * torch.linspace(0.1, 1.0, half)[None, :])
    sched.cos_sin_cache = torch.cat([cos, sin], dim=-1)

    next_slot = [0]

    def alloc(n):
        s = list(range(next_slot[0], next_slot[0] + n))
        next_slot[0] += n
        return torch.tensor(s, dtype=torch.int64)

    sched.kv_allocator = SimpleNamespace(alloc=alloc, free=lambda t: None, available_size=lambda: 100)
    k_buf = torch.zeros((64, 1, 2, 8), dtype=torch.float32)
    v_buf = torch.zeros((64, 1, 2, 8), dtype=torch.float32)
    sched.kv_pool = SimpleNamespace(k_buffer=[k_buf], v_buffer=[v_buf])
    sched.model = SimpleNamespace(model=SimpleNamespace(layers=[None]))
    sched.full_attn_layer_ids = [0]

    blk = sched.create_block()
    s0 = sched._alloc_pages(3)
    blk.append_with_pages(s0, [10, 11, 12])
    blk.mrope_span_override = 5  # simulates compressed image span
    raw_k = torch.randn((3, 2, 8))
    raw_v = torch.randn((3, 2, 8))
    k_buf[s0, 0] = raw_k
    v_buf[s0, 0] = raw_v

    # Self-duplication: append_block(blk, blk)
    sched.append_block(blk, blk)
    assert blk.num_tokens == 6
    assert blk.token_ids == [10, 11, 12, 10, 11, 12]
    assert blk.mrope_span == 10
    assert torch.allclose(v_buf[blk.slots[3:], 0], raw_v)
    expected_k_shifted = apply_rope_offset_torch(
        raw_k, torch.full((3,), 3, dtype=torch.int32), sched.cos_sin_cache, is_neox_style=True
    )
    assert torch.allclose(k_buf[blk.slots[3:], 0], expected_k_shifted, atol=1e-5)


def test_full_sampling_params_and_penalties():
    from sglang_omni.scheduling.shared_cache_scheduler import (
        SharedCacheSamplingParams,
        SharedCacheScheduler,
    )

    logits = torch.tensor([1.0, 5.0, 4.9, 0.2, -1.0])
    # Greedy with forbid_ids
    assert (
        SharedCacheScheduler.sample_logits(
            logits, SharedCacheSamplingParams(temperature=0.0), forbid_ids=[1]
        )
        == 2
    )
    # Presence / frequency penalty pushes token 1 below token 2
    assert (
        SharedCacheScheduler.sample_logits(
            logits,
            SharedCacheSamplingParams(temperature=0.0, presence_penalty=0.5, frequency_penalty=0.5),
            history_token_ids=[1, 1],
        )
        == 2
    )
    # Repetition penalty scales positive logit down
    assert (
        SharedCacheScheduler.sample_logits(
            logits,
            SharedCacheSamplingParams(temperature=0.0, repetition_penalty=1.5),
            history_token_ids=[1],
        )
        == 2
    )
    # Seeded stochastic sampling is deterministic; min_p filters low-prob tail
    sp = SharedCacheSamplingParams(temperature=0.8, min_p=0.5, seed=1234)
    t1 = SharedCacheScheduler.sample_logits(logits, sp)
    t2 = SharedCacheScheduler.sample_logits(logits, sp)
    assert t1 == t2
    assert t1 in (1, 2)


def test_chunked_prefill_splits_by_max_prefill_tokens():
    from collections import deque
    from sglang_omni.scheduling.shared_cache_scheduler import SharedCacheScheduler, SimpleFuture

    sched = object.__new__(SharedCacheScheduler)
    sched.future_factory = SimpleFuture
    sched._prefill_queue = deque()
    sched._decode_queue = deque()
    sched.max_prefill_tokens = 4

    seen_chunks = []

    def fake_exec(reqs):
        for r in reqs:
            seen_chunks.append((r.input_ids.tolist(), r.return_logits))
            r.future.set_result(torch.tensor([1.0, 2.0]) if r.return_logits else None)

    sched._execute_prefill_reqs = fake_exec
    blk = SharedCacheBlock(device=torch.device("cpu"), page_size=1)
    fut = sched.submit_prefill(list(range(10)), write_to=blk, return_logits=True)
    sched.tick()
    assert fut.done()
    assert seen_chunks == [
        ([0, 1, 2, 3], False),
        ([4, 5, 6, 7], False),
        ([8, 9], True),
    ]


def test_auto_decode_graph_bucket_rounding_and_fallback():
    from sglang_omni.scheduling.shared_cache_scheduler import SharedCacheScheduler

    sched = object.__new__(SharedCacheScheduler)
    sched._decode_graphs = {}
    sched._failed_decode_graph_keys = set()
    sched._auto_decode_graphs = True
    sched._auto_max_workers = 4
    sched._auto_max_segments = 3
    sched._auto_slot_buckets = (128, 512, 1024)

    attempts = []

    def failing_capture(buckets):
        attempts.extend(buckets)
        raise RuntimeError("capture unsupported")

    sched.capture_decode_graphs = failing_capture
    assert sched._find_decode_graph(2, 2, 200) is None
    assert attempts == [(2, 2, 512)]
    # Blacklisted key must not be retried
    assert sched._find_decode_graph(2, 2, 200) is None
    assert len(attempts) == 1
    # Above max_workers falls straight back to eager without attempting
    assert sched._find_decode_graph(8, 2, 100) is None
    assert len(attempts) == 1


def test_async_llm_unified_forward_and_sample():
    from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheAsyncLLM

    async def _run():
        sched = object.__new__(SharedCacheScheduler)
        sched.future_factory = SimpleFuture
        sched._prefill_queue = []
        sched._decode_queue = []
        sched.sample_logits = SharedCacheScheduler.sample_logits

        calls = []
        llm = SharedCacheAsyncLLM(sched)

        async def fake_prefill(ids, *, cache_view=None, write_to=None, return_logits=False, **kw):
            calls.append(("prefill", torch.as_tensor(ids).tolist(), bool(cache_view), return_logits))
            b = write_to or SharedCacheBlock(device=torch.device("cpu"))
            from sglang_omni.scheduling.shared_cache_async_frontend import SharedCacheOutput

            return SharedCacheOutput(logits=torch.tensor([0.1, 3.0, 2.0]) if return_logits else None, block=b)

        async def fake_decode(ctx, input_id=None, *, forbid_ids=(), sampling_params=None, return_logits=False):
            calls.append(("decode", input_id, return_logits))
            ctx.next_input_id = 1
            return (1, torch.tensor([0.1, 3.0, 2.0])) if return_logits else 1

        llm.prefill_block = fake_prefill  # type: ignore[assignment]
        llm.decode_step = fake_decode  # type: ignore[assignment]

        p_out = await llm([10, 11, 12])
        assert calls[-1] == ("prefill", [10, 11, 12], False, True)
        tok = await llm.sample(p_out)
        assert tok == 1

        ctx = SharedCacheContext(cache_view=[p_out.block], output_block=p_out.block, next_input_id=1)
        await llm.forward(cache_view=ctx)
        assert calls[-1] == ("decode", None, True)

        await llm.forward([7], cache_view=ctx)
        assert calls[-1] == ("decode", 7, True)

        await llm.forward([7, 8], cache_view=ctx)
        assert calls[-1] == ("prefill", [7, 8], True, True)

    asyncio.run(_run())


def test_http_app_endpoints_optional():
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from sglang_omni.scheduling.shared_cache_stage import create_shared_cache_app

    mock_sched = MagicMock()
    mock_sched.has_work = False
    stage = SharedCacheStageRunner(mock_sched)

    async def fake_handle_concurrent(payloads):
        out = []
        for p in payloads:
            d = dict(p.data)
            d["output_ids"] = [1, 2]
            out.append(StagePayload(request_id=p.request_id, request=p.request, data=d))
        return out

    async def fake_close_session(sid):
        return None

    stage.handle_concurrent = fake_handle_concurrent  # type: ignore[assignment]
    stage.close_session = fake_close_session  # type: ignore[assignment]

    app = create_shared_cache_app(stage)
    client = testclient.TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    resp = client.post(
        "/v1/shared_cache/run",
        json={"session_id": "s1", "agents": [{"agent_id": "a", "prompt_ids": [1, 2]}]},
    )
    assert resp.status_code == 200
    assert resp.json()["outputs"][0]["output_ids"] == [1, 2]
    assert fastapi is not None


# ---------------------------------------------------------------------------
# Hybrid Qwen3.5 / Qwen4 (GDN linear_attention + gated partial-RoPE full_attn)
# ---------------------------------------------------------------------------


class _FakeRMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.to(torch.float32)).to(x.dtype)


class _FakeHybridLinearPool:
    """Minimal hybrid KV pool exposing ``get_kv_buffer(layer_id)`` only for full-attn layers."""

    def __init__(self, full_layer_ids, num_slots: int, num_kv_heads: int, head_dim: int) -> None:
        self._k = {
            lid: torch.zeros((num_slots, num_kv_heads, head_dim), dtype=torch.float32)
            for lid in full_layer_ids
        }
        self._v = {
            lid: torch.zeros((num_slots, num_kv_heads, head_dim), dtype=torch.float32)
            for lid in full_layer_ids
        }

    def get_kv_buffer(self, layer_id: int):
        return self._k[layer_id], self._v[layer_id]


class _FakeHybridAllocator:
    def __init__(self, num_slots: int) -> None:
        self.page_size = 1
        self._free = list(range(num_slots))

    def alloc(self, n: int):
        if len(self._free) < n:
            return None
        out = self._free[:n]
        self._free = self._free[n:]
        return torch.tensor(out, dtype=torch.int64)

    def free(self, slots) -> None:
        self._free.extend(int(x) for x in slots.tolist())

    def available_size(self) -> int:
        return len(self._free)


def _build_cos_sin_cache(max_pos: int, rotary_dim: int, base: float = 10000.0) -> torch.Tensor:
    inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.einsum("i,j->ij", pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)


class _FakeGDNAttn(torch.nn.Module):
    def __init__(self, layer_id, num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_weights, a_log, dt_bias):
        super().__init__()
        self.layer_id = layer_id
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.conv_weights = conv_weights
        self.bias = None
        self.activation = "silu"
        self.A_log = a_log
        self.dt_bias = dt_bias

    def forward(self, forward_batch, mixed_qkv, a, b):
        raise RuntimeError("Should be hooked by SharedCacheScheduler")


class _FakeHybridGDNLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, layer_id: int = 0) -> None:
        super().__init__()
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, conv_k = 2, 4, 8, 8, 4
        key_dim = num_k_heads * head_k_dim
        val_dim = num_v_heads * head_v_dim
        conv_dim = 2 * key_dim + val_dim

        self.in_norm = _FakeRMSNorm(hidden_size)
        self.qkv_proj = torch.nn.Linear(hidden_size, conv_dim, bias=False)
        self.a_proj = torch.nn.Linear(hidden_size, num_v_heads, bias=False)
        self.b_proj = torch.nn.Linear(hidden_size, num_v_heads, bias=False)
        self.conv_weights = torch.nn.Parameter(torch.randn(conv_dim, conv_k) * 0.1)
        self.A_log = torch.nn.Parameter(torch.full((num_v_heads,), -0.5))
        self.dt_bias = torch.nn.Parameter(torch.zeros(num_v_heads))
        self.out_proj = torch.nn.Linear(val_dim, hidden_size, bias=False)

        self.linear_attn = torch.nn.Module()
        self.linear_attn.attn = _FakeGDNAttn(
            layer_id=layer_id,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_weights=self.conv_weights,
            a_log=self.A_log,
            dt_bias=self.dt_bias,
        )

    def forward(self, hidden_states, forward_batch):
        x = self.in_norm(hidden_states)
        mixed_qkv = self.qkv_proj(x)
        a = self.a_proj(x)
        b = self.b_proj(x)
        core = self.linear_attn.attn(forward_batch, mixed_qkv=mixed_qkv, a=a, b=b)
        return hidden_states + self.out_proj(core.reshape(hidden_states.shape[0], -1))

    def forward_ref(self, hidden_states):
        import torch.nn.functional as F

        x = self.in_norm(hidden_states)
        mixed_qkv = self.qkv_proj(x)
        a = self.a_proj(x)
        b = self.b_proj(x)
        t_len = mixed_qkv.shape[0]
        att = self.linear_attn.attn
        conv_dim, conv_k = att.conv_weights.shape
        x_t = mixed_qkv.transpose(0, 1)
        padded = F.pad(x_t, (conv_k - 1, 0))
        conv_out = F.conv1d(padded.unsqueeze(0), att.conv_weights.unsqueeze(1), groups=conv_dim).squeeze(0)
        conv_out = F.silu(conv_out).transpose(0, 1)
        key_dim = att.num_k_heads * att.head_k_dim
        val_dim = att.num_v_heads * att.head_v_dim
        q_raw, k_raw, v_raw = conv_out.split([key_dim, key_dim, val_dim], dim=-1)
        q = F.normalize(q_raw.view(t_len, att.num_k_heads, att.head_k_dim), p=2, dim=-1, eps=1e-6) * (
            att.head_k_dim ** -0.5
        )
        k = F.normalize(k_raw.view(t_len, att.num_k_heads, att.head_k_dim), p=2, dim=-1, eps=1e-6)
        v = v_raw.view(t_len, att.num_v_heads, att.head_v_dim)
        rep = att.num_v_heads // att.num_k_heads
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
        beta = torch.sigmoid(b)
        decay = torch.exp(-torch.exp(att.A_log).unsqueeze(0) * F.softplus(a + att.dt_bias.unsqueeze(0)))
        state = torch.zeros((1, att.num_v_heads, att.head_v_dim, att.head_k_dim))
        outs = []
        for t in range(t_len):
            kf = k[t : t + 1]
            vf = v[t : t + 1]
            bf = beta[t : t + 1].unsqueeze(-1).unsqueeze(-1)
            df = decay[t : t + 1].unsqueeze(-1).unsqueeze(-1)
            eye = torch.eye(att.head_k_dim).view(1, 1, att.head_k_dim, att.head_k_dim)
            state = df * torch.matmul(state, eye - bf * (kf.unsqueeze(-1) * kf.unsqueeze(-2))) + bf * (
                vf.unsqueeze(-1) * kf.unsqueeze(-2)
            )
            outs.append(torch.matmul(state, q[t : t + 1].unsqueeze(-1)).squeeze(-1))
        core = torch.cat(outs, dim=0)
        return hidden_states + self.out_proj(core.reshape(t_len, -1))


class _FakeTupleLinear(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class _FakeHybridFullAttnLayer(torch.nn.Module):
    def __init__(self, hidden_size: int, layer_id: int = 1) -> None:
        super().__init__()
        self.num_heads = 2
        self.num_kv_heads = 2
        self.head_dim = 16
        self.partial_rotary_factor = 0.25
        self.rotary_dim = 4
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.attn_output_gate = True

        self.in_norm = _FakeRMSNorm(hidden_size)
        self.qkv_proj = _FakeTupleLinear(hidden_size, self.q_size * 2 + self.kv_size * 2, bias=False)
        self.q_norm = _FakeRMSNorm(self.head_dim)
        self.k_norm = _FakeRMSNorm(self.head_dim)
        self.o_proj = _FakeTupleLinear(self.q_size, hidden_size, bias=False)

        self.attn = torch.nn.Module()
        self.attn.layer_id = layer_id
        self.rotary_emb = torch.nn.Module()
        self.rotary_emb.is_neox_style = True
        self.rotary_emb.rotary_dim = self.rotary_dim
        self.rotary_emb.cos_sin_cache = _build_cos_sin_cache(128, self.rotary_dim)

    def self_attention(self, positions, hidden_states, forward_batch):
        raise RuntimeError("Should be hooked by SharedCacheScheduler")

    def forward(self, hidden_states, forward_batch):
        x = self.in_norm(hidden_states)
        out = self.self_attention(forward_batch.positions, x, forward_batch)
        return hidden_states + out

    def forward_ref(self, hidden_states):
        import math

        x = self.in_norm(hidden_states)
        t_len = x.shape[0]
        qkv, _ = self.qkv_proj(x)
        q_and_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q, gate = q_and_gate.view(t_len, self.num_heads, 2 * self.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(t_len, self.q_size)
        k = k.view(t_len, self.num_kv_heads, self.head_dim)
        v = v.view(t_len, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        pos = torch.arange(t_len, dtype=torch.int32)
        q = apply_rope_offset_torch(q, pos, self.rotary_emb.cos_sin_cache, is_neox_style=True, rotary_dim=self.rotary_dim)
        k = apply_rope_offset_torch(k, pos, self.rotary_emb.cos_sin_cache, is_neox_style=True, rotary_dim=self.rotary_dim)
        scores = torch.einsum("qhd,khd->hqk", q, k) * self.scaling
        mask = torch.triu(torch.full((t_len, t_len), float("-inf")), diagonal=1)
        probs = torch.softmax(scores + mask, dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, v).reshape(t_len, self.q_size)
        out = out * torch.sigmoid(gate)
        proj, _ = self.o_proj(out)
        assert math.isfinite(float(proj.detach().abs().max()))
        return hidden_states + proj


class _FakeHybridInnerModel(torch.nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList(
            [_FakeHybridGDNLayer(hidden_size, layer_id=0), _FakeHybridFullAttnLayer(hidden_size, layer_id=1)]
        )
        self.norm = _FakeRMSNorm(hidden_size)

    def forward(self, input_ids, positions, forward_batch):
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h, forward_batch)
        return self.norm(h)


class _FakeHybridQwen4Model(torch.nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 32) -> None:
        super().__init__()
        self.model = _FakeHybridInnerModel(vocab_size, hidden_size)
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

    def forward_ref(self, token_ids):
        ids = torch.as_tensor(token_ids, dtype=torch.int64)
        h = self.model.embed_tokens(ids)
        for layer in self.model.layers:
            h = layer.forward_ref(h)
        h = self.model.norm(h)
        return self.lm_head(h[-1])


def _make_hybrid_qwen4_scheduler(seed: int = 7, num_slots: int = 256):
    torch.manual_seed(seed)
    model = _FakeHybridQwen4Model()
    runner = MagicMock()
    runner.device = torch.device("cpu")
    runner.model = model
    runner.token_to_kv_pool = _FakeHybridLinearPool([1], num_slots, num_kv_heads=2, head_dim=16)
    runner.token_to_kv_pool_allocator = _FakeHybridAllocator(num_slots)
    runner.req_to_token_pool = None
    runner.tp_size = 1
    runner.tp_rank = 0
    runner.tp_group = None
    sched = SharedCacheScheduler(runner)
    return sched, model


def test_hybrid_qwen4_prefill_and_decode_matches_reference():
    sched, model = _make_hybrid_qwen4_scheduler(seed=11)
    assert sched.has_linear_attn is True
    assert sched.full_attn_layer_ids == [1]
    assert sched.rotary_dim == 4

    prompt = [1, 5, 9, 12, 3]
    blk = sched.create_block()
    pf_fut = sched.submit_prefill(prompt, write_to=blk, return_logits=True)
    assert sched.tick() == "prefill"
    pf_logits = pf_fut.result()
    ref_pf = model.forward_ref(prompt)
    assert torch.allclose(pf_logits, ref_pf, atol=1e-4, rtol=1e-4)

    seq = list(prompt)
    ctx = SharedCacheContext(cache_view=[blk], output_block=blk)
    next_tok = int(pf_logits.argmax().item())
    for _ in range(3):
        seq.append(next_tok)
        dfut = sched.submit_decode(ctx, next_tok, return_logits=True)
        assert sched.tick() == "decode"
        tok_out, d_logits = dfut.result()
        ref_d = model.forward_ref(seq)
        assert torch.allclose(d_logits, ref_d, atol=1e-4, rtol=1e-4)
        assert tok_out == int(ref_d.argmax().item())
        next_tok = tok_out


def test_hybrid_qwen4_shared_prefix_multi_agent_decode():
    sched, model = _make_hybrid_qwen4_scheduler(seed=23)
    prefix = [2, 4, 6, 8]
    p_blk = sched.create_block()
    pf = sched.submit_prefill(prefix, write_to=p_blk, return_logits=True)
    sched.tick()
    assert torch.allclose(pf.result(), model.forward_ref(prefix), atol=1e-4, rtol=1e-4)

    b_a = sched.create_block()
    b_b = sched.create_block()
    ctx_a = SharedCacheContext(cache_view=[p_blk, b_a], output_block=b_a)
    ctx_b = SharedCacheContext(cache_view=[p_blk, b_b], output_block=b_b)
    wg = SharedCacheWorkerGroup([ctx_a, ctx_b])
    assert wg.num_workers == 2

    toks_a = [10, 11, 12]
    toks_b = [20, 21, 22]
    seq_a = list(prefix)
    seq_b = list(prefix)
    for ta, tb in zip(toks_a, toks_b):
        seq_a.append(ta)
        seq_b.append(tb)
        fut_a = sched.submit_decode(ctx_a, ta, return_logits=True)
        fut_b = sched.submit_decode(ctx_b, tb, return_logits=True)
        assert sched.tick() == "decode"
        assert torch.allclose(fut_a.result()[1], model.forward_ref(seq_a), atol=1e-4, rtol=1e-4)
        assert torch.allclose(fut_b.result()[1], model.forward_ref(seq_b), atol=1e-4, rtol=1e-4)


def test_hybrid_qwen4_merge_and_append_blocks():
    sched, model = _make_hybrid_qwen4_scheduler(seed=37)
    t1 = [1, 3, 5]
    t2 = [7, 9, 11]
    b1 = sched.create_block()
    b2 = sched.create_block()

    sched.submit_prefill(t1, write_to=b1)
    sched.tick()
    sched.submit_prefill(t2, write_to=b2, cache_view=[b1])
    sched.tick()

    merged = sched.merge_blocks(b1, b2)
    b1_appended = sched.create_block()
    sched.submit_prefill(t1, write_to=b1_appended)
    sched.tick()
    sched.append_block(b1_appended, b2)

    ref_logits = model.forward_ref(t1 + t2 + [15])
    out_m = sched.create_block()
    out_a = sched.create_block()
    fut_m = sched.submit_decode(SharedCacheContext(cache_view=[merged, out_m], output_block=out_m), 15, return_logits=True)
    sched.tick()
    fut_a = sched.submit_decode(SharedCacheContext(cache_view=[b1_appended, out_a], output_block=out_a), 15, return_logits=True)
    sched.tick()

    assert torch.allclose(fut_m.result()[1], ref_logits, atol=1e-4, rtol=1e-4)
    assert torch.allclose(fut_a.result()[1], ref_logits, atol=1e-4, rtol=1e-4)


def test_triton_fused_multi_seg_decode_partial_rope():
    dev = _get_test_device()
    torch.manual_seed(42)
    w, hq, hkv, d, r_dim = 2, 8, 1, 256, 64
    max_segs = 3
    q = torch.randn(w, hq, d, device=dev, dtype=torch.bfloat16)
    csc = torch.randn(128, r_dim, device=dev, dtype=torch.bfloat16)
    k_cache = torch.randn(128, hkv, d, device=dev, dtype=torch.bfloat16)
    v_cache = torch.randn(128, hkv, d, device=dev, dtype=torch.bfloat16)

    slots_list = []
    offsets = []
    lens = []
    q_pos = []
    for wi in range(w):
        seg_lens_w = [10, 5, 0] if wi == 0 else [7, 4, 3]
        total = sum(seg_lens_w)
        start = 0
        for sl in seg_lens_w:
            offsets.append(len(slots_list))
            lens.append(sl)
            q_pos.append((total - 1 - start) if sl > 0 else 0)
            slots_list.extend(range(1 + len(slots_list), 1 + len(slots_list) + sl))
            start += sl

    slots = torch.tensor(slots_list, dtype=torch.int32, device=dev)
    seg_offsets = torch.tensor(offsets, dtype=torch.int32, device=dev)
    seg_lens = torch.tensor(lens, dtype=torch.int32, device=dev)
    seg_q_pos = torch.tensor(q_pos, dtype=torch.int32, device=dev)

    out_fused = fused_multi_seg_decode(
        q, csc, k_cache, v_cache, slots, seg_q_pos, seg_offsets, seg_lens,
        max_segments=max_segs, sm_scale=d ** -0.5, is_neox_style=True, rotary_dim=r_dim,
    )

    sub_q_row = torch.arange(w, dtype=torch.long, device=dev).repeat_interleave(max_segs)
    q_rot = apply_rope_offset(q[sub_q_row], seg_q_pos, csc, is_neox_style=True, rotary_dim=r_dim)
    seg_out, seg_lse = segment_attn_lse(
        q_rot, k_cache, v_cache, slots, seg_offsets, seg_lens, sm_scale=d ** -0.5
    )
    out_ref = merge_attn_states(
        seg_out.view(w, max_segs, hq, d), seg_lse.view(w, max_segs, hq)
    )
    assert torch.allclose(out_fused.float(), out_ref.float(), atol=2e-2, rtol=2e-2)


def test_gdn_rank1_and_static_decode_equivalence():
    from sglang_omni.scheduling.shared_cache_gdn import (
        compose_gdn_affine,
        gdn_step_affine,
        run_gdn_decode_step_static,
        run_shared_cache_gdn_step,
        update_gdn_affine_rank1,
    )

    torch.manual_seed(99)
    nk, nv, dk, dv, ck = 2, 4, 8, 8, 4
    conv_dim = 2 * nk * dk + nv * dv
    k = torch.nn.functional.normalize(torch.randn(1, nv, dk), p=2, dim=-1)
    v = torch.randn(1, nv, dv)
    beta = torch.sigmoid(torch.randn(1, nv))
    decay = torch.exp(-torch.rand(1, nv) * 0.5)

    a0, b0 = gdn_step_affine(k, v, beta, decay)
    k2 = torch.nn.functional.normalize(torch.randn(1, nv, dk), p=2, dim=-1)
    v2 = torch.randn(1, nv, dv)
    b2 = torch.sigmoid(torch.randn(1, nv))
    d2 = torch.exp(-torch.rand(1, nv) * 0.5)

    a_ref, b_ref = compose_gdn_affine((a0, b0), gdn_step_affine(k2, v2, b2, d2))
    a_r1, b_r1 = update_gdn_affine_rank1(a0, b0, k2, v2, b2, d2)
    assert torch.allclose(a_r1, a_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(b_r1, b_ref, atol=1e-5, rtol=1e-5)

    # Compare run_gdn_decode_step_static against run_shared_cache_gdn_step
    cw = torch.randn(conv_dim, ck) * 0.1
    a_log = torch.full((nv,), -0.5)
    dt_bias = torch.zeros(nv)
    qkv = torch.randn(2, conv_dim)
    aa = torch.randn(2, nv)
    bb = torch.randn(2, nv)

    blks = [SharedCacheBlock(device=torch.device("cpu")), SharedCacheBlock(device=torch.device("cpu"))]
    out_dyn = run_shared_cache_gdn_step(
        qkv, aa, bb,
        conv_weights=cw, conv_bias=None, activation="silu",
        a_log=a_log, dt_bias=dt_bias,
        num_k_heads=nk, num_v_heads=nv, head_k_dim=dk, head_v_dim=dv,
        layer_id=0, gdn_requests=[(0, 1, (), blks[0]), (1, 2, (), blks[1])],
    )
    gdn_state = torch.zeros(2, nv, dv, dk, dtype=torch.float32)
    conv_state = torch.zeros(2, conv_dim, ck, dtype=torch.float32)
    out_st = run_gdn_decode_step_static(
        qkv, aa, bb,
        conv_weights=cw, conv_bias=None, activation="silu",
        a_log=a_log, dt_bias=dt_bias,
        num_k_heads=nk, num_v_heads=nv, head_k_dim=dk, head_v_dim=dv,
        gdn_state=gdn_state, conv_state=conv_state,
    )
    assert torch.allclose(out_st, out_dyn, atol=1e-5, rtol=1e-5)
    for w_i in range(2):
        assert torch.allclose(conv_state[w_i], blks[w_i].linear_conv_state[0], atol=1e-5, rtol=1e-5)
        assert torch.allclose(gdn_state[w_i], blks[w_i].linear_affine[0][1].squeeze(0), atol=1e-5, rtol=1e-5)


def test_triton_fused_gdn_decode_recurrence():
    from sglang_omni.kernels.shared_cache_triton import fused_gdn_decode_recurrence

    dev = _get_test_device()
    torch.manual_seed(123)
    w, h, dk, dv = 4, 16, 128, 128
    q = torch.nn.functional.normalize(torch.randn(w, h, dk, device=dev), p=2, dim=-1) * (dk ** -0.5)
    k = torch.nn.functional.normalize(torch.randn(w, h, dk, device=dev), p=2, dim=-1)
    v = torch.randn(w, h, dv, device=dev)
    beta = torch.sigmoid(torch.randn(w, h, device=dev))
    decay = torch.exp(-torch.rand(w, h, device=dev) * 0.5)

    s_tri = torch.randn(w, h, dv, dk, device=dev, dtype=torch.float32)
    s_ref = s_tri.clone()

    out_tri = fused_gdn_decode_recurrence(q, k, v, beta, decay, s_tri)

    s_ref.mul_(decay.unsqueeze(-1).unsqueeze(-1))
    v_hat = torch.matmul(s_ref, k.unsqueeze(-1)).squeeze(-1)
    s_ref.add_((beta.unsqueeze(-1) * (v - v_hat)).unsqueeze(-1) * k.unsqueeze(-2))
    out_ref = torch.matmul(s_ref, q.unsqueeze(-1)).squeeze(-1)

    assert torch.allclose(out_tri, out_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(s_tri, s_ref, atol=1e-4, rtol=1e-4)


def test_gdn_verify_step_static_and_rollback():
    from sglang_omni.scheduling.shared_cache_gdn import (
        run_gdn_decode_step_static,
        run_gdn_verify_step_static,
    )

    dev = _get_test_device()
    torch.manual_seed(77)
    w, k_verify, nk, nv, dk, dv, ck = 2, 3, 2, 4, 8, 8, 4
    conv_dim = 2 * nk * dk + nv * dv
    cw = torch.randn(conv_dim, ck, device=dev) * 0.1
    a_log = torch.full((nv,), -0.5, device=dev)
    dt_bias = torch.zeros(nv, device=dev)
    qkv = torch.randn(w, k_verify, conv_dim, device=dev)
    aa = torch.randn(w, k_verify, nv, device=dev)
    bb = torch.randn(w, k_verify, nv, device=dev)

    s_ver = torch.zeros(w, nv, dv, dk, device=dev, dtype=torch.float32)
    c_ver = torch.zeros(w, conv_dim, ck, device=dev, dtype=torch.float32)
    s_hist = torch.zeros(k_verify, w, nv, dv, dk, device=dev, dtype=torch.float32)
    c_hist = torch.zeros(k_verify, w, conv_dim, ck, device=dev, dtype=torch.float32)

    out_ver = run_gdn_verify_step_static(
        qkv.reshape(w * k_verify, conv_dim),
        aa.reshape(w * k_verify, nv),
        bb.reshape(w * k_verify, nv),
        num_workers=w,
        k_verify=k_verify,
        conv_weights=cw,
        conv_bias=None,
        activation="silu",
        a_log=a_log,
        dt_bias=dt_bias,
        num_k_heads=nk,
        num_v_heads=nv,
        head_k_dim=dk,
        head_v_dim=dv,
        gdn_state=s_ver,
        conv_state=c_ver,
        gdn_state_hist=s_hist,
        conv_state_hist=c_hist,
    ).view(w, k_verify, nv, dv)

    s_seq = torch.zeros(w, nv, dv, dk, device=dev, dtype=torch.float32)
    c_seq = torch.zeros(w, conv_dim, ck, device=dev, dtype=torch.float32)
    for step in range(k_verify):
        out_s = run_gdn_decode_step_static(
            qkv[:, step].contiguous(),
            aa[:, step].contiguous(),
            bb[:, step].contiguous(),
            conv_weights=cw,
            conv_bias=None,
            activation="silu",
            a_log=a_log,
            dt_bias=dt_bias,
            num_k_heads=nk,
            num_v_heads=nv,
            head_k_dim=dk,
            head_v_dim=dv,
            gdn_state=s_seq,
            conv_state=c_seq,
        )
        assert torch.allclose(out_ver[:, step], out_s, atol=1e-4, rtol=1e-4)
        assert torch.allclose(s_hist[step], s_seq, atol=1e-4, rtol=1e-4)
        assert torch.allclose(c_hist[step], c_seq, atol=1e-4, rtol=1e-4)

    # Verify rollback for worker 0 -> accept 1, worker 1 -> accept 2
    s_ver[0].copy_(s_hist[0, 0])
    c_ver[0].copy_(c_hist[0, 0])
    s_ver[1].copy_(s_hist[1, 1])
    c_ver[1].copy_(c_hist[1, 1])

    s_chk0 = torch.zeros(1, nv, dv, dk, device=dev, dtype=torch.float32)
    c_chk0 = torch.zeros(1, conv_dim, ck, device=dev, dtype=torch.float32)
    run_gdn_decode_step_static(
        qkv[0:1, 0].contiguous(), aa[0:1, 0].contiguous(), bb[0:1, 0].contiguous(),
        conv_weights=cw, conv_bias=None, activation="silu",
        a_log=a_log, dt_bias=dt_bias, num_k_heads=nk, num_v_heads=nv,
        head_k_dim=dk, head_v_dim=dv, gdn_state=s_chk0, conv_state=c_chk0,
    )
    assert torch.allclose(s_ver[0:1], s_chk0, atol=1e-4, rtol=1e-4)
    assert torch.allclose(c_ver[0:1], c_chk0, atol=1e-4, rtol=1e-4)


def test_gdn_chunkwise_wy_equivalence():
    from sglang_omni.scheduling.shared_cache_gdn import (
        _chunkwise_wy_gdn,
        gdn_step_affine,
        update_gdn_affine_rank1,
    )

    dev = _get_test_device()
    torch.manual_seed(123)
    for t_len, csz in ((2, 8), (7, 8), (17, 16), (32, 32), (64, 64), (137, 64)):
        n_h, dk, dv = 3, 16, 12
        q = torch.randn(t_len, n_h, dk, device=dev) * (dk ** -0.5)
        k = torch.nn.functional.normalize(torch.randn(t_len, n_h, dk, device=dev), dim=-1)
        v = torch.randn(t_len, n_h, dv, device=dev)
        beta = torch.sigmoid(torch.randn(t_len, n_h, device=dev))
        g = -torch.nn.functional.softplus(torch.randn(t_len, n_h, device=dev)) * 0.2
        s0 = torch.randn(1, n_h, dv, dk, device=dev) * 0.1
        a0 = torch.randn(1, n_h, dk, dk, device=dev) * 0.1
        b0 = torch.randn(1, n_h, dv, dk, device=dev) * 0.1

        out_wy, s_wy, (a_wy, b_wy) = _chunkwise_wy_gdn(
            q, k, v, beta, g, s0.clone(), (a0.clone(), b0.clone()), chunk_size=csz
        )

        s_ref = s0.clone()
        a_ref, b_ref = a0.clone(), b0.clone()
        outs_ref = []
        for t in range(t_len):
            kt, vt, bt = k[t : t + 1], v[t : t + 1], beta[t : t + 1]
            dt = torch.exp(g[t : t + 1])
            s_ref = s_ref * dt.unsqueeze(-1).unsqueeze(-1)
            v_hat = torch.matmul(s_ref, kt.unsqueeze(-1)).squeeze(-1)
            s_ref = s_ref + (bt.unsqueeze(-1) * (vt - v_hat)).unsqueeze(-1) * kt.unsqueeze(-2)
            outs_ref.append(torch.matmul(s_ref, q[t : t + 1].unsqueeze(-1)).squeeze(-1))
            a_ref, b_ref = update_gdn_affine_rank1(a_ref, b_ref, kt, vt, bt, dt)
        out_ref = torch.cat(outs_ref, dim=0)

        assert torch.allclose(out_wy, out_ref, atol=1e-4, rtol=1e-4), f"out mismatch T={t_len}"
        assert torch.allclose(s_wy, s_ref, atol=1e-4, rtol=1e-4), f"state mismatch T={t_len}"
        assert torch.allclose(a_wy, a_ref, atol=1e-4, rtol=1e-4), f"A mismatch T={t_len}"
        assert torch.allclose(b_wy, b_ref, atol=1e-4, rtol=1e-4), f"B mismatch T={t_len}"

