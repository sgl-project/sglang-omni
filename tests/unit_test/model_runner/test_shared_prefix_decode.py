# SPDX-License-Identifier: Apache-2.0
"""Unit tests for generic shared reference-prefix decode attention."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest

from sglang_omni.model_runner import shared_prefix_decode


def make_req(rid: str, extra_key: str, input_ids: list[int], pool_idx: int):
    return SimpleNamespace(
        rid=rid,
        extra_key=extra_key,
        origin_input_ids=input_ids,
        kv=SimpleNamespace(req_pool_idx=pool_idx),
    )


def test_shared_prefix_env_and_cost_model() -> None:
    assert shared_prefix_decode.shared_prefix_tokens({}) == 0
    assert (
        shared_prefix_decode.shared_prefix_tokens(
            {shared_prefix_decode.SHARED_PREFIX_DECODE_ENV: "256"}
        )
        == 256
    )
    with pytest.raises(ValueError, match=shared_prefix_decode.SHARED_PREFIX_DECODE_ENV):
        shared_prefix_decode.shared_prefix_tokens(
            {shared_prefix_decode.SHARED_PREFIX_DECODE_ENV: "-1"}
        )

    assert not shared_prefix_decode.bucket_pays(batch=4, prefix_tokens=64)
    assert shared_prefix_decode.bucket_pays(batch=256, prefix_tokens=512)
    assert not shared_prefix_decode.group_pays(members=1, batch=8)
    assert shared_prefix_decode.group_pays(members=6, batch=8)


def test_shared_prefix_planner_selects_highest_saving_group() -> None:
    planner = shared_prefix_decode.SharedPrefixPlanner(min_prefix_tokens=2)

    # Single request per key -> no shared prefix plan.
    assert (
        planner.plan(
            [
                make_req("r0", "solo-a", [1, 2, 3, 4], 10),
                make_req("r1", "solo-b", [1, 2, 3, 4], 11),
            ]
        )
        is None
    )

    # Two groups: voice-a has 2 members * 4 tokens (saving=4),
    # voice-b has 3 members * 3 tokens (saving=6) -> voice-b wins.
    reqs = [
        make_req("a0", "voice-a", [10, 11, 12, 13, 99], 1),
        make_req("b0", "voice-b", [20, 21, 22, 88, 89], 2),
        make_req("a1", "voice-a", [10, 11, 12, 13, 77], 3),
        make_req("b1", "voice-b", [20, 21, 22, 70, 71], 4),
        make_req("b2", "voice-b", [20, 21, 22, 60, 61], 5),
    ]
    plan = planner.plan(reqs)
    assert plan == shared_prefix_decode.SharedPrefixPlan(
        leader_pool_idx=2,
        prefix_len=3,
        member_rows=(1, 3, 4),
    )


def test_install_attach_and_fail_closed_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeHybridAttnBackend:
        def __init__(self, decode_backend) -> None:
            self.decode_backend = decode_backend

    class FakeFlashInferAttnBackend:
        def __init__(
            self,
            *,
            num_wrappers: int = 1,
            page_size: int = 1,
            dequant: bool = False,
            translated: bool = False,
        ) -> None:
            self.num_wrappers = num_wrappers
            self.page_size = page_size
            self.decode_uses_dequant_workspace = dequant
            self.kv_index_translator = SimpleNamespace(reads_are_translated=translated)

    hybrid_mod = types.ModuleType("sglang.srt.layers.attention.hybrid_attn_backend")
    hybrid_mod.HybridAttnBackend = FakeHybridAttnBackend

    fi_mod = types.ModuleType("sglang.srt.layers.attention.flashinfer_backend")
    fi_mod.FlashInferAttnBackend = FakeFlashInferAttnBackend

    pool_mod = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    pool_mod.KVWriteLoc = object

    flashinfer_mod = types.ModuleType("flashinfer")
    flashinfer_mod.BatchPrefillWithPagedKVCacheWrapper = object
    cascade_mod = types.ModuleType("flashinfer.cascade")
    cascade_mod.merge_state = object

    for name, mod in [
        ("flashinfer", flashinfer_mod),
        ("flashinfer.cascade", cascade_mod),
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.layers", types.ModuleType("sglang.srt.layers")),
        (
            "sglang.srt.layers.attention",
            types.ModuleType("sglang.srt.layers.attention"),
        ),
        ("sglang.srt.layers.attention.hybrid_attn_backend", hybrid_mod),
        ("sglang.srt.layers.attention.flashinfer_backend", fi_mod),
        ("sglang.srt.mem_cache", types.ModuleType("sglang.srt.mem_cache")),
        ("sglang.srt.mem_cache.memory_pool", pool_mod),
    ]:
        monkeypatch.setitem(sys.modules, name, mod)

    shared_prefix_decode.shared_prefix_backend_class.cache_clear()

    env_off = {shared_prefix_decode.SHARED_PREFIX_DECODE_ENV: "0"}
    env_on = {shared_prefix_decode.SHARED_PREFIX_DECODE_ENV: "256"}

    backend = FakeFlashInferAttnBackend()
    runner = SimpleNamespace(attn_backend=FakeHybridAttnBackend(backend))
    assert not shared_prefix_decode.install(runner, environment=env_off)
    assert shared_prefix_decode.attach(runner, environment=env_off) is None

    # Unsupported backend / config fails closed when opted in.
    with pytest.raises(RuntimeError, match="FlashInfer"):
        shared_prefix_decode.install(
            SimpleNamespace(attn_backend=SimpleNamespace()), environment=env_on
        )
    with pytest.raises(RuntimeError, match="page size 1"):
        shared_prefix_decode.install(
            SimpleNamespace(attn_backend=FakeFlashInferAttnBackend(page_size=16)),
            environment=env_on,
        )

    # Valid FlashInfer backend inside HybridAttnBackend installs and attaches cleanly.
    assert shared_prefix_decode.install(runner, environment=env_on)
    handle = shared_prefix_decode.attach(runner, environment=env_on)
    assert handle is not None

    reqs = [
        make_req("r0", "v1", [1, 2, 3, 4], 7),
        make_req("r1", "v1", [1, 2, 3, 9], 8),
    ]
    handle.before_decode(reqs)
    assert backend.shared_prefix_plan == shared_prefix_decode.SharedPrefixPlan(
        leader_pool_idx=7,
        prefix_len=3,
        member_rows=(0, 1),
    )
