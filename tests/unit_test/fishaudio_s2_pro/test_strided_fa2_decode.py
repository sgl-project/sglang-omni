# SPDX-License-Identifier: Apache-2.0
"""Unit tests for zero-copy strided Q FlashInfer FA2 decode."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.fishaudio_s2_pro import strided_fa2_decode


def make_stub_sglang_modules(monkeypatch: pytest.MonkeyPatch):
    """Install minimal SGLang attention backend stubs for CPU-only unit tests."""

    class FakeHybridAttnBackend:
        def __init__(self, decode_backend) -> None:
            self.decode_backend = decode_backend

    class FakeFlashInferAttnBackend:
        def __init__(self, *, decode_wrapper, dequant: bool = False) -> None:
            self.decode_uses_dequant_workspace = dequant
            self.forward_metadata = SimpleNamespace(
                decode_wrappers=[decode_wrapper],
                swa_out_cache_loc=None,
            )
            self.kv_writes: list[tuple] = []
            self.super_calls = 0
            self.token_to_kv_pool = SimpleNamespace(
                set_kv_buffer=lambda *args: self.kv_writes.append(args),
                get_kv_buffer=lambda layer_id: f"kv-{layer_id}",
            )

        def _get_wrapper_idx(self, layer) -> int:
            del layer
            return 0

        def _kv_write_scales(self, layer) -> tuple:
            del layer
            return ()

        def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
            del k, v, forward_batch, save_kv_cache
            self.super_calls += 1
            return torch.full(
                (q.shape[0], layer.tp_q_head_num * layer.head_dim),
                -1.0,
                dtype=q.dtype,
            )

    class FakeKVWriteLoc:
        @staticmethod
        def for_layer(forward_batch, layer, *, swa_loc=None):
            return ("loc", forward_batch, layer.layer_id, swa_loc)

    hybrid_mod = types.ModuleType("sglang.srt.layers.attention.hybrid_attn_backend")
    hybrid_mod.HybridAttnBackend = FakeHybridAttnBackend

    fi_mod = types.ModuleType("sglang.srt.layers.attention.flashinfer_backend")
    fi_mod.FlashInferAttnBackend = FakeFlashInferAttnBackend

    log_mod = types.ModuleType("sglang.kernels.kernel_api_logging")
    log_mod.debug_kernel_api = lambda fn: fn

    pool_mod = types.ModuleType("sglang.srt.mem_cache.memory_pool")
    pool_mod.KVWriteLoc = FakeKVWriteLoc

    for name, mod in [
        ("sglang", types.ModuleType("sglang")),
        ("sglang.kernels", types.ModuleType("sglang.kernels")),
        ("sglang.kernels.kernel_api_logging", log_mod),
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

    strided_fa2_decode.strided_backend_class.cache_clear()
    return FakeHybridAttnBackend, FakeFlashInferAttnBackend


def test_strided_fa2_decode_consumes_strided_q_without_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    FakeHybridAttnBackend, FakeFlashInferAttnBackend = make_stub_sglang_modules(
        monkeypatch
    )

    seen: list[tuple[torch.Tensor, object]] = []

    class FakeWrapper:
        def __init__(self) -> None:
            self._backend = "fa2"  # noqa: leading-underscore
            self._jit_module = None  # noqa: leading-underscore

        def forward(
            self,
            q,
            kv_cache,
            *,
            sm_scale,
            logits_soft_cap,
            k_scale,
            v_scale,
        ):
            del sm_scale, logits_soft_cap, k_scale, v_scale
            seen.append((q, kv_cache))
            return q.contiguous()

    backend = FakeFlashInferAttnBackend(decode_wrapper=FakeWrapper())
    runner = SimpleNamespace(attn_backend=FakeHybridAttnBackend(backend))
    assert strided_fa2_decode.install(runner)

    # Non-FlashInfer backends must be left untouched.
    other_runner = SimpleNamespace(attn_backend=SimpleNamespace())
    assert not strided_fa2_decode.install(other_runner)

    # Slice Q from a fused QKV buffer so Q is strided along dim 0 with stride(-1) == 1.
    qkv = torch.randn(4, 16 + 8 + 8)
    q, k, v = qkv.split([16, 8, 8], dim=-1)
    assert not q.is_contiguous()
    assert q.stride(-1) == 1

    layer = SimpleNamespace(
        layer_id=3,
        tp_q_head_num=4,
        head_dim=4,
        scaling=0.5,
        logit_cap=0.0,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )

    out = backend.forward_decode(q, k, v, layer, "fb", save_kv_cache=True)
    assert backend.super_calls == 0
    assert len(backend.kv_writes) == 1
    assert len(seen) == 1
    q_passed, kv_passed = seen[0]
    assert q_passed.shape == (4, 4, 4)
    assert q_passed.data_ptr() == q.data_ptr()
    assert kv_passed == "kv-3"
    torch.testing.assert_close(out, q)

    # save_kv_cache=False must skip writing KV cache.
    backend.forward_decode(q, k, v, layer, "fb", save_kv_cache=False)
    assert len(backend.kv_writes) == 1


@pytest.mark.parametrize(
    ("wrapper_backend", "jit_module", "dequant", "non_unit_last_stride"),
    [
        ("fa3", None, False, False),
        ("fa2", object(), False, False),
        ("fa2", None, True, False),
        ("fa2", None, False, True),
    ],
)
def test_strided_fa2_decode_falls_back_on_unsupported_configs(
    monkeypatch: pytest.MonkeyPatch,
    wrapper_backend: str,
    jit_module: object,
    dequant: bool,
    non_unit_last_stride: bool,
) -> None:
    _, FakeFlashInferAttnBackend = make_stub_sglang_modules(monkeypatch)
    wrapper = SimpleNamespace(_backend=wrapper_backend, _jit_module=jit_module)
    backend = FakeFlashInferAttnBackend(decode_wrapper=wrapper, dequant=dequant)
    assert strided_fa2_decode.install(SimpleNamespace(attn_backend=backend))

    q = torch.randn(4, 16)
    if non_unit_last_stride:
        q = q.t()
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=4,
        head_dim=4,
        scaling=0.5,
        logit_cap=0.0,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )
    out = backend.forward_decode(q, None, None, layer, "fb", save_kv_cache=False)
    assert backend.super_calls == 1
    assert torch.all(out == -1.0)
