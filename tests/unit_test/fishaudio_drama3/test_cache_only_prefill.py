# SPDX-License-Identifier: Apache-2.0
"""KV-write-only prefill path that keeps every tower layer in the graph layer list."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.radix_attention import RadixAttention

from sglang_omni.models.fishaudio_drama3 import tower_prefill
from sglang_omni.models.fishaudio_drama3.audio_decoder import AudioDecoder
from sglang_omni.models.fishaudio_drama3.decoder_layers import (
    DecoderLayer,
    InterleavedRotaryEmbedding,
)
from sglang_omni.models.fishaudio_drama3.hf_config import FishOmniConfig
from tests.unit_test.fishaudio_drama3.dense_attention import DenseAttention
from tests.unit_test.fishaudio_drama3.test_audio_decoder import torch_fused_op_backend
from tests.unit_test.fishaudio_drama3.test_hf_config import fish_config_dict


def build_decoder(*, cache_only: bool) -> AudioDecoder:
    return AudioDecoder(
        FishOmniConfig(**fish_config_dict()),
        prefill_cache_only_last_layer=cache_only,
    )


def prefill_inputs(decoder: AudioDecoder) -> tuple[torch.Tensor, ...]:
    rows = 3
    hidden = torch.randn(rows, decoder.residual_layers[0].eh_proj.in_features // 2)
    # input_frames/next_frames: [main token, code 0, ..., code num_codebooks - 1]
    width = 1 + decoder.num_codebooks
    input_frames = torch.randint(0, 8, (rows, width))
    next_frames = torch.randint(0, 8, (rows, width))
    positions = torch.arange(rows, dtype=torch.int64)
    return hidden, positions, input_frames, next_frames


def test_rotate_key_matches_full_rope() -> None:
    config = FishOmniConfig(**fish_config_dict()).audio_decoder_config
    rope = InterleavedRotaryEmbedding(config, max_position=16)
    positions = torch.tensor([0, 2, 5], dtype=torch.int64)
    key = torch.randn(3, 2 * config.head_dim, dtype=torch.bfloat16)
    query = torch.zeros_like(key)

    _, rotated_key = rope(positions, query.clone(), key.clone())
    rotated_key_only = rope.rotate_key(positions, key.clone())

    assert torch.equal(rotated_key, rotated_key_only)


def test_cache_only_prefill_matches_full_kv_and_skips_discarded_compute() -> None:
    with torch_fused_op_backend():
        check_cache_only_prefill_matches_full_kv()


def check_cache_only_prefill_matches_full_kv() -> None:
    full = build_decoder(cache_only=False)
    pruned = build_decoder(cache_only=True)
    pruned.load_state_dict(full.state_dict())
    hidden, positions, input_frames, next_frames = prefill_inputs(full)
    attention = DenseAttention(
        head_count=full.residual_layers[0].self_attn.head_count,
        kv_head_count=full.residual_layers[0].self_attn.kv_head_count,
        head_dim=full.residual_layers[0].self_attn.head_dim,
    )
    attention.bind(["a", "b", "c"], [0, 1, 2])
    full.prefill(hidden, positions, input_frames, next_frames, attention)
    baseline_entries = {key: list(value) for key, value in attention.entries.items()}

    calls: list[str] = []
    last_layer: DecoderLayer = pruned.residual_layers[-1]
    for name in (
        "post_attention_layernorm",
        "final_layernorm",
    ):
        getattr(last_layer, name).register_forward_hook(
            lambda *_args, _name=name: calls.append(_name)
        )
    last_layer.mlp.register_forward_hook(lambda *_args: calls.append("mlp"))
    last_layer.self_attn.o_proj.register_forward_hook(
        lambda *_args: calls.append("o_proj")
    )
    last_layer.self_attn.q_norm.register_forward_hook(
        lambda *_args: calls.append("q_norm")
    )

    attention.entries.clear()
    pruned.prefill(hidden, positions, input_frames, next_frames, attention)

    assert calls == []
    assert set(attention.entries) == set(baseline_entries)
    for layer_key, expected in baseline_entries.items():
        actual = attention.entries[layer_key]
        assert len(actual) == len(expected)
        for (exp_pos, exp_k, exp_v), (act_pos, act_k, act_v) in zip(expected, actual):
            assert exp_pos == act_pos
            assert torch.equal(act_k, exp_k)
            assert torch.equal(act_v, exp_v)


def test_paged_tower_attention_store_key_value(monkeypatch) -> None:
    layer = RadixAttention(
        num_heads=4, head_dim=8, scaling=0.5, num_kv_heads=2, layer_id=40
    )
    layer.k_scale_float = 1.5
    layer.v_scale_float = 2.0
    calls: list[tuple] = []

    class FakePool:
        def set_kv_buffer(self, *args, **kwargs):
            calls.append((args, kwargs))

    fake_backend = object.__new__(HybridLinearAttnBackend)
    fake_backend.token_to_kv_pool = FakePool()

    forward_batch = SimpleNamespace(
        out_cache_loc=torch.tensor([7, 9]), out_cache_loc_is_physical=False
    )
    monkeypatch.setattr(tower_prefill, "get_attn_backend", lambda: fake_backend)
    attention = tower_prefill.PagedTowerAttention(
        torch.nn.ModuleList([layer]), forward_batch
    )
    key = torch.randn(2, 2 * 8)
    value = torch.randn(2, 2 * 8)
    attention.store_key_value(0, key, value)

    assert len(calls) == 1
    (passed_layer, loc_info, cache_k, cache_v), kwargs = calls[0]
    assert passed_layer is layer
    assert torch.equal(loc_info.loc, forward_batch.out_cache_loc)
    assert cache_k.shape == (2, 2, 8)
    assert cache_v.shape == (2, 2, 8)
    assert torch.equal(cache_k, key.view(2, 2, 8))
    assert torch.equal(cache_v, value.view(2, 2, 8))
    assert kwargs == {"k_scale": 1.5, "v_scale": 2.0}
