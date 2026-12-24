# SPDX-License-Identifier: Apache-2.0
"""CPU tests for Fish Audio S2-Pro.

These drive CPUOmniPlatform directly, so the CPU contract is checked on
accelerator hosts too.
"""

from __future__ import annotations

import math

import pytest
import torch

from sglang_omni.models.fishaudio_s2_pro import engine_builder as engine_builder_module
from sglang_omni.models.fishaudio_s2_pro.engine_builder import FishS2ProEngineBuilder
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.audio_decoder import (  # noqa: E501
    FishQwen3AudioDecoder,
    sdpa_kvcache_attention,
)
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.text2semantic.configuration import (  # noqa: E501
    FishQwen3AudioDecoderConfig,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.scheduling import stage_kv_budget

NUM_CODEBOOKS = 4
CODEBOOK_SIZE = 32
HEAD_DIM = 16
NUM_HEADS = 4
NUM_KV_HEADS = 2


def tiny_audio_decoder() -> FishQwen3AudioDecoder:
    config = FishQwen3AudioDecoderConfig(
        dim=NUM_HEADS * HEAD_DIM,
        text_dim=NUM_HEADS * HEAD_DIM,
        n_layer=2,
        n_head=NUM_HEADS,
        n_local_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        intermediate_size=2 * NUM_HEADS * HEAD_DIM,
        num_codebooks=NUM_CODEBOOKS,
        vocab_size=CODEBOOK_SIZE,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        return FishQwen3AudioDecoder(config).eval()


def reference_gqa_attention(
    query: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    query_heads = query.transpose(1, 2)
    group = query.shape[2] // keys.shape[2]
    key_heads = keys.transpose(1, 2).repeat_interleave(group, dim=1)
    value_heads = values.transpose(1, 2).repeat_interleave(group, dim=1)
    scores = query_heads @ key_heads.transpose(-1, -2) / math.sqrt(query.shape[-1])
    return (scores.softmax(dim=-1) @ value_heads).transpose(1, 2)


def cpu_builder(monkeypatch: pytest.MonkeyPatch) -> FishS2ProEngineBuilder:
    monkeypatch.setattr(engine_builder_module, "current_platform", CPUOmniPlatform())
    builder = FishS2ProEngineBuilder(max_new_tokens=256, ras_window=16)
    builder.gpu_id = 0
    return builder


def test_cpu_generation_defaults_leave_graphs_and_compile_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = cpu_builder(monkeypatch).generation_defaults(dtype="bfloat16")

    assert defaults["disable_cuda_graph"] is True
    assert defaults["enable_torch_compile"] is False
    assert defaults["dtype"] == "bfloat16"
    assert (
        defaults["max_running_requests"]
        == engine_builder_module.CPU_MAX_RUNNING_REQUESTS
    )
    assert "mem_fraction_static" not in defaults


def test_cpu_overrides_cap_the_kv_pool_and_leave_the_backend_to_sglang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = cpu_builder(monkeypatch)
    overrides: dict[str, object] = {"max_running_requests": 16}

    builder.adjust_overrides(overrides)

    assert overrides == {
        "max_running_requests": 16,
        "max_total_tokens": 16 * builder.context_length,
    }


@pytest.mark.parametrize(
    "requested", [{"max_total_tokens": 4096}, {"max_total_tokens": 1 << 20}]
)
def test_cpu_overrides_keep_a_requested_token_cap(
    monkeypatch: pytest.MonkeyPatch, requested: dict[str, object]
) -> None:
    builder = cpu_builder(monkeypatch)
    overrides = dict(requested)

    builder.adjust_overrides(overrides)

    assert overrides == requested


def test_cpu_overrides_defer_to_a_declared_kv_byte_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = cpu_builder(monkeypatch)
    monkeypatch.setattr(
        stage_kv_budget, "peek_stage_kv_cache_bytes", lambda: 2 * 1024**3
    )
    overrides: dict[str, object] = {}

    builder.adjust_overrides(overrides)

    assert overrides == {}


def test_cpu_fast_ar_attention_matches_written_out_attention() -> None:
    cuda_was_initialized = torch.cuda.is_initialized()
    torch.manual_seed(3)
    batch_size = 2
    k_cache = torch.zeros(batch_size, NUM_CODEBOOKS + 1, NUM_KV_HEADS, HEAD_DIM)
    v_cache = torch.zeros(batch_size, NUM_CODEBOOKS + 1, NUM_KV_HEADS, HEAD_DIM)

    for cache_position in range(NUM_CODEBOOKS):
        q = torch.randn(batch_size, 1, NUM_HEADS, HEAD_DIM)
        k = torch.randn(batch_size, 1, NUM_KV_HEADS, HEAD_DIM)
        v = torch.randn(batch_size, 1, NUM_KV_HEADS, HEAD_DIM)

        output = sdpa_kvcache_attention(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            cache_position=cache_position,
        )

        cache_end = cache_position + 1
        expected = reference_gqa_attention(
            q, k_cache[:, :cache_end], v_cache[:, :cache_end]
        )
        assert output.shape == q.shape
        assert output.device.type == "cpu"
        assert torch.cuda.is_initialized() == cuda_was_initialized
        torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(k_cache[:, cache_position:cache_end], k)
        torch.testing.assert_close(v_cache[:, cache_position:cache_end], v)


def test_cpu_fast_ar_attention_rejects_what_it_cannot_serve() -> None:
    q = torch.randn(1, 1, NUM_HEADS, HEAD_DIM)
    k = torch.randn(1, 1, NUM_KV_HEADS, HEAD_DIM)
    k_cache = torch.zeros(1, NUM_CODEBOOKS + 1, NUM_KV_HEADS, HEAD_DIM)
    v_cache = torch.zeros(1, NUM_CODEBOOKS + 1, NUM_KV_HEADS, HEAD_DIM)

    with pytest.raises(ValueError, match="requires k and v"):
        sdpa_kvcache_attention(
            q=q, k_cache=k_cache, v_cache=v_cache, k=None, v=None, cache_position=0
        )
    with pytest.raises(ValueError, match="requires cache_position"):
        sdpa_kvcache_attention(
            q=q, k_cache=k_cache, v_cache=v_cache, k=k, v=k, cache_position=-1
        )
    with pytest.raises(ValueError, match="single-token query"):
        sdpa_kvcache_attention(
            q=torch.randn(1, 2, NUM_HEADS, HEAD_DIM),
            k_cache=k_cache,
            v_cache=v_cache,
            k=torch.randn(1, 2, NUM_KV_HEADS, HEAD_DIM),
            v=torch.randn(1, 2, NUM_KV_HEADS, HEAD_DIM),
            cache_position=0,
        )


def test_audio_decoder_generates_every_codebook_on_cpu() -> None:
    cuda_was_initialized = torch.cuda.is_initialized()
    decoder = tiny_audio_decoder()
    batch_size = 2
    decoder.setup_caches(max_batch_size=batch_size, dtype=torch.float32)

    assert all(parameter.device.type == "cpu" for parameter in decoder.parameters())
    assert all(buffer.device.type == "cpu" for buffer in decoder.buffers())
    assert decoder.kv_cache_max_batch_size == batch_size

    hidden_states = torch.randn(batch_size, 1, decoder.config.dim)
    decoder.reset_caches()
    codes: list[torch.Tensor] = []
    with torch.no_grad():
        logits = decoder.forward_kvcached(hidden_states, codebook_idx=0)
        for codebook_index in range(1, NUM_CODEBOOKS):
            token = torch.argmax(logits[:, 0, :CODEBOOK_SIZE], dim=-1)
            codes.append(token)
            logits = decoder.forward_kvcached(
                decoder.embeddings(token).unsqueeze(1), codebook_idx=codebook_index
            )

    stacked = torch.stack(codes, dim=1)
    assert stacked.shape == (batch_size, NUM_CODEBOOKS - 1)
    assert stacked.dtype == torch.long
    assert int(stacked.min()) >= 0
    assert int(stacked.max()) < CODEBOOK_SIZE
    assert logits.isfinite().all()
    assert torch.cuda.is_initialized() == cuda_was_initialized
    k_cache = decoder.layers[0].attention.kv_cache.k_cache
    assert bool((k_cache[:, NUM_CODEBOOKS - 1] != 0).any())
    assert bool((k_cache[:, NUM_CODEBOOKS:] == 0).all())
