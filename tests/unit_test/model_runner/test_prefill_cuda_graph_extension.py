# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from types import SimpleNamespace

import pytest
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    has_standard_gqa_for_all_local_layers,
    index_attention_layers_by_global_id,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    compute_attention_and_moe_layers,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.runtime_context import get_context
from torch import nn

import sglang_omni.model_runner.sglang_model_runner as sglang_model_runner
import sglang_omni.models.cohere_asr_v2.engine_builder as cohere_asr_v2_engine_builder
import sglang_omni.models.cohere_asr_v2.sglang_model as cohere_asr_v2_model_module
from sglang_omni.model_runner.request_id_prefill_cuda_graph_runner import (
    RequestIdPrefillCudaGraphRunner,
)
from sglang_omni.model_runner.sglang_model_runner import SGLModelRunner
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2DecoderConfig,
)
from sglang_omni.models.cohere_asr_v2.engine_builder import CohereAsrV2EngineBuilder
from sglang_omni.models.cohere_asr_v2.prefill_cuda_graph import (
    CohereAsrV2PrefillCudaGraphRunner,
)
from sglang_omni.models.cohere_asr_v2.request_builders import (
    DECODER_PROMPT_LENGTH,
    build_decoder_prompt_ids,
)
from sglang_omni.models.cohere_asr_v2.sglang_model import (
    CohereAsrV2Decoder,
    CohereAsrV2ForConditionalGeneration,
)

BACKBONE_LAYER_COUNT = 2
EXTRA_LAYER_COUNT = 2


def attention_layer(layer_id: int) -> RadixAttention:
    return RadixAttention(
        num_heads=2, head_dim=4, scaling=0.5, num_kv_heads=1, layer_id=layer_id
    )


def backbone_layer_model() -> nn.Module:
    layer_model = nn.Module()
    layer_model.layers = nn.ModuleList()
    for layer_id in range(BACKBONE_LAYER_COUNT):
        decoder_layer = nn.Module()
        decoder_layer.self_attn = nn.Module()
        decoder_layer.self_attn.attn = attention_layer(layer_id)
        layer_model.layers.append(decoder_layer)
    return layer_model


def extra_attention_layers() -> list[RadixAttention]:
    return [
        attention_layer(BACKBONE_LAYER_COUNT + index)
        for index in range(EXTRA_LAYER_COUNT)
    ]


def build_runner(monkeypatch: pytest.MonkeyPatch) -> SGLModelRunner:
    monkeypatch.setattr(SGLModelRunner, "register_omni_model", lambda self: None)
    monkeypatch.setattr(
        sglang_model_runner,
        "get_schedule",
        lambda: SimpleNamespace(mem_fraction_static=0.5),
    )
    monkeypatch.setattr(ModelRunner, "__init__", lambda self, **fields: None)
    with get_context().override_server_args():
        return SGLModelRunner(
            model_config=None,
            server_args=None,
            gpu_id=0,
            nccl_port=0,
        )


def prefill_backend(backend: str) -> CudaGraphConfig:
    return CudaGraphConfig(decode=PhaseConfig(), prefill=PhaseConfig(backend=backend))


@pytest.mark.parametrize("backend", ["breakable"])
def test_default_runner_keeps_upstream_prefill_graph_layers_and_runner(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    runner = build_runner(monkeypatch)
    layer_model = backbone_layer_model()

    with get_context().override_server_args(cuda_graph_config=prefill_backend(backend)):
        assert runner.get_cuda_graph_layers(
            layer_model
        ) == compute_attention_and_moe_layers(layer_model)
        assert runner.prefill_cuda_graph_runner_cls() is None


def test_breakable_prefill_graph_layers_cover_registered_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = build_runner(monkeypatch)
    layer_model = backbone_layer_model()
    upstream_layers = compute_attention_and_moe_layers(layer_model)
    extra_layers = extra_attention_layers()
    runner.extra_prefill_graph_attention_layers = extra_layers

    with get_context().override_server_args(
        cuda_graph_config=prefill_backend("breakable")
    ):
        layers = runner.get_cuda_graph_layers(layer_model)
    indexed_layers, indexed_companions = index_attention_layers_by_global_id(
        layers.attention_layers, layers.mha_companion_layers, layer_model
    )

    assert layers.attention_layers == upstream_layers.attention_layers + extra_layers
    assert layers.mha_companion_layers == [None] * (
        BACKBONE_LAYER_COUNT + EXTRA_LAYER_COUNT
    )
    assert layers.moe_layers == upstream_layers.moe_layers
    assert layers.moe_fusions == upstream_layers.moe_fusions
    assert layers.dsa_indexers == upstream_layers.dsa_indexers
    assert [layer.layer_id for layer in indexed_layers] == list(
        range(BACKBONE_LAYER_COUNT + EXTRA_LAYER_COUNT)
    )
    assert indexed_companions == [None] * (BACKBONE_LAYER_COUNT + EXTRA_LAYER_COUNT)
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=len(indexed_layers),
        start_layer=0,
        end_layer=BACKBONE_LAYER_COUNT + EXTRA_LAYER_COUNT,
    )
    assert not has_standard_gqa_for_all_local_layers(
        attention_layer_count=len(upstream_layers.attention_layers),
        start_layer=0,
        end_layer=BACKBONE_LAYER_COUNT + EXTRA_LAYER_COUNT,
    )


@pytest.mark.parametrize("backend", ["full"])
def test_registrations_apply_only_to_breakable_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    runner = build_runner(monkeypatch)
    layer_model = backbone_layer_model()
    runner.extra_prefill_graph_attention_layers = extra_attention_layers()
    runner.prefill_graph_runner_class = RequestIdPrefillCudaGraphRunner

    with get_context().override_server_args(cuda_graph_config=prefill_backend(backend)):
        assert runner.get_cuda_graph_layers(
            layer_model
        ) == compute_attention_and_moe_layers(layer_model)
        assert runner.prefill_cuda_graph_runner_cls() is None


def test_registered_runner_class_takes_precedence_over_whisper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = build_runner(monkeypatch)
    runner.model_arch_override = "WhisperForConditionalGeneration"
    runner.prefill_graph_runner_class = RequestIdPrefillCudaGraphRunner

    with get_context().override_server_args(
        cuda_graph_config=prefill_backend("breakable")
    ):
        assert runner.prefill_cuda_graph_runner_cls() is RequestIdPrefillCudaGraphRunner


def test_runners_do_not_share_prefill_graph_registrations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_runner = build_runner(monkeypatch)
    second_runner = build_runner(monkeypatch)

    first_runner.extra_prefill_graph_attention_layers.extend(extra_attention_layers())
    first_runner.prefill_graph_runner_class = RequestIdPrefillCudaGraphRunner

    assert second_runner.extra_prefill_graph_attention_layers == []
    assert second_runner.prefill_graph_runner_class is None


def test_request_id_prefill_runner_carries_request_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = object.__new__(RequestIdPrefillCudaGraphRunner)
    static_batch = SimpleNamespace(rids=None, extend_num_tokens=5)
    live_batch = SimpleNamespace(rids=["first", "second"], extend_num_tokens=5)
    monkeypatch.setattr(
        RequestIdPrefillCudaGraphRunner.__mro__[1],
        "load_batch",
        lambda self, forward_batch, **kwargs: (static_batch, SharedReadEnds.UNKNOWN),
    )

    replay_batch, shared_read_ends = runner.load_batch(live_batch)

    assert replay_batch is static_batch
    assert shared_read_ends is SharedReadEnds.UNKNOWN
    assert replay_batch.rids is live_batch.rids
    assert replay_batch.extend_num_tokens == 5


COHERE_DECODER_LAYER_COUNT = 2


def cohere_asr_v2_model(
    monkeypatch: pytest.MonkeyPatch,
) -> CohereAsrV2ForConditionalGeneration:
    """The real model class around a small decoder; the encoder plays no part here."""
    # SGLang's rotary embedding needs a GPU kernel to construct.
    monkeypatch.setattr(
        cohere_asr_v2_model_module, "get_rope", lambda *args, **kwargs: nn.Identity()
    )
    decoder = CohereAsrV2Decoder(
        CohereAsrV2DecoderConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=COHERE_DECODER_LAYER_COUNT,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            intermediate_size=32,
            max_position_embeddings=64,
        )
    )
    model = CohereAsrV2ForConditionalGeneration.__new__(
        CohereAsrV2ForConditionalGeneration
    )
    nn.Module.__init__(model)
    model.decoder = decoder
    return model


def cohere_asr_v2_builder(
    *, enable_prefill_cuda_graph: bool = True
) -> CohereAsrV2EngineBuilder:
    return CohereAsrV2EngineBuilder(
        max_running_requests=4,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=True,
        pre_lm_max_batch_size=8,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=True,
        enable_prefill_cuda_graph=enable_prefill_cuda_graph,
    )


def test_cohere_asr_v2_decoder_is_its_prefill_graph_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = cohere_asr_v2_model(monkeypatch)

    assert resolve_language_model(model) is model.decoder
    # A second child module would put the decoder's weights under two names.
    assert [name for name, _ in model.named_children()] == ["decoder"]


def test_cohere_asr_v2_registers_every_decoder_attention_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = build_runner(monkeypatch)
    model = cohere_asr_v2_model(monkeypatch)
    runner.model = model
    monkeypatch.setattr(
        cohere_asr_v2_engine_builder,
        "get_prefill_cuda_graph_backend",
        lambda server_args: "breakable",
    )
    cohere_asr_v2_builder().setup_model(
        model_worker=SimpleNamespace(model_runner=runner),
        checkpoint_dir="",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )
    attention_layer_count = 2 * COHERE_DECODER_LAYER_COUNT

    with get_context().override_server_args(
        cuda_graph_config=prefill_backend("breakable")
    ):
        layers = runner.get_cuda_graph_layers(model.decoder)
        runner_class = runner.prefill_cuda_graph_runner_cls()
    indexed_layers, indexed_companions = index_attention_layers_by_global_id(
        layers.attention_layers, layers.mha_companion_layers, model.decoder
    )

    assert runner_class is CohereAsrV2PrefillCudaGraphRunner
    # SGLang's own layer discovery finds no attention in these decoder layers.
    assert compute_attention_and_moe_layers(model.decoder).attention_layers == [
        None
    ] * (COHERE_DECODER_LAYER_COUNT)
    assert [layer.layer_id for layer in indexed_layers] == list(
        range(attention_layer_count)
    )
    assert [layer.is_cross_attention for layer in indexed_layers] == [False] * (
        COHERE_DECODER_LAYER_COUNT
    ) + [True] * COHERE_DECODER_LAYER_COUNT
    assert indexed_companions == [None] * attention_layer_count
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=len(indexed_layers),
        start_layer=0,
        end_layer=attention_layer_count,
    )


def test_cohere_asr_v2_registers_nothing_without_breakable_prefill_graphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = build_runner(monkeypatch)
    runner.model = cohere_asr_v2_model(monkeypatch)
    monkeypatch.setattr(
        cohere_asr_v2_engine_builder,
        "get_prefill_cuda_graph_backend",
        lambda server_args: "disabled",
    )
    cohere_asr_v2_builder().setup_model(
        model_worker=SimpleNamespace(model_runner=runner),
        checkpoint_dir="",
        device="cpu",
        gpu_id=0,
        server_args=SimpleNamespace(),
    )

    assert runner.extra_prefill_graph_attention_layers == []
    assert runner.prefill_graph_runner_class is None


@pytest.mark.parametrize("enabled", [True, False])
def test_cohere_asr_v2_prefill_graph_policy(enabled: bool) -> None:
    builder = cohere_asr_v2_builder(enable_prefill_cuda_graph=enabled)
    defaults = builder.generation_defaults(dtype="bfloat16")
    overrides: dict[str, object] = {**defaults}

    builder.adjust_overrides(overrides)

    if enabled:
        assert defaults["cuda_graph_backend_prefill"] == "breakable"
        # One unpadded bucket per request count, so a replay runs the
        # eager prefill's shapes.
        assert overrides["cuda_graph_bs_prefill"] == [6, 12, 18, 24]
        assert overrides["cuda_graph_max_bs_prefill"] == 24
    else:
        assert defaults["cuda_graph_backend_prefill"] == "disabled"
        assert "cuda_graph_bs_prefill" not in overrides


def test_cohere_asr_v2_prefill_graph_buckets_fit_the_prefill_budget() -> None:
    assert cohere_asr_v2_builder_buckets(max_prefill_tokens=15) == [6, 12]
    assert cohere_asr_v2_builder_buckets(max_prefill_tokens=None) == [6, 12, 18, 24]

    overrides: dict[str, object] = {
        "cuda_graph_backend_prefill": "breakable",
        "cuda_graph_bs_prefill": [8, 16],
        "max_running_requests": 4,
        "max_prefill_tokens": 6144,
    }
    cohere_asr_v2_builder().adjust_overrides(overrides)
    assert overrides["cuda_graph_bs_prefill"] == [8, 16]


def cohere_asr_v2_builder_buckets(*, max_prefill_tokens: int | None) -> list[int]:
    return cohere_asr_v2_engine_builder.prefill_cuda_graph_token_buckets(
        max_running_requests=4, max_prefill_tokens=max_prefill_tokens
    )


@pytest.mark.parametrize("language", [None, "en"])
def test_cohere_asr_v2_decoder_prompt_has_the_bucket_length(
    language: str | None,
) -> None:
    tokenizer = SimpleNamespace(
        unk_token_id=-1,
        convert_tokens_to_ids=lambda tokens: list(range(len(tokens))),
    )

    prompt_ids = build_decoder_prompt_ids(tokenizer, language, "verbatim")

    assert len(prompt_ids) == DECODER_PROMPT_LENGTH


def test_cohere_asr_v2_prefill_runner_carries_encoder_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = object.__new__(CohereAsrV2PrefillCudaGraphRunner)
    runner.device = "cpu"
    static_batch = SimpleNamespace(
        encoder_lens_cpu=None, encoder_cached=None, encoder_out_cache_loc=None
    )
    live_batch = SimpleNamespace(
        encoder_lens_cpu=[3, 5],
        encoder_cached=[False, True],
        encoder_out_cache_loc=object(),
    )
    monkeypatch.setattr(
        PrefillCudaGraphRunner,
        "load_batch",
        lambda self, forward_batch, **kwargs: (static_batch, SharedReadEnds.UNKNOWN),
    )
    monkeypatch.setattr(
        PrefillCudaGraphRunner,
        "capture_prepare",
        lambda self, num_tokens: (SimpleNamespace(batch_size=2), "attn_backend"),
    )

    replay_batch, shared_read_ends = runner.load_batch(live_batch)
    capture_batch, attn_backend = runner.capture_prepare(12)

    assert replay_batch is static_batch
    assert shared_read_ends is SharedReadEnds.UNKNOWN
    assert replay_batch.encoder_lens_cpu is live_batch.encoder_lens_cpu
    assert replay_batch.encoder_cached is live_batch.encoder_cached
    assert replay_batch.encoder_out_cache_loc is live_batch.encoder_out_cache_loc
    assert attn_backend == "attn_backend"
    # Capture never writes the cross-attention cache.
    assert capture_batch.encoder_cached == [True, True]
    assert capture_batch.encoder_out_cache_loc is None
    assert capture_batch.encoder_lens_cpu == [1, 1]
    assert capture_batch.encoder_lens.tolist() == [1, 1]


def test_cohere_asr_v2_prefill_runner_rejects_unindexed_attention_layers() -> None:
    model_runner = SimpleNamespace(
        attention_layers=[attention_layer(1), attention_layer(0)]
    )

    with pytest.raises(RuntimeError, match="indexed by its layer id"):
        CohereAsrV2PrefillCudaGraphRunner(model_runner)
