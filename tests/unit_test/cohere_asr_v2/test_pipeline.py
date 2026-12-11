# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the Cohere ASR v2 config, prompt and model (CPU-only, no checkpoint download)."""

from __future__ import annotations

import inspect
import logging
from types import SimpleNamespace

import pytest
import torch
from sglang.srt.hf_transformers.common import get_hf_text_config
from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem
from transformers.models.cohere_asr.feature_extraction_cohere_asr import (
    CohereAsrFeatureExtractor,
)

from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.cohere_asr_v2 import mel_features, sglang_model
from sglang_omni.models.cohere_asr_v2.config import CohereAsrV2PipelineConfig
from sglang_omni.models.cohere_asr_v2.configuration_cohere_asr_v2 import (
    CohereAsrV2Config,
    CohereAsrV2DecoderConfig,
)
from sglang_omni.models.cohere_asr_v2.encoder import encoder_output_lengths
from sglang_omni.models.cohere_asr_v2.engine_builder import CohereAsrV2EngineBuilder
from sglang_omni.models.cohere_asr_v2.request_builders import (
    build_decoder_prompt_ids,
    max_single_chunk_seconds,
    resolve_language,
)
from sglang_omni.models.cohere_asr_v2.stages import create_sglang_cohere_asr_v2_executor
from sglang_omni.models.registry import PIPELINE_CONFIG_REGISTRY
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.omni_scheduler import (
    OmniScheduler,
    align_mixed_encoder_cached,
)
from sglang_omni.serve.openai_errors import is_bad_request_error
from tests.unit_test.fixtures.cohere_asr_v2 import (
    tiny_audio_model,
    tiny_config,
    tiny_model,
)

ARCHITECTURE = "CohereAsrV2ForConditionalGeneration"


def test_registry_and_stage_factory_accept_the_pipeline_defaults() -> None:
    """Every factory knob the pipeline config sets is a parameter of the stage factory."""
    assert (
        PIPELINE_CONFIG_REGISTRY.get_config(ARCHITECTURE) is CohereAsrV2PipelineConfig
    )
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    factory_parameters = inspect.signature(
        create_sglang_cohere_asr_v2_executor
    ).parameters
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert set(typed_kwargs) <= set(factory_parameters), set(typed_kwargs) - set(
        factory_parameters
    )


def test_pipeline_builds_requests_off_the_scheduler_thread() -> None:
    """Request builds run on worker threads and decode runs one step ahead by default."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["request_build_max_workers"] > 1
    assert typed_kwargs["early_request_builds"] is True
    assert typed_kwargs["enable_async_decode"] is True


def test_pipeline_coalesces_prefills_only_behind_pending_builds() -> None:
    """Prefills pair up by default, and only wait while another request's build runs."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["prefill_coalesce_requests"] == 2
    assert typed_kwargs["prefill_coalesce_wait_ms"] == 6.0
    assert typed_kwargs["prefill_coalesce_when_idle"] is True
    assert typed_kwargs["prefill_coalesce_requires_pending_builds"] is True
    assert typed_kwargs["prefill_coalesce_after_builds_during_decode"] is False


def test_pipeline_prefills_through_breakable_cuda_graphs() -> None:
    """The pipeline turns on breakable prefill graphs; the stage factory keeps them off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["enable_prefill_cuda_graph"] is True
    factory_parameters = inspect.signature(
        create_sglang_cohere_asr_v2_executor
    ).parameters
    assert factory_parameters["enable_prefill_cuda_graph"].default is False


def test_pipeline_reuses_decode_cross_attention_plans() -> None:
    """The pipeline turns on cross-attention plan reuse; the stage factory and engine builder keep it off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["reuse_decode_cross_attention_plan"] is True
    for factory in (create_sglang_cohere_asr_v2_executor, CohereAsrV2EngineBuilder):
        parameters = inspect.signature(factory).parameters
        assert parameters["reuse_decode_cross_attention_plan"].default is False


def test_pipeline_fills_decode_graph_inputs_with_the_fast_replay_fill() -> None:
    """The pipeline turns on the fast decode replay fill; the stage factory and engine builder keep it off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["fast_decode_replay_fill"] is True
    for factory in (create_sglang_cohere_asr_v2_executor, CohereAsrV2EngineBuilder):
        parameters = inspect.signature(factory).parameters
        assert parameters["fast_decode_replay_fill"].default is False


def test_pipeline_builds_decode_self_attention_indices_inside_the_decode_graphs() -> (
    None
):
    """The pipeline turns on the decode graph's self-attention index build and greedy argmax; the stage factory and engine builder keep them off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["decode_in_graph_metadata"] is True
    for factory in (create_sglang_cohere_asr_v2_executor, CohereAsrV2EngineBuilder):
        parameters = inspect.signature(factory).parameters
        assert parameters["decode_in_graph_metadata"].default is False


@pytest.mark.parametrize(
    "flag",
    [
        "enable_device_mel_features",
        "enable_device_resample",
        "encoder_graph_mel_frontend",
    ],
)
def test_pipeline_computes_log_mel_features_on_the_encoder_device(flag: str) -> None:
    """The pipeline turns on device log-mel features, device resampling and the log-mel frontend inside the encoder graphs together; the stage factory and engine builder keep all three off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs[flag] is True
    for factory in (create_sglang_cohere_asr_v2_executor, CohereAsrV2EngineBuilder):
        parameters = inspect.signature(factory).parameters
        assert parameters[flag].default is False


def engine_builder(
    *, enable_encoder_cuda_graph: bool = False, **device_flags: bool
) -> CohereAsrV2EngineBuilder:
    return CohereAsrV2EngineBuilder(
        max_running_requests=4,
        stream_emit_interval_s=0.05,
        enable_pre_lm_encoder=False,
        pre_lm_max_batch_size=1,
        pre_lm_max_batch_wait_ms=0.0,
        enable_encoder_cuda_graph=enable_encoder_cuda_graph,
        **device_flags,
    )


@pytest.mark.parametrize(
    ("device_mel_features", "torchaudio_resample", "device_resample"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_device_resampling_falls_back_to_the_build_threads(
    device_mel_features: bool,
    torchaudio_resample: bool,
    device_resample: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Startup failed with device resampling on and device log-mel features off, or on a platform whose loader does not resample with torchaudio; such builds now resample on the host."""
    monkeypatch.setattr(
        current_platform, "supports_torchaudio_resample", lambda: torchaudio_resample
    )
    with caplog.at_level(logging.INFO):
        builder = engine_builder(
            enable_device_mel_features=device_mel_features, enable_device_resample=True
        )
    assert builder.enable_device_mel_features is device_mel_features
    assert builder.enable_device_resample is device_resample
    assert (
        "resamples audio on the request build threads" in caplog.text
    ) is not device_resample


@pytest.mark.parametrize("cpu_has_float64", [True, False])
def test_devices_without_float64_compute_log_mel_features_on_the_build_threads(
    cpu_has_float64: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """In float32 the device frontend's padded-batch sums moved a clip's features with the rest of its encoder batch; the encoder graphs lose the frontend with it."""
    if not cpu_has_float64:
        monkeypatch.setattr(mel_features, "FLOAT64_DEVICE_TYPES", frozenset({"cuda"}))
    else:
        pass
    monkeypatch.setattr(current_platform, "supports_torchaudio_resample", lambda: True)
    builder = engine_builder(
        enable_encoder_cuda_graph=True,
        enable_device_mel_features=True,
        enable_device_resample=True,
        encoder_graph_mel_frontend=True,
    )
    builder.feature_extractor = CohereAsrFeatureExtractor(
        max_audio_clip_s=35, overlap_chunk_second=5
    )
    model = tiny_audio_model()
    with caplog.at_level(logging.INFO):
        builder.setup_model_resources(
            model, server_args=None, generation_cuda_graph_enabled=False
        )
    assert builder.enable_device_mel_features is cpu_has_float64
    assert builder.enable_device_resample is cpu_has_float64
    assert builder.encoder_graph_mel_frontend is cpu_has_float64
    assert (model.mel_frontend is not None) is cpu_has_float64
    assert (model.resampler is not None) is cpu_has_float64
    assert (
        "computes log-mel features on the request build threads" in caplog.text
    ) is not cpu_has_float64


@pytest.mark.parametrize(
    ("device_mel_features", "encoder_cuda_graph", "mel_frontend_inside"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
def test_encoder_graphs_keep_the_log_mel_frontend_out_without_device_features_or_graphs(
    device_mel_features: bool,
    encoder_cuda_graph: bool,
    mel_frontend_inside: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without device log-mel features or encoder graphs, encoder_graph_mel_frontend starts with the frontend outside the graphs and says why, instead of failing startup."""
    with caplog.at_level(logging.INFO):
        builder = engine_builder(
            enable_encoder_cuda_graph=encoder_cuda_graph,
            enable_device_mel_features=device_mel_features,
            encoder_graph_mel_frontend=True,
        )
    assert builder.encoder_graph_mel_frontend is mel_frontend_inside
    assert (
        "keeps the log-mel frontend out of the encoder graphs" in caplog.text
    ) is not mel_frontend_inside


def test_pipeline_runs_exact_encoder_fusions_and_factories_keep_them_off() -> None:
    """The pipeline turns on the exact encoder fusions; the stage factory and engine builder keep them off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs["encoder_exact_fusions"] is True
    for factory in (create_sglang_cohere_asr_v2_executor, CohereAsrV2EngineBuilder):
        parameters = inspect.signature(factory).parameters
        assert parameters["encoder_exact_fusions"].default is False


@pytest.mark.parametrize("field", ["mixed_prefill_decode", "skip_prefill_batch_log"])
def test_pipeline_turns_on_scheduler_fields_that_factories_keep_off(
    field: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline mixes prefills into decode steps and skips the per-batch prefill log, and each flag reaches the scheduler; the stage factory, engine builder and scheduler keep them off."""
    config = CohereAsrV2PipelineConfig(
        model_path="CohereLabs/cohere-transcribe-2.0-nano"
    )
    typed_kwargs = resolve_stage_typed_kwargs(config.stages[0])
    assert typed_kwargs[field] is True
    for factory in (
        create_sglang_cohere_asr_v2_executor,
        CohereAsrV2EngineBuilder,
        OmniScheduler.__init__,
    ):
        parameters = inspect.signature(factory).parameters
        assert parameters[field].default is False
    builders: list[CohereAsrV2EngineBuilder] = []
    monkeypatch.setattr(
        CohereAsrV2EngineBuilder,
        "build",
        lambda builder, *args, **kwargs: builders.append(builder),
    )
    create_sglang_cohere_asr_v2_executor(config.model_path, **typed_kwargs)
    builders[0].tokenizer = SimpleNamespace(get_vocab=dict)
    scheduler_kwargs = builders[0].extra_scheduler_kwargs()
    assert scheduler_kwargs[field] is True
    assert set(scheduler_kwargs) <= set(
        inspect.signature(OmniScheduler.__init__).parameters
    )


def test_native_clip_limit_matches_the_feature_extractor() -> None:
    """Chunks the route cuts must stay whole in the feature extractor (processor_config.json: 35 s, 5 s)."""
    feature_extractor = CohereAsrFeatureExtractor(
        max_audio_clip_s=35, overlap_chunk_second=5
    )
    chunking = CohereAsrV2PipelineConfig(model_path="unused").resolved_audio_chunking
    assert chunking.allow_audio_chunking
    assert chunking.max_audio_clip_s <= chunking.max_native_clip_s
    assert chunking.max_native_clip_s == max_single_chunk_seconds(feature_extractor)


def test_hf_config_serves_the_decoder_as_its_text_config() -> None:
    """SGLang sizes the engine from the text config; transformers may ask for the encoder side."""
    config = tiny_config()
    assert get_hf_text_config(config) is config.decoder_config
    assert config.get_text_config() is config.decoder_config
    # transformers asks with encoder=True too; the decoder-only signature used to raise here.
    assert isinstance(config.get_text_config(encoder=True), CohereAsrV2Config)
    serialized = config.to_dict()
    assert "text_config" not in serialized
    reloaded = CohereAsrV2Config.from_dict(serialized)
    assert reloaded.decoder_config.num_key_value_heads == 2


@pytest.mark.parametrize(
    ("language", "code"),
    [(None, None), ("en", "en"), (" EN-us ", "en"), ("zh_CN", "zh"), ("cn", "zh")],
)
def test_resolve_language_accepts_codes_and_region_suffixes(
    language: str | None, code: str | None
) -> None:
    assert resolve_language(language) == code


@pytest.mark.parametrize("language", ["ru", "", "english"])
def test_unsupported_language_is_a_bad_request(language: str) -> None:
    """An unsupported hint must reach the client as HTTP 400, not a server error."""
    with pytest.raises(ValueError) as error:
        resolve_language(language)
    assert is_bad_request_error(error.value)


class RecordingTokenizer:
    """Maps tokens to ids in order of first use, like a vocabulary lookup."""

    unk_token_id = 0

    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [
            self.vocabulary.setdefault(token, len(self.vocabulary) + 1)
            for token in tokens
        ]


@pytest.mark.parametrize(
    ("language", "mode", "tokens"),
    [
        # Copied from the checkpoint's chat_template.jinja, after the decoder start piece.
        ("en", "verbatim", ["<|verbatim|>", "<|en|>"]),
        (None, "clean", ["<|clean|>", "<|unklang|>"]),
    ],
)
def test_decoder_prompt_follows_the_checkpoint_chat_template(
    language: str | None, mode: str, tokens: list[str]
) -> None:
    tokenizer = RecordingTokenizer()
    prompt_ids = build_decoder_prompt_ids(tokenizer, language, mode)
    expected = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", *tokens]
    assert prompt_ids == tokenizer.convert_tokens_to_ids(expected)


def test_expanded_key_value_heads_match_grouped_query_attention() -> None:
    """Each query head must read the key/value head the checkpoint's grouping gives it."""
    num_key_value_heads, num_heads, head_dim, hidden_size = 2, 4, 3, 5
    weight = torch.randn(num_key_value_heads * head_dim, hidden_size)
    hidden_states = torch.randn(7, hidden_size)
    grouped = (hidden_states @ weight.T).view(7, num_key_value_heads, head_dim)
    # Reference semantics: query head h reads key/value head h // (num_heads // num_key_value_heads).
    reference = grouped[
        :, torch.arange(num_heads) // (num_heads // num_key_value_heads)
    ]
    expanded = sglang_model.expand_key_value_heads(
        weight, num_key_value_heads, num_heads
    )
    torch.testing.assert_close(
        (hidden_states @ expanded.T).view(7, num_heads, head_dim), reference
    )


def test_encoder_output_lengths_match_the_subsampling_convolutions() -> None:
    encoder = tiny_audio_model().encoder
    for mel_frames in (1, 2, 7, 8, 9, 50, 103):
        features = torch.randn(1, mel_frames, encoder.config.num_mel_bins)
        with torch.no_grad():
            frames = encoder.pre_encode(features, torch.tensor([mel_frames])).shape[1]
        expected = encoder_output_lengths(encoder.config, torch.tensor([mel_frames]))
        assert frames == int(expected[0]), mel_frames


def test_padded_batch_rows_match_single_clips() -> None:
    """Right padding in a batch must not change any clip's valid encoder frames."""
    torch.manual_seed(0)
    encoder = tiny_audio_model().encoder
    clips = [
        torch.randn(length, encoder.config.num_mel_bins) for length in (40, 23, 57)
    ]
    lengths = torch.tensor([clip.shape[0] for clip in clips])
    # Junk padding: only the mask may keep it out of the valid frames.
    padded = torch.randn(len(clips), int(lengths.max()), encoder.config.num_mel_bins)
    for row, clip in enumerate(clips):
        padded[row, : clip.shape[0]] = clip
    frame_counts = encoder_output_lengths(encoder.config, lengths)
    with torch.no_grad():
        batched = encoder(padded, lengths)
        for row, clip in enumerate(clips):
            single = encoder(clip[None], lengths[row : row + 1])[0]
            valid = int(frame_counts[row])
            torch.testing.assert_close(batched[row, :valid], single[:valid])


def test_masked_trailing_frames_encode_like_a_sliced_clip() -> None:
    """The request builder drops the frames the feature extractor masks, which must not change the states."""
    torch.manual_seed(0)
    encoder = tiny_audio_model().encoder
    for valid_mel_frames in (39, 40):
        # An odd length puts the masked frame inside the last valid convolution window.
        features = torch.randn(1, valid_mel_frames + 1, encoder.config.num_mel_bins)
        valid_mel = torch.tensor([valid_mel_frames])
        valid = int(encoder_output_lengths(encoder.config, valid_mel)[0])
        with torch.no_grad():
            masked = encoder(features, valid_mel)[0, :valid]
            sliced = encoder(features[:, :valid_mel_frames], valid_mel)[0, :valid]
        torch.testing.assert_close(masked, sliced)


def checkpoint_name(module_name: str) -> str:
    """The checkpoint key a module parameter loads from (the inverse of the model's renames)."""
    renames = {
        "decoder.embed_tokens.": "transf_decoder._decoder.embedding.token_embedding.",
        "encoder_bridge.": "transf_decoder._decoder.encoder_bridge.",
        "decoder.": "transf_decoder._decoder.",
    }
    for module_prefix, checkpoint_prefix in renames.items():
        if module_name.startswith(module_prefix):
            return checkpoint_prefix + module_name.removeprefix(module_prefix)
        else:
            pass
    return module_name


def checkpoint_weights(
    model: sglang_model.CohereAsrV2ForConditionalGeneration,
) -> dict[str, torch.Tensor]:
    decoder_config: CohereAsrV2DecoderConfig = model.config.decoder_config
    grouped_rows = decoder_config.num_key_value_heads * decoder_config.head_dim
    weights: dict[str, torch.Tensor] = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("lm_head."):
            continue
        else:
            pass
        shape = list(tensor.shape)
        if ".self_attention.k_proj." in name or ".self_attention.v_proj." in name:
            shape[0] = grouped_rows
        else:
            pass
        if tensor.is_floating_point():
            weights[checkpoint_name(name)] = torch.randn(shape)
        else:
            weights[checkpoint_name(name)] = torch.randint(0, 9, shape)
    # Heads the model does not serve.
    weights["aux_ctc.heads.8.net.1.weight"] = torch.randn(3, 4, 1)
    weights["preprocessor.featurizer.window"] = torch.randn(4)
    return weights


def test_load_weights_fills_every_parameter_from_checkpoint_names() -> None:
    model = tiny_model()
    weights = checkpoint_weights(model)
    model.load_weights(weights.items())
    decoder_config = model.config.decoder_config
    for name, tensor in model.state_dict().items():
        if name.startswith("lm_head."):
            continue
        else:
            pass
        loaded = weights[checkpoint_name(name)]
        if ".self_attention.k_proj." in name or ".self_attention.v_proj." in name:
            loaded = sglang_model.expand_key_value_heads(
                loaded,
                decoder_config.num_key_value_heads,
                decoder_config.num_attention_heads,
            )
        else:
            pass
        assert torch.equal(tensor, loaded.to(tensor.dtype)), name
    assert model.lm_head.weight is model.decoder.embed_tokens.weight


def test_exact_encoder_fusions_keep_every_bit_across_weight_reloads() -> None:
    """The fused encoder matches the plain one bit for bit, also after the checkpoint loads again.

    The macaron scale lives in the stored down projections once folded, so a reload must neither leave them unscaled nor scale them twice.
    """
    torch.manual_seed(0)
    model = tiny_model()
    # A negative batch-norm variance would turn every frame into NaN.
    weights = {
        name: tensor.abs() if name.endswith("running_var") else tensor
        for name, tensor in checkpoint_weights(model).items()
    }
    model.load_weights(weights.items())
    encoder = model.encoder
    lengths = torch.tensor([40, 23, 57])
    features = torch.randn(
        len(lengths), int(lengths.max()), encoder.config.num_mel_bins
    )
    with torch.no_grad():
        plain = encoder(features, lengths)
        encoder.enable_exact_fusions(max_encoder_frames=16)
        fused = encoder(features, lengths)
        model.load_weights(weights.items())
        reloaded = encoder(features, lengths)
    assert torch.equal(fused, plain)
    assert torch.equal(reloaded, plain)


def test_load_weights_rejects_a_checkpoint_missing_a_parameter() -> None:
    model = tiny_model()
    weights = checkpoint_weights(model)
    weights.pop("transf_decoder._decoder.final_norm.weight")
    with pytest.raises(RuntimeError, match="final_norm"):
        model.load_weights(weights.items())


def audio_item(
    *,
    feature: torch.Tensor | None = None,
    precomputed_embeddings: torch.Tensor | None = None,
) -> MultimodalDataItem:
    return MultimodalDataItem(
        modality=Modality.AUDIO,
        feature=feature,
        precomputed_embeddings=precomputed_embeddings,
    )


def prefill_batch(
    items: list[list[MultimodalDataItem]],
    encoder_lengths: list[int],
    cached: list[bool],
) -> SimpleNamespace:
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: False, is_target_verify=lambda: False
        ),
        encoder_cached=cached,
        mm_inputs=[SimpleNamespace(mm_items=request_items) for request_items in items],
        encoder_lens_cpu=encoder_lengths,
    )


def test_prefill_keeps_request_order_across_precomputed_and_inline_clips() -> None:
    """Cross-attention slots follow request order, whichever path encoded each clip."""
    torch.manual_seed(0)
    model = tiny_audio_model()
    mel_bins = model.config.encoder_config.num_mel_bins
    inline_features = torch.randn(1, 30, mel_bins)
    inline_frames = int(
        encoder_output_lengths(model.config.encoder_config, torch.tensor([30]))[0]
    )
    first = torch.randn(4, 32)
    last = torch.randn(6, 32)
    batch = prefill_batch(
        [
            [audio_item(precomputed_embeddings=first)],
            [audio_item(precomputed_embeddings=torch.randn(9, 32))],
            [audio_item(feature=inline_features)],
            [audio_item(precomputed_embeddings=last)],
        ],
        encoder_lengths=[4, 9, inline_frames, 6],
        cached=[False, True, False, False],
    )
    with torch.no_grad():
        states = model.pending_encoder_states(batch)
        inline = model.encode_audio([inline_features[0]])[0]
    torch.testing.assert_close(states, torch.cat([first, inline, last]))


def test_decode_steps_do_not_rewrite_encoder_states() -> None:
    model = tiny_audio_model()
    batch = prefill_batch(
        [[audio_item(precomputed_embeddings=torch.randn(4, 32))]],
        encoder_lengths=[4],
        cached=[False],
    )
    batch.forward_mode = SimpleNamespace(
        is_decode=lambda: True, is_target_verify=lambda: False
    )
    assert model.pending_encoder_states(batch) is None


def test_a_mixed_prefill_reads_only_its_prefill_rows_encoder_states() -> None:
    """Decode rows a prefill takes into its forward already hold their cross-attention keys and values.

    The batch merge left no cached flag for them, so the scheduler appends one per decode row.
    """
    model = tiny_audio_model()
    first = torch.randn(4, 32)
    second = torch.randn(6, 32)
    items = [
        [audio_item(precomputed_embeddings=states)]
        for states in (first, second, torch.randn(5, 32), torch.randn(7, 32))
    ]
    requests = [object() for _ in items]
    schedule_batch = SimpleNamespace(
        reqs=requests,
        decoding_reqs=requests[2:],
        encoder_cached=[False, False],
        encoder_lens_cpu=[4, 6, 5, 7],
    )
    align_mixed_encoder_cached(schedule_batch)
    batch = prefill_batch(
        items,
        encoder_lengths=schedule_batch.encoder_lens_cpu,
        cached=schedule_batch.encoder_cached,
    )
    with torch.no_grad():
        states = model.pending_encoder_states(batch)
    torch.testing.assert_close(states, torch.cat([first, second]))
