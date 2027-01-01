# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import runpy
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.logit_bias import LogitBiasRows
from transformers import WhisperFeatureExtractor

import sglang_omni.preprocessing.transcription as transcription
from sglang_omni.model_runner import base as model_runner_base
from sglang_omni.models.whisper_asr import engine_builder
from sglang_omni.models.whisper_asr import request_builders as whisper_request_builders
from sglang_omni.models.whisper_asr.model_runner import WhisperModelRunner
from sglang_omni.models.whisper_asr.request_builders import (
    build_prev_context_tokens,
    decoder_token_budgets,
    make_whisper_scheduler_adapters,
)
from sglang_omni.models.whisper_asr.start_of_transcript import (
    StartOfTranscriptPrompt,
    WhisperStartOfTranscript,
)
from sglang_omni.platforms.cpu import CPUOmniPlatform
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.types import BeamHypothesis, DeferredResult
from sglang_omni.serve.openai_errors import generation_error_status_code

SOT_PREV = 50361
PREFIX = [50258, 50259, 50359, 50363]
ENCODER_TOKEN_COUNT = 4


def test_partial_whisper_install_disables_only_alignment(monkeypatch) -> None:
    alignment = "sglang_omni.models.whisper_asr.word_timestamps"
    monkeypatch.delitem(sys.modules, alignment, raising=False)
    monkeypatch.setitem(sys.modules, "whisper.timing", None)
    isolated = runpy.run_path(engine_builder.__file__)
    assert isolated["prepare_beam_alignment"] is None


def test_broken_omni_alignment_import_remains_visible(monkeypatch) -> None:
    alignment = "sglang_omni.models.whisper_asr.word_timestamps"
    monkeypatch.setitem(sys.modules, alignment, None)
    with pytest.raises(ModuleNotFoundError) as error:
        runpy.run_path(engine_builder.__file__)
    assert error.value.name == alignment


def generation_config() -> SimpleNamespace:
    return SimpleNamespace(
        suppress_tokens=None,
        begin_suppress_tokens=None,
        max_length=None,
        no_timestamps_token_id=50363,
        max_initial_timestamp_index=50,
    )


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 3
    vocab_size = 51865

    def __len__(self) -> int:
        return 51866

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|startoftranscript|>": 50258}[token]

    def set_prefix_tokens(
        self, *, language: str, task: str, predict_timestamps: bool
    ) -> None:
        self.prefix_language = language
        self.prefix_task = task
        self.predict_timestamps = predict_timestamps

    @property
    def prefix_tokens(self) -> list[int]:
        prefix = list(PREFIX)
        if getattr(self, "predict_timestamps", False):
            prefix = prefix[:-1]
        return prefix

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(token_id) for token_id in ids if token_id < 50000)

    def get_prompt_ids(self, text: str, return_tensors=None) -> list[int]:
        assert return_tensors is None
        # note (jiannan-17): One token per character keeps truncation arithmetic transparent.
        return [SOT_PREV] + [1000 + i for i in range(len(text))]


def make_request_builder(
    tokenizer: FakeTokenizer | None = None,
    speculative_num_steps: int = 0,
    config: SimpleNamespace | None = None,
):
    fake_processor = SimpleNamespace(
        feature_extractor=lambda audio, *, sampling_rate, return_tensors: (
            SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))
        ),
    )
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=fake_processor,
        tokenizer=tokenizer if tokenizer is not None else FakeTokenizer(),
        generation_config=config if config is not None else generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        speculative_num_steps=speculative_num_steps,
    )
    return request_builder


def make_payload(
    params: dict | None = None, *, request_id: str = "req-whisper"
) -> StagePayload:
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params=params or {}),
        data={},
    )


def build(monkeypatch, params: dict | None = None):
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    return make_request_builder()(make_payload(params))


def test_request_builder_rejects_audio_past_the_mel_window(monkeypatch) -> None:
    # Anything past the 30s window is rejected. Without the guard the feature
    # extractor would silently drop everything past 30 seconds instead.
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(int(30.1 * 16000), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="accepts audio up to"):
        make_request_builder()(make_payload())


@pytest.mark.parametrize(
    ("mel_bins", "sample_count", "dither", "padding_side", "expect_shorter"),
    [
        (80, 1, 0.0, "right", True),
        (128, 16039, 0.0, "right", True),
        (80, 479480, 0.0, "right", True),
        (80, 479481, 0.0, "right", False),
        (80, 16000, 0.001, "right", False),
        (80, 16000, 0.0, "left", False),
    ],
)
def test_whisper_request_preserves_full_mel_window(
    monkeypatch: pytest.MonkeyPatch,
    mel_bins: int,
    sample_count: int,
    dither: float,
    padding_side: str,
    expect_shorter: bool,
) -> None:
    """A short transform must preserve the last transient and clip-dependent silence floor."""
    extractor = WhisperFeatureExtractor(
        feature_size=mel_bins, dither=dither, padding_side=padding_side
    )
    audio = np.zeros(sample_count, dtype=np.float32)
    audio[-1] = 1.0
    monkeypatch.setattr(transcription, "load_audio", lambda *args, **kwargs: audio)
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(feature_extractor=extractor),
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(41)
        reference = extractor(
            audio, sampling_rate=16000, return_tensors="pt"
        ).input_features
        torch.random.default_generator.manual_seed(41)
        transform = Mock(wraps=torch.stft)
        monkeypatch.setattr(torch, "stft", transform)
        data = request_builder(make_payload())
    features = data.req.multimodal_inputs.mm_items[0].feature
    # note (HaoyangPing0324): A shorter frame axis can change FP32 rounding in the mel projection.
    tolerance = 1e-6 if expect_shorter else 0
    torch.testing.assert_close(features, reference, atol=tolerance, rtol=tolerance)
    transformed_samples = transform.call_args.args[0].shape[-1]
    if expect_shorter:
        assert transformed_samples < extractor.n_samples
    else:
        assert transformed_samples == extractor.n_samples


def test_request_builder_accepts_a_full_window_chunk(monkeypatch) -> None:
    # Exactly 30.0s must build: the serve-layer chunker cuts spans of up to
    # exactly max_audio_clip_s samples, so the guard has to be a strict
    # greater-than or every full-length chunk of a long upload would 400.
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(30 * 16000, dtype=np.float32),
    )

    data = make_request_builder()(make_payload())

    assert data.audio_duration_s == pytest.approx(30.0)


def test_request_builder_without_prompt_keeps_prefix_only(monkeypatch) -> None:
    data = build(monkeypatch)

    pad_id = FakeTokenizer.pad_token_id
    expected = [pad_id] * ENCODER_TOKEN_COUNT + PREFIX
    assert data.input_ids.tolist() == expected
    assert data.prompt_token_ids == PREFIX


def test_request_builder_maps_prompt_to_prev_context(monkeypatch) -> None:
    data = build(monkeypatch, {"prompt": "hello"})

    pad_id = FakeTokenizer.pad_token_id
    prev_context = [SOT_PREV, 1000, 1001, 1002, 1003, 1004]
    expected = [pad_id] * ENCODER_TOKEN_COUNT + prev_context + PREFIX
    assert data.input_ids.tolist() == expected
    assert data.prompt_token_ids == prev_context + PREFIX
    assert list(data.req.origin_input_ids) == expected


def test_request_builder_truncates_prompt_to_tail(monkeypatch) -> None:
    data = build(monkeypatch, {"prompt": "x" * 300})

    prev_context = data.prompt_token_ids[: -len(PREFIX)]
    assert len(prev_context) == 224
    assert prev_context[0] == SOT_PREV
    # note (jiannan-17): The last 223 of the 300 prompt tokens survive (ids 1077..1299).
    assert prev_context[1:] == [1000 + i for i in range(77, 300)]
    assert data.prompt_token_ids[-len(PREFIX) :] == PREFIX


def test_request_builder_ignores_blank_prompt(monkeypatch) -> None:
    data = build(monkeypatch, {"prompt": "   "})

    assert data.prompt_token_ids == PREFIX


def test_request_builder_shrinks_prompt_budget_for_large_max_new_tokens(
    monkeypatch,
) -> None:
    """prev context + prefix + generated tokens must fit the 448-position table."""
    data = build(monkeypatch, {"prompt": "x" * 300, "max_new_tokens": 300})

    prev_context = data.prompt_token_ids[: -len(PREFIX)]
    # note (jiannan-17): 448 total - 4 prefix - 300 generated = 144 previous-context positions.
    assert len(prev_context) == 144
    assert prev_context[0] == SOT_PREV
    assert prev_context[1:] == [1000 + i for i in range(157, 300)]
    assert len(prev_context) + len(PREFIX) + 300 <= 448


def test_request_builder_drops_prompt_when_generation_fills_context(
    monkeypatch,
) -> None:
    data = build(monkeypatch, {"prompt": "hello", "max_new_tokens": 500})

    assert data.prompt_token_ids == PREFIX
    # note (jiannan-17): The four-token prefix leaves 444 decoder positions for generation.
    assert data.max_new_tokens == 448 - len(PREFIX)


def test_speculative_request_leaves_the_draft_chain_inside_the_position_table(
    monkeypatch,
) -> None:
    """A verify reads seven positions past the newest token, which ran off the 448-position table."""
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )

    data = make_request_builder(speculative_num_steps=7)(
        make_payload({"max_new_tokens": 500})
    )

    assert len(data.prompt_token_ids) + data.max_new_tokens + 7 == 448


def test_speculative_request_keeps_sampling_and_segment_timestamps(
    monkeypatch,
) -> None:
    """The draft chain samples and applies the timestamp rules, so a speculative request keeps both."""
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )

    data = make_request_builder(speculative_num_steps=7)(
        make_payload({"temperature": 0.7, "segment_timestamps": True})
    )

    assert data.req.sampling_params.temperature == 0.7
    assert data.req.sampling_params.custom_params["segment_timestamps"] is True
    assert data.req.custom_logit_processor is not None


def test_only_a_speculative_request_carries_the_suppressed_tokens(monkeypatch) -> None:
    """A draft round reads suppressed tokens from the request alone, and would transcribe them without this bias."""
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    config = generation_config()
    config.suppress_tokens = [7, 9]

    plain = make_request_builder(config=config)(make_payload())
    speculative = make_request_builder(speculative_num_steps=7, config=config)(
        make_payload()
    )

    assert plain.req.sampling_params.logit_bias is None
    assert speculative.req.sampling_params.logit_bias == {"7": -1.0e9, "9": -1.0e9}


def test_the_batch_mask_picks_the_tokens_the_request_bias_picked(monkeypatch) -> None:
    """A suppressed token that outscores the rest would be sampled if the mask missed a row or a column."""
    monkeypatch.setattr(model_runner_base, "current_platform", CPUOmniPlatform())
    num_requests, vocab_size = 16, 64
    suppress_index = torch.tensor([1, 2, 7, 40, 63])
    logits = torch.randn(
        num_requests, vocab_size, generator=torch.Generator().manual_seed(0)
    )
    logits[:, suppress_index] += 10.0
    biased = logits.clone()
    LogitBiasRows(
        rows=torch.arange(num_requests).repeat_interleave(len(suppress_index)),
        token_ids=suppress_index.repeat(num_requests),
        values=torch.full((num_requests * len(suppress_index),), -1.0e9),
    ).apply(biased, 1)
    runner = WhisperModelRunner(
        SimpleNamespace(gpu_id=0, model_runner=SimpleNamespace(model=None)),
        None,
        suppress_index=suppress_index,
    )

    runner.process_sampling_logits(LogitsProcessorOutput(next_token_logits=logits), [])

    assert torch.equal(logits.argmax(dim=-1), biased.argmax(dim=-1))
    assert torch.equal(logits.softmax(dim=-1), biased.softmax(dim=-1))


def test_decoder_budget_invariant_exhaustive() -> None:
    """prev block + prefix + max_new never exceed the 448-position table.

    Exhausts the full request space (max_new_tokens 1..600 x prompt lengths
    0..300) against the pure budget arithmetic, without paying for feature
    extraction per combination.
    """
    tokenizer = FakeTokenizer()
    prefix_len = len(PREFIX)
    for requested_max_new in range(1, 601):
        max_new, max_prev = decoder_token_budgets(
            decoder_context_len=448,
            prefix_len=prefix_len,
            requested_max_new_tokens=requested_max_new,
        )
        assert 1 <= max_new <= 448 - prefix_len
        for prompt_len in range(0, 301):
            prev_block = build_prev_context_tokens(
                tokenizer,
                "x" * prompt_len if prompt_len else None,
                max_prev_tokens=max_prev,
            )
            budget = len(prev_block) + prefix_len + max_new
            assert budget <= 448, (
                f"decoder budget {budget} > 448 for "
                f"max_new={requested_max_new} prompt_len={prompt_len}"
            )


def test_request_builder_guard_trips_on_over_budget_prev_context(
    monkeypatch,
) -> None:
    """If the budget arithmetic ever regresses, the builder must fail before
    an out-of-range decoder position can reach the GPU."""
    monkeypatch.setattr(
        whisper_request_builders,
        "build_prev_context_tokens",
        lambda tokenizer, prompt, *, max_prev_tokens: [SOT_PREV] + [1] * 500,
    )

    with pytest.raises(ValueError, match="decoder budget exceeded"):
        build(monkeypatch, {"prompt": "hello"})


def test_concurrent_request_builds_serialize_mutable_tokenizer_state(
    monkeypatch,
) -> None:
    class ConcurrentTokenizer(FakeTokenizer):
        def __init__(self) -> None:
            self.state_lock = threading.Lock()
            self.active_calls = 0
            self.max_active_calls = 0
            self.prefix_language = ""

        def set_prefix_tokens(
            self, *, language: str, task: str, predict_timestamps: bool
        ) -> None:
            with self.state_lock:
                self.active_calls += 1
                self.max_active_calls = max(self.max_active_calls, self.active_calls)
            time.sleep(0.02)
            super().set_prefix_tokens(
                language=language,
                task=task,
                predict_timestamps=predict_timestamps,
            )
            with self.state_lock:
                self.active_calls -= 1

        @property
        def prefix_tokens(self) -> list[int]:
            return [1 if self.prefix_language == "english" else 2]

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    tokenizer = ConcurrentTokenizer()
    request_builder = make_request_builder(tokenizer)
    start = threading.Barrier(2)

    def build_concurrently(language: str):
        start.wait()
        return request_builder(
            make_payload({"language": language}, request_id=f"req-{language}")
        )

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(build_concurrently, language) for language in ("en", "fr")
        ]
        results = [future.result() for future in futures]

    assert tokenizer.max_active_calls == 1
    assert {result.language for result in results} == {"english", "fr"}
    assert {result.language: result.prompt_token_ids for result in results} == {
        "english": [1],
        "fr": [2],
    }


def test_request_builder_uses_generated_timestamps_for_segment_formats(
    monkeypatch,
) -> None:
    data = build(monkeypatch, {"segment_timestamps": True})

    assert data.prompt_token_ids == PREFIX[:-1]
    assert 50364 not in data.prompt_token_ids
    assert data.req.custom_logit_processor is not None
    custom_params = data.req.sampling_params.custom_params
    assert custom_params["segment_timestamps"] is True
    assert custom_params["timestamp_begin_id"] == 50364
    assert custom_params["no_timestamps_token_id"] == 50363
    assert custom_params["eos_token_id"] == FakeTokenizer.eos_token_id
    assert custom_params["max_initial_timestamp_index"] == 50


def test_request_builder_keeps_timestamp_off_prefix_by_default(monkeypatch) -> None:
    data = build(monkeypatch)

    assert data.prompt_token_ids == list(PREFIX)
    assert data.req.custom_logit_processor is None
    assert data.req.sampling_params.custom_params is None


def test_timestamped_text_renders_markers_from_token_ids() -> None:
    tokenizer = FakeTokenizer()

    text = whisper_request_builders.render_timestamped_text(
        tokenizer, [50364, 7, 8, 50414, 50439, 9, 50464], timestamp_begin_id=50364
    )

    assert text == "<|0.00|>7 8<|1.00|><|1.50|>9<|2.00|>"


def test_result_adapter_reports_a_token_budget_stop() -> None:
    _, result_adapter = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(),
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
    )
    data = whisper_request_builders.WhisperASRRequestData(
        output_ids=[7, 8], stage_payload=make_payload(), finish_reason="length"
    )

    assert result_adapter(data).data["finish_reason"] == "length"


def test_result_adapter_returns_the_speculative_acceptance_details() -> None:
    _, result_adapter = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(),
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
    )
    data = whisper_request_builders.WhisperASRRequestData(
        output_ids=[7, 8], stage_payload=make_payload()
    )
    data.spec_tokens_details = {
        "spec_accept_rate": 0.5,
        "spec_accept_length": 2.0,
        "spec_num_correct_drafts": 1,
        "spec_num_proposed_drafts": 2,
        "spec_verify_ct": 1,
        "spec_correct_drafts_histogram": [0, 1],
    }

    assert result_adapter(data).data["spec_tokens_details"] == data.spec_tokens_details


def test_request_builder_pre_lm_encode_attaches_embeddings(monkeypatch) -> None:
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    calls: list[object] = []

    class Service:
        def lookup_cached_embedding(self, fingerprint, expected_tokens):
            return None

        def encode_item(self, item):
            calls.append(item)
            item.precomputed_embeddings = torch.ones(
                (ENCODER_TOKEN_COUNT, 2), dtype=torch.float32
            )
            item.feature = None

        def attach_embedding(self, item, embedding):
            item.precomputed_embeddings = embedding
            item.feature = None

    fake_processor = SimpleNamespace(
        feature_extractor=lambda audio, *, sampling_rate, return_tensors: (
            SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))
        ),
    )
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=fake_processor,
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        audio_encoder_service=Service(),
    )
    data = request_builder(make_payload())
    assert len(calls) == 1
    item = data.req.multimodal_inputs.mm_items[0]
    assert item.feature is None
    assert item.precomputed_embeddings is not None
    assert item.num_audio_tokens == ENCODER_TOKEN_COUNT


def test_request_builder_pre_lm_cache_miss_extracts_and_encodes(monkeypatch) -> None:
    mel_calls = {"n": 0}
    lookups: list[tuple[str | None, int]] = []

    def feature_extractor(audio, *, sampling_rate, return_tensors):
        mel_calls["n"] += 1
        return SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )

    class Service:
        def lookup_cached_embedding(self, fingerprint, expected_tokens):
            lookups.append((fingerprint, expected_tokens))
            return None

        def encode_item(self, item):
            assert item.feature is not None
            item.precomputed_embeddings = torch.ones(
                (ENCODER_TOKEN_COUNT, 2), dtype=torch.float32
            )
            item.feature = None

        def attach_embedding(self, item, embedding):
            raise AssertionError("cache miss must encode, not attach")

    fake_processor = SimpleNamespace(feature_extractor=feature_extractor)
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=fake_processor,
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        audio_encoder_service=Service(),
    )
    data = request_builder(make_payload())
    assert mel_calls["n"] == 1
    assert lookups and lookups[0][1] == ENCODER_TOKEN_COUNT
    assert data.req.extra_key == lookups[0][0]
    item = data.req.multimodal_inputs.mm_items[0]
    assert item.feature is None
    assert item.precomputed_embeddings is not None


def test_request_builder_pre_lm_cache_hit_skips_mel(monkeypatch) -> None:
    mel_calls = {"n": 0}

    def feature_extractor(audio, *, sampling_rate, return_tensors):
        mel_calls["n"] += 1
        return SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )

    class Service:
        def lookup_cached_embedding(self, fingerprint, expected_tokens):
            return torch.full((ENCODER_TOKEN_COUNT, 2), 7.0)

        def encode_item(self, item):
            raise AssertionError("cache hit must not encode")

        def attach_embedding(self, item, embedding):
            item.precomputed_embeddings = embedding
            item.feature = None

    fake_processor = SimpleNamespace(feature_extractor=feature_extractor)
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=fake_processor,
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        audio_encoder_service=Service(),
    )
    data = request_builder(make_payload())
    assert mel_calls["n"] == 0
    item = data.req.multimodal_inputs.mm_items[0]
    assert item.feature is None
    assert torch.equal(
        item.precomputed_embeddings, torch.full((ENCODER_TOKEN_COUNT, 2), 7.0)
    )


@pytest.mark.parametrize(
    "params,message",
    [
        ({"beam_width": 0}, "beam_width must be at least 1"),
        # Stage params are untyped: 1.5 and True used to decode greedily, and a string was a 500.
        ({"beam_width": 1.5}, "beam_width must be an integer, got 1.5"),
        ({"beam_width": True}, "beam_width must be an integer, got True"),
        ({"beam_width": "five"}, "beam_width must be an integer, got 'five'"),
        (
            {"beam_width": 5, "beam_search_diversity_rate": "wide"},
            "beam_search_diversity_rate must be a number, got 'wide'",
        ),
        (
            {"beam_width": 5, "beam_search_diversity_mode": "sibling"},
            'beam_search_diversity_mode must be "parent" or "rank", got \'sibling\'',
        ),
        (
            {"beam_width": 5, "beam_search_diversity_mode": 1},
            'beam_search_diversity_mode must be "parent" or "rank", got 1',
        ),
        (
            {"beam_width": 5, "beam_search_length_penalty": "long"},
            "beam_search_length_penalty must be a number, got 'long'",
        ),
        (
            {"beam_width": 5, "beam_search_length_penalty": True},
            "beam_search_length_penalty must be a number, got True",
        ),
        (
            {"beam_width": 5, "beam_search_early_stopping": "sometimes"},
            "beam_search_early_stopping must be true, false or \"never\", got 'sometimes'",
        ),
        (
            {"beam_width": 5, "beam_search_early_stopping": 1},
            'beam_search_early_stopping must be true, false or "never", got 1',
        ),
        ({"beam_width": 5, "temperature": 0.7}, "needs temperature 0"),
        ({"repetition_penalty": 0}, r"repetition_penalty must be in \(0, 2\], got 0"),
        (
            {"repetition_penalty": 2.5},
            r"repetition_penalty must be in \(0, 2\], got 2.5",
        ),
        (
            {"repetition_penalty": True},
            r"repetition_penalty must be in \(0, 2\], got True",
        ),
        (
            {"repetition_penalty": "high"},
            r"repetition_penalty must be in \(0, 2\], got 'high'",
        ),
        ({"beam_width": 5, "stream": True}, "final transcripts only"),
        (
            {"return_word_timestamps": "false"},
            "return_word_timestamps must be a boolean",
        ),
        ({"return_word_timestamps": True}, "return_word_timestamps requires a beam"),
        (
            {"beam_width": 2, "return_word_timestamps": True},
            "requires enable_pre_lm_encoder",
        ),
        (
            {
                "beam_width": 2,
                "segment_timestamps": True,
                "return_word_timestamps": True,
            },
            "without segment timestamps",
        ),
    ],
)
def test_request_builder_rejects_beam_options_it_cannot_honor(
    monkeypatch, params: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message) as raised:
        build(monkeypatch, params)

    assert generation_error_status_code(raised.value) == 400


def test_a_beam_request_detects_the_language_in_one_greedy_step(monkeypatch) -> None:
    """A detection request that named a beam width returned HTTP 400."""
    data = build(monkeypatch, {"beam_width": 5, "detect_language": True})

    assert data.beam_search is None
    assert data.max_new_tokens == 1


@pytest.mark.parametrize(
    "diversity_mode,expected",
    [
        (None, "parent"),
        ("parent", "parent"),
        ("rank", "rank"),
        # The transcription form sends it as typed.
        (" RANK ", "rank"),
    ],
)
def test_beam_request_takes_a_diversity_mode(
    monkeypatch, diversity_mode: str | None, expected: str
) -> None:
    params: dict[str, object] = {"beam_width": 5, "beam_search_diversity_rate": 0.3}
    if diversity_mode is not None:
        params["beam_search_diversity_mode"] = diversity_mode
    else:
        pass

    data = build(monkeypatch, params)

    assert data.beam_search.diversity_mode == expected


@pytest.mark.parametrize(
    "length_penalty,early_stopping,expected",
    [
        (0, True, (0.0, True)),
        (0.5, "never", (0.5, "never")),
        # The transcription form sends both as strings.
        (2, "TRUE", (2.0, True)),
        (1.0, " false ", (1.0, False)),
        (1.0, "never", (1.0, "never")),
    ],
)
def test_beam_request_takes_a_length_penalty_and_early_stopping(
    monkeypatch, length_penalty: float, early_stopping: object, expected: tuple
) -> None:
    data = build(
        monkeypatch,
        {
            "beam_width": 5,
            "beam_search_length_penalty": length_penalty,
            "beam_search_early_stopping": early_stopping,
        },
    )

    assert (
        data.beam_search.length_penalty,
        data.beam_search.early_stopping,
    ) == expected


def test_repetition_penalty_reaches_greedy_and_beam_requests(monkeypatch) -> None:
    """Greedy requests take it through SGLang's sampler; beam requests through their group, with the decoder prompt it also counts."""
    greedy = build(monkeypatch, {"repetition_penalty": 1.2})
    beam = build(monkeypatch, {"repetition_penalty": 1.2, "beam_width": 5})
    unset = build(monkeypatch, {"beam_width": 5})

    assert greedy.req.sampling_params.repetition_penalty == 1.2
    assert beam.beam_search.repetition_penalty == 1.2
    assert beam.beam_search.prompt_token_ids == tuple(beam.prompt_token_ids)
    assert unset.beam_search.repetition_penalty == 1.0


def test_beam_request_carries_whisper_rules_for_its_beams(monkeypatch) -> None:
    """Beams are scored with the suppress, begin-suppress and timestamp rules that the greedy path applies through sampling."""
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    config = generation_config()
    config.suppress_tokens = [7, 9]
    config.begin_suppress_tokens = [220, FakeTokenizer.eos_token_id]
    request_builder, _ = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(
            feature_extractor=lambda audio, *, sampling_rate, return_tensors: (
                SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))
            )
        ),
        tokenizer=FakeTokenizer(),
        generation_config=config,
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
    )

    data = request_builder(
        make_payload(
            {
                "beam_width": 5,
                "beam_search_diversity_rate": 0.3,
                "segment_timestamps": True,
            }
        )
    )
    greedy = request_builder(make_payload())

    assert greedy.beam_search is None
    assert data.beam_search.beam_width == 5
    assert data.beam_search.diversity_rate == 0.3
    # Hugging Face's defaults.
    assert data.beam_search.length_penalty == 1.0
    assert data.beam_search.early_stopping is False
    rules = data.beam_search.logit_rules
    assert rules.suppress_token_ids == [7, 9]
    assert rules.begin_suppress_token_ids == [220, FakeTokenizer.eos_token_id]
    assert rules.timestamp_params["timestamp_begin_id"] == 50364
    assert rules.timestamp_params["max_initial_timestamp_index"] == 50


@pytest.mark.parametrize("cached", [True, False])
@pytest.mark.parametrize(
    ("prompt", "previous_context"), [("", []), ("hi", [SOT_PREV, 1000, 1001])]
)
def test_only_opted_in_beams_retain_the_encoder_output_for_alignment(
    monkeypatch: pytest.MonkeyPatch,
    cached: bool,
    prompt: str,
    previous_context: list[int],
) -> None:
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    encoder = torch.randn(ENCODER_TOKEN_COUNT, 2)
    config = generation_config()
    config.alignment_heads = [[0, 1]]
    service = Mock()
    service.lookup_cached_embedding.return_value = encoder if cached else None
    service.encode_item.side_effect = lambda item: setattr(
        item, "precomputed_embeddings", encoder
    )
    service.attach_embedding.side_effect = lambda item, value: setattr(
        item, "precomputed_embeddings", value
    )
    processor = Mock()
    processor.feature_extractor.return_value.input_features = torch.zeros(
        (1, 128, 3000)
    )
    model = Mock()
    model.config.median_filter_width = 7
    model.model.decoder.layers = [
        SimpleNamespace(encoder_attn=SimpleNamespace(num_heads=2))
    ]
    builder = SimpleNamespace(
        processor=processor,
        tokenizer=FakeTokenizer(),
        generation_config=config,
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        decoder_context_len=448,
        audio_encoder_service=service,
        speculative_num_steps=0,
        start_of_transcript=None,
    )
    align = Mock()
    monkeypatch.setattr(engine_builder, "prepare_beam_alignment", align)
    build_request, adapt = engine_builder.WhisperASREngineBuilder.make_adapters(
        builder, model
    )
    for requested in (False, True):
        data = build_request(
            make_payload(
                {"beam_width": 2, "return_word_timestamps": requested, "prompt": prompt}
            )
        )
        data.output_ids = [1, 2]
        data.beam_hypotheses = [
            BeamHypothesis(
                token_ids=[1, 2],
                token_logprobs=[-0.1, -0.3],
                cumulative_logprob=-0.4,
                score=-0.2,
                finish_reason="stop",
            ),
            BeamHypothesis(
                token_ids=[2],
                token_logprobs=[-0.5],
                cumulative_logprob=-0.5,
                score=-0.5,
                finish_reason="stop",
            ),
        ]
        adapted = adapt(data)
        if requested:
            assert data.alignment_encoder_states is encoder
            assert isinstance(adapted, DeferredResult)
            align.assert_not_called()
            assert (
                adapted.buffer_bytes == 5 * ENCODER_TOKEN_COUNT * torch.float32.itemsize
            )
            prepared = adapted.prepare()
            assert prepared.finish is align.return_value.finish
            assert prepared.wait_for_copy is align.return_value.wait_for_copy
            result = align.call_args.kwargs["result"].data["n_best"]
            assert all("words" not in entry for entry in result)
            assert [entry["score"] for entry in result] == [-0.2, -0.5]
            assert align.call_args.kwargs["encoder_states"] is encoder
            assert (
                align.call_args.kwargs["prompt_token_ids"] == previous_context + PREFIX
            )
            assert align.call_args.kwargs["start_of_transcript_position"] == len(
                previous_context
            )
            align.assert_called_once()
        else:
            assert data.alignment_encoder_states is None
            assert all("words" not in entry for entry in adapted.data["n_best"])
            align.assert_not_called()

    with monkeypatch.context() as missing_dependency:
        missing_dependency.setattr(engine_builder, "prepare_beam_alignment", None)
        without_whisper, _ = engine_builder.WhisperASREngineBuilder.make_adapters(
            builder, model
        )
        plain = without_whisper(make_payload({"beam_width": 2}))
        assert plain.alignment_encoder_states is None
        with pytest.raises(ValueError, match="openai-whisper"):
            without_whisper(
                make_payload({"beam_width": 2, "return_word_timestamps": True})
            )

    for invalid in (
        None,
        [],
        [[1, 0]],
        [[0, 2]],
        [[-1, 0]],
        [[0, -1]],
        [[0]],
        [[0, 1], [1, 1]],
    ):
        config.alignment_heads = invalid
        unsupported, _ = engine_builder.WhisperASREngineBuilder.make_adapters(
            builder, model
        )
        with pytest.raises(ValueError, match="checkpoint with alignment heads"):
            unsupported(make_payload({"beam_width": 2, "return_word_timestamps": True}))
    assert service.encode_item.call_count == (0 if cached else 3)


def test_result_adapter_returns_the_n_best_in_score_order() -> None:
    _, result_adapter = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(),
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
    )
    data = whisper_request_builders.WhisperASRRequestData(
        output_ids=[50364, 7, 8, 50414],
        stage_payload=make_payload(),
        segment_timestamps=True,
    )
    data.beam_hypotheses = [
        BeamHypothesis(
            token_ids=[50364, 7, 8, 50414],
            token_logprobs=[-0.2, -0.4, -0.5, -0.4],
            cumulative_logprob=-1.5,
            score=-0.3,
            finish_reason="stop",
        ),
        BeamHypothesis(
            token_ids=[50364, 7, 9],
            token_logprobs=[-0.3, -0.7, -1.0],
            cumulative_logprob=-2.0,
            score=-0.6,
            finish_reason="length",
        ),
    ]

    result = result_adapter(data).data

    assert result["text"] == "<|0.00|>7 8<|1.00|>"
    assert result["n_best"] == [
        {
            "text": "<|0.00|>7 8<|1.00|>",
            "cum_logprob": -1.5,
            "score": -0.3,
            "finish_reason": "stop",
            "token_ids": [50364, 7, 8, 50414],
            "token_logprobs": [-0.2, -0.4, -0.5, -0.4],
        },
        {
            "text": "<|0.00|>7 9",
            "cum_logprob": -2.0,
            "score": -0.6,
            "finish_reason": "length",
            "token_ids": [50364, 7, 9],
            "token_logprobs": [-0.3, -0.7, -1.0],
        },
    ]


def make_start_of_transcript_adapters(monkeypatch):
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    start_of_transcript = WhisperStartOfTranscript(
        no_speech_token_id=50362,
        language_token_ids=[50260, 50259],
        device=torch.device("cpu"),
    )
    request_builder, result_adapter = make_whisper_scheduler_adapters(
        processor=SimpleNamespace(
            feature_extractor=lambda audio, *, sampling_rate, return_tensors: (
                SimpleNamespace(input_features=torch.zeros((1, 128, 3000)))
            )
        ),
        tokenizer=FakeTokenizer(),
        generation_config=generation_config(),
        encoder_token_count=ENCODER_TOKEN_COUNT,
        max_new_tokens=32,
        start_of_transcript=start_of_transcript,
    )
    return start_of_transcript, request_builder, result_adapter


def test_cached_prefix_reports_the_probabilities_its_first_prefill_computed(
    monkeypatch,
) -> None:
    """A repeat of an upload whose prefill takes <|startoftranscript|> from the prefix cache still reports both probabilities."""
    start_of_transcript, request_builder, result_adapter = (
        make_start_of_transcript_adapters(monkeypatch)
    )
    first = request_builder(make_payload({"prompt": "ab"}, request_id="first"))
    repeat = request_builder(make_payload({"prompt": "ab"}, request_id="repeat"))
    prompt_length = len(first.prompt_token_ids)
    start_position = first.prompt_token_ids.index(50258)
    assert start_position == 3

    first_rows = start_of_transcript.extend_rows(
        SimpleNamespace(
            rids=["first"],
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[prompt_length],
        )
    )
    assert first_rows.hidden_rows == [start_position]
    scores = torch.tensor([[-6.0, -3.0, -0.05]])
    start_of_transcript.record(first_rows.prompt_keys, scores)
    repeat_rows = start_of_transcript.extend_rows(
        SimpleNamespace(
            rids=["repeat"],
            extend_prefix_lens_cpu=[prompt_length - 1],
            extend_seq_lens_cpu=[1],
        )
    )
    assert repeat_rows.prompt_keys == []

    repeat.output_ids = [7]
    result = result_adapter(repeat).data

    # The prompt names <|en|>, token 50259, the second language column once the ids are sorted.
    assert result["no_speech_prob"] == pytest.approx(np.exp(-6.0))
    assert result["language_probability"] == pytest.approx(np.exp(-3.0))


@pytest.mark.parametrize(
    ("params", "output_ids", "recorded", "expected"),
    [
        ({"detect_language": True}, [50260], True, (np.exp(-6.0), np.exp(-0.05))),
        ({}, [7], False, (None, None)),
    ],
)
def test_result_adapter_reports_the_language_a_request_decodes_in(
    monkeypatch,
    params: dict,
    output_ids: list[int],
    recorded: bool,
    expected: tuple[float | None, float | None],
) -> None:
    """Language detection reports the detected language; a request whose scores were never computed reports neither probability."""
    start_of_transcript, request_builder, result_adapter = (
        make_start_of_transcript_adapters(monkeypatch)
    )
    data = request_builder(make_payload(params))
    if recorded:
        start_of_transcript.record(
            [data.start_of_transcript_prompt.prompt_key],
            torch.tensor([[-6.0, -3.0, -0.05]]),
        )
    else:
        pass
    data.output_ids = output_ids

    result = result_adapter(data).data

    assert (result["no_speech_prob"], result["language_probability"]) == (
        pytest.approx(expected[0]),
        pytest.approx(expected[1]),
    )


def test_a_reused_prompt_keeps_its_scores_past_newer_ones(monkeypatch) -> None:
    """A request served from the prefix cache computes no scores, so using a prompt keeps the stored ones."""
    monkeypatch.setattr(
        "sglang_omni.models.whisper_asr.start_of_transcript.SCORE_CAPACITY", 2
    )
    start_of_transcript = WhisperStartOfTranscript(
        no_speech_token_id=1, language_token_ids=[2], device=torch.device("cpu")
    )
    reused_prompt_key = ("reused-audio", (3,))
    other_prompt_key = ("other-audio", (3,))
    start_of_transcript.record([reused_prompt_key, other_prompt_key], torch.zeros(2, 2))

    start_of_transcript.expect(
        "later-request",
        StartOfTranscriptPrompt(prompt_key=reused_prompt_key, decoder_position=0),
    )
    start_of_transcript.record([("new-audio", (3,))], torch.zeros(1, 2))

    assert start_of_transcript.read(reused_prompt_key) == [0.0, 0.0]
    assert start_of_transcript.read(other_prompt_key) is None
