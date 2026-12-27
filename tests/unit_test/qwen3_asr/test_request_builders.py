# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import concurrent.futures
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from transformers import WhisperFeatureExtractor

import sglang_omni.preprocessing.transcription as transcription
from sglang_omni.models.qwen3_asr.audio_lengths import (
    qwen3_asr_audio_token_lengths,
    qwen3_asr_num_audio_tokens,
)
from sglang_omni.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASRProcessor
from sglang_omni.models.qwen3_asr.languages import resolve_language
from sglang_omni.models.qwen3_asr.mrope_fast_path import all_degenerate
from sglang_omni.models.qwen3_asr.request_builders import (
    Qwen3ASRRequestData,
    make_qwen3_asr_scheduler_adapters,
    refresh_window_spans,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.scheduling.types import DeferredAdmission
from sglang_omni.serve.openai_errors import is_bad_request_error
from sglang_omni.utils import audio as audio_utils
from sglang_omni.utils.audio import AudioDecodeError

EXPECTED_QWEN3_ASR_PROMPT_PREFIX = (
    "<|im_start|>system\n<|im_end|>\n"
    "<|im_start|>user\n"
    "<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
    "<|im_start|>assistant\n"
)


def unwrap_built(
    result: Qwen3ASRRequestData | DeferredAdmission[Qwen3ASRRequestData],
) -> Qwen3ASRRequestData:
    if isinstance(result, DeferredAdmission):
        result.ready.result(timeout=5)
        return result.value
    return result


class FakeTokenizer:
    eos_token_id = 2
    vocab_size = 100

    def __init__(self) -> None:
        self.call_texts: list[str] = []
        self.encode_calls: list[str] = []
        self.decode_calls: list[dict] = []

    def __len__(self) -> int:
        return 102

    def convert_tokens_to_ids(self, token: str) -> int:
        assert token == "<|audio_pad|>"
        return 42

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        self.encode_calls.append(text)
        assert text == "<asr_text>"
        return [100, 101]

    def __call__(self, text: str, *, add_special_tokens: bool = False):
        assert not add_special_tokens
        self.call_texts.append(text)
        audio_pad_count = text.count("<|audio_pad|>")
        return SimpleNamespace(input_ids=[11] + [42] * audio_pad_count + [12, 13, 14])

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        self.decode_calls.append(
            {
                "token_ids": list(token_ids),
                "skip_special_tokens": skip_special_tokens,
                "clean_up_tokenization_spaces": clean_up_tokenization_spaces,
            }
        )
        pieces = {
            10: "language English",
            30: "language None",
            100: "<asr_text>",
            101: "",
            20: " leading",
            21: "\u00a0middle",
            22: "  ",
            99: "<|endoftext|>",
        }
        text = "".join(pieces[token_id] for token_id in token_ids)
        if skip_special_tokens:
            text = text.replace("<|endoftext|>", "")
        return text


def test_qwen3_asr_audio_token_length_formula_is_shared() -> None:
    lengths = torch.tensor([0, 1, 99, 100, 101, 3000], dtype=torch.long)
    expected = torch.tensor([0, 1, 13, 13, 14, 390], dtype=torch.long)

    processor = object.__new__(Qwen3ASRProcessor)

    assert torch.equal(qwen3_asr_audio_token_lengths(lengths), expected)
    assert torch.equal(processor.get_feat_extract_output_lengths(lengths), expected)
    assert qwen3_asr_num_audio_tokens(3000) == 390


def test_qwen3_asr_max_audio_tokens_covers_the_native_limit() -> None:
    from sglang_omni.models.qwen3_asr.audio_lengths import (
        QWEN3_ASR_MAX_INPUT_SECONDS,
        qwen3_asr_max_audio_tokens,
        qwen3_asr_max_output_tokens,
    )

    # The official wrapper accepts up to 1,200s natively; the engine context
    # is sized from this figure (13 audio tokens per second) plus the
    # duration-scaled output budget that clip would get.
    assert QWEN3_ASR_MAX_INPUT_SECONDS == 1200
    assert qwen3_asr_max_audio_tokens() == 15_600
    assert qwen3_asr_max_output_tokens() == 12_000


def budget_test_builder(monkeypatch, num_samples: int):
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 100)),
        attention_mask=torch.ones((1, 100), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(num_samples, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=128,
        feature_extractor=feature_extractor,
    )
    return request_builder


def test_speculative_verify_positions_support_partial_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ASR requests must not broadcast four MRoPE deltas over eight draft positions."""
    request_builder = budget_test_builder(monkeypatch, num_samples=1600)
    requests = [
        request_builder(
            StagePayload(
                request_id=f"asr-spec-{i}",
                request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
                data={},
            )
        ).req
        for i in range(4)
    ]
    forward_batch = object.__new__(ForwardBatch)
    forward_batch.seq_lens = torch.tensor(
        [len(request.origin_input_ids) + i for i, request in enumerate(requests)]
    )
    positions = forward_batch.seq_lens.unsqueeze(1) + torch.arange(8)
    batch = SimpleNamespace(
        multimodal_inputs=[request.multimodal_inputs for request in requests],
        spec_info=SimpleNamespace(positions=positions),
    )
    assert all_degenerate(batch.multimodal_inputs)

    forward_batch.compute_spec_mrope_positions(SimpleNamespace(device="cpu"), batch)

    assert torch.equal(
        forward_batch.mrope_positions,
        positions.flatten().unsqueeze(0).expand(3, -1),
    )


def test_qwen3_asr_short_audio_keeps_the_floor_budget(monkeypatch) -> None:
    # 0.1s of audio scales to ~1 token; the stage default is the floor, so a
    # short clip reserves no more scheduler budget than before.
    request_builder = budget_test_builder(monkeypatch, num_samples=1600)
    payload = StagePayload(
        request_id="req-floor",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
        data={},
    )

    data = request_builder(payload)

    assert data.max_new_tokens == 128


def test_qwen3_asr_request_builder_enforces_scheduler_request_limits(
    monkeypatch,
) -> None:
    request_builder = budget_test_builder(monkeypatch, num_samples=1600)
    payload = StagePayload(
        request_id="req-request-limits",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
        data={},
    )

    data = request_builder(payload)

    assert data.enforce_request_limits is True


def test_qwen3_asr_long_audio_scales_the_budget(monkeypatch) -> None:
    # 60s of audio needs ~300 output tokens; the scaled default (10/s with
    # margin) covers it without a large flat default.
    request_builder = budget_test_builder(monkeypatch, num_samples=60 * 16000)
    payload = StagePayload(
        request_id="req-scaled",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
        data={},
    )

    data = request_builder(payload)

    assert data.max_new_tokens == 600


def test_qwen3_asr_explicit_budget_overrides_scaling(monkeypatch) -> None:
    request_builder = budget_test_builder(monkeypatch, num_samples=60 * 16000)
    payload = StagePayload(
        request_id="req-explicit",
        request=OmniRequest(
            inputs={"audio_bytes": b"wav"},
            params={"max_new_tokens": 32},
        ),
        data={},
    )

    data = request_builder(payload)

    assert data.max_new_tokens == 32


def test_qwen3_asr_scalar_audio_token_length_matches_tensor_formula() -> None:
    expected = [int(qwen3_asr_audio_token_lengths(frames)) for frames in range(401)]

    assert [qwen3_asr_num_audio_tokens(frames) for frames in range(401)] == expected


def test_qwen3_asr_resolves_a_supported_language_code() -> None:
    assert resolve_language("en") == "English"
    assert resolve_language("EN") == "English"


def test_qwen3_asr_resolves_canonical_names_case_insensitively() -> None:
    assert resolve_language("  eNGLISH  ") == "English"


@pytest.mark.parametrize("language", ["cn", "zh-CN", "zh_Hant"])
def test_qwen3_asr_preserves_chinese_compatibility_aliases(language: str) -> None:
    assert resolve_language(language) == "Chinese"


@pytest.mark.parametrize(
    ("language", "expected_name", "expected_language"),
    [
        ("en", "English", "en"),
        ("fReNcH", "French", "fReNcH"),
    ],
)
def test_qwen3_asr_request_builder_uses_canonical_language_prompt(
    monkeypatch,
    language: str,
    expected_name: str,
    expected_language: str,
) -> None:
    tokenizer = FakeTokenizer()
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 100)),
        attention_mask=torch.ones((1, 100), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    payload = StagePayload(
        request_id="req-language",
        request=OmniRequest(
            inputs={"audio_bytes": b"wav"},
            params={"language": language},
        ),
        data={},
    )

    data = request_builder(payload)

    assert tokenizer.call_texts[-1] == (
        EXPECTED_QWEN3_ASR_PROMPT_PREFIX + f"language {expected_name}<asr_text>"
    )
    assert data.language == expected_language


def test_qwen3_asr_request_builder_omits_language_prompt_for_auto_detection(
    monkeypatch,
) -> None:
    tokenizer = FakeTokenizer()
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 100)),
        attention_mask=torch.ones((1, 100), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    payload = StagePayload(
        request_id="req-auto-language",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = request_builder(payload)

    assert tokenizer.call_texts[-1] == EXPECTED_QWEN3_ASR_PROMPT_PREFIX
    assert "<asr_text>" not in tokenizer.call_texts[-1]
    assert data.language is None
    assert data.req.vocab_size == len(tokenizer)
    assert set(data.req.sampling_params.stop_token_ids) == {2}


@pytest.mark.parametrize(
    ("language", "error_match"),
    [
        ("", "language hint is empty.*supported language code"),
        ("Klingon", "Unsupported language: 'Klingon'.*supported language code"),
    ],
)
def test_qwen3_asr_rejects_explicit_unsupported_language_before_loading_audio(
    monkeypatch,
    language: str,
    error_match: str,
) -> None:
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: pytest.fail(
            "invalid language must fail before audio loading"
        ),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-unsupported-language",
        request=OmniRequest(
            inputs={"audio_bytes": b"wav"},
            params={"language": language},
        ),
        data={},
    )

    with pytest.raises(ValueError, match=error_match):
        request_builder(payload)


def template_for_prompt(monkeypatch, prompt: str | None) -> str:
    """Return the prompt template the builder hands to the tokenizer."""
    num_mel_frames = 101
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, num_mel_frames), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    tokenizer = FakeTokenizer()
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    params: dict[str, object] = {} if prompt is None else {"prompt": prompt}
    request_builder(
        StagePayload(
            request_id="req-bias",
            request=OmniRequest(inputs={"audio_bytes": b"wav"}, params=params),
            data={},
        )
    )
    return tokenizer.call_texts[-1]


def test_qwen3_asr_prompt_reaches_the_system_turn(monkeypatch) -> None:
    """Caller-supplied biasing text has to reach the model.

    Qwen3-ASR reads biasing text from the system turn. Without this the request
    builder drops params["prompt"], so domain vocabulary stays unbiased and the
    caller gets no signal that the hint was ignored.
    """
    template = template_for_prompt(monkeypatch, "PyTorch, nginx, Kubernetes")

    assert "<|im_start|>system\nPyTorch, nginx, Kubernetes<|im_end|>" in template


def test_qwen3_asr_blank_prompt_leaves_the_template_unchanged(monkeypatch) -> None:
    """A blank prompt must not perturb the template.

    The empty system turn comes from the checkpoint's own chat template and the
    model is sensitive to edits there, so a missing or whitespace-only prompt has
    to produce exactly the unbiased template.
    """
    plain = template_for_prompt(monkeypatch, None)

    assert plain.startswith("<|im_start|>system\n<|im_end|>")
    assert template_for_prompt(monkeypatch, "") == plain
    assert template_for_prompt(monkeypatch, "   ") == plain


def test_qwen3_asr_request_builder_records_inclusive_audio_offsets(monkeypatch) -> None:
    num_mel_frames = 101
    num_audio_tokens = qwen3_asr_num_audio_tokens(num_mel_frames)
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, num_mel_frames), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    payload = StagePayload(
        request_id="req-asr",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = request_builder(payload)

    audio_item = data.req.multimodal_inputs.mm_items[0]
    start, end = audio_item.offsets[0]
    assert audio_item.feature_attention_mask.shape == (1, num_mel_frames)
    assert end - start + 1 == num_audio_tokens
    assert data.prompt_token_ids[start : end + 1] == (
        [audio_item.pad_value] * num_audio_tokens
    )


@pytest.mark.parametrize(
    (
        "params",
        "expected_temperature",
        "expected_sampling_temperature",
        "expected_top_k",
    ),
    [
        ({}, 0.0, 1.0, 1),
        ({"temperature": 0.1}, 0.1, 0.1, 1 << 30),
    ],
)
def test_qwen3_asr_request_builder_preserves_sampling_mode(
    monkeypatch,
    params: dict[str, object],
    expected_temperature: float,
    expected_sampling_temperature: float,
    expected_top_k: int,
) -> None:
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, 101), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
    )
    payload = StagePayload(
        request_id="req-asr-sampling",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params=params),
        data={},
    )

    data = request_builder(payload)

    assert data.temperature == expected_temperature
    assert data.req.sampling_params.temperature == expected_sampling_temperature
    assert data.req.sampling_params.top_k == expected_top_k


def test_qwen3_asr_greedy_only_rejects_non_greedy_sampling(monkeypatch) -> None:
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, 101), dtype=torch.long),
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: pytest.fail(
            "non-greedy request should fail before audio decoding"
        ),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        greedy_only=True,
    )
    payload = StagePayload(
        request_id="req-asr-greedy-only-sampling",
        request=OmniRequest(
            inputs={"audio_bytes": b"wav"},
            params={"temperature": 0.1},
        ),
        data={},
    )

    with pytest.raises(ValueError, match="supports only greedy decoding") as refusal:
        request_builder(payload)

    # The refusal crosses the stage boundary as text, and chunked transcription wraps it.
    assert is_bad_request_error(RuntimeError(str(refusal.value)))
    assert is_bad_request_error(RuntimeError(f"chunk 0 failed: {refusal.value}"))


@pytest.mark.parametrize(
    ("params", "expected_repetition_penalty"),
    [
        ({}, 1.0),
        ({"repetition_penalty": 1.3}, 1.3),
    ],
)
def test_qwen3_asr_request_builder_preserves_repetition_penalty(
    monkeypatch,
    params: dict[str, float],
    expected_repetition_penalty: float,
) -> None:
    """A transcription request's repetition_penalty must reach decoding instead of being dropped."""
    request_builder = budget_test_builder(monkeypatch, num_samples=1600)
    payload = StagePayload(
        request_id="req-asr-repetition-penalty",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params=params),
        data={},
    )

    data = request_builder(payload)

    assert data.req.sampling_params.repetition_penalty == expected_repetition_penalty


def test_qwen3_asr_request_builder_preserves_audio_beyond_30_seconds(
    monkeypatch,
) -> None:
    """The request builder must not apply Whisper's default 30-second truncation."""
    sample_rate = 16000
    audio_duration_s = 31
    feature_extractor = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=sample_rate,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(
            sample_rate * audio_duration_s, dtype=np.float32
        ),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        context_length=512,
    )
    payload = StagePayload(
        request_id="req-long-asr",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = request_builder(payload)

    audio_item = data.req.multimodal_inputs.mm_items[0]
    assert audio_item.feature.shape == (1, 128, 3100)
    assert int(audio_item.feature_attention_mask.sum().item()) == 3100
    assert data.audio_duration_s == audio_duration_s


def test_qwen3_asr_request_builder_rejects_undecodable_audio(monkeypatch) -> None:
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: (_ for _ in ()).throw(
            AudioDecodeError("decode failed")
        ),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-invalid",
        request=OmniRequest(inputs={"audio_bytes": b"not-audio"}),
        data={},
    )

    with pytest.raises(ValueError, match="could not decode the uploaded audio"):
        request_builder(payload)


def test_qwen3_asr_request_builder_rejects_corrupt_local_audio_path(
    monkeypatch,
    tmp_path,
) -> None:
    corrupt_path = tmp_path / "corrupt.wav"
    corrupt_path.write_bytes(b"not-audio")

    def raise_decode_error(source):
        assert source == str(corrupt_path)
        raise RuntimeError("invalid audio data")

    monkeypatch.setattr(audio_utils, "check_torchcodec_ready", lambda: True)
    monkeypatch.setattr(audio_utils.torchaudio, "load", raise_decode_error)
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-invalid-path",
        request=OmniRequest(inputs={"audio_path": str(corrupt_path)}),
        data={},
    )

    with pytest.raises(ValueError, match="could not decode the uploaded audio"):
        request_builder(payload)


def test_qwen3_asr_request_builder_preserves_operational_audio_failure(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: (_ for _ in ()).throw(
            RuntimeError("decoder backend unavailable")
        ),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-loader-failure",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    with pytest.raises(RuntimeError, match="decoder backend unavailable"):
        request_builder(payload)


def test_qwen3_asr_rejects_full_context_before_mel_extraction(
    monkeypatch,
) -> None:
    class UnexpectedFeatureExtractor:
        hop_length = 160

        def __call__(self, *args, **kwargs):
            raise AssertionError("feature extractor should not be called")

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(16000, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=5,
        feature_extractor=UnexpectedFeatureExtractor(),
        # 100 mel frames produce 13 audio tokens, so the fake prompt has
        # 17 input tokens and exactly fills context with 5 output tokens.
        context_length=22,
    )
    payload = StagePayload(
        request_id="req-over-context",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    with pytest.raises(ValueError, match="longer than the model's context length"):
        request_builder(payload)


def test_qwen3_asr_embedding_cache_hit_skips_mel_extraction(monkeypatch) -> None:
    class UnexpectedFeatureExtractor:
        hop_length = 160

        def __call__(self, *args, **kwargs):
            raise AssertionError("feature extractor should not be called")

    class EncoderService:
        def __init__(self) -> None:
            self.lookup: tuple[str, int] | None = None
            self.embedding = torch.zeros((13, 4))

        def lookup_cached_embedding(
            self, audio_fingerprint: str, expected_tokens: int
        ) -> torch.Tensor | None:
            self.lookup = (audio_fingerprint, expected_tokens)
            return self.embedding

        def attach_embedding(self, item, embedding: torch.Tensor) -> None:
            item.precomputed_embeddings = embedding
            item.feature = None

        def encode_item(self, item) -> None:
            raise AssertionError("encoder should not be called on a cache hit")

        def submit_item(self, item):
            raise AssertionError("encoder should not be called on a cache hit")

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(16000, dtype=np.float32),
    )
    encoder_service = EncoderService()
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=UnexpectedFeatureExtractor(),
        audio_encoder_service=encoder_service,
    )
    payload = StagePayload(
        request_id="req-asr-cache-hit",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = request_builder(payload)

    assert isinstance(data, Qwen3ASRRequestData)
    item = data.req.multimodal_inputs.mm_items[0]
    assert encoder_service.lookup == (data.req.extra_key, 13)
    assert item.feature is None
    assert item.precomputed_embeddings is encoder_service.embedding
    assert item.num_audio_tokens == 13


def test_qwen3_asr_embedding_cache_miss_extracts_and_encodes(monkeypatch) -> None:
    class FeatureExtractor:
        hop_length = 160

        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, *args, **kwargs):
            self.calls += 1
            return SimpleNamespace(
                input_features=torch.zeros((1, 128, 100)),
                attention_mask=torch.ones((1, 100), dtype=torch.long),
            )

    class EncoderService:
        def __init__(self) -> None:
            self.lookup: tuple[str, int] | None = None
            self.encoded_feature: torch.Tensor | None = None

        def lookup_cached_embedding(
            self, audio_fingerprint: str, expected_tokens: int
        ) -> None:
            self.lookup = (audio_fingerprint, expected_tokens)
            return None

        def attach_embedding(self, item, embedding: torch.Tensor) -> None:
            raise AssertionError("no cached embedding should be attached")

        def encode_item(self, item) -> None:
            raise AssertionError("cache miss should submit, not block on encode")

        def submit_item(self, item):
            self.encoded_feature = item.feature
            item.precomputed_embeddings = torch.zeros((item.num_audio_tokens, 4))
            item.feature = None
            future: concurrent.futures.Future[torch.Tensor] = (
                concurrent.futures.Future()
            )
            future.set_result(item.precomputed_embeddings)
            return future

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(16000, dtype=np.float32),
    )
    feature_extractor = FeatureExtractor()
    encoder_service = EncoderService()
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        audio_encoder_service=encoder_service,
    )
    payload = StagePayload(
        request_id="req-asr-cache-miss",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    result = request_builder(payload)

    assert isinstance(result, DeferredAdmission)
    data = unwrap_built(result)
    assert encoder_service.lookup == (data.req.extra_key, 13)
    assert feature_extractor.calls == 1
    assert encoder_service.encoded_feature is not None
    assert data.req.multimodal_inputs.mm_items[0].feature is None


def test_qwen3_asr_cache_hit_keeps_the_placeholder_ids_of_the_miss(monkeypatch) -> None:
    """The second send of an audio missed the prefix cache.

    Its item is built without features on an encoder cache hit, and the placeholder ids
    were derived from the features, so they differed from the ids of the first send.
    """

    class FeatureExtractor:
        hop_length = 160

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(
                input_features=torch.zeros((1, 128, 100)),
                attention_mask=torch.ones((1, 100), dtype=torch.long),
            )

    class EncoderService:
        def __init__(self) -> None:
            self.embedding: torch.Tensor | None = None

        def lookup_cached_embedding(
            self, audio_fingerprint: str, expected_tokens: int
        ) -> torch.Tensor | None:
            return self.embedding

        def attach_embedding(self, item, embedding: torch.Tensor) -> None:
            item.precomputed_embeddings = embedding
            item.feature = None

        def submit_item(self, item):
            self.embedding = torch.zeros((item.num_audio_tokens, 4))
            self.attach_embedding(item, self.embedding)
            future: concurrent.futures.Future[torch.Tensor] = (
                concurrent.futures.Future()
            )
            future.set_result(self.embedding)
            return future

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(16000, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=FeatureExtractor(),
        audio_encoder_service=EncoderService(),
    )

    def build(request_id: str) -> Qwen3ASRRequestData:
        payload = StagePayload(
            request_id=request_id,
            request=OmniRequest(inputs={"audio_bytes": b"wav"}),
            data={},
        )
        return unwrap_built(request_builder(payload))

    first_send = build("req-first-send")
    second_send = build("req-second-send")

    assert second_send.req.multimodal_inputs.mm_items[0].precomputed_embeddings is (
        first_send.req.multimodal_inputs.mm_items[0].precomputed_embeddings
    )
    assert second_send.prompt_token_ids == first_send.prompt_token_ids


def test_qwen3_asr_cache_miss_waits_in_builder_when_asked(monkeypatch) -> None:
    class FeatureExtractor:
        hop_length = 160

        def __call__(self, *args, **kwargs):
            return SimpleNamespace(
                input_features=torch.zeros((1, 128, 100)),
                attention_mask=torch.ones((1, 100), dtype=torch.long),
            )

    class EncoderService:
        def lookup_cached_embedding(self, audio_fingerprint, expected_tokens):
            del audio_fingerprint, expected_tokens
            return None

        def encode_item(self, item) -> None:
            item.precomputed_embeddings = torch.zeros((item.num_audio_tokens, 4))
            item.feature = None

        def submit_item(self, item):
            raise AssertionError("builder should wait on encode_item, not submit_item")

    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(16000, dtype=np.float32),
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=FeatureExtractor(),
        audio_encoder_service=EncoderService(),
        should_wait_for_encode=lambda: True,
    )
    payload = StagePayload(
        request_id="req-asr-wait",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    result = request_builder(payload)

    assert isinstance(result, Qwen3ASRRequestData)
    assert result.req.multimodal_inputs.mm_items[0].feature is None


def test_qwen3_asr_result_adapter_decodes_without_text_round_trip() -> None:
    tokenizer = FakeTokenizer()
    _, result_adapter = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-asr",
        request=OmniRequest(inputs={}),
        data={},
    )
    data = Qwen3ASRRequestData(
        output_ids=[10, 100, 101, 20, 21, 22, 99],
        stage_payload=payload,
        audio_duration_s=1.25,
        finish_reason="length",
    )
    data.spec_tokens_details = {
        "spec_accept_rate": 0.5,
        "spec_accept_length": 2.0,
        "spec_num_correct_drafts": 1,
        "spec_num_proposed_drafts": 2,
        "spec_verify_ct": 1,
        "spec_correct_drafts_histogram": [0, 1],
    }

    result = result_adapter(data)

    assert result.data["text"] == " leading\u00a0middle  "
    assert result.data["language"] == "English"
    assert result.data["finish_reason"] == "length"
    assert result.data["spec_tokens_details"] == data.spec_tokens_details
    assert tokenizer.encode_calls == ["<asr_text>"]
    assert len(tokenizer.decode_calls) == 2
    assert tokenizer.decode_calls[-1] == {
        "token_ids": [20, 21, 22, 99],
        "skip_special_tokens": True,
        "clean_up_tokenization_spaces": False,
    }


@pytest.mark.parametrize(
    ("output_ids", "expected_text"),
    [
        ([30, 100, 101], ""),
        ([30, 100, 101, 20], " leading"),
    ],
)
def test_qwen3_asr_result_adapter_normalizes_none_language(
    output_ids: list[int], expected_text: str
) -> None:
    tokenizer = FakeTokenizer()
    _, result_adapter = make_qwen3_asr_scheduler_adapters(
        tokenizer=tokenizer,
        max_new_tokens=32,
        feature_extractor=object(),
    )
    payload = StagePayload(
        request_id="req-asr-none-language",
        request=OmniRequest(inputs={}),
        data={},
    )
    data = Qwen3ASRRequestData(
        output_ids=output_ids,
        stage_payload=payload,
    )

    result = result_adapter(data)

    assert result.data["text"] == expected_text
    assert result.data["language"] is None


def test_qwen3_asr_request_builder_encodes_after_offsets_are_final(
    monkeypatch,
) -> None:
    num_mel_frames = 101
    num_audio_tokens = qwen3_asr_num_audio_tokens(num_mel_frames)
    feature_extractor = lambda *args, **kwargs: SimpleNamespace(
        input_features=torch.zeros((1, 128, 3000)),
        attention_mask=torch.ones((1, num_mel_frames), dtype=torch.long),
    )
    feature_extractor.hop_length = 160
    monkeypatch.setattr(
        transcription,
        "load_audio",
        lambda source, **kwargs: np.zeros(1600, dtype=np.float32),
    )
    observed: dict[str, object] = {}

    class EncoderService:
        def lookup_cached_embedding(
            self, audio_fingerprint: str, expected_tokens: int
        ) -> None:
            return None

        def submit_item(self, item):
            observed["offsets"] = item.offsets
            observed["num_audio_tokens"] = item.num_audio_tokens
            observed["audio_fingerprint"] = item.audio_fingerprint
            item.precomputed_embeddings = torch.zeros(item.num_audio_tokens, 4)
            item.feature = None
            future: concurrent.futures.Future[torch.Tensor] = (
                concurrent.futures.Future()
            )
            future.set_result(item.precomputed_embeddings)
            return future

    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        audio_encoder_service=EncoderService(),
    )
    payload = StagePayload(
        request_id="req-asr-pre-lm",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}),
        data={},
    )

    data = unwrap_built(request_builder(payload))

    item = data.req.multimodal_inputs.mm_items[0]
    assert observed["offsets"] == item.offsets
    assert observed["num_audio_tokens"] == num_audio_tokens
    assert isinstance(observed["audio_fingerprint"], str)
    assert observed["audio_fingerprint"] == data.req.extra_key
    assert item.feature is None
    assert item.precomputed_embeddings.shape[0] == num_audio_tokens


def test_refresh_window_spans_hold_back_the_last_window_until_it_completes() -> None:
    assert refresh_window_spans(804) == [(0, 804)]
    assert refresh_window_spans(805) == [(0, 800), (800, 805)]
    assert refresh_window_spans(1750) == [(0, 800), (800, 1600), (1600, 1750)]


def realtime_audio(seconds: float) -> np.ndarray:
    # A loud first second pins the clip-wide log-mel floor, so longer refreshes of the
    # same speech keep the earlier windows byte-identical.
    rng = np.random.default_rng(3)
    audio = rng.normal(0, 0.01, int(16000 * 40)).astype(np.float32)
    audio[:16000] *= 50
    return audio[: int(16000 * seconds)]


def build_refresh(
    monkeypatch, seconds: float, *, streaming: bool = True, split: bool = True
):
    feature_extractor = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    monkeypatch.setattr(
        transcription, "load_audio", lambda source, **kwargs: realtime_audio(seconds)
    )
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        context_length=1024,
        split_refresh_windows=split,
    )
    params = {"_asr_streaming": True} if streaming else {}
    payload = StagePayload(
        request_id=f"req-refresh-{seconds}",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params=params),
        data={},
    )
    return request_builder(payload)


def test_qwen3_asr_realtime_refresh_splits_completed_windows(monkeypatch) -> None:
    data = build_refresh(monkeypatch, 17.5)

    items = data.req.multimodal_inputs.mm_items
    assert [item.num_audio_tokens for item in items] == [
        104,
        104,
        qwen3_asr_num_audio_tokens(150),
    ]
    assert data.req.extra_key is None
    ids = data.prompt_token_ids
    for item in items:
        begin, end = item.offsets[0]
        assert set(ids[begin : end + 1]) <= set(item.padding_values())
    assert [item.offsets[0][0] for item in items[1:]] == [
        item.offsets[0][1] + 1 for item in items[:-1]
    ]
    assert sum(item.num_audio_tokens for item in items) == qwen3_asr_num_audio_tokens(
        1750
    )


def test_qwen3_asr_completed_windows_keep_their_tokens_across_refreshes(
    monkeypatch,
) -> None:
    first = build_refresh(monkeypatch, 17.5)
    second = build_refresh(monkeypatch, 19.0)

    shared = first.req.multimodal_inputs.mm_items[1].offsets[0][1] + 1
    assert first.prompt_token_ids[:shared] == second.prompt_token_ids[:shared]
    assert (
        first.req.multimodal_inputs.mm_items[-1].padding_values()
        != second.req.multimodal_inputs.mm_items[-1].padding_values()
    )


def test_qwen3_asr_offline_request_keeps_one_audio_item(monkeypatch) -> None:
    data = build_refresh(monkeypatch, 17.5, streaming=False)

    assert len(data.req.multimodal_inputs.mm_items) == 1
    assert data.req.extra_key is not None


def test_qwen3_asr_refresh_keeps_one_audio_item_when_split_is_off(
    monkeypatch,
) -> None:
    data = build_refresh(monkeypatch, 17.5, split=False)

    assert len(data.req.multimodal_inputs.mm_items) == 1
    assert data.req.extra_key is not None


def test_qwen3_asr_refresh_admits_after_every_window_is_encoded(monkeypatch) -> None:
    class EncoderService:
        def __init__(self) -> None:
            self.futures: list[concurrent.futures.Future[torch.Tensor]] = []

        def lookup_cached_embedding(self, audio_fingerprint, expected_tokens) -> None:
            return None

        def submit_item(self, item):
            future: concurrent.futures.Future[torch.Tensor] = (
                concurrent.futures.Future()
            )
            self.futures.append(future)
            return future

    feature_extractor = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    monkeypatch.setattr(
        transcription, "load_audio", lambda source, **kwargs: realtime_audio(17.5)
    )
    encoder_service = EncoderService()
    request_builder, _ = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=32,
        feature_extractor=feature_extractor,
        audio_encoder_service=encoder_service,
    )
    payload = StagePayload(
        request_id="req-refresh-encode",
        request=OmniRequest(
            inputs={"audio_bytes": b"wav"}, params={"_asr_streaming": True}
        ),
        data={},
    )

    result = request_builder(payload)

    assert isinstance(result, DeferredAdmission)
    assert len(encoder_service.futures) == 3
    for future in encoder_service.futures[:2]:
        future.set_result(torch.zeros(1))
    assert not result.ready.done()
    encoder_service.futures[2].set_exception(RuntimeError("encode failed"))
    assert result.ready.done()
    with pytest.raises(RuntimeError, match="encode failed"):
        result.ready.result()


@pytest.mark.parametrize(
    ("window_probabilities", "expected_probability"),
    [
        ([0.9375], 0.9375),
        ([0.99, 0.03], 0.03),
        ([0.98, 0.94], 0.94),
    ],
)
def test_qwen3_asr_result_adapter_reads_and_aggregates_no_speech_probability(
    window_probabilities: list[float], expected_probability: float
) -> None:
    feature_extractor = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    _, result_adapter = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=16,
        feature_extractor=feature_extractor,
    )
    items = [
        SimpleNamespace(
            model_specific_data={
                "no_speech_prob_tensor": torch.tensor(probability, dtype=torch.float32)
            }
        )
        for probability in window_probabilities
    ]
    payload = StagePayload(
        request_id="req-no-speech",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
        data={},
    )
    request_data = Qwen3ASRRequestData(
        stage_payload=payload,
        output_ids=[10, 100, 20],
        language="English",
        audio_duration_s=12.0,
        finish_reason="stop",
        req=SimpleNamespace(multimodal_inputs=SimpleNamespace(mm_items=items)),
    )

    adapted = result_adapter(request_data)

    assert adapted.data["no_speech_prob"] == pytest.approx(
        expected_probability
    ), "result_adapter must materialize and min-aggregate no_speech_prob across all audio windows"


def test_qwen3_asr_result_adapter_omits_no_speech_probability_when_any_window_is_unscored() -> (
    None
):
    feature_extractor = WhisperFeatureExtractor(
        feature_size=128,
        sampling_rate=16000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    _, result_adapter = make_qwen3_asr_scheduler_adapters(
        tokenizer=FakeTokenizer(),
        max_new_tokens=16,
        feature_extractor=feature_extractor,
    )
    items = [
        SimpleNamespace(
            model_specific_data={
                "no_speech_prob_tensor": torch.tensor(0.99, dtype=torch.float32)
            }
        ),
        SimpleNamespace(model_specific_data={}),
    ]
    payload = StagePayload(
        request_id="req-no-speech-partial",
        request=OmniRequest(inputs={"audio_bytes": b"wav"}, params={}),
        data={},
    )
    request_data = Qwen3ASRRequestData(
        stage_payload=payload,
        output_ids=[10, 100, 20],
        language="English",
        audio_duration_s=12.0,
        finish_reason="stop",
        req=SimpleNamespace(multimodal_inputs=SimpleNamespace(mm_items=items)),
    )

    adapted = result_adapter(request_data)

    assert (
        "no_speech_prob" not in adapted.data
    ), "an unscored window must omit no_speech_prob instead of letting a silent window reject speech"
