# SPDX-License-Identifier: Apache-2.0
"""Index-Echo alignment checks with the optional dubbing frontend installed."""

import re
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from sglang.srt.model_executor.forward_batch_info import (
    get_server_return_hidden_states_mode,
)
from sglang.srt.runtime_context import get_context

from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.models.index_echo_s2st.config import IndexEchoS2STPipelineConfig

projection = pytest.importorskip("sglang_omni.models.index_translate.projection")
dubbing = pytest.importorskip("sglang_omni.models.index_translate.dubbing")


@pytest.mark.parametrize(
    ("raw", "spoken"),
    [("0", "영"), ("70km", "칠십km"), ("100km", "일백km"), ("10,100", "일만일백")],
)
def test_korean_bridge_uses_trained_numerals(raw: str, spoken: str) -> None:
    assert re.sub(r"(\d[\d,]*)\s*", projection.korean_number, raw) == spoken


@pytest.mark.parametrize(
    ("language", "text", "spoken"),
    [
        ("zh", "【活动】 请到 A 区，", "活动请到A区。"),
        (
            "en",
            "<|timestamp|> [00:12] The train (01:32:45.2) leaves.",
            "The train leaves.",
        ),
        ("es", "(01:45) El vuelo sale a las ocho.", "El vuelo sale a las ocho."),
        ("ja", "【活動】", "【活動】"),
    ],
)
def test_spoken_text_uses_each_language_frontend(
    language: str, text: str, spoken: str
) -> None:
    bridge = object.__new__(projection.SpeechProjection)
    bridge.number_reader = Mock()
    assert bridge.normalize(text, language) == spoken


def test_unrecognized_number_does_not_send_an_empty_tag_to_wetext() -> None:
    bridge = object.__new__(projection.SpeechProjection)
    normalizer = Mock()
    normalizer.tag.return_value = ""
    bridge.normalizers = {"en": normalizer}
    bridge.number_reader = Mock()
    bridge.number_reader.number_to_words.return_value = "forty-four"
    assert bridge.normalize("Call +44.", "en") == "Call +forty-four."
    normalizer.verbalize.assert_not_called()


def test_bridge_character_alignment() -> None:
    assert projection.original_positions("五十三歳", "53歳", "ja") == [0, 1, 2, 2, 3]
    assert projection.original_positions("오십삼세", "53세", "ko") == [0, 0, 1, 2, 3]
    assert projection.overlapping([(0, 2), (2, 3), (7, 9)], (1, 4)) == [0, 1]
    assert projection.overlapping([(0, 2), (2, 3), (7, 9)], (5, 6)) == [2]


def test_japanese_punctuation_keeps_following_readings_aligned() -> None:
    """A pause shifted later tokens onto neighbouring words in a Japanese dub."""
    bridge = object.__new__(projection.SpeechProjection)
    bridge.japanese = Mock()
    bridge.japanese.run_frontend.return_value = [
        {"string": word, "pron": reading}
        for word, reading in [
            ("東京", "トーキョー"),
            ("、", "、"),
            ("大阪", "オーサカ"),
            ("、", "、"),
            ("京都", "キョート"),
            ("、", "、"),
            ("札幌", "サッポロ"),
        ]
    ]
    spoken, words, readings = bridge.japanese_words("東京、大阪、京都、札幌")
    assert [spoken[start:end] for start, end in readings] == spoken.split()
    start = spoken.index("ート")
    assert projection.overlapping(readings, (start, start + 2)) == [2]
    assert words[2] == (6, 9)


def test_dubbing_stages_use_the_same_pinned_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The language and speech stages resolved the latest release despite a pin."""

    def snapshot(
        model_path: str, *, revision: str | None, local_files_only: bool
    ) -> Path:
        assert model_path == "IndexTeam/Index-Echo-S2ST-2B"
        return tmp_path / (revision or "main")

    monkeypatch.setattr(
        "sglang_omni.models.index_translate.config.resolve_model_path", snapshot
    )
    pipeline = IndexEchoS2STPipelineConfig(model_path="IndexTeam/Index-Echo-S2ST-2B")
    pipeline.stage_named("translate").engine.revision = "pinned"
    build = Mock()
    monkeypatch.setattr(dubbing.DubbingEngine, "build", build)
    dubbing.create_executor(
        pipeline.model_path,
        dtype="bfloat16",
        server_args_overrides={"revision": "pinned"},
    )
    assert build.call_args.args[0] == str(tmp_path / "pinned")
    for stage_name in ("translate", "tts_engine", "vocoder"):
        stage = pipeline.stage_named(stage_name)
        settings = resolve_stage_factory_args(stage, pipeline)
        expected = tmp_path / "pinned"
        if stage_name != "translate":
            expected = expected / "cosyvoice3"
        else:
            pass
        assert settings["model_path"] == str(expected)
    pipeline.stage_named("tts_engine").engine.revision = "another-release"
    with pytest.raises(ValueError, match="same package revision"):
        pipeline.stage_factory_kwargs("translate")


def test_english_target_guard_waits_for_the_transcript_boundary() -> None:
    vocabulary = {"Given": 0, "字": 1, "あ": 2, "한": 3, "。\n": 4, "É": 5, "\n": 6}
    breaks, mask = dubbing.english_target_mask(vocabulary, "".join, "cpu")
    assert breaks == {4, 6}
    assert mask.tolist() == [False, True, True, True, False, False, False]

    english = dubbing.DubbingRequest(line_breaks=breaks, source_script_mask=mask)
    other = dubbing.DubbingRequest()
    for row in (english, other):
        row.req = Mock(
            sampling_params=dubbing.SamplingParams(),
            custom_logit_processor=None,
            omni_data=row,
            output_ids=[1, 2],
        )
    batch = Mock(reqs=[english.req, other.req])
    requests = [Mock(data=other), Mock(data=english)]
    runner = object.__new__(dubbing.DubbingRunner)
    logits = Mock(next_token_logits=torch.ones(2, 8))
    assert not runner.lookahead_eligible(batch)
    runner.process_sampling_logits(logits, requests)
    assert logits.next_token_logits.eq(1).all()

    other.req.output_ids.append(6)
    english.req.output_ids.append(4)
    assert runner.lookahead_eligible(batch)
    for _ in range(2):
        logits.next_token_logits.fill_(1)
        runner.process_sampling_logits(logits, requests)
        assert logits.next_token_logits[0].eq(1).all()
        assert torch.equal(torch.isneginf(logits.next_token_logits[1, :7]), mask)
        assert logits.next_token_logits[1, 7] == 1
        english.req.output_ids.append(0)


def test_truncated_translation_never_reaches_synthesis() -> None:
    processor = object.__new__(dubbing.DubbingProcessor)
    processor.tokenizer = Mock()
    processor.tokenizer.decode.return_value = "原文\nA translation that is"
    request = dubbing.TranslationRequest(
        stage_payload=dubbing.StagePayload(
            "clip", dubbing.OmniRequest(inputs={}), b"audio"
        ),
        input_ids=torch.tensor([3]),
        language="en",
        finish_reason="length",
    )
    with pytest.raises(dubbing.IndexRequestError, match="token limit"):
        processor.result(request)


def test_mixed_transcript_is_not_a_japanese_source_label() -> None:
    processor = object.__new__(dubbing.DubbingProcessor)
    processor.tokenizer = Mock()
    processor.projection = Mock()
    transcript = "しかし、the document is not a treasure map."
    processor.tokenizer.decode.return_value = transcript + "\n地図ではない。"
    start = len(transcript) + 1
    processor.tokenizer.return_value = Mock(
        input_ids=[1, 2], offset_mapping=[(0, start), (start, start + 7)]
    )
    request = dubbing.TranslationRequest(
        stage_payload=dubbing.StagePayload(
            "clip", dubbing.OmniRequest(inputs={}), b"audio"
        ),
        input_ids=torch.tensor([3]),
        audio_starts=[0],
        audio_embeddings=[torch.zeros(1, 3)],
        language="ja",
    )
    target = processor.result(request).data
    assert isinstance(target, dubbing.DubTarget)
    assert target.transcript == transcript and target.language == "ja"
    assert target.spans == [(0, 7)]


@pytest.mark.parametrize(
    ("config", "batched"),
    [
        ('{"hidden_size": 4096}', True),
        ('{"text_config": {"hidden_size": 2048}}', False),
        (
            '{"hidden_size": 4096, "quantization_config": {"quant_method": "compressed-tensors"}}',
            False,
        ),
    ],
)
def test_alignment_prefill_fits_the_captured_graph(
    tmp_path: Path, config: str, batched: bool
) -> None:
    """The 9B alignment pass fell back to eager execution even for short clips."""
    (tmp_path / "config.json").write_text(config)
    engine = dubbing.DubbingEngine()
    engine.checkpoint_dir = str(tmp_path)
    engine.context_length = 4096
    engine.server_args_overrides = {"max_running_requests": 4}
    overrides = dict(engine.generation_defaults(dtype="bfloat16"))
    engine.adjust_overrides(overrides)
    options = engine.extra_scheduler_kwargs()
    with get_context().override_server_args(**overrides):
        captured = get_server_return_hidden_states_mode()
    if batched:
        runner = object.__new__(dubbing.DubbingRunner)
        batch = Mock(reqs=[Mock(is_prefill_only=False), Mock(is_prefill_only=True)])
        required = runner.requested_capture_hidden_mode_prefill(batch, [])
        assert required == dubbing.CaptureHiddenMode.FULL
        assert captured >= required
        assert options["prefill_coalesce_requests"] == overrides["max_running_requests"]
    else:
        assert captured == dubbing.CaptureHiddenMode.NULL
        assert not options.get("prefill_coalesce_requests")
        assert not options.get("async_prefill")


@pytest.mark.parametrize(
    ("settings", "deterministic"),
    [
        ({}, True),
        ({"enable_deterministic_inference": False}, False),
        ({"attention_backend": "flashinfer"}, False),
        ({"prefill_attention_backend": "flashinfer"}, False),
        ({"quantization": "fp8"}, False),
    ],
)
def test_dubbing_alignment_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    settings: dict[str, object],
    deterministic: bool,
) -> None:
    monkeypatch.setattr(dubbing.current_platform, "is_cuda", lambda: True)
    (tmp_path / "config.json").write_text('{"hidden_size": 2048}')
    engine = dubbing.DubbingEngine()
    engine.checkpoint_dir = str(tmp_path)
    engine.context_length = 4096
    engine.server_args_overrides = {"max_running_requests": 16, **settings}
    overrides = {**engine.generation_defaults(dtype="bfloat16"), **settings}
    engine.adjust_overrides(overrides)
    assert overrides.get("enable_deterministic_inference", False) == deterministic


@pytest.fixture
def target() -> dubbing.DubTarget:
    return dubbing.DubTarget(
        reference=b"audio",
        transcript="source",
        translation="target",
        normalized="target",
        language="en",
        input_ids=[4, 5, 6],
        audio_start=0,
        audio_embeddings=torch.zeros(1, 3),
        spans=[(0, 3), (3, 6)],
    )


def test_alignment_owns_its_rows_after_the_next_graph_replay(
    target: dubbing.DubTarget,
) -> None:
    runner = object.__new__(dubbing.DubbingRunner)
    requests = []
    for key, data in (("first", b"a"), ("align", target), ("last", b"b")):
        payload = dubbing.StagePayload(key, dubbing.OmniRequest(inputs={}), data)
        request = dubbing.DubbingRequest(stage_payload=payload)
        requests.append(dubbing.SchedulerRequest(key, data=request))

    batch = Mock(extend_seq_lens_cpu=[2, 3, 1], input_ids=torch.arange(6))
    hidden = torch.arange(18).reshape(6, 3)
    result = dubbing.GenerationBatchResult(
        logits_output=dubbing.LogitsProcessorOutput(
            next_token_logits=None, hidden_states=hidden
        )
    )
    runner.post_prefill(result, batch, Mock(), requests)
    hidden.zero_()
    torch.testing.assert_close(target.hidden, torch.tensor([[9, 10, 11], [12, 13, 14]]))


def test_dubbing_replay_routes_only_the_alignment_pass(
    target: dubbing.DubTarget,
) -> None:
    payload = dubbing.StagePayload("clip", dubbing.OmniRequest(inputs={}), target)
    assert dubbing.next_stage("clip", payload) == "translate"
    payload.data = {"target_embeddings": torch.zeros((1, 3))}
    assert dubbing.next_stage("clip", payload) == "preprocessing"


def test_vocoder_reserves_the_longest_dubbing_speech(
    tmp_path: Path, target: dubbing.DubTarget
) -> None:
    pipeline = IndexEchoS2STPipelineConfig(model_path=str(tmp_path))
    settings = resolve_stage_factory_args(pipeline.stage_named("vocoder"), pipeline)
    processor = object.__new__(dubbing.DubbingProcessor)
    processor.projection = Mock()
    processor.projection.project.return_value = torch.zeros(512, 3)
    target.hidden = torch.zeros(6, 3)
    request = dubbing.OmniRequest(inputs={}, params={"max_new_tokens": 8192})
    payload = dubbing.StagePayload("clip", request, target)
    result = processor.result(dubbing.DubbingRequest(stage_payload=payload))
    speech_tokens = result.request.params["max_new_tokens"]
    assert speech_tokens == settings["generated_tokens_per_row"]


def test_chinese_projection_normalize_handles_long_comma_runs_in_linear_time() -> None:
    bridge = object.__new__(projection.SpeechProjection)
    bridge.number_reader = Mock()
    raw_text = "中" + "," * 20000 + "a"
    max_elapsed_seconds = 0.5

    start_seconds = time.perf_counter()
    normalized = bridge.normalize(raw_text, "zh")
    elapsed_seconds = time.perf_counter() - start_seconds

    assert bridge.normalize("你好，，", "zh") == "你好。"
    assert normalized == raw_text
    assert (
        elapsed_seconds < max_elapsed_seconds
    ), f"SpeechProjection.normalize took {elapsed_seconds:.3f}s on {len(raw_text)} chars"
