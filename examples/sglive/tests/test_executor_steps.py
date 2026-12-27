"""The local profiler consumes real line requests and accounts for complete calls."""

import json

import pytest
from bench.executor_steps import Step, Timing, aggregate, read_step, summarize
from gateway.executor.requests import data_url, line_body


def test_keep_prompt_and_image_bytes() -> None:
    body = line_body("model", data_url(b"frame"), "选择 Agents", "instructions", 1)
    step = read_step(json.dumps(body))
    assert step == Step("model", "instructions", "选择 Agents", b"frame", 1)


def test_never_fetch_screenshots() -> None:
    body = line_body("model", "https://example.org/screen.jpg", "next")
    with pytest.raises(ValueError, match="inline JPEG"):
        read_step(json.dumps(body))


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 0.7},
        {"chat_template_kwargs": {"enable_thinking": True}},
        {"max_tokens": 0},
        {"max_tokens": True},
    ],
)
def test_reject_unsupported_sampling(options: dict) -> None:
    body = line_body("model", data_url(b"frame"), "next")
    with pytest.raises(ValueError, match="greedy"):
        read_step(json.dumps(body | options))


def test_reject_multiple_screens_instead_of_dropping_one() -> None:
    images = (data_url(b"left"), data_url(b"right"), data_url(b"other"))
    with pytest.raises(ValueError):
        read_step(json.dumps(line_body("model", images, "next")))


def test_shares_and_medians_include_one_token_calls() -> None:
    samples = [
        Timing(1, 9, 0, 50, 1, True),
        Timing(18, 1, 1, 50, 2, False),
        Timing(1, 20, 49, 100, 50, False),
    ]
    assert summarize(samples) == {
        "steps": 3,
        "step_p50_ms": 20,
        "vision_pct": 20,
        "prefill_pct": 30,
        "decode_pct": 50,
        "without_vision": 0,
        "limit_hits": 1,
    }


def test_empty_input_cannot_produce_measurements() -> None:
    with pytest.raises(ValueError, match="timed executor step"):
        summarize([])


PREFILL = {"mode": "EXTEND", "elapsed_ms": 12, "vision_ms": 3, "vision_calls": 1}
CACHED = {"mode": "EXTEND", "elapsed_ms": 7, "vision_ms": 0, "vision_calls": 0}
DECODE = {"mode": "DECODE", "elapsed_ms": 4, "vision_ms": 0, "vision_calls": 0}


def test_split_nested_vision_once_over_multiple_chunks() -> None:
    timing = aggregate([PREFILL, CACHED, DECODE, DECODE], 150, 3, False)
    assert timing == Timing(3, 16, 8, 150, 3, False, 1)
    assert timing.total_ms == 27


def test_single_token_without_running_vision() -> None:
    timing = aggregate([CACHED], 40, 1, True)
    assert timing == Timing(0, 7, 0, 40, 1, True, 0)
    assert summarize([timing])["without_vision"] == 1


@pytest.mark.parametrize(
    "records",
    [
        [PREFILL],
        [DECODE],
        [DECODE, PREFILL],
        [PREFILL, DECODE, CACHED],
        [PREFILL | {"vision_ms": 13}, DECODE],
        [PREFILL, DECODE | {"mode": "MIXED"}],
    ],
)
def test_reject_incomplete_or_ambiguous_traces(records: list[dict]) -> None:
    with pytest.raises(ValueError):
        aggregate(records, 100, 2, False)
