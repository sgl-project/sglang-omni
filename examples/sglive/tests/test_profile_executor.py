"""Isolate the preceding image without changing what the executor must answer."""

import json
import sys
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from bench import profile_executor
from bench.executor_steps import Step, read_step
from bench.profile_executor import SERVER, compare_frames
from gateway.executor.requests import data_url, line_body

PREVIOUS = Step("model", "system", "previous request", b"previous screenshot", 8)
TARGET = Step("model", "system", "private request", b"private screenshot", 16)


def request_lines(*steps: Step) -> StringIO:
    lines = StringIO()
    for step in steps:
        body = line_body(
            step.model,
            data_url(step.screenshot),
            step.text,
            step.system,
            step.max_tokens,
        )
        print(json.dumps(body), file=lines)
    lines.seek(0)
    return lines


def test_frame_pairs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    requests: list[Step | None] = []
    request_ids: set[str] = set()
    repeated_answers = iter(("original reply", "private reply"))

    def serve(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/flush_cache":
            requests.append(None)
            return httpx.Response(200)
        else:
            assert request.url.path == "/v1/chat/completions"
        step = read_step(request.content.decode())
        requests.append(step)
        request_id = json.loads(request.content)["rid"]
        assert request_id not in request_ids
        request_ids.add(request_id)
        repeated = step == TARGET and requests[-2] == replace(
            PREVIOUS, screenshot=TARGET.screenshot, max_tokens=1
        )
        event = {
            "mode": "EXTEND",
            "elapsed_ms": 8,
            "vision_ms": 0 if repeated else 3,
            "vision_calls": 0 if repeated else 1,
        }
        (tmp_path / f"{request_id}.jsonl").write_text(json.dumps(event))
        # A different answer with the same token count must be detected.
        answer = next(repeated_answers) if repeated else "original reply"
        return httpx.Response(
            200,
            json={
                "usage": {
                    "completion_tokens": 1,
                    "prompt_tokens": 32,
                    "prompt_tokens_details": {"cached_tokens": 24 if repeated else 0},
                },
                "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            },
        )

    with httpx.Client(base_url=SERVER, transport=httpx.MockTransport(serve)) as client:
        compare_frames(client, tmp_path, request_lines(PREVIOUS, TARGET), runs=2)
    changed = [None, replace(PREVIOUS, max_tokens=1), TARGET]
    repeated = [
        None,
        replace(PREVIOUS, max_tokens=1, screenshot=TARGET.screenshot),
        TARGET,
    ]
    assert requests == [PREVIOUS] + changed + repeated + repeated + changed
    output = capsys.readouterr().out
    assert "private" not in output and "original reply" not in output
    assert data_url(TARGET.screenshot) not in output
    first, second, report = map(json.loads, output.splitlines())
    assert first["matched"] and not second["matched"]
    assert first["changed"]["target"]["vision_ms"] == 3
    assert first["repeated"]["target"]["cached_tokens"] == 24
    assert first["repeated"]["primer"]["vision_calls"] == 1
    assert report["summary"]["changed"]["steps"] == 2
    assert report["summary"]["repeated"]["without_vision"] == 2
    assert report["mismatches"] == 1


@pytest.mark.parametrize(
    "target",
    [
        None,
        replace(TARGET, model="another model"),
        replace(TARGET, system="another system"),
        replace(TARGET, screenshot=PREVIOUS.screenshot),
        replace(TARGET, text=PREVIOUS.text),
    ],
)
def test_reject_unpaired_requests(tmp_path: Path, target: Step | None) -> None:
    def no_traffic(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Unexpected request to {request.url.path}")

    lines = request_lines(PREVIOUS, target) if target else request_lines(PREVIOUS)
    with httpx.Client(
        base_url=SERVER, transport=httpx.MockTransport(no_traffic)
    ) as client:
        with pytest.raises(ValueError, match="pair 1|Pair 1"):
            compare_frames(client, tmp_path, lines, runs=1)


def test_no_cache_flush_without_timing_plugin(tmp_path: Path) -> None:
    def no_plugin(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"usage": {}, "choices": [{}]})

    with httpx.Client(
        base_url=SERVER, transport=httpx.MockTransport(no_plugin)
    ) as client:
        with pytest.raises(RuntimeError, match="No forward timings"):
            compare_frames(client, tmp_path, request_lines(PREVIOUS, TARGET), runs=1)


def test_single_step_keeps_original_output_and_cache(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def serve(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        request_id = json.loads(request.content)["rid"]
        event = {"mode": "EXTEND", "elapsed_ms": 5, "vision_ms": 1, "vision_calls": 1}
        (tmp_path / f"{request_id}.jsonl").write_text(json.dumps(event))
        return httpx.Response(
            200,
            json={
                "usage": {"completion_tokens": 1, "prompt_tokens": 32},
                "choices": [
                    {"message": {"content": "private"}, "finish_reason": "stop"}
                ],
            },
        )

    path = tmp_path / "steps.jsonl"
    path.write_text(request_lines(TARGET).getvalue())
    monkeypatch.setattr(
        sys,
        "argv",
        ["profile_executor", str(path), "--port", "1", "--profile-dir", str(tmp_path)],
    )
    client = httpx.Client(base_url=SERVER, transport=httpx.MockTransport(serve))
    with patch("httpx.Client", return_value=client):
        profile_executor.main()
    row, summary = map(json.loads, capsys.readouterr().out.splitlines())
    assert row == {
        "step": 1,
        "run": 1,
        "vision_ms": 1,
        "prefill_ms": 4,
        "decode_ms": 0,
        "vision_calls": 1,
        "prompt_tokens": 32,
        "generated_tokens": 1,
        "hit_limit": False,
    }
    assert summary["summary"]["steps"] == 1
