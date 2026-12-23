"""Exercise the dry run without a live endpoint."""

import runpy
import sys
from pathlib import Path

import httpx
import pytest


def test_incorrect_routes_fail_after_all_platforms(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("EXECUTOR_BASE_URL", "http://example.test/v1")
    monkeypatch.setenv("EXECUTOR_MODEL", "test-model")
    calls = []

    async def post(
        self: httpx.AsyncClient, url: str, *, json: dict, headers: dict
    ) -> httpx.Response:
        calls.append((url, json["model"]))
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"finish_reason": "length"}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(SystemExit) as result:
        runpy.run_path(
            str(Path(__file__).with_name("route_run.py")), run_name="__main__"
        )
    assert result.value.code == 1
    output = capsys.readouterr().out
    assert len(calls) >= 20
    assert set(calls) == {("http://example.test/v1/chat/completions", "test-model")}
    for name in ("macOS", "Windows", "Browser"):
        assert name in output
    assert output.count("p50=") >= 3


def test_route_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "path", sys.path.copy())
    matches = runpy.run_path(str(Path(__file__).with_name("route_run.py")))["matches"]
    app = {"action": "open_app", "name": "TextEdit"}
    assert matches({"action": "open_app", "name": "textedit"}, app)
    assert not matches({"action": "open_app", "name": "Notes"}, app)
    assert not matches({"action": "open_app"}, app)
    assert not matches(
        {"action": "switch_tab", "index": 1}, {"action": "switch_tab", "index": 2}
    )
