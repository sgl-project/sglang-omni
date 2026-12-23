"""Exercise the router check through Chat Completions without a model server."""

import json
import runpy
import sys
from pathlib import Path

import httpx
import pytest


def test_wrong_routes_fail_after_checking_all_targets(monkeypatch, capsys):
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url, body))
        tools = {tool["function"]["name"] for tool in body["tools"]}
        if "switch_tab" in tools:
            name, arguments = "switch_tab", {"index": 99}
        else:
            name, arguments = "open_app", {"name": "Wrong app"}
        call = {"function": {"name": name, "arguments": arguments}}
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"tool_calls": [call]}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    monkeypatch.setenv("EXECUTOR_BASE_URL", "https://example.org/v1")
    monkeypatch.setenv("EXECUTOR_MODEL", "test-router")
    monkeypatch.setenv("EXECUTOR_REASONING", "none")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with pytest.raises(SystemExit) as exit_status:
        runpy.run_path(
            str(Path(__file__).with_name("route_run.py")), run_name="__main__"
        )
    assert exit_status.value.code == 1
    output = capsys.readouterr().out
    assert "Wrong app" in output and "expected" in output
    assert output.count("FAIL expected") == len(requests)
    assert output.count("p50") == 3
    assert all(url == "https://example.org/v1/chat/completions" for url, _ in requests)
    assert all(
        body["model"] == "test-router" and body["reasoning_effort"] == "none"
        for _, body in requests
    )
    prompts = {body["messages"][0]["content"] for _, body in requests}
    for target in ("Mac", "Windows computer", "web browser"):
        assert any(f"controls a {target} " in prompt for prompt in prompts)
