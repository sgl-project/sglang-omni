"""Exercise the router check through Chat Completions without a model server."""

import asyncio
import json
import os
import runpy
import sys
from pathlib import Path

import httpx
import pytest
from gateway import executor, router

SCRIPT = str(Path(__file__).with_name("route_run.py"))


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
        runpy.run_path(SCRIPT, run_name="__main__")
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


@pytest.mark.parametrize(
    "mac_save, windows_save, exit_code",
    [
        ("Cmd+S", "Ctrl+S", 0),
        ("Meta + s", "control+s", 0),
        ("Ctrl+S", "Control+s", 1),
        ("Command+s", "Ctrl+Shift+S", 1),
    ],
)
def test_shortcuts_and_host_state(monkeypatch, mac_save, windows_save, exit_code):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("DESKTOP", "0")
    host = sys.platform
    runner = runpy.run_path(SCRIPT)
    cases = runner["CASES"]
    cases.clear()
    save = "Save this file."
    cases["macOS"] = [
        ([], "TextEdit", save, {"action": "press_key", "key": "Command+s"}),
        ([], "TextEdit", "Press Enter.", {"action": "press_key", "key": "Enter"}),
    ]
    cases["Windows"] = [
        ([], "Notepad", save, {"action": "press_key", "key": "Control+s"}),
    ]
    replies = iter([mac_save, "Return", windows_save])

    def respond(request):
        assert sys.platform == host and os.environ["DESKTOP"] == "0"
        assert sys.modules["gateway.executor"] is executor
        assert sys.modules["gateway.router"] is router
        call = {"function": {"name": "press_key", "arguments": {"key": next(replies)}}}
        return httpx.Response(
            200,
            request=request,
            json={"choices": [{"message": {"tool_calls": [call]}}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    assert asyncio.run(runner["main"]()) == exit_code
    assert next(replies, None) is None


def test_only_explicit_look_passes(monkeypatch, capsys):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runner = runpy.run_path(SCRIPT)
    call = {"function": {"name": "look", "arguments": "{}"}}
    choices = [
        {"finish_reason": "length", "message": {"tool_calls": [call]}},
        {"message": {"content": "", "tool_calls": []}},
        {"message": {"content": None}},
        {"message": {"content": "No tool here."}},
        {"message": {"tool_calls": [call, call]}},
        {"message": {"content": None, "tool_calls": [call]}},
        {"message": {"content": "<function=look></function>", "tool_calls": []}},
    ]
    cases = runner["CASES"]
    cases.clear()
    cases["browser"] = [
        ([], "Tabs: [1] Mail (active)", "Click the Compose button.", {"action": "look"})
    ] * len(choices)
    replies = iter(choices)

    def respond(request):
        return httpx.Response(200, request=request, json={"choices": [next(replies)]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    assert asyncio.run(runner["main"]()) == 1
    output = capsys.readouterr().out
    assert "2/7 passed" in output and "fallbacks=5" in output
    assert output.count("FAIL fallback") == 5
    assert "FAIL fallback (truncated)" in output
    assert output.count("FAIL fallback (empty response)") == 2
    assert output.count("PASS") == 2
