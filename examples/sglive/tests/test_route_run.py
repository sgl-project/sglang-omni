"""Unit tests for the router check script (tests/route_run.py)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

TESTS_DIR = Path(__file__).resolve().parent
for path in (TESTS_DIR.parent, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import route_run
from gateway import router
from pydantic import JsonValue


def test_cli_reports_unknown_platform_without_traceback() -> None:
    """A misspelled platform should produce a usage error without a traceback."""
    result = subprocess.run(
        [sys.executable, str(TESTS_DIR / "route_run.py"), "windwos"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "windwos" in result.stderr
    for platform in ("macos", "windows", "browser"):
        assert platform in result.stderr


def test_case_sets_are_split_have_english_cases_and_bypass_instant() -> None:
    assert set(route_run.CASE_SETS) == {"macos", "windows", "browser"}
    english_cases = [
        case
        for cases in route_run.CASE_SETS.values()
        for case in cases
        if case.text.isascii()
    ]
    assert len(english_cases) >= 10
    route_run.validate_no_instant_cases(route_run.CASE_SETS)

    instant_case = route_run.RouteCase(
        (), "Active window: Untitled - Notepad", "undo", "press_key", {}
    )
    with pytest.raises(AssertionError, match="hits router.instant"):
        route_run.validate_no_instant_cases({"windows": [instant_case]})


def test_matches_expected_checks_action_and_key_arguments() -> None:
    open_case = route_run.RouteCase(
        (), "Active window: Claude", "launch Slack", "open_app", {"name": ("Slack",)}
    )
    assert route_run.matches_expected(
        {"action": "open_app", "name": "slack"}, open_case, "macos"
    )
    assert not route_run.matches_expected(
        {"action": "open_app", "name": "Safari"}, open_case, "macos"
    )
    assert not route_run.matches_expected({"action": "look"}, open_case, "macos")

    key_case = route_run.RouteCase(
        (), "Active window: Editor", "Save", "press_key", {"key": ("Command+s",)}
    )
    assert route_run.matches_expected(
        {"action": "press_key", "key": "Cmd+S"}, key_case, "macos"
    )
    assert not route_run.matches_expected(
        {"action": "press_key", "key": "Control+s"}, key_case, "macos"
    )

    tab_case = route_run.RouteCase(
        (), "Tabs: [1] Mail  [2] 2048", "切换到 2048", "switch_tab", {"index": 2}
    )
    assert route_run.matches_expected(
        {"action": "switch_tab", "index": 2}, tab_case, "browser"
    )
    assert not route_run.matches_expected(
        {"action": "switch_tab", "index": 1}, tab_case, "browser"
    )

    text_case = route_run.RouteCase(
        (),
        "Active window: Untitled — TextEdit",
        "明天见",
        "type_text",
        {"text": ("明天见",)},
    )
    assert route_run.matches_expected(
        {"action": "type_text", "text": "明天见"}, text_case, "macos"
    )
    assert not route_run.matches_expected(
        {"action": "type_text", "text": "帮我打字明天见"}, text_case, "macos"
    )


@pytest.mark.parametrize(
    ("mode", "expected_key", "model_key", "should_pass"),
    [
        ("macos", "Command+s", "Cmd++S", False),
        ("macos", "Option+Left", "Opt+Left", False),
        ("macos", "Shift+ArrowLeft", "Shift+Left", True),
        ("windows", "Alt+ArrowDown", "Alt+Down", True),
        ("windows", "Win+Left", "Meta+ArrowLeft", True),
        ("macos", "Shift+Left", "Shift+Right", False),
        ("browser", "ArrowLeft", "Left", False),
    ],
)
def test_shortcut_scoring_follows_target_keyboard(
    mode: str, expected_key: str, model_key: str, should_pass: bool
) -> None:
    """Grade the emitted shortcut as the target keyboard would execute it."""
    case = route_run.RouteCase(
        (),
        "Active editor",
        "Use the shortcut once.",
        "press_key",
        {"key": expected_key},
    )

    def respond(request: httpx.Request) -> httpx.Response:
        call = {"function": {"name": "press_key", "arguments": {"key": model_key}}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            passed, count, _, _, lines = await route_run.run_set(
                mode, [case], http=client
            )
        assert (passed, count) == (int(should_pass), 1)
        assert ("[PASS]" if should_pass else "[FAIL]") in lines[1]

    asyncio.run(run())


def test_run_all_reads_env_and_exits_nonzero_on_mismatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EXECUTOR_BASE_URL", "https://router.example/v1")
    monkeypatch.setenv("EXECUTOR_MODEL", "demo-router-model")
    monkeypatch.setenv("EXECUTOR_REASONING", "none")

    seen_requests: list[tuple[str, str, set[str]]] = []

    def expected_reply(case: route_run.RouteCase) -> dict:
        if case.action == "type_text":
            return {"action": "type_text", "text": case.text}
        reply: dict[str, object] = {"action": case.action}
        for field, value in case.expected_args.items():
            reply[field] = value[0] if isinstance(value, tuple) else value
        return reply

    expected_by_request = {
        (mode, case.log, case.screen, case.text): expected_reply(case)
        for mode, cases in route_run.CASE_SETS.items()
        for case in cases
    }

    async def fake_route(
        http: httpx.AsyncClient,
        base_url: str,
        model: str,
        text: str,
        log: list[str],
        screen: str,
        vocabulary: str,
        reasoning: str | None = None,
    ) -> dict:
        assert base_url == "https://router.example/v1"
        assert model == "demo-router-model"
        assert reasoning == "none"
        mode = "macos" if router.MACOS else ("windows" if router.DESKTOP else "browser")
        tool_names = {entry["function"]["name"] for entry in router.ROUTER_TOOLS}
        seen_requests.append((mode, text, tool_names))
        return expected_by_request[(mode, tuple(log), screen, text)]

    ok, lines = asyncio.run(route_run.run_all(route_fn=fake_route))
    assert ok is True
    joined = "\n".join(lines)
    assert "Model: demo-router-model" in joined
    assert "Summary [macos]:" in joined
    assert "Summary [windows]:" in joined
    assert "Summary [browser]:" in joined
    assert "p50 " in joined
    assert "total " in joined
    for mode, _, tool_names in seen_requests:
        if mode == "browser":
            assert "switch_tab" in tool_names and "open_app" not in tool_names
        else:
            assert "open_app" in tool_names and "switch_tab" not in tool_names

    # Returning a wrong route must make main() exit with status code 1.
    def failing_transport(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert str(request.url) == "https://router.example/v1/chat/completions"
        assert payload["model"] == "demo-router-model"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "ignore",
                                        "arguments": "{}",
                                    },
                                }
                            ]
                        },
                    }
                ]
            },
        )

    real_client = httpx.AsyncClient(transport=httpx.MockTransport(failing_transport))
    monkeypatch.setattr(
        route_run.httpx, "AsyncClient", lambda *args, **kwargs: real_client
    )
    assert route_run.main(["browser"]) == 1
    captured = capsys.readouterr().out
    assert "Model: demo-router-model" in captured
    assert "Summary [browser]:" in captured
    assert "[FAIL]" in captured


@pytest.mark.parametrize(
    "response_body, should_pass, expected_fallbacks",
    [
        (
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "look", "arguments": "{}"},
                                }
                            ]
                        },
                    }
                ]
            },
            True,
            0,
        ),
        (
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": ""},
                    }
                ]
            },
            False,
            1,
        ),
        (
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": ""},
                    }
                ]
            },
            False,
            1,
        ),
        (
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "look", "arguments": "{}"},
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "ignore", "arguments": "{}"},
                                },
                            ]
                        },
                    }
                ]
            },
            False,
            1,
        ),
    ],
)
def test_fallback_look_fails_look_cases_and_reports_count(
    response_body: dict, should_pass: bool, expected_fallbacks: int
) -> None:
    look_case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=response_body)
        )
    )
    passed, count, _, _, lines = asyncio.run(
        route_run.run_set(
            "browser",
            [look_case],
            base_url="https://router.example/v1",
            model="demo-router-model",
            http=client,
        )
    )
    asyncio.run(client.aclose())
    assert count == 1
    assert (passed == 1) is should_pass
    joined = "\n".join(lines)
    assert f"fallbacks {expected_fallbacks}" in joined
    if should_pass:
        assert "[PASS]" in joined
    else:
        assert "[FAIL]" in joined
        assert "fallback look" in joined


def test_invalid_tool_arguments_fail_one_case_and_keep_the_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A bad tab index must not prevent the next case from running."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail  [2] Calendar",
        "Switch to Calendar.",
        "switch_tab",
        {"index": 2},
    )
    monkeypatch.setattr(route_run, "CASE_SETS", {"browser": [case, case]})
    indices = iter(["invalid", 2])

    def respond(request: httpx.Request) -> httpx.Response:
        call = {
            "function": {"name": "switch_tab", "arguments": {"index": next(indices)}}
        }
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)

    assert route_run.main(["browser"]) == 1
    output = capsys.readouterr().out
    assert output.index("[FAIL]") < output.index("[PASS]")
    assert "Invalid integer for switch_tab.index" in output
    assert "Summary [browser]: 1/2 passed" in output
    assert "p50" in output
    assert "Total: 1/2 passed" in output


def test_browser_router_prompt_guards_against_switch_tab_dropping_actions() -> None:
    """Browser prompt must restrict switch_tab to pure tab switches, like open_app on desktop."""
    browser_prompt = router.router_prompt(desktop=False)
    desktop_prompt = router.router_prompt(desktop=True)
    assert "switch_tab:" in browser_prompt
    assert "open_app:" not in browser_prompt
    assert "open_app:" in desktop_prompt
    assert "switch_tab:" not in desktop_prompt


def test_route_request_switches_tools_and_target_from_platform_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Patching DESKTOP and MACOS alone updates route_request prompt, tools and validation."""
    request_bodies: list[dict[str, JsonValue]] = []
    replies = iter(
        [
            {"name": "open_app", "arguments": '{"name":"TextEdit"}'},
            {"name": "open_app", "arguments": '{"name":"notepad"}'},
            {"name": "switch_tab", "arguments": '{"index":2}'},
        ]
    )

    def respond(request: httpx.Request) -> httpx.Response:
        request_bodies.append(json.loads(request.content.decode()))
        call = {"id": "call_1", "type": "function", "function": next(replies)}
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"content": None, "tool_calls": [call]},
                    }
                ]
            },
        )

    async def run() -> None:
        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as client:
            for desktop, macos, utterance, expected in (
                (
                    True,
                    True,
                    "Launch TextEdit",
                    {"action": "open_app", "name": "TextEdit"},
                ),
                (
                    True,
                    False,
                    "Launch Notepad",
                    {"action": "open_app", "name": "notepad"},
                ),
                (False, False, "Go to Mail tab", {"action": "switch_tab", "index": 2}),
            ):
                monkeypatch.setattr(router, "DESKTOP", desktop)
                monkeypatch.setattr(router, "MACOS", macos)
                actual = await router.route_request(
                    client,
                    "https://router.example/v1",
                    "demo-router-model",
                    utterance,
                    [],
                    "Active window: Test",
                    "SGLang",
                )
                assert actual == expected

    asyncio.run(run())
    macos_system = request_bodies[0]["messages"][0]["content"]
    windows_system = request_bodies[1]["messages"][0]["content"]
    browser_system = request_bodies[2]["messages"][0]["content"]
    assert "controls a Mac by voice" in macos_system and "open_app:" in macos_system
    assert (
        "controls a Windows computer by voice" in windows_system
        and "open_app:" in windows_system
    )
    assert (
        "controls a web browser by voice" in browser_system
        and "switch_tab:" in browser_system
    )
    assert "the screen" in macos_system and "a page" in browser_system
    assert "TextEdit" in json.dumps(request_bodies[0]["tools"])
    assert "notepad" in json.dumps(request_bodies[1]["tools"])
    assert "switch_tab" in json.dumps(request_bodies[2]["tools"])


def test_explicit_click_count_is_not_treated_as_fallback_look(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit repeat_click tool call returning look with click_count is not a fallback."""
    monkeypatch.setattr(router, "EXPLICIT_CLICK_COUNT", True)
    repeat_case = route_run.RouteCase(
        (),
        "Tabs: [1] Counter (active)",
        "Click the button four times.",
        "look",
        {},
    )
    reply_body = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "repeat_click",
                                "arguments": '{"total":"4"}',
                            },
                        }
                    ]
                },
            }
        ]
    }
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=reply_body)
        )
    )
    passed, count, _, _, lines = asyncio.run(
        route_run.run_set(
            "browser",
            [repeat_case],
            base_url="https://router.example/v1",
            model="demo-router-model",
            http=client,
        )
    )
    asyncio.run(client.aclose())
    assert (passed, count) == (1, 1)
    assert "fallbacks 0" in "\n".join(lines)
