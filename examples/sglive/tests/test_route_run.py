"""Check how the router and dictation scripts send requests and score replies without a live model."""

from __future__ import annotations

import asyncio
import io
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

import dictation_route_run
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


def test_browser_followups_depend_on_history() -> None:
    cases = route_run.CASE_SETS["browser"]
    actions_by_input: dict[tuple[str, str], set[str]] = {}
    for case in cases:
        if case.log:
            actions_by_input.setdefault((case.screen, case.text), set()).add(
                case.action
            )
    assert {"look", "type_text"} in actions_by_input.values()
    assert {"ignore", "type_text"} in actions_by_input.values()


def test_windows_language_switch_distinguishes_mentioning_save_from_saving() -> None:
    for history, english_text in (
        (route_run.WINDOWS_TYPING, True),
        (route_run.WINDOWS_EN_TYPING, False),
    ):
        followups = [
            case
            for case in route_run.CASE_SETS["windows"]
            if case.log == history and case.text.isascii() == english_text
        ]
        assert any(
            case.action == "type_text" and case.expected_args == {"text": case.text}
            for case in followups
        )
        assert any(
            case.action == "press_key" and case.expected_args == {"key": "Control+s"}
            for case in followups
        )


def test_dictation_check_sends_every_case_to_the_router(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instant commands used to count as correct without ever reaching the model."""
    monkeypatch.delenv("EXECUTOR_BASE_URL", raising=False)
    monkeypatch.delenv("EXECUTOR_MODEL", raising=False)
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        call = {"function": {"name": "ignore"}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)

    assert asyncio.run(dictation_route_run.main()) == 1
    assert len(requests) == len(dictation_route_run.CASES)
    assert str(requests[0].url) == f"{route_run.DEFAULT_EXECUTOR_URL}/chat/completions"
    assert json.loads(requests[0].content)["model"] == route_run.DEFAULT_EXECUTOR_MODEL


def test_dictation_check_uses_windows_tools_at_the_configured_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Notepad check sent browser tools to a fixed server and rejected open_app."""
    monkeypatch.setenv("EXECUTOR_BASE_URL", "https://router.example/v1/")
    monkeypatch.setenv("EXECUTOR_MODEL", "dictation-router")
    monkeypatch.setenv("EXECUTOR_REASONING", "none")
    monkeypatch.setenv("VOCABULARY", "Test vocabulary")
    case = (dictation_route_run.TYPING, "切换到 Chrome", "open_app")
    monkeypatch.setattr(dictation_route_run, "CASES", [case])

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert str(request.url) == "https://router.example/v1/chat/completions"
        assert payload["model"] == "dictation-router"
        assert payload["reasoning_effort"] == "none"
        prompt = payload["messages"][0]["content"]
        assert "Windows computer" in prompt and "Test vocabulary" in prompt
        tools = {tool["function"]["name"] for tool in payload["tools"]}
        assert "open_app" in tools and "switch_tab" not in tools
        call = {"function": {"name": "open_app", "arguments": {"name": "chrome"}}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    assert asyncio.run(dictation_route_run.main()) == 0


@pytest.mark.parametrize(
    "name, wrong", [("ignore", 0), ("dictate", 1), ("press_key", 1)]
)
def test_dictation_check_accepts_only_the_listed_actions(
    monkeypatch: pytest.MonkeyPatch, name: str, wrong: int
) -> None:
    """Thanks after an English line may be ignored or looked at, never typed, and Notepad shows that line."""
    case = (
        dictation_route_run.ENGLISH_TYPING,
        "谢谢你今天的帮忙。",
        ("ignore", "look"),
    )
    monkeypatch.setattr(dictation_route_run, "CASES", [case])
    arguments = {"dictate": {"skip": ""}, "press_key": {"key": "Enter"}}.get(name, {})

    def respond(request: httpx.Request) -> httpx.Response:
        content = json.loads(request.content)["messages"][-1]["content"]
        assert dictation_route_run.ENGLISH_WINDOW in content
        call = {"function": {"name": name, "arguments": arguments}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    assert asyncio.run(dictation_route_run.main()) == wrong


@pytest.mark.parametrize(
    ("text", "function_name", "arguments", "exit_code"),
    [
        ("切换到 Chrome", "open_app", {"name": " Google CHROME "}, 0),
        ("切换到 Chrome", "open_app", {"name": "notepad"}, 1),
        ("切换到 Chrome", "open_app", {"name": "edge"}, 1),
        ("启动浏览器", "open_app", {"name": "edge"}, 0),
        ("启动浏览器", "open_app", {"name": "notepad"}, 1),
        ("写作业。", "dictate", {"skip": ""}, 0),
        ("写作业。", "dictate", {"skip": "写"}, 1),
        ("帮我挑西瓜的师傅很热心。", "dictate", {"skip": ""}, 0),
        ("帮我挑西瓜的师傅很热心。", "dictate", {"skip": "帮我"}, 1),
        (
            "帮我记一下，帮我挑西瓜的师傅很热心。",
            "dictate",
            {"skip": "帮我记一下，"},
            0,
        ),
        ("帮我记一下，帮我挑西瓜的师傅很热心。", "dictate", {"skip": ""}, 1),
    ],
)
def test_dictation_check_scores_the_app_and_typed_text(
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    function_name: str,
    arguments: dict[str, str],
    exit_code: int,
) -> None:
    """The check counted both opening the wrong app and dropping a word as correct."""
    case = next(case for case in dictation_route_run.CASES if case[1] == text)
    monkeypatch.setattr(dictation_route_run, "CASES", [case])

    def respond(request: httpx.Request) -> httpx.Response:
        call = {"function": {"name": function_name, "arguments": arguments}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    assert asyncio.run(dictation_route_run.main()) == exit_code


def test_the_dictation_report_is_utf8_when_stdout_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirected to a file on Windows, stdout uses the locale encoding; the Chinese cases must still print.

    The dictation check has its own main(), so the UTF-8 stdout of route_run.main() does not reach it.
    """
    monkeypatch.delenv("EXECUTOR_BASE_URL", raising=False)
    monkeypatch.delenv("EXECUTOR_MODEL", raising=False)
    case = (dictation_route_run.TYPING, "记得保存文件。", "type_text")
    monkeypatch.setattr(dictation_route_run, "CASES", [case])
    call = {"function": {"name": "dictate", "arguments": {"skip": ""}}}
    reply = {"choices": [{"message": {"tool_calls": [call]}}]}
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    )
    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: client)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(sys, "stdout", stdout)

    assert asyncio.run(dictation_route_run.main()) == 0

    stdout.flush()
    lines = stdout.buffer.getvalue().decode("utf-8").splitlines()
    assert lines[0].startswith(
        "ok   记得保存文件。 [after you: type_text 今天去买菜。] -> "
    )
    assert lines[-1] == "1/1"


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
        ("browser", "ArrowLeft", "Left", True),
        ("browser", "Shift+ArrowLeft", "Shift+Left", True),
        ("browser", "Shift+ArrowLeft", "Shift+Right", False),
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


@pytest.mark.parametrize(
    ("expected_key", "model_key", "should_pass"),
    [
        ("Ctrl+Shift+S", "Shift+Control+s", True),
        ("Control+s", "Ctrl+Ctrl+s", True),
        ("Shift+Win+S", "Meta+Shift+S", True),
        ("Control+s", "s+Control", False),
        ("Ctrl+K+C", "K+Ctrl+C", False),
        ("Ctrl+K+C", "Ctrl+K+K+C", False),
        ("Ctrl+Shift+K+C", "Shift+Control+K+C", True),
    ],
)
def test_windows_shortcut_scoring_normalizes_modifier_order_and_duplicates(
    expected_key: str, model_key: str, should_pass: bool
) -> None:
    """Windows modifier order and duplicate modifiers match the same shortcut."""
    case = route_run.RouteCase(
        (),
        "Active window: Untitled - Notepad",
        "Use the shortcut once.",
        "press_key",
        {"key": expected_key},
    )
    assert (
        route_run.matches_expected(
            {"action": "press_key", "key": model_key}, case, "windows"
        )
        is should_pass
    )


@pytest.mark.parametrize(
    ("malformed_reply", "expected_error"),
    [
        ({}, "Expected a routing choice"),
        ({"choices": []}, "Expected a routing choice"),
        ({"choices": [None]}, "Expected a routing choice"),
        ({"choices": ["bad"]}, "Expected a routing choice"),
        ({"choices": [{"message": None}]}, "Expected a routing message"),
        ({"choices": [{"message": "bad"}]}, "Expected a routing message"),
        ({"choices": [{"message": ["bad"]}]}, "Expected a routing message"),
    ],
)
def test_malformed_reply_fails_one_case_and_keeps_summary(
    malformed_reply: dict, expected_error: str
) -> None:
    """Malformed choice or message payloads fail that case without aborting the run."""
    assert route_run.is_fallback_look(malformed_reply) is False
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    valid_reply = {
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
    }
    replies = iter([malformed_reply, valid_reply])

    async def run() -> tuple[int, int, list[str]]:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json=next(replies))
        )
        async with httpx.AsyncClient(transport=transport) as client:
            passed, count, _, _, lines = await route_run.run_set(
                "browser", [case, case], http=client
            )
            return passed, count, lines

    passed, count, lines = asyncio.run(run())
    assert (passed, count) == (1, 2)
    assert "[FAIL]" in lines[1] and expected_error in lines[1]
    assert "[PASS]" in lines[2]
    assert "Summary [browser]: 1/2 passed" in lines[-1]
    assert "fallbacks 0" in lines[-1]


@pytest.mark.parametrize(
    ("body", "expected_error"),
    [
        pytest.param(b"<html>proxy login</html>", "JSONDecodeError", id="not-json"),
        pytest.param(b"null", "Expected a routing choice", id="null"),
        pytest.param(
            json.dumps(
                {"choices": [{"message": {"content": "<function=key></function>"}}]}
            ).encode(),
            "ValueError: Invalid function call for key",
            id="key-call-without-its-argument",
        ),
    ],
)
def test_a_reply_the_router_cannot_read_fails_one_case_and_keeps_the_summary(
    body: bytes, expected_error: str
) -> None:
    """A 200 reply the router cannot read is a failed case, not a traceback that loses the other results."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    valid_reply = json.dumps(
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "look"}}]}}]}
    ).encode()
    replies = iter([valid_reply, body, valid_reply])

    async def run() -> tuple[int, int, list[str]]:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200, content=next(replies), headers={"content-type": "text/plain"}
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            passed, count, _, _, lines = await route_run.run_set(
                "browser", [case, case, case], http=client
            )
            return passed, count, lines

    passed, count, lines = asyncio.run(run())
    assert (passed, count) == (2, 3)
    assert "[PASS]" in lines[1]
    assert "[FAIL]" in lines[2] and expected_error in lines[2]
    assert "[PASS]" in lines[3]
    assert "Summary [browser]: 2/3 passed" in lines[-1]


def test_the_report_is_utf8_when_stdout_is_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redirected to a file on Windows, stdout uses the locale encoding; the Chinese cases must still print."""
    case = route_run.RouteCase(
        (), "Active window: 无标题 - 记事本", "点一下右上角的关闭按钮", "look", {}
    )
    monkeypatch.setattr(route_run, "CASE_SETS", {"windows": [case]})
    reply = {"choices": [{"message": {"tool_calls": [{"function": {"name": "look"}}]}}]}
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
    )
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="ascii")
    monkeypatch.setattr(sys, "stdout", stdout)

    assert route_run.main(["windows"]) == 0

    stdout.flush()
    output = stdout.buffer.getvalue().decode("utf-8")
    assert "[PASS]" in output and "点一下右上角的关闭按钮" in output
    assert "Summary [windows]: 1/1 passed" in output


@pytest.mark.parametrize(
    ("url", "model", "expected_url", "expected_model"),
    [
        pytest.param(
            "http://router.example/v1/",
            "demo-router-model",
            "http://router.example/v1",
            "demo-router-model",
            id="trailing-slash",
        ),
        pytest.param(
            "",
            "",
            route_run.DEFAULT_EXECUTOR_URL,
            route_run.DEFAULT_EXECUTOR_MODEL,
            id="empty-means-default",
        ),
    ],
)
def test_a_trailing_slash_is_dropped_and_an_empty_variable_means_the_default(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    model: str,
    expected_url: str,
    expected_model: str,
) -> None:
    """A trailing slash went on as //chat/completions, which some servers reject; an empty variable is no endpoint."""
    monkeypatch.setenv("EXECUTOR_BASE_URL", url)
    monkeypatch.setenv("EXECUTOR_MODEL", model)
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    monkeypatch.setattr(route_run, "CASE_SETS", {"browser": [case]})
    seen: list[tuple[str, str]] = []

    async def fake_route(
        http: httpx.AsyncClient, base_url: str, model: str, *rest: object
    ) -> dict:
        seen.append((base_url, model))
        return {"action": "look"}

    ok, lines = asyncio.run(route_run.run_all(route_fn=fake_route))

    assert ok and seen == [(expected_url, expected_model)]
    assert lines[:2] == [f"Model: {expected_model}", f"Endpoint: {expected_url}"]


def test_an_error_before_any_reply_still_surfaces() -> None:
    """Only a reply the router cannot read is a failed case; a bad setting or a broken fake must not look like one."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )

    async def broken_route(*arguments: object) -> dict:
        raise ValueError("no reply was involved")

    with pytest.raises(ValueError, match="no reply was involved"):
        asyncio.run(route_run.run_set("browser", [case], route_fn=broken_route))


def test_length_finish_reason_without_message_counts_as_fallback_look() -> None:
    """A truncated choice with message None still reports a fallback look."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    reply = {"choices": [{"finish_reason": "length", "message": None}]}

    async def run() -> tuple[int, int, list[str]]:
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
        async with httpx.AsyncClient(transport=transport) as client:
            passed, count, _, _, lines = await route_run.run_set(
                "browser", [case], http=client
            )
            return passed, count, lines

    passed, count, lines = asyncio.run(run())
    assert (passed, count) == (0, 1)
    assert "[FAIL]" in lines[1] and "fallback look" in lines[1]
    assert "Summary [browser]: 0/1 passed" in lines[-1]
    assert "fallbacks 1" in lines[-1]


def test_run_all_reads_env_and_exits_nonzero_on_mismatch(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EXECUTOR_BASE_URL", "https://router.example/v1")
    monkeypatch.setenv("EXECUTOR_MODEL", "demo-router-model")
    monkeypatch.setenv("EXECUTOR_REASONING", "none")

    seen_requests: list[tuple[str, str, set[str]]] = []

    def expected_reply(case: route_run.RouteCase) -> dict:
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


@pytest.mark.parametrize("error", ["ReadTimeout", "HTTP 503"])
def test_request_error_preserves_completed_results(
    error: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed request used to hide every result from earlier in the run."""
    first = route_run.RouteCase((), "", "Click the inbox.", "look", {})
    second = route_run.RouteCase((), "", "Read the subject.", "look", {})
    third = route_run.RouteCase((), "", "Scroll to the bottom.", "look", {})
    monkeypatch.setitem(route_run.CASE_SETS, "browser", [first, second, third])
    request_count = 0

    def respond(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            call = {"function": {"name": "look", "arguments": "{}"}}
            return httpx.Response(
                200, json={"choices": [{"message": {"tool_calls": [call]}}]}
            )
        elif error == "ReadTimeout":
            raise httpx.ReadTimeout("", request=request)
        else:
            return httpx.Response(503)

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)

    assert route_run.main(["browser", "windows"]) == 1
    output = capsys.readouterr().out
    assert "[PASS]" in output and first.text in output
    assert "[ERROR]" in output and second.text in output and error in output
    assert "Stopped [browser] after 1/3 cases." in output
    assert "[FAIL]" not in output
    assert "Summary [browser]" not in output and "Total:" not in output
    assert request_count == 2


def test_request_error_keeps_previous_set_summary(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failure on the first request of a new set used to hide completed sets."""
    first = route_run.RouteCase((), "", "Click the inbox.", "look", {})
    second = route_run.RouteCase((), "", "Read the subject.", "look", {})
    monkeypatch.setitem(route_run.CASE_SETS, "macos", [first])
    monkeypatch.setitem(route_run.CASE_SETS, "browser", [second])

    call = {"function": {"name": "look", "arguments": "{}"}}
    reply = {"choices": [{"message": {"tool_calls": [call]}}]}
    responses = iter([httpx.Response(200, json=reply), httpx.Response(503)])
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: next(responses))
    )
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)

    assert route_run.main(["macos", "browser", "windows"]) == 1
    output = capsys.readouterr().out
    assert (
        output.index(first.text)
        < output.index("Summary [macos]: 1/1 passed")
        < output.index(f"[ERROR] {second.text}  ->  HTTP 503")
    )
    assert "Stopped [browser] after 0/1 cases." in output
    assert "Summary [browser]" not in output
    assert "=== windows" not in output
    assert "Total:" not in output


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
        (
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "<function=look></function><function=ignore></function>",
                            "tool_calls": [],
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


@pytest.mark.parametrize(
    "text,typed",
    [
        ("写上明天见，然后保存", None),
        ("输入你好，再按回车。", None),
        ("打字今天下雨，然后换行", None),
        ("帮我写下会议改到三点，保存一下", None),
        ("写上明天见并保存", None),
        ("输入密码提示，然后关掉窗口", None),
        ("写上我到了，再发送", None),
        ("写上我到了然后再发送", None),
        ("写上我到了，并提交", None),
        ("写下请大家修改后再提交", "请大家修改后再提交"),
        ("写下请大家看完再保存", "请大家看完再保存"),
        ("写下请大家检查并提交", "请大家检查并提交"),
        ("写上明天见", "明天见"),
        ("输入保存", "保存"),
        ("帮我打字请大家及时保存", "请大家及时保存"),
        ("写下我先备份，然后保存体力", "我先备份，然后保存体力"),
        ("打字先洗菜，然后切菜", "先洗菜，然后切菜"),
    ],
)
def test_dictation_that_ends_in_a_command_goes_to_the_agent(
    monkeypatch: pytest.MonkeyPatch, text: str, typed: str | None
) -> None:
    """ "写上明天见，然后保存" typed "明天见，然后保存" and saved nothing."""
    monkeypatch.setattr(router, "DESKTOP", True)
    expected = (
        {"action": "look"} if typed is None else {"action": "type_text", "text": typed}
    )
    assert router.instant(text) == expected


@pytest.mark.parametrize("desktop", [True, False])
@pytest.mark.parametrize(
    ("text", "to_agent"),
    [
        ("Type see you tomorrow and save it.", True),
        ("Please type buy milk and then save.", True),
        ("Write hello, then press the Enter key.", True),
        ("Write sounds good and hit send.", True),
        ("输入 hello 然后换行", True),
        ("写，明天见，然后保存", True),
        ("记一句明天放假，然后保存", True),
        ("在这个文档里写上 milk，然后按 Command+S 保存", True),
        ("在 TextEdit 的文档里写上 milk，然后按 Command+S 保存", True),
        ("写上明天见，再按 command 加 s 键", True),
        ("输入 hello，然后按 Ctrl+Shift+S", True),
        ("Type milk and press Command S.", True),
        ("Write milk in the document, then press Ctrl+S to save it", True),
        ("Type see you tomorrow.", False),
        ("Write we should send the invoice and close the deal.", False),
        ("Type I pressed Enter and nothing happened.", False),
        ("Please save your receipts and send them to finance.", False),
        ("Then press Enter to confirm your order.", False),
        ("记一句发送之前先检查", False),
        ("Type the shortcut to save is Command+S", False),
        ("Write remember to press Command+S before you leave", False),
        ("记一句保存文件是按 Command+S", False),
        ("在会上我们写上了明天的安排，然后保存了", False),
    ],
)
def test_text_followed_by_a_command_goes_to_the_agent(
    monkeypatch: pytest.MonkeyPatch, desktop: bool, text: str, to_agent: bool
) -> None:
    """The router model typed "see you tomorrow and save it" and saved nothing."""
    monkeypatch.setattr(router, "DESKTOP", desktop)
    assert router.instant(text) == ({"action": "look"} if to_agent else None)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("写上明天见，按 F5", None),
        ("输入 hello，按 Insert", None),
        ("输入 hello，然后按 Enter", None),
        ("输入 hello 然后按 Tab", None),
        ("打字 hello，接着再按一下 Escape", None),
        ("写上测试，并按 Delete", None),
        ("输入测试，按Enter发送", None),
        ("写上明天见，帮我按 F5。", None),
        ("输入 hello，请帮我按 F5", None),
        ("输入 hello，请再按 F5", None),
        ("输入 hello，帮我再按 F5", None),
        ("输入 hello，再 按 F5", None),
        ("写上 hello，按住 1.5 秒", None),
        ("输入 hello，按 F5.2", None),
        ("写上明天见？按 F5", None),
        ("写上明天见！按 Insert", None),
        ("输入 hello，按 F5；", None),
        ("输入 hello，按 F5，", None),
        ("输入 hello\n按 Insert", None),
        ("输入 hello， \n按 F5", None),
        ("输入 hello\n  \n按 F5", None),
        ("输入 hello. 按 F5", None),
        ("输入你好.按 F5", None),
        ("写上 3.14，按 F5", None),
        ("写上按照计划执行", {"action": "type_text", "text": "按照计划执行"}),
        ("输入按时完成任务", {"action": "type_text", "text": "按时完成任务"}),
        (
            "写上大家辛苦了，按时下班。",
            {"action": "type_text", "text": "大家辛苦了，按时下班。"},
        ),
        (
            "输入今天开会，按照计划执行。",
            {"action": "type_text", "text": "今天开会，按照计划执行。"},
        ),
        (
            "输入设置.按钮颜色",
            {"action": "type_text", "text": "设置.按钮颜色"},
        ),
        ("写上保存文件是按 F5", {"action": "type_text", "text": "保存文件是按 F5"}),
        (
            "输入点击 OK 按钮继续",
            {"action": "type_text", "text": "点击 OK 按钮继续"},
        ),
        (
            "写上今天 按时完成任务",
            {"action": "type_text", "text": "今天 按时完成任务"},
        ),
        (
            "写上先按 F5，然后休息",
            {"action": "type_text", "text": "先按 F5，然后休息"},
        ),
        (
            "输入 hello，按 F5\n明天见",
            {"action": "type_text", "text": "hello，按 F5\n明天见"},
        ),
        (
            "输入 hello，按 F5！明天见",
            {"action": "type_text", "text": "hello，按 F5！明天见"},
        ),
        (
            "输入 hello，按 F5. 明天见",
            {"action": "type_text", "text": "hello，按 F5. 明天见"},
        ),
        (
            "输入你好，按 F5.明天见",
            {"action": "type_text", "text": "你好，按 F5.明天见"},
        ),
        (
            "写上 v1.2 按 F5",
            {"action": "type_text", "text": "v1.2 按 F5"},
        ),
    ],
)
def test_dictation_with_trailing_press_clause_goes_to_the_model(
    monkeypatch: pytest.MonkeyPatch, text: str, expected: dict[str, str] | None
) -> None:
    """Trailing clauses starting with 按 bypass the desktop dictation shortcut so the model decides."""
    monkeypatch.setattr(router, "DESKTOP", True)
    assert router.instant(text) == expected


@pytest.mark.parametrize(
    ("invalid_index", "use_xml"),
    [
        pytest.param("invalid", False, id="malformed"),
        pytest.param(2.9, False, id="fraction"),
        pytest.param("2.9", False, id="fraction-string"),
        pytest.param("2.9", True, id="xml-fraction"),
        pytest.param("1e400", True, id="xml-overflow"),
    ],
)
def test_invalid_tool_arguments_fail_one_case_and_keep_the_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid_index: str | float,
    use_xml: bool,
) -> None:
    """A bad index such as 2.9 must fail the tab 2 case and let the next case run."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail  [2] Calendar",
        "Switch to Calendar.",
        "switch_tab",
        {"index": 2},
    )
    monkeypatch.setattr(route_run, "CASE_SETS", {"browser": [case, case]})
    indices = iter([invalid_index, 2])

    def respond(request: httpx.Request) -> httpx.Response:
        index = next(indices)
        if use_xml:
            message = {
                "content": f"<function=switch_tab><parameter=index>{index}</parameter></function>"
            }
        else:
            call = {"function": {"name": "switch_tab", "arguments": {"index": index}}}
            message = {"tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)

    assert route_run.main(["browser"]) == 1
    output = capsys.readouterr().out
    assert output.index("[FAIL]") < output.index("[PASS]")
    assert "Invalid integer for switch_tab.index" in output
    assert "Summary [browser]: 1/2 passed" in output
    assert "p50" in output
    assert "Total: 1/2 passed" in output


@pytest.mark.parametrize(
    ("xml_content", "expected_error"),
    [
        pytest.param(
            "<function=switch_tab><parameter=index>2</parameter><parameter=action>look</parameter></function>",
            "Unexpected or missing arguments for switch_tab",
            id="injected-action",
        ),
        pytest.param(
            "<function=switch_tab></function>",
            "Unexpected or missing arguments for switch_tab",
            id="missing-argument",
        ),
        pytest.param(
            "<function=open_app><parameter=name>Safari</parameter></function>",
            "Invalid function call for open_app",
            id="wrong-platform-tool",
        ),
    ],
)
def test_invalid_xml_route_fails_one_case_and_keeps_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    xml_content: str,
    expected_error: str,
) -> None:
    """Malformed XML routes must fail their case rather than passing look or crashing."""
    case = route_run.RouteCase(
        (),
        "Tabs: [1] Mail (active)  [2] Docs",
        "Click the compose button and start a draft to Bob.",
        "look",
        {},
    )
    monkeypatch.setattr(route_run, "CASE_SETS", {"browser": [case, case]})
    replies = iter(
        [
            {"choices": [{"message": {"content": xml_content, "tool_calls": []}}]},
            {
                "choices": [
                    {
                        "message": {
                            "content": "<function=look></function>",
                            "tool_calls": [],
                        }
                    }
                ]
            },
        ]
    )
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json=next(replies))
        )
    )
    monkeypatch.setattr(route_run.httpx, "AsyncClient", lambda timeout: client)

    assert route_run.main(["browser"]) == 1
    output = capsys.readouterr().out
    assert output.index("[FAIL]") < output.index("[PASS]")
    assert expected_error in output
    assert "Summary [browser]: 1/2 passed" in output
    assert "Total: 1/2 passed" in output


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ({"finish_reason": "length", "message": None}, "length"),
        ({"message": {"content": ""}}, "missing_tool_call"),
        (
            {"message": {"tool_calls": [{"function": {"name": "look"}}] * 2}},
            "multiple_tool_calls",
        ),
        (
            {"message": {"tool_calls": [{"function": {"name": "ignore"}}]}},
            "missing_tool_call",
        ),
        (
            {
                "message": {
                    "content": "<function=look></function><function=ignore></function>",
                    "tool_calls": [],
                }
            },
            "multiple_tool_calls",
        ),
        ({"message": {"tool_calls": [{"function": {"name": "look"}}]}}, None),
    ],
)
def test_fallback_reason_preserves_boolean_classification(choice, expected) -> None:
    reply = {"choices": [choice]}
    assert route_run.fallback_reason(reply) == expected
    assert route_run.is_fallback_look(reply) is (expected is not None)


def test_fallback_reasons_appear_in_rows_and_summary() -> None:
    case = route_run.RouteCase(
        (), "Tabs: [1] Mail (active)", "Scroll down to the table.", "look", {}
    )
    replies = iter(
        [
            {"choices": [{"finish_reason": "length", "message": {"content": ""}}]},
            {"choices": [{"message": {"content": ""}}]},
        ]
    )

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=next(replies))
            )
        ) as client:
            return await route_run.run_set("browser", [case, case], http=client)

    passed, count, _, _, lines = asyncio.run(run())
    assert (passed, count) == (0, 2)
    assert "fallback look: length" in lines[1]
    assert "fallback look: missing_tool_call" in lines[2]
    assert "fallbacks 2" in lines[-1]
    assert "'length': 1" in lines[-1]
    assert "'missing_tool_call': 1" in lines[-1]


def test_explicit_click_count_is_not_a_fallback(monkeypatch) -> None:
    monkeypatch.setattr(router, "EXPLICIT_CLICK_COUNT", True)
    case = route_run.RouteCase(
        (), "Tabs: [1] Mail (active)", "Click the button three times.", "look", {}
    )
    reply = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "repeat_click",
                                "arguments": '{"total":"3"}',
                            },
                        }
                    ]
                }
            }
        ]
    }

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=reply)
            )
        ) as client:
            return await route_run.run_set("browser", [case], http=client)

    passed, count, _, _, lines = asyncio.run(run())
    assert (passed, count) == (1, 1)
    assert "fallbacks 0" in lines[-1]


def test_invalid_xml_argument_in_fallback_reason() -> None:
    content = "<function=switch_tab><parameter=index>invalid</parameter></function>"
    browser_parameters = router.tool_parameters(router.router_tools(False, False))
    with pytest.raises(ValueError, match="Invalid integer"):
        router.parse_tool_call(content, browser_parameters)
    assert route_run.fallback_reason(
        {"choices": [{"message": {"content": content}}]}
    ) == ("missing_tool_call")


def test_browser_router_prompt_guards_against_switch_tab_dropping_actions() -> None:
    """Browser prompt must restrict switch_tab to pure tab switches, like open_app on desktop."""
    browser_prompt = router.router_prompt(desktop=False, macos=False)
    desktop_prompt = router.router_prompt(desktop=True, macos=False)
    assert "switch_tab:" in browser_prompt
    assert "open_app:" not in browser_prompt
    assert "open_app:" in desktop_prompt
    assert "switch_tab:" not in desktop_prompt


@pytest.mark.parametrize(
    ("rest", "expected"),
    [
        ({"rest": "compute 12 times 7"}, {"action": "look"}),
        ({"rest": "算一下十二乘以七"}, {"action": "look"}),
        *(
            (rest, {"action": "open_app", "name": "Calculator"})
            for rest in ({"rest": ""}, {"rest": " . "}, {})
        ),
    ],
)
@pytest.mark.parametrize("as_text", [False, True])
def test_opening_an_app_does_not_drop_the_rest_of_the_request(
    monkeypatch: pytest.MonkeyPatch,
    rest: dict[str, str],
    expected: dict[str, str],
    as_text: bool,
) -> None:
    """A small router model answers "open Calculator and compute 12 times 7" with open_app, and nothing was computed."""
    arguments = {"name": "Calculator", **rest}
    if as_text:
        body = "".join(
            f"<parameter={name}>{value}</parameter>"
            for name, value in arguments.items()
        )
        message = {"content": f"<function=open_app>{body}</function>"}
    else:
        function = {"name": "open_app", "arguments": json.dumps(arguments)}
        message = {"tool_calls": [{"type": "function", "function": function}]}
    monkeypatch.setattr(router, "DESKTOP", True)

    async def run() -> dict[str, str]:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(
                200, json={"choices": [{"message": message}]}
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            return await router.route_request(
                client,
                "https://router.example/v1",
                "demo-router-model",
                "launch the calculator for me",
                [],
                "Active window: Test",
                "",
            )

    assert asyncio.run(run()) == expected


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
