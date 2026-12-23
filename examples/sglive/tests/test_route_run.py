"""Unit tests for the router check script (tests/route_run.py)."""

from __future__ import annotations

import asyncio
import json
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


def test_switch_tab_is_offered_only_for_a_plain_switch() -> None:
    """The router took "Play 2048 for a while" as a tab switch, and nobody played."""
    switch_tab = next(
        entry["function"]
        for entry in router.router_tools(desktop=False, macos=False)
        if entry["function"]["name"] == "switch_tab"
    )
    assert "the whole request" in switch_tab["description"]
    assert "look when" in switch_tab["description"]
    assert router.SWITCH_TAB_RULE in router.router_prompt(desktop=False)
    assert router.SWITCH_TAB_RULE not in router.router_prompt(desktop=True)


@pytest.mark.parametrize(
    "text,typed",
    [
        ("写上明天见，然后保存", None),
        ("输入你好，再按回车。", None),
        ("打字今天下雨，然后换行", None),
        ("帮我写下会议改到三点，保存一下", None),
        ("写上明天见并保存", None),
        ("输入密码提示，然后关掉窗口", None),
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
        ("Type see you tomorrow.", False),
        ("Write we should send the invoice and close the deal.", False),
        ("Type I pressed Enter and nothing happened.", False),
        ("Please save your receipts and send them to finance.", False),
        ("Then press Enter to confirm your order.", False),
        ("记一句发送之前先检查", False),
    ],
)
def test_text_followed_by_a_command_goes_to_the_agent(
    monkeypatch: pytest.MonkeyPatch, desktop: bool, text: str, to_agent: bool
) -> None:
    """The router model typed "see you tomorrow and save it" and saved nothing."""
    monkeypatch.setattr(router, "DESKTOP", desktop)
    assert router.instant(text) == ({"action": "look"} if to_agent else None)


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
