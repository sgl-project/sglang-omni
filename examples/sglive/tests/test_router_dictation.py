"""The router types the dictated words without the instruction words in front, in English as in Chinese."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway import router
from gateway.executor.executor import IGNORED, Executor
from gateway.executor.tabs import Tabs
from gateway.session.gateway import Gateway
from gateway.tool_calls import tool_parameters
from patching import patch_all


@pytest.mark.parametrize(
    ("text", "typed"),
    [
        ("输入框在哪里？", None),
        ("输入框里填张三", None),
        ("输入框填张三", None),
        ("输入法切换到英文", None),
        ("输入法切回中文", None),
        ("输入法改为英文", None),
        ("输入法怎么切换？", None),
        ("输入法是软件吗？", None),
        ("输入框有多少个？", None),
        ("输入法的设置在哪？", None),
        ("输入法语单词 bonjour", "法语单词 bonjour"),
        ("输入框架设计", "框架设计"),
        ("输入，框在哪里？", "框在哪里？"),
        ("写下输入法切换到英文", "输入法切换到英文"),
    ],
)
def test_desktop_leaves_input_field_and_input_method_requests_to_the_router(
    monkeypatch: pytest.MonkeyPatch, text: str, typed: str | None
) -> None:
    """The desktop typed 框在哪里？ when the user asked where the input field was."""
    monkeypatch.setattr(router, "DESKTOP", True)
    assert router.instant(text) == (
        {"action": "type_text", "text": typed} if typed is not None else None
    )


def dictation(text: str, skip: str) -> dict:
    """The route for text when the model calls dictate with this skip."""

    def reply(request: httpx.Request) -> httpx.Response:
        call = {
            "id": "call",
            "type": "function",
            "function": {"name": "dictate", "arguments": json.dumps({"skip": skip})},
        }
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
        )

    async def go() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            return await router.route_request(
                http, "http://model/v1", "model", text, [], "Active window: Notes", ""
            )

    return asyncio.run(go())


@pytest.mark.parametrize(
    ("text", "skip", "typed"),
    [
        ("type hello world", "type", "hello world"),
        ("Type你好", "type", "你好"),
        ("Type: meeting at three.", "Type:", "meeting at three."),
        ("Please write down buy milk", "Please write down", "buy milk"),
        (
            "Dictate the following: see you soon",
            "dictate the following",
            "see you soon",
        ),
        ("麻烦记一下明天交报告", "麻烦记一下", "明天交报告"),
        ("请记录，下午三点出发", "请记录", "下午三点出发"),
        ("记录，下午三点出发", "记录", "下午三点出发"),
        ("Can you write down eggs and flour.", "Can you write down", "eggs and flour."),
        ("帮忙记一下，下午开会", "帮忙记一下", "下午开会"),
        ("Please type in eggs and flour.", "Please type in", "eggs and flour."),
        ("Please type information here.", "Please type in", "information here."),
        ("Write download instructions.", "write down", "download instructions."),
        ("帮我记个事，明天交房租", "帮我记个事", "明天交房租"),
    ],
)
def test_leaves_out_the_instruction_words(text, skip, typed):
    assert dictation(text, skip) == {"action": "type_text", "text": typed}


@pytest.mark.parametrize(
    ("text", "skip"),
    [
        ("Type information here.", "Type it"),
        ("DMV oil change tomorrow", "DMV"),
        ("Bob said hi", "Bob said"),
        ("D.M.V换机油。", "D.M.V"),
        ("记得保存小票。", "记得"),
        ("记得保存小票。", "记"),
        ("记录显示昨天有雨", "记录显示"),
        ("记录显示昨天有雨", "记录"),
        ("记录表明设备正常。", "记录"),
        ("输入框里的字太小了。", "输入"),
        ("输入法切换到了英文。", "输入法"),
        ("帮我输入法换成中文", "帮我输入"),
        ("TypeScript is useful.", "type"),
        ("Type hello", "Ty"),
    ],
)
def test_keeps_words_that_are_not_an_instruction(text, skip):
    assert dictation(text, skip) == {"action": "type_text", "text": text}


TYPED = [
    'User: "Open Notepad."',
    "  you: open_app notepad",
    'User: "Milk and eggs."',
    "  you: type_text Milk and eggs.",
]
LONG = "Buy milk. " * 30


def test_stop_is_offered_only_while_a_task_runs() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        names = tool_parameters(body["tools"])
        assert ("\nstop:" in body["messages"][0]["content"]) == ("stop" in names)
        call = {"function": {"name": "stop", "arguments": "{}"}}
        return httpx.Response(
            200, json={"choices": [{"message": {"tool_calls": [call]}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", "剩下的我自己来", [], "", ""
            route = await router.route_request(*request, allow_stop=True)
            assert route == {"action": "stop"}
            with pytest.raises(ValueError, match="Invalid function call for stop"):
                await router.route_request(*request)

    asyncio.run(run())


@pytest.mark.parametrize(
    ("content", "verdict"),
    [
        ("change", "change"),
        ("Stop.", "stop"),
        ("other: this is not a change", "other"),
        ('{"tool": "ignore"}', "ignore"),
        ("<think>a change?</think>progress", "progress"),
        ("", "ignore"),
        ("I cannot tell.", "ignore"),
        ("It is not a change, so ignore.", "ignore"),
        ("The words are a change.", "change"),
        ("resume", "ignore"),
    ],
)
def test_words_during_a_task_are_judged_against_it(content: str, verdict: str) -> None:
    """The router saw the last events only, and read ignore written as text as a new request, which ended the task."""
    sent: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            heard = await router.judge_for_task(
                http,
                "http://model/v1",
                "model",
                "改成周六的",
                ["查周五的机票", "只要直飞的"],
                [f"click {row}" for row in range(30)],
                "Front window: Safari",
                "",
            )
            assert heard == verdict

    asyncio.run(run())
    (body,) = sent
    asked = body["messages"][1]["content"]
    assert "tools" not in body
    assert "resume" not in body["messages"][0]["content"]
    assert (
        asked.index("查周五的机票")
        < asked.index("只要直飞的")
        < asked.index("改成周六的")
    )
    assert "Steps so far: 30" in asked and "click 25" not in asked


@pytest.mark.parametrize(
    ("words", "content", "finish_reason", "verdict"),
    [
        ("continue", "resume", "stop", "resume"),
        ("yeah", "<think>yes</think>Resume.", "stop", "resume"),
        ("继续吧", '{"tool": "resume"}', "stop", "resume"),
        ("never mind", "stop", "stop", "stop"),
        ("actually, for two", "change", "stop", "change"),
        ("thanks", "ignore", "stop", "ignore"),
        ("maybe", "resume or stop", "stop", "ignore"),
        ("wait", "Do not resume.", "stop", "ignore"),
        ("go on", "resume", "length", "ignore"),
    ],
)
def test_only_a_clear_answer_can_resume_a_paused_task(
    words: str, content: str, finish_reason: str, verdict: str
) -> None:
    """The judge needs the open question to recognize a short answer as permission to resume."""

    def reply(request: httpx.Request) -> httpx.Response:
        messages = json.loads(request.content)["messages"]
        assert "resume" in messages[0]["content"]
        assert "paused" in messages[0]["content"]
        assert words in messages[1]["content"]
        choice = {"finish_reason": finish_reason, "message": {"content": content}}
        return httpx.Response(200, json={"choices": [choice]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            heard = await router.judge_for_task(
                http,
                "http://model/v1",
                "model",
                words,
                ["Book a flight to Osaka"],
                [],
                "",
                "",
                resume_question=True,
            )
            assert heard == verdict

    asyncio.run(run())


@pytest.mark.parametrize(
    ("content", "action"),
    [
        ("ignore", "ignore"),
        (' {"tool": "ignore"}\n', "ignore"),
        ("Do not ignore the form.", "look"),
        ("", "look"),
    ],
)
def test_an_ignore_written_as_text_starts_no_task(content: str, action: str) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            route = await router.route_request(
                http, "http://model/v1", "model", "他说明天来", [], "", ""
            )
            assert route == {"action": action}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("log", "dictating"),
    [
        (TYPED, True),
        (['User: "写上明天见"', "  you: type_text 明天见"], True),
        # The log keeps 200 characters of an action.
        ([f'User: "{LONG}"', f"  you: {f'type_text {LONG}'[:200]}"], True),
        (TYPED + ['User: "换行"', "  you: press_key Enter Text editor"] * 2, True),
        (TYPED + ['User: "换行"', "  you: press_key Enter + Add item"], True),
        (TYPED + ['User: "帮我换一行"', "  you: press_key Enter"], True),
        (TYPED + ['User: "Go to the next line."', "  you: press_key Enter"], True),
        (TYPED + ['User: "Please start a new line."', "  you: press_key Enter"], True),
        (TYPED + ['User: "New  line."', "  you: press_key Enter"], True),
        ([], False),
        (TYPED[:2], False),
        (['User: "new line"', "  you: press_key Enter"], False),
        # These Enters may have sent the words.
        (TYPED + ['User: "Send it."', "  you: press_key Enter"], False),
        (TYPED + ['User: "回车"', "  you: press_key Enter"], False),
        (TYPED + ['User: "换行"', "  you: press_key Enter+Tab"], False),
        (
            TYPED + ['User: "new line"', "  you: FAILED: no window: press_key Enter"],
            False,
        ),
        (TYPED + ['User: "Undo"', "  you: press_key Control+z"], False),
        (TYPED + ['User: "删掉这一行"', "  you: press_key Backspace"], False),
        (TYPED + ['User: "Open Paint."', "  you: open_app mspaint"], False),
        # A task typed the words, or the user has just left the dictation mode.
        (['User: "Fill in Kyoto."', "  you: type Kyoto"], False),
        (['User dictated: "Milk."', "  you: type_text Milk."], False),
    ],
)
def test_a_dictation_is_running_while_the_users_own_words_were_typed_last(
    log, dictating
):
    assert router.is_dictating(log) is dictating


@pytest.mark.parametrize("platform", ["windows", "macos", "browser"])
def test_a_dictation_has_its_own_rules_until_a_stop_or_a_change_of_window(
    monkeypatch, platform
):
    """A successful Return used to put the next utterance back on the general prompt."""
    desktop, macos = platform != "browser", platform == "macos"

    class Page:
        window, inputs = 1, 0

        def __init__(self) -> None:
            self.keyboard = SimpleNamespace(type=AsyncMock(), press=AsyncMock())
            self.action_hits = AsyncMock(return_value=())
            self.wait_for_load_state = AsyncMock()
            self.evaluate = AsyncMock(return_value=["Text editor", False, False])
            self.buttons_within, self.frames = Mock(return_value=[]), []
            self.security_switch = Mock(return_value=None)
            self.stop_capture = AsyncMock()
            self.dispatch_timing = {}

        @property
        def url(self) -> str:
            return f"http://localhost/{self.window}"

        def foreground(self) -> int | SimpleNamespace:
            if macos:
                target = SimpleNamespace(pid=7, window=self.window)
                target.generation = self.inputs
                return target
            else:
                return self.window

        def focus(self, target: SimpleNamespace) -> str:
            return "Text editor"

        async def act(self, target: SimpleNamespace, action: dict, **_) -> None:
            self.inputs += 1

        async def title(self) -> str:
            return "Notepad"

        async def focused_label(self) -> str:
            return "Text editor"

    prompts, gateway = {}, None

    async def reply(request: httpx.Request) -> httpx.Response:
        system, user = json.loads(request.content)["messages"]
        words = user["content"].rsplit('"', 2)[1]
        prompts[words] = system["content"]
        if words == "Six limes.":
            # The user mutes while the router still answers.
            await gateway.receive_mic_state({"active": False})
        else:
            pass
        if words == "帮我换一行":
            function = {"name": "press_key", "arguments": '{"key": " Return "}'}
        elif words in ("Thanks for your help.", "谢谢"):
            function = {"name": "ignore", "arguments": "{}"}
        elif words in ("Coffee for you?", "Tea for you?"):
            function = {"name": "look", "arguments": "{}"}
        else:
            function = {"name": "dictate", "arguments": '{"skip": ""}'}
        call = {"id": "call", "type": "function", "function": function}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(
            200, json={"choices": [{"message": message, "finish_reason": "tool_calls"}]}
        )

    for name, value in (("DESKTOP", desktop), ("MACOS", macos)):
        monkeypatch.setattr(router, name, value)
        patch_all(monkeypatch, "executor", name, value)
        patch_all(monkeypatch, "session", name, value)
    # The model that sees the screen finds that the words were not for it.
    monkeypatch.setattr(Executor, "run", AsyncMock(return_value=IGNORED))

    async def go() -> None:
        nonlocal gateway
        gateway, page = Gateway(), Page()
        gateway.tabs = Tabs([page])
        await gateway.http.aclose()

        async def say(*sentences: str) -> None:
            for words in sentences:
                gateway.start_text(words, 0)
                await asyncio.wait_for(gateway.pending, timeout=5)

        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            gateway.http = http
            await say("Milk and eggs.", "new line", "Who called?", "Two lemons.")
            await say("帮我换一行")
            assert gateway.memory.recent_lines()[-1].startswith(
                "  you: press_key Enter"
            )
            await say("Thanks for your help.")
            page.window = 2
            await say("谢谢")
            await say("new line", "What does it cost?", "Three pears.")
            await gateway.stop("button")
            await say("Where is it?", "Four figs.")
            await gateway.receive_mic_state({"active": False})
            await say("When was that?")
            gateway.on_input(is_escape=False)
            await say("Which one?", "Five plums.")
            await say("Start dictation.", "Stop dictation.", "Who is it?")
            await say("Six limes.", "Is it late?")
            await say("Coffee for you?", "Who asked?")
            page.window = 3
            await say("Tea for you?", "Whose is it?")
            # Another web page can have the same address.
            other = Page()
            other.window = 3
            gateway.tabs = Tabs([other])
            await say("How so?")

    asyncio.run(go())
    assert {
        words: "The user is dictating" in prompt for words, prompt in prompts.items()
    } == {
        "Milk and eggs.": False,
        "Who called?": True,
        "Two lemons.": True,
        "帮我换一行": True,
        "Thanks for your help.": True,
        "谢谢": False,
        "What does it cost?": False,
        "Three pears.": True,
        "Where is it?": False,
        "Four figs.": True,
        "When was that?": False,
        "Which one?": False,
        "Five plums.": True,
        "Who is it?": False,
        "Six limes.": True,
        "Is it late?": False,
        "Coffee for you?": True,
        "Who asked?": True,
        "Tea for you?": False,
        "Whose is it?": False,
        "How so?": desktop,
    }
    dictating, other = prompts["Who called?"], prompts["What does it cost?"]
    assert router.MESSAGE_THANKS_RULE in prompts["Thanks for your help."]
    assert router.MESSAGE_THANKS_RULE not in dictating
    assert router.MESSAGE_THANKS_RULE not in prompts["谢谢"]
    assert "a remark, thanks" in other and "a remark, thanks" not in dictating
    assert "could answer" in other and "could answer" not in dictating
    assert router.SKIP_RULE in dictating
    assert ("open_app:" in dictating, "switch_tab:" in dictating) == (
        desktop,
        not desktop,
    )


def test_a_window_that_is_not_known_does_not_continue_a_dictation() -> None:
    """A client that types the words itself does not tell which window is in front."""
    gateway = Gateway()
    asyncio.run(gateway.http.aclose())
    assert gateway.request_target is None
    assert not gateway.is_typed_window()


DICTATED = ['User: "第一条"', "  you: type_text 第一条"]


@pytest.mark.parametrize(
    ("log", "arguments", "expected"),
    [
        ([], {"look_back": "no"}, {"action": "look", "alone": True}),
        ([], {"look_back": False}, {"action": "look", "alone": True}),
        (
            [],
            {"look_back": "no", "key": "look"},
            {"action": "look", "alone": True},
        ),
        ([], {"look_back": "yes"}, {"action": "look"}),
        ([], {"look_back": True}, {"action": "look"}),
        ([], {"key": "look"}, {"action": "look"}),
        ([], {}, {"action": "look"}),
        (DICTATED, {"look_back": "no"}, {"action": "look"}),
    ],
    ids=[
        "no",
        "false",
        "no and more",
        "yes",
        "true",
        "another argument",
        "no answer",
        "dictating",
    ],
)
@pytest.mark.parametrize("is_xml", [False, True], ids=["tool call", "written"])
def test_the_router_tells_whether_the_words_need_earlier_requests(
    log: list[str], arguments: dict, expected: dict, is_xml: bool
) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # The prompt of a running dictation stays without it, and there the session always goes along.
        assert ("look_back" in tool_parameters(body["tools"])["look"]) == (not log)
        assert ("\nlook_back of look:" in body["messages"][0]["content"]) == (not log)
        if is_xml:
            written = "".join(
                f"<parameter={key}>{value}</parameter>"
                for key, value in arguments.items()
            )
            message = {"content": f"<function=look>{written}</function>"}
        else:
            call = {"function": {"name": "look", "arguments": json.dumps(arguments)}}
            message = {"tool_calls": [call]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            return await router.route_request(
                http, "http://model/v1", "model", "再来一杯", log, "", ""
            )

    assert asyncio.run(run()) == expected


@pytest.mark.parametrize(
    ("fragments", "expected", "cancels"),
    [
        (
            [
                {"tool_calls": [{"index": 0, "function": {"name": "dic"}}]},
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "function": {"name": "tate", "arguments": '{"skip":'},
                        }
                    ]
                },
                {
                    "tool_calls": [
                        {"index": 0, "function": {"arguments": '"请帮我输入"}'}}
                    ]
                },
            ],
            {"action": "type_text", "text": "lab1"},
            1,
        ),
        (
            [
                {
                    "tool_calls": [
                        {"index": 0, "function": {"name": "look", "arguments": "{}"}}
                    ]
                }
            ],
            {"action": "look"},
            0,
        ),
        (
            [{"content": "<function=ig"}, {"content": "nore></function>"}],
            {"action": "ignore"},
            0,
        ),
    ],
)
def test_router_stream_preserves_arguments_and_ignores_alternative_choices(
    fragments, expected, cancels
) -> None:
    cancel = Mock()
    alternative = {
        "index": 1,
        "delta": {"tool_calls": [{"index": 0, "function": {"name": "ignore"}}]},
    }

    def reply(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["stream"] is True
        chunks = [
            {"choices": [alternative, {"index": 0, "delta": fragment}]}
            for fragment in fragments
        ]
        chunks.extend(
            [{"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": []}]
        )
        return httpx.Response(
            200,
            text="".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            + "data: [DONE]\n\n",
        )

    async def run() -> dict:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            return await router.route_request(
                client,
                "http://router",
                "model",
                "请帮我输入 lab1",
                [],
                "",
                "",
                cancel_speculation=cancel,
            )

    assert asyncio.run(run()) == expected
    assert cancel.call_count == cancels


def test_truncated_router_stream_cannot_dispatch_a_complete_looking_key() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        call = {
            "index": 0,
            "function": {"name": "press_key", "arguments": '{"key":"Enter"}'},
        }
        chunk = {"choices": [{"delta": {"tool_calls": [call]}}]}
        return httpx.Response(
            200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            with pytest.raises(ValueError, match="Incomplete router stream"):
                await router.route_request(
                    client,
                    "http://router",
                    "model",
                    "please press enter now",
                    [],
                    "",
                    "",
                    cancel_speculation=Mock(),
                )

    asyncio.run(run())
