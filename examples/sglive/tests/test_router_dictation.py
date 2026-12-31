"""The router types the dictated words without the instruction words in front, in English as in Chinese."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from gateway import config, router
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
        # A recognizer that writes Traditional characters, and a model that copies the words in either script.
        ("輸入明天見", "輸入", "明天見"),
        ("幫我寫下明天交報告", "幫我寫下", "明天交報告"),
        ("請記一下，下午三點出發", "請記一下", "下午三點出發"),
        ("麻煩記一下明天交報告", "麻烦记一下", "明天交報告"),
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
        ("記得保存小票。", "記得"),
        ("輸入法切換到了英文。", "輸入法"),
        ("輸入框裡的字太小了。", "輸入"),
        ("記錄顯示昨天有雨", "記錄"),
        ("給我輸入法換成中文", "給我輸入"),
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
        ("The words are a change.", "change"),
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
    ("replies", "verdict"),
    [
        ([("stop", "length"), ("stop", "stop")], "stop"),
        ([("", "stop"), ("ignore", "stop")], "ignore"),
        ([("It is not a change, so ignore.", "stop"), ("change", "stop")], "change"),
        ([("stop", "length"), ("stop", "length")], None),
        ([("I cannot tell.", "stop"), ("resume", "stop")], None),
        # A verdict named while reasoning is no answer, with either pair of tags, closed or not.
        ([("<think>Talk, so ignore.</think>", "stop")] * 2, None),
        (
            [("<|open|>think<|sep|>Talk, so ignore.<|close|>think<|sep|>", "stop")] * 2,
            None,
        ),
        ([("Talk, so ignore.<|close|>think<|sep|>", "stop")] * 2, None),
        ([("<think>Talk, so ignore.", "stop")] * 2, None),
        ([("<|open|>think<|sep|>Talk, so ignore.", "stop")] * 2, None),
        (
            [
                (
                    "<|open|>think<|sep|>Not talk, not ignore.<|close|>think<|sep|>stop",
                    "stop",
                )
            ],
            "stop",
        ),
        ([("Not talk, not ignore.</think>stop", "stop")], "stop"),
    ],
)
def test_a_reply_without_a_verdict_is_asked_for_again_and_is_no_ignore(
    replies: list[tuple[str, str]], verdict: str | None
) -> None:
    """A reply that was cut off counted as ignore, and a send went on although the words were a stop."""
    left = list(replies)

    def reply(request: httpx.Request) -> httpx.Response:
        content, finish_reason = left.pop(0)
        choice = {"finish_reason": finish_reason, "message": {"content": content}}
        return httpx.Response(200, json={"choices": [choice]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", "Stop.", ["Send it"], [], "", ""
            if verdict is None:
                with pytest.raises(ValueError, match="no verdict"):
                    await router.judge_for_task(*request)
            else:
                assert await router.judge_for_task(*request) == verdict

    asyncio.run(run())
    assert not left


@pytest.mark.parametrize(
    ("words", "last", "whole", "alone", "verdict"),
    [
        (
            "不用等我。先停一下，别点了。",
            "先停一下，别点了。",
            "ignore",
            "stop",
            "stop",
        ),
        ("他说：“下周吧。先停一下。”", "先停一下。”", "ignore", "stop", "stop"),
        ("Dinner is ready. Only the first five", "Only", "change", "stop", "change"),
        ("Dinner is ready. Come here.", "Come here.", "ignore", "change", "unsure"),
        ("Dinner is ready. How far?", "How far?", "progress", "ignore", "progress"),
        ("等一下，先停。", None, "ignore", "stop", "ignore"),
        ("Pick version 3.5 please", None, "ignore", "stop", "ignore"),
    ],
)
def test_a_stop_after_side_talk_is_also_judged_by_itself(
    words: str, last: str | None, whole: str, alone: str, verdict: str
) -> None:
    """Side talk that ended with a stop was taken for side talk as a whole, and the task went on."""
    asked: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["messages"][1]["content"])
        is_alone = "Said just before" in asked[-1]
        content = alone if is_alone else whole
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", words, ["Check all"], [], "", ""
            assert await router.judge_for_task(*request) == verdict

    asyncio.run(run())
    second = [text for text in asked if "Said just before" in text]
    if last is None:
        assert not second and len(asked) == 1
    else:
        # All of it, its last sentence after the rest, and its last sentence by itself.
        assert len(asked) == 3 and len(second) == 1
        assert f'Heard now: "{last}' in second[0]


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
    ("model", "chosen", "extra_body", "effort"),
    [
        ("kimi-k3.1", None, None, "low"),
        ("kimi-k3.1", None, {}, "low"),
        ("kimi-k3.1", None, {"thinking": {"type": "disabled"}}, "low"),
        ("kimi-k3.1", "high", None, "high"),
        ("kimi-k3.1", None, {"reasoning_effort": "max"}, "max"),
        ("kimi-k3.1", None, {"thinking": {"type": "enabled"}}, None),
        ("Qwen/Qwen3.8-27B", None, None, None),
    ],
)
def test_the_judge_thinks_least_where_thinking_cannot_be_turned_off(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    chosen: str | None,
    extra_body: dict | None,
    effort: str | None,
) -> None:
    """Kimi took over 20 s for its one-word verdict."""
    shape = None if extra_body is None else config.RequestShape(extra_body=extra_body)
    monkeypatch.setattr(config, "request_shape", shape)
    sent: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        choice = {"message": {"content": "ignore"}}
        return httpx.Response(200, json={"choices": [choice]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", model, "你把那个", ["查机票"], [], "", ""
            assert await router.judge_for_task(*request, chosen) == "ignore"

    asyncio.run(run())
    assert sent[0].get("reasoning_effort") == effort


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
        (TYPED + ['User: "換行"', "  you: press_key Enter"], True),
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
            self.buttons_within, self.frames = Mock(return_value=[]), []
            self.security_switch = Mock(return_value=None)
            self.stop_capture = AsyncMock()
            self.dispatch_timing = {}

        async def evaluate(self, script: str, *args: object) -> list[str | bool]:
            if "field.maxLength" in script:
                return ["textarea"]
            elif "textarea:read-write" in script:
                return [True]
            else:
                return ["Text editor", False, False]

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


def test_a_last_sentence_that_acts_only_by_itself_makes_the_words_unsure() -> None:
    """ "Wait, that's wrong." after a sentence of side talk was an ignore, with it and after it, and the form went out."""

    def reply(request: httpx.Request) -> httpx.Response:
        heard = json.loads(request.content)["messages"][1]["content"]
        is_alone = (
            'Heard now: "Wait, that\'s wrong."' in heard
            and "Said just before" not in heard
        )
        content = "change" if is_alone else "ignore"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            words = "It came out fifteen percent faster. Wait, that's wrong."
            request = http, "http://model/v1", "model", words, ["Send it"], [], "", ""
            assert await router.judge_for_task(*request) == "unsure"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("after_talk", "alone", "verdict"),
    [
        ("ignore", "change", "unsure"),
        ("ignore", "stop", "unsure"),
        ("ignore", "ignore", "ignore"),
        ("change", "ignore", "change"),
        ("stop", None, "stop"),
        ("ignore", None, None),
        (None, "change", None),
    ],
)
def test_one_sentence_after_talk_is_also_read_without_the_talk(
    after_talk: str | None, alone: str | None, verdict: str | None
) -> None:
    """ "等等，不对。" was read once, with the talk before it, as an ignore, and the form went out. A reading that
    fails is no ignore.
    """
    talk, words = "我们一直在讨论它的调度和吞吐。", "等等，不对。"

    def reply(request: httpx.Request) -> httpx.Response:
        heard = json.loads(request.content)["messages"][1]["content"]
        assert f'Heard now: "{words}"' in heard
        content = after_talk if talk in heard else alone
        if content is None:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={})
        else:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": content}}]}
            )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", words, ["Send it"], [], "", ""
            if verdict is None:
                with pytest.raises(httpx.HTTPStatusError):
                    await router.judge_for_task(*request, talk_before=talk)
            else:
                heard = await router.judge_for_task(*request, talk_before=talk)
                assert heard == verdict

    asyncio.run(run())


@pytest.mark.parametrize(
    ("whole", "last", "alone", "verdict", "requests"),
    [
        # "下班再聊吧。不用继续查了。": two readings say stop and the third request fails.
        ("stop", "stop", 503, "stop", 3),
        ("ignore", "stop", "never", "stop", 3),
        ("never", "stop", 503, None, 3),
        (503, "stop", "never", "stop", 3),
        ("ignore", "change", "never", "unsure", 3),
        # A reading that failed may have been the one that acts, so there is no ignore yet.
        ("ignore", "ignore", 503, None, 6),
        ("ignore", 503, "ignore", None, 6),
    ],
)
def test_readings_that_decide_do_not_wait_for_one_that_fails_or_hangs(
    whole: str | int,
    last: str | int,
    alone: str | int,
    verdict: str | None,
    requests: int,
) -> None:
    """The three readings were awaited together: one 503 or one slow request lost a stop that two had found."""
    asked, left = [], []

    async def reply(request: httpx.Request) -> httpx.Response:
        heard = json.loads(request.content)["messages"][1]["content"]
        if "Said just before" in heard:
            content = last
        elif 'Heard now: "不用继续查了。"' in heard:
            content = alone
        else:
            content = whole
        asked.append(content)
        if content == "never":
            try:
                await asyncio.Event().wait()
            finally:
                left.append(content)
        elif isinstance(content, int):
            return httpx.Response(content)
        else:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": content}}]}
            )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            words = "下班再聊吧。不用继续查了。"
            request = http, "http://model/v1", "model", words, ["Check all"], [], "", ""
            if verdict is None:
                with pytest.raises((httpx.HTTPError, ValueError, TimeoutError)):
                    async with asyncio.timeout(1):
                        await router.judge_for_task(*request)
            else:
                async with asyncio.timeout(1):
                    assert await router.judge_for_task(*request) == verdict
            assert len(asked) == requests
            # No request is left running after the verdict.
            assert len(left) == asked.count("never")

    asyncio.run(run())


@pytest.mark.parametrize(
    ("fits", "who", "verdict"),
    [
        ("change", "agent", "change"),
        ("change", "Agent.", "change"),
        ("change", "other", "unsure"),
        ("change", "not agent", "unsure"),
        ("change", "agent is not the addressee", "unsure"),
        ("change", "", "unsure"),
        # Without the reading of who the words are for there is no verdict, and the question stays open.
        ("change", 503, None),
        ("change", "never", None),
        # A stop is the safe direction and waits for nobody.
        ("stop", "never", "stop"),
        ("ignore", "agent", "ignore"),
        ("other", 503, "other"),
    ],
)
def test_words_reply_to_a_question_only_when_they_are_also_said_to_the_agent(
    fits: str, who: str | int, verdict: str | None
) -> None:
    """Words whose content fitted the question were the reply, also when they were said to a person in the room."""
    asked, left = [], []

    async def reply(request: httpx.Request) -> httpx.Response:
        system, heard = (
            message["content"] for message in json.loads(request.content)["messages"]
        )
        is_who = "Decide only who" in system
        asked.append((is_who, heard))
        content = who if is_who else fits
        if content == "never":
            try:
                await asyncio.Event().wait()
            finally:
                left.append(content)
        elif isinstance(content, int):
            return httpx.Response(content)
        else:
            return httpx.Response(
                200, json={"choices": [{"message": {"content": content}}]}
            )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            words = "medium rare is fine for me, thanks"
            request = http, "http://model/v1", "model", words, ["Book it"], [], "", ""
            options = {"asked": "Which seat?", "to_agent": True}
            if verdict is None:
                with pytest.raises((httpx.HTTPError, ValueError, TimeoutError)):
                    async with asyncio.timeout(1):
                        await router.judge_for_task(*request, **options)
            else:
                async with asyncio.timeout(1):
                    assert await router.judge_for_task(*request, **options) == verdict
            await asyncio.sleep(0.05)
            # Both are asked at once, and nothing is left running after the verdict.
            assert [is_who for is_who, _ in asked].count(False) == 1
            assert len(asked) == 2 or fits != "change"
            assert len(left) == sum(is_who for is_who, _ in asked if who == "never")
            assert all(
                '"Which seat?"' in heard and words in heard for _, heard in asked
            )
            asked.clear()
            # A confirmation is judged as before, by the one reading.
            del options["to_agent"]
            assert await router.judge_for_task(*request, **options) == fits
            assert [is_who for is_who, _ in asked] == [False]

    asyncio.run(run())


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("yes", True),
        ("Yes.", True),
        ("no", False),
        ("yes and no", None),
        ("", None),
    ],
)
def test_only_a_clear_yes_counts_as_yes(answer: str, expected: bool | None) -> None:
    asked: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content))
        choice = {"message": {"content": answer}}
        return httpx.Response(200, json={"choices": [choice]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", ["take minutes of this call"]
            if expected is None:
                with pytest.raises(ValueError):
                    await router.is_listening_task(*request)
            else:
                assert await router.is_listening_task(*request) is expected
            step = "click Submit", ["make it 40"]
            assert await router.is_still_right(*request, *step) is bool(expected)

    asyncio.run(run())
    assert "take minutes of this call" in asked[0]["messages"][1]["content"]
    told = asked[1]["messages"][1]["content"]
    assert all(
        part in told
        for part in ("take minutes of this call", "click Submit", "make it 40")
    )


@pytest.mark.parametrize(
    ("content", "finish_reason"), [("", "stop"), ("stop", "length"), ("hm", "stop")]
)
def test_an_unclear_answer_about_words_for_a_listening_task_is_no_verdict(
    content: str, finish_reason: str
) -> None:
    choices = [{"finish_reason": finish_reason}]
    listening = (*router.TASK_WORDS, "heard")
    assert router.task_verdict(content, choices, listening) is None


@pytest.mark.parametrize("is_listening", [True, False])
def test_a_stop_as_the_last_sentence_counts_in_every_task(is_listening: bool) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        asked = json.loads(request.content)["messages"][1]["content"]
        whole = "heard" if is_listening else "ignore"
        content = "stop" if "Said just before" in asked else whole
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            words = "Number nine, please. Right, leave the rest to me."
            request = http, "http://model/v1", "model", words, ["Check all"]
            verdict = await router.judge_for_task(
                *request, [], "", "", is_listening=is_listening
            )
            assert verdict == "stop"

    asyncio.run(run())


@pytest.mark.parametrize("is_listening", [True, False])
def test_only_a_listening_task_can_get_heard(is_listening: bool) -> None:
    asked: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["messages"][0]["content"])
        choice = {"message": {"content": "heard"}}
        return httpx.Response(200, json={"choices": [choice]})

    async def run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
            request = http, "http://model/v1", "model", "go on", ["Check all"]
            judging = router.judge_for_task(
                *request, [], "", "", is_listening=is_listening
            )
            if is_listening:
                assert await judging == "heard"
            else:
                with pytest.raises(ValueError):
                    await judging

    asyncio.run(run())
    assert (router.HEARD_RULE in asked[0]) is is_listening
