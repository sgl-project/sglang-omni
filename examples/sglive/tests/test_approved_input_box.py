"""Whatever the user says to SGLive is in the input box under the bar, cleaned up, and nothing else is.

Chenyang Zhao asked for this rule: the box always has the last thing that the user said to SGLive. Do not change or remove a test
here without their permission. The bars of macOS and Windows both show what Bar has here.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from unittest.mock import AsyncMock, Mock

import pytest
from gateway.bar.state import Bar, brief_at
from gateway.executor.executor import ActionPermission
from gateway.executor.task_speech import TaskSpeech
from gateway.session import first_words, routing
from gateway.session.gateway import Gateway
from gateway.session.progress import TaskProgress
from patching import patch_all

REQUEST = "整理前两份报告"
NOT_FOR_SGLIVE = "不是给 SGLive 的指令，跳过"
SEND = {"action": "click", "target": "发送"}


class Session:
    """A gateway with the bar that it tells, and with the words that the models would give back."""

    def __init__(self) -> None:
        self.bar = Bar(chinese=True)
        self.boxes: list[str] = []
        self.statuses: list[str] = []
        self.gateway = gateway = Gateway()
        gateway.bar = Mock(send=self.show, is_open=True)
        gateway.bar.process.poll.return_value = None
        gateway.tabs = Mock(describe=AsyncMock(return_value="报告"), pages=[])
        gateway.polish = AsyncMock(side_effect=lambda text: text.removeprefix("嗯，"))
        self.show({"type": "session_state", "connected": True})
        self.show({"type": "mic_state", "active": True})

    def show(self, event: dict[str, object]) -> None:
        self.bar.apply(event)
        for shown, text in ((self.boxes, self.box), (self.statuses, self.status)):
            if not shown or shown[-1] != text:
                shown.append(text)
            else:
                pass

    @property
    def box(self) -> str:
        return self.bar.view().request

    @property
    def status(self) -> str:
        return brief_at(self.bar.view(), time.monotonic())

    def work(self, *, speech_in_steps: bool = False) -> None:
        """The task is running."""
        gateway = self.gateway
        gateway.clients.add(AsyncMock())
        gateway.executor = Mock(
            stopped=asyncio.Event(),
            may_act=ActionPermission(),
            stop_loading=AsyncMock(),
            cut_off_action=None,
        )
        gateway.executor.may_act.set()
        gateway.executor.may_act.speech = TaskSpeech() if speech_in_steps else None
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.task_text, gateway.task_words = REQUEST, [REQUEST]
        gateway.task_progress = TaskProgress(desktop=True)
        self.show({"type": "task", "text": REQUEST, "route": "look"})
        self.show({"type": "action_started", "step": 0, "action": SEND})

    async def say(self, text: str, *, from_text: bool = False) -> None:
        final = asyncio.Event()
        final.set()
        gateway = self.gateway
        if not from_text:
            self.show({"type": "speech_started"})
            self.show({"type": "speech_preview", "text": text})
            self.show({"type": "speech_stopped"})
        else:
            pass
        gateway.pending = asyncio.create_task(
            gateway.route_utterance(
                text, time.perf_counter(), final, from_text=from_text
            )
        )
        # A stop can cancel the words that asked for it.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(gateway.pending, 5)
        await asyncio.sleep(0.01)


def brief_of_a_running_step() -> str:
    """What the bar says when no word of the user is open."""
    bar = Bar(chinese=True)
    for event in (
        {"type": "session_state", "connected": True},
        {"type": "mic_state", "active": True},
        {"type": "task", "text": REQUEST, "route": "look"},
        {"type": "action_started", "step": 1, "action": SEND},
    ):
        bar.apply(event)
    return brief_at(bar.view(), time.monotonic())


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    """Runs a scenario as in Voxt, where no word stops a task. The router gives this verdict on words during one."""
    patch_all(monkeypatch, "session", "DESKTOP", True)
    patch_all(monkeypatch, "session", "MACOS", False)
    patch_all(monkeypatch, "session", "LISTEN_AHEAD", False)
    monkeypatch.setattr(routing, "POLISH", True)

    @contextlib.asynccontextmanager
    async def session() -> AsyncIterator[Session]:
        session = Session()
        gateway = session.gateway
        try:
            yield session
        finally:
            gateway.cancel_question()
            if gateway.task is not None:
                gateway.task.cancel()
                await asyncio.gather(gateway.task, return_exceptions=True)
            else:
                pass
            await gateway.http.aclose()

    def start(
        scenario: Callable[[Session], Awaitable[None]],
        verdict: str | None = None,
        *,
        voice_stops: bool = False,
    ) -> None:
        for package in ("session", "executor"):
            patch_all(monkeypatch, package, "VOICE_STOPS", voice_stops)
        judge = AsyncMock(return_value=verdict)
        monkeypatch.setattr(routing, "judge_for_task", judge)
        monkeypatch.setattr(first_words, "judge_for_task", judge)
        route = AsyncMock(return_value={"action": verdict})
        monkeypatch.setattr(routing, "route_request", route)

        async def main() -> None:
            async with session() as opened:
                await scenario(opened)

        asyncio.run(main())

    return start


@pytest.mark.parametrize("verdict", ["stop", "change", None])
@pytest.mark.parametrize("words", ["停下", "停。", "别点了，停下。"])
@pytest.mark.parametrize("speech_in_steps", [False, True])
def test_a_spoken_stop_during_a_task_is_in_the_box(
    run: Callable[..., None], verdict: str | None, words: str, speech_in_steps: bool
) -> None:
    """Inside Voxt the task goes on, and the bar must not say that the words were for someone else."""

    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=speech_in_steps)
        before = session.status
        await session.say(words)
        assert session.box == words
        assert session.status == before
        assert NOT_FOR_SGLIVE not in session.statuses
        assert session.boxes == ["", REQUEST, words]
        assert not session.gateway.task.done()

    run(scenario, verdict)


@pytest.mark.parametrize("verdict", ["ignore", "unsure"])
def test_a_stop_said_to_someone_else_is_not_in_the_box(
    run: Callable[..., None], verdict: str
) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("停。")
        assert session.box == REQUEST
        assert session.status == NOT_FOR_SGLIVE

    run(scenario, verdict)


def test_a_typed_stop_during_a_task_is_in_the_box(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("停下", from_text=True)
        assert session.box == "停下"
        assert NOT_FOR_SGLIVE not in session.statuses

    run(scenario, "ignore")


def test_other_words_that_call_off_the_task_are_in_the_box(
    run: Callable[..., None],
) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("算了不用了")
        assert session.box == "算了不用了"
        assert NOT_FOR_SGLIVE not in session.statuses
        assert not session.gateway.task.done()

    run(scenario, "stop")


@pytest.mark.parametrize("from_text", [False, True])
@pytest.mark.parametrize("words", ["停下", "算了不用了"])
def test_where_words_stop_a_task_they_are_in_the_box(
    run: Callable[..., None], words: str, from_text: bool
) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say(words, from_text=from_text)
        assert session.box == words
        assert session.status == "已停止"

    run(scenario, "stop", voice_stops=True)


def test_a_correction_is_cleaned_up_before_it_is_in_the_box(
    run: Callable[..., None],
) -> None:
    """It went there as it was heard. The task has it at once and does not wait for the clean-up."""

    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        gateway = session.gateway
        cleaned = asyncio.Event()

        async def polish(text: str) -> str:
            await cleaned.wait()
            return "把第一份发给小林。"

        gateway.polish = polish
        await session.say("嗯，把第一份，那个，发给小林")
        speech = gateway.executor.may_act.speech
        assert speech.pending == ["嗯，把第一份，那个，发给小林"]
        verdict = {
            "type": "speech_verdict",
            "dismissed": [],
            "accepted": speech.pending,
        }
        await asyncio.wait_for(gateway.on_executor_event(verdict), 1)
        assert session.box == REQUEST
        assert session.status == "正在思考"
        cleaned.set()
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST, "把第一份发给小林。"]

    run(scenario)


def test_a_late_clean_up_does_not_replace_newer_words(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        gateway = session.gateway
        cleaned = asyncio.Event()

        async def polish(text: str) -> str:
            await cleaned.wait()
            return text

        gateway.polish = polish
        verdict = {"type": "speech_verdict", "dismissed": [], "accepted": ["改成蓝色"]}
        await gateway.on_executor_event(verdict)
        await session.say("停下")
        await gateway.on_executor_event(verdict)
        await gateway.broadcast({"type": "task", "text": "打开邮箱", "route": "look"})
        cleaned.set()
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST, "停下", "打开邮箱"]

    run(scenario, "stop")


@pytest.mark.parametrize("words", ["小周，你几点下班？", "SGLive 挺好用的。"])
def test_words_that_the_task_dismisses_are_not_in_the_box(
    run: Callable[..., None], words: str
) -> None:
    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        await session.say(words)
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        await session.gateway.on_executor_event(verdict)
        assert session.box == REQUEST
        assert session.status == NOT_FOR_SGLIVE

    run(scenario)


@pytest.mark.parametrize("words", ["SGLive，现在到哪一步了？", "算了。"])
def test_words_said_to_sglive_that_change_no_step_are_in_the_box(
    run: Callable[..., None], words: str
) -> None:
    """The task has nothing to take from them, and the bar said that they were for someone else."""

    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        await session.say(words)
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        await session.gateway.on_executor_event(verdict)
        await asyncio.sleep(0.01)
        assert session.box == words
        assert NOT_FOR_SGLIVE not in session.statuses

    run(scenario)


@pytest.mark.parametrize("polishes", [True, False])
@pytest.mark.parametrize("words", ["算了，不用了。", "取消吧", "Cancel it."])
def test_a_stop_that_the_task_skips_is_in_the_box(
    run: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    words: str,
    polishes: bool,
) -> None:
    """The model of the steps takes them for side talk, so the router reads them once more. The task goes on."""

    async def scenario(session: Session) -> None:
        monkeypatch.setattr(routing, "POLISH", polishes)
        session.work(speech_in_steps=True)
        before = session.status
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        await session.gateway.on_executor_event(verdict)
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST, words]
        assert session.status == before
        routing.judge_for_task.assert_awaited_once()
        assert routing.judge_for_task.await_args.args[3] == words
        assert not session.gateway.task.done()
        assert not session.gateway.executor.stopped.is_set()

    run(scenario, "stop")


@pytest.mark.parametrize(
    "verdict", ["ignore", "unsure", "change", "other", "progress", None]
)
def test_skipped_words_that_are_no_stop_stay_out_of_the_box(
    run: Callable[..., None], verdict: str | None
) -> None:
    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        event = {"type": "speech_verdict", "accepted": [], "dismissed": ["下班了吗"]}
        await session.gateway.on_executor_event(event)
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST]
        assert session.status == NOT_FOR_SGLIVE

    run(scenario, verdict)


@pytest.mark.parametrize("newer", ["task", "correction", None])
def test_the_task_does_not_wait_to_hear_whether_skipped_words_are_a_stop(
    run: Callable[..., None], newer: str | None
) -> None:
    """And the late answer does not replace newer words."""

    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        gateway = session.gateway
        answered = asyncio.Event()

        async def judge(*arguments: object, **options: object) -> str:
            await answered.wait()
            return "stop"

        routing.judge_for_task = judge
        event = {"type": "speech_verdict", "accepted": [], "dismissed": ["取消吧"]}
        await asyncio.wait_for(gateway.on_executor_event(event), 1)
        assert session.box == REQUEST
        if newer == "task":
            await gateway.broadcast(
                {"type": "task", "text": "打开邮箱", "route": "look"}
            )
        elif newer == "correction":
            await gateway.on_executor_event(
                {"type": "speech_verdict", "accepted": ["改成蓝色"], "dismissed": []}
            )
        else:
            pass
        answered.set()
        await asyncio.sleep(0.01)
        last = {"task": "打开邮箱", "correction": "改成蓝色", None: "取消吧"}[newer]
        assert session.boxes == ["", REQUEST, last]

    run(scenario)


@pytest.mark.parametrize(
    ("verdict", "boxes"),
    [("ignore", ["改成蓝色。"]), ("stop", ["改成蓝色。", "取消吧"])],
)
def test_skipped_words_do_not_lose_the_correction_before_them(
    run: Callable[..., None], verdict: str, boxes: list[str]
) -> None:
    """The correction can still be on its way to the box, cleaned up, when the next words are skipped."""

    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        gateway = session.gateway
        cleaned = asyncio.Event()

        async def polish(text: str) -> str:
            await cleaned.wait()
            return text

        gateway.polish = polish
        for accepted, dismissed in ((["改成蓝色。"], []), ([], ["取消吧"])):
            await gateway.on_executor_event(
                {
                    "type": "speech_verdict",
                    "accepted": accepted,
                    "dismissed": dismissed,
                }
            )
        cleaned.set()
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST, *boxes]

    run(scenario, verdict)


def test_a_correction_and_a_skipped_stop_said_together_are_both_in_the_box(
    run: Callable[..., None],
) -> None:
    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        event = {"accepted": ["改成蓝色。"], "dismissed": ["取消吧"]}
        await session.gateway.on_executor_event({"type": "speech_verdict"} | event)
        await asyncio.sleep(0.01)
        assert session.box == "改成蓝色。取消吧"

    run(scenario, "stop")


def test_a_question_about_the_progress_is_in_the_box(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("嗯，做到哪了？")
        assert session.boxes == ["", REQUEST, "做到哪了？"]

    run(scenario, "progress")


def test_a_question_that_the_task_outran_is_in_the_box(
    run: Callable[..., None],
) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        gateway = session.gateway

        async def judge(*arguments: object, **options: object) -> str:
            gateway.task_progress = None
            return "progress"

        routing.judge_for_task = judge
        await session.say("做到哪了？")
        assert session.box == "做到哪了？"

    run(scenario, "progress")


def test_a_request_that_has_to_wait_is_in_the_box(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("嗯，再打开邮箱")
        assert session.box == "再打开邮箱"
        assert session.gateway.waiting

    run(scenario, "other")


def test_the_yes_to_a_waiting_request_is_in_the_box(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        gateway = session.gateway
        request = routing.WaitingRequest("再打开邮箱", from_text=False)
        gateway.offer = gateway.speech_offer = request, time.monotonic() + 30
        gateway.fast = AsyncMock()
        await session.say("确认")
        assert session.box == "确认"
        # It is what SGLive does now all the same.
        assert session.bar.task == "再打开邮箱"

    run(scenario, "open_url")


@pytest.mark.parametrize("is_running", [True, False])
def test_a_question_whether_sglive_hears_is_in_the_box(
    run: Callable[..., None], is_running: bool
) -> None:
    async def scenario(session: Session) -> None:
        if is_running:
            session.work()
        else:
            pass
        await session.say("SGLive，能听到吗？")
        assert session.box == "SGLive，能听到吗？"

    run(scenario, "ignore")


@pytest.mark.parametrize("words", ["开始听写", "开始听写，今天开会。"])
def test_dictation_is_in_the_box(run: Callable[..., None], words: str) -> None:
    async def scenario(session: Session) -> None:
        session.gateway.fast = AsyncMock(return_value=True)
        await session.say(words)
        assert session.box == words
        await session.say("嗯，明天交报告。")
        assert session.box == "明天交报告。"
        await session.say("结束听写")
        assert session.box == "结束听写"
        assert NOT_FOR_SGLIVE not in session.statuses

    run(scenario, "ignore")


@pytest.mark.parametrize("words", ["继续原来的任务", "确认"])
def test_a_reply_to_a_paused_task_is_in_the_box(
    run: Callable[..., None], words: str
) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        session.gateway.paused_change = True
        await session.say(words)
        assert session.box == words

    run(scenario, "change")


@pytest.mark.parametrize("is_confirming", [False, True])
@pytest.mark.parametrize("from_text", [False, True])
@pytest.mark.parametrize("words", ["继续", "好，继续吧。", "Continue."])
def test_go_on_after_the_pause_button_is_in_the_box(
    run: Callable[..., None], words: str, from_text: bool, is_confirming: bool
) -> None:
    """The bar then shows the task again and waits for nothing."""

    async def scenario(session: Session) -> None:
        session.work()
        gateway = session.gateway
        gateway.desktop_connected = True
        if is_confirming:
            gateway.pending_confirm = asyncio.Future()
        else:
            pass
        await gateway.handle_bar_command("pause")
        assert session.status == "任务已暂停，等待恢复"
        assert session.box == REQUEST
        await session.say(words, from_text=from_text)
        assert session.box == words
        assert not session.bar.pending_command
        session.show({"type": "action_started", "step": 1, "action": SEND})
        assert session.box == words
        assert session.status == brief_of_a_running_step()
        assert not gateway.task.done()

    run(scenario, "ignore")


@pytest.mark.parametrize("way", ["spoken", "answer box"])
@pytest.mark.parametrize("words", ["停下", "算了"])
def test_a_stop_while_sglive_asks_is_in_the_box(
    run: Callable[..., None], words: str, way: str
) -> None:
    """The question stays open."""

    async def scenario(session: Session) -> None:
        session.work()
        gateway = session.gateway
        question = gateway.pending_question = asyncio.Future()
        gateway.owns_question = Mock(return_value=True)
        session.show(
            {"type": "assistant_message", "kind": "question", "id": 1, "text": "哪位？"}
        )
        if way == "spoken":
            await session.say(words)
        else:
            await gateway.answer_question(1, words)
        assert session.box == words
        assert session.status == "等待回复"
        assert not question.done()
        gateway.pending_question = None

    run(scenario, "stop")


@pytest.mark.parametrize("words", ["确认", "取消。", "停下"])
def test_a_late_clean_up_does_not_replace_the_reply_to_a_confirmation(
    run: Callable[..., None], words: str
) -> None:
    async def scenario(session: Session) -> None:
        session.work(speech_in_steps=True)
        gateway = session.gateway
        cleaned = asyncio.Event()

        async def polish(text: str) -> str:
            await cleaned.wait()
            return text

        gateway.polish = polish
        verdict = {"type": "speech_verdict", "dismissed": [], "accepted": ["改成蓝色"]}
        await gateway.on_executor_event(verdict)
        asked = gateway.pending_confirm = asyncio.Future()
        gateway.held_confirmation_id = gateway.confirmation_id
        session.show({"type": "confirm_request", "action": SEND})
        await session.say(words)
        assert asked.result() is (words == "确认")
        cleaned.set()
        await asyncio.sleep(0.01)
        assert session.boxes == ["", REQUEST, words]

    run(scenario, "change")


def test_words_for_someone_else_are_never_in_the_box(run: Callable[..., None]) -> None:
    async def scenario(session: Session) -> None:
        session.work()
        await session.say("今晚我们去吃火锅吧")
        assert session.boxes == ["", REQUEST]
        assert session.status == NOT_FOR_SGLIVE

    run(scenario, "ignore")


async def settled(gateway: Gateway) -> None:
    """Everything that reads the skipped words has ended."""
    await asyncio.gather(*gateway.finding_requests)
    if gateway.cleaning is not None:
        await asyncio.wait([gateway.cleaning])
    else:
        pass


@pytest.mark.parametrize("is_separate", [True, False])
@pytest.mark.parametrize("is_late", [True, False])
def test_a_separate_request_during_a_task_waits_for_its_end(
    run: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    is_separate: bool,
    is_late: bool,
) -> None:
    """The model of the steps drops it like side talk, and it was lost. The running task keeps nothing of it."""
    words = "另外在日历上建一个明天三点的会议"

    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(*args: object, **options: object) -> bool:
            await answered.wait()
            return is_separate

        monkeypatch.setattr(routing, "is_separate_request", read)
        session.work(speech_in_steps=True)
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        await asyncio.wait_for(gateway.on_executor_event(verdict), 1)
        if is_late:
            # The executor has reported the end, and the result is on its way to the user.
            gateway.task_progress = None
            answered.set()
            await asyncio.sleep(0.01)
            assert gateway.offer is None and not gateway.waiting
            gateway.task.cancel()
        else:
            answered.set()
        await settled(gateway)
        assert session.box == (words if is_separate else REQUEST)
        assert gateway.task_words == [REQUEST]
        assert not gateway.executor.may_act.speech.corrections
        if not is_late:
            assert [request.text for request in gateway.waiting] == [
                words
            ] * is_separate
            await gateway.ask_about_waiting()
        else:
            pass
        # Once the task is over, the user is asked about it.
        assert not gateway.waiting
        assert [offer.text for offer, _ in filter(None, [gateway.offer])] == (
            [words] * is_separate
        )

    run(scenario)


SEPARATE = "另外在日历上建一个明天三点的会议"


@pytest.mark.parametrize("newer", ["change", "answer", "stop", "side talk"])
def test_a_slow_reading_leaves_newer_words_in_the_box(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch, newer: str
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(
            http: object, url: str, model: str, words: str, *_, **__
        ) -> bool:
            await answered.wait()
            return words == SEPARATE

        async def polish(text: str) -> str:
            await answered.wait()
            return f"{text}。"

        monkeypatch.setattr(routing, "is_separate_request", read)

        async def judge(words: str) -> str:
            if words != "算了":
                return "ignore"
            else:
                return "stop"

        gateway.polish, gateway.verdict_while_waiting = polish, judge
        session.work(speech_in_steps=True)
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
        await gateway.on_executor_event(verdict)
        if newer == "change":
            await gateway.on_executor_event(
                {"type": "speech_verdict", "accepted": ["改成蓝色"], "dismissed": []}
            )
        elif newer == "answer":
            session.show({"type": "request", "text": "蓝色"})
            await gateway.broadcast({"type": "question_answered", "text": "蓝色"})
        else:
            await gateway.on_executor_event(
                {
                    "type": "speech_verdict",
                    "accepted": [],
                    "dismissed": ["算了" if newer == "stop" else "吃火锅吧"],
                }
            )
        answered.set()
        await settled(gateway)
        # It waits all the same.
        assert [request.text for request in gateway.waiting] == [f"{SEPARATE}。"]
        expected = {"change": "改成蓝色。", "answer": "蓝色", "stop": "算了。"}
        # Side talk never goes into the box, so the request is still the last thing said to SGLive.
        assert session.box == expected.get(newer, f"{SEPARATE}。")

    run(scenario)


def test_a_request_read_first_leaves_a_newer_stop_for_the_box(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, judged = session.gateway, asyncio.Event()

        async def read(
            http: object, url: str, model: str, words: str, *_, **__
        ) -> bool:
            await asyncio.sleep(0.01)
            return words == SEPARATE

        async def judge(words: str) -> str:
            if words != "把它停了吧":
                return "ignore"
            else:
                await judged.wait()
                return "stop"

        monkeypatch.setattr(routing, "is_separate_request", read)
        monkeypatch.setattr(routing, "POLISH", False)
        gateway.verdict_while_waiting = judge
        session.work(speech_in_steps=True)
        for words in (SEPARATE, "把它停了吧"):
            await gateway.on_executor_event(
                {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
            )
        await asyncio.gather(*gateway.finding_requests)
        await asyncio.sleep(0.01)
        assert session.box == SEPARATE
        judged.set()
        await gateway.cleaning
        assert session.box == "把它停了吧"

    run(scenario)


def test_a_slow_reading_leaves_newer_words_that_are_shown_as_heard(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(*_, **__) -> bool:
            await answered.wait()
            return True

        monkeypatch.setattr(routing, "is_separate_request", read)
        monkeypatch.setattr(routing, "POLISH", False)
        session.work(speech_in_steps=True)
        for accepted, dismissed in (([], [SEPARATE]), (["改成蓝色"], [])):
            await gateway.on_executor_event(
                {
                    "type": "speech_verdict",
                    "accepted": accepted,
                    "dismissed": dismissed,
                }
            )
        answered.set()
        await settled(gateway)
        assert session.box == "改成蓝色"

    run(scenario)


def test_a_separate_request_that_calls_sglive_is_shown_once(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    words = f"SGLive，{SEPARATE}"

    async def scenario(session: Session) -> None:
        monkeypatch.setattr(
            routing, "is_separate_request", AsyncMock(return_value=True)
        )
        session.work(speech_in_steps=True)
        await session.gateway.on_executor_event(
            {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
        )
        await settled(session.gateway)
        assert session.box == words

    run(scenario)


def test_a_separate_request_waits_for_the_task_that_replaced_its_own(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(*_, **__) -> bool:
            await answered.wait()
            return True

        monkeypatch.setattr(routing, "is_separate_request", read)
        session.work(speech_in_steps=True)
        await gateway.on_executor_event(
            {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
        )
        gateway.task.cancel()
        session.work(speech_in_steps=True)
        answered.set()
        await settled(gateway)
        assert gateway.offer is None
        assert [request.text for request in gateway.waiting] == [SEPARATE]

    run(scenario)


def test_a_stop_ends_the_reading_of_skipped_words(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(*_, **__) -> bool:
            await answered.wait()
            return True

        monkeypatch.setattr(routing, "is_separate_request", read)
        session.work(speech_in_steps=True)
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
        await gateway.on_executor_event(verdict)
        await asyncio.sleep(0)
        readings = list(gateway.finding_requests)
        await gateway.stop("bar")
        answered.set()
        await asyncio.gather(*readings, return_exceptions=True)
        assert readings[0].cancelled()
        assert not gateway.waiting and gateway.offer is None

    run(scenario)


def test_a_request_read_after_a_task_without_progress_is_offered(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(*_, **__) -> bool:
            await answered.wait()
            return True

        monkeypatch.setattr(routing, "is_separate_request", read)
        session.work(speech_in_steps=True)
        gateway.task_progress = None
        verdict = {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
        await gateway.on_executor_event(verdict)
        gateway.task.cancel()
        await asyncio.wait([gateway.task])
        answered.set()
        await settled(gateway)
        assert not gateway.waiting
        assert gateway.offer[0].text == SEPARATE

    run(scenario)


@pytest.mark.parametrize("polishes", [True, False])
@pytest.mark.parametrize("stops", [True, False])
def test_only_the_request_is_kept_from_words_dismissed_together(
    run: Callable[..., None],
    monkeypatch: pytest.MonkeyPatch,
    polishes: bool,
    stops: bool,
) -> None:
    """One reading of all of them kept the talk as a part of the request, or lost the request with the talk."""
    talk, second = "中午吃火锅吧", "嗯，再打开备忘录"

    async def scenario(session: Session) -> None:
        gateway = session.gateway

        async def read(
            http: object, url: str, model: str, words: str, *_, **__
        ) -> bool:
            return words in (SEPARATE, second)

        monkeypatch.setattr(routing, "is_separate_request", read)
        monkeypatch.setattr(routing, "POLISH", polishes)
        gateway.verdict_while_waiting = AsyncMock(
            return_value="stop" if stops else "ignore"
        )
        gateway.polish = AsyncMock(side_effect=lambda text: text.replace("嗯，", ""))
        session.work(speech_in_steps=True)
        await gateway.on_executor_event(
            {
                "type": "speech_verdict",
                "accepted": ["改成蓝色"],
                "dismissed": [talk, SEPARATE, second],
            }
        )
        await settled(gateway)
        # A request waits in the words that the box shows.
        assert [request.text for request in gateway.waiting] == [
            SEPARATE,
            second.replace("嗯，", "") if polishes else second,
        ]
        shown = [talk, SEPARATE, second] if stops else [SEPARATE, second]
        text = routing.join_sentences(["改成蓝色", *shown])
        assert session.box == (text.replace("嗯，", "") if polishes else text)

    run(scenario)


def test_requests_wait_in_the_order_in_which_they_were_said(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, answered = session.gateway, asyncio.Event()

        async def read(
            http: object, url: str, model: str, words: str, *_, **__
        ) -> bool:
            if words == SEPARATE:
                await answered.wait()
            else:
                pass
            return True

        monkeypatch.setattr(routing, "is_separate_request", read)
        session.work(speech_in_steps=True)
        for words in (SEPARATE, "打开备忘录"):
            await gateway.on_executor_event(
                {"type": "speech_verdict", "accepted": [], "dismissed": [words]}
            )
        await asyncio.sleep(0.02)
        # The router finds the third by itself, while the first is still being read.
        await gateway.keep_for_later(
            routing.WaitingRequest("放首歌", from_text=False), is_over=False
        )
        answered.set()
        await settled(gateway)
        assert [request.text for request in gateway.waiting] == [
            SEPARATE,
            "打开备忘录",
            "放首歌",
        ]

    run(scenario)


def test_the_result_of_the_task_comes_before_the_question_about_a_request(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario(session: Session) -> None:
        gateway, reported = session.gateway, asyncio.Event()
        monkeypatch.setattr(
            routing, "is_separate_request", AsyncMock(return_value=True)
        )
        session.work(speech_in_steps=True)
        gateway.task.cancel()
        sent: list[dict] = []

        async def broadcast(event: dict) -> None:
            sent.append(event)

        async def report(event: dict) -> None:
            # Whoever hears of the end first takes a while.
            if event["type"] == "done":
                reported.set()
                await asyncio.sleep(0.03)
            else:
                pass

        gateway.broadcast = broadcast
        gateway.hooks.on_executor_event = report

        async def end() -> None:
            await gateway.on_executor_event(
                {"type": "done", "status": "completed", "answer": "好了"}
            )

        gateway.task = asyncio.create_task(end())
        await gateway.on_executor_event(
            {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
        )
        await reported.wait()
        await settled(gateway)
        kinds = [
            "offer" if event.get("offer") else event["type"]
            for event in sent
            if event["type"] == "done" or event.get("offer")
        ]
        assert kinds == ["done", "offer"]

    run(scenario)


@pytest.mark.parametrize("polishes", [True, False])
def test_a_stop_said_beside_a_separate_request_is_in_the_box(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch, polishes: bool
) -> None:
    """Read together with the request, the stop was no stop to the router, and the box had the request alone."""

    async def scenario(session: Session) -> None:
        gateway = session.gateway

        async def read(
            http: object, url: str, model: str, words: str, *_, **__
        ) -> bool:
            return words == SEPARATE

        async def judge(words: str) -> str:
            return "stop" if words == "嗯，算了" else "ignore"

        monkeypatch.setattr(routing, "is_separate_request", read)
        monkeypatch.setattr(routing, "POLISH", polishes)
        gateway.verdict_while_waiting = judge
        session.work(speech_in_steps=True)
        await gateway.on_executor_event(
            {
                "type": "speech_verdict",
                "accepted": [],
                "dismissed": ["嗯，算了", "中午吃火锅吧", SEPARATE],
            }
        )
        await settled(gateway)
        stop = "算了" if polishes else "嗯，算了"
        assert session.box == routing.join_sentences([stop, SEPARATE])
        assert [request.text for request in gateway.waiting] == [SEPARATE]

    run(scenario)


@pytest.mark.parametrize("by_router", [True, False])
def test_a_request_heard_after_the_result_is_still_asked_about(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch, by_router: bool
) -> None:
    """The task has reported its end but still runs, so nothing later asks about a request that only waits."""

    async def scenario(session: Session) -> None:
        gateway = session.gateway
        monkeypatch.setattr(
            routing, "is_separate_request", AsyncMock(return_value=True)
        )
        session.work(speech_in_steps=not by_router)
        await gateway.on_executor_event(
            {"type": "done", "status": "completed", "answer": "好了"}
        )
        assert gateway.task_progress is None and gateway.locked_task() is not None
        if by_router:
            await session.say(SEPARATE)
        else:
            await gateway.on_executor_event(
                {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE]}
            )
            await asyncio.sleep(0.01)
            assert gateway.offer is None and not gateway.waiting
            gateway.task.cancel()
            await settled(gateway)
        assert gateway.offer is not None and gateway.offer[0].text == SEPARATE
        assert not gateway.waiting

    run(scenario, "other")


def test_a_second_request_is_not_lost_when_the_task_ends_after_the_first(
    run: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    second = "再打开备忘录"

    async def scenario(session: Session) -> None:
        gateway = session.gateway
        monkeypatch.setattr(
            routing, "is_separate_request", AsyncMock(return_value=True)
        )
        session.work(speech_in_steps=True)
        sent: list[dict] = []

        async def broadcast(event: dict) -> None:
            sent.append(event)
            if event.get("requested"):
                # The task ends while the user is told of the first request.
                await gateway.on_executor_event(
                    {"type": "done", "status": "completed", "answer": "好了"}
                )
                gateway.task.cancel()
            else:
                pass

        gateway.broadcast = broadcast
        await gateway.on_executor_event(
            {"type": "speech_verdict", "accepted": [], "dismissed": [SEPARATE, second]}
        )
        await settled(gateway)
        assert gateway.offer[0].text == SEPARATE
        assert [request.text for request in gateway.waiting] == [second]
        assert not any(second in event.get("text", "") for event in sent)

    run(scenario)
