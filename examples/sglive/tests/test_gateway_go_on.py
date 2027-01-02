"""A pause inside a request does not split it: what was passed over is judged again with what follows."""

import asyncio
import time
from array import array
from functools import partial
from unittest.mock import AsyncMock

import httpx
import pytest
from gateway import router
from gateway.bar.state import Bar
from gateway.executor.tabs import Tabs
from gateway.executor.task_speech import REST_RULE, TaskSpeech
from gateway.session import routing, speech
from gateway.session.first_words import record_transcript
from gateway.session.gateway import Gateway

LOUD, QUIET = array("h", [2000] * 2048).tobytes(), bytes(4096)
CHUNK_S = len(QUIET) / 2 / speech.MIC_RATE
# As shipped: the other tests end a request sooner, see conftest.py.
PAUSES = {
    name: getattr(speech, name)
    for name in ("REQUEST_SILENCE_S", "UNFINISHED_SILENCE_S")
}
FIRST, ALL = "我想让你看一下这个页面", "我想让你看一下这个页面，然后把标题读给我听"


@pytest.fixture
def heard(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float]]:
    """The words that the router got, and when."""
    # The silence that ends a sentence is counted in chunks, which take no time here.
    monkeypatch.setattr(speech, "PASS_OVER_S", speech.VAD_SILENCE_S + 0.4)
    monkeypatch.setattr(routing, "answer_when_spoken_to", AsyncMock(return_value=None))
    words = []

    async def route(http, url, model, text, *context, **options) -> dict:
        words.append((text, time.perf_counter()))
        return {"action": "look" if text == ALL else "ignore"}

    monkeypatch.setattr(routing, "route_request", route)
    return words


async def listen(monkeypatch: pytest.MonkeyPatch) -> tuple[Gateway, list[dict], Bar]:
    gateway, events = Gateway(), []
    page = AsyncMock()
    page.evaluate.return_value = ["", False, False]
    gateway.tabs, gateway.bar = Tabs([page]), AsyncMock()
    bar = Bar(chinese=True)

    async def broadcast(event: dict) -> None:
        events.append(event)
        bar.apply(event)

    async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
        if sample == "partial_asr_ms" and gateway.hearing.lead:
            # The speech that it leads with is not transcribed again.
            return ALL.removeprefix(FIRST)
        else:
            pass
        said = sum(pcm[at : at + 4096] == LOUD for at in range(0, len(pcm), 4096))
        return ALL if said > 6 else FIRST

    monkeypatch.setattr(gateway, "broadcast", broadcast)
    monkeypatch.setattr(gateway, "transcribe", transcribe)
    monkeypatch.setattr(gateway, "begin_task", AsyncMock())
    monkeypatch.setattr(gateway, "look", AsyncMock(), raising=False)
    await gateway.http.aclose()
    gateway.http = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500))
    )
    return gateway, events, bar


async def say(gateway: Gateway, loud: int, quiet: int = 6) -> None:
    for chunk in [LOUD] * loud + [QUIET] * quiet:
        await gateway.on_mic(chunk)
        await asyncio.sleep(0)


def test_words_after_a_pause_go_on_from_the_ones_passed_over(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    """A request of 30 s came in pieces of 4 s, and none of them alone was for SGLive."""

    async def run() -> None:
        gateway, events, bar = await listen(monkeypatch)
        await say(gateway, 5)
        await asyncio.sleep(0.05)
        assert [words for words, _ in heard] == [FIRST]
        assert not [event for event in events if event["type"] == "ignored"]
        await gateway.on_mic(LOUD)
        # The bar goes on from the words that it had.
        assert bar.live == FIRST
        await say(gateway, 4)
        await asyncio.sleep(0.05)
        assert [words for words, _ in heard] == [FIRST, ALL]
        assert not [event for event in events if event["type"] == "ignored"]
        # The transcript begins with the earlier words, which the recording led with.
        shown = [e.get("said", e["text"]) for e in events if e["type"] == "user_text"]
        previews = [e["text"] for e in events if e["type"] == "speech_preview"]
        assert shown[-1] == ALL and set(previews) == {FIRST, ALL}
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_words_not_for_sglive_are_passed_over_after_the_silence(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    async def run() -> None:
        gateway, events, bar = await listen(monkeypatch)
        await say(gateway, 5)
        await asyncio.wait_for(gateway.pending, 2)
        assert [e["text"] for e in events if e["type"] == "ignored"] == [FIRST]
        # New words much later are a new sentence.
        await say(gateway, 5)
        await asyncio.wait_for(gateway.pending, 2)
        assert [words for words, _ in heard] == [FIRST, FIRST]
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_people_who_talk_on_are_not_transcribed_from_their_first_word(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    monkeypatch.setattr(speech, "MAX_PASSED_OVER_BYTES", 12 * len(QUIET))

    async def run() -> None:
        gateway, events, _ = await listen(monkeypatch)
        longest = []
        for _ in range(6):
            await say(gateway, 3)
            await asyncio.sleep(0.05)
            longest.append(gateway.hearing.lead)
        assert max(longest) <= 12 * len(QUIET)
        assert longest.count(0) > 1
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("is_finished", [True, False, None])
def test_a_breath_does_not_end_a_request(
    monkeypatch: pytest.MonkeyPatch,
    heard: list[tuple[str, float]],
    is_finished: bool | None,
) -> None:
    """Chenyang: the task began with the first half of a request, and the rest was refused."""
    for name, seconds in PAUSES.items():
        monkeypatch.setattr(speech, name, seconds)
    assert PAUSES["UNFINISHED_SILENCE_S"] >= 2

    async def finished(http, url, model, text, *options) -> bool:
        if is_finished is None:
            raise httpx.ConnectError("no answer")
        else:
            return is_finished or text == ALL

    monkeypatch.setattr(routing, "sounds_finished", finished)
    # A model that fails must not make every request wait.
    pause_s = PAUSES[
        "UNFINISHED_SILENCE_S" if is_finished is False else "REQUEST_SILENCE_S"
    ]

    async def run() -> None:
        gateway, events, _ = await listen(monkeypatch)
        await say(gateway, 4, int(pause_s / CHUNK_S))
        await asyncio.sleep(0.05)
        assert not [e for e in events if e["type"] == "speech_stopped"]
        await say(gateway, 4, 0)
        for _ in range(int(PAUSES["REQUEST_SILENCE_S"] / CHUNK_S) + 1):
            await gateway.on_mic(QUIET)
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        assert len([e for e in events if e["type"] == "speech_stopped"]) == 1
        whole = [
            e["text"] for e in events if e["type"] == "user_text" and not e["partial"]
        ]
        assert whole == [ALL]
        gateway.begin_task.assert_awaited_once()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_the_rest_of_a_request_is_told_from_talk() -> None:
    words = TaskSpeech()
    record_transcript(words, "然后用一点五倍速。", goes_on=True, is_rest=True)
    assert REST_RULE.format(words='"然后用一点五倍速。"') in words.observe()
    words.remember('retain ["然后用一点五倍速。"]\n')
    assert words.corrections == ["然后用一点五倍速。"]
    record_transcript(words, "喂，你到哪儿了？")
    assert "right after the request" not in words.observe()


def test_talk_in_the_same_step_is_not_taken_for_the_rest() -> None:
    words = TaskSpeech()
    record_transcript(words, "然后用一点五倍速。", goes_on=True, is_rest=True)
    record_transcript(words, "喂，你到哪儿了？")
    assert REST_RULE.format(words='"然后用一点五倍速。"') in words.observe()
    assert words.shown == ["然后用一点五倍速。", "喂，你到哪儿了？"]


@pytest.mark.parametrize("typed", [True, False])
def test_only_a_spoken_request_goes_on_after_a_pause(
    monkeypatch: pytest.MonkeyPatch, typed: bool
) -> None:
    """A request typed right after some talk took the next words for its rest."""

    async def run() -> None:
        gateway, _, _ = await listen(monkeypatch)
        part = speech.Heard(
            progress=gateway.current_progress(),
            confirmation_id=None,
            question_id=None,
            conversation_generation=gateway.conversation_generation,
            lead=0,
            caption=None,
            before=None,
        )
        part.text, part.job = FIRST, None if typed else asyncio.current_task()
        gateway.routed, gateway.said = part, [part]
        gateway.pending = asyncio.current_task()
        gateway.last_speech_end = time.perf_counter()
        await Gateway.begin_task(gateway, "打开推特。", None, vision=False)
        assert gateway.request_words == ("" if typed else FIRST)
        assert (gateway.request_end is None) is typed
        gateway.task = None
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "answer, is_finished",
    [
        ("finished", True),
        ("Unfinished.", False),
        ("<think>It ends in a comma.</think>unfinished", False),
        ("", False),
        (None, False),
        ("I cannot tell.", False),
    ],
)
def test_only_a_clear_answer_ends_a_request_sooner(
    answer: str | None, is_finished: bool
) -> None:
    async def run() -> None:
        reply = {"choices": [{"message": {"content": answer}}]}
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
        async with httpx.AsyncClient(transport=transport) as http:
            finished = await router.sounds_finished(http, "http://x/v1", "m", FIRST)
        assert finished is is_finished

    asyncio.run(run())


def test_a_request_in_parts_during_a_task_is_read_as_one() -> None:
    """Each pause sent the words off alone, and the step model passed over every half."""
    words = TaskSpeech()
    record_transcript(words, "等会儿弄完这个页面。")
    words.observe()
    assert words.remember("retain none")
    record_transcript(words, "你再把标题也读给我听。", goes_on=True)
    words.observe()
    assert words.shown == ["等会儿弄完这个页面。你再把标题也读给我听。"]
    assert not words.remember('retain ["等会儿弄完这个页面。你再把标题也读给我听。"]')
    assert words.corrections == ["等会儿弄完这个页面。你再把标题也读给我听。"]
    # What was taken does not come back, and words after a silence stand alone.
    record_transcript(words, "就这样。", goes_on=True)
    words.observe()
    assert words.shown == ["就这样。"]
    assert words.remember("retain none")
    record_transcript(words, "晚上吃什么？")
    words.observe()
    assert words.shown == ["晚上吃什么？"]


def test_talk_that_was_passed_over_does_not_come_back_with_a_request() -> None:
    """The reply quotes only the new words, so only they are kept and shown."""
    words = TaskSpeech()
    record_transcript(words, "妈，苹果不要再寄了。")
    words.observe()
    assert words.remember("retain none")
    record_transcript(words, "把标题也读给我听。", goes_on=True)
    words.observe()
    assert words.shown == ["妈，苹果不要再寄了。把标题也读给我听。"]
    assert not words.remember('retain ["把标题也读给我听。"]')
    assert words.corrections == ["把标题也读给我听。"]
    assert words.verdict == (["把标题也读给我听。"], [])


def test_words_said_again_after_a_pause_are_kept() -> None:
    """As one overlap these would say the opposite: no apples in place of pears."""
    words = TaskSpeech()
    record_transcript(words, "不要苹果。")
    record_transcript(words, "苹果换成梨。", goes_on=True)
    words.observe()
    assert words.shown == ["不要苹果。苹果换成梨。"]
    assert words.remember("retain none")
    record_transcript(words, "梨要两个。", goes_on=True)
    words.observe()
    assert words.shown == ["不要苹果。苹果换成梨。梨要两个。"]


def test_the_bar_keeps_the_words_of_a_long_speech_during_a_task(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    async def run() -> None:
        gateway, events, bar = await listen(monkeypatch)
        gateway.task_words = ["Read the page."]
        gateway.clients.add(AsyncMock())
        gateway.executor = gateway.make_executor(False, AsyncMock())
        words = gateway.executor.may_act.speech = TaskSpeech()
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        said = iter(("第一段。", "第二段。", "第三段。", "第四段。"))

        async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            return "在说" if sample == "partial_asr_ms" else next(said)

        monkeypatch.setattr(gateway, "transcribe", transcribe)
        await say(gateway, 5)
        await asyncio.sleep(0.05)
        await gateway.on_mic(LOUD)
        assert bar.live == "第一段。"
        await say(gateway, 7)
        await asyncio.sleep(0.05)
        previews = [e["text"] for e in events if e["type"] == "speech_preview"]
        assert previews[-1] == "第一段。第二段。"
        assert words.pending == ["第一段。第二段。"]
        # A request that was taken is in the input box, and the bar begins anew.
        gateway.show_verdict({"accepted": ["第一段。"], "dismissed": []})
        await gateway.on_mic(LOUD)
        assert bar.live == ""
        await say(gateway, 5)
        await asyncio.sleep(0.05)
        await asyncio.sleep(speech.PASS_OVER_S)
        await gateway.on_mic(LOUD)
        assert bar.live == ""
        gateway.task.cancel()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_what_follows_a_request_at_once_is_the_rest_of_it(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    """The task began in a breath, and the router refused the second half as talk to someone else."""
    told = []
    monkeypatch.setattr(
        routing, "record_transcript", lambda *_, **how: told.append(how["is_rest"])
    )
    monkeypatch.setattr(speech, "REST_OF_REQUEST_S", speech.PASS_OVER_S)

    async def run() -> None:
        gateway, events, bar = await listen(monkeypatch)
        gateway.clients.add(AsyncMock())
        gateway.executor = gateway.make_executor(False, AsyncMock())
        gateway.executor.may_act.speech = TaskSpeech()
        said = iter(("打开推特。", "给所有回复点赞。", "喂，你到哪儿了？"))

        async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            return "在说" if sample == "partial_asr_ms" else next(said)

        async def begin(text: str, *_, **__) -> None:
            gateway.task_words = [text]
            gateway.task = asyncio.create_task(asyncio.Event().wait())
            gateway.begin_said()
            gateway.request_words, gateway.request_end = text, gateway.last_speech_end

        monkeypatch.setattr(gateway, "transcribe", transcribe)
        gateway.last_speech_end = time.perf_counter()
        await begin("打开推特。")
        next(said)
        await say(gateway, 5)
        await asyncio.sleep(0.05)
        shown = [e for e in events if e["type"] == "user_text" and not e["partial"]]
        assert shown[-1]["said"] == "打开推特。给所有回复点赞。"
        await asyncio.sleep(speech.PASS_OVER_S)
        await say(gateway, 5)
        await asyncio.sleep(0.05)
        assert told == [True, False]
        gateway.task.cancel()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_a_part_that_waits_for_its_answer_is_counted_once_with_the_next() -> None:
    words = TaskSpeech()
    record_transcript(words, "把标题读给我听。")
    words.observe()
    record_transcript(words, "再读一下价格。", goes_on=True)
    words.observe()
    whole = "把标题读给我听。再读一下价格。"
    assert words.shown == [whole]
    assert words.shown_requests == [(whole, False)]


def test_a_request_after_talk_is_remembered_without_the_talk() -> None:
    """The session keeps what the reply took, and the joined line matched none of it."""
    words = TaskSpeech()
    record_transcript(words, "晚上吃什么。")
    words.observe()
    words.remember("retain none\n")
    words.shown_requests.clear()
    record_transcript(words, "把标题读出来。", goes_on=True)
    words.observe()
    record_transcript(words, "再读价格。", goes_on=True)
    words.observe()
    words.remember('retain ["把标题读出来。再读价格。"]\n')
    assert words.corrections == ["把标题读出来。再读价格。"]
    assert words.verdict == (words.corrections, [])
    assert words.shown_requests == [("把标题读出来。再读价格。", False)]


@pytest.mark.parametrize("words", ["停", "等一下", "Stop."])
def test_a_stop_right_after_a_request_is_not_the_rest_of_it(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]], words: str
) -> None:
    async def run() -> None:
        gateway, _, _ = await listen(monkeypatch)
        gateway.clients.add(AsyncMock())
        gateway.executor = gateway.make_executor(False, AsyncMock())
        speech_of_task = gateway.executor.may_act.speech = TaskSpeech()
        monkeypatch.setattr(gateway, "transcribe", AsyncMock(return_value=words))
        gateway.last_speech_end = time.perf_counter()
        gateway.task_words = ["打开推特。"]
        task = gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.request_end = gateway.last_speech_end
        await gateway.on_mic(LOUD)
        assert gateway.hearing.is_rest
        await say(gateway, 4)
        await asyncio.sleep(0.2)
        assert task.cancelled()
        assert not speech_of_task.pending and not speech_of_task.corrections
        gateway.begin_task.assert_not_awaited()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_words_spoken_after_a_typed_request_are_not_joined_with_it() -> None:
    words = TaskSpeech()
    words.pending.append("跳过第三条")
    words.pending_typed_requests.add(0)
    words.observe()
    record_transcript(words, "再读第四条。", goes_on=True)
    words.observe()
    assert words.shown == ["跳过第三条", "再读第四条。"]
    assert words.shown_requests == [("跳过第三条", True), ("再读第四条。", False)]


def test_words_right_after_an_accepted_change_are_not_the_rest_of_the_request(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]]
) -> None:
    async def run() -> None:
        gateway, _, _ = await listen(monkeypatch)
        gateway.clients.add(AsyncMock())
        gateway.executor = gateway.make_executor(False, AsyncMock())
        gateway.executor.may_act.speech = TaskSpeech()
        gateway.task_words = ["打开推特。"]
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.last_speech_end = time.perf_counter()
        gateway.show_verdict({"accepted": ["只点前三条。"], "dismissed": []})
        await gateway.on_mic(LOUD)
        assert not gateway.hearing.is_rest
        gateway.task.cancel()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


def test_english_sentences_passed_over_keep_their_spaces() -> None:
    words = TaskSpeech()
    record_transcript(words, "I talk to my mom. She asks about dinner.")
    words.observe()
    words.remember("retain none\n")
    record_transcript(words, "Read the title.", goes_on=True)
    words.observe()
    assert words.shown == ["I talk to my mom. She asks about dinner. Read the title."]


def test_a_change_after_talk_passed_over_twice_is_kept_alone() -> None:
    """The model sees the talk before, but a quote of the last words brings none of it back."""
    words = TaskSpeech()
    for talk in ("我妈刚才来电话了。", "她问我几点回家。"):
        record_transcript(words, talk, goes_on=True)
        words.observe()
        words.remember("retain none\n")
    record_transcript(words, "苹果不要加了。", goes_on=True)
    words.observe()
    assert words.shown == ["我妈刚才来电话了。她问我几点回家。苹果不要加了。"]
    words.remember('retain ["苹果不要加了。"]\n')
    assert words.corrections == ["苹果不要加了。"]


def test_each_word_before_a_part_is_shown_once() -> None:
    """A part led by the audio of the one before lost the words before both, and words judged together came twice."""

    async def run() -> None:
        gateway = Gateway()
        part = partial(
            speech.Heard,
            progress=None,
            confirmation_id=0,
            question_id=0,
            conversation_generation=0,
            lead=0,
            caption="",
            before=None,
            goes_on=True,
        )
        first = part(text="我看了一下，")
        second = part(text="那个苹果，")
        led = part(text="那个苹果，不要加了。", lead=4096)
        gateway.said, gateway.routed = [first, second, led], led
        shown = gateway.transcript(led.text, False)
        assert shown["said"] == "我看了一下，那个苹果，不要加了。"
        assert gateway.said_before(led) == "我看了一下，那个苹果，"

        after = part(text="不要加了。", before=second)
        gateway.said, gateway.routed = [first, second, after], after
        shown = gateway.transcript(f"{second.text} {after.text}", False)
        assert shown["said"] == "我看了一下，那个苹果， 不要加了。"
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("is_observed", [True, False])
def test_talk_after_the_rest_of_a_request_is_not_kept_with_it(
    monkeypatch: pytest.MonkeyPatch, heard: list[tuple[str, float]], is_observed: bool
) -> None:
    """Both were in one line, so a quote of the first half took the talk as well."""
    rest, talk = "给所有回复点赞。", "喂，你到哪儿了？"

    async def run() -> None:
        gateway, _, _ = await listen(monkeypatch)
        gateway.clients.add(AsyncMock())
        gateway.executor = gateway.make_executor(False, AsyncMock())
        words = gateway.executor.may_act.speech = TaskSpeech()
        said = iter((rest, talk))

        async def transcribe(pcm: bytes, sample: str = "asr_ms") -> str:
            return "在说" if sample == "partial_asr_ms" else next(said)

        monkeypatch.setattr(gateway, "transcribe", transcribe)
        gateway.task_words = ["打开推特。"]
        gateway.task = asyncio.create_task(asyncio.Event().wait())
        gateway.request_words = "打开推特。"
        gateway.request_end = gateway.last_speech_end = time.perf_counter()
        await say(gateway, 5)
        assert gateway.said[-1].is_rest
        await asyncio.sleep(0.05)
        if is_observed:
            words.observe()
        else:
            pass
        await say(gateway, 5)
        assert gateway.said[-1].goes_on and not gateway.said[-1].is_rest
        await asyncio.sleep(0.05)
        prompt = words.observe()
        assert REST_RULE.format(words=f'"{rest}"') in prompt
        assert words.shown == [rest + talk]
        words.remember('retain ["点赞"]')
        assert words.corrections == [rest]
        assert words.verdict == ([rest], [talk])
        gateway.task.cancel()
        await gateway.stop("shutdown")
        await gateway.http.aclose()

    asyncio.run(run())


@pytest.mark.parametrize(
    "quote, kept",
    [
        ("她问我几点回家", "她问我几点回家。"),
        ("几点回家。苹果不要加了", "她问我几点回家。苹果不要加了。"),
    ],
)
def test_a_quote_brings_back_only_the_parts_that_it_is_from(
    quote: str, kept: str
) -> None:
    words = TaskSpeech()
    for talk in ("我妈刚才来电话了。", "她问我几点回家。"):
        record_transcript(words, talk, goes_on=True)
        words.observe()
        words.remember("retain none\n")
    record_transcript(words, "苹果不要加了。", goes_on=True)
    words.observe()
    words.remember(f'retain ["{quote}"]')
    assert words.corrections == [kept]


def test_a_pause_inside_a_sentence_does_not_cut_it() -> None:
    words = TaskSpeech()
    for part in ("把第三个，", "嗯，第三个换成", "蓝色的。", "中午吃什么？"):
        record_transcript(words, part, goes_on=True)
    words.observe()
    words.remember('retain ["换成蓝色"]')
    assert words.corrections == ["把第三个，嗯，第三个换成蓝色的。"]
    assert words.verdict[1] == ["中午吃什么？"]
