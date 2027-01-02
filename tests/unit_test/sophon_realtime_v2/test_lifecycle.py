# SPDX-License-Identifier: Apache-2.0
"""Every response of a Sophon-Realtime v2 session ends with a terminal event: a say as a reply does, when the user stops it, the client cancels it or the talker fails; a call closes its response however soon the result comes; input_audio_buffer.clear drops the turn not yet taken."""

import asyncio

import numpy as np
import pytest

from sglang_omni.models.sophon_realtime_v2.backend import Piece
from sglang_omni.models.sophon_realtime_v2.config import SophonV2Options
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.reply import Voice
from sglang_omni.models.sophon_realtime_v2.session import (
    SophonV2Session,
    session_capabilities,
)
from sglang_omni.serve.realtime.output import (
    FunctionCallFinished,
    PlaybackControl,
    ResponseFinished,
    ResponseStarted,
    TextDelta,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.types import RuntimeLimits, Unit

UNIT_SAMPLES = 320
WAIT_S = 10.0
SAY = "Submit the form now? Please confirm or cancel."
WEATHER = {
    "type": "function",
    "name": "get_weather",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    },
}


class Brain:
    """Speech comes at once, seconds of it: it is sent long before it has played."""

    def __init__(
        self,
        reply: str = "Hello there, nice to meet you.",
        seconds: float = 3.0,
        fail_after: int | None = None,
    ) -> None:
        self.reply = reply
        self.seconds = seconds
        self.fail_after = fail_after
        self.segments = 0

    async def turn_probabilities(self, samples, language, assistant_said, version):
        return [0.95, 0.03, 0.01, 0.01]

    async def think(self, conversation, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(text="Easy.</think>")

    async def close_thought(self, conversation, thought):
        return ""

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(text=self.reply[len(said) :])
        yield Piece(is_end=True)

    async def say(self, text, voice, language):
        self.segments += 1
        if self.fail_after is not None and self.segments > self.fail_after:
            yield np.full(2400, 0.1, np.float32)
            raise RuntimeError("the talker failed")
        else:
            pass
        yield np.full(int(self.seconds * 24000), 0.1, np.float32)


class CallBrain(Brain):
    """The thinker calls get_weather and its result comes back at once."""

    async def think_with_tools(
        self, conversation, instructions, rounds, max_tokens, thinking=True
    ):
        if not rounds:
            yield Piece(text="Need live data.</think>")
            yield Piece(
                text="<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            yield Piece(text="It is sunny.</think>It is sunny.")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        if "called get_weather" in reasoning and "sunny" not in said:
            yield Piece(text="It's sunny in Melbourne.")
        else:
            pass
        yield Piece(is_end=True)


def units(samples: np.ndarray):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    for index in range(0, len(pcm), UNIT_SAMPLES):
        chunk = pcm[index : index + UNIT_SAMPLES]
        yield Unit(
            index=index // UNIT_SAMPLES,
            start_sample=index,
            pcm=chunk.tobytes(),
            real_samples=len(chunk),
        )


def voice(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * 16000)) / 16000
    return (0.1 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def quiet(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * 16000), np.float32)


class Harness:
    def __init__(self, brain: Brain, tools: list[dict] | None = None) -> None:
        self.events: list = []
        self.controls: list[PlaybackControl] = []
        self.session = SophonV2Session(brain, SophonV2Options(), SophonV2Prompts())
        self.session.set_playback_control_sink(self.controls.append)
        self.config: dict = {"instructions": "You are Ada."}
        if tools is not None:
            self.config["tools"] = tools
        else:
            pass

    async def emit(self, event, unit=None) -> None:
        self.events.append(event)

    async def open(self) -> None:
        await self.session.open("s", self.config, self.emit)

    async def stream(self, samples: np.ndarray) -> None:
        for unit in units(samples):
            await self.session.process(unit)
            await asyncio.sleep(0.02)

    async def finished(self, count: int = 1) -> list[ResponseFinished]:
        async def wait() -> None:
            while len(self.of(ResponseFinished)) < count:
                await asyncio.sleep(0.02)

        await asyncio.wait_for(wait(), WAIT_S)
        return self.of(ResponseFinished)

    def of(self, kind) -> list:
        return [event for event in self.events if isinstance(event, kind)]


def test_response_cancel_stops_a_say() -> None:
    async def run():
        harness = Harness(Brain())
        await harness.open()
        await harness.session.say(SAY)
        await asyncio.sleep(0.3)
        await harness.session.cancel()
        finished = await harness.finished()
        await harness.session.close()
        return harness, finished

    harness, finished = asyncio.run(run())
    assert (
        finished[0].status == "cancelled" and finished[0].reason == "client_cancelled"
    )
    assert harness.controls == [PlaybackControl(finished[0].response_id, "interrupt")]


def test_a_talker_failure_ends_a_say_with_a_terminal_event() -> None:
    async def run():
        harness = Harness(Brain(fail_after=0))
        await harness.open()
        await harness.session.say(SAY)
        finished = await harness.finished()
        await harness.session.close()
        return finished

    finished = asyncio.run(run())
    assert finished[0].status == "failed" and finished[0].reason == "error"


def test_the_user_stops_a_say_while_its_sent_audio_still_plays() -> None:
    async def run():
        harness = Harness(Brain(seconds=4.0))
        await harness.open()
        await harness.session.say(SAY)
        # All of its audio is sent at once; it plays for seconds more.
        await asyncio.sleep(0.5)
        assert not harness.of(ResponseFinished)
        await harness.stream(voice(0.6))
        finished = await harness.finished()
        await harness.session.close()
        return harness, finished

    harness, finished = asyncio.run(run())
    assert finished[0].status == "cancelled" and finished[0].reason == "barge_in"
    assert harness.controls == [PlaybackControl(finished[0].response_id, "interrupt")]


def test_a_wait_on_the_voice_ends_when_the_talker_fails() -> None:
    """The reply paces itself on what the voice has still to say: once the talker has failed, that wait raises its failure instead of waiting for speech that never comes."""

    async def run():
        async def sink(samples) -> None:
            pass

        voice = Voice(Brain(fail_after=0), "chelsie", "en", sink)
        voice.add(
            "A sentence long enough to be seconds of speech, on and on and on and on and on.",
            is_first=True,
        )

        async def pace() -> None:
            while voice.ahead() > 1.2:
                await asyncio.sleep(0.02)

        with pytest.raises(RuntimeError, match="the talker failed"):
            await asyncio.wait_for(pace(), WAIT_S)
        await voice.cancel()

    asyncio.run(run())


def test_a_talker_failure_while_a_reply_waits_for_its_speech_ends_the_reply() -> None:
    async def run():
        brain = Brain(
            # The talker fails early in a long segment: the speech still owed stays above the lead.
            reply="First, a short sentence to begin with. "
            + "Then a sentence long enough to keep the reply waiting for its speech to play, on and on and on and on and on and on and on.",
            seconds=2.0,
            fail_after=1,
        )
        harness = Harness(brain)
        await harness.open()
        await harness.stream(np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        finished = await harness.finished()
        await harness.session.close()
        return finished

    finished = asyncio.run(run())
    assert finished[0].status == "failed" and finished[0].reason == "error"


def test_a_call_closes_its_response_even_when_its_result_comes_at_once() -> None:
    async def run():
        harness = Harness(CallBrain(reply="", seconds=0.2), tools=[WEATHER])
        await harness.open()

        async def answer() -> None:
            while not harness.of(FunctionCallFinished):
                await asyncio.sleep(0.005)
            call = harness.of(FunctionCallFinished)[0]
            await harness.session.answer_call(call.call_id, "sunny, 24 degrees")

        answering = asyncio.create_task(answer())
        await harness.stream(np.concatenate([quiet(0.3), voice(1.0), quiet(0.8)]))
        finished = await harness.finished(2)
        await answering
        await harness.session.close()
        return harness, finished

    harness, finished = asyncio.run(run())
    call = harness.of(FunctionCallFinished)[0]
    answer = [event for event in harness.of(TextDelta) if "sunny" in event.text]
    assert finished[0].response_id == call.response_id
    assert finished[0].reason == "function_call"
    assert answer and all(
        event.response_id == finished[1].response_id for event in answer
    )
    assert finished[1].response_id != call.response_id


def test_clearing_the_input_drops_the_turn_not_yet_taken() -> None:
    async def run():
        harness = Harness(Brain())
        await harness.open()
        await harness.stream(np.concatenate([quiet(0.3), voice(1.0)]))
        cleared = await harness.session.clear()
        await harness.stream(quiet(1.5))
        await harness.session.close()
        return harness, cleared

    harness, cleared = asyncio.run(run())
    # Every sample was reported consumed as it was heard: clear has none left to report.
    assert cleared == 0
    assert not harness.of(ResponseStarted)
    assert harness.session.policy.uncommitted_samples() == 0


def test_the_runtime_interrupts_a_stopped_say_when_the_client_asks_for_control() -> (
    None
):
    """Through the session runtime, with the deployment's own capabilities: the client asks for priority output control, and a say stopped while it plays interrupts its queued audio."""

    async def run():
        session = SophonV2Session(
            Brain(seconds=4.0), SophonV2Options(), SophonV2Prompts()
        )
        runtime = SessionRuntime(
            "sophon-realtime-v2",
            session_capabilities(SophonV2Options(), ("chelsie",), False),
            lambda: session,
            RuntimeLimits(),
        )
        runtime.start()
        try:
            await runtime.update({"sglang": {"priority_output_control": True}}, "open")
            await runtime.say(SAY)
            await asyncio.sleep(0.5)
            pcm = (voice(0.6) * 32767).astype("<i2")
            for sequence, index in enumerate(range(0, len(pcm), UNIT_SAMPLES)):
                await runtime.append(
                    pcm[index : index + UNIT_SAMPLES].tobytes(),
                    sequence,
                    None,
                    f"append-{sequence}",
                )
                await asyncio.sleep(0.02)

            async def interrupted() -> list[PlaybackControl]:
                while True:
                    controls = [
                        envelope.event
                        for envelope in runtime.output_buffer.priority_envelopes
                        if isinstance(envelope.event, PlaybackControl)
                    ]
                    if controls:
                        return controls
                    else:
                        await asyncio.sleep(0.02)

            return session.session_id, await asyncio.wait_for(interrupted(), WAIT_S)
        finally:
            await asyncio.wait_for(runtime.close("client_closed"), WAIT_S)

    session_id, controls = asyncio.run(run())
    assert controls == [PlaybackControl(f"resp-{session_id}-1", "interrupt")]


def test_the_runtime_takes_audio_again_after_the_input_is_cleared() -> None:
    """Through the session runtime: the user speaks, the client clears the input buffer and appends again; the session stays open."""

    async def run():
        session = SophonV2Session(Brain(), SophonV2Options(), SophonV2Prompts())
        runtime = SessionRuntime(
            "sophon-realtime-v2",
            session_capabilities(SophonV2Options(), ("chelsie",), False),
            lambda: session,
            RuntimeLimits(),
        )
        runtime.start()
        sequence = 0

        async def append(samples: np.ndarray) -> None:
            nonlocal sequence
            pcm = (samples * 32767).astype("<i2")
            for index in range(0, len(pcm), UNIT_SAMPLES):
                await runtime.append(
                    pcm[index : index + UNIT_SAMPLES].tobytes(),
                    sequence,
                    None,
                    f"append-{sequence}",
                )
                sequence += 1
                await asyncio.sleep(0.02)

        try:
            await runtime.update({}, "open")
            await append(np.concatenate([quiet(0.3), voice(1.0)]))
            await runtime.clear("clear-1")
            await append(np.concatenate([voice(0.5), quiet(0.5)]))
            return (
                runtime.close_reason,
                runtime.accepted_samples,
                (runtime.consumed_samples + runtime.discarded_samples),
            )
        finally:
            await asyncio.wait_for(runtime.close("client_closed"), WAIT_S)

    close_reason, accepted, accounted = asyncio.run(run())
    assert close_reason is None
    assert accounted <= accepted


class TaskBrain(Brain):
    """The turn question never finds the user finished; the thinker has its call ready at once."""

    def __init__(self, call: str) -> None:
        super().__init__()
        self.call = call

    async def turn_probabilities(self, samples, language, assistant_said, version):
        return [0.01, 0.01, 0.01, 0.97]

    async def think_with_tools(
        self, conversation, instructions, rounds, max_tokens, thinking=True
    ):
        if not rounds:
            yield Piece(text=f"<tool_call>\n{self.call}\n</tool_call>")
        else:
            yield Piece(text="</think>")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        yield Piece(is_end=True)


TASK = {
    "type": "function",
    "name": "computer_task",
    "parameters": {
        "type": "object",
        "properties": {"instruction": {"type": "string"}},
        "required": ["instruction"],
    },
}
STOP = {"type": "function", "name": "stop_task"}
TASK_CALL = "<function=computer_task>\n<parameter=instruction>\nFill in the form\n</parameter>\n</function>"
STOP_CALL = "<function=stop_task>\n</function>"


def calls_while_the_user_pauses(call: str) -> tuple[int, int]:
    """The user pauses 0.4 s twice inside a sentence the turn question calls unfinished: the calls sent before the sentence ends, and after it."""

    async def run():
        harness = Harness(TaskBrain(call), tools=[TASK, STOP])
        await harness.open()
        for _ in range(2):
            await harness.stream(np.concatenate([voice(0.8), quiet(0.4)]))
        await harness.stream(voice(0.8))
        before = len(harness.of(FunctionCallFinished))
        await harness.stream(quiet(2.0))
        after = len(harness.of(FunctionCallFinished))
        await harness.session.close()
        return before, after

    return asyncio.run(run())


def test_a_pause_inside_a_sentence_does_not_send_half_a_task() -> None:
    before, after = calls_while_the_user_pauses(TASK_CALL)
    assert before == 0
    # The whole sentence gets its call once the turn is taken.
    assert after == 1


def test_a_command_without_arguments_takes_the_turn_at_a_pause() -> None:
    before, after = calls_while_the_user_pauses(STOP_CALL)
    assert before >= 1


def test_a_task_after_a_command_still_waits_for_the_end_of_the_turn() -> None:
    """The user pauses inside a sentence the turn question calls unfinished, and the thinker has written stop_task and then computer_task: the command goes out at the pause, the task only once silence has ended the turn."""

    async def run():
        both = f"{STOP_CALL}\n</tool_call>\n<tool_call>\n{TASK_CALL}"
        harness = Harness(TaskBrain(both), tools=[TASK, STOP])
        await harness.open()
        answered: set[str] = set()

        async def answer() -> None:
            while True:
                for event in harness.of(FunctionCallFinished):
                    if event.call_id not in answered:
                        answered.add(event.call_id)
                        await harness.session.answer_call(event.call_id, "ok")
                    else:
                        pass
                await asyncio.sleep(0.02)

        answering = asyncio.create_task(answer())
        await harness.stream(np.concatenate([voice(0.8), quiet(0.6)]))
        at_the_pause = [event.name for event in harness.of(FunctionCallFinished)]
        await harness.stream(quiet(2.0))
        at_the_end = [event.name for event in harness.of(FunctionCallFinished)]
        answering.cancel()
        await harness.session.close()
        return at_the_pause, at_the_end

    at_the_pause, at_the_end = asyncio.run(run())
    assert at_the_pause == ["stop_task"]
    assert at_the_end == ["stop_task", "computer_task"]


class HeldClauseBrain(Brain):
    """The speaker's first clause is a conclusion, held for the thought; the thinker calls get_weather meanwhile and goes on only once it has the result."""

    async def think_with_tools(
        self, conversation, instructions, rounds, max_tokens, thinking=True
    ):
        if not rounds:
            await asyncio.sleep(0.3)
            yield Piece(
                text="<tool_call>\n<function=get_weather>\n<parameter=city>\nMelbourne\n</parameter>\n</function>\n</tool_call>"
            )
        else:
            yield Piece(text="It is sunny.</think>It is sunny.")

    async def write(self, conversation, reasoning, said, max_tokens):
        await asyncio.sleep(0.05)
        if "sunny" not in said:
            yield Piece(text="So the answer is that it is sunny.")
        else:
            pass
        yield Piece(is_end=True)


def test_a_call_made_while_a_clause_is_held_closes_its_response() -> None:
    async def run():
        harness = Harness(HeldClauseBrain(reply="", seconds=0.2), tools=[WEATHER])
        await harness.open()
        await harness.stream(np.concatenate([quiet(0.3), voice(1.0), quiet(1.2)]))
        call = harness.of(FunctionCallFinished)[0]
        # A client that waits for the response's end before it answers the call: it comes long before the tool's timeout.
        finished = await asyncio.wait_for(harness.finished(), 3)
        await harness.session.answer_call(call.call_id, "sunny, 24 degrees")
        finished = await harness.finished(2)
        await harness.session.close()
        return call, finished

    call, finished = asyncio.run(run())
    assert finished[0].response_id == call.response_id
    assert finished[0].reason == "function_call"
    # The answer is a new response.
    assert finished[1].response_id != call.response_id


class SlowQuestionBrain(TaskBrain):
    """The turn question finds the user finished, but answers only after the command has taken the turn."""

    async def turn_probabilities(self, samples, language, assistant_said, version):
        await asyncio.sleep(0.5)
        return [0.9, 0.05, 0.03, 0.02]


def test_a_task_after_a_command_goes_out_once_the_turn_question_finds_the_user_finished() -> (
    None
):
    async def run():
        both = f"{STOP_CALL}\n</tool_call>\n<tool_call>\n{TASK_CALL}"
        harness = Harness(SlowQuestionBrain(both), tools=[TASK, STOP])
        await harness.open()
        answered: set[str] = set()

        async def answer() -> None:
            while True:
                for event in harness.of(FunctionCallFinished):
                    if event.call_id not in answered:
                        answered.add(event.call_id)
                        await harness.session.answer_call(event.call_id, "ok")
                    else:
                        pass
                await asyncio.sleep(0.02)

        answering = asyncio.create_task(answer())
        # 1.2 s of silence: less than the fallback, more than the turn question takes.
        await harness.stream(np.concatenate([voice(0.8), quiet(1.2)]))
        names = [event.name for event in harness.of(FunctionCallFinished)]
        answering.cancel()
        await harness.session.close()
        return names

    assert asyncio.run(run()) == ["stop_task", "computer_task"]
