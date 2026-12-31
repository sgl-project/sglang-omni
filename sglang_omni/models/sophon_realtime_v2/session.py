# SPDX-License-Identifier: Apache-2.0
"""A Sophon-Realtime v2 session on /v1/realtime: the turn policy listens to every 20 ms of the user's side, the model answers the turn question at pauses, and each reply thinks while it speaks."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass, replace

import numpy as np

from sglang_omni.models.sophon_realtime.turn_question import (
    BACKCHANNEL,
    FINISHED,
    SIDE_TALK,
)
from sglang_omni.models.sophon_realtime_v2.backend import (
    INPUT_SAMPLE_RATE_HZ,
    SPEECH_SAMPLE_RATE_HZ,
    Brain,
    Conversation,
    Exchange,
)
from sglang_omni.models.sophon_realtime_v2.config import (
    ENGINE_OPTION_NAMES,
    SophonV2Options,
    engine_options,
)
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.reply import (
    CJK,
    Reply,
    ReplyResult,
    Voice,
    language_of,
    sentences,
)
from sglang_omni.models.sophon_realtime_v2.tools import (
    DIRECT_TOOLS,
    TOOL_WAIT_S,
    chat_tools,
)
from sglang_omni.models.sophon_realtime_v2.turn import Action, Record, TurnPolicy
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    FunctionCallFinished,
    PlaybackControl,
    ResponseFinished,
    ResponseStarted,
    ResponseStatus,
    SpeechStarted,
    TextDelta,
    TextFinished,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    Capabilities,
    InteractionAdapter,
    OutputSink,
    PlaybackControlSink,
    Unit,
)

logger = logging.getLogger(__name__)

# Past exchanges kept for the next replies
MAX_HISTORY = 8
# A camera frame or picture is shown with what the user says within this many seconds of it
IMAGE_TTL_S = 10.0
# An utterance this long gets the session's long_hold before the reply's first sound
LONG_UTTERANCE_S = 6.0
# The longest a verbatim text waits for the reply that is speaking
SAY_WAIT_S = 30.0
# The turn policy listens in 20 ms frames
UNIT_MS = 20
# A call the thinker decided on takes the turn once the user has been quiet this long. A call that takes no arguments (a command such as "stop", which the turn question may take for a pause) takes it whatever the turn question says; any other call only if the turn question gave this quiet at least CALL_MIN_FINISHED, so a pause in the middle of a sentence does not send half a task.
CALL_QUIET_MS = 300.0
CALL_MIN_FINISHED = 0.2
CALL_QUIET_POLL_S = 0.02


def session_capabilities(
    options: SophonV2Options, voices: tuple[str, ...], sees_pictures: bool
) -> Capabilities:
    """What a v2 session offers on /v1/realtime."""
    return Capabilities(
        interaction="native",
        input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
        output_sample_rate_hz=SPEECH_SAMPLE_RATE_HZ,
        output_modalities=("audio", "text"),
        max_granted_modalities=2,
        native_unit_ms=UNIT_MS,
        tail_policy="pad",
        input_modalities=("audio", "image") if sees_pictures else ("audio",),
        voices=voices,
        supports_instruction_updates=True,
        function_names=tuple(options.tool_names),
        supports_cancel=True,
        # A stopped reply or say interrupts the audio the client has queued (session.sglang.priority_output_control).
        supports_priority_output_control=True,
        engine_options=ENGINE_OPTION_NAMES,
    )


@dataclass
class Response:
    """One response of a reply: a reply that calls a tool goes on in a new response after the call."""

    response_id: str
    text_start: int = 0
    is_started: bool = False
    has_audio: bool = False
    calls: int = 0

    @property
    def item_id(self) -> str:
        return self.response_id + "-item"


def question_language(language: str, said: str, fixed: str = "auto") -> str:
    """The turn question is asked in the fixed language when one is set, else in the conversation's: that of what the assistant said last, else the session's."""
    if fixed in ("en", "zh"):
        return fixed
    elif said:
        return "zh" if CJK.search(said) else "en"
    elif language in ("en", "zh"):
        return language
    else:
        return "en"


class SophonV2Session(InteractionAdapter):
    """One full-duplex session: turn-taking by the model's own turn question, replies that think while they speak, barge-in and a multi-turn history."""

    def __init__(
        self, brain: Brain, options: SophonV2Options, prompts: SophonV2Prompts
    ) -> None:
        self.brain = brain
        self.options = options
        self.prompts = prompts
        self.emit: OutputSink | None = None
        self.playback_control: PlaybackControlSink | None = None
        self.session_id = ""
        self.instructions = ""
        self.thinker_instructions = ""
        self.voice = options.voice
        self.policy = TurnPolicy(options.turn_config())
        self.history: list[Exchange] = []
        self.last_said = ""
        self.replies = 0
        self.tasks: set[asyncio.Task[None]] = set()
        self.input_ms = 0.0
        # The newest picture and the input time it came at
        self.image: bytes | None = None
        self.image_ms = 0.0
        self.tools: list[dict[str, object]] = []
        # This session's engine options (session.sglang.engine)
        self.engine: dict[str, object] = {}
        # Calls waiting for the client's result, by call id
        self.calls: dict[str, asyncio.Future[str]] = {}
        # Notes the model reads with its next replies (sglang.note), and the lead-ins the session has heard (fill_once)
        self.fillers_heard: set[str] = set()
        # Verbatim texts (sglang.say) are said one at a time; the user's voice stops the one being said and those queued
        self.say_lock = asyncio.Lock()
        self.say_generation = 0
        self.saying: asyncio.Task[None] | None = None
        # The id of the say's response while it is open
        self.say_response: str | None = None
        # Why the say being said was stopped
        self.say_why = "barge_in"
        # When the audio sent so far ends at the listener
        self.audio_end = 0.0
        # note (BKtensor): close does not wait for the reply tasks to notice; once closed, nothing starts.
        self.is_closed = False

    def set_playback_control_sink(self, sink: PlaybackControlSink | None) -> None:
        self.playback_control = sink

    async def open(
        self, session_id: str, config: SessionConfiguration, emit: OutputSink
    ) -> None:
        self.emit = emit
        self.session_id = session_id
        self.apply(config)

    async def update(self, config: SessionConfiguration) -> None:
        self.apply(config)

    def apply(self, config: SessionConfiguration) -> None:
        instructions = config.get("instructions") or ""
        self.instructions = self.prompts.speaker_with(instructions)
        self.thinker_instructions = self.prompts.thinker_with(instructions)
        self.voice = config.get("sglang", {}).get("voice") or self.voice
        self.engine = engine_options(
            config.get("sglang", {}).get("engine"), self.engine
        )
        self.policy.c.fallback = float(
            self.engine.get("fallback", self.options.fallback)
        )
        self.policy.c.vad_k = float(self.engine.get("vad_k", self.policy.c.vad_k))
        if "tools" in config:
            self.tools = [dict(tool) for tool in config.get("tools") or []]
        else:
            pass

    def spawn(self, coroutine) -> asyncio.Task[None]:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def process(self, unit: Unit) -> int:
        if not self.is_closed:
            pcm = np.frombuffer(unit.pcm, dtype="<i2")[: unit.real_samples]
            self.input_ms += unit.real_samples * 1000 / INPUT_SAMPLE_RATE_HZ
            if unit.images:
                self.image = unit.images[-1]
                self.image_ms = self.input_ms
            else:
                pass
            await self.carry_out(self.policy.feed(pcm.astype(np.float32) / 32768.0))
        else:
            pass
        return unit.real_samples

    async def carry_out(self, actions: list[Action]) -> None:
        assert self.emit is not None
        for action in actions:
            kind = action[0]
            if kind == "speech_started":
                await self.emit(
                    SpeechStarted(
                        f"item-{self.session_id}-user-{uuid.uuid4().hex[:8]}",
                        self.input_ms,
                    )
                )
            elif kind == "long_voice":
                # The user has spoken over a verbatim say for barge_ms: it stops, and those queued are dropped.
                self.stop_saying()
            elif kind == "start":
                record = action[1]
                frames = record.pop("frames0")
                user = np.concatenate(frames) if frames else np.zeros(0, np.float32)
                self.begin(record, user, said="")
            elif kind == "stop":
                record, why = action[1], action[2]
                task = record.get("task")
                if isinstance(task, asyncio.Task) and not task.done():
                    record["why"] = why
                    task.cancel()
                else:
                    pass
                if self.playback_control is not None and record.get("is_started"):
                    # The client may still be playing audio of the stopped reply.
                    self.playback_control(
                        PlaybackControl(str(record["response_id"]), "interrupt")
                    )
                else:
                    pass
            elif kind == "ask":
                threshold, gen, frames = action[1], action[2], action[3]
                self.spawn(self.ask(threshold, gen, frames))
            elif kind == "release":
                event = action[1].get("released_event")
                if isinstance(event, asyncio.Event):
                    event.set()
                else:
                    pass
            elif kind == "ask_side":
                gen, frames, said = action[1], action[2], action[3]
                self.spawn(self.ask_side(gen, frames, said))
            elif kind == "resume":
                record, cut = action[1], action[2]
                cut_record = cut["r"]
                if self.history and self.history[-1].user is cut_record.get("user"):
                    self.history.pop()
                else:
                    pass
                self.begin(record, cut_record.get("user"), said=record["resume_said"])
                logger.info(f"{self.session_id}: side talk over a reply -> it goes on")
            else:
                # drop_short only matters to the log.
                pass

    async def ask(self, threshold: float, gen: int, frames: list[np.ndarray]) -> None:
        probabilities = await self.turn_probabilities(frames, self.last_said)
        if probabilities is None:
            actions = self.policy.answer(None, 0.0, threshold, gen)
        else:
            actions = self.policy.answer(
                probabilities[FINISHED],
                probabilities[BACKCHANNEL],
                threshold,
                gen,
                ps=probabilities[SIDE_TALK] if len(probabilities) > SIDE_TALK else 0.0,
                answered_before=bool(self.history),
            )
        if not self.is_closed:
            await self.carry_out(actions)
        else:
            pass

    async def ask_side(self, gen: int, frames: list[np.ndarray], said: str) -> None:
        probabilities = await self.turn_probabilities(frames, said or self.last_said)
        if probabilities is None or len(probabilities) <= SIDE_TALK:
            actions = self.policy.answer_side(None, 0.0, gen)
        else:
            actions = self.policy.answer_side(
                probabilities[FINISHED], probabilities[SIDE_TALK], gen
            )
        if not self.is_closed:
            await self.carry_out(actions)
        else:
            pass

    async def turn_probabilities(
        self, frames: list[np.ndarray], said: str
    ) -> list[float] | None:
        """P(option) in option order; None when the question failed, which the policy takes as no answer."""
        samples = np.concatenate(frames) if frames else np.zeros(0, np.float32)
        try:
            return await self.brain.turn_probabilities(
                samples,
                question_language(
                    self.options.language, said, self.options.turn_question_language
                ),
                said,
                self.options.turn_question_version,
            )
        except (RuntimeError, ValueError) as error:
            logger.warning(f"{self.session_id}: the turn question failed: {error!r}")
            return None

    def begin(self, record: Record, user: np.ndarray | None, said: str) -> None:
        if self.is_closed:
            return
        else:
            pass
        record["user"] = user
        if (
            self.image is not None
            and self.input_ms - self.image_ms < IMAGE_TTL_S * 1000
        ):
            record["image"] = self.image
        else:
            pass
        released = asyncio.Event()
        if record.get("released"):
            released.set()
        else:
            pass
        record["released_event"] = released
        record["task"] = self.spawn(self.run_reply(record, released, said))

    async def run_reply(
        self, record: Record, released: asyncio.Event, said: str
    ) -> None:
        assert self.emit is not None
        emit = self.emit
        self.replies += 1
        user = record.get("user")
        conversation = Conversation(
            instructions=self.instructions,
            thinker_instructions=self.thinker_instructions,
            history=list(self.history),
            user=user if user is not None else np.zeros(0, np.float32),
            image=record.get("image"),
            language=self.options.language,
            tools=chat_tools(self.tools),
        )
        response = Response(f"resp-{self.session_id}-{self.replies}")
        record["response_id"] = response.response_id
        said_before = len(said)

        async def start() -> None:
            await released.wait()
            # The turn was taken while a verbatim text is being said (a word too short to stop it): this reply opens once the say's response has ended, so two responses are never open at once.
            while self.say_response is not None and not self.is_closed:
                await asyncio.sleep(CALL_QUIET_POLL_S)
            long_hold = float(self.engine.get("long_hold", self.options.long_hold))
            user_seconds = len(user) / INPUT_SAMPLE_RATE_HZ if user is not None else 0.0
            if (
                long_hold > 0
                and not response.is_started
                and user_seconds >= LONG_UTTERANCE_S
            ):
                # After a long utterance the first sound waits: if the user goes on, the reply is withdrawn unheard.
                await asyncio.sleep(long_hold)
            else:
                pass
            if not response.is_started:
                response.is_started = True
                record["is_started"] = True
                await emit(ResponseStarted(response.response_id))
            else:
                pass

        async def finish(status: ResponseStatus, reason: str) -> None:
            text = reply.result.said[response.text_start :]
            await emit(TextFinished(response.response_id, response.item_id, text))
            if response.has_audio:
                await emit(AudioFinished(response.response_id, response.item_id))
            else:
                pass
            await emit(
                ResponseFinished(
                    response.response_id,
                    response.item_id,
                    text,
                    response.has_audio,
                    status,
                    reason,
                )
            )

        async def split() -> None:
            """A call closes the response; the answer comes as a new one."""
            nonlocal response
            if not response.is_started:
                return
            else:
                pass
            await finish("completed", "function_call")
            self.replies += 1
            response = Response(
                f"resp-{self.session_id}-{self.replies}",
                text_start=len(reply.result.said),
            )
            record["response_id"] = response.response_id
            record["is_started"] = False

        async def text(delta: str) -> None:
            record["said"] = reply.result.said
            await emit(TextDelta(response.response_id, response.item_id, delta))

        async def audio(samples: np.ndarray) -> None:
            response.has_audio = True
            record["sent"] = voice.sent_s
            self.audio_end = max(self.audio_end, voice.playback_end or 0.0)
            pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
            await emit(
                AudioDelta(response.response_id, response.item_id, pcm.tobytes())
            )

        async def call(name: str, arguments: dict[str, object]) -> str:
            await start()
            response.calls += 1
            call_id = f"call_{uuid.uuid4().hex[:12]}"
            future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            self.calls[call_id] = future
            # Sending, closing the response and waiting for the result end together: however the call ends, nothing is left waiting for it.
            try:
                await emit(
                    FunctionCallFinished(
                        response.response_id,
                        f"{response.item_id}-call-{response.calls}",
                        response.calls,
                        call_id,
                        name,
                        json.dumps(arguments, ensure_ascii=False),
                    )
                )
                reply.call_sent()
                # The call closes its response now, whatever the speaker is doing (it may be holding a clause for the thought): a client that waits for the response's end before it answers the call is not kept waiting. A talker that fails while the response plays out ends the call here, and the reply's own loop, which checks the talker at every step, ends the response as failed.
                await reply.split_after_calls()
                return await asyncio.wait_for(
                    asyncio.shield(future), reply_options.tool_wait
                )
            except asyncio.TimeoutError:
                return "error: the tool did not answer in time"
            finally:
                self.calls.pop(call_id, None)

        async def take_turn(is_command: bool) -> None:
            while (
                not released.is_set()
                and not self.is_closed
                and self.policy.reply is record
            ):
                finished = self.policy.finished_now()
                is_finished = finished is not None and finished >= CALL_MIN_FINISHED
                if (
                    (is_command or is_finished)
                    and self.policy.in_utt
                    and self.policy.sil_ms >= CALL_QUIET_MS
                ):
                    if not is_finished:
                        # Only the command is due: the model has not said that the user is finished. The calls after it wait for the silence that ends a turn whatever the model says.
                        record["calls_wait_until"] = (
                            self.policy.t_sil + self.policy.c.fallback
                        )
                    else:
                        pass
                    await self.carry_out(self.policy.release_now("call"))
                    return
                else:
                    await asyncio.sleep(CALL_QUIET_POLL_S)
            wait_until = record.get("calls_wait_until")
            while (
                not is_command
                and isinstance(wait_until, float)
                and self.policy.now() < wait_until
                and not self.is_closed
                and self.policy.reply is record
            ):
                # The turn question asked at the pause may answer after the command took the turn: once it finds the user finished, the wait is over.
                answered_gen, finished = self.policy.answered
                if answered_gen == record["gen"] and finished >= CALL_MIN_FINISHED:
                    break
                else:
                    await asyncio.sleep(CALL_QUIET_POLL_S)

        async def hold_call() -> None:
            # The user has begun to speak over this reply and may be barging in: the call waits until that voice stops the reply or falls quiet.
            while (
                not self.is_closed
                and self.policy.pend is record
                and self.policy.in_utt
                and self.policy.sil_ms == 0
            ):
                await asyncio.sleep(CALL_QUIET_POLL_S)

        voice = Voice(self.brain, self.voice, self.options.language, audio)
        reply_options = replace(
            self.options.reply_options(),
            tool_wait=float(self.engine.get("twait", TOOL_WAIT_S)),
            direct_tools=self.engine.get("direct_tools", DIRECT_TOOLS),
            silent_tools=self.engine.get("silent_tools", frozenset()),
            fill_once=bool(self.engine.get("fill_once", False)),
        )
        reply = Reply(
            brain=self.brain,
            conversation=conversation,
            voice=voice,
            options=reply_options,
            start=start,
            released=released,
            text=text,
            said=said,
            call=call,
            split=split,
            take_turn=take_turn,
            hold_call=hold_call,
            fillers_heard=self.fillers_heard,
        )
        response.text_start = said_before
        status: ResponseStatus = "completed"
        reason = "stop"
        try:
            await reply.run()
        except asyncio.CancelledError:
            status, reason = "cancelled", str(record.get("why") or "cancelled")
        except Exception as error:
            # Whatever failed (the thinker, the speaker or the talker), the response gets its terminal event.
            logger.warning(f"{self.session_id}: reply {self.replies} failed: {error!r}")
            status, reason = "failed", "error"
        finally:
            await voice.cancel()
            self.end_reply(record, reply.result)
        if response.is_started:
            await finish(status, reason)
        else:
            pass

    async def answer_call(self, call_id: str, output: str) -> None:
        """The client's result of a call: the thinker goes on with it."""
        future = self.calls.get(call_id)
        if future is not None and not future.done():
            future.set_result(output)
        else:
            logger.info(
                f"{self.session_id}: result of {call_id} ignored: no call waits for it"
            )

    def end_reply(self, record: Record, result: ReplyResult) -> None:
        """A reply the user heard goes into the history (unless it was merged back into the user's utterance)."""
        user = record.get("user")
        if (
            record.get("released")
            and result.said.strip()
            and not record.get("merged")
            and user is not None
        ):
            said = result.said
            if not self.engine.get("fill_hist", True):
                # Fillers the engine started are spoken but not kept, so later replies do not copy them.
                for filler in result.fillers:
                    said = said.replace(filler, "", 1)
            else:
                pass
            self.history.append(Exchange(user=user, assistant=said.strip()))
            self.history = self.history[-MAX_HISTORY:]
            self.last_said = result.said.strip()
        else:
            pass
        tail = self.audio_end - time.monotonic()
        if tail > 0 and not self.is_closed:
            # Audio sent but not yet played: the user can still barge into this reply until it has played.
            self.spawn(self.reply_done_after(record, tail))
        else:
            self.policy.reply_done(record)

    async def reply_done_after(self, record: Record, seconds: float) -> None:
        await asyncio.sleep(seconds)
        self.policy.reply_done(record)

    async def say(self, text: str) -> None:
        """Speak the text verbatim, as its own response, after the reply that is speaking now."""
        if not self.is_closed and text.strip():
            self.spawn(self.say_verbatim(text.strip(), self.say_generation))
        else:
            pass

    def stop_saying(self, why: str = "barge_in") -> None:
        """The user speaks (or the client cancels): the verbatim text being said stops, and those queued are dropped."""
        self.say_generation += 1
        self.say_why = why
        if self.saying is not None and not self.saying.done():
            self.saying.cancel()
        else:
            pass

    async def say_verbatim(self, text: str, generation: int) -> None:
        assert self.emit is not None
        emit = self.emit
        async with self.say_lock:
            if generation != self.say_generation or self.is_closed:
                return
            else:
                pass
            start = time.monotonic()
            while time.monotonic() - start < SAY_WAIT_S and (
                self.audio_end - time.monotonic() > 0.05 or self.is_replying()
            ):
                await asyncio.sleep(0.05)
            if generation != self.say_generation or self.is_closed:
                # The user spoke while this text waited for the reply before it.
                return
            else:
                pass
            self.replies += 1
            response = Response(f"resp-{self.session_id}-{self.replies}")

            async def audio(samples: np.ndarray) -> None:
                response.has_audio = True
                self.audio_end = max(self.audio_end, voice.playback_end or 0.0)
                pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
                await emit(
                    AudioDelta(response.response_id, response.item_id, pcm.tobytes())
                )

            voice = Voice(
                self.brain, self.voice, language_of(text, self.options.language), audio
            )
            self.say_response = response.response_id
            try:
                await emit(ResponseStarted(response.response_id))
                await emit(TextDelta(response.response_id, response.item_id, text))
                status, reason = await self.say_through(voice, text, response)
                await emit(TextFinished(response.response_id, response.item_id, text))
                if response.has_audio:
                    await emit(AudioFinished(response.response_id, response.item_id))
                else:
                    pass
                await emit(
                    ResponseFinished(
                        response.response_id,
                        response.item_id,
                        text,
                        response.has_audio,
                        status,
                        reason,
                    )
                )
            finally:
                self.say_response = None
            if status == "completed" and self.history:
                # What the session said goes after the last reply, so later replies know it was said.
                last = self.history[-1]
                self.history[-1] = Exchange(
                    user=last.user, assistant=(last.assistant + " " + text).strip()
                )
                self.last_said = text
            else:
                pass

    async def say_through(
        self, voice: Voice, text: str, response: Response
    ) -> tuple[ResponseStatus, str]:
        """Say the text until it has played, as a reply's speech is: the user's voice, response.cancel or a talker failure ends it, and the response always gets its terminal status."""
        self.saying = asyncio.current_task()
        self.say_why = "barge_in"
        try:
            for sentence in sentences(text):
                voice.add(sentence, is_first=True)
            await voice.finish()
            # Until its audio has played, the user can still stop it.
            await voice.drain()
            return "completed", "stop"
        except asyncio.CancelledError:
            await voice.cancel()
            if self.playback_control is not None:
                # The client may still be playing audio of the stopped say.
                self.playback_control(
                    PlaybackControl(response.response_id, "interrupt")
                )
            else:
                pass
            return "cancelled", self.say_why
        except Exception as error:
            logger.warning(f"{self.session_id}: a say failed: {error!r}")
            await voice.cancel()
            return "failed", "error"
        finally:
            self.saying = None

    def is_replying(self) -> bool:
        """A released reply that is still being said."""
        record = self.policy.reply
        if record is None or not record.get("released"):
            return False
        else:
            task = record.get("task")
            return isinstance(task, asyncio.Task) and not task.done()

    async def cancel(self) -> None:
        if self.saying is not None and not self.saying.done():
            # response.cancel stops the active response: a say is one, as a reply is.
            self.stop_saying("client_cancelled")
        else:
            pass
        for action in self.policy.cancel("client_cancelled"):
            await self.carry_out([action])
        # The client stops playing what it cancelled: audio sent ahead no longer delays what is said next.
        self.audio_end = time.monotonic()

    async def clear(self) -> int:
        """input_audio_buffer.clear: the audio of the turn not yet taken is discarded, with the reply begun on it; answers to turn questions asked about it are ignored. Returns the samples it held that process had not yet reported consumed: none, since process reports every sample it is given."""
        await self.carry_out(self.policy.clear())
        return 0

    async def close(self) -> None:
        self.is_closed = True
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
