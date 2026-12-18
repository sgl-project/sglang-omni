# SPDX-License-Identifier: Apache-2.0
"""A Sophon-Realtime v2 session on /v1/realtime: the turn policy listens to every 20 ms of the user's side, the model answers the turn question at pauses, and each reply thinks while it speaks."""

from __future__ import annotations

import asyncio
import json
import logging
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
    Brain,
    Conversation,
    Exchange,
)
from sglang_omni.models.sophon_realtime_v2.config import SophonV2Options, engine_options
from sglang_omni.models.sophon_realtime_v2.prompts import SophonV2Prompts
from sglang_omni.models.sophon_realtime_v2.reply import CJK, Reply, ReplyResult, Voice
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
                # long_voice and drop_short only matter to the log.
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
            long_hold = float(self.engine.get("long_hold", 0.0))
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
            try:
                return await asyncio.wait_for(
                    asyncio.shield(future), reply_options.tool_wait
                )
            except asyncio.TimeoutError:
                return "error: the tool did not answer in time"
            finally:
                self.calls.pop(call_id, None)

        voice = Voice(self.brain, self.voice, self.options.language, audio)
        reply_options = replace(
            self.options.reply_options(),
            tool_wait=float(self.engine.get("twait", TOOL_WAIT_S)),
            direct_tools=self.engine.get("direct_tools", DIRECT_TOOLS),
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
        )
        response.text_start = said_before
        status: ResponseStatus = "completed"
        reason = "stop"
        try:
            await reply.run()
        except asyncio.CancelledError:
            status, reason = "cancelled", str(record.get("why") or "cancelled")
        except (RuntimeError, ValueError) as error:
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
        self.policy.reply_done(record)

    async def cancel(self) -> None:
        for action in self.policy.cancel("client_cancelled"):
            await self.carry_out([action])

    async def close(self) -> None:
        self.is_closed = True
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
