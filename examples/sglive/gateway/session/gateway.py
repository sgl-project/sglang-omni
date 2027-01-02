"""One session: its clients, its task and its memory."""

from __future__ import annotations

import asyncio
import collections
import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from fastapi import WebSocket
from gateway import front_hooks
from gateway.bar.state import BarProcess
from gateway.browser_sender import BrowserSender
from gateway.config import settings
from gateway.executor.executor import Executor, ScreenPrefill
from gateway.executor.options import DESKTOP, DUMP_DIR, MACOS, STYLE
from gateway.executor.requests import DIRECT_LOOPBACK, LOG_PREFIX, is_own_server
from gateway.model_profiles import model_profile
from gateway.session.bar_control import BarControl
from gateway.session.failures import ending_sentence, stopped_at
from gateway.session.first_words import FirstWords
from gateway.session.front import REQUEST_ID, Front
from gateway.session.listen_ahead import LISTEN_AHEAD, AsrPartials, ListenAhead
from gateway.session.memory import EventKind, SessionMemory, action_words
from gateway.session.options import (
    ROOT,
    TTS_BASE_URL,
    TTS_MODEL,
    TTS_REF_AUDIO,
    TTS_REF_TEXT,
    TTS_VOICE,
    VISION_MODEL,
    VISION_URL,
)
from gateway.session.pause import UserPause
from gateway.session.phrases import is_stop
from gateway.session.progress import TaskProgress
from gateway.session.questions import Questions
from gateway.session.routing import Routing, WaitingRequest
from gateway.session.speaker import Speakers
from gateway.session.speech import (
    LISTEN_PREFILL,
    NOISE_WINDOW_CHUNKS,
    Heard,
    Speech,
    TaskChange,
)
from gateway.session.tts import (
    CJK_CHARACTER,
    InterruptedSpeech,
    SpeechConfig,
    SpeechSynthesizer,
    format_interrupted_memory_entry,
    speech_text_for_event,
)

logger = logging.getLogger(__name__)

DIAGNOSTIC_EVENTS = frozenset(
    (
        "routing_timing",
        "asr_timing",
        "decision_timing",
        "capture_timing",
        "ax_timing",
        "observation_timing",
        "draft_timing",
        "wait_timing",
    )
)

# note (Wilson Zheng): people pause longer than httpx's 5 s between two spoken requests, and a new connection to a hosted endpoint took 0.6 s.
HTTP_LIMITS = httpx.Limits(keepalive_expiry=60)
# note (Wilson Zheng): an SGLang server closes after 5 s idle; a request sent around then failed in 36 of 150 tries through an SSH tunnel.
# Note (Jiaxin Deng): so the first retry is immediate; the second gives a restarting server time. A 429 needs a longer wait, and by then the screenshot is old.
RETRY_PAUSES_S = (0, 1)
# A gateway inside a signed app must write outside the app: a new file in there breaks the signature.
# Note (Wilson Zheng): a desktop session names the user's own windows and texts, so it is kept only with --dump-dir.
SESSION_LOG = (
    Path(
        (DESKTOP and DUMP_DIR)
        or settings.session_log_dir
        or ROOT / "results" / "sessions"
    )
    / f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
)
if not DESKTOP:
    SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
# The session memory keeps this many of the newest events word for word, and at most this many characters in all.
MEMORY_RECENT_EVENTS = 16
WAITING_REQUESTS = 5
VOICE_EVENTS = ("front_audio", "tts_audio")


def native_listen_policy(prefill: bool, ahead: bool, url: str) -> tuple[bool, bool]:
    """Choose one native Listen optimization for the endpoint."""
    prefill = prefill and is_own_server(url)
    return prefill, ahead and not prefill


# The order in which models_ready names the local models.
MODEL_ORDER = ("router", "executor", "asr")
MEMORY_BUDGET_CHARACTERS = 2000
# The conversations of a client whose memory is kept; the one used longest ago is forgotten first.
MAX_CONVERSATIONS = 20


async def read_refusal(response: httpx.Response) -> None:
    """Reads why the server refused a request, which a stream leaves unread."""
    if response.is_error:
        await response.aread()


class ModelClient(httpx.AsyncClient):
    """Sends a request again when the model server dropped it or failed before any part of a reply."""

    def __init__(self, transport: httpx.AsyncBaseTransport | None = None) -> None:
        super().__init__(
            timeout=60,
            limits=HTTP_LIMITS,
            mounts=DIRECT_LOOPBACK,
            transport=transport,
            event_hooks={"response": [read_refusal]},
        )

    async def send(self, request: httpx.Request, **options: bool) -> httpx.Response:
        for pause_s in RETRY_PAUSES_S:
            try:
                response = await super().send(request, **options)
            except (httpx.NetworkError, httpx.RemoteProtocolError):
                pass
            else:
                # Note (Jiaxin Deng): a proxy sends a 504 after a long wait of its own, which the user would sit through again.
                if response.status_code < 500 or response.status_code == 504:
                    return response
                await response.aclose()
            await asyncio.sleep(pause_s)
        return await super().send(request, **options)


@dataclass(kw_only=True)
class RunningStop:
    """A stop still waiting for the task it stopped. A stop from input meanwhile leaves the stopped report to it."""

    reason: str
    executor: Executor | None
    finished: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass(kw_only=True)
class DictationTurn:
    job: asyncio.Task[None]
    generation: int
    completed: bool = False
    cancelled: bool = False


class Gateway(Speech, Routing, Questions, UserPause, BarControl, Front):
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()
        self.without_frames: set[WebSocket] = set()
        self.browser_senders: dict[WebSocket, BrowserSender] = {}
        # The pages that asked to be the only one with a voice, by their own names; the last one has it. Empty: every page plays it.
        self.voice_pages: dict[WebSocket, str] = {}
        self.desktop_connected = False
        self.desktop_ending = False
        self.mic_active = False
        self.mic_pending = False
        self.microphone_held = False
        # The microphone opens without echo cancellation from now on.
        self.raw_microphone = False
        self.closed_by_user = False
        # Sees every event, for the program that started the gateway.
        self.observer: Callable[[dict[str, object]], None] | None = None
        self.native_controls_active = False
        self.composing = False
        self.composing_clients: set[WebSocket] = set()
        # Note (Yanchuan Tang): the bar is a process of its own because a window needs the main thread, which runs the server.
        self.bar: BarProcess | None = None
        # Cleans up the words that the input box under the bar shows next.
        self.cleaning: asyncio.Task[None] | None = None
        self.bar_cleanup: asyncio.Task | None = None
        # In browser mode: the pages on this computer, oldest first; the bar opens the microphone of the first.
        self.local_pages: list[WebSocket] = []
        # The page opening or using the microphone. All pages share one speech clock.
        self.microphone_page: WebSocket | None = None
        # A rejected page can still have audio in flight until it reports that it stopped.
        self.refused_microphones: set[WebSocket] = set()
        self.task_event: dict[str, object] | None = None
        # The height of the browser's own bars above the page, where the bar can show the pointer of the agent.
        self.page_top: float | None = None
        self.tabs = None
        self.task: asyncio.Task | None = None
        self.task_text: str | None = None
        self.task_request: str | None = None
        self.task_progress: TaskProgress | None = None
        self.held_progress: TaskProgress | None = None
        self.bar_progress: TaskProgress | None = None
        self.track_progress = False
        # The running screen task: the user's own words, oldest first, and its actions. Empty for any other task.
        self.task_words: list[str] = []
        self.task_actions: list[str] = []
        # What the task did, without the actions that failed.
        self.task_steps: list[dict[str, object]] = []
        # Requests heard during a task that have nothing to do with it, and the one the user was asked about last.
        self.waiting: collections.deque[WaitingRequest] = collections.deque(
            maxlen=WAITING_REQUESTS
        )
        self.offer: tuple[WaitingRequest, float] | None = None
        # The question that was open when the user began to speak: a yes to anything else must not start a request.
        self.speech_offer: tuple[WaitingRequest, float] | None = None
        self.pending: asyncio.Task | None = None
        self.checking_stop = False
        # The language of the native bar, for what the user reads there when a request fails.
        self.chinese = False
        self.pending_asr: asyncio.Task[None] | None = None
        self.pending_text_received = 0.0
        self.pending_text: str | None = None
        self.pending_request: str | None = None
        # The audio of the utterance self.pending handles.
        self.pending_audio = b""
        # The speech being heard, or the last one, and the job begun in a pause of it while it may still go on.
        self.hearing: Heard | None = None
        self.early: asyncio.Task | None = None
        # The part that the newest job for speech during a task has transcribed and routed, or still does.
        self.routed: Heard | None = None
        # The parts of a task whose words were lost or read in two ways, and when, until the user is asked.
        self.doubted: list[tuple[Heard, float]] = []
        # The last spoken part that was judged as talk, and when: words soon after it are read as going on from it.
        self.talk_before: tuple[Heard, float] | None = None
        # The parts of the speech during a task that wait for the job before them.
        self.heard: collections.deque[Heard] = collections.deque()
        self.screen: ScreenPrefill | None = None
        self.screen_task: asyncio.Task | None = None
        self.screen_capture_lease = None
        self.input_target = self.input_focus = None
        # Where the request being routed and the last dictated sentence are typed.
        self.request_target = self.typed_target = None
        self.confirmation_id = 0
        self.held_confirmation_id: int = 0
        self.client_process_id: int | None = None
        self.fast_action_id = 0
        self.executor: Executor | None = None
        self.judging: asyncio.Task | None = None
        self.pending_change: TaskChange | None = None
        self.held_change: TaskChange | None = None
        self.pending_confirm: asyncio.Future[bool] | None = None
        self.confirm_is_extra = False
        # A request during the task has failed, or typing cut off its verdict: the task waits until the user says how to go on.
        self.paused_change = False
        self.begin_unpaused()
        self.resume_question = False
        self.pending_question: asyncio.Future[str] | None = None
        self.question_replying: asyncio.Future[str] | None = None
        self.question_id = 0
        self.question_owner: tuple[Executor, asyncio.Task] | None = None
        self.question_request: str | None = None
        self.speech_question_id: int | None = None
        self.front = None
        self.front_task = None
        self.front_response_id: str | None = None
        self.cancelled_response_ids: dict[str, None] = {}
        self.cancel_pending = False
        self.front_seq = 0
        self.front_supports_inject = False
        self.front_delegate_ready = False
        self.delegate_call_id: str | None = None
        self.delegate_received_at: float | None = None
        self.deferred_delegate: asyncio.Task | None = None
        self.confirm_declined = False
        self.stop_generation = 0
        # The stop that Escape asked for, until it begins.
        self.input_stop: asyncio.Task[None] | None = None
        self.running_stop: RunningStop | None = None
        self.speech_generation = 0
        self.input_generation = 0
        self.conversation_generation = 0
        self.consumed_speech_reason: str | None = None
        self.speech_event = asyncio.Event()
        self.mic_ms = 0.0
        self.hooks = front_hooks.load(self)
        self.http = ModelClient()
        self.connecting: asyncio.Task[None] | None = None
        self.speech: list[bytes] = []
        self.preroll: collections.deque[bytes] = collections.deque(maxlen=2)
        self.silence_s = 0.0
        # note (Haoling Pu): cleared by a pause, and when an utterance that fills the window is cut off, so that the user's own words do not count as noise for the next ones. After a shorter one, such as a spoken stop, the levels are mostly the room's and must keep the talkers out.
        self.chunk_rms_levels: collections.deque[float] = collections.deque(
            maxlen=NOISE_WINDOW_CHUNKS
        )
        self.quiet_s = 0.0
        self.speech_end: float | None = None
        self.last_speech_end: float | None = None
        # What was said and done so far, in words: the memory every new request starts from.
        self.memory = self.new_memory()
        # The conversation of the newest request, None for a client that names none, and the memories of the others.
        self.conversation: str | None = None
        self.other_memories: dict[str | None, SessionMemory] = {}
        self.tts: SpeechSynthesizer | None = self.build_tts()
        self.reply_generation = 0
        # Dictation mode: every utterance is typed as it was said, with no model in the way.
        self.dictating = False
        self.dictation_turn: DictationTurn | None = None
        # Speech accumulated in this utterance with barge-in enabled, and whether it already interrupted TTS.
        self.tts_barge_in_speech_seconds = 0.0
        self.is_tts_interrupted_by_voice = False
        # The first reply after the microphone is turned on, and whether its last chunk was loud and waits for a second.
        self.is_first_reply_awaited = False
        self.first_reply_speech_id: int | None = None
        self.is_loud_chunk_held = False
        # The sound around such single chunks, until it is known whether it holds a stop word.
        self.held_audio: list[bytes] = []
        self.held_silence_seconds = 0.0
        self.is_held_audio_unheard = False
        self.held_transcription: asyncio.Task[None] | None = None
        # The local models that have answered, and those that warm-up asked and that have not answered yet.
        self.ready_models: tuple[str, ...] = ()
        self.loading_models: tuple[str, ...] = ()
        self.utterance_final: asyncio.Event | None = None
        self.last_action_t: float | None = None
        self.speculation = collections.Counter()
        self.samples: dict[str, list[float]] = {
            "speech_end_to_first_action_ms": [],
            "delegate_to_first_action_ms": [],
            "action_interval_ms": [],
            "interrupt_to_stop_ms": [],
            "asr_ms": [],
            "route_ms": [],
            "polish_ms": [],
            "model_ms": [],
            "prompt_tokens": [],
            "cached_tokens": [],
            "context_characters": [],
            "capture_ms": [],
            "encoding_ms": [],
            "traversal_ms": [],
            "attribute_ipc_count": [],
            "first_action_ms": [],
            "dispatch_to_observation_ms": [],
            "model_request_ms": [],
            "model_first_text_ms": [],
        }
        # Endpoint eligibility is a heuristic. Prefer prefix warming on native
        # sessions so partial ASR cannot interrupt it or duplicate model work.
        if MACOS:
            supported = (
                STYLE == "line" and not model_profile(VISION_MODEL).anthropic_api
            )
            self.listen_prefill, ahead = (
                native_listen_policy(LISTEN_PREFILL, LISTEN_AHEAD, VISION_URL)
                if supported
                else (False, False)
            )
        else:
            self.listen_prefill, ahead = LISTEN_PREFILL, LISTEN_AHEAD
        self.listen_ahead = ListenAhead(self) if ahead else None
        self.partials = AsrPartials(self, self.listen_ahead) if ahead else None
        self.first_words = FirstWords(self)
        self.speakers = Speakers()

    def build_tts(self) -> SpeechSynthesizer | None:
        if not TTS_BASE_URL:
            return None
        else:
            return SpeechSynthesizer(
                config=SpeechConfig(
                    base_url=TTS_BASE_URL,
                    model=TTS_MODEL,
                    voice=TTS_VOICE,
                    reference_audio=TTS_REF_AUDIO,
                    reference_text=TTS_REF_TEXT,
                ),
                http_client=self.http,
                broadcast=self.broadcast,
                on_interrupted=self.record_tts_interruption,
            )

    def new_memory(self) -> SessionMemory:
        return SessionMemory(
            recent_events=MEMORY_RECENT_EVENTS,
            budget_characters=MEMORY_BUDGET_CHARACTERS,
        )

    async def give_voice(self, client: WebSocket, page: str) -> None:
        """Two pages that play the same reply sound like two speakers, and each hears the other as the user."""
        self.voice_pages.pop(client, None)
        self.voice_pages[client] = page
        if self.microphone_page not in (None, client):
            release = {
                "type": "mic_control",
                "active": False,
                "reason": "microphone_in_use",
            }
            self.browser_senders[self.microphone_page].enqueue(
                "mic_control", json.dumps(release)
            )
        else:
            pass
        await self.broadcast({"type": "voice_page", "page": page})

    def has_voice(self, client: WebSocket) -> bool:
        return not self.voice_pages or client is next(reversed(self.voice_pages))

    async def drop_voice(self, client: WebSocket) -> None:
        had_voice = self.has_voice(client)
        if self.voice_pages.pop(client, None) is not None and had_voice:
            for page in list(self.voice_pages.values())[-1:]:
                await self.broadcast({"type": "voice_page", "page": page})
        else:
            pass

    async def open_conversation(
        self, conversation: str | None, *, client: WebSocket | None = None
    ) -> bool:
        """Switch memories unless a later input or stop overtook this request."""
        if conversation == self.conversation:
            return True
        else:
            pass
        self.input_generation += 1
        generation = self.input_generation
        working = self.task is not None and not self.task.done()
        routing = self.pending is not None and not self.pending.done()
        if working or (routing and not self.dictating):
            await self.stop("other conversation")
        elif self.tts is not None:
            # Note (Zihao Wang): a reply can outlive its task. Keep its interruption in the old memory.
            await self.tts.cancel("other conversation", stop_queued_audio=True)
        else:
            pass
        sender = self.browser_senders.get(client) if client is not None else None
        if (
            generation != self.input_generation
            or (client is not None and client not in self.clients)
            or (sender is not None and sender.closed)
        ):
            return False
        else:
            pass
        self.conversation_generation += 1
        self.clear_waiting()
        self.other_memories[self.conversation] = self.memory
        self.memory = self.other_memories.pop(conversation, None) or self.new_memory()
        self.conversation = conversation
        while len(self.other_memories) >= MAX_CONVERSATIONS:
            del self.other_memories[next(iter(self.other_memories))]
        return True

    def clear_waiting(self) -> None:
        self.waiting.clear()
        self.offer = self.speech_offer = None

    def forget_conversations(self) -> None:
        self.input_generation += 1
        self.conversation_generation += 1
        self.clear_waiting()
        self.memory.reset()
        self.other_memories.clear()
        self.conversation = None
        self.talk_before = None
        self.speakers.forget()

    def record_tts_interruption(self, interrupted: InterruptedSpeech) -> None:
        self.memory.record(
            EventKind.DIALOGUE, format_interrupted_memory_entry(interrupted)
        )

    def finish_dictation_turn(self, job: asyncio.Task[None]) -> None:
        """Release a submitted browser draft only after the sentence and any mode change are complete."""
        turn = self.dictation_turn
        if turn is None or turn.job is not job:
            return
        self.dictation_turn = None
        if (
            turn.cancelled
            or job.cancelled()
            or turn.generation != self.input_generation
        ):
            status = "cancelled"
        else:
            status = "completed" if turn.completed else "failed"
        event = {
            "type": "dictation_resolved",
            "dictation_turn": turn.generation,
            "status": status,
        }
        text = json.dumps(event)
        for sender in self.browser_senders.values():
            sender.enqueue(event["type"], text)

    async def broadcast(self, event: dict[str, object]) -> None:
        if event["type"] in (
            "capture_timing",
            "ax_timing",
            "decision_timing",
            "observation_timing",
        ):
            for name in (
                "capture_ms",
                "encoding_ms",
                "traversal_ms",
                "attribute_ipc_count",
                "first_action_ms",
                "dispatch_to_observation_ms",
            ):
                value = event.get(name)
                if isinstance(value, (int, float)):
                    self.record(name, value)
        elif event["type"] == "model_call":
            elapsed, first_text = event.get("elapsed_ms"), event.get("first_text_ms")
            if isinstance(elapsed, (int, float)):
                self.record("model_request_ms", elapsed)
            if isinstance(first_text, (int, float)):
                self.record("model_first_text_ms", first_text)
        else:
            pass
        if (
            event["type"] == "speech_stopped"
            and not event.get("discarded")
            and self.browser_senders
            and self.dictating
            and self.pending is not None
            and not self.pending.done()
        ):
            self.dictation_turn = DictationTurn(
                job=self.pending, generation=self.input_generation
            )
            self.pending.add_done_callback(self.finish_dictation_turn)
            event = {**event, "dictation_turn": self.input_generation}
        request_id = REQUEST_ID.get()
        # Note (Jiaxin Deng): a stop can end several requests, so it names none of them.
        # A cancelled prefill can end after its request's "ended", which must stay the request's last event.
        # Note (Zihao Wang): TTS playback can outlive its request or be stopped by a later one, so TTS events carry no request id.
        if (
            request_id is not None
            and event["type"]
            not in (
                "stopped",
                "screen_upload",
                "models_ready",
                "tts_audio",
                "tts_done",
                "tts_stop",
            )
            and not (event["type"] == "model_call" and event["kind"] == "draft")
        ):
            event = {"request": request_id, **event}
        else:
            pass
        if (
            event["type"] not in DIAGNOSTIC_EVENTS
            and DESKTOP
            and self.bar
            and not self.bar_is_available()
        ):
            if self.bar_cleanup is None:
                self.bar_cleanup = asyncio.create_task(self.close_bar())
            if self.native_controls_active:
                self.native_controls_active = False
                await self.broadcast(
                    {
                        "type": "session_state",
                        "connected": True,
                        "native_controls": False,
                    }
                )
        if self.observer is not None:
            self.observer(event)
        else:
            pass
        text = json.dumps(event, ensure_ascii=False, default=str)
        if event["type"] not in ("frame", "tts_audio") and (DUMP_DIR or not DESKTOP):
            # Every session leaves a record, so a bad run can be diagnosed afterwards.
            with open(SESSION_LOG, "a", encoding="utf-8") as log:
                log.write(f"{time.time():.3f} {text}\n")
        else:
            pass
        if event["type"] in DIAGNOSTIC_EVENTS:
            return
        if event["type"] in ("task", "question_answered") and self.cleaning is not None:
            # These words are newer.
            self.cleaning.cancel()
            self.cleaning = None
        else:
            pass
        if event["type"] == "task":
            self.task_event = event
        elif event["type"] in ("done", "stopped", "declined") or event.get("terminal"):
            self.task_event = None
        else:
            pass
        if self.bar and event["type"] not in (
            "frame",
            "front_audio",
            "tts_audio",
            "tts_stop",
            "tts_done",
        ):
            self.bar.send(event)
        else:
            pass
        # A slow client can finish sending progress after a newer confirmation has already started speaking.
        if self.tts is None or (
            event.get("requested") and self.pending is not asyncio.current_task()
        ):
            spoken = None
        else:
            spoken = speech_text_for_event(event)
        if spoken is not None:
            self.reply_generation += 1
        else:
            pass
        reply_generation = self.reply_generation
        input_generation = self.input_generation
        blocked: list[asyncio.Event] = []
        for client in list(self.clients):
            if event["type"] == "frame" and client in self.without_frames:
                continue
            elif event["type"] in VOICE_EVENTS and not self.has_voice(client):
                continue
            else:
                pass
            sender = self.browser_senders.get(client)
            if sender is not None:
                writable = sender.enqueue(event["type"], text, event.get("speech_id"))
                if writable is not None:
                    blocked.append(writable)
                else:
                    pass
                continue
            try:
                await client.send_text(text)
            except Exception:
                self.clients.discard(client)
                self.without_frames.discard(client)
        # Note (Sh-Gao): queue the event for every browser before yielding so concurrent broadcasts keep the same order.
        # Note (guoeho): The stop after this transcript can free the very queue that is blocking it.
        if (
            blocked
            and event["type"] == "user_text"
            and isinstance(words := event.get("text"), str)
            and is_stop(words)
        ):
            return
        else:
            pass
        for writable in blocked:
            await writable.wait()
        if (
            spoken is None
            or self.tts is None
            or not self.clients
            or self.speech
            or reply_generation != self.reply_generation
            or input_generation != self.input_generation
        ):
            return
        elif event.get("requested") and (
            self.pending is not asyncio.current_task()
            or self.held_progress is not self.current_progress()
        ):
            return
        else:
            kind, speech_text = spoken
            if kind == "confirm":
                await self.tts.speak(
                    speech_text, kind, confirmation=self.pending_confirm
                )
            elif kind == "question" and "id" in event and not event.get("resume"):
                if event["id"] == self.current_question_id():
                    await self.tts.speak(
                        speech_text, kind, question=self.pending_question
                    )
                else:
                    pass
            else:
                await self.tts.speak(speech_text, kind)

    def record(self, name: str, value: float) -> None:
        self.samples[name].append(value)

    def summary(self) -> dict:
        def stats(values: list[float]) -> dict | None:
            if not values:
                return None
            ordered = sorted(values)
            middle = len(ordered) // 2
            median = (
                ordered[middle]
                if len(ordered) % 2
                else (ordered[middle - 1] + ordered[middle]) / 2
            )
            return {
                "n": len(values),
                "p50": round(median, 1),
                "p90": round(
                    ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))], 1
                ),
            }

        return {name: stats(values) for name, values in self.samples.items()}

    def models_event(self) -> dict[str, object]:
        event: dict[str, object] = {
            "type": "models_ready",
            "models": list(self.ready_models),
        }
        if self.loading_models:
            event["loading"] = list(self.loading_models)
        else:
            pass
        return event

    async def models_loading(self, names: tuple[str, ...]) -> None:
        """Warm-up is about to ask these local models, which may still have to load."""
        if not names:
            return
        self.loading_models = tuple(
            model for model in MODEL_ORDER if model in (*self.loading_models, *names)
        )
        await self.broadcast(self.models_event())

    async def model_answered(self, name: str, is_warm: bool = False) -> None:
        """A model that was loading replied to a request or, with is_warm, to warm-up, or warm-up could not reach it."""
        if is_warm:
            self.ready_models = tuple(
                model for model in MODEL_ORDER if model in (*self.ready_models, name)
            )
        elif name not in self.loading_models:
            return
        else:
            pass
        self.loading_models = tuple(m for m in self.loading_models if m != name)
        await self.broadcast(self.models_event())

    def current_progress(self) -> TaskProgress | None:
        if (
            self.track_progress
            and self.task_progress is not None
            and self.task is not None
            and not self.task.done()
            and self.clients
            and not self.dictating
            and self.pending_confirm is None
            and self.pending_question is None
        ):
            return self.task_progress
        else:
            return None

    def speaks_chinese(self) -> bool:
        """Whether the request of the task is in Chinese."""
        return bool(CJK_CHARACTER.search(self.task_text or ""))

    def with_place(self, why: str) -> str:
        """Why the task ended, after how far it got."""
        chinese = self.speaks_chinese()
        may_repeat = bool(self.executor and self.executor.irreversible)
        place = stopped_at(self.task_steps, may_repeat, chinese)
        return f"{place}{why}" if chinese else f"{place} {why}"

    async def on_executor_event(self, event: dict) -> None:
        if event["type"] in ("done", "declined"):
            self.task_progress = None
        elif self.task_progress is not None and event["type"] in (
            "action",
            "action_feedback",
        ):
            self.task_progress.record_action(
                event.get("action"),
                action_id=event.get("action_id"),
                status=event["status"],
                step=event.get("step", -1),
            )
        else:
            pass
        if event["type"] == "action":
            now = time.perf_counter()
            if self.speech_end is not None:
                self.record(
                    "speech_end_to_first_action_ms", (now - self.speech_end) * 1000
                )
                self.speech_end = None
            if self.delegate_received_at is not None:
                self.record(
                    "delegate_to_first_action_ms",
                    (now - self.delegate_received_at) * 1000,
                )
                self.delegate_received_at = None
            if self.last_action_t is not None:
                self.record("action_interval_ms", (now - self.last_action_t) * 1000)
            self.last_action_t = now
            self.record("model_ms", event["model_ms"])
            if event["prompt_tokens"]:
                self.record("prompt_tokens", event["prompt_tokens"])
            if event.get("cached_tokens") is not None:
                self.record("cached_tokens", event["cached_tokens"])
            description = action_words(event["action"])
            if event.get("status") == "failed":
                description = f"FAILED: {event.get('message', '')}: {description}"
            self.memory.record(EventKind.ACTION, description[:200])
            self.task_actions.append(description[:200])
            self.task_steps.append(
                {
                    "action": event["action"],
                    "status": event.get("status"),
                    "step": event.get("step", -1),
                }
            )
            event = {**event, "summary": self.summary()}
        elif event["type"] == "action_text":
            description = action_words(event["action"])[:200]
            self.memory.replace_action(description)
            if self.task_actions:
                self.task_actions[-1] = description
            else:
                pass
        elif event["type"] == "assistant_message":
            if self.task_progress is not None and event.get("kind") == "progress":
                self.task_progress.record_update(event["text"])
            else:
                pass
            self.memory.record(EventKind.DIALOGUE, f"Assistant: {event['text']}")
        elif event["type"] == "done":
            kind = (
                EventKind.INTERRUPTION
                if event.get("status") in ("failed", "stuck")
                else EventKind.RESULT
            )
            partial = event.get("partial_result", "")
            known = f" Partial result, not a final answer: {partial}" if partial else ""
            self.memory.record(kind, event["answer"][:200] + known[:500])
            if reason := event.get("reason"):
                logger.warning(
                    f"{LOG_PREFIX}the task ended after {len(self.task_steps)} steps ({reason})"
                )
                why = (
                    event.get("answer")
                    if reason == "cannot"
                    else ending_sentence(reason, self.speaks_chinese(), partial)
                )
                event = {**event, "answer": self.with_place(why)}
            else:
                pass
            if self.waiting and event.get("status", "completed") == "completed":
                event = {**event, "answer": self.with_offer(event.get("answer") or "")}
            else:
                pass
            if self.delegate_call_id is not None:
                await self.report_delegate_output(
                    self.delegate_call_id, event.get("answer") or "Done."
                )
            elif event.get("answer"):
                await self.front_inject(f"Task result: {event['answer']}")
        await self.hooks.on_executor_event(event)
        if event["type"] == "speech_verdict":
            event = self.show_verdict(event)
        else:
            pass
        if event["type"] != "frame":
            await self.broadcast(event)

    async def stop(
        self,
        reason: str,
        since: float | None = None,
        *,
        typed_stop: str | None = None,
    ) -> None:
        """Emergency stop: the stop flag is set synchronously, so no action starts after this call returns."""
        first = self.running_stop
        if reason == "superseded":
            await self.stop_now(reason, since)
        elif reason == "key" and first is not None and first.executor is self.executor:
            # note (onedaydayy): the stopped task leaves self.task before its cleanup ends, so this stop finds it gone
            # and would report stopped while the task was still releasing a button.
            if first.reason not in ("disconnect", "shutdown"):
                first.reason = "key"
            else:
                pass
            await self.stop_now(reason, since, first=first)
        else:
            running = self.running_stop = RunningStop(
                reason=reason, executor=self.executor
            )
            try:
                await self.stop_now(
                    reason, since, running=running, typed_stop=typed_stop
                )
            finally:
                running.finished.set()
                if self.running_stop is running:
                    self.running_stop = None
                else:
                    pass

    async def stop_now(
        self,
        reason: str,
        since: float | None,
        *,
        running: RunningStop | None = None,
        first: RunningStop | None = None,
        typed_stop: str | None = None,
    ) -> None:
        started = time.perf_counter()
        speech_generation = self.speech_generation
        self.cancel_question()
        stopped_dictation = self.dictating and reason != "superseded"
        plans = []
        if reason == "superseded":
            pending = None
        else:
            self.stop_generation += 1
            # Note (Zihao Wang): the stop inside open_conversation belongs to the waiting request.
            if reason != "other conversation":
                self.clear_waiting()
                self.input_generation += 1
            else:
                pass
            self.dictating, self.typed_target = False, None
            change = self.pending_change or self.held_change
            self.pending_change = self.held_change = None
            pending, self.pending = self.pending, None
            if change is not None:
                plans = change.cancel()
            else:
                pass
            self.checking_stop = False
            self.pending_text = None
            self.utterance_final = None
            self.pending_audio = b""
            self.drop_heard()
            self.close_screen()
            self.drop_held_audio()
            self.drop_speech()
            self.preroll.clear()
            self.silence_s = 0.0
            if self.listen_ahead:
                self.listen_ahead.reset()
        # Note (Jiaxin Deng): the stop that ended a task held the Send of the task typed 0.5 s after it, 6 of 6.
        self.doubted.clear()
        executor, front = self.executor, self.front
        if executor:
            executor.stopped.set()
        else:
            pass
        if self.pending_confirm and not self.pending_confirm.done():
            self.pending_confirm.set_result(False)
        active = self.task
        self.task = self.task_text = self.task_request = self.task_event = None
        self.paused_change = self.user_paused = False
        self.task_words, self.task_actions, self.task_steps = [], [], []
        self.task_progress = self.held_progress = None
        cancelled_call_id, self.delegate_call_id = self.delegate_call_id, None
        self.delegate_received_at = None
        self.last_action_t = None
        # Note (shichangs): Sophon sends its own cancellation, but late tool calls must stop before browser cleanup.
        cancel_front = front is not None and self.hooks.cancel_on_stop
        if (
            front is not None
            and self.front_response_id is not None
            and (cancel_front or reason != "superseded")
        ):
            self.remember_cancelled_response(self.front_response_id)
            self.cancel_pending = False
        elif cancel_front:
            self.cancel_pending = reason != "superseded"
        else:
            pass
        # A spoken stop is itself the pending request.
        interrupted = [
            task
            for task in (pending, active)
            if task
            and task not in plans
            and not task.done()
            and task is not asyncio.current_task()
        ]
        for task in interrupted:
            task.cancel()
        if active in interrupted and reason != "disconnect":
            # note (XinhhD): A new request can start during cleanup and would inherit the old task's interruption.
            self.memory.record(EventKind.INTERRUPTION, reason)
        else:
            pass
        if typed_stop is not None:
            # Note (guoeho): A desktop writes directly to the socket. Cancel the task before that write can block.
            await self.broadcast(
                {"type": "user_text", "text": typed_stop, "partial": False}
            )
        else:
            pass
        if cancel_front and self.front is front:
            await self.front_send({"type": "response.cancel"})
        if self.tts is not None:
            await self.tts.cancel(
                reason,
                emit_stop=reason not in ("shutdown", "disconnect"),
                record_interruption=reason
                not in ("shutdown", "disconnect", "superseded"),
                stop_queued_audio=True,
            )
        else:
            pass
        await asyncio.gather(*interrupted, *plans, return_exceptions=True)
        # A follow-up request may be about the page that is still opening.
        if (
            reason != "superseded"
            and not DESKTOP
            and executor is not None
            and self.executor is executor
        ):
            await executor.stop_loading()
        else:
            pass
        if active in interrupted:
            self.record(
                "interrupt_to_stop_ms",
                (time.perf_counter() - (since or started)) * 1000,
            )

        async def broadcast_stop(event: dict[str, object]) -> None:
            # A new page may start speaking during cleanup, even after a reload.
            if (
                not DESKTOP
                and reason in ("button", "bar", "disconnect")
                and speech_generation != self.speech_generation
            ):
                event["new_speech"] = True
            await self.broadcast(event)

        if stopped_dictation and not self.dictating:
            await broadcast_stop({"type": "dictation", "on": False})
        if cancelled_call_id is not None and front is not None and self.front is front:
            outcome = (
                "Task superseded by a new request."
                if reason == "superseded"
                else f"Task stopped ({reason})."
            )
            await self.send_delegate_output(cancelled_call_id, outcome)
        else:
            pass
        if self.executor is not executor:
            return
        elif first is not None and (
            not first.finished.is_set() or not (interrupted or plans)
        ):
            # The first stop reports once its task has ended, with the key as its reason after Escape.
            await first.finished.wait()
            return
        elif running is not None:
            reason = running.reason
        else:
            pass
        await self.hooks.on_stop(reason)
        if self.executor is not executor:
            return
        else:
            pass
        event = {
            "type": "stopped",
            "reason": reason,
            "gateway_ms": round((time.perf_counter() - started) * 1000, 2),
            "summary": self.summary(),
        }
        await broadcast_stop(event)
