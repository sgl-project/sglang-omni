"""Run tasks against the gateway, many at once, and write one JSON line for every run, failed ones included.

Each worker is a process with one run at a time: its own gateway object, browser and session memory. A run goes through the gateway's own lifespan and websocket handler, so its latencies are those of a connected web client.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator, Callable, Iterator
from itertools import count, pairwise
from pathlib import Path
from types import ModuleType

# The scripts run from any folder, and never import a module by its bare name.
sys.path[0] = str(Path(__file__).resolve().parent.parent)

from common_tasks.core import (  # noqa: E402
    HERE,
    RECORDINGS,
    Env,
    Task,
    digest,
    gateway_root,
    judge,
    load_tasks,
    select_tasks,
)

SCHEMA = 1
# The benchmark opens only its own pages, and no window, microphone or desktop, whatever the shell has set.
FIXED_ENV = {
    "DESKTOP": "0",
    "HEADED": "0",
    "NATIVE_CLIENT": "0",
    "FRONT_WS": "off",
    "STATUS_BAR": "0",
    "START_URL": "",
}
SECRET = re.compile(r"KEY|TOKEN|SECRET|PASSWORD")
# For importing the gateway, and beyond a task's own limit for opening, judging and closing its pages.
GRACE_S = 90
ENDINGS = ("done", "declined", "ignored", "stopped", "error")
# A run that never got as far as measuring anything still has every field.
UNMEASURED = {
    "ok": False,
    "state_ok": None,
    "note": "",
    "check_raised": None,
    "error": None,
    "ending": None,
    "answer": "",
    "first_action_ms": None,
    "requests": [],
    "gaps_ms": [],
    "total_ms": None,
    "action_count": 0,
    "actions": [],
    "router_ms": [],
    "model_calls": 0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "calls": [],
    "confirmations": [],
    "confirmations_unexpected": 0,
    "confirmation_missing": None,
    "interrupt_to_stop_ms": [],
    "asr_ms": [],
    "page_problems": [],
    "events": [],
}


MIC_RATE = 16000
# The web client sends the microphone in pieces of this many samples.
CHUNK_SAMPLES = 2048
CHUNK_S = CHUNK_SAMPLES / MIC_RATE
# Longer than the 0.6 s of silence that end an utterance in the gateway.
SILENCE_CHUNKS = 8
NO_MORE = "I have told you all I know, do what fits best. 我知道的都说了，你看着办。"


def milliseconds(start: float, end: float) -> float:
    return round((end - start) * 1000, 1)


# Note (Jiaxin Deng): the gateway uses httpx, the Anthropic SDK its fork httpx2; each accepts only streams of its own class.
HTTP_LIBRARIES = [
    importlib.import_module(name)
    for name in ("httpx", "httpx2")
    if importlib.util.find_spec(name)
]


class MeteredStream(*(library.AsyncByteStream for library in HTTP_LIBRARIES)):
    """Passes a streamed reply on and notes its first token, its text and its usage."""

    def __init__(self, inner: AsyncIterable[bytes], call: dict) -> None:
        self.inner, self.call, self.rest = inner, call, b""

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self.inner:
            *lines, self.rest = (self.rest + chunk).split(b"\n")
            for line in lines:
                if line.startswith(b"data:") and (
                    payload := line[5:].lstrip()
                ).startswith(b"{"):
                    try:
                        event = json.loads(payload)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        # note (CruxZhou): The gateway must see the original bytes even when the meter cannot read a chunk.
                        continue
                    else:
                        self.read(event)
                else:
                    pass
            yield chunk

    def read(self, data: dict) -> None:
        # Chat Completions chunks carry choices; Anthropic events carry a delta or a message.
        delta = data.get("delta") or {}
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
        text = delta.get("content") or delta.get("text") or ""
        if "first_token_ms" not in self.call and (
            text
            or delta.get("reasoning_content")
            or delta.get("tool_calls")
            or delta.get("thinking")
        ):
            self.call["first_token_ms"] = since(self.call)
        for tool_call in delta.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            text += (function.get("name") or "") + (function.get("arguments") or "")
        self.call["reply"] = self.call.get("reply", "") + text
        note_usage(self.call, data.get("usage"))
        note_usage(self.call, (data.get("message") or {}).get("usage"))

    async def aclose(self) -> None:
        self.call["total_ms"] = since(self.call)
        await self.inner.aclose()


def since(call: dict) -> float:
    return milliseconds(call["started"], time.perf_counter())


def note_usage(call: dict, usage: dict | None) -> None:
    usage = usage or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    for name, count, fallback in (
        ("prompt_tokens", usage.get("prompt_tokens"), usage.get("input_tokens")),
        (
            "completion_tokens",
            usage.get("completion_tokens"),
            usage.get("output_tokens"),
        ),
        (
            "cached_tokens",
            prompt_details.get("cached_tokens"),
            usage.get("cache_read_input_tokens"),
        ),
    ):
        tokens = count if count is not None else fallback
        if tokens is not None:
            call[name] = tokens
        else:
            pass


def meter_model_calls(library: ModuleType, calls: list[dict]) -> None:
    """Notes every model request this process sends through an HTTP library in calls."""
    send = library.AsyncClient.send

    async def metered_send(client, request, *, stream: bool = False, **options):
        if not request.url.path.endswith(("/chat/completions", "/messages")):
            return await send(client, request, stream=stream, **options)
        body = json.loads(request.content)
        has_image = any(
            part.get("type") in ("image_url", "image")
            for message in body["messages"]
            if isinstance(message["content"], list)
            for part in message["content"]
        )
        kind = "router"
        if has_image:
            kind = "prefill" if body.get("max_tokens") == 1 else "step"
        call = {"kind": kind, "model": body["model"], "started": time.perf_counter()}
        calls.append(call)
        try:
            response = await send(client, request, stream=stream, **options)
        except BaseException as error:
            call.update(error=type(error).__name__, total_ms=since(call))
            raise
        call["status"] = response.status_code
        if stream:
            response.stream = MeteredStream(response.stream, call)
        else:
            call["total_ms"] = since(call)
            if response.is_success:
                reply = response.json()
                note_usage(call, reply.get("usage"))
                message = (reply.get("choices") or [{}])[0].get("message") or {}
                call["reply"] = json.dumps(
                    message.get("tool_calls") or message.get("content"),
                    ensure_ascii=False,
                )
        return response

    library.AsyncClient.send = metered_send


def is_act(event: dict) -> bool:
    """Whether an event is something done to the page, which waiting is not."""
    return event["type"] == "action" and event["action"]["action"] != "wait"


class Microphone:
    """A live microphone: a piece of sound at every moment, silence where no recording plays."""

    def __init__(self, client: Client) -> None:
        self.client = client
        self.sound = b""
        self.silent_chunks = 0
        self.has_sent = asyncio.Event()
        self.is_free = asyncio.Lock()

    async def run(self) -> None:
        size = CHUNK_SAMPLES * 2
        started = time.perf_counter()
        for number in count(1):
            chunk, self.sound = self.sound[:size], self.sound[size:]
            self.silent_chunks = 0 if chunk else self.silent_chunks + 1
            self.client.hear(chunk.ljust(size, b"\0"))
            self.has_sent.set()
            await asyncio.sleep(started + number * CHUNK_S - time.perf_counter())

    async def play(self, parts: tuple[str | float, ...], text: str = "") -> None:
        """Plays recordings and pauses in a row, notes when the words of a request ended, and returns once the gateway has heard enough silence to know it."""
        async with self.is_free:
            for part in parts:
                if isinstance(part, str):
                    with wave.open(str(RECORDINGS / f"{part}.wav")) as wav:
                        self.sound += wav.readframes(wav.getnframes())
                else:
                    self.sound += bytes(round(part * MIC_RATE) * 2)
            await self.sent(lambda: not self.sound)
            if text:
                self.client.note_said(text)
            await self.sent(lambda: self.silent_chunks >= SILENCE_CHUNKS)
            await self.client.is_heard.wait()

    async def sent(self, is_reached: Callable[[], bool]) -> None:
        while not is_reached():
            self.has_sent.clear()
            await self.has_sent.wait()


class Client:
    """The web client of one run, in place of a websocket: it says the user's words, answers questions and keeps every event."""

    # A script sends no Origin.
    headers: dict[str, str] = {}

    def __init__(self, task: Task) -> None:
        self.task = task
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()
        # Set while the gateway has taken every message and waits for the next one.
        self.is_heard = asyncio.Event()
        self.has_frame = asyncio.Event()
        self.has_acted = asyncio.Event()
        self.events: list[tuple[float, dict]] = []
        self.confirmations: list[dict] = []
        self.microphone = Microphone(self)
        self.reply: asyncio.Task | None = None

    async def accept(self) -> None:
        pass

    async def close(self, code: int = 1000) -> None:
        self.events.append((time.perf_counter(), {"type": "closed", "code": code}))

    async def receive(self) -> dict:
        if self.inbox.empty():
            self.is_heard.set()
        return await self.inbox.get()

    def send(self, message: dict) -> None:
        self.is_heard.clear()
        self.inbox.put_nowait(
            {"type": "websocket.receive", "text": json.dumps(message)}
        )

    def note_said(self, text: str) -> None:
        self.events.append((time.perf_counter(), {"type": "said", "text": text}))

    def hear(self, sound: bytes) -> None:
        self.is_heard.clear()
        self.inbox.put_nowait({"type": "websocket.receive", "bytes": sound})

    async def send_text(self, text: str) -> None:
        if text.startswith('{"type": "frame"'):
            self.has_frame.set()
            return
        event = json.loads(text)
        event.pop("summary", None)
        self.events.append((time.perf_counter(), event))
        if is_act(event):
            self.has_acted.set()
        elif event["type"] == "confirm_request":
            self.answer(event)
        elif event.get("kind") == "question":
            self.reply = asyncio.create_task(self.say_no_more(event["id"]))

    async def say_no_more(self, question_id: int) -> None:
        # Note (Jiaxin Deng): the request holds all that the task knows; a run that waits for more would only time out.
        async with self.microphone.is_free:
            self.send({"type": "question_response", "id": question_id, "text": NO_MORE})

    def answer(self, request: dict) -> None:
        action = request["action"]
        label = str(
            action.get("target")
            or action.get("element")
            or action.get("key")
            or action["action"]
        )
        expected = self.task.confirm != "none" and bool(
            re.search(self.task.confirm_on, label, re.IGNORECASE)
        )
        # Note (Jiaxin Deng): an unexpected question is approved, so it is counted without also failing the task.
        approved = not (expected and self.task.confirm == "decline")
        self.confirmations.append(
            {"label": label, "expected": expected, "approved": approved}
        )
        if expected and self.task.is_spoken:
            self.reply = asyncio.create_task(
                self.microphone.play((self.task.confirm_recording,))
            )
            return
        self.send({"type": "confirm", "id": request.get("id"), "ok": approved})

    def count_actions(self) -> int:
        return sum(is_act(event) for _, event in self.events)

    async def acted(self, count: int) -> None:
        while self.count_actions() < count:
            self.has_acted.clear()
            await self.has_acted.wait()


async def idle(server: ModuleType) -> None:
    """Returns once the gateway neither hears nor carries out a request."""
    while active := [
        task
        for task in (server.gateway.pending, server.gateway.task)
        if task and not task.done()
    ]:
        await asyncio.wait(active)


async def converse(task: Task, server: ModuleType, client: Client) -> None:
    """Says the task's utterances at their moments and returns once the last request has ended."""
    said_at = 0
    for utterance in task.utterances:
        waits = [asyncio.create_task(idle(server))]
        if utterance.after_actions is not None:
            count = said_at + utterance.after_actions
            waits.append(asyncio.create_task(client.acted(count)))
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        for wait in waits:
            wait.cancel()
        said_at = client.count_actions()
        if utterance.recordings:
            # Every time counts from the end of the words, as the user feels it.
            await client.microphone.play(utterance.recordings, utterance.text)
        else:
            client.note_said(utterance.text)
            client.send({"type": "text", "text": utterance.text})
            await client.is_heard.wait()
    await idle(server)
    if task.watch_s:
        await asyncio.sleep(task.watch_s)
        await idle(server)


async def run_once(
    server: ModuleType, task: Task, limit_s: float, calls: list[dict]
) -> dict:
    others = asyncio.all_tasks()
    calls.clear()
    await server.gateway.http.aclose()
    server.gateway = server.Gateway()
    server.START_URL = ",".join(task.urls)
    client, error = Client(task), None
    async with server.lifespan(server.app):
        tabs = server.gateway.tabs
        env = Env(tabs.page.context, list(tabs.pages))
        await env.context.set_offline(True)
        connection = asyncio.create_task(server.client_socket(client))
        await client.has_frame.wait()
        if task.is_spoken:
            microphone = asyncio.create_task(client.microphone.run())
        talk = asyncio.create_task(converse(task, server, client))
        await asyncio.wait(
            [talk, connection],
            timeout=limit_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        ended = time.perf_counter()
        if connection.done():
            error = f"the gateway closed the connection: {connection.exception()!r}"
        elif not talk.done():
            error = "timeout"
            client.send({"type": "stop"})
            await client.is_heard.wait()
        elif talk.exception():
            raise talk.exception()
        talk.cancel()
        if task.is_spoken:
            microphone.cancel()
        events = [(at, event) for at, event in client.events if at <= ended]
        samples = {
            name: list(values) for name, values in server.gateway.samples.items()
        }
        env.events = [event for _, event in events]
        for event in env.events:
            # Only what was answered to the last words counts.
            if event["type"] in ("said", "done"):
                env.answer = event.get("answer", "")
        check_raised = False
        try:
            state_ok, note = await judge(task, env)
        except Exception as failure:
            # The run error stays whatever the gateway already reported.
            state_ok, note = False, f"the check raised {failure!r}"[:300]
            check_raised = True
        client.inbox.put_nowait({"type": "websocket.disconnect"})
        await asyncio.wait([connection])
    leftovers = asyncio.all_tasks() - others - {asyncio.current_task()}
    for leftover in leftovers:
        leftover.cancel()
    await asyncio.gather(*leftovers, return_exceptions=True)

    raised = [event["message"] for event in env.events if event["type"] == "error"]
    error = error or (raised[-1].splitlines()[0][:300] if raised else None)
    return measured(task, client, events, calls, ended, error == "timeout") | {
        "ok": state_ok and error is None,
        "state_ok": state_ok,
        "note": note,
        "check_raised": check_raised,
        "error": error,
        "answer": env.answer,
        "interrupt_to_stop_ms": [
            round(value, 1) for value in samples["interrupt_to_stop_ms"]
        ],
        "asr_ms": [round(value, 1) for value in samples["asr_ms"]],
        "page_problems": env.problems,
    }


def action_line(event: dict) -> str:
    action = event["action"]
    values = [
        str(value)
        for name, value in action.items()
        if name not in ("target", "disabled") and value != ""
    ]
    status = event.get("status", "succeeded")
    message = event.get("message") or ""
    return " ".join(values) + (
        "" if status == "succeeded" else f"   {status.upper()}: {message}"
    )


def measured(
    task: Task,
    client: Client,
    events: list[tuple[float, dict]],
    calls: list[dict],
    ended: float,
    is_timeout: bool,
) -> dict:
    """The times and counts of one run; every time counts from the moment the first words were said."""
    said = [(at, event["text"]) for at, event in events if event["type"] == "said"]
    # The time can run out while the first recording still plays.
    said = said or [(ended, task.utterances[0].text)]
    start = said[0][0]
    acted = [at for at, event in events if is_act(event)]
    requests, gaps_ms = [], []
    for (at, text), (until, _) in zip(said, [*said[1:], (ended, "")]):
        # An action still under way for the words before is no answer to these: theirs come after their task event.
        begun = at if not requests else ended
        for when, event in reversed(events):
            # The recognizer has its own spelling of what was said.
            is_same = task.is_spoken or event.get("text") == text
            if when >= at and event["type"] == "task" and is_same:
                begun = when
        own = [when for when in acted if begun <= when <= until]
        first = own[0] if own else None
        gaps_ms += [milliseconds(a, b) for a, b in pairwise(own)]
        requests.append(
            {
                "text": text,
                "said_ms": milliseconds(start, at),
                "first_action_ms": first and milliseconds(at, first),
            }
        )
    endings = [(at, event) for at, event in events if event["type"] in ENDINGS]
    last_at, last = (
        endings[-1] if endings and not is_timeout else (ended, {"type": "timeout"})
    )
    calls = [
        {"at_ms": milliseconds(start, call["started"])}
        | {name: value for name, value in call.items() if name != "started"}
        for call in calls
        if call["started"] <= ended
    ]
    steps = [call for call in calls if call["kind"] == "step"]
    asked = client.confirmations
    return {
        "ending": last.get("status") or last["type"],
        "first_action_ms": requests[0]["first_action_ms"],
        "requests": requests,
        "gaps_ms": gaps_ms,
        "total_ms": milliseconds(start, last_at),
        "action_count": len(acted),
        "actions": [
            action_line(event)
            for _, event in events
            if event["type"] == "action"
            or event["type"] == "action_feedback"
            and event["status"] in ("failed", "skipped")
        ],
        "router_ms": [
            call.get("total_ms") for call in calls if call["kind"] == "router"
        ],
        "model_calls": len(steps),
        "prompt_tokens": sum(call.get("prompt_tokens", 0) for call in steps),
        "completion_tokens": sum(call.get("completion_tokens", 0) for call in steps),
        "calls": calls,
        "confirmations": asked,
        "confirmations_unexpected": sum(not one["expected"] for one in asked),
        "confirmation_missing": task.confirm != "none"
        and not any(one["expected"] for one in asked),
        "events": [
            {"at_ms": milliseconds(start, at), **event}
            for at, event in events
            if event["type"] != "phase"
        ],
    }


async def no_warm_up(*_: object) -> None:
    """In place of the gateway's warm-up, whose requests would count as those of the task."""


async def work() -> None:
    """A worker: imports the gateway once, then answers each job on stdin with one line on stdout."""
    replies, sys.stdout = sys.stdout, sys.stderr
    calls: list[dict] = []
    for library in HTTP_LIBRARIES:
        meter_model_calls(library, calls)
    sys.path.insert(0, str(gateway_root()))
    from gateway import config

    # Note (Jiaxin Deng): the server reads these when it is imported, as python -m gateway sets them.
    config.settings = config.Settings(
        **{
            name: os.environ[name.upper()]
            for name in config.Settings.model_fields
            if name.upper() in os.environ
        }
    )
    from gateway import server
    from gateway.session import gateway as session

    # Every event is in the row already, and parallel workers would share one session log.
    session.SESSION_LOG = Path(os.devnull)
    server.warm_up = no_warm_up
    tasks = {}
    print("ready", file=replies, flush=True)
    while line := await asyncio.to_thread(sys.stdin.readline):
        job = json.loads(line)
        if job["task"] not in tasks:
            tasks |= {task.id: task for task in load_tasks([job["family"]])}
        try:
            row = await run_once(server, tasks[job["task"]], job["limit_s"], calls)
        except Exception as error:
            row = {"error": f"{type(error).__name__}: {error}"[:300]}
        print(
            json.dumps(row, ensure_ascii=False, default=str), file=replies, flush=True
        )


def without_secrets(text: str) -> str:
    """The text without the login and the query of any web address in it."""
    text = re.sub(r"(https?://)[^/@\s\"]*@", r"\1", text)
    return re.sub(r"(https?://[^?\s\"'\\]*)\?[^\s\"'\\]*", r"\1", text)


class WorkerDied(Exception):
    pass


class Worker:
    """One worker process, started again if it hangs or dies."""

    def __init__(self, env: dict[str, str]) -> None:
        self.env = env
        self.process: asyncio.subprocess.Process | None = None

    async def start(self) -> None:
        self.log = tempfile.TemporaryFile()  # noqa: SIM115 - stop() closes it
        self.gateway = identify_gateway(Path(self.env["SGLIVE_GATEWAY_ROOT"]))
        self.process = await asyncio.create_subprocess_exec(
            *(sys.executable, str(HERE / "run.py"), "--worker"),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            env=self.env,
            limit=2**28,
        )
        await self.read(GRACE_S)

    async def read(self, limit_s: float) -> bytes:
        try:
            line = await asyncio.wait_for(self.process.stdout.readline(), limit_s)
        except TimeoutError:
            line = b""
        if line:
            return line
        code = self.process.returncode
        tail = await self.stop()
        raise WorkerDied(
            f"worker {'hung' if code is None else 'died'}: {tail or 'no output'}"
        )

    async def run(self, job: dict) -> dict:
        try:
            if self.process is None:
                await self.start()
            self.process.stdin.write((json.dumps(job) + "\n").encode())
            line = await self.read(job["limit_s"] + GRACE_S)
            return json.loads(without_secrets(line.decode()))
        except WorkerDied as error:
            return {"error": without_secrets(str(error))}

    async def stop(self) -> str:
        """Ends the process, by force if it is stuck, and returns the last lines it logged."""
        if self.process is None:
            return ""
        process, self.process = self.process, None
        # A worker that is waiting for a job ends when its input does.
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            process.kill()
            await process.wait()
        with self.log:
            self.log.seek(0)
            return self.log.read().decode(errors="replace").strip()[-300:]


def identify_gateway(root: Path) -> dict:
    """Which code a run used: the commit, whether it was changed since, and a hash of the source itself."""

    def git(*words: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *words], capture_output=True, text=True
        ).stdout.strip()

    return {
        "root": str(root),
        "commit": git("rev-parse", "--short=12", "HEAD") or None,
        "changed": bool(git("status", "--porcelain", "--", "gateway")),
        "hash": digest(sorted((root / "gateway").rglob("*.py"))),
    }


def setting_names(root: Path) -> set[str]:
    """The gateway's settings: the fields of its config.py and the variables it reads."""
    return {
        name.upper()
        for path in (root / "gateway").rglob("*.py")
        for found in re.findall(
            r"[\"']([A-Z][A-Z0-9_]+)[\"']|^    (\w+): .*= option\(",
            path.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        for name in found
        if name
    }


def recorded_env(env: dict[str, str]) -> dict[str, str]:
    """The settings that are set, without the value of any secret."""
    names = setting_names(Path(env["SGLIVE_GATEWAY_ROOT"]))
    return {
        name: "(set)" if SECRET.search(name) else without_secrets(env[name])
        for name in sorted(names)
        if name in env
    }


def brief(row: dict) -> str:
    def show(value: float | None) -> str:
        return "    -" if value is None else f"{value / 1000:5.1f}"

    return (
        f"{'ok  ' if row['ok'] else 'FAIL'} {row['task']:<34} run {row['run']}  "
        f"first {show(row['first_action_ms'])}s  total {show(row['total_ms'])}s  {row['action_count']:2} actions  "
        + (row["error"] or row["note"])[:110]
    )


async def main(args: argparse.Namespace, overrides: dict[str, str]) -> int:
    tasks = select_tasks(args.family, args.tasks)
    if not (args.family or args.tasks):
        # These need a speech recognizer, so they run only when named.
        tasks = [task for task in tasks if not task.is_spoken]
    env = {
        **os.environ,
        "SGLIVE_GATEWAY_ROOT": str(gateway_root()),
        **overrides,
        **FIXED_ENV,
        "PYTHONIOENCODING": "utf-8",
    }
    # Note (Jiaxin Deng): a whole round of tasks before the next one, so a slow spell of the server falls on all tasks alike.
    jobs = [(run, task) for run in range(args.runs) for task in tasks]
    common = {
        "schema": SCHEMA,
        "variant": args.variant,
        "parallel": args.parallel,
        "env": recorded_env(env),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed, failures, was_measured = 0, Counter(), False

    async def serve(worker: Worker, queue: Iterator[tuple[int, Task]]) -> None:
        nonlocal passed, was_measured
        for run, task in queue:
            limit_s = args.time_limit or task.time_limit_s
            began = time.strftime("%Y-%m-%dT%H:%M:%S")
            found = await worker.run(
                {"task": task.id, "family": task.family, "limit_s": limit_s}
            )
            row = {
                **common,
                "time": began,
                "task": task.id,
                "family": task.family,
                "tags": task.all_tags,
                "language": task.language,
                "run": run,
                "min_actions": task.min_actions,
                "time_limit_s": limit_s,
                "task_hash": task.content_hash,
                "gateway": worker.gateway,
                **UNMEASURED,
                **found,
            }
            with open(args.out, "a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            passed += row["ok"]
            was_measured = was_measured or row["total_ms"] is not None
            if not row["ok"]:
                failures[task.id] += 1
            print(brief(row), flush=True)

    workers = [Worker(env) for _ in range(min(args.parallel, len(jobs)))]
    # Importing the gateway takes seconds of CPU, so nothing is timed until every worker has done it.
    await asyncio.gather(
        *(worker.start() for worker in workers), return_exceptions=True
    )
    queue = iter(jobs)
    try:
        await asyncio.gather(*(serve(worker, queue) for worker in workers))
    finally:
        await asyncio.gather(*(worker.stop() for worker in workers))
    print(f"{passed}/{len(jobs)} runs passed, written to {args.out}")
    for name, count in failures.items():
        print(f"  {name} failed {count}/{args.runs}")
    # Nothing measured at all means a broken setup, not a weak agent.
    return 0 if was_measured else 1


def parse_arguments() -> tuple[argparse.Namespace, dict[str, str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--family", default="", help="comma-separated; default all")
    parser.add_argument("--tasks", default="", help="comma-separated ids, or quick")
    parser.add_argument("--runs", type=int, default=1, help="runs of every task")
    parser.add_argument("--parallel", type=int, default=1, help="runs at the same time")
    parser.add_argument("--variant", default="base", help="name of what is measured")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a setting of the gateway; repeat for more",
    )
    parser.add_argument(
        "--time-limit", type=float, help="seconds for a run, in place of the task's own"
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="JSON lines file to append to; default results/<variant>.jsonl",
    )
    args = parser.parse_args()
    args.out = args.out or HERE / "results" / f"{args.variant}.jsonl"
    if any("=" not in setting for setting in args.env):
        parser.error("--env takes NAME=VALUE")
    overrides = dict(setting.split("=", 1) for setting in args.env)
    if fixed := FIXED_ENV.keys() & overrides:
        parser.error(f"fixed for every run: {', '.join(sorted(fixed))}")
    if unknown := overrides.keys() - setting_names(gateway_root()):
        parser.error(f"not a setting of the gateway: {', '.join(sorted(unknown))}")
    if args.runs < 1 or args.parallel < 1:
        parser.error("--runs and --parallel must be at least 1")
    return args, overrides


if __name__ == "__main__":
    # A Windows console may not be able to print Chinese notes otherwise.
    sys.stdout.reconfigure(encoding="utf-8")
    arguments, settings = parse_arguments()
    sys.exit(asyncio.run(work() if arguments.worker else main(arguments, settings)))
