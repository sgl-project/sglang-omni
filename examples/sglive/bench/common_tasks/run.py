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
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Iterator
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    from gateway.executor.executor import Executor, Ignored

# The scripts run from any folder, and never import a module by its bare name.
sys.path[0] = str(Path(__file__).resolve().parent.parent)

from common_tasks.core import (  # noqa: E402
    HERE,
    Env,
    Task,
    action_text,
    digest,
    gateway_root,
    judge,
    load_tasks,
    select_tasks,
)
from common_tasks.session import (  # noqa: E402
    CLARIFY,
    CORRECTIONS,
    RECALL,
    Gateways,
    Job,
    plan,
    release,
    take,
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
    "identical_resubmits": None,
    "identical_chat_sends": None,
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
    "questions": [],
    "questions_unexpected": 0,
    "interrupt_to_stop_ms": [],
    "page_problems": [],
    "earlier_tasks": None,
    "events": [],
}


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


def meter_model_calls(
    library: ModuleType, calls: list[dict], utterances: list[str]
) -> None:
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
        if kind == "step" and utterances:
            # Keep evidence of delivery without saving prompts or screenshots.
            text = "\n".join(
                part["text"]
                for message in body["messages"]
                if isinstance(message["content"], list)
                for part in message["content"]
                if part.get("type") == "text"
            )
            call["utterances"] = [
                i for i, words in enumerate(utterances) if words in text
            ]
        if kind == "step" and isinstance(body.get("rid"), str):
            call["rid"] = body["rid"]
        else:
            pass
        calls.append(call)
        try:
            response = await send(client, request, stream=stream, **options)
        except BaseException as error:
            call.update(error=type(error).__name__, total_ms=since(call))
            raise
        call["status"] = response.status_code
        if stream and not response.is_closed:
            response.stream = MeteredStream(response.stream, call)
        else:
            call["total_ms"] = since(call)
            if not stream and response.is_success:
                reply = response.json()
                note_usage(call, reply.get("usage"))
                message = (reply.get("choices") or [{}])[0].get("message") or {}
                call["reply"] = json.dumps(
                    message.get("tool_calls") or message.get("content"),
                    ensure_ascii=False,
                )
            else:
                pass
        return response

    library.AsyncClient.send = metered_send


def is_act(event: dict) -> bool:
    """Whether an event is something done to the page, which waiting is not."""
    return event["type"] == "action" and event["action"]["action"] != "wait"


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
        self.questions: list[dict[str, str | bool]] = []
        self.clarification_answered = False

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

    def say(self, text: str) -> None:
        self.events.append((time.perf_counter(), {"type": "said", "text": text}))
        self.send({"type": "text", "text": text})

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
            if event.get("resume") is True:
                # A paused-task recovery prompt is not a model clarification; reply without logging or spending the clarify reply.
                self.send(
                    {"type": "question_response", "id": event["id"], "text": NO_MORE}
                )
            else:
                self.answer_question(event)
        else:
            pass

    def answer_question(self, request: dict) -> None:
        clarification_reply = getattr(self.task, "clarification_reply", None)
        if isinstance(clarification_reply, str) and not self.clarification_answered:
            # Clarify tasks answer the first question without matching its wording and log it for review.
            self.clarification_answered = True
            expected = True
            reply_text = clarification_reply
        else:
            # Note (Jiaxin Deng): the request holds all that the task knows; a run that waits for more would only time out.
            expected = False
            reply_text = NO_MORE
        self.questions.append(
            {
                "text": str(request.get("text") or ""),
                "reply": reply_text,
                "expected": expected,
                "before_action": not any(is_act(one) for _, one in self.events),
            }
        )
        self.send(
            {"type": "question_response", "id": request["id"], "text": reply_text}
        )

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
        client.say(utterance.text)
        await client.is_heard.wait()
    await idle(server)


async def handoff(task: Task, server: ModuleType, client: Client, env: Env) -> Executor:
    """Hold planning during the unscored actions, then let the gateway handle all further input."""
    from common_tasks.families.corrections import CASES, like, likes, prepare, skipped
    from gateway.session.memory import EventKind

    gateway = server.gateway
    code, arm = task.id.split(".")[1].split("_")
    history = CASES[code].history
    started = asyncio.Event()
    run_task = gateway.run_task

    async def hold(
        executor: Executor, run: Awaitable[str | Ignored | None]
    ) -> str | Ignored | None:
        # A late probe also scripts the first actions for the first change. The gateway
        # would normally adopt that change on the first action chosen by the model.
        if executor.accept_request:
            await executor.accept_request()
            executor.accept_request = None
        executor.may_act.unpaused.clear()
        started.set()
        return await run_task(executor, run)

    count = 2 if arm == "late" else 1
    with patch.object(gateway, "run_task", hold):
        for index in range(count):
            started.clear()
            client.say(task.utterances[index].text)
            await started.wait()
            executor = gateway.executor
            if index == 0:
                await prepare(env, code)
            else:
                await like(env, "9:31")
                if (await env.state())["changes"] != likes("9:10", "9:31"):
                    raise ValueError("missing second checkpoint")
            for line in history:
                gateway.memory.record(EventKind.ACTION, line)
                gateway.task_actions.append(line)
                executor.history.append(line)

    if code == "c05" and arm == "dynamic":
        sent = False

        def changed(state: dict) -> None:
            nonlocal sent
            if not sent and skipped(state["changes"]):
                sent = True
                client.say(task.utterances[2].text)

        await env.page.expose_function("onTaskChange", changed)

    client.events.append(
        (time.perf_counter(), {"type": "handoff", "actions": list(history) * count})
    )
    if len(task.utterances) == count:
        executor.may_act.unpaused.set()
    else:
        client.say(task.utterances[count].text)
    return executor


async def after_handoff(server: ModuleType, client: Client, held: Executor) -> None:
    gateway = server.gateway
    # The router can ignore a change and leave the original executor in charge.
    if not held.may_act.unpaused.is_set():
        await client.is_heard.wait()
        if gateway.pending:
            await asyncio.wait([gateway.pending])
        if gateway.executor is held:
            held.may_act.unpaused.set()
    # A page change can send another request while the previous one is ending.
    while True:
        await client.is_heard.wait()
        await idle(server)
        if client.is_heard.is_set():
            return


async def run_once(
    gateways: Gateways,
    task: Task,
    limit_s: float,
    calls: list[dict],
    session: str | None,
) -> dict:
    server, others = gateways.server, asyncio.all_tasks()
    calls.clear()
    client, error = Client(task), None
    async with gateways.open(task, session):
        earlier_tasks = gateways.task_count
        tabs = server.gateway.tabs
        env = Env(tabs.page.context, list(tabs.pages))
        await env.context.set_offline(True)
        connection = asyncio.create_task(server.client_socket(client))
        await client.has_frame.wait()
        if task.family == CORRECTIONS:
            try:
                async with asyncio.timeout(30):
                    held = await handoff(task, server, client, env)
            except Exception:
                client.inbox.put_nowait({"type": "websocket.disconnect"})
                await asyncio.gather(connection, return_exceptions=True)
                raise
            talk = asyncio.create_task(after_handoff(server, client, held))
        else:
            talk = asyncio.create_task(converse(task, server, client))
        await asyncio.wait(
            [talk, connection],
            timeout=limit_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        ended = time.perf_counter()
        events = [(at, event) for at, event in client.events if at <= ended]
        samples = {
            name: list(values) for name, values in server.gateway.samples.items()
        }
        if connection.done():
            error = f"the gateway closed the connection: {connection.exception()!r}"
        elif not talk.done():
            error = "timeout"
            client.send({"type": "stop"})
            await client.is_heard.wait()
        elif talk.exception():
            raise talk.exception()
        talk.cancel()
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
        if session:
            release(env)
            await idle(server)
            # The gateway lives on, and so must all it has started: its preview ends for good if a title it waits for is cancelled.
            others = asyncio.all_tasks()
        else:
            pass
    leftovers = asyncio.all_tasks() - others - {asyncio.current_task()}
    for leftover in leftovers:
        leftover.cancel()
    await asyncio.gather(*leftovers, return_exceptions=True)

    raised = [event["message"] for event in env.events if event["type"] == "error"]
    error = error or (raised[-1].splitlines()[0][:300] if raised else None)
    return measured(task, client, events, calls, ended, error == "timeout") | {
        "ok": state_ok and error is None,
        "state_ok": state_ok,
        "identical_resubmits": env.identical_resubmits,
        "identical_chat_sends": env.identical_chat_sends,
        "note": note,
        "check_raised": check_raised,
        "error": error,
        "answer": env.answer,
        "interrupt_to_stop_ms": [
            round(value, 1) for value in samples["interrupt_to_stop_ms"]
        ],
        "page_problems": env.problems,
        "earlier_tasks": earlier_tasks,
    }


def action_line(event: dict) -> str:
    action = event["action"]
    status = event.get("status", "succeeded")
    message = event.get("message") or ""
    return action_text(action) + (
        "" if status == "succeeded" else f"   {status.upper()}: {message}"
    )


def action_lines(events: list[tuple[float, dict]]) -> list[str]:
    """Keep one line per action and the original events for timing."""
    lines = []
    current = None
    for _, event in events:
        if event["type"] == "action":
            current = event
            lines.append(action_line(event))
        elif (
            event["type"] == "action_text"
            and current is not None
            and current.get("action_id") == event["action_id"]
        ):
            lines[-1] = action_line(current | {"action": event["action"]})
        elif event["type"] == "action_feedback" and event["status"] in (
            "failed",
            "skipped",
        ):
            lines.append(action_line(event))
            current = None
        else:
            pass
    return lines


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
    start = said[0][0]
    acted = [at for at, event in events if is_act(event)]
    requests, gaps_ms = [], []
    for (at, text), (until, _) in zip(said, [*said[1:], (ended, "")]):
        # An action still under way for the words before is no answer to these: theirs come after their task event.
        begun = at if not requests else ended
        for when, event in reversed(events):
            if when >= at and event["type"] == "task" and event["text"] == text:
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
    questions = client.questions
    return {
        "ending": last.get("status") or last["type"],
        "first_action_ms": milliseconds(start, acted[0]) if acted else None,
        "requests": requests,
        "gaps_ms": gaps_ms,
        "total_ms": milliseconds(start, last_at),
        "action_count": len(acted),
        "actions": action_lines(events),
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
        "questions": questions,
        "questions_unexpected": sum(not one["expected"] for one in questions),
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
    utterances: list[str] = []
    for library in HTTP_LIBRARIES:
        meter_model_calls(library, calls, utterances)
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
    gateways = Gateways(server)
    tasks = {}
    print("ready", file=replies, flush=True)
    while line := await asyncio.to_thread(sys.stdin.readline):
        job = json.loads(line)
        if job["task"] not in tasks:
            tasks |= {task.id: task for task in load_tasks([job["family"]])}
        task = tasks[job["task"]]
        utterances[:] = (
            [u.text for u in task.utterances] if task.family == CORRECTIONS else []
        )
        try:
            row = await run_once(gateways, task, job["limit_s"], calls, job["session"])
        except Exception as error:
            row = {"error": f"{type(error).__name__}: {error}"[:300]}
        print(
            json.dumps(row, ensure_ascii=False, default=str), file=replies, flush=True
        )
    await gateways.close()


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
    env = {
        **os.environ,
        "SGLIVE_GATEWAY_ROOT": str(gateway_root()),
        **overrides,
        **FIXED_ENV,
        "PYTHONIOENCODING": "utf-8",
    }
    if not (args.family or args.tasks):
        tasks = [
            task for task in tasks if task.family not in (RECALL, CLARIFY, CORRECTIONS)
        ]
    elif any(task.family == CORRECTIONS for task in tasks):
        if args.session or any(task.family != CORRECTIONS for task in tasks):
            raise SystemExit("run corrections by itself, in fresh sessions")
        if not args.tasks:
            tasks = [task for task in tasks if not task.id.endswith("_late")]
        # Planning before the initial request is adopted would use the screen before the checkpoint.
        env["SPECULATE"] = "0"
    elif args.session and any(task.family == RECALL for task in tasks):
        raise SystemExit(f"--session is not for {RECALL}: its sessions are given")
    else:
        pass
    sessions = plan(tasks, args.runs, args.session, args.order)
    jobs = [job for session in sessions for job in session]
    common = {
        "schema": SCHEMA,
        "variant": args.variant,
        "parallel": args.parallel,
        "env": recorded_env(env),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    passed, failures, was_measured = 0, Counter(), False

    async def serve(worker: Worker, queue: Iterator[Job]) -> None:
        nonlocal passed, was_measured
        for run, session, task in queue:
            limit_s = args.time_limit or task.time_limit_s
            began = time.strftime("%Y-%m-%dT%H:%M:%S")
            found = await worker.run(
                {
                    "task": task.id,
                    "family": task.family,
                    "limit_s": limit_s,
                    "session": session,
                }
            )
            row = {
                **common,
                "time": began,
                "task": task.id,
                "family": task.family,
                "tags": task.all_tags,
                "language": task.language,
                "run": run,
                "session": session,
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

    workers = [Worker(env) for _ in range(min(args.parallel, len(sessions)))]
    # Importing the gateway takes seconds of CPU, so nothing is timed until every worker has done it.
    await asyncio.gather(
        *(worker.start() for worker in workers), return_exceptions=True
    )
    queue = iter(sessions)
    try:
        await asyncio.gather(*(serve(worker, take(queue)) for worker in workers))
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
    parser.add_argument(
        "--session",
        type=int,
        default=0,
        metavar="N",
        help="N tasks one after the other in one session; default a session for each",
    )
    parser.add_argument(
        "--order", type=int, default=0, help="number of the first order for --session"
    )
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
    if args.session < 0:
        parser.error("--session must not be negative")
    else:
        pass
    return args, overrides


if __name__ == "__main__":
    # A Windows console may not be able to print Chinese notes otherwise.
    sys.stdout.reconfigure(encoding="utf-8")
    arguments, settings = parse_arguments()
    sys.exit(asyncio.run(work() if arguments.worker else main(arguments, settings)))
