"""Interleave native desktop gateway runs against a reproducible task fixture."""

import argparse
import array
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from collections import Counter
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import websockets
import yaml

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

GATEWAY_BOOTSTRAP = """
import asyncio, contextvars, json, os, runpy, sys, threading, time
from contextlib import asynccontextmanager
from gateway import config
config.settings = config.from_command_line()
from gateway.executor import requests as request_module
model_call = request_module.model_call
call_starts = {}
first_text = {}
current_call = contextvars.ContextVar("qualification_call", default=None)
baseline_timing = not hasattr(request_module, "MODEL_TIMING")
@asynccontextmanager
async def measured_call(kind):
    started = time.monotonic_ns()
    call_id = None
    try:
        async with model_call(kind) as call_id:
            call_starts[call_id] = started
            token = current_call.set(call_id)
            try:
                yield call_id
            finally:
                current_call.reset(token)
    finally:
        call_starts.pop(call_id, None)
        first_text.pop(call_id, None)
request_module.model_call = measured_call
if baseline_timing:
    lines = request_module.sse_lines
    async def measured_lines(reply):
        async for line in lines(reply):
            call_id = current_call.get()
            if call_id and call_id not in first_text and line.startswith("data:"):
                try:
                    data = json.loads(line[5:])
                    if any(choice.get("delta", {}).get("content") for choice in data.get("choices", [])):
                        first_text[call_id] = time.monotonic_ns()
                except (ValueError, AttributeError, TypeError):
                    pass
            yield line
    request_module.sse_lines = measured_lines
from gateway import server
diagnostic_log = open(os.environ["SGLIVE_QUALIFICATION_DIAGNOSTICS"], "a", buffering=1)
log_lock = threading.Lock()
def observe(event):
    if event["type"] in DIAGNOSTIC_EVENTS or event["type"] in ("model_call", "qualification_dispatch"):
        if event["type"] == "model_call":
            started = call_starts.pop(event["id"], None)
            if started is not None:
                event.setdefault("sent_monotonic_ns", started)
                event.setdefault("ended_monotonic_ns", time.monotonic_ns())
                if baseline_timing and event.get("first_text_ms") is None and event["id"] in first_text:
                    event["first_text_ms"] = (first_text[event["id"]] - started) / 1e6
        turn = TURN.get()
        with log_lock:
            diagnostic_log.write(json.dumps({"observed_ns": time.monotonic_ns(),
                "turn": event.get("turn") or (turn.id if turn else None), "event": event}) + "\\n")
if hasattr(server.gateway, "observer"):
    server.gateway.observer = observe
else:
    broadcast = server.gateway.broadcast
    async def measured_broadcast(event):
        observe(event)
        await broadcast(event)
    server.gateway.broadcast = measured_broadcast
from gateway.executor.prefill import FramePrefill
from gateway.executor.browser import changed_line
from gateway.executor.screen import history_parts
import hashlib
warm = FramePrefill.warm
claim = FramePrefill.claim
close = FramePrefill.close
from weakref import WeakKeyDictionary
draft_parts = WeakKeyDictionary()

def request_parts(body):
    messages = body.get("messages", [])
    images, controls, history, remaining = [], [], [], []
    for message in messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, list):
            remaining.append(message)
            continue
        for part in content:
            if part.get("type") == "image_url":
                images.append(part)
            elif part.get("type") == "text":
                prefix, marker, actions = part["text"].partition("Actions already done for what the user now says:\\n")
                lines = prefix.splitlines(keepends=True)
                controls.extend(line for line in lines if line.startswith("#"))
                history.append(actions)
                remaining.append("".join(line for line in lines if not line.startswith("#")) + marker)
            else:
                remaining.append(part)
    remaining.append({key: value for key, value in body.items() if key != "messages"})
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).digest()
    latest = history[-1].splitlines() if history else []
    feedback = history_parts(latest[changed_line(latest)])[1] if latest else ""
    note = next((part for part in feedback.split("   ") if part.startswith("NO EFFECT:")), None)
    return tuple(map(digest, (images, controls, history, remaining))), digest(note) if note else None

def measured_warm(self, body, *args, **kwargs):
    key = request_module.request_key(body)
    previous = self.replies.get(key)
    result = warm(self, body, *args, **kwargs)
    reply = self.replies.get(key)
    if reply is not None and reply is not previous and getattr(reply, "origin", "post_action") == "post_action":
        turn = TURN.get()
        draft_parts[reply] = request_parts(body), turn.id if turn else None
    return result

def measured_close(self):
    for reply in self.replies.values():
        draft_parts.pop(reply, None)
    return close(self)

async def measured_claim(self, body, *args, **kwargs):
    key = request_module.request_key(body)
    reply = self.replies.get(key)
    if reply is None:
        reply = next((item for item in self.replies.values()
            if getattr(item, "origin", "post_action") == "post_action"), None)
    previous = draft_parts.pop(reply, None) if reply is not None else None
    turn = TURN.get()
    if previous is not None and previous[1] == (turn.id if turn else None) and not getattr(reply, "outcome", None):
        current = request_parts(body)
        changes = [a != b for a, b in zip(previous[0][0], current[0])]
        old_note, new_note = previous[0][1], current[1]
        note_change = (
            None if old_note == new_note else
            "added" if old_note is None else
            "removed" if new_note is None else "changed"
        )
        draft_key = next(key for key, item in self.replies.items() if item is reply)
        with log_lock:
            diagnostic_log.write(json.dumps({"observed_ns": time.monotonic_ns(),
                "turn": turn.id if turn else None, "event": {"type": "draft_comparison",
            "request_key": draft_key.hex(), "claim_key": key.hex(),
            "draft_state": getattr(reply, "outcome", None) or ("sent" if reply.is_sent else "scheduled"),
            **dict(zip(("screenshot_changed", "controls_changed", "history_changed", "context_changed"), changes)),
            "no_effect_changed": old_note != new_note, "no_effect_change": note_change}}) + "\\n")
    return await claim(self, body, *args, **kwargs)

FramePrefill.warm = measured_warm
FramePrefill.claim = measured_claim
FramePrefill.close = measured_close
from gateway.desktop.macos import DesktopPage
from gateway.executor.requests import TURN
from gateway.desktop import macos
if not hasattr(DesktopPage, "capture_sample"):
    screenshot = macos.screenshot
    def measured_screenshot(*args, **kwargs):
        started = time.monotonic_ns()
        succeeded = False
        try:
            result = screenshot(*args, **kwargs)
            succeeded = True
            return result
        finally:
            elapsed = (time.monotonic_ns() - started) / 1e6
            observe({"type": "capture_timing", "count": 1,
                "capture_source": "capture_to_jpeg_ready",
                "capture_to_jpeg_ready_ms": elapsed if succeeded else None,
                "capture_attempt_ms": elapsed, "capture_failed": not succeeded})
    macos.screenshot = measured_screenshot
    elements = DesktopPage.elements
    async def measured_elements(self, *args, **kwargs):
        started = time.monotonic_ns()
        try:
            return await elements(self, *args, **kwargs)
        finally:
            observe({"type": "ax_timing", "count": 1,
                "traversal_ms": (time.monotonic_ns() - started) / 1e6})
    DesktopPage.elements = measured_elements
import Quartz as Q
import ApplicationServices as AX
posted = contextvars.ContextVar("qualification_dispatch", default=None)
def mark():
    times = posted.get()
    if times is not None and not times:
        times.append(time.monotonic_ns())
post = Q.CGEventPost
def measured_post(tap, event):
    if Q.CGEventGetType(event) in (Q.kCGEventLeftMouseDown, Q.kCGEventRightMouseDown, Q.kCGEventKeyDown, Q.kCGEventScrollWheel):
        mark()
    return post(tap, event)
Q.CGEventPost = measured_post
perform = AX.AXUIElementPerformAction
def measured_perform(element, action):
    if action == "AXPress":
        mark()
    return perform(element, action)
AX.AXUIElementPerformAction = measured_perform
set_attribute = AX.AXUIElementSetAttributeValue
def measured_set(element, attribute, value):
    if attribute == "AXSelectedText":
        mark()
    return set_attribute(element, attribute, value)
AX.AXUIElementSetAttributeValue = measured_set
original = DesktopPage.act
async def measured(self, *args, **kwargs):
    started = time.monotonic_ns()
    times = []
    token = posted.set(times)
    status = "failed"
    try:
        result = await original(self, *args, **kwargs)
        status = "completed"
        return result
    finally:
        posted.reset(token)
        ended = time.monotonic_ns()
        turn = TURN.get()
        if turn:
            await turn.emit({"type": "qualification_dispatch", "action_entry_ns": started,
                "os_dispatch_ns": times[0] if times else None, "ended_ns": ended, "status": status})
DesktopPage.act = measured
runpy.run_module("gateway", run_name="__main__")
""".replace(
    "DIAGNOSTIC_EVENTS", repr(tuple(sorted(DIAGNOSTIC_EVENTS)))
)


def arm_features(arm: str, phase: str) -> dict:
    candidate = arm == "candidate"
    if arm in ("A", "B", "C", "D"):
        return {
            "LISTEN_PREFILL": str(int(arm in ("B", "D"))),
            "LISTEN_AHEAD": str(int(arm in ("C", "D"))),
            "EXECUTOR_EVENT_DRIVEN": "1",
        }
    return {
        "LISTEN_AHEAD": "0",
        "LISTEN_PREFILL": str(int(candidate and phase == "M4")),
        "EXECUTOR_EVENT_DRIVEN": str(int(candidate and phase in ("M3", "M4"))),
    }


def arm_environment(arm: str, phase: str) -> dict:
    env = os.environ.copy()
    features = arm_features(arm, phase)
    for key in (
        *features,
        "SGLIVE_REVIEW_REPEAT",
        "SGLIVE_CLICK_SEQUENCE_HINT",
        "FRONT_DELEGATE",
        "EXPLICIT_CLICK_COUNT",
        "CLICK_MARK",
        "SOPHON_MODE",
    ):
        env.pop(key, None)
    env.update(features)
    return env


CONFIG_CHECK = """
import json, os
from gateway import config
config.settings = config.from_command_line()
from gateway.session import listen_ahead, speech
from gateway.executor import executor
from gateway.executor.options import STYLE
from gateway.model_profiles import model_profile
from gateway.executor.requests import is_own_server
from gateway.session.options import VISION_MODEL, VISION_URL
supported = STYLE == "line" and not model_profile(VISION_MODEL).anthropic_api
prefill = supported and speech.LISTEN_PREFILL and is_own_server(VISION_URL)
policy = prefill, supported and listen_ahead.LISTEN_AHEAD and not prefill
print(json.dumps({
    **config.settings.model_dump(mode="json"),
    "LISTEN_AHEAD": listen_ahead.LISTEN_AHEAD,
    "LISTEN_PREFILL": speech.LISTEN_PREFILL,
    "EXECUTOR_EVENT_DRIVEN": executor.EVENT_DRIVEN,
    "effective_native_listen": {
        "supported": supported, "prefill": policy[0], "ahead": policy[1]
    },
}))
"""


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def source(root: Path) -> dict:
    def git(*arguments: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(root), *arguments], text=True
        ).strip()

    return {
        "sha": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
    }


class ScriptedModel(BaseHTTPRequestHandler):
    fixture: dict
    state_path: Path | None = None

    def log_message(self, format, *args):
        pass

    def do_POST(self):
        if self.path.endswith("/audio/transcriptions"):
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps({"text": self.fixture["transcript"]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        body = (
            json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.endswith("/chat/completions")
            else None
        )
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        messages = json.dumps(body.get("messages", []), ensure_ascii=False)
        has_image = '"image_url"' in messages
        if body.get("tools") and not has_image:
            payload = json.dumps(
                {
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "route",
                                        "type": "function",
                                        "function": {"name": "look", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        response = ""
        if has_image:
            if (
                self.state_path
                and self.state_path.exists()
                and self.fixture["transcript"] in messages
            ):
                state = json.loads(self.state_path.read_text())
                response = scripted_fixture_response(
                    self.fixture["scenario"], messages, state["point"]
                )
            elif (
                "scripted_actions" in self.fixture
                and self.fixture["transcript"] in messages
            ):
                history = messages.partition(
                    "Actions already done for what the user now says:"
                )[2]
                response = (
                    "done Finished."
                    if history and "none" not in history
                    else self.fixture["scripted_actions"][0]
                ) + "\n"
            else:
                response = "done warm\n"
        if body.get("stream"):
            payload = (
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {"delta": {"content": response}, "finish_reason": None}
                        ]
                    }
                )
                + "\n\n"
                + 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
                + "data: [DONE]\n\n"
            ).encode()
            content_type = "text/event-stream"
        else:
            payload = json.dumps(
                {
                    "choices": [
                        {"message": {"content": response}, "finish_reason": "stop"}
                    ]
                }
            ).encode()
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(
            b'{"data":[{"id":"scripted"}],"loads":[{"num_running_reqs":0,"num_waiting_reqs":0,"num_total_tokens":0}]}'
        )


def fixture_command(command: list[str], directory: Path) -> bool:
    return (
        subprocess.run(
            [part.replace("{workdir}", str(directory)) for part in command],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


def scripted_fixture_response(scenario: str, messages: str, point: list) -> str:
    """Derive progress from the supplied controls or committed action history."""
    if "SGLivePending" in messages:
        stage, pending = 0, True
    elif "SGLiveStage2" in messages:
        stage, pending = 2, False
    elif "SGLiveStage1" in messages:
        stage, pending = 1, False
    elif "SGLiveStage0" in messages:
        stage, pending = 0, False
    elif scenario == "static":
        history = messages.partition(
            "Actions already done for what the user now says:"
        )[2]
        stage, pending = int("Advance" in history), False
    else:
        return ""
    return fixture_response(
        scenario, {"stage": stage, "pending": pending, "point": point}
    )


def fixture_response(scenario: str, state: dict) -> str:
    """Answer from actual application state; requests never advance the fixture."""
    stage = state["stage"]
    if state["pending"]:
        return "wait\n"
    if scenario == "pure_wait":
        return "done Finished.\n"
    if stage == 0:
        x, y = state["point"]
        click = f"click {x} {y} Advance\n"
        return click + ("wait\n" if scenario == "mixed_wait" else "")
    if scenario == "workflow" and stage == 1:
        return "type hello\n"
    return "done Finished.\n"


@contextmanager
def native_fixture(scenario: str, directory: Path):
    state = directory / "state.json"
    state.unlink(missing_ok=True)
    log = (directory / "fixture.log").open("a")
    process = subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).with_name("qualification_fixture.py")),
            "--scenario",
            scenario,
            "--state",
            str(state),
        ],
        stdout=log,
        stderr=log,
    )
    try:
        deadline = time.monotonic() + 10
        while (
            not state.exists()
            and process.poll() is None
            and time.monotonic() < deadline
        ):
            time.sleep(0.05)
        if not state.exists():
            raise RuntimeError("Fixture failed to start; inspect fixture.log")
        yield state
    finally:
        process.terminate()
        process.wait(timeout=5)
        log.close()


def verify_fixture(scenario: str, state: Path, cancelled: bool) -> bool:
    value = json.loads(state.read_text())
    if scenario == "interrupt":
        return cancelled and value["clicks"] == 1
    if scenario == "workflow":
        return value["stage"] == 2 and value["text"] == "hello" and value["clicks"] == 1
    return value["stage"] == 1 and value["clicks"] == (
        0 if scenario == "pure_wait" else 1
    )


def exposure(
    events: list,
    scenario: str | None,
    phase: str,
    previous: dict,
    arm=None,
    mode="scripted",
) -> dict:
    snapshot = {
        key: max(previous.get(key, 0), max((e.get(key, 0) for e in events), default=0))
        for key in ("stream_starts", "stream_stops", "stream_reads")
    }
    snapshot["stream_reuses"] = max(
        0, snapshot["stream_reads"] - snapshot["stream_starts"]
    )
    counts = {
        **{
            key: max(0, value - previous.get(key, 0)) for key, value in snapshot.items()
        },
        "observation_reuse": sum(bool(e.get("reused")) for e in events),
        **{
            f"{origin}_{state}": sum(
                e.get("origin") == origin and e.get("state") == state
                for e in events
                if e["type"] == "draft_timing"
            )
            for origin in ("post_action", "listen_ahead", "listen_prefill")
            for state in (
                "scheduled",
                "sent",
                "adopted",
                "discarded",
                "cancelled",
                "completed",
            )
        },
        "waits": sum(e["type"] == "wait_timing" for e in events),
        "partial_asr": sum(
            e["type"] == "model_call" and e.get("kind") == "partial_asr" for e in events
        ),
        "committed": sum(
            e["type"] == "model_call" and e.get("kind") in ("step", "committed")
            for e in events
        ),
    }
    required = ["stream_reads"] if scenario else []
    if scenario in ("pure_wait", "mixed_wait"):
        required = ["waits", "observation_reuse"]
        required += ["stream_reads"]
    elif scenario in ("delayed", "workflow"):
        required += ["observation_reuse", "stream_reuses"]
    if scenario == "draft" and phase == "M3":
        required += ["post_action_sent", "post_action_adopted"]
    if phase == "M4" and scenario == "workflow" and arm not in ("baseline", "A", "C"):
        required += ["listen_prefill_sent"]
    if phase == "M4" and scenario == "workflow" and arm == "C":
        required += ["listen_ahead_sent"]
        if mode == "scripted":
            required += ["listen_ahead_adopted"]
    forbidden = []
    if arm in ("A", "B", "C", "D"):
        forbidden.append("post_action_sent")
    if arm in ("A", "B", "D"):
        forbidden += ["listen_ahead_sent", "partial_asr"]
    if arm in ("A", "C"):
        forbidden += ["listen_prefill_sent"]
    if arm == "A" and scenario == "workflow":
        required += ["committed"]
    violations = [key for key in forbidden if counts[key]]
    if arm in ("A", "B", "D") and counts["listen_ahead_sent"]:
        required.append("no_duplicate_ahead")
        counts["no_duplicate_ahead"] = 0
    if arm in ("A", "C") and counts["listen_prefill_sent"]:
        required.append("no_prefix")
        counts["no_prefix"] = 0
    return {
        "counts": counts,
        "violations": violations,
        "snapshot": snapshot,
        "status": (
            "FAIL"
            if violations
            else "PASS" if all(counts[key] for key in required) else "NOT_EXERCISED"
        ),
    }


def token_usage(calls: list) -> dict:
    """Sum only reported values, keeping missing fields unknown."""

    def values(name):
        found = []
        for call in calls:
            usage = call.get("usage") or {}
            value = (
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if name == "cached_tokens"
                else usage.get(name)
            )
            if value is not None:
                found.append(value)
        return {"total": sum(found) if found else None, "reported": len(found)}

    return {
        "requests": len(calls),
        "prompt_tokens": values("prompt_tokens"),
        "completion_tokens": values("completion_tokens"),
        "cached_tokens": values("cached_tokens"),
    }


def work_summary(rows: list) -> dict:
    events = [e for row in rows for e in row["events"]]
    calls = [e for e in events if e["type"] == "model_call"]
    drafts = [e for e in events if e["type"] == "draft_timing"]

    def measured_sum(event_type, field):
        values = [
            e[field]
            for e in events
            if e["type"] == event_type
            and isinstance(e.get(field), (int, float))
            and math.isfinite(e[field])
        ]
        return sum(values) if values else None

    def count(origin, state):
        return sum(
            e.get("origin") == origin and e.get("state") == state for e in drafts
        )

    first = []
    for row in rows:
        committed = [
            e
            for e in row["events"]
            if e["type"] == "model_call" and e.get("kind") in ("step", "committed")
        ]
        if committed:
            first.append(min(committed, key=lambda e: e.get("sent_ns", 0)))
    return {
        "model_work": {
            "requests_by_purpose": dict(
                Counter(e.get("kind", "unknown") for e in calls)
            ),
            "prefix_sent": count("listen_prefill", "sent"),
            "prefix_completed": count("listen_prefill", "completed"),
            "ahead_sent": count("listen_ahead", "sent"),
            "ahead_adopted": count("listen_ahead", "adopted"),
            "ahead_discarded": count("listen_ahead", "discarded"),
            "ahead_cancelled": count("listen_ahead", "cancelled"),
            "ahead_adoption_rate": (
                count("listen_ahead", "adopted") / count("listen_ahead", "sent")
                if count("listen_ahead", "sent")
                else None
            ),
            "post_action_sent": count("post_action", "sent"),
            "post_action_adopted": count("post_action", "adopted"),
            "post_action_discarded": count("post_action", "discarded"),
            "committed_requests": sum(
                e.get("kind") in ("step", "committed") for e in calls
            ),
            "partial_asr_requests": sum(e.get("kind") == "partial_asr" for e in calls),
        },
        "native_work": {
            "captures": measured_sum("capture_timing", "count"),
            "screenshot_work_ms": (
                (measured_sum("capture_timing", "capture_ms") or 0)
                + (measured_sum("capture_timing", "capture_attempt_ms") or 0)
                + (measured_sum("capture_timing", "encoding_ms") or 0)
                if any(
                    measured_sum("capture_timing", field) is not None
                    for field in ("capture_ms", "capture_attempt_ms", "encoding_ms")
                )
                else None
            ),
            "capture_ms": measured_sum("capture_timing", "capture_ms"),
            "materialization_ms": measured_sum("capture_timing", "materialization_ms"),
            "encoding_ms": measured_sum("capture_timing", "encoding_ms"),
            "materializations": measured_sum("capture_timing", "materialization_count"),
            "capture_to_jpeg_ready_ms": measured_sum(
                "capture_timing", "capture_to_jpeg_ready_ms"
            ),
            "jpeg_encodings": measured_sum("capture_timing", "encoding_count"),
            "ax_traversals": measured_sum("ax_timing", "count"),
            "observation_reuses": measured_sum("observation_timing", "reused"),
            "stream_frame_hits": measured_sum("capture_timing", "stream_frame_hit"),
            "stream_misses": measured_sum("capture_timing", "stream_miss"),
            "one_shots": measured_sum("capture_timing", "one_shot_count"),
        },
        "router_executor_overlap_ms": [
            (
                sum(
                    max(
                        0,
                        min(route["ended_monotonic_ns"], step["ended_monotonic_ns"])
                        - max(route["sent_monotonic_ns"], step["sent_monotonic_ns"]),
                    )
                    / 1e6
                    for route in row["events"]
                    if route.get("kind") == "route"
                    and "ended_monotonic_ns" in route
                    and "sent_monotonic_ns" in route
                    for step in row["events"]
                    if step.get("kind") in ("step", "committed")
                    and "ended_monotonic_ns" in step
                    and "sent_monotonic_ns" in step
                )
                if any(
                    "sent_monotonic_ns" in e and e.get("kind") == "route"
                    for e in row["events"]
                )
                and any(
                    "sent_monotonic_ns" in e and e.get("kind") in ("step", "committed")
                    for e in row["events"]
                )
                else None
            )
            for row in rows
        ],
        "total_model_usage": token_usage(calls),
        "first_committed_usage": token_usage(first),
        "request_usage": {
            name: token_usage([e for e in calls if e.get("kind") in kind])
            for name, kind in (
                ("listen_prefill", ("listen_prefill",)),
                ("listen_ahead", ("listen_ahead",)),
                ("post_action", ("draft",)),
                ("committed", ("step", "committed")),
                ("partial_asr", ("partial_asr",)),
            )
        },
    }


def public_config(config: dict) -> dict:
    result = {}
    for key, value in config.items():
        if any(
            word in key.lower() for word in ("password", "secret", "api_key", "token")
        ):
            result[key] = "<redacted>"
        elif isinstance(value, str) and "://" in value:
            parsed = urlsplit(value)
            result[key] = urlunsplit(
                (parsed.scheme, parsed.hostname or "", parsed.path, "", "")
            )
            if parsed.port:
                result[key] = urlunsplit(
                    (
                        parsed.scheme,
                        f"{parsed.hostname}:{parsed.port}",
                        parsed.path,
                        "",
                        "",
                    )
                )
        else:
            result[key] = value
    return result


async def ready(port: int, process: subprocess.Popen, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and process.poll() is None:
        try:
            await asyncio.to_thread(
                urllib.request.urlopen, f"http://127.0.0.1:{port}/metrics", timeout=1
            )
            return
        except (OSError, urllib.error.URLError):
            await asyncio.sleep(0.05)
    raise RuntimeError("Gateway did not become ready")


def collect_diagnostics(path, collection, record, started_ns, ended_ns):
    """Route late records to their original turn, including across warm trials."""
    if not path or not path.exists():
        return
    with path.open("rb") as diagnostics:
        diagnostics.seek(collection["offset"])
        for line in diagnostics:
            entry = json.loads(line)
            turn = entry.get("turn")
            owner = collection["turns"].get(turn) if turn else None
            if owner is None and started_ns <= entry["observed_ns"] <= ended_ns:
                owner = record
                if turn:
                    collection["turns"][turn] = owner
            if owner is not None:
                event = entry["event"]
                if turn:
                    event.setdefault("turn", turn)
                owner["events"].append(event)
        collection["offset"] = diagnostics.tell()


async def trial(
    port: int,
    fixture: dict,
    fixture_dir: Path,
    directory: Path,
    mode="scripted",
    diagnostic_path: Path | None = None,
    collection: dict | None = None,
) -> dict:
    started_ns = time.monotonic_ns()
    if "scenario" not in fixture and not fixture_command(fixture["prepare"], directory):
        raise RuntimeError("Fixture preparation failed")
    with wave.open(str(fixture_dir / fixture["wav"])) as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
            1,
            2,
            16000,
        ):
            raise ValueError("WAV must be 16 kHz mono signed 16-bit PCM")
        pcm = audio.readframes(audio.getnframes())
    record = {"events": [], "correct": False, "cancelled": False}
    samples = array.array("h", pcm)
    last_sample = max(
        (i for i, value in enumerate(samples) if abs(value) > 100), default=-1
    )
    async with websockets.connect(f"ws://127.0.0.1:{port}/ws", max_size=None) as ws:

        async def send_audio() -> None:
            await asyncio.sleep(0.5)
            record["audio_started_ns"] = time.monotonic_ns()
            for offset in range(0, len(pcm), 4096):
                chunk = pcm[offset : offset + 4096].ljust(4096, b"\0")
                if offset // 2 <= last_sample < offset // 2 + 2048:
                    record["injected_speech_end_ns"] = time.monotonic_ns() + int(
                        (last_sample - offset // 2) / 16000 * 1e9
                    )
                await ws.send(chunk)
                await asyncio.sleep(2048 / 16000)
            while True:
                await ws.send(bytes(4096))
                await asyncio.sleep(2048 / 16000)

        sender = asyncio.create_task(send_audio())
        actions = 0
        try:
            async with asyncio.timeout(fixture.get("timeout_s", 120)):
                async for raw in ws:
                    event = json.loads(raw)
                    kind = event["type"]
                    if (
                        kind
                        in DIAGNOSTIC_EVENTS | {"model_call", "qualification_dispatch"}
                        and diagnostic_path
                        and diagnostic_path.exists()
                    ):
                        continue
                    if kind == "speech_stopped":
                        record["speech_end_ns"] = event.get(
                            "speech_end_monotonic_ns", time.monotonic_ns()
                        )
                        record["vad_endpoint_ns"] = event.get("vad_endpoint_ns")
                    if kind == "action":
                        actions += 1
                        fields = (
                            "dispatch_started_ns",
                            "dispatch_completed_ns",
                            "model_ms",
                            "exec_ms",
                            "prefilled",
                            "drafted",
                            "status",
                        )
                        record["events"].append(
                            {
                                "type": kind,
                                **{k: event[k] for k in fields if k in event},
                            }
                        )
                        if fixture.get("cancel_after") == actions:
                            await ws.send(json.dumps({"type": "stop"}))
                    elif kind == "qualification_dispatch":
                        record["events"].append(
                            {
                                "type": kind,
                                "action_entry_ns": event["action_entry_ns"],
                                "os_dispatch_ns": event["os_dispatch_ns"],
                                "ended_ns": event["ended_ns"],
                            }
                        )
                    elif kind == "draft_timing":
                        record["events"].append(
                            {
                                key: event[key]
                                for key in ("type", "state", "origin", "request_key")
                            }
                        )
                    elif kind in (
                        "capture_timing",
                        "ax_timing",
                        "decision_timing",
                        "observation_timing",
                        "wait_timing",
                        "asr_timing",
                        "routing_timing",
                        "model_call",
                    ):
                        fields = (
                            "capture_ms",
                            "encoding_ms",
                            "traversal_ms",
                            "attribute_ipc_count",
                            "first_action_ms",
                            "dispatch_to_observation_ms",
                            "elapsed_ms",
                            "first_text_ms",
                            "kind",
                            "source",
                            "progress",
                            "reused",
                            "stream_starts",
                            "stream_stops",
                            "stream_reads",
                            "stream_outcome",
                            "not_before",
                            "latest_complete_at",
                            "latest_idle_at",
                            "stream_generation",
                            "stream_wait_ms",
                            "one_shot_ms",
                            "frame_status_counts",
                            "capture_source",
                            "encoding_count",
                            "count",
                            "stage",
                            "requested_ns",
                            "frame_acquired_ns",
                            "capture_started_ns",
                            "ready_ns",
                            "completed_ns",
                            "usage",
                            "sent_ns",
                            "ended_ns",
                        )
                        record["events"].append(
                            {
                                "type": kind,
                                **{k: event[k] for k in fields if k in event},
                            }
                        )
                    elif kind == "stopped":
                        record["cancelled"] = True
                        break
                    elif kind in ("done", "declined", "error"):
                        record["terminal"] = kind
                        record["terminal_ns"] = time.monotonic_ns()
                        break
                    elif kind == "confirm_request":
                        break
        except TimeoutError:
            record["failure"] = "timeout"
        except (OSError, ValueError, websockets.ConnectionClosed) as exc:
            record["failure"] = type(exc).__name__
        finally:
            sender.cancel()
            await asyncio.gather(sender, return_exceptions=True)
    ended_ns = time.monotonic_ns()
    if diagnostic_path and diagnostic_path.exists() and collection is not None:
        await asyncio.sleep(0.2)
        collect_diagnostics(diagnostic_path, collection, record, started_ns, ended_ns)
    if "scenario" in fixture:
        record["correct"] = verify_fixture(
            fixture["scenario"], ScriptedModel.state_path, record["cancelled"]
        )
    else:
        record["correct"] = fixture_command(fixture["check"], directory)
    if fixture.get("cancel_after") and not record["cancelled"]:
        record["failure"] = "cancellation mismatch"
    if mode == "scripted" and "scenario" in fixture:
        expected = (
            0
            if fixture["scenario"] == "pure_wait"
            else 2 if fixture["scenario"] == "workflow" else 1
        )
        dispatched = sum(
            e.get("os_dispatch_ns") is not None
            for e in record["events"]
            if e["type"] == "qualification_dispatch"
        )
        if dispatched != expected:
            record["failure"] = f"Expected {expected} dispatches, observed {dispatched}"
    if not record["correct"] and "failure" not in record:
        record["failure"] = "incorrect final state"
    if not fixture.get("cancel_after") and record.get("terminal") != "done":
        record.setdefault("failure", "missing successful terminal response")
    if fixture.get("scenario") not in ("pure_wait", None) and not any(
        e.get("os_dispatch_ns")
        for e in record["events"]
        if e["type"] == "qualification_dispatch"
    ):
        record.setdefault("failure", "missing OS dispatch instrumentation")
    record["correct"] = record["correct"] and "failure" not in record
    end = next(
        (
            e["os_dispatch_ns"]
            for e in record["events"]
            if e["type"] == "qualification_dispatch"
        ),
        None,
    )
    if end and record.get("injected_speech_end_ns"):
        record["speech_to_dispatch_ms"] = (end - record["injected_speech_end_ns"]) / 1e6
    if end and record.get("speech_end_ns"):
        record["vad_speech_end_to_dispatch_ms"] = (end - record["speech_end_ns"]) / 1e6
    final_asr = next(
        (
            e.get("completed_ns")
            for e in record["events"]
            if e["type"] == "asr_timing" and e.get("stage") == "final"
        ),
        None,
    )
    if end and final_asr:
        record["asr_final_to_dispatch_ms"] = (end - final_asr) / 1e6
    if record.get("terminal_ns") and record.get("injected_speech_end_ns"):
        record["task_completion_ms"] = (
            record["terminal_ns"] - record["injected_speech_end_ns"]
        ) / 1e6
    return record


async def sample_process(process: subprocess.Popen, samples: list) -> None:
    while process.poll() is None:
        result = await asyncio.to_thread(
            subprocess.run,
            ["ps", "-p", str(process.pid), "-o", "%cpu=,rss="],
            capture_output=True,
            text=True,
            check=False,
        )
        try:
            cpu, rss = result.stdout.split()
            samples.append({"cpu_percent": float(cpu), "rss_kib": int(rss)})
        except ValueError:
            pass
        await asyncio.sleep(0.25)


async def run(options) -> None:
    fixture_path = options.fixture.resolve() if options.fixture else None
    fixture = (
        json.loads(fixture_path.read_text())
        if fixture_path
        else {
            "scenario": options.scenario,
            "wav": "request.wav",
            "transcript": "Complete the test task",
            "timeout_s": 45,
            **({"cancel_after": 1} if options.scenario == "interrupt" else {}),
        }
    )
    if fixture_path and options.mode == "scripted":
        actions = fixture.get("scripted_actions", [])
        if len(actions) != 1:
            raise ValueError("Custom scripted fixtures support exactly one action")
    config = yaml.safe_load(options.config.read_text()) or {}
    roots = (
        dict.fromkeys(("A", "B", "C", "D"), options.candidate.resolve())
        if options.listen_isolation
        else {
            "baseline": options.baseline.resolve(),
            "candidate": options.candidate.resolve(),
        }
    )
    sources = {name: source(root) for name, root in roots.items()}
    if any(item["dirty"] for item in sources.values()):
        raise ValueError("Both source trees must be clean")
    model_server = None
    if options.mode == "scripted":
        ScriptedModel.fixture = fixture
        model_server = ThreadingHTTPServer(("127.0.0.1", 0), ScriptedModel)
        threading.Thread(target=model_server.serve_forever, daemon=True).start()
        model_url = f"http://127.0.0.1:{model_server.server_port}/v1"
        config.update(
            executor_base_url=model_url,
            vision_base_url=model_url,
            asr_base_url=model_url,
            executor_model="scripted",
            vision_model="scripted",
            asr_model="scripted",
        )
    records = []
    effective = {}
    try:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            if not fixture_path:
                subprocess.run(
                    [
                        "say",
                        "-o",
                        str(directory / "request.aiff"),
                        fixture["transcript"],
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "afconvert",
                        "-f",
                        "WAVE",
                        "-d",
                        "LEI16@16000",
                        "-c",
                        "1",
                        str(directory / "request.aiff"),
                        str(directory / "request.wav"),
                    ],
                    check=True,
                )
            fixture_dir = fixture_path.parent if fixture_path else directory
            audio_bytes = (fixture_dir / fixture["wav"]).read_bytes()
            log_dir = options.output.resolve().with_suffix(".logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            settings = {
                **config,
                "speculate": options.phase == "M4" and not options.listen_isolation,
                "draft_steps": options.phase in ("M3", "M4")
                and not options.listen_isolation,
                "desktop": True,
                "status_bar": False,
                "native_client": False,
                "host": "127.0.0.1",
            }
            config_file = directory / "gateway.yaml"
            config_file.write_text(yaml.safe_dump({**settings, "port": free_port()}))
            for arm, root in roots.items():
                effective[arm] = public_config(
                    json.loads(
                        subprocess.check_output(
                            [
                                sys.executable,
                                "-c",
                                CONFIG_CHECK,
                                "--config",
                                str(config_file),
                            ],
                            cwd=root / "examples/sglive",
                            env=arm_environment(arm, options.phase),
                            text=True,
                        )
                    )
                )
            for repeat in range(options.repeats):
                smoke_failed = False
                order = (
                    (
                        ("A", "B", "C", "D")
                        if repeat == 0
                        else ("A", "B", "C") if repeat % 2 == 0 else ("B", "A", "C")
                    )
                    if options.listen_isolation
                    else (
                        ("baseline", "candidate")
                        if repeat % 2 == 0
                        else ("candidate", "baseline")
                    )
                )
                for arm in order:
                    port = free_port()
                    config_file.write_text(yaml.safe_dump({**settings, "port": port}))
                    env = arm_environment(arm, options.phase)
                    diagnostic_path = log_dir / f"{arm}-{repeat}.diagnostics.jsonl"
                    diagnostic_path.unlink(missing_ok=True)
                    env["SGLIVE_QUALIFICATION_DIAGNOSTICS"] = str(
                        diagnostic_path.resolve()
                    )
                    started = time.monotonic()
                    log = (log_dir / f"{arm}-{repeat}.log").open("w")
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            GATEWAY_BOOTSTRAP,
                            "--config",
                            str(config_file),
                        ],
                        cwd=roots[arm] / "examples/sglive",
                        env=env,
                        stdout=log,
                        stderr=log,
                    )
                    resources = []
                    collection = {"offset": 0, "turns": {}}
                    snapshot = {}
                    sampler = asyncio.create_task(sample_process(process, resources))
                    try:
                        await ready(port, process, options.timeout)
                        startup_ms = (time.monotonic() - started) * 1000
                        for temperature in ("first", "warm"):
                            resource_start = len(resources)
                            if "scenario" in fixture:
                                with native_fixture(
                                    fixture["scenario"], log_dir
                                ) as state:
                                    ScriptedModel.state_path = state
                                    result = await trial(
                                        port,
                                        fixture,
                                        fixture_dir,
                                        directory,
                                        options.mode,
                                        diagnostic_path,
                                        collection,
                                    )
                            else:
                                result = await trial(
                                    port,
                                    fixture,
                                    fixture_dir,
                                    directory,
                                    options.mode,
                                    diagnostic_path,
                                    collection,
                                )
                            result["exposure"] = exposure(
                                result["events"],
                                fixture.get("scenario"),
                                options.phase,
                                snapshot,
                                arm,
                                options.mode,
                            )
                            result["exposure"]["requested_listen"] = {
                                "prefill": arm_features(arm, options.phase)[
                                    "LISTEN_PREFILL"
                                ]
                                == "1",
                                "ahead": arm_features(arm, options.phase)[
                                    "LISTEN_AHEAD"
                                ]
                                == "1",
                            }
                            result["exposure"]["effective_listen"] = effective[arm][
                                "effective_native_listen"
                            ]
                            snapshot = result["exposure"]["snapshot"]
                            records.append(
                                {
                                    "arm": arm,
                                    "repeat": repeat,
                                    "temperature": temperature,
                                    "startup_ms": (
                                        startup_ms if temperature == "first" else None
                                    ),
                                    "process_samples": list(resources[resource_start:]),
                                    **result,
                                }
                            )
                            if not result["correct"]:
                                smoke_failed = True
                    except Exception as exc:
                        smoke_failed = True
                        records.append(
                            {
                                "arm": arm,
                                "repeat": repeat,
                                "temperature": "startup_or_trial",
                                "startup_ms": None,
                                "correct": False,
                                "cancelled": False,
                                "failure": f"{type(exc).__name__}: {exc}",
                                "events": [],
                                "process_samples": list(resources),
                                "exposure": {"status": "NOT_EXERCISED", "counts": {}},
                            }
                        )
                    finally:
                        process.terminate()
                        try:
                            await asyncio.to_thread(process.wait, 5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            await asyncio.to_thread(process.wait)
                        await sampler
                        log.close()
                        collect_diagnostics(diagnostic_path, collection, None, 1, 0)
                        snapshot = {}
                        for row in records:
                            if row["arm"] != arm or row["repeat"] != repeat:
                                continue
                            previous = row["exposure"]
                            updated = exposure(
                                row["events"],
                                fixture.get("scenario"),
                                options.phase,
                                snapshot,
                                arm,
                                options.mode,
                            )
                            snapshot = updated["snapshot"]
                            row["exposure"] = {**previous, **updated}
                if smoke_failed:
                    break
    finally:
        if model_server:
            model_server.shutdown()
    summary = {}
    for arm in roots:
        rows = [row for row in records if row["arm"] == arm]
        values = [
            row["speech_to_dispatch_ms"]
            for row in rows
            if "speech_to_dispatch_ms" in row
        ]
        ordered = sorted(values)

        def percentiles(numbers):
            ordered = sorted(numbers)
            return {
                "n": len(ordered),
                "p50": statistics.median(ordered) if ordered else None,
                "p95": (
                    ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
                    if ordered
                    else None
                ),
            }

        metrics = {}
        for row in rows:
            for key in (
                "speech_to_dispatch_ms",
                "vad_speech_end_to_dispatch_ms",
                "asr_final_to_dispatch_ms",
            ):
                if key in row:
                    metrics.setdefault(key, []).append(row[key])
            for event in row["events"]:
                for key, value in event.items():
                    if key.endswith("_ms") and isinstance(value, (int, float)):
                        metrics.setdefault(event["type"] + "." + key, []).append(value)
            dispatches = [
                e for e in row["events"] if e["type"] == "qualification_dispatch"
            ]
            dispatched = [e for e in dispatches if e.get("os_dispatch_ns") is not None]
            for event in dispatched:
                metrics.setdefault("entry_to_os_dispatch_ms", []).append(
                    (event["os_dispatch_ns"] - event["action_entry_ns"]) / 1e6
                )
            for previous, current in zip(dispatched, dispatched[1:]):
                metrics.setdefault("os_dispatch_interval_ms", []).append(
                    (current["os_dispatch_ns"] - previous["os_dispatch_ns"]) / 1e6
                )

        def draft_count(state):
            return sum(
                e.get("state") == state
                for row in rows
                for e in row["events"]
                if e["type"] == "draft_timing"
            )

        events = [e for row in rows for e in row["events"]]
        drafts = [e for e in events if e["type"] == "draft_timing"]
        calls = [e for e in events if e["type"] == "model_call"]
        usage = [e["usage"] for e in calls if e.get("usage")]
        summary[arm] = {
            **work_summary(rows),
            "runs": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "cancelled": sum(row["cancelled"] for row in rows),
            "startup_ms": percentiles(
                [row["startup_ms"] for row in rows if row["startup_ms"] is not None]
            ),
            "timings": {key: percentiles(numbers) for key, numbers in metrics.items()},
            "draft_outcomes": {
                state: draft_count(state)
                for state in ("scheduled", "sent", "adopted", "discarded", "cancelled")
            },
            "by_temperature": {
                temperature: {
                    key: percentiles(
                        [
                            row[key]
                            for row in rows
                            if row["temperature"] == temperature and key in row
                        ]
                    )
                    for key in (
                        "speech_to_dispatch_ms",
                        "vad_speech_end_to_dispatch_ms",
                        "asr_final_to_dispatch_ms",
                        "task_completion_ms",
                    )
                }
                for temperature in ("first", "warm")
            },
            "work_by_temperature": {
                temperature: work_summary(
                    [row for row in rows if row["temperature"] == temperature]
                )
                for temperature in ("first", "warm")
            },
            "wait_progress": {
                state: sum(
                    e.get("progress") == state
                    for row in rows
                    for e in row["events"]
                    if e["type"] == "wait_timing"
                )
                for state in ("STRONG", "WEAK", "UNCHANGED")
            },
            "peak_rss_kib": max(
                (s["rss_kib"] for row in rows for s in row["process_samples"]),
                default=None,
            ),
            "cpu_percent": percentiles(
                [s["cpu_percent"] for row in rows for s in row["process_samples"]]
            ),
            "speech_to_dispatch_ms_p50": statistics.median(values) if values else None,
            "speech_to_dispatch_ms_p95": (
                ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
                if ordered
                else None
            ),
        }
    report = {
        "sources": sources,
        "environment": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "mode": options.mode,
            "effective_config": public_config(config),
            "effective_by_arm": effective,
            "inference_location": {
                key: (
                    "local"
                    if urlsplit(value).hostname in ("localhost", "127.0.0.1", "::1")
                    else "remote"
                )
                for key, value in public_config(config).items()
                if key.endswith("_base_url") and isinstance(value, str) and value
            },
            "feature_flags": {arm: arm_features(arm, options.phase) for arm in roots},
            "packages": {
                name: importlib.metadata.version(name)
                for name in (
                    "httpx",
                    "pydantic",
                    "playwright",
                    "pyobjc-core",
                    "websockets",
                )
            },
            "config_sha256": hashlib.sha256(options.config.read_bytes()).hexdigest(),
            "fixture_sha256": hashlib.sha256(
                json.dumps(fixture, sort_keys=True).encode()
            ).hexdigest(),
            "audio_sha256": hashlib.sha256(audio_bytes).hexdigest(),
            "native_bar_and_microphone": "not exercised, synthetic PCM over WebSocket",
        },
        "summary": summary,
        "records": records,
        "smoke_passed": bool(records) and all(row["correct"] for row in records),
        "exposure_passed": bool(records)
        and all(
            row["arm"] == "baseline" or row["exposure"]["status"] == "PASS"
            for row in records
        ),
    }
    options.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"smoke_passed": report["smoke_passed"], "summary": summary}, indent=2
        )
    )
    return 0 if report["smoke_passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    fixtures = parser.add_mutually_exclusive_group(required=True)
    fixtures.add_argument("--fixture", type=Path)
    fixtures.add_argument(
        "--scenario",
        choices=(
            "immediate",
            "delayed",
            "draft",
            "static",
            "workflow",
            "pure_wait",
            "mixed_wait",
            "interrupt",
        ),
    )
    parser.add_argument("--mode", choices=("scripted", "real"), required=True)
    parser.add_argument("--phase", choices=("M1", "M2", "M3", "M4"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--allow-desktop", action="store_true", required=True)
    parser.add_argument("--listen-isolation", action="store_true")
    arguments = parser.parse_args()
    if arguments.listen_isolation and arguments.phase != "M4":
        parser.error("--listen-isolation requires M4")
    if platform.system() != "Darwin" or arguments.repeats < 1:
        parser.error("Requires macOS and at least one repeat")
    sys.exit(asyncio.run(run(arguments)))
