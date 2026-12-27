"""Interleave native desktop gateway runs against a reproducible task fixture."""

import argparse
import array
import asyncio
import hashlib
import importlib.metadata
import json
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
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import websockets
import yaml

GATEWAY_BOOTSTRAP = """
import asyncio, runpy, sys, time
from gateway import config
config.settings = config.from_command_line()
from gateway.desktop.macos import DesktopPage
from gateway.executor.requests import TURN
from gateway.executor.prefill import FramePrefill
import Quartz as Q
import ApplicationServices as AX
def draft_event(state):
    turn = TURN.get()
    if turn:
        asyncio.create_task(turn.emit({"type": "qualification_draft", "state": state}))
def discarded(replies, adopted=None):
    for reply in replies:
        if reply is not adopted and reply.is_sent and not getattr(reply, "reported", False):
            reply.reported = True
            draft_event("discarded")
close = FramePrefill.close
def measured_close(self):
    if self.drafts:
        discarded(list(self.replies.values()))
    return close(self)
FramePrefill.close = measured_close
send = FramePrefill.send
async def measured_send(self, key, body, reply, *args, **kwargs):
    try:
        return await send(self, key, body, reply, *args, **kwargs)
    finally:
        if self.drafts and reply.is_sent:
            draft_event("sent")
            if asyncio.current_task().cancelling():
                draft_event("cancelled")
FramePrefill.send = measured_send
take = FramePrefill.take
def measured_take(self, body):
    replies = list(self.replies.values())
    reply = take(self, body)
    if self.drafts:
        discarded(replies, reply)
        if reply is not None and reply.is_sent and not getattr(reply, "reported", False):
            reply.reported = True
            draft_event("used")
    return reply
FramePrefill.take = measured_take
posted = []
post = Q.CGEventPost
def measured_post(tap, event):
    if Q.CGEventGetType(event) in (Q.kCGEventLeftMouseDown, Q.kCGEventKeyDown, Q.kCGEventScrollWheel):
        posted.append(time.monotonic_ns())
    return post(tap, event)
Q.CGEventPost = measured_post
perform = AX.AXUIElementPerformAction
def measured_perform(element, action):
    if action == "AXPress":
        posted.append(time.monotonic_ns())
    return perform(element, action)
AX.AXUIElementPerformAction = measured_perform
original = DesktopPage.act
async def measured(self, *args, **kwargs):
    started = time.monotonic_ns()
    posted.clear()
    try:
        return await original(self, *args, **kwargs)
    finally:
        ended = time.monotonic_ns()
        turn = TURN.get()
        if turn:
            await turn.emit({"type": "qualification_dispatch", "action_entry_ns": started,
                "os_dispatch_ns": posted[0] if posted else None, "ended_ns": ended})
DesktopPage.act = measured
runpy.run_module("gateway", run_name="__main__")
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
                response = fixture_response(self.fixture["scenario"], state)
            elif (
                "scripted_actions" in self.fixture
                and self.fixture["transcript"] in messages
            ):
                response = self.fixture["scripted_actions"][0] + "\n"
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
        return value["stage"] == 2 and value["text"] == "hello"
    return value["stage"] == 1


def exposure(events: list, scenario: str | None) -> dict:
    counts = {
        "stream_starts": max((e.get("stream_starts", 0) for e in events), default=0),
        "stream_reads": max((e.get("stream_reads", 0) for e in events), default=0),
        "observation_reuse": sum(bool(e.get("reused")) for e in events),
        "draft_sent": sum(
            e.get("state") == "sent"
            for e in events
            if e["type"] == "qualification_draft"
        ),
        "draft_adopted": sum(
            e.get("state") == "used"
            for e in events
            if e["type"] == "qualification_draft"
        ),
        "waits": sum(e["type"] == "wait_timing" for e in events),
    }
    counts["stream_reuses"] = max(0, counts["stream_reads"] - counts["stream_starts"])
    required = ["stream_reads"] if scenario else []
    if scenario in ("pure_wait", "mixed_wait"):
        required = ["waits", "observation_reuse"]
        required += ["stream_reads"]
    elif scenario in ("delayed", "workflow"):
        required += ["observation_reuse", "stream_reuses"]
    if scenario == "workflow":
        required += ["draft_sent", "draft_adopted"]
    return {
        "counts": counts,
        "status": "PASS" if all(counts[key] for key in required) else "NOT_EXERCISED",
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


async def trial(port: int, fixture: dict, fixture_dir: Path, directory: Path) -> dict:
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
                    elif kind == "qualification_draft":
                        record["events"].append({"type": kind, "state": event["state"]})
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
                            "encoding_count",
                            "stage",
                            "requested_ns",
                            "frame_acquired_ns",
                            "ready_ns",
                            "completed_ns",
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
    if "scenario" in fixture:
        record["correct"] = verify_fixture(
            fixture["scenario"], ScriptedModel.state_path, record["cancelled"]
        )
    else:
        record["correct"] = fixture_command(fixture["check"], directory)
    if fixture.get("cancel_after") and not record["cancelled"]:
        record["failure"] = "cancellation mismatch"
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
    config = yaml.safe_load(options.config.read_text()) or {}
    roots = {
        "baseline": options.baseline.resolve(),
        "candidate": options.candidate.resolve(),
    }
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
            for repeat in range(options.repeats):
                smoke_failed = False
                order = (
                    ("baseline", "candidate")
                    if repeat % 2 == 0
                    else ("candidate", "baseline")
                )
                for arm in order:
                    port = free_port()
                    settings = {
                        **config,
                        "desktop": True,
                        "status_bar": False,
                        "native_client": False,
                        "host": "127.0.0.1",
                        "port": port,
                    }
                    config_file = directory / "gateway.yaml"
                    config_file.write_text(yaml.safe_dump(settings))
                    effective[arm] = public_config(
                        json.loads(
                            subprocess.check_output(
                                [
                                    sys.executable,
                                    "-c",
                                    "import json; from gateway import config; print(json.dumps(config.from_command_line().model_dump(mode='json')))",
                                    "--config",
                                    str(config_file),
                                ],
                                cwd=roots[arm] / "examples/sglive",
                                text=True,
                            )
                        )
                    )
                    env = os.environ.copy()
                    env["LISTEN_AHEAD"] = "1"
                    env["EXECUTOR_EVENT_DRIVEN"] = "1"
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
                    sampler = asyncio.create_task(sample_process(process, resources))
                    try:
                        await ready(port, process, options.timeout)
                        startup_ms = (time.monotonic() - started) * 1000
                        for temperature in ("first", "warm"):
                            if "scenario" in fixture:
                                with native_fixture(
                                    fixture["scenario"], log_dir
                                ) as state:
                                    ScriptedModel.state_path = state
                                    result = await trial(
                                        port, fixture, fixture_dir, directory
                                    )
                            else:
                                result = await trial(
                                    port, fixture, fixture_dir, directory
                                )
                            result["exposure"] = exposure(
                                result["events"], fixture.get("scenario")
                            )
                            records.append(
                                {
                                    "arm": arm,
                                    "repeat": repeat,
                                    "temperature": temperature,
                                    "startup_ms": (
                                        startup_ms if temperature == "first" else None
                                    ),
                                    "process_samples": list(resources),
                                    **result,
                                }
                            )
                            if not result["correct"] or (
                                arm == "candidate"
                                and result["exposure"]["status"] != "PASS"
                            ):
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
                "p50": statistics.median(ordered) if ordered else None,
                "p95": (
                    ordered[max(0, (95 * len(ordered) + 99) // 100 - 1)]
                    if ordered
                    else None
                ),
            }

        metrics = {}
        for row in rows:
            for event in row["events"]:
                for key, value in event.items():
                    if key.endswith("_ms") and isinstance(value, (int, float)):
                        metrics.setdefault(event["type"] + "." + key, []).append(value)
            dispatches = [
                e for e in row["events"] if e["type"] == "qualification_dispatch"
            ]
            for previous, current in zip(dispatches, dispatches[1:]):
                metrics.setdefault("subsequent_dispatch_ms", []).append(
                    (current["action_entry_ns"] - previous["ended_ns"]) / 1e6
                )
        summary[arm] = {
            "runs": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "cancelled": sum(row["cancelled"] for row in rows),
            "startup_ms": percentiles(
                [row["startup_ms"] for row in rows if row["startup_ms"] is not None]
            ),
            "timings": {key: percentiles(numbers) for key, numbers in metrics.items()},
            "draft_used": sum(
                e.get("state") == "used"
                for row in rows
                for e in row["events"]
                if e["type"] == "qualification_draft"
            ),
            "draft_discard": sum(
                e.get("state") == "discarded"
                for row in rows
                for e in row["events"]
                if e["type"] == "qualification_draft"
            ),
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
            "feature_flags": {"LISTEN_AHEAD": "1", "EXECUTOR_EVENT_DRIVEN": "1"},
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
        "smoke_passed": bool(records)
        and all(
            row["correct"]
            and (row["arm"] != "candidate" or row["exposure"]["status"] == "PASS")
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
            "static",
            "workflow",
            "pure_wait",
            "mixed_wait",
            "interrupt",
        ),
    )
    parser.add_argument("--mode", choices=("scripted", "real"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--allow-desktop", action="store_true", required=True)
    arguments = parser.parse_args()
    if platform.system() != "Darwin" or arguments.repeats < 1:
        parser.error("Requires macOS and at least one repeat")
    sys.exit(asyncio.run(run(arguments)))
