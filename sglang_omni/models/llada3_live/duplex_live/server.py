import asyncio
import concurrent.futures
import functools
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import jsonschema
import numpy as np
from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from .thinker_api import resolve_system_prompt
from .tasks import TaskManager

ROOT = Path(__file__).resolve().parents[2]
STATE_BACKUP = Path(
    os.environ.get("DUPLEX_STATE_BACKUP_DIR", str(ROOT / "state_backup"))
)
CONFIG = json.loads((Path(__file__).resolve().parents[1] / "protocol.json").read_text())


class Session:
    def __init__(
        self,
        sid,
        ms,
        tts,
        backend_model=None,
        system_prompt=None,
        delegation_mode="preview",
    ):
        self.backend_model = backend_model
        self.system_prompt = system_prompt
        self.delegation_mode = delegation_mode
        self.id = sid
        self.ms = ms
        self.tts = tts
        self.queue = asyncio.Queue(32)
        self.catch_up = False
        self.audio = asyncio.Queue(256)
        self.seq = -1
        self.closed = False
        self.failed = None
        self.task = None
        self.changed = asyncio.Event()
        self.last_state = "silence"
        self.epoch = 0
        self.active_speech = None
        self.last_speech_epoch = None
        self.speech_readers = {}
        self.speech_commands = asyncio.Queue(256)
        self.speech_writer = None
        self.speech_input_open = False
        self.mute_response = False
        self.delegation_audio_seq = None
        self.tag_opened_at = None
        self.last_user_audio_seq = -1
        self.text_ids = []
        self.emitted = ""
        self.audio_seq = 0
        self.speech_attributes = []


class Harness:
    def __init__(self):
        self.state_path = Path(
            os.environ.get("DUPLEX_STATE_DB", "/tmp/duplex_audio_state/tasks.sqlite3")
        )
        self.state_path.parent.mkdir(exist_ok=True)
        self.state_path.parent.chmod(0o700)
        self.state_backup_lock = threading.Lock()
        if not self.state_path.exists():
            source = STATE_BACKUP / "tasks.sqlite3"
            if not source.exists():
                source = ROOT / "results/tasks.sqlite3"
            if source.exists():
                with (
                    sqlite3.connect(source) as src,
                    sqlite3.connect(self.state_path) as dst,
                ):
                    src.backup(dst)
        self.work_available = asyncio.Event()
        self.tasks = TaskManager(self.state_path, CONFIG["tools"])
        self.sessions = {}
        self.opening_sessions = 0
        self.frontend = None
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="audio-encoder"
        )
        original_event = self.tasks.event

        def publish(sid, kind, body):
            seq = original_event(sid, kind, body)
            if (
                kind in {"tool_response", "delegation_receipt"}
                and body.get("content", {}).get("status") == "waiting_backend"
            ):
                self.work_available.set()
            if sid in self.sessions:
                self.sessions[sid].changed.set()
            return seq

        self.tasks.event = publish
        self.client = httpx.AsyncClient(
            base_url=os.environ.get("DUPLEX_SPEECH_URL", "http://127.0.0.1:18891"),
            timeout=30,
            trust_env=False,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
        )
        self.background = []

    async def start(self):
        engine = os.environ.get("DUPLEX_LLADA_LIVE_ENGINE", "omni")
        if engine in ("sglang", "clover"):
            from .selfspec_frontend import SelfSpecFrontend as Frontend
        elif engine == "omni":
            from .llada_live_frontend import LLaDA3LiveFrontend as Frontend
        else:
            raise ValueError(f"Unsupported LLaDA-Live engine: {engine}")

        self.frontend = await asyncio.get_running_loop().run_in_executor(
            self.pool, Frontend
        )
        if engine in ("sglang", "clover"):
            await asyncio.get_running_loop().run_in_executor(
                self.pool, self.frontend.warmup
            )
        for _ in range(300):
            try:
                r = await self.client.get("/health")
                r.raise_for_status()
                break
            except httpx.HTTPError:
                await asyncio.sleep(1)
        else:
            raise RuntimeError("native speech service did not become ready")
        for fn in [self.expire_leases, self.checkpoint_state]:
            self.background.append(asyncio.create_task(fn()))
        (ROOT / "results/frontend_model.json").write_text(
            json.dumps(self.frontend.info, ensure_ascii=False, indent=2)
        )

    def save_state(self):
        with self.state_backup_lock:
            self._save_state()

    def _save_state(self):
        destination = STATE_BACKUP
        destination.mkdir(exist_ok=True, parents=True)
        destination.chmod(0o700)
        temporary = destination / "tasks.sqlite3.tmp"
        with sqlite3.connect(self.state_path) as src, sqlite3.connect(temporary) as dst:
            src.backup(dst, pages=256, sleep=0.01)
        temporary.chmod(0o600)
        temporary.replace(destination / "tasks.sqlite3")

    async def checkpoint_state(self):
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(self.save_state)

    async def expire_leases(self):
        while True:
            self.tasks.expire()
            await asyncio.sleep(1)

    def dispatch_delegation(self, s, delegation):
        if s.delegation_mode != "execute" or not self.frontend.info.get(
            "automatic_delegation"
        ):
            return
        try:
            self.tasks.delegate(
                s.id,
                delegation | {"opened_at": s.tag_opened_at},
                backend_model=s.backend_model,
                user_seq=s.last_user_audio_seq,
            )
        except ValueError as error:
            self.tasks.event(
                s.id,
                "delegation_error",
                {"delegation_id": delegation["id"], "error": str(error)},
            )

    async def speech_audio(self, s, rid, epoch, source_seq):
        try:
            async with self.client.stream(
                "GET", f"/speech/{rid}/events", timeout=None
            ) as response:
                response.raise_for_status()
                first_audio = True
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    e = json.loads(line)
                    if epoch != s.epoch or s.closed:
                        continue
                    e.update(
                        epoch=epoch,
                        source_audio_seq=source_seq,
                        gateway_at=time.perf_counter(),
                        audio_event_id=s.audio_seq,
                    )
                    s.audio_seq += 1
                    if first_audio and e["type"] == "audio":
                        first_audio = False
                        self.tasks.event(
                            s.id,
                            "first_pcm",
                            dict(
                                speech_id=rid,
                                source_audio_seq=source_seq,
                                at=time.time(),
                            ),
                        )
                    try:
                        s.audio.put_nowait(e)
                    except asyncio.QueueFull:
                        raise RuntimeError("audio consumer queue full")
                    if e["type"] == "error":
                        raise RuntimeError(e.get("reason", "native speech error"))
                    if e["type"] in {"done", "cancelled"}:
                        self.tasks.event(
                            s.id,
                            "speech_finished",
                            {"speech_id": rid, "epoch": epoch, "finish": e["type"]},
                        )
        except Exception as e:
            if not s.closed:
                self.tasks.event(
                    s.id, "speech_error", {"speech_id": rid, "error": str(e)}
                )
            await self.client.delete(f"/speech/{rid}")
        finally:
            s.speech_readers.pop(rid, None)
            await self.client.delete(f"/speech/{rid}")

    def preserve_speech(self, s):
        # Follow-up replies remain part of the delegated turn until an explicit
        # interruption. New audio alone may be a short user backchannel.
        return s.delegation_audio_seq is not None

    def queue_speech(self, s, kind, value=None):
        s.speech_commands.put_nowait((s.epoch, kind, value))
        if s.speech_writer is None or s.speech_writer.done():
            s.speech_writer = asyncio.create_task(self.write_speech(s))

    async def write_speech(self, s):
        """Serialize TTS streams without delaying the foreground chunk loop."""
        rid = None
        try:
            while True:
                command = await s.speech_commands.get()
                try:
                    if command is None:
                        return
                    epoch, kind, value = command
                    if epoch != s.epoch or s.closed:
                        continue
                    if kind == "start":
                        # Finish generating the previous stream before reserving
                        # another slot. Its PCM is already ahead in s.audio;
                        # the browser schedules both on one playback timeline.
                        readers = list(s.speech_readers.values())
                        if readers:
                            await asyncio.gather(*readers)
                        if epoch != s.epoch or s.closed:
                            continue
                        options, seq = value
                        r = await self.client.post("/speech/streams", json=options)
                        r.raise_for_status()
                        rid = r.json()["speech_id"]
                        if epoch != s.epoch or s.closed:
                            await self.client.delete(f"/speech/{rid}")
                            rid = None
                            continue
                        s.active_speech = rid
                        s.speech_readers[rid] = asyncio.create_task(
                            self.speech_audio(s, rid, epoch, seq)
                        )
                        self.tasks.event(
                            s.id,
                            "speech_started",
                            {"speech_id": rid, "epoch": epoch, "audio_seq": seq},
                        )
                    elif rid is not None:
                        r = await self.client.post(f"/speech/{rid}/{kind}", json=value)
                        r.raise_for_status()
                        if kind == "finish" and s.active_speech == rid:
                            s.active_speech = None
                except Exception:
                    # DELETE racing an in-flight token/finish request belongs
                    # to the cancelled epoch, not a failure of the next turn.
                    if epoch == s.epoch and not s.closed:
                        raise
                finally:
                    s.speech_commands.task_done()
        except Exception as error:
            s.failed = str(error)
            self.tasks.event(s.id, "session_error", {"error": str(error)})

    async def finish_speech(self, s):
        if s.speech_input_open:
            self.queue_speech(s, "finish")
            s.speech_input_open = False
        s.text_ids = []
        s.emitted = ""
        s.speech_attributes = []

    async def interrupt(self, s, reason="manual"):
        s.epoch += 1
        if reason == "manual" and s.speech_input_open:
            # The model can keep emitting the interrupted turn until the
            # next listen block. Do not let it reopen TTS in the new epoch.
            s.mute_response = True
        s.delegation_audio_seq = None
        s.speech_input_open = False
        while not s.speech_commands.empty():
            s.speech_commands.get_nowait()
            s.speech_commands.task_done()
        s.active_speech = None
        s.text_ids = []
        s.emitted = ""
        s.speech_attributes = []
        while not s.audio.empty():
            s.audio.get_nowait()
        self.tasks.event(s.id, "playback_cancel", {"epoch": s.epoch, "reason": reason})
        for rid in list(s.speech_readers):
            await self.client.delete(f"/speech/{rid}")

    async def speak(self, s, result, seq):
        if s.mute_response:
            if result["state"] in {"response", "backchannel"}:
                if result.get("turn_eos") or result.get("delegation_started"):
                    s.mute_response = False
                return
            s.mute_response = False
        if result.get("attributes") and not s.speech_input_open:
            # Attribute-only chunks can precede the first spoken tokens. Keep
            # their order for Talker's one-label selection when speech starts.
            s.speech_attributes.extend(result["attributes"])
        if result["state"] == "listen":
            if (
                self.preserve_speech(s)
                and s.last_user_audio_seq <= s.delegation_audio_seq
            ):
                await self.finish_speech(s)
            elif s.last_state != "listen" or s.delegation_audio_seq is not None:
                await self.interrupt(s, "model_listen")
            s.last_state = "listen"
            return
        s.last_state = result["state"]
        if result["state"] not in {"response", "backchannel"}:
            # A malformed task boundary must still flush earlier spoken text.
            if (
                result.get("delegation_started")
                or result.get("turn_eos")
                or self.frontend.info.get("tts_token_transport") != "llada_live_ids"
            ):
                await self.finish_speech(s)
            return
        # Raw generation includes private task text. Only speak parser output.
        tokens = result["text_token_ids"]
        if tokens:
            # Replace an earlier response even if its text/TTS has already
            # finished while the browser still has unplayed PCM.
            if (
                s.tts
                and not s.speech_input_open
                and s.last_speech_epoch == s.epoch
                and not self.preserve_speech(s)
            ):
                attributes = list(s.speech_attributes)
                await self.interrupt(s, "new_response")
                s.speech_attributes = attributes
            s.text_ids.extend(tokens)
            text = self.frontend.tokenizer.decode(s.text_ids, skip_special_tokens=False)
            stable = text.rstrip("\ufffd")
            delta = stable[len(s.emitted) :]
            s.emitted = stable
            if delta:
                self.tasks.event(
                    s.id,
                    "spoken_text",
                    {
                        "text": delta,
                        "state": result["state"],
                        "turn_eos": result["turn_eos"]
                        or result.get("delegation_started", False),
                        "audio_seq": seq,
                    },
                )
            if s.tts:
                if not s.speech_input_open:
                    options = {"attributes": s.speech_attributes}
                    if self.frontend.info.get("tts_token_transport") == "llada_live_ids":
                        options["language"] = (
                            "chinese"
                            if any("\u3400" <= c <= "\u9fff" for c in stable)
                            else "english"
                        )
                    self.queue_speech(s, "start", (options, seq))
                    s.speech_input_open = True
                    s.last_speech_epoch = s.epoch
                if self.frontend.info.get("tts_token_transport") == "llada_live_ids":
                    self.queue_speech(s, "tokens", {"token_ids": list(tokens)})
                elif delta:
                    self.queue_speech(s, "text", {"text": delta})
        if result.get("delegation_started"):
            s.delegation_audio_seq = seq
        if result["turn_eos"] or result.get("delegation_started"):
            await self.finish_speech(s)

    async def loop(self, s):
        quiet_ms = 0
        try:
            while True:
                item = await s.queue.get()
                if item is None:
                    s.queue.task_done()
                    break
                seq, audio, arrival = item
                voiced = bool(np.any(audio))
                if voiced:
                    s.last_user_audio_seq = seq
                inj = self.tasks.injections(s.id)
                # Silence is a model clock. Only coalesce stale idle ticks,
                # keeping the turn boundary and the newest two queued blocks.
                if (
                    s.catch_up
                    and s.queue.qsize() >= 2
                    and quiet_ms >= 1600
                    and not voiced
                    and not inj
                    and not s.speech_input_open
                    and not s.speech_readers
                    and s.speech_commands.empty()
                    and s.tag_opened_at is None
                    and s.delegation_audio_seq is None
                ):
                    self.tasks.event(s.id, "input_skipped", {"audio_seq": seq})
                    s.queue.task_done()
                    continue
                prefix = "".join(text for _, text in inj)
                start = time.perf_counter()
                future = await asyncio.get_running_loop().run_in_executor(
                    self.pool,
                    self.frontend.step_async,
                    s.id,
                    audio,
                    prefix,
                    s.ms,
                )
                result = await asyncio.wrap_future(future)
                if (
                    not voiced
                    and not inj
                    and not result.get("text")
                    and not result.get("protocol_errors")
                    and result["state"] in {"silence", "listen"}
                    and not result.get("delegation_started")
                    and not result.get("delegations")
                ):
                    quiet_ms += s.ms
                else:
                    quiet_ms = 0
                self.tasks.injected([q for q, _ in inj])
                if result.get("delegation_started"):
                    s.tag_opened_at = time.time()
                if inj or result.get("delegations") or result.get("text"):
                    result["result_at"] = time.time()
                result.update(
                    audio_seq=seq,
                    queue_ms=(start - arrival) * 1000,
                    arrival_to_result_ms=(time.perf_counter() - arrival) * 1000,
                    injected_event_seqs=[q for q, _ in inj],
                )
                completed = bool(result.get("delegations"))
                if s.delegation_mode == "disabled" and completed:
                    result["delegations"] = []
                    self.tasks.event(
                        s.id,
                        "delegation_error",
                        {"error": "委派已关闭，本次请求未提交到后台。"},
                    )
                self.tasks.event(s.id, "chunk_result", result)
                await self.speak(s, result, seq)
                for delegation in result.get("delegations", []):
                    self.dispatch_delegation(s, delegation)
                if (
                    completed
                    or result.get("turn_eos")
                    or result.get("state") == "listen"
                ):
                    s.tag_opened_at = None
                s.queue.task_done()
        except Exception as e:
            s.failed = str(e)
            self.tasks.event(s.id, "session_error", {"error": str(e)})
        finally:
            self.tasks.close_session(s.id)

    async def close_session(self, s):
        if s.closed:
            return
        s.closed = True
        self.tasks.close_session(s.id)
        await self.interrupt(s, "session_closed")
        while not s.queue.empty():
            s.queue.get_nowait()
            s.queue.task_done()
        if not s.task.done():
            s.queue.put_nowait(None)
        await s.task
        if s.speech_writer is not None and not s.speech_writer.done():
            s.speech_commands.put_nowait(None)
            await s.speech_writer
        for rid, t in list(s.speech_readers.items()):
            t.cancel()
        if s.speech_readers:
            await asyncio.gather(
                *list(s.speech_readers.values()), return_exceptions=True
            )
        await asyncio.to_thread(self.frontend.close, s.id)
        self.tasks.event(s.id, "session_closed", {})

    async def close(self):
        for s in self.sessions.values():
            await self.close_session(s)
        for t in self.background:
            t.cancel()
        await asyncio.gather(*self.background, return_exceptions=True)
        self.frontend.stop()
        self.pool.shutdown(wait=True)
        await self.client.aclose()
        await asyncio.to_thread(self.save_state)
        self.tasks.close()


h = None


def load_worker_key(path: Path) -> str:
    """Create the local worker credential only when the server starts."""
    if not path.exists():
        with os.fdopen(
            os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
        ) as f:
            f.write(secrets.token_urlsafe(32))
    key = path.read_text().strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("Invalid worker credential")
    return key


@asynccontextmanager
async def lifespan(app):
    global h
    app.state.worker_key = load_worker_key(ROOT / "config/worker.key")
    h = Harness()
    await h.start()
    import gc

    gc.collect()
    gc.freeze()
    h.gc_pauses = []
    gc_starts = {}

    def observe_gc(phase, info):
        generation = info["generation"]
        if phase == "start":
            gc_starts[generation] = time.perf_counter()
        else:
            ended = time.perf_counter()
            elapsed = (ended - gc_starts.pop(generation, ended)) * 1000
            if elapsed >= 1:
                h.gc_pauses.append(
                    {"generation": generation, "at": ended, "duration_ms": elapsed}
                )
                h.gc_pauses[:] = h.gc_pauses[-64:]

    gc.callbacks.append(observe_gc)
    try:
        yield
    finally:
        gc.callbacks.remove(observe_gc)
        await h.close()


app = FastAPI(lifespan=lifespan)


def worker_auth(request: Request, authorization: str = Header(default="")):
    key = getattr(request.app.state, "worker_key", None)
    if (
        not key
        or not authorization.isascii()
        or not secrets.compare_digest(authorization, "Bearer " + key)
    ):
        raise HTTPException(401, "worker credential required")


def session(sid):
    s = h.sessions.get(sid)
    if s is None:
        raise HTTPException(404, "unknown session")
    return s


@app.get("/health")
async def health():
    h.tasks.expire()
    try:
        r = await h.client.get("/health")
        r.raise_for_status()
    except httpx.HTTPError:
        raise HTTPException(503, "native speech service warming or unavailable")
    frontend_health = await asyncio.to_thread(h.frontend.health)
    if not frontend_health["scheduler_alive"]:
        raise HTTPException(503, "native thinker scheduler terminated")
    return frontend_health | {
        "ready": True,
        "gc_pauses": getattr(h, "gc_pauses", []),
        "checkpoint": h.frontend.info.get("checkpoint"),
        "chunk_ms": h.frontend.info.get("chunk_ms", [200, 400]),
        "tts": r.json(),
        "background_protocol": "lease-v1",
        "active_workers": h.tasks.active_workers(),
        "gateway_sessions": {
            sid: {
                "closed": s.closed,
                "failed": s.failed,
                "queued_audio": s.queue.qsize(),
                "last_audio_seq": s.seq,
                "active_speech": s.active_speech,
                "speech_readers": len(s.speech_readers),
            }
            for sid, s in h.sessions.items()
            if not s.closed
        },
    }


@app.post("/sessions")
async def create_session(body: dict = Body(default={})):
    delegation_mode = body.get("delegation_mode", "preview")
    if delegation_mode not in ("disabled", "preview", "execute"):
        raise HTTPException(422, "Unknown delegation mode")
    if delegation_mode == "execute" and not h.frontend.info.get("automatic_delegation"):
        raise HTTPException(422, "Backend execution is disabled. Select preview mode.")
    maximum = h.frontend.info.get("max_sessions", 16)
    # Reserve a slot while prefill runs off the event loop. Concurrent calls
    # otherwise all observe the same free slot before registration.
    if h.opening_sessions + sum(not s.closed for s in h.sessions.values()) >= maximum:
        raise HTTPException(429, f"admission max {maximum} sessions")
    ms = body.get("chunk_ms", 400)
    supported = h.frontend.info.get("chunk_ms", [200, 400])
    if ms not in supported:
        raise HTTPException(422, f"chunk_ms must be one of {supported}")
    backend_model = body.get("backend_model")
    if backend_model is not None:
        config = ROOT / "config/responses_backend.json"
        if not config.exists():
            config = ROOT / "config/responses_backend.example.json"
        allowed_models = json.loads(config.read_text())["allowed_models"]
        if backend_model not in allowed_models:
            raise HTTPException(422, "unsupported backend model")
    prompt = body.get("system_prompt")
    try:
        # Validate the common request type before allocating a native session.
        custom = resolve_system_prompt(prompt, "")["text"]
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    supports_prompt = h.frontend.info.get("supports_custom_system_prompt", False)
    if custom and not supports_prompt:
        raise HTTPException(422, "当前前台不支持自定义系统提示词。")
    sid = uuid.uuid4().hex
    open_session = (
        functools.partial(h.frontend.open, sid, system_prompt=prompt)
        if supports_prompt
        else functools.partial(h.frontend.open, sid)
    )
    h.opening_sessions += 1
    try:
        # Prefix prefill must not occupy the executor that submits realtime audio.
        opening = asyncio.create_task(asyncio.to_thread(open_session))
        try:
            opened = await asyncio.shield(opening)
        except asyncio.CancelledError:
            # Cancelling a waiter cannot stop a thread that is already in open().
            # Retain the reservation until we have released any late handle.
            try:
                await opening
            except Exception:
                # The frontend rolls back a failed open itself.
                pass
            else:
                await asyncio.to_thread(h.frontend.close, sid)
            raise
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    finally:
        h.opening_sessions -= 1
    effective_prompt = opened.get("system_prompt") if supports_prompt else None
    s = Session(
        sid,
        ms,
        body.get("tts", True),
        backend_model=backend_model,
        system_prompt=effective_prompt,
        delegation_mode=delegation_mode,
    )
    s.catch_up = body.get("catch_up") is True
    h.sessions[sid] = s
    s.task = asyncio.create_task(h.loop(s))
    return {
        "session_id": sid,
        "backend_model": backend_model,
        "chunk_ms": ms,
        "sample_rate": 16000,
        "format": "float32 mono little-endian",
        "events": f"/sessions/{sid}/events",
        "audio": f"/sessions/{sid}/audio",
        "tts": s.tts,
        "system_prompt": s.system_prompt,
        "delegation_mode": s.delegation_mode,
        "preview_only": s.delegation_mode == "preview",
        "system_prefill_ms": opened.get("system_prefill_ms", 0),
    }


@app.get("/sessions/{sid}")
async def state(sid: str):
    s = session(sid)
    return {
        "backend_model": s.backend_model,
        "system_prompt": s.system_prompt,
        "delegation_mode": s.delegation_mode,
        "preview_only": s.delegation_mode == "preview",
        "last_audio_seq": s.seq,
        "queued_audio": s.queue.qsize(),
        "closed": s.closed,
        "failed": s.failed,
        "speech_readers": len(s.speech_readers),
        "tasks": [h.tasks.public(t) for t in h.tasks.list(sid)],
    }


@app.post("/sessions/{sid}/chunks", status_code=202)
async def chunk(sid: str, seq: int, request: Request):
    s = session(sid)
    raw = await request.body()
    if s.closed or s.failed:
        raise HTTPException(409, "session closed or failed")
    if seq != s.seq + 1:
        raise HTTPException(409, f"expected seq {s.seq + 1}")
    if len(raw) != s.ms * 16 * 4:
        raise HTTPException(422, f"{s.ms}ms requires {s.ms * 16} float32 samples")
    audio = np.frombuffer(raw, dtype="<f4").copy()
    if not np.isfinite(audio).all():
        raise HTTPException(422, "nonfinite PCM")
    try:
        s.queue.put_nowait((seq, audio, time.perf_counter()))
    except asyncio.QueueFull:
        raise HTTPException(429, "audio queue full; not accepted")
    s.seq = seq
    return {"accepted": seq, "queued_audio": s.queue.qsize()}


@app.get("/sessions/{sid}/audio")
async def audio_events(sid: str, request: Request):
    s = session(sid)

    async def stream():
        while not s.closed:
            if await request.is_disconnected():
                return
            try:
                e = await asyncio.wait_for(s.audio.get(), 0.5)
            except asyncio.TimeoutError:
                continue
            yield json.dumps(e, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.post("/sessions/{sid}/speech/finish")
async def finish_speech(sid: str):
    await h.finish_speech(session(sid))
    return {"finished_input": True}


@app.post("/sessions/{sid}/interrupt")
async def interrupt(sid: str):
    s = session(sid)
    await h.interrupt(s)
    return {"epoch": s.epoch}


@app.get("/sessions/{sid}/events")
async def events(sid: str, request: Request, after: int = 0, follow: bool = True):
    s = session(sid)

    async def stream():
        cursor = after
        while True:
            s.changed.clear()
            rows = h.tasks.events(sid, cursor)
            for row in rows:
                cursor = row["seq"]
                yield json.dumps(row, ensure_ascii=False) + "\n"
            if not follow or s.closed or await request.is_disconnected():
                return
            if rows:
                continue
            try:
                await asyncio.wait_for(s.changed.wait(), 0.5)
            except asyncio.TimeoutError:
                pass

    return StreamingResponse(stream(), media_type="application/x-ndjson")


@app.delete("/sessions/{sid}")
async def delete_session(sid: str):
    await h.close_session(session(sid))
    return {"closed": True}


@app.get("/sessions/{sid}/tasks")
async def tasks(sid: str):
    session(sid)
    h.tasks.expire()
    return [h.tasks.public(t) for t in h.tasks.list(sid)]


@app.post("/backend/claim", dependencies=[Depends(worker_auth)])
async def claim(body: dict = Body(...)):
    name = body.get("worker")
    if not isinstance(name, str) or not name:
        raise HTTPException(422, "worker name required")
    task = h.tasks.claim(name)
    if not task and body.get("wait") is True:
        h.work_available.clear()
        try:
            await asyncio.wait_for(h.work_available.wait(), 2)
        except asyncio.TimeoutError:
            pass
        task = h.tasks.claim(name)
    return {"task": task}


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: str
    task_id: str
    revision: int
    lease: str
    status: str | None = None
    message: str | None = None
    result: str | None = None
    foreground_summary: str | None = None
    backend_model_used: str | None = None
    summary_ready: bool = False
    artifacts: list[str] | None = None


@app.post("/backend/report", dependencies=[Depends(worker_auth)])
async def report(body: Report):
    try:
        return h.tasks.report(**body.model_dump())
    except ValueError as e:
        raise HTTPException(409, str(e))


@app.post("/sessions/{sid}/tasks/{tid}/control")
async def control_task(sid: str, tid: str, body: dict = Body(...)):
    s = session(sid)
    if s.closed:
        raise HTTPException(409, "session closed")
    try:
        return h.tasks.dispatch(
            sid,
            {
                "id": "client_" + uuid.uuid4().hex,
                "type": "function",
                "name": "control_task",
                "arguments": {"task_id": tid, "action": body.get("action")},
            },
        )
    except (ValueError, jsonschema.ValidationError) as e:
        raise HTTPException(422, str(e))
