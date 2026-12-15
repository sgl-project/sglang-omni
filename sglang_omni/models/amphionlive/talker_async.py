# SPDX-License-Identifier: Apache-2.0
"""Run talker synthesis and bounded EOS drains on a dedicated worker."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

import torch

from sglang_omni.admission import QueueFullError
from sglang_omni.models.amphionlive.frame_payloads import FRAME_DURATION_MS
from sglang_omni.models.amphionlive.talker_utils import (
    TalkerFrameInput,
    TalkerRequestError,
    TalkerStepOutput,
)

logger = logging.getLogger(__name__)

DEFAULT_RUN_AHEAD_MS = 1000
DEFAULT_MAX_PENDING_FRAMES = 256
DEFAULT_MAX_PENDING_BYTES = 4 << 20
DEFAULT_OPEN_TIMEOUT_SECONDS = 30.0
DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS = 15.0
EOS_DRAIN_CANCEL_POLL_SECONDS = 0.05


class DrainEmitter(Protocol):
    def __call__(self, output: TalkerStepOutput) -> None: ...


class AsyncSteppableTalkerBackend(Protocol):
    """Inner backend contract driven by AsyncTalkerBackend on its dedicated worker thread."""

    output_sample_rate_hz: int

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None: ...

    def abort_session(self, session_key: str) -> None: ...

    def close_session(self, session_key: str) -> None: ...

    def usage_bytes(self, session_key: str) -> int: ...

    def ingest_session_frame(
        self, session_key: str, frame_input: TalkerFrameInput
    ) -> None: ...

    def step_ready_sessions(
        self,
        session_horizons: list[tuple[str, int, int]],
        *,
        force_drain_sessions: set[str] | None = None,
    ) -> Mapping[str, TalkerStepOutput | TalkerRequestError]: ...

    def has_active_turn(self, session_key: str) -> bool: ...

    def warmup(self) -> None: ...

    def shutdown(self) -> None: ...


@dataclass(kw_only=True)
class AsyncControlCommand:
    """Synchronous lifecycle command dispatched to the AsyncTalkerBackend worker thread."""

    kind: Literal["open", "close", "warmup", "shutdown"]
    session_key: str = ""
    mailbox: AsyncSessionMailbox | None = None
    voice: str = ""
    voice_sample_pcm16: bytes | str | None = None
    eos_threshold: float | None = None
    seed: int | None = None
    done_event: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass(kw_only=True)
class AsyncSessionMailbox:
    """Thread-safe per-session event queue and synthesized audio buffer."""

    session_key: str
    latest_frame_index: int = -1
    active_reply_id: int | None = None
    playout_until_frame: int = -1
    error: TalkerRequestError | None = None
    needs_abort: bool = False
    pending_bytes: int = 0
    pending_events: list[TalkerFrameInput] = field(default_factory=list)
    ready_patches: list[bytes] = field(default_factory=list)
    ready_done_reason: str | None = None
    ready_done_reply_id: int | None = None
    ready_micro_timings: dict[str, float] = field(default_factory=dict)
    eos_drain_requested: bool = False
    eos_drain_done: threading.Event = field(default_factory=threading.Event)
    cached_usage_bytes: int = 0


class AsyncTalkerBackend:
    """Queue ordinary frames asynchronously and wait for the tail on EOS."""

    def __init__(
        self,
        inner: AsyncSteppableTalkerBackend,
        *,
        run_ahead_ms: int = DEFAULT_RUN_AHEAD_MS,
        eos_drain_timeout_seconds: float = DEFAULT_EOS_DRAIN_TIMEOUT_SECONDS,
        open_timeout_seconds: float = DEFAULT_OPEN_TIMEOUT_SECONDS,
        max_pending_frames: int = DEFAULT_MAX_PENDING_FRAMES,
        max_pending_bytes: int = DEFAULT_MAX_PENDING_BYTES,
        cuda_device: torch.device | None = None,
    ) -> None:
        self.inner: AsyncSteppableTalkerBackend = inner
        self.open_timeout_seconds: float = open_timeout_seconds
        self.max_pending_frames: int = max_pending_frames
        self.max_pending_bytes: int = max_pending_bytes
        self.output_sample_rate_hz: int = int(inner.output_sample_rate_hz)
        self.run_ahead_ms: int = max(0, int(run_ahead_ms))
        self.run_ahead_frames: int = max(
            0, round(self.run_ahead_ms / FRAME_DURATION_MS)
        )
        self.eos_drain_timeout_seconds: float = max(
            0.1, float(eos_drain_timeout_seconds)
        )
        if (
            cuda_device is not None
            and cuda_device.type == "cuda"
            and torch.cuda.is_available()
        ):
            device_index = (
                cuda_device.index
                if cuda_device.index is not None
                else torch.cuda.current_device()
            )
            self.cuda_device: torch.device | None = torch.device("cuda", device_index)
        else:
            self.cuda_device = None

        self.worker_stream: torch.cuda.Stream | None = None
        if self.cuda_device is not None:
            self.worker_stream = torch.cuda.Stream(device=self.cuda_device)
            self.worker_stream.wait_stream(torch.cuda.current_stream(self.cuda_device))
        else:
            pass

        self.lock: threading.Lock = threading.Lock()
        self.wakeup: threading.Condition = threading.Condition(self.lock)
        self.mailboxes: dict[str, AsyncSessionMailbox] = {}
        self.control_commands: list[AsyncControlCommand] = []
        self.worker_error: BaseException | None = None
        self.shutdown_command: AsyncControlCommand | None = None

        self.worker_thread: threading.Thread = threading.Thread(
            target=self.worker_loop,
            name="amphionlive-talker-worker",
            daemon=True,
        )
        self.worker_thread.start()

    def require_running_worker_locked(self) -> None:
        if self.worker_error is not None:
            raise RuntimeError(
                "AsyncTalkerBackend worker thread failed"
            ) from self.worker_error
        elif self.shutdown_command is not None:
            raise RuntimeError("Talker worker shutdown has started")
        else:
            pass

    def warmup(self) -> None:
        """Run inner backend warmup on the dedicated worker thread and CUDA stream."""
        command = AsyncControlCommand(kind="warmup")
        with self.lock:
            self.require_running_worker_locked()
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait()
        if command.error is not None:
            raise command.error
        else:
            pass

    def open_session(
        self,
        session_key: str,
        voice: str,
        voice_sample_pcm16: bytes | str | None,
        *,
        eos_threshold: float | None = None,
        seed: int | None = None,
    ) -> None:
        mailbox = AsyncSessionMailbox(session_key=session_key)
        command = AsyncControlCommand(
            kind="open",
            mailbox=mailbox,
            eos_threshold=eos_threshold,
            seed=seed,
            session_key=session_key,
            voice=voice,
            voice_sample_pcm16=voice_sample_pcm16,
        )
        with self.lock:
            self.require_running_worker_locked()
            previous = self.mailboxes.get(session_key)
            if previous is not None:
                self.abort_mailbox_locked(previous)
            else:
                pass
            self.mailboxes[session_key] = mailbox
            self.control_commands.append(command)
            self.wakeup.notify_all()
        command.done_event.wait(timeout=self.open_timeout_seconds)
        with self.lock:
            if not command.done_event.is_set():
                error: BaseException = TimeoutError(
                    f"Opening talker session {session_key} timed out"
                )
            elif command.error is not None:
                error = command.error
            else:
                return
            if self.mailboxes.get(session_key) is mailbox:
                self.mailboxes.pop(session_key)
            else:
                pass
        raise error

    def abort_session(self, session_key: str) -> None:
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is None or mailbox.error is not None:
                return
            else:
                pass
            self.abort_mailbox_locked(mailbox)

    def abort_mailbox_locked(
        self, mailbox: AsyncSessionMailbox, error: TalkerRequestError | None = None
    ) -> None:
        mailbox.error = error
        mailbox.pending_events.clear()
        mailbox.pending_bytes = 0
        mailbox.ready_patches.clear()
        mailbox.ready_done_reason = None
        mailbox.ready_done_reply_id = None
        mailbox.ready_micro_timings.clear()
        mailbox.active_reply_id = None
        mailbox.playout_until_frame = -1
        mailbox.needs_abort = error is None
        mailbox.eos_drain_requested = False
        mailbox.eos_drain_done.set()
        if error is None:
            mailbox.eos_drain_done = threading.Event()
        else:
            mailbox.cached_usage_bytes = 0
        self.wakeup.notify_all()

    def close_session(self, session_key: str) -> None:
        command = AsyncControlCommand(kind="close", session_key=session_key)
        with self.lock:
            mailbox = self.mailboxes.pop(session_key, None)
            if mailbox is not None and mailbox.error is None:
                self.abort_mailbox_locked(mailbox)
            else:
                pass
            if self.shutdown_command is not None or self.worker_error is not None:
                return
            else:
                pass
            self.control_commands.append(command)
            self.wakeup.notify_all()
        if not command.done_event.wait(timeout=self.eos_drain_timeout_seconds):
            raise TimeoutError(f"Closing talker session {session_key} timed out")
        elif command.error is not None:
            raise command.error
        else:
            pass

    def usage_bytes(self, session_key: str) -> int:
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is None:
                return 0
            else:
                return (
                    mailbox.cached_usage_bytes
                    + mailbox.pending_bytes
                    + sum(map(len, mailbox.ready_patches))
                )

    def shutdown(self, timeout_seconds: float = 5.0) -> None:
        with self.lock:
            if self.shutdown_command is None and self.worker_error is None:
                self.shutdown_command = AsyncControlCommand(kind="shutdown")
                self.control_commands.append(self.shutdown_command)
                self.wakeup.notify_all()
            else:
                pass
            command = self.shutdown_command
        self.worker_thread.join(timeout=timeout_seconds)
        if self.worker_thread.is_alive():
            raise TimeoutError("Talker worker shutdown timed out")
        elif (
            self.worker_error is None
            and command is not None
            and command.error is not None
        ):
            raise command.error
        else:
            pass

    def drain_mailbox_locked(
        self, mailbox: AsyncSessionMailbox, output: TalkerStepOutput
    ) -> None:
        if mailbox.ready_patches:
            output.pcm_patches.extend(mailbox.ready_patches)
            mailbox.ready_patches.clear()
        else:
            pass
        if mailbox.ready_done_reason is not None:
            output.reply_done_reason = mailbox.ready_done_reason
            output.reply_done_reply_id = mailbox.ready_done_reply_id
            if (
                mailbox.ready_done_reply_id is None
                or mailbox.active_reply_id == mailbox.ready_done_reply_id
            ):
                mailbox.active_reply_id = None
            else:
                pass
            mailbox.ready_done_reason = None
            mailbox.ready_done_reply_id = None
        else:
            pass
        if mailbox.ready_micro_timings:
            for metric_name, value in mailbox.ready_micro_timings.items():
                output.micro_timings[metric_name] = (
                    output.micro_timings.get(metric_name, 0.0) + value
                )
            mailbox.ready_micro_timings.clear()
        else:
            pass

    def step_session(
        self,
        session_key: str,
        frame_input: TalkerFrameInput,
        *,
        cancel_event: threading.Event | None = None,
        emit_drain: DrainEmitter | None = None,
    ) -> TalkerStepOutput:
        return self.enqueue_frames(
            [(session_key, frame_input)],
            cancel_event=cancel_event,
            emit_drain=emit_drain,
        )[0]

    def enqueue_frames(
        self,
        batch: list[tuple[str, TalkerFrameInput]],
        *,
        cancel_event: threading.Event | None,
        emit_drain: DrainEmitter | None = None,
    ) -> list[TalkerStepOutput]:
        """Queue frames for the worker; an EOS frame waits for its tail drain unless cancel_event fires."""
        step_start = time.perf_counter()
        outputs = [TalkerStepOutput() for _ in batch]
        eos_wait_mailboxes: list[tuple[int, AsyncSessionMailbox, threading.Event]] = []

        with self.lock:
            self.require_running_worker_locked()
            for session_key, _ in batch:
                error = self.mailboxes[session_key].error
                if error is not None:
                    raise error
                else:
                    pass
            for session_index, (session_key, frame_input) in enumerate(batch):
                mailbox = self.mailboxes[session_key]
                if frame_input.yield_fired:
                    self.abort_mailbox_locked(mailbox)
                    outputs[session_index].reply_done_reason = "yield"
                    outputs[session_index].talker_speaking = False
                    continue
                else:
                    pass

                if (
                    frame_input.reply_started
                    and frame_input.reply_id is not None
                    and mailbox.active_reply_id is not None
                    and mailbox.active_reply_id != frame_input.reply_id
                ):
                    self.abort_mailbox_locked(mailbox)
                else:
                    pass

                frame_bytes = sum(
                    len(text.encode())
                    for text in (
                        frame_input.reply_text,
                        frame_input.reply_text_delta,
                        frame_input.previous_reply_text,
                        frame_input.reply_done_reason or "",
                        frame_input.previous_reply_done_reason or "",
                    )
                )
                if frame_input.eos:
                    # note (yutong): Reserve one terminal frame even when ordinary input is full.
                    is_full = (
                        mailbox.eos_drain_requested
                        or frame_bytes > self.max_pending_bytes
                    )
                else:
                    is_full = (
                        len(mailbox.pending_events) >= self.max_pending_frames
                        or mailbox.pending_bytes + frame_bytes > self.max_pending_bytes
                    )
                if is_full:
                    self.wakeup.notify_all()
                    raise QueueFullError()
                else:
                    mailbox.pending_bytes += frame_bytes
                mailbox.latest_frame_index = max(
                    mailbox.latest_frame_index, frame_input.frame_index
                )
                mailbox.pending_events.append(
                    replace(
                        frame_input, eos=False, tool_calls=[], upstream_micro_timings={}
                    )
                )
                is_immediate_empty_reply = (
                    frame_input.reply_started
                    and frame_input.reply_finished
                    and not frame_input.reply_text.strip()
                    and not frame_input.reply_text_delta.strip()
                )
                if frame_input.reply_started and frame_input.reply_id is not None:
                    mailbox.active_reply_id = (
                        None if is_immediate_empty_reply else frame_input.reply_id
                    )
                    mailbox.playout_until_frame = -1
                else:
                    pass

                if frame_input.eos:
                    mailbox.eos_drain_requested = True
                    mailbox.eos_drain_done.clear()
                    eos_wait_mailboxes.append(
                        (session_index, mailbox, mailbox.eos_drain_done)
                    )
                else:
                    self.drain_mailbox_locked(mailbox, outputs[session_index])
                    is_in_playout = (
                        mailbox.playout_until_frame >= 0
                        and mailbox.latest_frame_index < mailbox.playout_until_frame
                    )
                    if not is_in_playout and mailbox.active_reply_id is None:
                        mailbox.playout_until_frame = -1
                    else:
                        pass
                    outputs[session_index].talker_speaking = (
                        mailbox.active_reply_id is not None
                        or bool(outputs[session_index].pcm_patches)
                        or is_in_playout
                    )
            self.wakeup.notify_all()

        enqueue_end = time.perf_counter()
        enqueue_ms = (enqueue_end - step_start) * 1000.0
        deadline = enqueue_end + self.eos_drain_timeout_seconds
        for session_index, mailbox, generation in eos_wait_mailboxes:
            output = outputs[session_index]
            while True:
                with self.wakeup:
                    self.require_running_worker_locked()
                    if generation.is_set() or (
                        cancel_event is not None and cancel_event.is_set()
                    ):
                        break
                    else:
                        remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        output.reply_done_reason = "eos_drain_timeout"
                        output.reply_done_reply_id = mailbox.active_reply_id
                        self.abort_mailbox_locked(mailbox)
                        break
                    elif emit_drain is not None and mailbox.ready_patches:
                        patches = mailbox.ready_patches
                        mailbox.ready_patches = []
                    else:
                        self.wakeup.wait(
                            timeout=(
                                min(EOS_DRAIN_CANCEL_POLL_SECONDS, remaining)
                                if cancel_event is not None
                                else remaining
                            )
                        )
                        continue
                emit_drain(TalkerStepOutput(pcm_patches=patches, talker_speaking=True))
            output.micro_timings["talker_drain_wait_ms"] = (
                time.perf_counter() - enqueue_end
            ) * 1000.0

        if eos_wait_mailboxes:
            with self.lock:
                self.require_running_worker_locked()
                # note (yutong): A failed batch must leave healthy peers' PCM available for retry.
                for _, mailbox, generation in eos_wait_mailboxes:
                    if (
                        generation is mailbox.eos_drain_done
                        and mailbox.error is not None
                    ):
                        raise mailbox.error
                    else:
                        pass
                for session_index, mailbox, generation in eos_wait_mailboxes:
                    output = outputs[session_index]
                    if generation is not mailbox.eos_drain_done:
                        output.discarded = output.reply_done_reason is None
                        continue
                    elif cancel_event is not None and cancel_event.is_set():
                        self.abort_mailbox_locked(mailbox)
                        output.discarded = True
                        continue
                    else:
                        self.drain_mailbox_locked(mailbox, output)
                    if (
                        output.reply_done_reason is None
                        and mailbox.active_reply_id is not None
                    ):
                        output.reply_done_reason = "session_end"
                        output.reply_done_reply_id = mailbox.active_reply_id
                    else:
                        pass
                    mailbox.active_reply_id = None
                    mailbox.playout_until_frame = -1
        else:
            pass

        for output in outputs:
            output.micro_timings.setdefault("dots_engine_ms", 0.0)
            output.micro_timings.setdefault("vocoder_ms", 0.0)
            output.micro_timings.setdefault("talker_step_ms", enqueue_ms)
            output.micro_timings["talker_enqueue_ms"] = enqueue_ms
        return outputs

    def has_pending_work_locked(self) -> bool:
        if self.control_commands:
            return True
        else:
            pass
        for mailbox in self.mailboxes.values():
            if (
                mailbox.needs_abort
                or mailbox.pending_events
                or mailbox.eos_drain_requested
            ):
                return True
            else:
                pass
        return False

    # note (yutong): The worker mutates KV slot tensors allocated in the caller's thread-local inference mode.
    @torch.inference_mode()
    def worker_loop(self) -> None:
        try:
            if self.worker_stream is not None:
                torch.cuda.set_device(self.cuda_device)
                with torch.cuda.stream(self.worker_stream):
                    self.run_worker_iterations()
            else:
                self.run_worker_iterations()
        except BaseException as exc:
            logger.exception("AsyncTalkerBackend worker thread crashed")
            with self.lock:
                self.worker_error = exc
                for command in self.control_commands:
                    command.error = exc
                    command.done_event.set()
                self.control_commands.clear()
                for mailbox in self.mailboxes.values():
                    mailbox.eos_drain_requested = False
                    mailbox.eos_drain_done.set()
                self.wakeup.notify_all()
            try:
                self.inner.shutdown()
            except BaseException:
                logger.exception("Failed to shut down the crashed Talker backend")

    def process_control_commands(self, commands: list[AsyncControlCommand]) -> bool:
        for command in commands:
            if command.kind == "shutdown":
                try:
                    self.inner.shutdown()
                except BaseException as exc:
                    command.error = exc
                finally:
                    with self.lock:
                        for mailbox in self.mailboxes.values():
                            mailbox.eos_drain_done.set()
                        self.wakeup.notify_all()
                    command.done_event.set()
                return True
            elif command.kind == "open":
                try:
                    with self.lock:
                        if (
                            self.mailboxes.get(command.session_key)
                            is not command.mailbox
                        ):
                            raise RuntimeError("Talker open superseded")
                        else:
                            pass
                    self.inner.open_session(
                        command.session_key,
                        command.voice,
                        command.voice_sample_pcm16,
                        eos_threshold=command.eos_threshold,
                        seed=command.seed,
                    )
                    usage = self.inner.usage_bytes(command.session_key)
                    with self.lock:
                        mailbox = self.mailboxes.get(command.session_key)
                        if mailbox is command.mailbox and mailbox is not None:
                            mailbox.cached_usage_bytes = usage
                            command.done_event.set()
                            continue
                        else:
                            command.error = RuntimeError("Talker open superseded")
                    self.inner.close_session(command.session_key)
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            elif command.kind == "close":
                try:
                    self.inner.close_session(command.session_key)
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            elif command.kind == "warmup":
                try:
                    self.inner.warmup()
                except BaseException as exc:
                    command.error = exc
                finally:
                    command.done_event.set()
            else:
                command.done_event.set()
        return False

    def fail_session(
        self, session_key: str, generation: threading.Event, error: TalkerRequestError
    ) -> None:
        self.inner.abort_session(session_key)
        with self.lock:
            mailbox = self.mailboxes.get(session_key)
            if mailbox is not None and mailbox.eos_drain_done is generation:
                self.abort_mailbox_locked(mailbox, error.with_traceback(None))
            else:
                pass

    def run_worker_iterations(self) -> None:
        while True:
            with self.lock:
                commands = list(self.control_commands)
                self.control_commands.clear()
                aborts: list[str] = []
                ingests: list[tuple[str, list[TalkerFrameInput]]] = []
                horizons: list[tuple[str, int, int]] = []
                # note (yutong): Each abort or reopen creates a new drain event, even for the same key.
                generation_snapshot: dict[str, threading.Event] = {}
                force_drain_sessions: set[str] = set()

                for session_key, mailbox in self.mailboxes.items():
                    if mailbox.error is not None:
                        continue
                    else:
                        pass
                    if mailbox.needs_abort:
                        aborts.append(session_key)
                        mailbox.needs_abort = False
                    else:
                        pass
                    if mailbox.latest_frame_index < 0 and not (
                        mailbox.pending_events or mailbox.eos_drain_requested
                    ):
                        continue
                    else:
                        pass
                    generation_snapshot[session_key] = mailbox.eos_drain_done
                    if mailbox.pending_events:
                        ingests.append((session_key, mailbox.pending_events))
                        mailbox.pending_events = []
                        mailbox.pending_bytes = 0
                    else:
                        pass
                    if mailbox.latest_frame_index >= 0:
                        horizon = mailbox.latest_frame_index + self.run_ahead_frames
                        horizons.append(
                            (session_key, mailbox.latest_frame_index, horizon)
                        )
                    elif mailbox.eos_drain_requested:
                        horizons.append((session_key, 0, 0))
                    else:
                        pass
                    if mailbox.eos_drain_requested:
                        force_drain_sessions.add(session_key)
                    else:
                        pass

            if commands:
                should_stop = self.process_control_commands(commands)
                if should_stop:
                    return
                else:
                    pass
            else:
                pass

            for session_key in aborts:
                self.inner.abort_session(session_key)

            for session_key, events in ingests:
                try:
                    for event in events:
                        self.inner.ingest_session_frame(session_key, event)
                except ValueError as error:
                    self.fail_session(
                        session_key, generation_snapshot.pop(session_key), error
                    )
                    force_drain_sessions.discard(session_key)

            active_horizons = [
                entry
                for entry in horizons
                if entry[0] in generation_snapshot
                and (
                    self.inner.has_active_turn(entry[0])
                    or entry[0] in force_drain_sessions
                )
            ]
            stepped_outputs = self.inner.step_ready_sessions(
                active_horizons,
                force_drain_sessions=(
                    force_drain_sessions if force_drain_sessions else None
                ),
            )

            for session_key, result in stepped_outputs.items():
                if isinstance(result, TalkerRequestError):
                    self.fail_session(
                        session_key, generation_snapshot.pop(session_key), result
                    )
                    force_drain_sessions.discard(session_key)
                else:
                    pass

            usage_snapshot: dict[str, int] = {}
            for session_key in generation_snapshot:
                usage_snapshot[session_key] = self.inner.usage_bytes(session_key)

            completed_drains: set[str] = set()
            for session_key in force_drain_sessions:
                if (
                    not self.inner.has_active_turn(session_key)
                    or session_key not in stepped_outputs
                ):
                    self.inner.abort_session(session_key)
                    usage_snapshot[session_key] = self.inner.usage_bytes(session_key)
                    completed_drains.add(session_key)
                else:
                    pass

            with self.lock:
                for session_key, generation in generation_snapshot.items():
                    mailbox = self.mailboxes.get(session_key)
                    if mailbox is None or mailbox.eos_drain_done is not generation:
                        continue
                    else:
                        mailbox.cached_usage_bytes = usage_snapshot[session_key]
                    if session_key in completed_drains and not mailbox.pending_events:
                        mailbox.eos_drain_requested = False
                        mailbox.eos_drain_done.set()
                        self.wakeup.notify_all()
                    else:
                        pass
                    step_output = stepped_outputs.get(session_key)
                    if step_output is None or isinstance(
                        step_output, TalkerRequestError
                    ):
                        continue
                    else:
                        pass
                    if step_output.pcm_patches:
                        mailbox.ready_patches.extend(step_output.pcm_patches)
                        if mailbox.eos_drain_requested:
                            self.wakeup.notify_all()
                        else:
                            pass
                    else:
                        pass
                    if step_output.playout_end_frame is not None:
                        if step_output.playout_end_frame > mailbox.playout_until_frame:
                            mailbox.playout_until_frame = step_output.playout_end_frame
                        else:
                            pass
                    else:
                        pass
                    if step_output.reply_done_reason is not None:
                        mailbox.ready_done_reason = step_output.reply_done_reason
                        mailbox.ready_done_reply_id = step_output.reply_done_reply_id
                    else:
                        pass
                    for timing_key, timing_value in step_output.micro_timings.items():
                        mailbox.ready_micro_timings[timing_key] = (
                            mailbox.ready_micro_timings.get(timing_key, 0.0)
                            + timing_value
                        )

                made_progress = bool(stepped_outputs) or bool(commands) or bool(aborts)
                if not made_progress and not self.has_pending_work_locked():
                    self.wakeup.wait()
                else:
                    pass
