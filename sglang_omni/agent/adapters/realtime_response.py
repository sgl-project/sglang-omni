# SPDX-License-Identifier: Apache-2.0
"""Response lifecycle, speech synthesis pump, and cancellation for the Realtime bridge."""

from __future__ import annotations

import asyncio
import base64
import logging
from uuid import uuid4

from sglang_omni.agent.adapters.audio_io import SpeechSynthesizer
from sglang_omni.agent.adapters.openai_audio_client import AudioApiError
from sglang_omni.agent.adapters.realtime_protocol import (
    REALTIME_AUDIO_CHUNK_MS,
    REALTIME_SAMPLE_RATE,
    EventIdGenerator,
    WireSender,
)
from sglang_omni.agent.backend import OutputEvent, OutputEventKind
from sglang_omni.agent.coordinator import AsyncAgentCoordinator
from sglang_omni.agent.event import EventKind
from sglang_omni.agent.session import ItemKind, ItemRecord

logger = logging.getLogger(__name__)

SENTENCE_END_CHARS = (".", "!", "?", "。", "！", "？", "\n")


class ResponseDriver:
    """Maps coordinator output events onto one active GA response at a time."""

    def __init__(
        self,
        session_id: str,
        coordinator: AsyncAgentCoordinator,
        sender: WireSender,
        synthesizer: SpeechSynthesizer,
        event_ids: EventIdGenerator,
        voice: str,
    ) -> None:
        self.session_id = session_id
        self.coordinator = coordinator
        self.sender = sender
        self.synthesizer = synthesizer
        self.event_ids = event_ids
        self.voice = voice
        self.response_counter = 0
        self.active_response_id: str | None = None
        self.active_response_item_id = ""
        self.active_response_epoch = 0
        self.response_text_parts: list[str] = []
        self.pending_speech_text = ""
        self.response_output_items: list[dict[str, object]] = []
        self.response_done_ids: set[str] = set()
        self.response_create_pending = False
        self.response_create_pending_cue = ""
        self.output_queue: asyncio.Queue[OutputEvent] | None = None
        self.pump_task: asyncio.Task[None] | None = None
        self.response_task: asyncio.Task[None] | None = None
        self.tts_jobs: asyncio.Queue[tuple[str, str]] | None = None
        self.tts_worker_task: asyncio.Task[None] | None = None
        self.tts_clauses_this_response = 0
        self.max_tts_clauses_per_response = 6
        self.dropped_speech_clauses = 0
        self.stopped = False

    async def emit(self, event: dict[str, object]) -> None:
        event.setdefault("event_id", self.event_ids.next_id())
        await self.sender.send(event)

    async def start(self) -> None:
        self.output_queue = self.coordinator.subscribe_output(self.session_id)
        self.tts_jobs = asyncio.Queue()
        self.tts_worker_task = asyncio.create_task(self.run_tts_worker())
        self.pump_task = asyncio.create_task(self.run_output_pump())

    def enqueue_speech(self, text: str, response_id: str) -> None:
        if self.tts_jobs is None or self.stopped or not text.strip():
            return
        else:
            pass
        if self.tts_clauses_this_response >= self.max_tts_clauses_per_response:
            self.dropped_speech_clauses += 1
            if self.dropped_speech_clauses <= 3:
                logger.warning(
                    f"Speech clause cap reached for {self.session_id}; dropping extra spoken clause"
                )
            else:
                pass
            return
        else:
            pass
        self.tts_clauses_this_response += 1
        self.tts_jobs.put_nowait((response_id, text))

    async def run_tts_worker(self) -> None:
        queue = self.tts_jobs
        if queue is None:
            return
        else:
            pass
        while not self.stopped:
            rid, clause = await queue.get()
            try:
                if (
                    rid == self.active_response_id
                    and rid not in self.response_done_ids
                    and self.active_response_id is not None
                ):
                    await self.synthesize_and_emit(clause, rid)
                else:
                    pass
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(f"TTS worker failed for {self.session_id}")
            finally:
                queue.task_done()

    async def start_or_defer_response(self, cue_text: str) -> None:
        if self.stopped:
            return
        else:
            pass
        if self.active_response_id is not None:
            self.response_create_pending = True
            self.response_create_pending_cue = cue_text
        else:
            await self.begin_response(cue_text)

    async def begin_response(self, cue_text: str) -> None:
        snapshot = await self.coordinator.sessions.get_snapshot(self.session_id)
        self.response_counter += 1
        response_id = f"resp_{self.response_counter}_{uuid4().hex[:8]}"
        self.active_response_id = response_id
        self.active_response_item_id = f"item_{response_id}"
        self.active_response_epoch = snapshot.current_epoch
        self.response_text_parts = []
        self.pending_speech_text = ""
        self.tts_clauses_this_response = 0
        self.response_output_items = []
        await self.emit(
            {
                "type": "response.created",
                "response": {
                    "id": response_id,
                    "object": "realtime.response",
                    "status": "in_progress",
                    "output_modalities": ["audio"],
                    "output": [],
                },
            }
        )
        self.response_task = asyncio.create_task(self.run_model_step(cue_text))

    async def run_model_step(self, cue_text: str) -> None:
        try:
            stream_id = await self.coordinator.submit_user_input(
                self.session_id, cue_text, replaces_task=False
            )
            await self.coordinator.wait_stream(stream_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception(f"Model step failed for session {self.session_id}: {exc}")
            rid = self.active_response_id
            if rid is not None and rid not in self.response_done_ids:
                self.response_done_ids.add(rid)
                self.active_response_id = None
                await self.emit(
                    {
                        "type": "response.done",
                        "response": {
                            "id": rid,
                            "object": "realtime.response",
                            "status": "incomplete",
                            "status_details": {
                                "type": "incomplete",
                                "reason": str(exc),
                            },
                            "output": [],
                        },
                    }
                )
            else:
                pass
        else:
            pass

    async def run_output_pump(self) -> None:
        queue = self.output_queue
        if queue is None:
            raise RuntimeError("ResponseDriver.start must run before its pump")
        else:
            pass
        while not self.stopped:
            output = await queue.get()
            try:
                await self.process_output_event(output)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    f"Output pump failed processing event for {self.session_id}; continuing pump"
                )

    async def process_output_event(self, output: OutputEvent) -> None:
        rid = self.active_response_id
        if (
            rid is None
            or output.epoch != self.active_response_epoch
            or rid in self.response_done_ids
        ):
            return
        else:
            pass
        kind = output.kind
        if kind == OutputEventKind.TEXT_DELTA:
            self.response_text_parts.append(output.text)
            self.pending_speech_text += output.text
            if self.pending_speech_text.rstrip().endswith(SENTENCE_END_CHARS):
                clause = self.pending_speech_text
                self.pending_speech_text = ""
                self.enqueue_speech(clause, rid)
            else:
                pass
        elif kind == OutputEventKind.ACTION_COMMITTED:
            output_index = len(self.response_output_items)
            fc_item: dict[str, object] = {
                "id": f"item_{uuid4().hex[:20]}",
                "type": "function_call",
                "status": "completed",
                "name": output.tool_name,
                "call_id": output.call_id,
                "arguments": output.arguments_json,
            }
            await self.emit(
                {
                    "type": "response.output_item.added",
                    "response_id": rid,
                    "output_index": output_index,
                    "item": dict(fc_item),
                }
            )
            snapshot = await self.coordinator.sessions.get_snapshot(self.session_id)
            await self.coordinator.record_item(
                self.session_id,
                ItemRecord(
                    item_id=str(fc_item["id"]),
                    item_type=ItemKind.FUNCTION_CALL,
                    tool_name=output.tool_name,
                    call_id=output.call_id,
                    arguments_json=output.arguments_json,
                    epoch=snapshot.current_epoch,
                ),
            )
            await self.emit(
                {
                    "type": "response.output_item.done",
                    "response_id": rid,
                    "output_index": output_index,
                    "item": fc_item,
                }
            )
            self.response_output_items.append(fc_item)
        elif kind == OutputEventKind.TURN_COMPLETED:
            await self.complete_response("completed")
        else:
            pass

    async def synthesize_and_emit(self, text: str, response_id: str) -> None:
        if not text.strip():
            return
        else:
            pass
        try:
            pcm_bytes = await self.synthesizer.synthesize(text, self.voice)
        except AudioApiError as exc:
            logger.warning(
                f"External TTS failed for {self.session_id}; omitting audio clause: {exc}"
            )
            return
        if (
            self.active_response_id != response_id
            or response_id in self.response_done_ids
        ):
            return
        else:
            pass
        bytes_per_frame = REALTIME_SAMPLE_RATE * 2 * REALTIME_AUDIO_CHUNK_MS // 1000
        item_id = self.active_response_item_id
        await self.emit(
            {
                "type": "response.output_audio_transcript.delta",
                "response_id": response_id,
                "item_id": item_id,
                "output_index": 0,
                "content_index": 0,
                "delta": text,
            }
        )
        offset = 0
        while offset < len(pcm_bytes):
            chunk = pcm_bytes[offset : offset + bytes_per_frame]
            offset += bytes_per_frame
            if (
                self.active_response_id != response_id
                or response_id in self.response_done_ids
            ):
                return
            else:
                pass
            await self.emit(
                {
                    "type": "response.output_audio.delta",
                    "response_id": response_id,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                    "delta": base64.b64encode(chunk).decode("ascii"),
                }
            )
            await asyncio.sleep(0)

    async def complete_response(self, status: str) -> None:
        rid = self.active_response_id
        if rid is None or rid in self.response_done_ids:
            return
        else:
            pass
        if self.pending_speech_text:
            remaining = self.pending_speech_text
            self.pending_speech_text = ""
            self.enqueue_speech(remaining, rid)
        else:
            pass
        if self.tts_jobs is not None:
            await self.tts_jobs.join()
            if self.active_response_id != rid or rid in self.response_done_ids:
                return
            else:
                pass
        else:
            pass

        full_text = "".join(self.response_text_parts)
        item_id = self.active_response_item_id
        if full_text:
            await self.emit(
                {
                    "type": "response.output_audio.done",
                    "response_id": rid,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": 0,
                }
            )
            message_item: dict[str, object] = {
                "id": item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_audio", "transcript": full_text}],
            }
            snapshot = await self.coordinator.sessions.get_snapshot(self.session_id)
            await self.coordinator.record_item(
                self.session_id,
                ItemRecord(
                    item_id=item_id,
                    item_type=ItemKind.MESSAGE,
                    role="assistant",
                    text=full_text,
                    epoch=snapshot.current_epoch,
                ),
            )
            await self.emit(
                {
                    "type": "response.output_item.done",
                    "response_id": rid,
                    "output_index": len(self.response_output_items),
                    "item": message_item,
                }
            )
            self.response_output_items.append(message_item)
        else:
            pass

        self.response_done_ids.add(rid)
        self.active_response_id = None
        await self.emit(
            {
                "type": "response.done",
                "response": {
                    "id": rid,
                    "object": "realtime.response",
                    "status": status,
                    "output": self.response_output_items,
                },
            }
        )
        if self.response_create_pending:
            cue = (
                self.response_create_pending_cue
                or "Continue based on the latest tool results."
            )
            self.response_create_pending = False
            self.response_create_pending_cue = ""
            await self.begin_response(cue)
        else:
            pass

    async def interrupt(
        self, reason: str, coordinator_event: EventKind = EventKind.USER_STOP
    ) -> None:
        old_response_id = self.active_response_id
        self.active_response_id = None
        self.pending_speech_text = ""
        task = self.response_task
        self.response_task = None
        if task is not None and not task.done():
            task.cancel()
        else:
            pass
        await self.coordinator.interrupt(self.session_id, coordinator_event)
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        else:
            pass
        if (
            old_response_id is not None
            and old_response_id not in self.response_done_ids
        ):
            self.response_done_ids.add(old_response_id)
            await self.emit(
                {
                    "type": "response.done",
                    "response": {
                        "id": old_response_id,
                        "object": "realtime.response",
                        "status": "cancelled",
                        "status_details": {"type": "cancelled", "reason": reason},
                        "output": [],
                    },
                }
            )
        else:
            pass

    async def stop(self) -> None:
        self.stopped = True
        pump = self.pump_task
        task = self.response_task
        tts_worker = self.tts_worker_task
        self.pump_task = None
        self.response_task = None
        self.tts_worker_task = None
        for item in (pump, task, tts_worker):
            if item is not None:
                item.cancel()
            else:
                pass
        for item in (pump, task):
            if item is not None:
                await asyncio.gather(item, return_exceptions=True)
            else:
                pass
        if self.output_queue is not None:
            self.coordinator.unsubscribe_output(self.session_id, self.output_queue)
        else:
            pass
