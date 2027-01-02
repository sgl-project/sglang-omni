"""Sends the next step's request early, while a click settles."""

from __future__ import annotations

import asyncio
import collections
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field

import httpx
from gateway.config import settings
from gateway.executor.requests import (
    MODEL_TIMING,
    executor_headers,
    model_call,
    request_key,
    screen_upload,
    sse_lines,
    sse_payload,
    with_call_id,
)
from gateway.tool_calls import action_choices

# Send a screenshot taken while a click settles. A step that would send the same request then uses the finished reply, and one with the same screenshot only decodes.
DRAFT_STEPS = settings.draft_steps
# When the early frames of a settle are taken. Many pages have finished in the first one; the second one takes its place if the page went on changing.
PREFILL_AT_S = (0.0, 0.125)
# The same for a hosted endpoint, where a frame is sent only if the click changed the page, the frame before looks the same and nothing is loading. Of 245 clicks on 24 public sites, 74 would send one, and 7 of these would go unused.
HOSTED_FRAMES_AT_S = (0.0, 0.06, 0.125, 0.25)
LOADS_TIMEOUT_S = 0.2
ADMISSION_RECHECK_DELAY_S = 0.040
ADMISSION_RECHECK_TIMEOUT_S = 0.020
ADMISSION_RECHECK_MARGIN_S = 0.010
# Note (Jiaxin Deng): a request between two chunks of its prefill is in none of the request counts, only in the tokens.
LOAD_COUNTS = (
    "num_running_reqs",
    "num_waiting_reqs",
    "num_unreceived_reqs",
    "num_total_tokens",
)


def carries_text(line: str) -> bool:
    payload = sse_payload(line)
    if not payload.startswith("{"):
        return False
    else:
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            return False
    return not data.get("error") and any(
        (choice.get("delta") or {}).get("content")
        for choice in action_choices(data.get("choices", []))
    )


def finished(lines: list[str]) -> bool:
    payloads = [sse_payload(line) for line in lines]
    if "[DONE]" not in payloads:
        return False
    else:
        try:
            chunks = [
                json.loads(payload) for payload in payloads if payload.startswith("{")
            ]
        except json.JSONDecodeError:
            return False
    reasons = [
        choice.get("finish_reason")
        for data in chunks
        for choice in action_choices(data.get("choices", []))
    ]
    return reasons[-1:] == ["stop"] and not any(data.get("error") for data in chunks)


class DraftReply:
    """The reply to an early request, which a step can read while the model is still writing it."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.is_sent = False
        self.is_ended = False
        self.error: httpx.HTTPError | None = None
        self.writing: asyncio.Task[None] | None = None
        self.has_text = asyncio.Event()
        self.has_news = asyncio.Event()
        self.outcome: str | None = None
        self.origin = "post_action"
        self.report: Callable[..., None] = lambda state, reason=None: None

    def finish(self, state: str, reason: str | None = None) -> None:
        if self.outcome is None:
            self.outcome = state
            self.report(state, reason)

    def add(self, line: str) -> None:
        self.lines.append(line)
        self.has_news.set()
        if not self.has_text.is_set() and carries_text(line):
            self.has_text.set()
            if self.origin == "post_action":
                self.report("first_text")
        else:
            pass

    def end(self) -> None:
        self.is_ended = True
        self.has_news.set()
        self.has_text.set()

    async def read(self) -> AsyncIterator[str]:
        """Its lines as they come. Closing this early ends the request, as it does for a step's own."""
        count = 0
        try:
            while count < len(self.lines) or not self.is_ended:
                if count < len(self.lines):
                    count += 1
                    yield self.lines[count - 1]
                else:
                    self.has_news.clear()
                    await self.has_news.wait()
            if self.error is not None:
                raise self.error
            else:
                pass
        finally:
            if self.is_ended or self.writing is None:
                pass
            else:
                self.writing.cancel()
                await asyncio.wait([self.writing])


@dataclass
class FramePrefill:
    """Sends a screenshot ahead of the step that will read it, when the server has nothing else to do."""

    base_url: str
    client: httpx.AsyncClient
    emit: Callable[[dict], Awaitable[None]]
    key_variable: str = "EXECUTOR_API_KEY"
    inflight: dict[bytes, asyncio.Task] = field(default_factory=dict)
    warmed: collections.deque = field(
        default_factory=lambda: collections.deque(maxlen=4)
    )
    sent: int = 0
    # The server answered a request with a client error, as a model that reads no images does.
    refused: bool = False
    replies: dict[bytes, DraftReply] = field(default_factory=dict)
    # Whether the request may write its whole reply, for a step that turns out to send the same one.
    drafts = True
    # When settle takes its early frames, and whether it sends one only once the page has answered and is still.
    frames_at_s = PREFILL_AT_S
    waits_for_still_page = False

    def warm(
        self,
        body: dict,
        *,
        retry_until: float | None = None,
        origin: str = "post_action",
    ) -> None:
        """Sends a request early, in place of the one before it, whose screen has changed since."""
        key = request_key(body)
        if key in self.inflight or key in self.replies or key in self.warmed:
            return
        else:
            # The server would count the request that this one replaces as load.
            is_replacing = any(reply.is_sent for reply in self.replies.values())
            self.close()
        reply = self.replies[key] = DraftReply()
        reply.origin = origin

        def report(state: str, reason: str | None = None) -> None:
            asyncio.create_task(
                self.emit(
                    {
                        "type": "draft_timing",
                        "state": state,
                        "origin": origin,
                        "request_key": key.hex(),
                        "reason": reason,
                    }
                )
            )

        reply.report = report
        if self.drafts or origin == "listen_prefill":
            report("scheduled")
        reply.writing = self.inflight[key] = asyncio.create_task(
            self.send(
                key, body, reply, is_replacing, retry_until=retry_until, origin=origin
            )
        )

    async def busy(self) -> bool:
        """Whether an SGLang server has other requests; a server that does not report its load counts as idle."""
        return await self.load_busy(LOADS_TIMEOUT_S) is True

    async def load_busy(self, timeout_s: float) -> bool | None:
        """Return the reported load, or None when idle cannot be confirmed."""
        reply = await self.client.get(
            f"{self.base_url}/loads",
            headers=executor_headers(self.key_variable),
            timeout=timeout_s,
        )
        try:
            loads = reply.json()["loads"] if reply.is_success else []
            if any(load.get(count) for load in loads for count in LOAD_COUNTS):
                return True
            required = ("num_running_reqs", "num_waiting_reqs", "num_total_tokens")
            if (
                reply.status_code == 200
                and isinstance(loads, list)
                and loads
                and all(
                    isinstance(load, dict)
                    and all(count in load and load[count] == 0 for count in required)
                    and all(load[count] == 0 for count in LOAD_COUNTS if count in load)
                    for load in loads
                )
            ):
                return False
            return None
        except (ValueError, KeyError, TypeError, AttributeError):
            return None

    async def send(
        self,
        key: bytes,
        body: dict,
        draft: DraftReply,
        is_replacing: bool,
        *,
        retry_until: float | None = None,
        origin: str = "post_action",
    ) -> None:
        try:
            # Note (Jiaxin Deng): on a shared server a prefill delays the steps of every session more than it saves.
            if not is_replacing and await self.busy():
                if (
                    retry_until is None
                    or retry_until - time.monotonic()
                    < ADMISSION_RECHECK_DELAY_S + ADMISSION_RECHECK_TIMEOUT_S
                ):
                    return
                else:
                    pass
                await asyncio.sleep(ADMISSION_RECHECK_DELAY_S)
                remaining_s = retry_until - time.monotonic()
                if remaining_s <= 0:
                    return
                else:
                    pass
                try:
                    async with asyncio.timeout(
                        min(remaining_s, ADMISSION_RECHECK_TIMEOUT_S)
                    ):
                        load_busy = await self.load_busy(
                            min(remaining_s, ADMISSION_RECHECK_TIMEOUT_S)
                        )
                except (TimeoutError, httpx.HTTPError):
                    return
                if load_busy is not False or time.monotonic() >= retry_until:
                    return
                else:
                    pass
            else:
                pass
            # Streamed, so closing the connection aborts a cancelled prefill on the server.
            async with (
                screen_upload(self.emit),
                (
                    model_call(
                        ("draft" if origin == "post_action" else origin)
                        if self.drafts
                        else "listen_prefill"
                    )
                    if self.drafts or origin == "listen_prefill"
                    else nullcontext()
                ) as call_id,
            ):
                draft.is_sent = True
                self.sent += 1
                if self.drafts or origin == "listen_prefill":
                    draft.report("sent")
                async with self.client.stream(
                    "POST",
                    f"{self.base_url}/chat/completions",
                    json=(
                        with_call_id(
                            body if self.drafts else {**body, "max_tokens": 1},
                            call_id,
                            self.base_url,
                        )
                        if call_id is not None
                        else {**body, "max_tokens": 1}
                    ),
                    headers=executor_headers(self.key_variable),
                ) as reply:
                    reply.raise_for_status()
                    async for raw in sse_lines(reply):
                        draft.add(raw)
                        timing = MODEL_TIMING.get()
                        if timing is not None and carries_text(raw):
                            timing.text_received()
                        payload = sse_payload(raw)
                        if call_id is not None and payload.startswith("{"):
                            timing = MODEL_TIMING.get()
                            usage = json.loads(payload).get("usage")
                            if timing is not None and usage:
                                timing.usage = usage
            self.warmed.append(key)
            if self.drafts and origin == "post_action":
                draft.report("completed")
        except httpx.HTTPError as error:
            draft.error = error
            if isinstance(error, httpx.HTTPStatusError):
                self.refused = error.response.is_client_error
        finally:
            draft.end()
            if origin == "listen_prefill":
                draft.finish(
                    "cancelled"
                    if asyncio.current_task().cancelling()
                    else (
                        "discarded" if draft.error or not draft.is_sent else "completed"
                    )
                )
            # Note (Jiaxin Deng): the server also sends [DONE] after an error or an abort.
            if self.replies.get(key) is draft and not (
                self.drafts and finished(draft.lines)
            ):
                self.replies.pop(key)
                if self.drafts:
                    draft.finish(
                        "cancelled"
                        if asyncio.current_task().cancelling()
                        else "discarded"
                    )
            else:
                pass
            if self.inflight.get(key) is asyncio.current_task():
                self.inflight.pop(key)
            else:
                pass

    async def claim(self, body: dict, *, wait_for_text: bool = True) -> bool:
        """Called before a step sends body: waits for the first text of its own draft and cancels the rest, which nobody will read."""
        key = request_key(body)
        pending = self.replies.get(key)
        if (
            not wait_for_text
            and pending is not None
            and pending.origin == "post_action"
            and not pending.is_sent
        ):
            pending.finish("cancelled", "admission_not_exercised")
            self.close()
            return False
        own = self.inflight.pop(key, None)
        draft = self.replies.get(key)
        was_warmed = key in self.warmed
        if draft is not None and (self.drafts or own is not None):
            self.replies.pop(key)
        self.close()
        if draft is not None and self.drafts:
            self.replies[key] = draft
        if own is None or draft is None:
            return was_warmed or (draft is not None and self.drafts)
        else:
            self.inflight[key] = own
            self.replies[key] = draft
        if wait_for_text:
            await draft.has_text.wait()
        return key in self.warmed or key in self.replies

    def take(self, body: dict) -> DraftReply | None:
        """The reply to exactly this request, which may still be coming, or None; the others are dropped."""
        replies, self.replies = self.replies, {}
        reply = replies.get(request_key(body))
        if self.drafts:
            for key, other in replies.items():
                if other is not reply:
                    other.finish(
                        "cancelled" if not other.is_ended else "discarded",
                        "request_mismatch",
                    )
                    if task := self.inflight.pop(key, None):
                        task.cancel()
            if reply is not None and reply.is_sent:
                reply.finish("adopted")
        if reply is None:
            self.close()
        else:
            pass
        return reply

    def close(self) -> None:
        for draft in self.replies.values():
            if self.drafts or draft.origin == "listen_prefill":
                draft.finish("discarded" if draft.is_ended else "cancelled")
        for frame_key, task in self.inflight.items():
            task.cancel()
            # Note (Yanyadua): cancellation before the first turn skips the finally block in send.
            draft = self.replies.pop(frame_key, None)
            if draft is not None:
                draft.end()
            else:
                pass
        self.inflight.clear()
        self.replies.clear()
        if self.drafts:
            self.warmed.clear()


class HostedDraft(FramePrefill):
    """At most one early request for each wait, as a hosted endpoint may charge for one that no step uses."""

    frames_at_s = HOSTED_FRAMES_AT_S
    waits_for_still_page = True

    async def busy(self) -> bool:
        """A hosted endpoint does not report its load, and asking takes a round trip."""
        return False
