"""Reads the reply to a step's request, and can ask a second time while the model is silent."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass

import httpx
from gateway.config import settings
from gateway.executor.requests import (
    MODEL_TIMING,
    executor_headers,
    sse_lines,
    sse_payload,
    with_call_id,
)
from pydantic import JsonValue

ASK_AGAIN_SECONDS = settings.ask_again_seconds


@dataclass(frozen=True, kw_only=True)
class ReplyPart:
    """One line of the reply to the first (0) or second (1) request, or its end when line is None."""

    request_index: int
    line: str | None = None
    error: Exception | None = None


async def request_lines(
    client: httpx.AsyncClient,
    base_url: str,
    body: dict[str, JsonValue],
    key_variable: str,
) -> AsyncIterator[str]:
    """Sends one request and yields the lines of its reply."""
    async with client.stream(
        "POST",
        f"{base_url}/chat/completions",
        json=body,
        headers=executor_headers(key_variable),
    ) as reply:
        reply.raise_for_status()
        async for line in sse_lines(reply):
            yield line


async def step_lines(
    client: httpx.AsyncClient,
    base_url: str,
    body: dict[str, JsonValue],
    call_id: str,
    key_variable: str,
) -> AsyncIterator[str]:
    """The lines of a step's reply. After ASK_AGAIN_SECONDS without data the same request is sent once more, and the reply that begins first is read."""
    first_body = with_call_id(body, call_id, base_url)
    if ASK_AGAIN_SECONDS is None:
        async with aclosing(
            request_lines(client, base_url, first_body, key_variable)
        ) as lines:
            async for line in lines:
                yield line
        return
    else:
        parts: asyncio.Queue[ReplyPart] = asyncio.Queue()
        timing = MODEL_TIMING.get()
        assert timing is not None

    async def _read(request_index: int, request_body: dict[str, JsonValue]) -> None:
        try:
            async for line in request_lines(
                client, base_url, request_body, key_variable
            ):
                parts.put_nowait(ReplyPart(request_index=request_index, line=line))
        except Exception as error:
            parts.put_nowait(ReplyPart(request_index=request_index, error=error))
            raise
        else:
            parts.put_nowait(ReplyPart(request_index=request_index))

    readers = [asyncio.create_task(_read(0, first_body))]
    ask_again_at: float | None = asyncio.get_running_loop().time() + ASK_AGAIN_SECONDS
    failures: dict[int, ReplyPart] = {}
    begun_part: ReplyPart | None = None
    try:
        while begun_part is None and len(failures) < len(readers):
            try:
                async with asyncio.timeout_at(ask_again_at):
                    part = await parts.get()
            except TimeoutError:
                # note (Haoling Pu): SGLang refuses an id that is in use. The first request goes on, as it can still answer before the second.
                second_body = with_call_id(body, f"{call_id}-second", base_url)
                readers.append(asyncio.create_task(_read(1, second_body)))
                timing.second_request = "unused"
                ask_again_at = None
            else:
                payload = sse_payload(part.line or "")
                if part.request_index in failures:
                    # note (Haoling Pu): a server also sends [DONE] after an error.
                    pass
                elif part.line is None or (
                    payload.startswith("{") and json.loads(payload).get("error")
                ):
                    failures[part.request_index] = part
                elif payload:
                    begun_part = part
                else:
                    pass
        if begun_part is None:
            explained_failures = [
                part for part in failures.values() if part.line or part.error
            ]
            if not explained_failures:
                pass
            elif explained_failures[-1].error is None:
                yield explained_failures[-1].line
            else:
                raise explained_failures[-1].error
        else:
            if begun_part.request_index == 1:
                timing.second_request = "used"
            else:
                pass
            for request_index, reader in enumerate(readers):
                if request_index != begun_part.request_index:
                    reader.cancel()
                else:
                    pass
            part = begun_part
            while part.line is not None:
                yield part.line
                part = await parts.get()
                while part.request_index != begun_part.request_index:
                    part = await parts.get()
            if part.error is not None:
                raise part.error
            else:
                pass
    finally:
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
