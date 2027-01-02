"""Reads the reply to a step's request, and can ask a second time while the model is silent."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass

import httpx
from gateway.config import settings
from gateway.executor.requests import (
    executor_headers,
    model_call,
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
    kind: str,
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

    async def _read_second() -> None:
        # note (Haoling Pu): SGLang refuses an id that is in use, so the second request gets its own.
        async with model_call(kind) as second_call_id:
            await _read(1, with_call_id(body, second_call_id, base_url))

    readers = [asyncio.create_task(_read(0, first_body))]
    ask_again_at: float | None = asyncio.get_running_loop().time() + ASK_AGAIN_SECONDS
    ended_requests = 0
    is_decided = False
    try:
        while not is_decided:
            try:
                async with asyncio.timeout_at(ask_again_at):
                    part = await parts.get()
            except TimeoutError:
                # note (Haoling Pu): the first request goes on, as it can still answer before the second.
                readers.append(asyncio.create_task(_read_second()))
                ask_again_at = None
            else:
                if part.line is None:
                    ended_requests += 1
                    is_decided = ended_requests == len(readers)
                else:
                    # Comments only keep the connection open.
                    is_decided = bool(sse_payload(part.line))
        chosen_index = part.request_index
        for request_index, reader in enumerate(readers):
            if request_index != chosen_index:
                reader.cancel()
            else:
                pass
        while part.line is not None:
            yield part.line
            part = await parts.get()
            while part.request_index != chosen_index:
                part = await parts.get()
        if part.error is not None:
            raise part.error
        else:
            pass
    finally:
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
