"""Responses SSE. Accept only a complete, ordered JSON string for a preview."""

import json
import re
import time

import httpx

from .delegation_result import invalid_answer, needs_search
from .no_links import strip_links
from .backend_result import spoken_summary

_PREFIX = re.compile(
    r'^\s*\{\s*"status"\s*:\s*"completed"\s*,\s*"foreground_summary"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"result"\s*:\s*"'
)


async def read_response(client, payload, ctx, attempt, timeout):
    start = time.perf_counter()

    def stamp(key):
        attempt[key] = round((time.perf_counter() - start) * 1000, 2)

    async with client.stream(
        "POST", "responses", json=payload, timeout=timeout
    ) as response:
        stamp("headers_ms")
        attempt["http_status"] = response.status_code
        if response.is_error or "text/event-stream" not in response.headers.get(
            "content-type", ""
        ):
            await response.aread()
            if response.is_error:
                try:
                    error = response.json().get("error") or {}
                    attempt["provider_error"] = {
                        k: error.get(k) for k in ("code", "type")
                    }
                except (ValueError, AttributeError):
                    pass
            response.raise_for_status()
            return response.json()
        goal = payload["input"][0]["content"]
        received = ""
        searched = False
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if not raw or raw == "[DONE]":
                continue
            data = json.loads(raw)
            kind = data.get("type")
            item = data.get("item") or {}
            if (
                "web_search_call" in (kind or "")
                or item.get("type") == "web_search_call"
            ):
                if "first_search_ms" not in attempt:
                    stamp("first_search_ms")
                if kind == "response.web_search_call.completed" or (
                    kind == "response.output_item.done"
                    and item.get("status") == "completed"
                ):
                    stamp("last_search_ms")
                    searched = True
            if kind == "response.output_text.delta":
                if "first_text_ms" not in attempt:
                    stamp("first_text_ms")
                if len(received) > 2048 or "summary_ms" in attempt:
                    continue
                received += data["delta"]
                match = _PREFIX.match(received)
                if not match:
                    continue
                stamp("summary_ms")
                summary = json.loads(match[1]).strip()
                provisional = dict(
                    status="completed", result=summary, foreground_summary=summary
                )
                # No speculative speech for time-sensitive facts, incomplete
                # search, malformed envelopes, or provider repair attempts.
                if (
                    not hasattr(ctx, "report")
                    or attempt["stage"] != "answer"
                    or not 1 <= len(summary) <= 240
                    or strip_links(summary) != summary
                    or spoken_summary(summary, "completed") != summary
                    or "<" in summary
                    or needs_search(goal)
                    or ("first_search_ms" in attempt and not searched)
                    or invalid_answer(goal, provisional, {"event_count": int(searched)})
                ):
                    continue
                await ctx.checkpoint()
                ack = await ctx.report(
                    status="running",
                    summary_ready=True,
                    message="口播摘要已就绪，正在生成全文。",
                    foreground_summary=summary,
                    backend_model_used=payload["model"],
                )
                if ack["applied"]:
                    stamp("published_ms")
                    attempt["published_summary"] = summary
            if kind in {"response.completed", "response.incomplete", "response.failed"}:
                return data["response"]
            if kind == "error":
                raise ValueError("Responses stream failed")
        raise httpx.ReadError("Responses ended without a terminal event")
