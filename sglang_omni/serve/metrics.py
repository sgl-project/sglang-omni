# SPDX-License-Identifier: Apache-2.0
"""Public HTTP request metrics for image generation and editing."""

import asyncio
import time
from typing import Literal, get_args

from prometheus_client import Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

IMAGE_DURATION_BUCKETS_SECONDS = (
    0.01,
    0.05,
    0.1,
    0.5,
    1,
    2,
    5,
    10,
    20,
    30,
    60,
    120,
    300,
    600,
    1200,
)
IMAGE_PATHS = ("/v1/images/generations", "/v1/images/edits")
ImageRequestOutcome = Literal["success", "client_error", "server_error", "cancelled"]


class ImageGenerationMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app
        self.requests: Counter = Counter(
            "sglang_omni:image_requests_total",
            "Image generation and editing HTTP requests by path and final outcome.",
            ("path", "outcome"),
            registry=None,
        )
        self.duration: Histogram = Histogram(
            "sglang_omni:image_e2e_duration_seconds",
            "Seconds from HTTP request entry to the final successful image response body.",
            ("path",),
            buckets=IMAGE_DURATION_BUCKETS_SECONDS,
            registry=None,
        )
        # note (Wes): Rates and error ratios need every series at zero before its first request.
        for path in IMAGE_PATHS:
            self.duration.labels(path=path)
            for outcome in get_args(ImageRequestOutcome):
                self.requests.labels(path=path, outcome=outcome)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in IMAGE_PATHS
        ):
            await self.app(scope, receive, send)
            return
        else:
            pass

        path: str = scope["path"]
        started_seconds = time.monotonic()
        status_code = 500
        is_finished = False

        def finish(outcome: ImageRequestOutcome) -> None:
            nonlocal is_finished
            if is_finished:
                return
            else:
                is_finished = True
            if outcome == "success":
                self.duration.labels(path=path).observe(
                    time.monotonic() - started_seconds
                )
            else:
                pass
            self.requests.labels(path=path, outcome=outcome).inc()

        async def receive_request() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect":
                finish("cancelled")
            else:
                pass
            return message

        async def send_response(message: Message) -> None:
            nonlocal status_code
            try:
                await send(message)
            except OSError:
                finish("cancelled")
                raise
            if message["type"] == "http.response.start":
                status_code = message["status"]
            elif message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                if 200 <= status_code < 300:
                    finish("success")
                elif 400 <= status_code < 500:
                    finish("client_error")
                else:
                    finish("server_error")
            else:
                pass

        try:
            await self.app(scope, receive_request, send_response)
        except asyncio.CancelledError:
            finish("cancelled")
            raise
        finally:
            finish("server_error")
