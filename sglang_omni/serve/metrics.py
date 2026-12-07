# SPDX-License-Identifier: Apache-2.0
"""Public HTTP request metrics for image generation and editing."""

import asyncio
import os
import re
import time
from bisect import bisect_left
from collections.abc import Iterable
from pathlib import Path
from typing import Literal, Protocol, get_args
from uuid import uuid4

from fastapi import FastAPI
from prometheus_client import CollectorRegistry, make_asgi_app
from prometheus_client.core import Metric
from prometheus_client.multiprocess import MultiProcessCollector
from prometheus_client.utils import floatToGoString
from prometheus_client.values import MultiProcessValue
from starlette.routing import Mount
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sglang_omni.utils.port_claim import process_is_alive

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
    float("inf"),
)
IMAGE_PATHS = ("/v1/images/generations", "/v1/images/edits")
IMAGE_REQUESTS = "sglang_omni:image_requests"
IMAGE_DURATION = "sglang_omni:image_e2e_duration_seconds"
ImageRequestOutcome = Literal["success", "client_error", "server_error", "cancelled"]


class MetricValue(Protocol):
    def inc(self, amount: float) -> None: ...


class ImageGenerationMetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app: ASGIApp = app
        # note (Wes): Give each frontend its own Prometheus files without changing the embedding application's storage backend.
        launch_id = uuid4().hex
        make_value = MultiProcessValue(lambda: f"{os.getpid()}-{launch_id}")
        self.requests: dict[tuple[str, ImageRequestOutcome], MetricValue] = {
            (path, outcome): make_value(
                "counter",
                IMAGE_REQUESTS,
                IMAGE_REQUESTS + "_total",
                ("path", "outcome"),
                (path, outcome),
                "Image generation and editing HTTP requests by path and final outcome.",
            )
            for path in IMAGE_PATHS
            for outcome in get_args(ImageRequestOutcome)
        }
        duration_help = "Seconds from HTTP request entry to the final successful image response body."
        self.duration_sums: dict[str, MetricValue] = {
            path: make_value(
                "histogram",
                IMAGE_DURATION,
                IMAGE_DURATION + "_sum",
                ("path",),
                (path,),
                duration_help,
            )
            for path in IMAGE_PATHS
        }
        self.duration_buckets: dict[str, list[MetricValue]] = {
            path: [
                make_value(
                    "histogram",
                    IMAGE_DURATION,
                    IMAGE_DURATION + "_bucket",
                    ("path", "le"),
                    (path, floatToGoString(bound_seconds)),
                    duration_help,
                )
                for bound_seconds in IMAGE_DURATION_BUCKETS_SECONDS
            ]
            for path in IMAGE_PATHS
        }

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
                duration_seconds = time.monotonic() - started_seconds
                self.duration_sums[path].inc(duration_seconds)
                bucket_index = bisect_left(
                    IMAGE_DURATION_BUCKETS_SECONDS, duration_seconds
                )
                self.duration_buckets[path][bucket_index].inc(1)
            else:
                pass
            self.requests[path, outcome].inc(1)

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


class ServingMetricsCollector:
    def __init__(self, directory: Path) -> None:
        self.directory: Path = directory

    def collect(self) -> Iterable[Metric]:
        files = []
        for path in self.directory.glob("*.db"):
            gauge_writer = re.fullmatch(r"gauge_[^_]+_([0-9]+)", path.stem)
            if gauge_writer is not None:
                # note (Wes): Unlinking a stopped worker's gauge can break a sibling service's in-flight scrape.
                try:
                    if not process_is_alive(int(gauge_writer[1])):
                        continue
                    else:
                        pass
                except OverflowError:
                    pass
            else:
                pass
            files.append(str(path))
        return MultiProcessCollector.merge(files, accumulate=True)


def mount_metrics_route(app: FastAPI) -> None:
    registry = CollectorRegistry()
    registry.register(
        ServingMetricsCollector(Path(os.environ["PROMETHEUS_MULTIPROC_DIR"]))
    )
    route = Mount("/metrics", app=make_asgi_app(registry=registry))
    # note (Wes): Starlette normally redirects /metrics to the mount's trailing slash.
    route.path_regex = re.compile(r"^/metrics(?:/|$)(?P<path>.*)$")
    app.routes.append(route)
