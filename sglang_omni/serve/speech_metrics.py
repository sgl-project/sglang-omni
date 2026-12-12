# SPDX-License-Identifier: Apache-2.0
"""Measure generated audio as it leaves the HTTP server."""

import json
import logging
import time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sglang_omni.serve.audio_metrics import AudioMetrics, AudioResponseState

logger = logging.getLogger(__name__)


class SpeechMetricsMiddleware:
    """Record timing and continuity for generated speech responses."""

    def __init__(self, app: ASGIApp, metrics: AudioMetrics) -> None:
        self.app: ASGIApp = app
        self.metrics: AudioMetrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["path"] != "/v1/audio/speech"
            or scope["method"] != "POST"
        ):
            await self.app(scope, receive, send)
            return
        else:
            pass

        state = scope.setdefault("state", {})
        started_at_nanoseconds = time.perf_counter_ns()
        response_state = AudioResponseState(started_at_ns=started_at_nanoseconds)
        response_request_id = "unknown"
        first_chunk_at_nanoseconds: int | None = None
        bytes_per_second = 0
        payload_count = 0
        is_audio_response = False
        is_sse_response = False
        is_wav_stream = False
        is_response_completed = False
        metrics_failed = False
        sse_completed = False
        finished_at_nanoseconds: int | None = None

        def measure_payload(
            payload_size: int, is_wav: bool, sent_at_nanoseconds: int
        ) -> None:
            nonlocal payload_count, first_chunk_at_nanoseconds
            if payload_size == 0:
                return
            else:
                pass
            payload_count += 1
            # note (Xin Gao): a streamed WAV opens with its header as a payload of its own, which carries no audio.
            if is_wav and payload_count == 1:
                pass
            else:
                if first_chunk_at_nanoseconds is None:
                    first_chunk_at_nanoseconds = sent_at_nanoseconds
                else:
                    pass
                self.metrics.chunk(
                    response_state, sent_at_nanoseconds, payload_size / bytes_per_second
                )

        async def send_audio(message: Message) -> None:
            nonlocal bytes_per_second, is_audio_response, is_sse_response
            nonlocal is_wav_stream, sse_completed, finished_at_nanoseconds
            nonlocal response_request_id, metrics_failed, is_response_completed
            await send(message)
            sent_at_nanoseconds = time.perf_counter_ns()
            if message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                is_response_completed = True
            else:
                pass
            if metrics_failed:
                return
            else:
                pass
            try:
                if message["type"] == "http.response.start":
                    headers = dict(message.get("headers", []))
                    response_request_id = headers.get(
                        b"x-request-id", b"unknown"
                    ).decode()
                    content_type = headers.get(b"content-type", b"")
                    is_streaming = state.get("audio_streaming", False)
                    is_sse_response = (
                        message["status"] < 400
                        and is_streaming
                        and content_type.startswith(b"text/event-stream")
                    )
                    is_audio_response = message["status"] < 400 and (
                        content_type.startswith(b"audio/") or is_sse_response
                    )
                    is_wav_stream = content_type.startswith(b"audio/wav")
                    if is_audio_response and is_streaming:
                        sample_rate = int(headers[b"x-sample-rate"])
                        channels = int(headers[b"x-channels"])
                        bit_depth = int(headers[b"x-bit-depth"])
                        bytes_per_second = sample_rate * channels * bit_depth // 8
                        if bytes_per_second <= 0:
                            raise ValueError("Invalid audio byte rate")
                        else:
                            pass
                    else:
                        pass
                elif message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    if body and is_sse_response:
                        for line in body.split(b"\n"):
                            if line.startswith(b"data: "):
                                event = json.loads(line[6:])
                                if event["type"] == "speech.audio.delta":
                                    encoded_audio = event["audio"]
                                    if not isinstance(encoded_audio, str):
                                        raise ValueError(
                                            "Audio delta must be a base64 string"
                                        )
                                    else:
                                        pass
                                    # note (Xin Gao): speech_streaming emits padded base64 through b64encode.
                                    measure_payload(
                                        len(encoded_audio) // 4 * 3
                                        - encoded_audio[-2:].count("="),
                                        event["response_format"] == "wav",
                                        sent_at_nanoseconds,
                                    )
                                elif event["type"] == "speech.audio.done":
                                    sse_completed = True
                                else:
                                    pass
                            else:
                                pass
                    elif body and bytes_per_second:
                        measure_payload(len(body), is_wav_stream, sent_at_nanoseconds)
                    else:
                        pass
                else:
                    pass
                if (
                    message["type"] == "http.response.body"
                    and is_audio_response
                    and not message.get("more_body", False)
                    and (not is_sse_response or sse_completed)
                ):
                    finished_at_nanoseconds = sent_at_nanoseconds
                else:
                    pass
            except (
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
                ZeroDivisionError,
            ) as error:
                metrics_failed = True
                logger.warning(
                    f"Skipping speech metrics after parsing failure: {error}"
                )

        try:
            await self.app(scope, receive, send_audio)
        finally:
            if state.get("audio_streaming", False):
                first_chunk_milliseconds = (
                    f"{(first_chunk_at_nanoseconds - started_at_nanoseconds) / 1e6:.2f}"
                    if first_chunk_at_nanoseconds is not None
                    else "NA"
                )
                status = (
                    "completed"
                    if is_response_completed
                    and (metrics_failed or finished_at_nanoseconds is not None)
                    else "aborted"
                )
                logger.info(
                    f"Speech request_id={response_request_id} stream=true status={status} first_chunk_ms={first_chunk_milliseconds}"
                )
            else:
                pass
            if finished_at_nanoseconds is not None and not metrics_failed:
                self.metrics.finish(
                    response_state,
                    finished_at_nanoseconds,
                    audio_duration_s=state.get("audio_duration_s"),
                    is_streaming=state.get("audio_streaming", False),
                )
            else:
                pass
