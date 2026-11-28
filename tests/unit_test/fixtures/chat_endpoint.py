# SPDX-License-Identifier: Apache-2.0
"""A loopback OpenAI-compatible chat endpoint that answers with scripted replies."""

import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Literal

import pytest

CHAT_MODEL = "Qwen/Qwen3.8-27B"
# A scripted reply that keeps its request waiting, unanswered, until the endpoint shuts down.
HOLD = "hold"


@dataclass
class ChatEndpoint:
    """A chat endpoint that answers each request with the next scripted message or HTTP status, or keeps it waiting on HOLD."""

    base_url: str
    replies: list[dict[str, object] | int | Literal["hold"]] = field(
        default_factory=list
    )
    requests: list[dict[str, object]] = field(default_factory=list)
    is_holding: threading.Event = field(default_factory=threading.Event)
    "Set once a request is kept waiting."
    is_shutting_down: threading.Event = field(default_factory=threading.Event)


@pytest.fixture
def chat_endpoint() -> Iterator[ChatEndpoint]:
    endpoint = ChatEndpoint(base_url="")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            assert self.path == "/v1/chat/completions"
            body = self.rfile.read(int(self.headers["Content-Length"]))
            endpoint.requests.append(json.loads(body))
            reply = endpoint.replies.pop(0)
            if reply == HOLD:
                endpoint.is_holding.set()
                endpoint.is_shutting_down.wait()
            elif isinstance(reply, int):
                self.send_response(reply)
                self.end_headers()
            else:
                finish_reason = "tool_calls" if reply.get("tool_calls") else "stop"
                payload = json.dumps(
                    {
                        "id": "chatcmpl-test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": CHAT_MODEL,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", **reply},
                                "finish_reason": finish_reason,
                            }
                        ],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    endpoint.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield endpoint
    endpoint.is_shutting_down.set()
    server.shutdown()
    thread.join()
