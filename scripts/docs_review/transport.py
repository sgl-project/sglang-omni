# SPDX-License-Identifier: Apache-2.0
"""Model transport and response validation for documentation reviews."""

from __future__ import annotations

import http.client
import os
import re
import time
import urllib.error
import urllib.request
from typing import Literal, Protocol

from pydantic import BaseModel, Field, JsonValue, ValidationError

from scripts.docs_review.models import ModelSettings, ReasoningEffort

TOOL_REQUEST_ATTEMPTS = 5
TOOL_REQUEST_RETRY_DELAY_SECONDS = 15


class ReviewerError(Exception):
    """The model call or its response could not be used."""


class ToolCallFunction(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None


class ToolFunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, JsonValue]


class ToolDefinition(BaseModel):
    type: Literal["function"] = "function"
    function: ToolFunctionDefinition


class ForcedToolName(BaseModel):
    name: str


class ForcedToolChoice(BaseModel):
    type: Literal["function"] = "function"
    function: ForcedToolName


class ChatRequest(BaseModel):
    """JSON body sent to an OpenAI-compatible chat endpoint."""

    model_name: str = Field(serialization_alias="model")
    messages: list[ChatMessage]
    max_tokens: int = Field(gt=0)
    reasoning_effort: ReasoningEffort | None = None
    tools: list[ToolDefinition] | None = None
    tool_choice: ForcedToolChoice | None = None

    def to_json(self) -> str:
        return self.model_dump_json(by_alias=True, exclude_none=True)


class ToolChatTurn(BaseModel):
    """One assistant reply in a tool-using review."""

    content: str
    tool_calls: list[ToolCall]
    billed_request_count: int = 1


class ChatSender(Protocol):
    def send(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        forced_tool_name: str | None,
    ) -> ToolChatTurn:
        """Send one chat request with tools and return the assistant reply."""


class HttpChatSender:
    """Read-only chat calls with tools. No shell, web search, or GitHub writes; transient network failures are retried."""

    def __init__(self, settings: ModelSettings) -> None:
        self.settings = settings

    def send(
        self,
        messages: list[ChatMessage],
        tools: list[ToolDefinition],
        forced_tool_name: str | None,
    ) -> ToolChatTurn:
        # note (estellaliu233): tool mode sends max_tokens with reasoning_effort, the request the eval measured.
        request = ChatRequest(
            model_name=self.settings.model_name,
            messages=messages,
            max_tokens=self.settings.max_output_tokens,
            reasoning_effort=self.settings.reasoning_effort,
            tools=tools,
            tool_choice=(
                ForcedToolChoice(function=ForcedToolName(name=forced_tool_name))
                if forced_tool_name is not None
                else None
            ),
        )
        billed_request_count = 0
        for attempt in range(1, TOOL_REQUEST_ATTEMPTS + 1):
            try:
                payload_bytes = post_chat(self.settings, request)
            except urllib.error.HTTPError as error:
                if error.code < 500 and error.code != 429:
                    raise ReviewerError(
                        f"model request failed: HTTP {error.code}"
                    ) from error
                else:
                    failure: Exception = error
            except (OSError, http.client.HTTPException) as error:
                failure = error
            else:
                billed_request_count += 1
                try:
                    turn = parse_tool_turn(payload_bytes)
                except ReviewerError as error:
                    failure = error
                else:
                    return turn.model_copy(
                        update={"billed_request_count": billed_request_count}
                    )
            if attempt == TOOL_REQUEST_ATTEMPTS:
                raise ReviewerError(
                    f"model request failed after {TOOL_REQUEST_ATTEMPTS} "
                    f"transport attempts: {describe_failure(failure)}"
                ) from failure
            else:
                time.sleep(TOOL_REQUEST_RETRY_DELAY_SECONDS * attempt)
        raise AssertionError("retry loop always returns or raises")


def describe_failure(failure: Exception) -> str:
    """The failure's type and short message, with any URL removed so no endpoint is recorded."""
    if isinstance(failure, urllib.error.HTTPError):
        return f"HTTP {failure.code}"
    else:
        message = re.sub(r"https?://\S+", "<url>", str(failure))[:200]
        return (
            f"{type(failure).__name__}: {message}"
            if message
            else type(failure).__name__
        )


def post_chat(settings: ModelSettings, request: ChatRequest) -> bytes:
    http_request = urllib.request.Request(
        settings.endpoint_url,
        data=request.to_json().encode(),
        headers={
            "Authorization": authorization_header(settings),
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(
        http_request, timeout=settings.request_timeout_seconds
    ) as response:
        return response.read()


def authorization_header(settings: ModelSettings) -> str:
    variable_name = settings.api_key_environment_variable
    try:
        secret = os.environ[variable_name]
    except KeyError as error:
        raise ReviewerError(
            f"Missing API key environment variable {variable_name}"
        ) from error
    else:
        return f"Bearer {secret}"


def parse_tool_turn(payload_bytes: bytes) -> ToolChatTurn:
    try:
        response = ToolChatResponse.model_validate_json(payload_bytes)
    except ValidationError as error:
        raise ReviewerError("model response did not match the chat schema") from error
    else:
        choice = response.choices[0]
    return ToolChatTurn(
        content=choice.message.content or "",
        tool_calls=choice.message.tool_calls or [],
    )


class ToolChatResponseMessage(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class ToolChatResponseChoice(BaseModel):
    message: ToolChatResponseMessage
    finish_reason: str | None = None


class ToolChatResponse(BaseModel):
    choices: list[ToolChatResponseChoice] = Field(min_length=1)
