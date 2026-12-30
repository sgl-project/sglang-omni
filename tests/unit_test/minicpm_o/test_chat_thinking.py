# SPDX-License-Identifier: Apache-2.0
"""A chat request can ask for thinking, limit it, and gets it apart from the answer."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from sglang_omni.client.types import CompletionResult, CompletionStreamChunk
from sglang_omni.models.minicpm_o.request_builders import (
    make_thinker_scheduler_adapters,
)
from sglang_omni.models.minicpm_o.thinker_model_runner import MiniCPMOThinkerModelRunner
from sglang_omni.serve.openai_api import create_app
from sglang_omni.serve.openai_errors import is_bad_request_error

NEWLINE, END = 1, 2


class ThinkingClient:
    pieces = ["The button", " is top left.", "\n", "</think>", "\n\n", "click 5", " 6"]

    def __init__(self) -> None:
        self.request = None

    async def completion(self, request, *, request_id, audio_format):
        self.request = request
        return CompletionResult(request_id=request_id, text="".join(self.pieces))

    async def completion_stream(
        self, request, *, request_id, audio_format
    ) -> AsyncIterator[CompletionStreamChunk]:
        for text in self.pieces:
            yield CompletionStreamChunk(request_id=request_id, text=text)
        yield CompletionStreamChunk(request_id=request_id, finish_reason="stop")


def body(**extra) -> dict:
    return {"messages": [{"role": "user", "content": "go"}], **extra}


THINK = {"chat_template_kwargs": {"enable_thinking": True, "thinking_budget": 9}}


def test_thought_and_answer_come_back_apart() -> None:
    client = ThinkingClient()
    http = TestClient(create_app(client, architectures=["MiniCPMO"]))
    message = http.post("/v1/chat/completions", json=body(**THINK)).json()["choices"][
        0
    ]["message"]
    assert message["reasoning_content"] == "The button is top left.\n"
    assert message["content"] == "click 5 6"
    assert client.request.extra_params == {
        "enable_thinking": True,
        "thinking_budget": 9,
    }

    lines = http.post("/v1/chat/completions", json=body(stream=True, **THINK)).text
    deltas = [
        json.loads(line[6:])["choices"][0]["delta"]
        for line in lines.splitlines()
        if line.startswith("data: {")
    ]
    joined = lambda key: "".join(delta.get(key, "") for delta in deltas)
    assert joined("reasoning_content") == "The button is top left.\n"
    assert joined("content") == "click 5 6"


@pytest.mark.parametrize(
    "architecture, extra",
    [
        ("MiniCPMO", {}),
        ("Other", THINK),
        ("MiniCPMO", {"enable_thinking": False, **THINK}),
    ],
)
def test_reply_is_left_alone_without_thinking(architecture: str, extra: dict) -> None:
    http = TestClient(create_app(ThinkingClient(), architectures=[architecture]))
    message = http.post("/v1/chat/completions", json=body(**extra)).json()["choices"][
        0
    ]["message"]
    assert message["content"] == "".join(ThinkingClient.pieces)
    assert "reasoning_content" not in message


def test_budget_ends_the_thought_with_a_newline_and_the_end_mark() -> None:
    runner = object.__new__(MiniCPMOThinkerModelRunner)
    runner.thought_end_ids = (NEWLINE, END)

    def next_token(output_ids: list[int], **kwargs) -> int:
        payload = SimpleNamespace(request=SimpleNamespace(params=kwargs))
        request = SimpleNamespace(
            data=SimpleNamespace(
                stage_payload=payload, req=SimpleNamespace(output_ids=output_ids)
            )
        )
        logits = torch.tensor([[0.0, 0.0, 0.0, 9.0]])
        runner.process_sampling_logits(
            SimpleNamespace(next_token_logits=logits), [request]
        )
        return int(logits.argmax())

    on = {"enable_thinking": True, "thinking_budget": 3}
    assert next_token([3, 3], **on) == 3
    assert next_token([3, 3, 3], **on) == NEWLINE
    assert next_token([3, 3, 3, NEWLINE], **on) == END
    assert next_token([3, 3, 3, NEWLINE, END], **on) == 3
    assert next_token([3, END, 3, 3, 3], **on) == 3
    assert next_token([3] * 9, enable_thinking=True) == 3
    assert next_token([3] * 9, thinking_budget=3) == 3


def test_a_draft_refuses_a_budget_as_a_caller_error() -> None:
    build, _ = make_thinker_scheduler_adapters(
        tokenizer=None, vocab_size=4, has_draft=True
    )
    params = {"enable_thinking": True, "thinking_budget": 3}
    payload = SimpleNamespace(request=SimpleNamespace(params=params))
    with pytest.raises(ValueError, match="does not support thinking_budget") as error:
        build(payload)
    assert is_bad_request_error(error.value)
