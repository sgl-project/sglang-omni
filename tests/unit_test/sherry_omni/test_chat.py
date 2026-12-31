# SPDX-License-Identifier: Apache-2.0
import base64
import json
import struct
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang_omni.client.client import Client
from sglang_omni.models.sherry_omni.decision import render_turn
from sglang_omni.proto.messages import CompleteMessage
from sglang_omni.serve.openai_api import register_chat_completions

CALL = {
    "id": "call_one",
    "type": "function",
    "function": {"name": "weather", "arguments": '{"city":"Madrid"}'},
}
TOOLS = [
    {
        "type": "function",
        "function": {"name": "weather", "parameters": {"type": "object"}},
    }
]


class FixtureCoordinator:
    speech_waveform: bytes = b""
    text_finish_reason: str = "stop"
    audio_first: bool = False

    async def submit(self, request_id, request):
        self.request = request
        render_turn(
            Mock(),
            request.inputs,
            request.params.get("tools", []),
            tool_choice=request.params.get("tool_choice", "auto"),
        )
        if self.speech_waveform:
            return {
                "decode": {"text": "Hola", "finish_reason": self.text_finish_reason},
                "code2wav": {
                    "modality": "audio",
                    "sample_rate": 24000,
                    "audio_waveform": self.speech_waveform,
                },
            }
        return {
            "decode": {
                "text": "",
                "tool_calls": [CALL],
                "reasoning_content": "private",
                "finish_reason": "tool_calls",
            },
            "code2wav": {
                "modality": "audio",
                "sample_rate": 24000,
                "audio_waveform": b"",
                "audio_waveform_shape": [0],
            },
        }

    async def stream(self, request_id, request):
        results = list((await self.submit(request_id, request)).items())
        for stage, result in reversed(results) if self.audio_first else results:
            yield CompleteMessage(request_id, stage, True, result)


class ChatTest(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        self.coordinator = FixtureCoordinator()
        app.state.client = Client(self.coordinator)
        app.state.model_name = "SherryOmni 1.0"
        register_chat_completions(app)
        self.http = TestClient(app)
        self.body = {
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": TOOLS,
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "modalities": ["text", "audio"],
        }

    def test_completed_call(self):
        response = self.http.post("/v1/chat/completions", json=self.body)
        self.assertEqual(response.status_code, 200, response.text)
        choice = response.json()["choices"][0]
        self.assertEqual(choice["message"]["tool_calls"], [CALL])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertNotIn("audio", choice["message"])
        self.assertEqual(self.coordinator.request.params["tools"], TOOLS)
        self.assertEqual(self.coordinator.request.params["reasoning_effort"], "low")
        self.body["messages"].extend(
            [
                {"role": "assistant", "content": None, "tool_calls": [CALL]},
                {"role": "tool", "content": "17", "tool_call_id": "call_one"},
            ]
        )
        self.http.post("/v1/chat/completions", json=dict(self.body, tool_choice="none"))
        self.assertEqual(self.coordinator.request.inputs, self.body["messages"])
        self.assertEqual(self.coordinator.request.params["tool_choice"], "none")

    def test_openai_pcm16_format_has_no_wav_header(self):
        self.coordinator.speech_waveform = struct.pack("<ff", 0.5, -0.5)
        body = dict(self.body, audio={"voice": "dave", "format": "pcm16"})
        response = self.http.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        audio = response.json()["choices"][0]["message"]["audio"]["data"]
        expected = struct.pack("<hh", 16383, -16383)
        self.assertEqual(base64.b64decode(audio), expected)

        response = self.http.post("/v1/chat/completions", json=dict(body, stream=True))
        self.assertEqual(response.status_code, 200, response.text)
        deltas = [
            json.loads(line[6:])["choices"][0]["delta"]
            for line in response.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertEqual(
            b"".join(
                base64.b64decode(delta["audio"]["data"])
                for delta in deltas
                if "audio" in delta
            ),
            expected,
        )

    def test_stream_keeps_tool_finish_after_audio_terminal(self):
        response = self.http.post(
            "/v1/chat/completions", json=dict(self.body, stream=True)
        )
        lines = [
            line[6:] for line in response.text.splitlines() if line.startswith("data: ")
        ]
        self.assertEqual(lines.pop(), "[DONE]")
        choices = [json.loads(line)["choices"][0] for line in lines]
        self.assertEqual(choices[0]["delta"]["tool_calls"], [dict(CALL, index=0)])
        self.assertEqual(choices[0]["delta"]["reasoning_content"], "private")
        self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
        self.assertFalse(
            any(c["delta"].get("audio") or c["delta"].get("content") for c in choices)
        )

    def test_stream_keeps_text_length_with_audio_in_either_order(self) -> None:
        self.coordinator.speech_waveform = struct.pack("<ff", 0.5, -0.5)
        self.coordinator.text_finish_reason = "length"
        for audio_first in (False, True):
            with self.subTest(audio_first=audio_first):
                self.coordinator.audio_first = audio_first
                response = self.http.post(
                    "/v1/chat/completions", json=dict(self.body, stream=True)
                )
                self.assertEqual(response.status_code, 200, response.text)
                events = [
                    json.loads(line[6:])
                    for line in response.text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                self.assertEqual(events[-1]["choices"][0]["finish_reason"], "length")
                self.assertTrue(
                    any(event["choices"][0]["delta"].get("audio") for event in events)
                )

    def test_unsupported_tool_choice_is_a_caller_error(self) -> None:
        choices = ("required", {"type": "function", "function": {"name": "weather"}})
        for tool_choice in choices:
            with self.subTest(tool_choice=tool_choice):
                body = dict(self.body, tool_choice=tool_choice)
                response = self.http.post("/v1/chat/completions", json=body)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn("auto or none", response.json()["detail"])

                response = self.http.post(
                    "/v1/chat/completions", json=dict(body, stream=True)
                )
                self.assertEqual(response.status_code, 200, response.text)
                first_event = json.loads(response.text.splitlines()[0][6:])
                self.assertEqual(first_event["error"]["type"], "invalid_request_error")
                self.assertEqual(first_event["error"]["code"], 400)
                self.assertIn("data: [DONE]", response.text)
