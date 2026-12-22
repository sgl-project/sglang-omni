"""Exercise Chat Completions routing and streamed actions without a model server."""

import asyncio
import io
import json
import os
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import executor, router, server
from gateway.executor import Executor, Tabs
from gateway.router import route_request
from PIL import Image
from pydantic import JsonValue


def event(delta: dict[str, JsonValue], finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


def frame(shade: int, mark: int | None = None) -> bytes:
    """A flat screenshot, with a white box at a position given by mark; each differs from the others."""
    image = Image.new("L", (320, 200), shade)
    if mark is not None:
        image.paste(255, (mark * 20, 0, mark * 20 + 16, 16))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def page_showing(label: str) -> AsyncMock:
    """A page whose every point shows one control with this label."""

    async def evaluate(script: str, argument: JsonValue = None) -> JsonValue:
        if script == executor.DESCRIBE_JS:
            return {"text": label, "kind": True, "control": True}
        elif script == executor.FOCUSED_FIELD_JS:
            return False
        else:
            return [label, False, False]

    page = AsyncMock()
    page.evaluate.side_effect = evaluate
    return page


class ToolCallTest(unittest.IsolatedAsyncioTestCase):
    async def test_wait_still_reuses_decoded_frames(self) -> None:
        """Compare every capture, decoding each distinct consecutive frame once."""
        for levels, expected_decodes in (((0, 2, 4, 5), 4), ((42, 42), 1)):
            with self.subTest(levels=levels):
                frames = []
                for gray in levels:
                    buffer = io.BytesIO()
                    Image.new("L", (256, 160), gray).save(buffer, "PNG")
                    frames.append(buffer.getvalue())
                agent = Executor(
                    "https://example.org",
                    "test",
                    Tabs([AsyncMock()]),
                    AsyncMock(),
                    AsyncMock(),
                )
                with (
                    patch.object(executor, "DESKTOP", True),
                    patch.object(agent, "screenshot", side_effect=frames) as capture,
                    patch.object(executor.asyncio, "sleep", new_callable=AsyncMock),
                    patch.object(Image, "open", wraps=Image.open) as decode,
                ):
                    await agent.wait_still()
                self.assertEqual(capture.await_count, len(frames))
                self.assertEqual(decode.call_count, expected_decodes)

    async def stream_actions(self, stream: str) -> list[dict[str, str | int]]:
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([AsyncMock()]),
            AsyncMock(),
            AsyncMock(),
        )
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, text=stream)
        )
        async with httpx.AsyncClient(transport=transport) as client:
            return [
                action
                async for action, call in agent.ask_tools_model(
                    client, "test", "", "image"
                )
            ]

    async def route(
        self, message: dict[str, JsonValue], finish: str = "tool_calls"
    ) -> dict[str, str | int]:
        reply = {"choices": [{"message": message, "finish_reason": finish}]}
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
        async with httpx.AsyncClient(transport=transport) as client:
            return await route_request(
                client, "https://example.org/v1", "test", "帮我写，Hello", [], "", ""
            )

    async def test_router_call_outranks_executor_steps(self) -> None:
        """Under load the router waited behind every queued screenshot step on the shared server."""
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            message = {"content": None, "tool_calls": []}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        transport = httpx.MockTransport(respond)
        async with httpx.AsyncClient(transport=transport) as client:
            await route_request(
                client, "https://example.org/v1", "test", "hi", [], "", ""
            )
        self.assertGreater(bodies[0].get("priority", 0), 0)

    async def test_chat_credentials_stay_on_chat_requests(self) -> None:
        """The router shares its HTTP client with ASR. Only the chat requests use the executor key."""
        function = {"name": "ignore", "arguments": "{}"}
        call = {"id": "a", "type": "function", "function": function}
        message = {"content": None, "tool_calls": [call]}
        headers = []

        def respond(request: httpx.Request) -> httpx.Response:
            headers.append(request.headers.get("authorization"))
            if request.url.path.endswith("/audio/transcriptions"):
                return httpx.Response(200, json={"text": "hello"})
            body = json.loads(request.content)
            if not body.get("stream"):
                return httpx.Response(200, json={"choices": [{"message": message}]})
            if "tools" in body:
                delta = {"tool_calls": [{"index": 0, **call}]}
                return httpx.Response(200, text=event(delta, "tool_calls"))
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([AsyncMock()]),
            AsyncMock(),
            AsyncMock(),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with (
                patch.dict(os.environ, EXECUTOR_API_KEY="test-token"),
                patch.object(server.gateway, "http", client),
            ):
                route = await route_request(
                    client, agent.base_url, agent.model, "Thanks", [], "", ""
                )
                self.assertEqual(route, {"action": "ignore"})
                await server.gateway.transcribe(b"\0\0")
                _ = [part async for part in agent.deltas(client, "image", "test")]
                _ = [
                    item
                    async for item in agent.ask_tools_model(client, "test", "", "image")
                ]
            with patch.dict(os.environ, EXECUTOR_API_KEY=""):
                _ = [part async for part in agent.deltas(client, "image", "test")]
        bearer = "Bearer test-token"
        self.assertEqual(headers, [bearer, None, bearer, bearer, None])

    async def test_vision_executor_endpoint(self) -> None:
        """Only the screenshot executor goes to VISION_BASE_URL with VISION_API_KEY."""
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append((str(request.url), request.headers.get("authorization")))
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        gateway = server.Gateway()
        await gateway.http.aclose()
        gateway.tabs = Tabs([AsyncMock()])
        with (
            patch.dict(
                os.environ, EXECUTOR_API_KEY="executor-key", VISION_API_KEY="vision-key"
            ),
            patch.object(server, "VISION_URL", "https://vision.example.org/v1"),
            patch.object(server, "VISION_REASONING", "low"),
            patch.object(server, "EXECUTOR_MODEL", "test"),
            patch.object(server, "VISION_MODEL", "test"),
        ):
            for vision in (True, False):
                gateway.pending = asyncio.create_task(
                    gateway.begin_task("test", None, vision=vision)
                )
                await gateway.pending
                agent = gateway.executor
                self.assertEqual(agent.reasoning, "low" if vision else None)
                transport = httpx.MockTransport(respond)
                async with httpx.AsyncClient(transport=transport) as client:
                    _ = [part async for part in agent.deltas(client, "image", "test")]
        self.assertEqual(
            requests,
            [
                (
                    "https://vision.example.org/v1/chat/completions",
                    "Bearer vision-key",
                ),
                (f"{server.EXECUTOR_URL}/chat/completions", "Bearer executor-key"),
            ],
        )

    async def test_reasoning_effort(self) -> None:
        """A reasoning effort replaces the thinking switch and widens max_tokens for the thinking."""
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            bodies.append(body)
            if "tools" in body:
                function = {"name": "key", "arguments": '{"key":"Enter"}'}
                call = {"index": 0, "id": "a", "type": "function", "function": function}
                return httpx.Response(
                    200, text=event({"tool_calls": [call]}, "tool_calls")
                )
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        for reasoning in (None, "low"):
            agent = Executor(
                "https://example.org/v1",
                "test",
                Tabs([AsyncMock()]),
                AsyncMock(),
                AsyncMock(),
                reasoning=reasoning,
            )
            transport = httpx.MockTransport(respond)
            async with httpx.AsyncClient(transport=transport) as client:
                _ = [part async for part in agent.deltas(client, "image", "test")]
                _ = [
                    item
                    async for item in agent.ask_tools_model(client, "test", "", "image")
                ]
        plain, reasoned = bodies[:2], bodies[2:]
        for before, after in zip(plain, reasoned):
            self.assertIn("chat_template_kwargs", before)
            self.assertNotIn("reasoning_effort", before)
            expected = {
                key: value
                for key, value in before.items()
                if key != "chat_template_kwargs"
            }
            expected.update(
                reasoning_effort="low",
                max_tokens=before["max_tokens"] + executor.REASONING_TOKENS,
            )
            self.assertEqual(after, expected)

    async def test_ignore_without_text(self) -> None:
        """An ignore call with null content used to route to the screenshot executor."""
        call = {
            "type": "function",
            "id": "a",
            "function": {"name": "ignore", "arguments": "{}"},
        }
        route = await self.route({"content": None, "tool_calls": [call]})
        self.assertEqual(route, {"action": "ignore"})

    async def test_dictation_uses_original_transcript(self) -> None:
        """Structured dictation still removes only the requested prefix."""
        function = {"name": "dictate", "arguments": '{"skip":"帮我写"}'}
        route = await self.route(
            {
                "content": "<function=look></function>",
                "tool_calls": [{"id": "a", "type": "function", "function": function}],
            }
        )
        self.assertEqual(route, {"action": "type_text", "text": "Hello"})

    async def test_xml_fallback(self) -> None:
        """A server may leave tool_calls empty and emit a Qwen call in content."""
        route = await self.route(
            {"content": "<function=ignore></function>", "tool_calls": []}
        )
        self.assertEqual(route, {"action": "ignore"})

    async def test_invalid_route_is_not_a_screen_request(self) -> None:
        """An invalid structured call must not trigger an unrelated action."""
        for arguments in (
            '{"index":',
            "[]",
            '{"index":true}',
            '{"index":1,"action":"look"}',
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                await self.route(
                    {
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "switch_tab",
                                    "arguments": arguments,
                                },
                            }
                        ]
                    }
                )

    async def test_truncated_route_uses_screen(self) -> None:
        """Even a complete-looking call or XML tag may be part of a longer reply."""
        call = {"function": {"name": "switch_tab", "arguments": {"index": 2}}}
        for message in (
            {"tool_calls": [call]},
            {
                "tool_calls": [
                    {"function": {"name": "switch_tab", "arguments": '{"index":'}}
                ]
            },
            {"content": "<function=ignore></function>"},
        ):
            with self.subTest(message=message):
                self.assertEqual(
                    await self.route(message, "length"), {"action": "look"}
                )

    async def test_numeric_route_argument(self) -> None:
        for index in (2, 2.0, "2"):
            call = {"function": {"name": "switch_tab", "arguments": {"index": index}}}
            with self.subTest(index=index):
                route = await self.route({"tool_calls": [call]})
                self.assertEqual(route, {"action": "switch_tab", "index": 2})
                self.assertIs(type(route["index"]), int)

    async def test_desktop_click_coordinates(self) -> None:
        """The target description is optional and coordinates follow XML conversion."""
        fields = {"element": "string", "x": "integer", "y": "integer"}
        for name in ("click", "double_click"):
            for x in (512.0, "512"):
                for label in ({}, {"element": "Submit"}):
                    arguments = {"x": x, "y": "42.9", **label}
                    call = {
                        "index": 0,
                        "id": "a",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                    with (
                        self.subTest(name=name, arguments=arguments),
                        patch.object(executor, "EXECUTOR_PARAMETERS", {name: fields}),
                    ):
                        actions = await self.stream_actions(
                            event({"tool_calls": [call]}, "tool_calls")
                        )
                        self.assertEqual(
                            actions, [{"action": name, "x": 512, "y": 42, **label}]
                        )
                        self.assertIs(type(actions[0]["x"]), int)

    async def test_invalid_coordinate_is_rejected(self) -> None:
        invalid = [{"x": x, "y": 2} for x in (True, None, "NaN", "inf", "", [], "text")]
        for arguments in [{"y": 2}, {"x": 0}, *invalid]:
            call = {
                "index": 0,
                "id": "a",
                "function": {"name": "click", "arguments": json.dumps(arguments)},
            }
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                await self.stream_actions(event({"tool_calls": [call]}, "tool_calls"))

    async def test_mixed_stream_dispatches_once(self) -> None:
        """The same key may be exposed both as content and as a native call."""
        xml = "<function=key><parameter=key>Enter</parameter></function>"
        call = {
            "index": 0,
            "id": "a",
            "type": "function",
            "function": {"name": "key", "arguments": '{"key":"Enter"}'},
        }
        text = event({"content": xml})
        native = event({"tool_calls": [call]})
        for stream in (
            text + native,
            native + text,
            event({"content": xml, "tool_calls": [call]}),
        ):
            with self.subTest(stream=stream):
                actions = await self.stream_actions(stream + event({}, "tool_calls"))
                self.assertEqual(actions, [{"action": "enter"}])

    async def test_incomplete_batch_emits_nothing(self) -> None:
        """Do not start a batch if a later call is incomplete or the stream is cut off."""
        complete = {
            "index": 0,
            "id": "a",
            "function": {"name": "key", "arguments": '{"key":"Enter"}'},
        }
        partial = {
            "index": 1,
            "id": "b",
            "function": {"name": "type", "arguments": '{"text":'},
        }
        first = event({"tool_calls": [complete]})
        for tail in (
            "",
            event({}, "length"),
            event({"tool_calls": [partial]}) + "data: [DONE]\n\n",
        ):
            with self.subTest(tail=tail):
                transport = httpx.MockTransport(
                    lambda request: httpx.Response(200, text=first + tail)
                )
                agent = Executor(
                    "https://example.org/v1",
                    "test",
                    Tabs([AsyncMock()]),
                    AsyncMock(),
                    AsyncMock(),
                )
                async with httpx.AsyncClient(transport=transport) as client:
                    with self.assertRaises(ValueError):
                        await anext(agent.ask_tools_model(client, "test", "", "image"))

    async def test_ambiguous_stream_identifiers(self) -> None:
        """Each result must refer to exactly one call in a contiguous batch."""
        function = {"name": "ignore", "arguments": "{}"}
        first = {"index": 0, "id": "a", "function": function}
        for calls in (
            [{"index": 0, "function": function}],
            [first, {**first, "index": 1}],
            [first, {"index": 0, "id": "b"}],
            [first, {**first, "index": 2, "id": "b"}],
        ):
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                await self.stream_actions(event({"tool_calls": calls}, "tool_calls"))

    async def test_multiple_routes_use_screen(self) -> None:
        """An ambiguous route must not dispatch either call or the XML in content."""
        call = {"function": {"name": "ignore", "arguments": "{}"}}
        route = await self.route(
            {"tool_calls": [call, call], "content": "<function=ignore></function>"}
        )
        self.assertEqual(route, {"action": "look"})

    async def test_filtered_or_malformed_route_is_rejected(self) -> None:
        call = {"function": {"name": "ignore", "arguments": "{}"}}
        with self.assertRaises(ValueError):
            await self.route({"tool_calls": [call]}, "content_filter")
        with self.assertRaises(ValueError):
            await self.route({"tool_calls": call})

    async def test_step_limit(self) -> None:
        """The action count limit also applies to native calls."""
        calls = [
            {
                "index": i,
                "id": str(i),
                "function": {"name": "key", "arguments": json.dumps({"key": key})},
            }
            for i, key in enumerate(("ArrowLeft", "ArrowRight"))
        ]
        with patch.object(executor, "CALLS_PER_STEP", 1):
            actions = await self.stream_actions(
                event({"tool_calls": calls}, "tool_calls")
            )
        self.assertEqual(actions, [{"action": "key", "key": "ArrowLeft"}])

    async def test_interleaved_calls_and_history(self) -> None:
        """Split arguments used to be dropped, and each result needs the matching call ID."""
        page = AsyncMock()
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        agent.may_act.set()
        first = [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "type": "function",
                        "id": "a",
                        "function": {"name": "type", "arguments": '{"text":"'},
                    },
                    {
                        "index": 1,
                        "type": "function",
                        "id": "b",
                        "function": {"name": "key", "arguments": '{"key":'},
                    },
                ]
            },
            {"tool_calls": [{"index": 1, "function": {"arguments": '"ArrowLeft"}'}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": 'a\\nb"}'}}]},
        ]
        second = [
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "type": "function",
                        "id": "c",
                        "function": {
                            "name": "answer",
                            "arguments": '{"content":"finished"}',
                        },
                    }
                ]
            }
        ]
        batches = iter((first, second))

        def respond(request: httpx.Request) -> httpx.Response:
            messages = json.loads(request.content)["messages"]
            deltas = next(batches)
            if deltas is second:
                assistant, typed, moved = messages[-4:-1]
                self.assertEqual(
                    [call["id"] for call in assistant["tool_calls"]], ["a", "b"]
                )
                self.assertEqual(typed["tool_call_id"], "a")
                self.assertIn("a\nb", typed["content"])
                self.assertEqual(moved["tool_call_id"], "b")
                self.assertIn("ArrowLeft", moved["content"])
            stream = "".join(event(delta) for delta in deltas)
            return httpx.Response(200, text=stream + "data: [DONE]\n\n")

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            patch.object(executor, "STYLE", "tools"),
            patch.object(executor, "DESKTOP", False),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=[b"first", b"second"]),
            patch.object(executor, "looks_same", return_value=False),
        ):
            result = await agent.run("Edit the field")
        self.assertEqual(result, "finished")
        page.keyboard.type.assert_awaited_once_with("a\nb")
        page.keyboard.press.assert_awaited_with("ArrowLeft")

    async def test_english_instant_commands_skip_router_http_and_compound_falls_through(
        self,
    ) -> None:
        http_requests: list[str] = []
        fallback_reply = {
            "choices": [
                {
                    "message": {"content": "<function=look></function>"},
                    "finish_reason": "stop",
                }
            ]
        }

        def respond(request: httpx.Request) -> httpx.Response:
            http_requests.append(str(request.url))
            return httpx.Response(200, json=fallback_reply)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with (
                patch.object(router, "DESKTOP", False),
                patch.object(router, "MACOS", False),
            ):
                for utterance, expected_route in (
                    ("Switch to tab 2", {"action": "switch_tab", "index": 2}),
                    ("Switch  to  tab  2", {"action": "switch_tab", "index": 2}),
                    ("Please go to tab three.", {"action": "switch_tab", "index": 3}),
                    ("Undo", {"action": "press_key", "key": "ControlOrMeta+z"}),
                    ("Please undo.", {"action": "press_key", "key": "ControlOrMeta+z"}),
                    ("撤销", {"action": "press_key", "key": "ControlOrMeta+z"}),
                    ("撤销一下", {"action": "press_key", "key": "ControlOrMeta+z"}),
                    (
                        "please select all!",
                        {"action": "press_key", "key": "ControlOrMeta+a"},
                    ),
                    ("全选", {"action": "press_key", "key": "ControlOrMeta+a"}),
                    ("Arrow left", {"action": "press_key", "key": "ArrowLeft"}),
                ):
                    with self.subTest(utterance=utterance):
                        actual_route = await route_request(
                            client,
                            "https://example.org/v1",
                            "test",
                            utterance,
                            [],
                            "",
                            "",
                        )
                        self.assertEqual(actual_route, expected_route)
                self.assertEqual(http_requests, [])

                for fallback_utterance in (
                    "Switch to tab 2 and click submit",
                    "undo that",
                    "do not undo",
                    "select all items",
                ):
                    with self.subTest(fallback_utterance=fallback_utterance):
                        fallback_route = await route_request(
                            client,
                            "https://example.org/v1",
                            "test",
                            fallback_utterance,
                            [],
                            "",
                            "",
                        )
                        self.assertEqual(fallback_route, {"action": "look"})
                self.assertEqual(len(http_requests), 4)

            http_requests.clear()
            with (
                patch.object(router, "DESKTOP", True),
                patch.object(router, "MACOS", True),
            ):
                for utterance, expected_route in (
                    ("Open Safari", {"action": "open_app", "name": "Safari"}),
                    ("打开 Safari", {"action": "open_app", "name": "Safari"}),
                    (
                        "Please open Calculator.",
                        {"action": "open_app", "name": "Calculator"},
                    ),
                    ("Open   Text   Edit", {"action": "open_app", "name": "TextEdit"}),
                    ("Please undo.", {"action": "press_key", "key": "Command+z"}),
                    ("全选", {"action": "press_key", "key": "Command+a"}),
                ):
                    with self.subTest(utterance=utterance):
                        actual_route = await route_request(
                            client,
                            "https://example.org/v1",
                            "test",
                            utterance,
                            [],
                            "",
                            "",
                        )
                        self.assertEqual(actual_route, expected_route)
                self.assertEqual(http_requests, [])

                compound_open_route = await route_request(
                    client,
                    "https://example.org/v1",
                    "test",
                    "Open Safari and search SGLang",
                    [],
                    "",
                    "",
                )
                self.assertEqual(compound_open_route, {"action": "look"})
                self.assertEqual(len(http_requests), 1)

            http_requests.clear()
            with (
                patch.object(router, "DESKTOP", True),
                patch.object(router, "MACOS", False),
            ):
                for utterance, expected_route in (
                    ("Open Notepad", {"action": "open_app", "name": "notepad"}),
                    (
                        "Open   File   Explorer",
                        {"action": "open_app", "name": "explorer"},
                    ),
                    (
                        "Please select all!",
                        {"action": "press_key", "key": "Control+a"},
                    ),
                    ("撤销", {"action": "press_key", "key": "Control+z"}),
                ):
                    with self.subTest(utterance=utterance):
                        actual_route = await route_request(
                            client,
                            "https://example.org/v1",
                            "test",
                            utterance,
                            [],
                            "",
                            "",
                        )
                        self.assertEqual(actual_route, expected_route)
                self.assertEqual(http_requests, [])

    async def test_drag_dispatches_browser_pointer_sequence_and_ends_step(self) -> None:
        page = AsyncMock()
        page.evaluate.return_value = ["", False, False]
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(),
        )
        agent.may_act.set()
        replies = iter(
            (
                event(
                    {
                        "content": (
                            "drag the Lunch card to Monday\n"
                            "drag 250 500 to 500 250 Lunch\n"
                            "type ignored\n"
                        )
                    },
                    "stop",
                ),
                event({"content": "done moved\n"}, "stop"),
            )
        )
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=next(replies))
            )
        )

        with (
            patch.object(executor, "DESKTOP", False),
            patch.object(executor, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=[b"first", b"second"]),
            patch.object(executor, "looks_same", return_value=False),
        ):
            result = await agent.run("Move Lunch")

        self.assertEqual(result, "moved")
        self.assertFalse(executor.is_command("drag the slider to the right"))
        self.assertEqual(
            executor.parse_action("drag 250 500 500 250 Lunch"),
            {
                "action": "drag",
                "x": 250,
                "y": 500,
                "to_x": 500,
                "to_y": 250,
                "element": "Lunch",
            },
        )
        self.assertEqual(
            executor.parse_action("drag #3 to 700 300 Move card"),
            {"action": "drag", "id": 3, "to_x": 700, "to_y": 300},
        )
        page.mouse.down.assert_awaited_once()
        page.mouse.move.assert_any_await(640.0, 200.0, steps=16)
        page.mouse.up.assert_awaited_once()
        page.keyboard.type.assert_not_awaited()

        claude_agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(),
        )
        claude_agent.model = "claude-sonnet-4-6"
        self.assertEqual(
            claude_agent.from_pixels(
                {"action": "drag", "id": 2, "to_x": 640, "to_y": 200}
            ),
            {"action": "drag", "id": 2, "to_x": 500, "to_y": 250},
        )

    async def test_drag_tool_call_parses_destination_coordinates(self) -> None:
        call = {
            "index": 0,
            "id": "drag-1",
            "function": {
                "name": "drag",
                "arguments": '{"x":"250","y":500,"to_x":"750","to_y":500}',
            },
        }

        actions = await self.stream_actions(event({"tool_calls": [call]}, "tool_calls"))

        self.assertEqual(
            actions,
            [{"action": "drag", "x": 250, "y": 500, "to_x": 750, "to_y": 500}],
        )

    async def test_gateway_begin_task_shares_http_across_cancelled_sse_and_next_task(
        self,
    ) -> None:
        mid_stream = asyncio.Event()
        release_stream = asyncio.Event()
        call_count = 0

        class BlockingStream(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                yield event({"content": "type hi\n"}).encode()
                mid_stream.set()
                await release_stream.wait()

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return httpx.Response(200, stream=BlockingStream())
            else:
                return httpx.Response(
                    200,
                    text=event({"content": "done fresh\n"}, "stop")
                    + "data: [DONE]\n\n",
                )

        test_gateway = server.Gateway()
        await test_gateway.http.aclose()
        test_gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(test_gateway.http.aclose)
        page = AsyncMock()
        page.screenshot.return_value = b"frame"
        test_gateway.tabs = Tabs([page])
        test_gateway.broadcast = AsyncMock()

        async def run_look(prompt: str) -> str | None:
            await test_gateway.begin_task(prompt, None, vision=True)
            assert test_gateway.executor is not None
            return await test_gateway.executor.run(prompt)

        with patch.object(executor, "DESKTOP", False):
            first_task = asyncio.create_task(run_look("First request"))
            test_gateway.pending = first_task
            await asyncio.wait_for(mid_stream.wait(), timeout=2)
            await asyncio.wait_for(test_gateway.stop("button"), timeout=2)
            self.assertFalse(test_gateway.http.is_closed)

            second_task = asyncio.create_task(run_look("Second request"))
            test_gateway.pending = second_task
            second_result = await asyncio.wait_for(second_task, timeout=2)

        self.assertEqual(second_result, "fresh")
        self.assertEqual(call_count, 2)
        self.assertFalse(test_gateway.http.is_closed)

    async def test_browser_lifespan_stops_active_task_closes_http_and_reopens_on_reentry(
        self,
    ) -> None:
        browser_gateway = server.Gateway()
        browser_gateway.broadcast = AsyncMock()
        playwright_driver = AsyncMock()
        browser = AsyncMock()
        context = AsyncMock()
        browser_page = AsyncMock()
        context.new_page = AsyncMock(return_value=browser_page)
        browser.new_context = AsyncMock(return_value=context)
        playwright_driver.chromium.launch = AsyncMock(return_value=browser)
        playwright_driver.stop = AsyncMock(
            side_effect=[RuntimeError("stop boom"), None]
        )
        playwright_manager = MagicMock()
        playwright_manager.start = AsyncMock(return_value=playwright_driver)
        task_started = asyncio.Event()
        task_cancelled = asyncio.Event()

        async def running_task() -> None:
            task_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                task_cancelled.set()
                raise

        with (
            patch.object(server, "DESKTOP", False),
            patch.object(server, "gateway", browser_gateway),
            patch.object(server, "async_playwright", return_value=playwright_manager),
        ):
            with self.assertRaises(RuntimeError):
                async with server.lifespan(server.app):
                    browser_gateway.task = asyncio.create_task(running_task())
                    await asyncio.wait_for(task_started.wait(), timeout=2)
            self.assertTrue(task_cancelled.is_set())
            self.assertTrue(browser_gateway.http.is_closed)

            async with server.lifespan(server.app):
                self.assertFalse(browser_gateway.http.is_closed)
            self.assertTrue(browser_gateway.http.is_closed)

    async def run_lines(
        self, task: str, replies: list[str], frames: list[bytes], label: str = ""
    ) -> tuple[AsyncMock, str | None, list[str]]:
        """Runs the line executor in browser mode on scripted replies and screenshots."""
        page = page_showing(label)
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        agent.may_act.set()
        answers = iter(replies)
        seen: list[str] = []

        def respond(request: httpx.Request) -> httpx.Response:
            seen.append(request.content.decode())
            stream = event({"content": next(answers)})
            return httpx.Response(200, text=stream + "data: [DONE]\n\n")

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            patch.object(executor, "STYLE", "line"),
            patch.object(executor, "DESKTOP", False),
            patch.object(executor, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=frames),
        ):
            result = await agent.run(task)
        return page, result, seen

    async def test_a_click_that_leads_back_to_the_same_screen_is_refused(
        self,
    ) -> None:
        """A collapsible header was clicked open and shut over and over."""
        shut, opened = frame(0), frame(255)
        page, result, seen = await self.run_lines(
            "Sort by price",
            ["click 720 800 Sort by\n"] * 4,
            [shut, opened, shut, opened, shut],
            "Sort by",
        )
        self.assertEqual(page.mouse.click.await_count, 2)
        self.assertIn("REFUSED", seen[3])
        self.assertIn("Stopped", result)

    async def test_clicks_that_make_progress_are_not_refused(self) -> None:
        """A wizard's Next button sits on the same spot on every page."""
        pages = [frame(shade) for shade in (0, 60, 120, 180, 240)]
        page, result, _ = await self.run_lines(
            "Finish the setup",
            ["click 900 900 Next\n"] * 4 + ["done Set up\n"],
            pages,
            "Next",
        )
        self.assertEqual(page.mouse.click.await_count, 4)
        self.assertEqual(result, "Set up")

    async def test_one_target_clicked_too_often_ends_the_request(self) -> None:
        pages = [frame(0, mark) for mark in range(9)]
        page, result, _ = await self.run_lines(
            "Add them all",
            ["click 500 500 Add\n"] * 8,
            pages,
            "Add",
        )
        self.assertEqual(page.mouse.click.await_count, executor.MAX_SAME_CLICKS)
        self.assertIn("Stopped", result)

    async def test_nameless_click_in_the_corner_is_rejected(self) -> None:
        """ "click 1 1" meant the button labelled 1, not the top left corner."""
        page, _, seen = await self.run_lines(
            "One ticket",
            ["click 1 1\n", "click 420 540 1\n", "done ok\n", "done ok\n"],
            [frame(0), frame(0), frame(90), frame(90), frame(90)],
            "1",
        )
        self.assertEqual(page.mouse.click.await_count, 1)
        self.assertIn("corner of the screen", seen[1])

    async def test_done_after_actions_that_changed_the_screen_ends_the_request(
        self,
    ) -> None:
        """Looking again made the model play the new rightmost card each time."""
        page, result, seen = await self.run_lines(
            "Play the rightmost card",
            ["key 5\nclick 500 500 Enemy\ndone Played it\n", "key 4\n"],
            [frame(0), frame(200)],
            "Enemy",
        )
        self.assertEqual(result, "Played it")
        self.assertEqual(len(seen), 1)

    async def test_done_after_actions_that_changed_nothing_looks_again(
        self,
    ) -> None:
        """A click that went through but showed no effect does not count as done."""
        page, result, seen = await self.run_lines(
            "Submit the form",
            ["click 500 500 Submit\ndone Submitted\n", "done Submitted\n"],
            [frame(0), frame(0), frame(0)],
            "Submit",
        )
        self.assertEqual(len(seen), 2)
        self.assertIn("NOT CONFIRMED", seen[1])

    async def test_a_refused_click_is_not_put_to_the_user(self) -> None:
        """Asking to confirm a click and then refusing it would ignore the answer."""
        replies = ["click 500 500 Submit\n"] * 3
        with patch.object(Executor, "allowed", return_value=True) as allowed:
            page, result, _ = await self.run_lines(
                "Submit the form", replies, [frame(0)] * 3, "Submit"
            )
        self.assertEqual(page.mouse.click.await_count, 1)
        self.assertEqual(allowed.await_count, 1)
        self.assertIn("Stopped", result)

    async def test_a_repeated_click_still_reports_no_effect(self) -> None:
        """The same-spot note used to hide that the second click changed nothing."""
        _, _, seen = await self.run_lines(
            "Search",
            ["click 500 500 Go\n", "click 505 500 Search\n", "done ok\n"],
            [frame(0)] * 3,
        )
        self.assertIn("same spot", seen[2])
        self.assertEqual(seen[2].count("NO EFFECT"), 2)


def test_same_spot_flags_a_repeated_coordinate_click() -> None:
    from gateway.executor import same_spot

    last = {"action": "click", "x": 500, "y": 630}
    assert same_spot({"action": "click", "x": 505, "y": 640}, last)
    assert not same_spot({"action": "click", "x": 400, "y": 630}, last)
    assert not same_spot({"action": "click", "x": 500, "y": 630}, None)
    assert not same_spot({"action": "key", "key": "Enter"}, last)
