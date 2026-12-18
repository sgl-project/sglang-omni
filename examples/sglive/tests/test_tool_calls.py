"""Exercise Chat Completions routing, streamed actions, prompt ordering, and token usage telemetry without a model server."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import httpx
from gateway import executor, server
from gateway.executor import Executor, Tabs, recent_history
from gateway.router import route_request
from pydantic import JsonValue


def event(delta: dict[str, JsonValue], finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}) + "\n\n"


class ToolCallTest(unittest.IsolatedAsyncioTestCase):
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

    async def test_default_line_mode_places_image_first_and_records_usage_metrics(
        self,
    ) -> None:
        """Default line mode preserves image-first prompts while backfilling step usage and zero-hit cache telemetry."""
        first_prompt_tokens = 1210
        first_cached_tokens = 0
        second_prompt_tokens = 1220
        second_cached_tokens = 0
        third_prompt_tokens = 1230
        third_cached_tokens = 384
        recorded_bodies: list[dict[str, JsonValue]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            recorded_bodies.append(json.loads(request.content))
            step_number = len(recorded_bodies)
            if step_number == 1:
                action_text = "click 120 240 Field\n"
                prompt_count = first_prompt_tokens
                cached_count = first_cached_tokens
            elif step_number == 2:
                action_text = "type Mira"
                prompt_count = second_prompt_tokens
                cached_count = second_cached_tokens
            else:
                action_text = "done finished"
                prompt_count = third_prompt_tokens
                cached_count = third_cached_tokens
            usage_payload = {
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_count,
                    "completion_tokens": 6,
                    "prompt_tokens_details": {"cached_tokens": cached_count},
                },
            }
            stream_text = (
                event({"content": action_text})
                + f"data: {json.dumps(usage_payload)}\n\n"
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=stream_text)

        with TemporaryDirectory() as temporary_directory:
            signup_page = AsyncMock()
            signup_page.title.return_value = "Signup"
            signup_page.evaluate.return_value = ""
            wiki_page = AsyncMock()
            wiki_page.title.return_value = "Wiki"
            gateway_instance = server.Gateway()
            self.addAsyncCleanup(gateway_instance.http.aclose)
            gateway_instance.tabs = Tabs([signup_page, wiki_page])
            gateway_instance.broadcast = AsyncMock()
            agent = Executor(
                "https://example.org/v1",
                "Qwen/Qwen3.8-27B",
                gateway_instance.tabs,
                gateway_instance.on_executor_event,
                AsyncMock(),
            )
            agent.may_act.set()
            gateway_instance.executor = agent
            gateway_instance.task_target = (None, None)
            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

            with (
                patch.object(
                    server, "SESSION_LOG", Path(temporary_directory) / "session.jsonl"
                ),
                patch.object(executor, "STYLE", "line"),
                patch.object(executor, "DESKTOP", False),
                patch.object(executor, "SETTLE_S", 0),
                patch.object(httpx, "AsyncClient", return_value=client),
                patch.object(
                    agent,
                    "screenshot",
                    side_effect=[b"first-shot", b"second-shot", b"third-shot"],
                ),
                patch.object(executor, "looks_same", return_value=False),
            ):
                answer = await agent.run("Fill in Mira")
                await gateway_instance.fast({"action": "switch_tab", "index": 2}, 12.0)

        self.assertFalse(agent.image_last)
        self.assertEqual(answer, "finished")
        self.assertEqual(len(recorded_bodies), 3)
        for request_body in recorded_bodies:
            self.assertEqual(
                request_body.get("stream_options"), {"include_usage": True}
            )
            messages = request_body["messages"]
            assert isinstance(messages, list)
            second_message = messages[1]
            assert isinstance(second_message, dict)
            user_content = second_message["content"]
            assert isinstance(user_content, list)
            content_types = [
                part["type"] for part in user_content if isinstance(part, dict)
            ]
            self.assertEqual(content_types, ["image_url", "text"])
        first_messages = recorded_bodies[0]["messages"]
        assert isinstance(first_messages, list)
        first_message = first_messages[1]
        assert isinstance(first_message, dict)
        first_content = first_message["content"]
        assert isinstance(first_content, list)
        first_text_part = first_content[1]
        assert isinstance(first_text_part, dict)
        self.assertEqual(
            first_text_part["text"],
            "Request: Fill in Mira\nTabs: [1] Signup (active)  [2] Wiki\nPrevious actions:\nnone",
        )
        self.assertEqual(len(agent.metrics), 2)
        self.assertEqual(agent.metrics[0].prompt_tokens, first_prompt_tokens)
        self.assertEqual(agent.metrics[0].cached_tokens, first_cached_tokens)
        self.assertEqual(agent.metrics[1].prompt_tokens, second_prompt_tokens)
        self.assertEqual(agent.metrics[1].cached_tokens, second_cached_tokens)
        summary = gateway_instance.summary()
        self.assertEqual(
            summary["prompt_tokens"],
            {"n": 1, "p50": second_prompt_tokens, "p90": second_prompt_tokens},
        )
        self.assertEqual(
            summary["cached_tokens"],
            {"n": 1, "p50": second_cached_tokens, "p90": second_cached_tokens},
        )

    async def test_image_last_option_places_append_only_text_prefix_before_trailing_image(
        self,
    ) -> None:
        """Opt-in trailing-image layout keeps request text and growing action history ahead of changing tabs and screenshots."""
        base_prompt_tokens = 1200
        step_token_growth = 10
        warm_cached_base = 490
        warm_cached_growth = 8
        recorded_bodies: list[dict[str, JsonValue]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            recorded_bodies.append(json.loads(request.content))
            step_number = len(recorded_bodies)
            if step_number == 1:
                cached_count = 0
            else:
                cached_count = warm_cached_base + step_number * warm_cached_growth
            if step_number < 3:
                action_text = "click 120 240 Field"
            else:
                action_text = "done finished"
            usage_payload = {
                "choices": [],
                "usage": {
                    "prompt_tokens": base_prompt_tokens
                    + step_number * step_token_growth,
                    "completion_tokens": 6,
                    "prompt_tokens_details": {"cached_tokens": cached_count},
                },
            }
            stream_text = (
                event({"content": action_text})
                + f"data: {json.dumps(usage_payload)}\n\n"
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=stream_text)

        signup_page = AsyncMock()
        signup_page.title.return_value = "Signup"
        signup_page.evaluate.return_value = ""
        wiki_page = AsyncMock()
        wiki_page.title.return_value = "Wiki"
        tabs = Tabs([signup_page, wiki_page])
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))

        with (
            patch.object(executor, "IMAGE_LAST", True),
            patch.object(executor, "STYLE", "line"),
            patch.object(executor, "DESKTOP", False),
            patch.object(executor, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(executor, "looks_same", return_value=False),
        ):
            agent = Executor(
                "https://example.org/v1",
                "Qwen/Qwen3.8-27B",
                tabs,
                AsyncMock(),
                AsyncMock(),
            )
            override_agent = Executor(
                "https://example.org/v1",
                "Qwen/Qwen3.8-27B",
                tabs,
                AsyncMock(),
                AsyncMock(),
                image_last=False,
            )
            agent.may_act.set()
            with patch.object(
                agent,
                "screenshot",
                side_effect=[b"first-shot", b"second-shot", b"third-shot"],
            ):
                answer = await agent.run("Session so far:\nuser: hi\nFill in Mira")

        cli_flags_seen: list[bool] = []

        async def record_run(instance: Executor, task_text: str) -> str:
            cli_flags_seen.append(instance.image_last)
            return task_text

        fake_context = AsyncMock()
        fake_browser = AsyncMock()
        fake_page = AsyncMock()
        fake_page.evaluate.return_value = "[]"
        fake_browser.new_page.return_value = fake_page
        fake_playwright = AsyncMock()
        fake_playwright.chromium.launch.return_value = fake_browser
        fake_context.__aenter__.return_value = fake_playwright
        for cli_argument in ("--image-last", "--no-image-last"):
            with (
                patch.object(executor, "IMAGE_LAST", True),
                patch.object(
                    sys, "argv", ["executor.py", "Fill in Mira", cli_argument]
                ),
                patch.object(executor, "async_playwright", return_value=fake_context),
                patch.object(Executor, "run", new=record_run),
                patch("builtins.print"),
            ):
                await executor.main()

        self.assertEqual(cli_flags_seen, [True, False])
        self.assertTrue(agent.image_last)
        self.assertFalse(override_agent.image_last)
        self.assertEqual(answer, "finished")
        self.assertEqual(len(recorded_bodies), 3)
        recorded_prefixes: list[str] = []
        for step_index, request_body in enumerate(recorded_bodies):
            self.assertEqual(
                request_body.get("stream_options"), {"include_usage": True}
            )
            messages = request_body["messages"]
            assert isinstance(messages, list)
            second_message = messages[1]
            assert isinstance(second_message, dict)
            user_content = second_message["content"]
            assert isinstance(user_content, list)
            content_types = [
                part["type"] for part in user_content if isinstance(part, dict)
            ]
            self.assertEqual(content_types, ["text", "image_url"])
            first_part = user_content[0]
            assert isinstance(first_part, dict)
            prompt_text = first_part["text"]
            assert isinstance(prompt_text, str)
            prefix_text, separator = prompt_text.partition("Tabs:")[:2]
            self.assertEqual(separator, "Tabs:")
            recorded_prefixes.append(prefix_text)
            if step_index > 0:
                self.assertTrue(
                    recorded_prefixes[step_index].startswith(
                        recorded_prefixes[step_index - 1]
                    ),
                    f"step {step_index} broke append-only prefix",
                )
            else:
                self.assertIn("Previous actions:\n", prefix_text)

    def test_recent_history_trims_in_half_window_blocks(self) -> None:
        window_limit = 12
        half_window = 6
        second_trim_start = 12
        total_entries = 20
        history_entries = [f"step-{index}" for index in range(1, total_entries + 1)]

        within_window = [
            recent_history(history_entries[:count], limit=window_limit)
            for count in range(1, window_limit + 1)
        ]
        first_block_window = [
            recent_history(history_entries[:count], limit=window_limit)
            for count in range(window_limit + 1, window_limit + half_window + 1)
        ]
        second_block_slice = recent_history(
            history_entries[: window_limit + half_window + 1], limit=window_limit
        )

        self.assertEqual(
            within_window,
            [history_entries[:count] for count in range(1, window_limit + 1)],
        )
        self.assertEqual(
            first_block_window,
            [
                history_entries[half_window:count]
                for count in range(window_limit + 1, window_limit + half_window + 1)
            ],
        )
        self.assertEqual(
            second_block_slice,
            history_entries[second_trim_start : window_limit + half_window + 1],
        )

    async def test_ask_tools_model_requests_usage_and_records_cached_tokens(
        self,
    ) -> None:
        expected_prompt_tokens = 2048
        expected_cached_tokens = 1664
        recorded_bodies: list[dict[str, JsonValue]] = []

        def respond(request: httpx.Request) -> httpx.Response:
            recorded_bodies.append(json.loads(request.content))
            tool_call = {
                "index": 0,
                "id": "call-1",
                "type": "function",
                "function": {"name": "key", "arguments": '{"key":"ArrowLeft"}'},
            }
            usage_payload = {
                "choices": [],
                "usage": {
                    "prompt_tokens": expected_prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": expected_cached_tokens},
                },
            }
            stream_text = (
                event({"tool_calls": [tool_call]}, "tool_calls")
                + f"data: {json.dumps(usage_payload)}\n\n"
                + "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=stream_text)

        agent = Executor(
            "https://example.org/v1",
            "Hcompany/Holo4-27B",
            Tabs([AsyncMock()]),
            AsyncMock(),
            AsyncMock(),
        )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            actions = [
                result_pair[0]
                async for result_pair in agent.ask_tools_model(
                    client, "play 2048", "ok", "data:image/jpeg;base64,shot"
                )
            ]

        self.assertEqual(actions, [{"action": "key", "key": "ArrowLeft"}])
        self.assertEqual(len(recorded_bodies), 1)
        self.assertEqual(
            recorded_bodies[0].get("stream_options"), {"include_usage": True}
        )
        self.assertEqual(
            agent.last_usage, (expected_prompt_tokens, expected_cached_tokens)
        )
