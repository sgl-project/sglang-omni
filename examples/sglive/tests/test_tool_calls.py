"""Exercise Chat Completions routing and streamed actions without a model server."""

import asyncio
import io
import json
import os
import unittest
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from gateway import router, server
from gateway.executor import actions as executor_actions
from gateway.executor import browser as executor_browser
from gateway.executor import checks, executor
from gateway.executor import model as executor_model
from gateway.executor import prompts
from gateway.executor import requests as executor_requests
from gateway.executor import screen
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from gateway.model_profiles import model_profile
from gateway.router import route_request
from gateway.session import options, routing
from gateway.session.gateway import Gateway
from gateway.tool_calls import tool_action
from patching import FakeObservation, patched, patched_all, unfocused_page
from PIL import Image
from playwright.async_api import Error as PlaywrightError
from pydantic import JsonValue


def event(delta: dict[str, JsonValue], finish: str | None = None) -> str:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return "data: " + json.dumps({"choices": [choice]}, ensure_ascii=False) + "\n\n"


class ToolCallTest(unittest.IsolatedAsyncioTestCase):
    async def test_system_volume_tool_routes_explicit_operations(self) -> None:
        previous = ['User: "音量开成百分之七十五。"', "  you: set_system_volume 75"]
        for text, log, operation, percent, rest, expected in (
            (
                "音量开成百分之七十五。",
                [],
                "set",
                "75",
                "",
                {"action": "set_system_volume", "percent": 75},
            ),
            (
                "再小一点。",
                previous,
                "decrease",
                "",
                "",
                {"action": "adjust_system_volume", "percent": -5},
            ),
            (
                "稍微小点。",
                ['User: "Turn it up by four points."', "  you: adjust_system_volume 4"],
                "decrease",
                "4",
                "",
                {"action": "adjust_system_volume", "percent": -5},
            ),
            (
                "声音再提高十二个点。",
                [],
                "increase",
                "12",
                "",
                {"action": "adjust_system_volume", "percent": 12},
            ),
            (
                "音量还是太大，给我设成五十二。",
                previous,
                "set",
                "52",
                "",
                {"action": "set_system_volume", "percent": 52},
            ),
            (
                "Mute the system.",
                [],
                "mute",
                "",
                "",
                {"action": "set_system_mute", "state": "muted"},
            ),
            (
                "关掉静音。",
                [],
                "unmute",
                "",
                "",
                {"action": "set_system_mute", "state": "unmuted"},
            ),
            ("Open sound settings.", [], "look", "", "", {"action": "look"}),
            ("Turn this video down.", [], "look", "", "", {"action": "look"}),
            (
                "Mute, then open Steam.",
                [],
                "mute",
                "",
                "open Steam",
                {"action": "look"},
            ),
            ("Set the volume.", [], "set", "", "", None),
            ("Set the volume to 101%.", [], "set", "101", "", None),
            ("Turn it up by 5.5 points.", previous, "increase", "5.5", "", None),
            ("Toggle mute.", [], "toggle", "", "", None),
        ):

            def respond(request: httpx.Request) -> httpx.Response:
                names = [
                    entry["function"]["name"]
                    for entry in json.loads(request.content)["tools"]
                ]
                self.assertEqual(names.count("system_volume"), 1)
                self.assertFalse(
                    {
                        "set_system_volume",
                        "adjust_system_volume",
                        "set_system_mute",
                    }.intersection(names)
                )
                function = (
                    {"name": "look", "arguments": {}}
                    if operation == "look"
                    else {
                        "name": "system_volume",
                        "arguments": {
                            "operation": operation,
                            "percent": percent,
                            "amount_text": {"4": "four points", "12": "十二个点"}.get(
                                percent, ""
                            ),
                            "rest": rest,
                        },
                    }
                )
                message = {"tool_calls": [{"function": function}]}
                return httpx.Response(200, json={"choices": [{"message": message}]})

            with (
                self.subTest(text=text),
                patch.multiple(router, DESKTOP=True, MACOS=False, CLIENT=False),
                patch.object(router.sys, "platform", "win32"),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                ) as client:
                    request = route_request(
                        client, "https://example.org/v1", "test", text, log, "", ""
                    )
                    if expected is None:
                        with self.assertRaisesRegex(ValueError, "(?i)system volume"):
                            await request
                    else:
                        self.assertEqual(await request, expected)

    async def test_system_volume_tool_scope_is_independent_of_words(self) -> None:
        for desktop, macos, remote, platform, dictation, expected in (
            (True, False, False, "win32", False, True),
            (False, False, False, "win32", False, False),
            (True, True, False, "darwin", False, True),
            (True, False, True, "win32", False, False),
            (True, True, True, "darwin", False, False),
            (True, False, False, "win32", True, False),
            (True, True, False, "darwin", True, False),
        ):

            def respond(request: httpx.Request) -> httpx.Response:
                names = [
                    entry["function"]["name"]
                    for entry in json.loads(request.content)["tools"]
                ]
                self.assertEqual("system_volume" in names, expected)
                self.assertEqual(names.count("manage_desktop"), int(expected and macos))
                self.assertFalse(
                    {"create_desktop", "switch_desktop", "delete_desktop"}.intersection(
                        names
                    )
                )
                function = {
                    "name": "type_words" if dictation else "look",
                    "arguments": {},
                }
                message = {"tool_calls": [{"function": function}]}
                return httpx.Response(200, json={"choices": [{"message": message}]})

            with (
                self.subTest(
                    desktop=desktop, macos=macos, remote=remote, dictation=dictation
                ),
                patch.multiple(router, DESKTOP=desktop, MACOS=macos, CLIENT=remote),
                patch.object(router.sys, "platform", platform),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(respond)
                ) as client:
                    await route_request(
                        client,
                        "https://example.org/v1",
                        "test",
                        "Do the next thing.",
                        [],
                        "",
                        "",
                        is_dictation_mode=dictation,
                    )

    async def test_system_volume_route_never_adopts_a_speculative_screen_action(
        self,
    ) -> None:
        gateway = Gateway()
        page = MagicMock()
        page.foreground.return_value = 42
        page.title = AsyncMock(return_value="Desktop")
        page.set_system_volume.return_value = 75
        gateway.tabs = Tabs([page])
        gateway.broadcast = AsyncMock()
        planning = asyncio.Event()
        screen_actions: list[str] = []

        async def plan(agent: Executor, task: str) -> None:
            planning.set()
            await agent.may_act.wait()
            screen_actions.append(task)

        async def route(http, url, model, text, *context) -> dict:
            await planning.wait()
            if text == "Open sound settings.":
                return {"action": "look"}
            else:
                return {"action": "set_system_volume", "percent": 75}

        try:
            with (
                patch.multiple(
                    routing, DESKTOP=True, MACOS=False, CLIENT=False, SPECULATE=True
                ),
                patch.object(routing, "route_request", route),
                patch.object(Executor, "run", plan),
                patch.object(Executor, "allowed", AsyncMock(return_value=True)),
            ):
                gateway.start_text("Open sound settings.", 0)
                await asyncio.wait_for(gateway.pending, 3)
                self.assertEqual(len(screen_actions), 1)
                planning.clear()
                gateway.start_text("音量开成百分之七十五。", 0)
                await asyncio.wait_for(gateway.pending, 3)
                self.assertTrue(planning.is_set())
                self.assertEqual(len(screen_actions), 1)
                page.set_system_volume.assert_called_once_with(75, relative=False)
                self.assertFalse(page.mouse.mock_calls or page.keyboard.mock_calls)
        finally:
            await gateway.http.aclose()

    async def test_wait_still_reuses_decoded_frames(self) -> None:
        """Decode the step's screen and each distinct consecutive capture once."""
        for levels, expected_decodes in (((0, 2, 4, 5), 5), ((42, 42), 2)):
            with self.subTest(levels=levels):
                frames = []
                for gray in levels:
                    buffer = io.BytesIO()
                    Image.new("L", (256, 160), gray).save(buffer, "PNG")
                    frames.append(buffer.getvalue())
                agent = Executor(
                    "https://example.org",
                    "test",
                    Tabs([unfocused_page()]),
                    AsyncMock(),
                    AsyncMock(),
                )
                agent.seen = screen.ScreenSample(frames[0])
                with (
                    patched("executor", "DESKTOP", True),
                    patch.object(agent, "screenshot", side_effect=frames) as capture,
                    patch.object(executor.asyncio, "sleep", new_callable=AsyncMock),
                    patch.object(Image, "open", wraps=Image.open) as decode,
                ):
                    await agent.wait_still()
                self.assertEqual(capture.await_count, len(frames))
                self.assertEqual(decode.call_count, expected_decodes)

    async def stream_actions(
        self, stream: str | AsyncIterator[bytes]
    ) -> list[dict[str, str | int]]:
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([unfocused_page()]),
            AsyncMock(),
            AsyncMock(),
        )
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=stream)
        )
        async with httpx.AsyncClient(transport=transport) as client:
            return [
                action
                async for action, call in agent.ask_tools_model(
                    client, "test", "", "image"
                )
            ]

    async def line_actions(self, stream: str) -> AsyncIterator[dict[str, str | int]]:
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
        with patched("executor", "STYLE", "line"):
            async with httpx.AsyncClient(transport=transport) as client:
                async for action, _ in agent.ask_model(client, "test", [], "", b"jpeg"):
                    yield action

    async def test_token_limit_rejects_unterminated_actions(self) -> None:
        """A truncated coordinate or option could still parse as an executable action."""
        for line in ("click 500 5", "drag 20 30 40 5", "select 10 20 Sm"):
            stream = event({"content": line}) + event({}, "length")
            with self.subTest(line=line):
                self.assertEqual(
                    [action async for action in self.line_actions(stream)], []
                )

    async def test_token_limit_preserves_text_and_answers(self) -> None:
        """Long text can continue with append and long answers keep their last fragment."""
        for first, last, expected in (
            ("type hel", "lo", [{"action": "type", "text": "hello"}]),
            (
                "append first\n",
                "second",
                [{"action": "append", "text": "first\nsecond"}],
            ),
            ("done par", "tial", [{"action": "done", "answer": "partial"}]),
            ("done first\n", "second", [{"action": "done", "answer": "first\nsecond"}]),
            ("type hello\n", "click 500 5", [{"action": "type", "text": "hello"}]),
            ('type_json "hi"', "", [{"action": "type", "text": "hi"}]),
            ("type hello\n", "enter", [{"action": "type", "text": "hello"}]),
            (
                "",
                "click 10 20\nclick 500 5",
                [{"action": "click", "x": 10, "y": 20, "element": ""}],
            ),
        ):
            stream = event({"content": first}) + event({"content": last}, "length")
            with self.subTest(first=first, last=last):
                self.assertEqual(
                    [action async for action in self.line_actions(stream)], expected
                )

    async def test_normal_stop_keeps_the_last_command(self) -> None:
        stream = (
            event({"reasoning_content": "thinking"})
            + event({"content": "type hello\n"})
            + event({"content": "enter"}, "stop")
        )
        timing = MagicMock()
        with patch.object(executor_model, "MODEL_TIMING") as current:
            current.get.return_value = timing
            self.assertEqual(
                [action async for action in self.line_actions(stream)],
                [{"action": "type", "text": "hello"}, {"action": "enter"}],
            )
        self.assertEqual(timing.text_received.call_count, 2)

    async def test_claude_token_limit_rejects_a_cut_click(self) -> None:
        """Claude could execute a truncated click after reaching max_tokens."""
        with patch.object(executor.anthropic, "AsyncAnthropic") as provider:
            agent = Executor(
                "", "claude-haiku", Tabs([AsyncMock()]), AsyncMock(), AsyncMock()
            )
        stream = (
            provider.return_value.messages.stream.return_value.__aenter__.return_value
        )
        stream.text_stream.__aiter__.return_value = ["click 500 5"]
        stream.get_final_message = AsyncMock(
            return_value=MagicMock(stop_reason="max_tokens")
        )
        with patched("executor", "STYLE", "line"):
            actions = agent.ask_model(AsyncMock(), "test", [], "", b"jpeg")
            self.assertEqual([action async for action in actions], [])

    async def route(
        self,
        message: dict[str, JsonValue],
        finish: str = "tool_calls",
    ) -> dict[str, str | int]:
        reply = {"choices": [{"message": message, "finish_reason": finish}]}
        transport = httpx.MockTransport(lambda request: httpx.Response(200, json=reply))
        async with httpx.AsyncClient(transport=transport) as client:
            return await route_request(
                client, "https://example.org/v1", "test", "帮我写，Hello", [], "", ""
            )

    async def test_repeat_click_is_bounded_and_opt_in(self) -> None:
        for total in ("7", "2", "0", "-4", "3.5", "999999"):
            function = {
                "name": "repeat_click",
                "arguments": json.dumps({"total": total}),
            }
            with (
                self.subTest(total=total),
                patch.object(router, "EXPLICIT_CLICK_COUNT", True),
            ):
                route = await self.route({"tool_calls": [{"function": function}]})
                expected = (
                    {"action": "look", "click_count": (int(total), 1)}
                    if total in ("7", "2")
                    else {"action": "look"}
                )
                self.assertEqual(route, expected)
        function = {"name": "repeat_click", "arguments": '{"total":"7"}'}
        with patch.object(router, "EXPLICIT_CLICK_COUNT", False):
            with self.assertRaises(ValueError):
                await self.route({"tool_calls": [{"function": function}]})

    async def test_repeat_sequence_requires_both_counts(self) -> None:
        for width in ("2", "1", "3.5", None):
            function = {
                "name": "repeat_sequence",
                "arguments": json.dumps({"total": "3", "width": width}),
            }
            with (
                self.subTest(width=width),
                patch.object(router, "EXPLICIT_CLICK_COUNT", True),
            ):
                route = await self.route({"tool_calls": [{"function": function}]})
                self.assertEqual(
                    route,
                    (
                        {"action": "look", "click_count": (3, 2)}
                        if width == "2"
                        else {"action": "look"}
                    ),
                )

    async def test_click_count_belongs_to_one_adopted_request(self) -> None:
        for speculate in (False, True):
            gateway = Gateway()
            gateway.tabs = Tabs([unfocused_page()])
            gateway.broadcast = AsyncMock()
            counts = []

            async def capture(agent: Executor, task: str) -> None:
                await agent.may_act.wait()
                counts.append(agent.click_count)

            route = AsyncMock(
                side_effect=[
                    {"action": "look", "click_count": (7, 1)},
                    {"action": "look"},
                ]
            )
            try:
                with (
                    self.subTest(speculate=speculate),
                    patch.object(routing, "SPECULATE", speculate),
                    patch.object(routing, "route_request", route),
                    patch.object(Executor, "run", capture),
                ):
                    for text in (
                        "click the pad seven times",
                        "click first then second",
                    ):
                        gateway.start_text(text, 0)
                        await asyncio.wait_for(gateway.pending, 5)
                    self.assertEqual(counts, [(7, 1), None])
            finally:
                await gateway.http.aclose()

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
                client, "http://127.0.0.1:30000/v1", "test", "hi", [], "", ""
            )
        self.assertGreater(bodies[0].get("priority", 0), 0)

    async def test_a_custom_hosted_service_gets_no_sglang_options(self) -> None:
        """Voxt supplies no request shape for a custom service, even on a public address."""
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            bodies.append(body)
            if body.get("stream"):
                return httpx.Response(200, text=event({"content": "done ok"}, "stop"))
            else:
                message = {"content": "ignore"}
                return httpx.Response(200, json={"choices": [{"message": message}]})

        url = "https://example.org/v1"
        agent = Executor(
            url, "test", Tabs([unfocused_page()]), AsyncMock(), AsyncMock()
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await route_request(client, url, "test", "compare these", [], "", "")
            await router.judge_for_task(
                client, url, "test", "hi", ["compare"], [], "", ""
            )
            _ = [part async for part in agent.deltas(client, "image", "test")]
        self.assertEqual(len(bodies), 3)
        for body in bodies:
            self.assertNotIn("priority", body)
            self.assertNotIn("chat_template_kwargs", body)
            self.assertIn("max_tokens", body)
        self.assertEqual(bodies[-1]["stream_options"], {"include_usage": True})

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
            Tabs([unfocused_page()]),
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
        """Only the screenshot executor goes to --vision-base-url with VISION_API_KEY."""
        requests = []

        def respond(request: httpx.Request) -> httpx.Response:
            requests.append((str(request.url), request.headers.get("authorization")))
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        gateway = Gateway()
        await gateway.http.aclose()
        gateway.tabs = Tabs([unfocused_page()])
        with (
            patch.dict(
                os.environ, EXECUTOR_API_KEY="executor-key", VISION_API_KEY="vision-key"
            ),
            patched("session", "VISION_URL", "https://vision.example.org/v1"),
            patch.object(routing, "VISION_REASONING", "low"),
            patched("session", "EXECUTOR_REASONING", "none"),
            patched("session", "EXECUTOR_MODEL", "test"),
            patched("session", "VISION_MODEL", "test"),
        ):
            for vision in (True, False):
                gateway.pending = asyncio.create_task(
                    gateway.begin_task("test", None, vision=vision)
                )
                await gateway.pending
                agent = gateway.executor
                self.assertEqual(agent.reasoning, "low" if vision else "none")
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
                (f"{options.EXECUTOR_URL}/chat/completions", "Bearer executor-key"),
            ],
        )

    async def test_action_of_a_model_that_thinks_first(self) -> None:
        """The server ends a reply at the request's stop strings, and this model thinks although it was asked not to."""

        def respond(request: httpx.Request) -> httpx.Response:
            text = "The button is on the right.\n</think>\n\nclick 500 300 Next\n"
            for stop in json.loads(request.content).get("stop") or []:
                text = text.partition(stop)[0]
            pieces = [text[i : i + 7] for i in range(0, len(text), 7)]
            events = [event({"content": piece}) for piece in pieces]
            return httpx.Response(200, text="".join(events) + event({}, "stop"))

        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([unfocused_page()]),
            AsyncMock(),
            AsyncMock(),
        )
        transport = httpx.MockTransport(respond)
        with patch.object(agent, "step_text", AsyncMock(return_value="")):
            async with httpx.AsyncClient(transport=transport) as client:
                actions = [
                    action["action"]
                    async for action, _ in agent.ask_model(client, "test", [], "", b"")
                ]
        self.assertEqual(actions, ["click"])

    async def test_reasoning_effort(self) -> None:
        """A hosted service gets the requested effort and space for reasoning or long typed text."""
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

        for reasoning in (None, "low", "none"):
            agent = Executor(
                "https://example.org/v1",
                "test",
                Tabs([unfocused_page()]),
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
        # A stop string would end the reply of a model that thinks before it writes its action.
        self.assertFalse(any("stop" in body for body in bodies))
        plain = bodies[:2]
        efforts = ("low", "low", "none", "none")
        for before, after, effort in zip(plain * 2, bodies[2:], efforts):
            self.assertNotIn("chat_template_kwargs", before)
            self.assertNotIn("reasoning_effort", before)
            limit = before["max_tokens"] + executor_requests.REASONING_TOKENS
            self.assertEqual(
                after, before | {"reasoning_effort": effort, "max_tokens": limit}
            )

    async def test_openai_hosted_model_drops_sglang_extensions(self) -> None:
        """A gpt-* vision model gets no chat_template_kwargs, continuous_usage_stats or rid: OpenAI's hosted
        Chat Completions API rejects them as unrecognized fields. A self-served gpt-oss model, matching
        the gpt- prefix but not actually OpenAI's hosted API, keeps them, like any other model.
        """
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            bodies.append(body)
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        own = "http://127.0.0.1:30000/v1"
        for url, model in (
            ("https://api.openai.com/v1", "gpt-4o"),
            (own, "openai/gpt-oss-120b"),
            (own, "test"),
        ):
            agent = Executor(
                url,
                model,
                Tabs([unfocused_page()]),
                AsyncMock(),
                AsyncMock(),
            )
            transport = httpx.MockTransport(respond)
            async with httpx.AsyncClient(transport=transport) as client:
                _ = [part async for part in agent.deltas(client, "image", "test")]
        openai_body, gpt_oss_body, other_body = bodies
        self.assertNotIn("chat_template_kwargs", openai_body)
        self.assertNotIn(
            "continuous_usage_stats", openai_body.get("stream_options", {})
        )
        self.assertIn("include_usage", openai_body.get("stream_options", {}))
        self.assertNotIn("rid", openai_body)
        for kept in (gpt_oss_body, other_body):
            self.assertIn("chat_template_kwargs", kept)
            self.assertIn("rid", kept)
            self.assertIn("continuous_usage_stats", kept.get("stream_options", {}))

    async def test_openai_hosted_model_renames_max_tokens(self) -> None:
        """gpt-5 and gpt-6 reject max_tokens, requiring max_completion_tokens instead; gpt-6 further
        rejects any non-default temperature. gpt-4o and a self-served model are unaffected.
        """
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            bodies.append(body)
            return httpx.Response(200, text=event({"content": "done ok"}, "stop"))

        for model in ("gpt-5.4-mini", "gpt-6.2-sol", "gpt-4o", "test"):
            agent = Executor(
                "https://api.openai.com/v1",
                model,
                Tabs([unfocused_page()]),
                AsyncMock(),
                AsyncMock(),
            )
            transport = httpx.MockTransport(respond)
            async with httpx.AsyncClient(transport=transport) as client:
                _ = [part async for part in agent.deltas(client, "image", "test")]
        gpt5_body, gpt6_body, gpt4o_body, other_body = bodies
        for renamed in (gpt5_body, gpt6_body, gpt4o_body):
            self.assertNotIn("max_tokens", renamed)
            self.assertIn("max_completion_tokens", renamed)
        self.assertIn("max_tokens", other_body)
        self.assertNotIn("max_completion_tokens", other_body)
        self.assertEqual(gpt5_body.get("temperature"), 0)
        self.assertEqual(gpt4o_body.get("temperature"), 0)
        self.assertNotIn("temperature", gpt6_body)

    async def test_router_drops_sglang_only_priority_for_openai(self) -> None:
        """The router's priority field is SGLang-specific too; OpenAI's hosted API rejects it the same way."""
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            message = {"content": None, "tool_calls": []}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        for model in ("gpt-4o", "test"):
            gateway = Gateway()
            await gateway.http.aclose()
            gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            gateway.tabs = Tabs([unfocused_page()])
            final = asyncio.Event()
            final.set()
            with (
                patched("session", "EXECUTOR_MODEL", model),
                patch.object(gateway, "begin_task", AsyncMock()),
            ):
                await gateway.route_utterance("compare these", None, final)
            await gateway.http.aclose()
        openai_body, other_body = bodies
        self.assertNotIn("priority", openai_body)
        self.assertEqual(openai_body.get("temperature"), 0)
        self.assertEqual(other_body.get("priority"), 100)

    async def test_router_reasoning_effort(self) -> None:
        """--executor-reasoning reaches the routing request; unset, that request is unchanged."""
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            # Each request has an id of its own.
            del body["rid"]
            bodies.append(body)
            message = {"content": None, "tool_calls": []}
            return httpx.Response(200, json={"choices": [{"message": message}]})

        for reasoning in (None, "none", "low"):
            gateway = Gateway()
            await gateway.http.aclose()
            gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            gateway.tabs = Tabs([AsyncMock(**{"title.return_value": "Shop"})])
            final = asyncio.Event()
            final.set()
            with (
                patched("session", "EXECUTOR_REASONING", reasoning),
                patch.object(gateway, "begin_task", AsyncMock()),
            ):
                await gateway.route_utterance("compare these", None, final)
            await gateway.http.aclose()
        plain, off, low = bodies
        self.assertNotIn("reasoning_effort", plain)
        self.assertEqual(plain.pop("chat_template_kwargs"), {"enable_thinking": False})
        self.assertEqual(off, plain | {"reasoning_effort": "none"})
        limit = plain["max_tokens"] + executor_requests.REASONING_TOKENS
        self.assertEqual(low, plain | {"reasoning_effort": "low", "max_tokens": limit})

    async def test_thinking_is_sent_back_with_its_tool_call(self) -> None:
        """DeepSeek's API rejects the second step when the thinking behind the first call is missing."""
        for reasoning in ("low", None):
            replies = []

            def respond(request: httpx.Request) -> httpx.Response:
                messages = json.loads(request.content)["messages"]
                replies.extend(m for m in messages if m["role"] == "assistant")
                name, arguments = (
                    ("answer", '{"content":"finished"}')
                    if replies
                    else ("key", '{"key":"ArrowLeft"}')
                )
                function = {"name": name, "arguments": arguments}
                call = {"index": 0, "id": "a", "type": "function", "function": function}
                deltas = [
                    {"reasoning_content": "Move "},
                    {"reasoning_content": "left."},
                    {"tool_calls": [call]},
                ]
                stream = "".join(event(delta) for delta in deltas)
                return httpx.Response(200, text=stream + "data: [DONE]\n\n")

            agent = Executor(
                "https://example.org/v1",
                "test",
                Tabs([unfocused_page()]),
                AsyncMock(),
                AsyncMock(),
                reasoning=reasoning,
            )
            agent.may_act.set()
            client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            with (
                patched_all("executor", STYLE="tools", NOTES=False),
                patched("executor", "DESKTOP", False),
                patch.object(httpx, "AsyncClient", return_value=client),
                patch.object(agent, "screenshot", side_effect=[b"first", b"second"]),
                patched("executor", "looks_same", return_value=False),
            ):
                self.assertEqual(await agent.run("Move left"), "finished")
            self.assertEqual(len(replies), 1)
            self.assertEqual(
                replies[0].get("reasoning_content"),
                "Move left." if reasoning else None,
            )

    async def test_claude_router_omits_temperature_and_priority(self) -> None:
        """Claude's Chat Completions endpoint and Kimi K3 reject temperature, and priority is only for our own server."""
        call = {
            "type": "function",
            "id": "a",
            "function": {"name": "look", "arguments": "{}"},
        }
        reply = {"choices": [{"message": {"content": None, "tool_calls": [call]}}]}
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json=reply)

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            for model in ("claude-haiku-5-5", "Qwen/Qwen3.8-27B", "kimi-k3.1"):
                route = await route_request(
                    client, "https://example.org/v1", model, "填表", [], "", ""
                )
                self.assertEqual(route, {"action": "look"})
        self.assertNotIn("temperature", bodies[0])
        self.assertNotIn("priority", bodies[0])
        self.assertEqual(bodies[1]["temperature"], 0)
        self.assertNotIn("temperature", bodies[2])

    async def test_ignore_without_text(self) -> None:
        """An ignore call with null content used to route to the screenshot executor."""
        call = {
            "type": "function",
            "id": "a",
            "function": {"name": "ignore", "arguments": "{}"},
        }
        route = await self.route({"content": None, "tool_calls": [call]})
        self.assertEqual(route, {"action": "ignore"})

    async def test_extra_arguments_do_not_fail_a_tool_that_takes_none(self) -> None:
        for name in ("look", "ignore"):
            function = {"name": name, "arguments": '{"request": "Click Ocean", "n": 1}'}
            xml = f"<function={name}><parameter=request>Click Ocean</parameter></function>"
            for message, finish in (
                ({"tool_calls": [{"function": function}]}, "tool_calls"),
                ({"content": xml}, "stop"),
            ):
                with self.subTest(name=name, finish=finish):
                    self.assertEqual(
                        await self.route(message, finish), {"action": name}
                    )
        function = {"name": "press_key", "arguments": '{"key": "Tab", "n": 1}'}
        with self.assertRaises(ValueError):
            await self.route({"tool_calls": [{"function": function}]})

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

    async def test_router_uses_one_name_for_standalone_enter(self) -> None:
        """Only a standalone Enter or Return may log as Enter followed by a focus label."""
        for key, expected in (
            ("Return", "Enter"),
            ("enter", "Enter"),
            (" Return ", "Enter"),
            ("\tEnTeR ", "Enter"),
            ("Shift+Enter", "Shift+Enter"),
            ("Control+Return", "Control+Return"),
            ("Enter+Tab", "Enter+Tab"),
            ("Enter + Tab", "Enter+Tab"),
            ("Enter   +Tab", "Enter+Tab"),
            ("Shift+ ", "Shift+ "),
            ("ctrl + +", "ctrl++"),
            (" ", " "),
            ("a", "a"),
        ):
            function = {"name": "press_key", "arguments": json.dumps({"key": key})}
            xml = f"<function=press_key><parameter=key>{key}</parameter></function>"
            action = {"action": "press_key", "key": expected}
            with self.subTest(key=key, source="tool_calls"):
                self.assertEqual(
                    await self.route({"tool_calls": [{"function": function}]}), action
                )
            with self.subTest(key=key, source="xml"):
                self.assertEqual(await self.route({"content": xml}, "stop"), action)

    async def test_xml_fallback(self) -> None:
        """A server may leave tool_calls empty and emit a Qwen call in content."""
        route = await self.route(
            {"content": "<function=ignore></function>", "tool_calls": []}
        )
        self.assertEqual(route, {"action": "ignore"})

    async def test_xml_route_validation_matches_structured_tool_calls(self) -> None:
        """XML routing calls must obey active tool schemas, optional skip, and multi-call fallback."""
        invalid_xml_calls = (
            "<function=switch_tab></function>",
            "<function=switch_tab><parameter=index>1</parameter><parameter=action>look</parameter></function>",
            "<function=open_app><parameter=name>Safari</parameter></function>",
            "<function=key></function>",
            "<function=repeat_click><parameter=total>7</parameter></function>",
            "<function=dictate><parameter=extra>1</parameter></function>",
        )
        with (
            patch.object(router, "EXPLICIT_CLICK_COUNT", False),
            patch.object(router, "DESKTOP", False),
        ):
            for xml_content in invalid_xml_calls:
                with (
                    self.subTest(xml_content=xml_content),
                    self.assertRaises(ValueError),
                ):
                    await self.route({"content": xml_content, "tool_calls": []})
            with self.subTest(case="content-filter"), self.assertRaises(ValueError):
                await self.route(
                    {"content": "<function=ignore></function>", "tool_calls": []},
                    "content_filter",
                )
        for label, message in (
            (
                "xml-no-skip",
                {"content": "<function=dictate></function>", "tool_calls": []},
            ),
            (
                "json-no-skip",
                {
                    "tool_calls": [
                        {
                            "id": "a",
                            "type": "function",
                            "function": {"name": "dictate", "arguments": "{}"},
                        }
                    ]
                },
            ),
        ):
            with self.subTest(case=label):
                dictated = await self.route(message)
                self.assertEqual(
                    dictated, {"action": "type_text", "text": "帮我写，Hello"}
                )
        ambiguous_route = await self.route(
            {
                "content": "<function=ignore></function><function=look></function>",
                "tool_calls": [],
            }
        )
        self.assertEqual(ambiguous_route, {"action": "look"})
        with patch.object(router, "EXPLICIT_CLICK_COUNT", True):
            valid_repeat = await self.route(
                {
                    "content": "<function=repeat_click><parameter=total>7</parameter></function>",
                    "tool_calls": [],
                }
            )
            self.assertEqual(valid_repeat, {"action": "look", "click_count": (7, 1)})
            missing_total = await self.route(
                {"content": "<function=repeat_click></function>", "tool_calls": []}
            )
            self.assertEqual(missing_total, {"action": "look"})

    async def test_xml_executor_calls_validate_schema_and_coordinates(self) -> None:
        """XML executor calls must reject invalid schemas, keep decimal x intact, and unpack point pairs."""
        invalid_xml_calls = (
            "<function=key></function>",
            "<function=click><parameter=x>500</parameter></function>",
            "<function=click><parameter=x>500.5</parameter></function>",
            "<function=click><parameter=x>1e400</parameter><parameter=y>300</parameter></function>",
            "<function=click><parameter=x>1</parameter><parameter=y>2</parameter><parameter=action>done</parameter></function>",
            "<function=unknown></function>",
        )
        for xml_content in invalid_xml_calls:
            with self.subTest(xml_content=xml_content), self.assertRaises(ValueError):
                await self.stream_actions(event({"content": xml_content}, "stop"))
        for xml_content, expected_action in (
            (
                "<function=click><parameter=x>500.5</parameter><parameter=y>300</parameter></function>",
                {"action": "click", "x": 500, "y": 300},
            ),
            (
                "<function=click><parameter=x>[500, 300]</parameter></function>",
                {"action": "click", "x": 500, "y": 300},
            ),
            (
                "<function=click><parameter=x>[500, 300]</parameter><parameter=y>300</parameter></function>",
                {"action": "click", "x": 500, "y": 300},
            ),
        ):
            with self.subTest(xml_content=xml_content):
                actions = await self.stream_actions(
                    event({"content": xml_content}, "stop")
                )
                self.assertEqual(actions, [expected_action])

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
                        patch.object(
                            executor_model, "EXECUTOR_PARAMETERS", {name: fields}
                        ),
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

    async def test_thinking_does_not_dispatch_xml_before_the_action(self) -> None:
        """A complete XML example could displace the real XML or native call."""
        example = "<function=key><parameter=key>ArrowLeft</parameter></function>"
        start = event({"content": "<thi"}) + event({"content": "nk>" + example})
        with self.assertRaisesRegex(ValueError, "no tool call"):
            await self.stream_actions(start + "data: [DONE]\n\n")

        end = event({"content": "</thi"}) + event({"content": "nk>"})
        xml = "<function=key><parameter=key>ArrowRight</parameter></function>"
        call = {
            "index": 0,
            "id": "a",
            "function": {"name": "key", "arguments": '{"key":"ArrowRight"}'},
        }
        for action in (event({"content": xml}), event({"tool_calls": [call]})):
            with self.subTest(action=action):
                actions = await self.stream_actions(
                    start + end + action + "data: [DONE]\n\n"
                )
                self.assertEqual(actions, [{"action": "key", "key": "ArrowRight"}])

    def test_key_enter_in_any_case_is_the_enter_action(self) -> None:
        for key in ("Enter", "enter", "ENTER", " Return ", "NumpadEnter"):
            with self.subTest(key=key):
                self.assertEqual(tool_action("key", {"key": key}), {"action": "enter"})
        for key in ("Escape", "Shift+Return"):
            self.assertEqual(
                tool_action("key", {"key": key}), {"action": "key", "key": key}
            )

    async def test_unicode_separator_in_streamed_tool_arguments(self) -> None:
        """A paragraph separator in the text to type used to cut the JSON event short."""
        text = "one\u2029two"
        arguments = json.dumps({"text": text}, ensure_ascii=False)
        function = {"name": "type", "arguments": arguments}
        call = {"index": 0, "id": "a", "function": function}
        stream = event({"tool_calls": [call]}, "tool_calls").rstrip("\n")
        actions = await self.stream_actions(stream)
        self.assertEqual(actions, [{"action": "type", "text": text}])

    async def test_the_first_choice_can_arrive_after_an_alternative(self) -> None:
        """The executor lost a valid tool call when its choice came second in a chunk."""
        choices = [
            {
                "index": index,
                "delta": {
                    "content": f"<function=key><parameter=key>{name}</parameter></function>"
                },
            }
            for index, name in ((1, "Enter"), (0, "ArrowLeft"))
        ]
        stream = f"data: {json.dumps({'choices': choices})}\n\n"
        self.assertEqual(
            await self.stream_actions(stream), [{"action": "key", "key": "ArrowLeft"}]
        )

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

    async def run_form_tools(self, page: AsyncMock, calls: str) -> None:
        page.evaluate.return_value = ["", False, False]
        page.frames = []
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), AsyncMock(), AsyncMock()
        )
        agent.may_act.set()
        streams = iter(
            [
                event({"content": calls}, "stop"),
                event({"content": "<function=ignore></function>"}, "stop"),
            ]
        )
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, text=next(streams))
        )
        with (
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", False),
            patched("executor", "SETTLE_S", 0),
            patch.object(agent, "screenshot", side_effect=[b"one", b"two"]),
            patched("executor", "looks_same", return_value=False),
        ):
            async with httpx.AsyncClient(transport=transport) as client:
                agent.http = client
                await agent.run("Submit the form")

    async def test_type_result_controls_the_next_key(self) -> None:
        """Spaces in tool arguments could hide a failure or make successful typing look like one."""
        for text, fails in (("A   B", True), ("A   FAILED: B", False)):
            with self.subTest(text=text):
                page = unfocused_page()
                if fails:
                    page.keyboard.type.side_effect = executor.PlaywrightError("Blocked")
                else:
                    pass
                calls = (
                    f"<function=type><parameter=text>{text}</parameter></function>"
                    "<function=key><parameter=key>Enter</parameter></function>"
                )
                await self.run_form_tools(page, calls)
                page.keyboard.type.assert_awaited_once_with(text)
                keys = [call.args[0] for call in page.keyboard.press.await_args_list]
                self.assertEqual(keys.count("Enter"), 0 if fails else 1)

    async def test_return_ends_the_tool_batch_before_a_second_key(self) -> None:
        """The next key could reach a different page after Return submitted a form."""
        page = unfocused_page()
        calls = "".join(
            f"<function=key><parameter=key>{name}</parameter></function>"
            for name in ("Return", "ArrowLeft")
        )
        await self.run_form_tools(page, calls)
        page.keyboard.press.assert_awaited_once_with("Enter")

    async def test_native_action_reports_final_usage(self) -> None:
        """A server can report token counts only after the last tool call."""
        page, emit = unfocused_page(), AsyncMock()
        agent = Executor(
            "https://example.org/v1", "test", Tabs([page]), emit, AsyncMock()
        )
        agent.may_act.set()
        key = {"name": "key", "arguments": '{"key":"ArrowLeft"}'}
        answer = {"name": "answer", "arguments": '{"content":"finished"}'}
        usage = {
            "prompt_tokens": 1500,
            "prompt_tokens_details": {"cached_tokens": 1408},
        }
        trailer = json.dumps({"choices": [], "usage": usage})
        streams = iter(
            [
                event({"tool_calls": [{"index": 0, "id": "a", "function": key}]})
                + event({}, "tool_calls")
                + f"data: {trailer}\n\ndata: [DONE]\n\n",
                event(
                    {"tool_calls": [{"index": 0, "id": "b", "function": answer}]},
                    "stop",
                ),
            ]
        )

        def respond(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=next(streams))

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", False),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=[b"one", b"two"]),
            patched("executor", "looks_same", return_value=False),
        ):
            self.assertEqual(await agent.run("Move left"), "finished")
        page.keyboard.press.assert_awaited_once_with("ArrowLeft")
        actions = [
            call.args[0]
            for call in emit.await_args_list
            if call.args[0]["type"] == "action"
        ]
        self.assertEqual(
            [(action["prompt_tokens"], action["cached_tokens"]) for action in actions],
            [(1500, 1408)],
        )

    async def test_tool_call_after_done_does_not_wait_for_http_close(self) -> None:
        """A stalled connection delayed dispatch of a complete tool call."""
        reading_tail = asyncio.Event()

        async def stalled() -> AsyncIterator[bytes]:
            call = {
                "index": 0,
                "id": "a",
                "function": {"name": "key", "arguments": '{"key":"Enter"}'},
            }
            yield event({"tool_calls": [call]}).encode() + b"data: [DONE]\n\n"
            reading_tail.set()
            await asyncio.Event().wait()

        actions = await self.stream_actions(stalled())
        self.assertEqual(actions, [{"action": "enter"}])
        self.assertFalse(reading_tail.is_set())

    async def test_refusal_discards_pending_tools(self) -> None:
        """A refusal could still submit a form through a buffered native call or an XML call."""
        call = {
            "index": 0,
            "id": "a",
            "function": {"name": "key", "arguments": '{"key":"Enter"}'},
        }
        xml = "<function=key><parameter=key>Enter</parameter></function>"
        for stream in (
            event({"tool_calls": [call]}) + event({"refusal": "No"}, "stop"),
            event({"content": xml}, "refusal"),
        ):
            with self.subTest(stream=stream):
                self.assertEqual(await self.stream_actions(stream), [])

    async def assert_first_call_rejected(
        self, stream: str, failure: type[ValueError]
    ) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, text=stream)
        )
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([unfocused_page()]),
            AsyncMock(),
            AsyncMock(),
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with self.assertRaises(failure):
                await anext(agent.ask_tools_model(client, "test", "", "image"))

    async def test_rejected_xml_call_does_not_press_enter(self) -> None:
        """The final chunk could submit a form even when the server marked the reply as filtered or incomplete."""
        prefix = event({"content": "<function=key><parameter=key>Enter</parameter>"})
        for finish_reason, failure in (
            ("content_filter", executor_model.FilteredReply),
            ("abort", executor_model.BrokenReply),
            ("error", executor_model.BrokenReply),
            ("length", executor_model.BrokenReply),
        ):
            with self.subTest(finish_reason=finish_reason):
                stream = prefix + event({"content": "</function>"}, finish_reason)
                await self.assert_first_call_rejected(stream, failure)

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
        error = (
            'data:{"error":{"message":"server error","code":500}}\n\ndata:[DONE]\n\n'
        )
        for tail in (
            "",
            event({}, "length"),
            error,
            event({}, "stop") + error,
            event({"tool_calls": [partial]}) + "data: [DONE]\n\n",
        ):
            with self.subTest(tail=tail):
                await self.assert_first_call_rejected(first + tail, ValueError)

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
        with patch.object(executor_model, "CALLS_PER_STEP", 1):
            actions = await self.stream_actions(
                event({"tool_calls": calls}, "tool_calls")
            )
        self.assertEqual(actions, [{"action": "key", "key": "ArrowLeft"}])

    async def test_interleaved_calls_and_history(self) -> None:
        """Split arguments used to be dropped, and each result needs the matching call ID."""
        page = unfocused_page()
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
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", False),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=[b"first", b"second"]),
            patched("executor", "looks_same", return_value=False),
        ):
            result = await agent.run("Edit the field")
        self.assertEqual(result, "finished")
        page.keyboard.insert_text.assert_awaited_once_with("a\nb")
        page.keyboard.press.assert_awaited_with("ArrowLeft")

    async def test_tool_history_follows_parameter_order(self) -> None:
        """Reordered arguments put the option before its coordinates and the duration before its key in history."""
        function = {
            "name": "select",
            "arguments": '{"option":"自然科学","y":600,"x":"200"}',
        }
        call = {"index": 0, "id": "books", "type": "function", "function": function}
        hold = "<function=hold><parameter=ms>250</parameter><parameter=key>ArrowRight</parameter></function>"
        for model in ("test", "deepseek-flash"):
            agent = Executor(
                "https://example.org/v1",
                model,
                Tabs([unfocused_page()]),
                AsyncMock(),
                AsyncMock(),
            )
            for stream, expected in (
                (
                    event({"tool_calls": [call]}, "tool_calls"),
                    "select 200 600 自然科学",
                ),
                (event({"content": hold}, "stop"), "hold ArrowRight 250"),
            ):
                transport = httpx.MockTransport(
                    lambda request: httpx.Response(200, text=stream)
                )
                with self.subTest(model=model, expected=expected):
                    async with httpx.AsyncClient(transport=transport) as client:
                        lines = [
                            agent.tool_line(action, assembled)
                            async for action, assembled in agent.ask_tools_model(
                                client, "test", "", "image"
                            )
                        ]
                    self.assertEqual(lines, [expected])

    async def test_retry_keeps_completed_tool_turns(self) -> None:
        """A rate-limited request displaced an earlier action and left a stale observation in the retry."""
        page = unfocused_page()
        agent = Executor(
            "https://example.org/v1",
            "test",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(),
            reasoning="low",
        )
        agent.may_act.set()
        key = {"name": "key", "arguments": '{"key":"ArrowLeft"}'}
        answer = {"name": "answer", "arguments": '{"content":"finished"}'}
        first = event(
            {
                "reasoning_content": "Left first.",
                "tool_calls": [{"index": 0, "id": "a", "function": key}],
            },
            "tool_calls",
        )
        last = event(
            {"tool_calls": [{"index": 0, "id": "b", "function": answer}]}, "stop"
        )

        class Interrupted(httpx.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                xml = "<function=key><parameter=key>ArrowRight</parameter></function>"
                yield event({"content": xml}).encode()
                raise httpx.RemoteProtocolError("stream lost after the key")

        replies = iter(
            (
                httpx.Response(200, text=first),
                httpx.Response(200, stream=Interrupted()),
                httpx.Response(429),
                httpx.Response(200, text=last),
            )
        )
        sent: list[bytes] = []

        def respond(request: httpx.Request) -> httpx.Response:
            sent.append(request.content)
            return next(replies)

        with (
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", False),
            patched("executor", "LOST_REPLY_WAITS_S", (0, 0, 0)),
            patched("executor", "KEPT_TURNS", 3),
            patched("executor", "looks_same", return_value=False),
            patch.object(
                agent, "screenshot", side_effect=[b"one", b"two", b"old", b"new"]
            ),
            patch.object(
                agent.tabs,
                "describe_for_executor",
                side_effect=["one", "two", "stale tab", "fresh tab"],
            ),
        ):
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(respond)
            ) as client:
                agent.http = client
                self.assertEqual(await agent.run("Move left then right"), "finished")
        self.assertEqual(
            [item.args[0] for item in page.keyboard.press.await_args_list],
            ["ArrowLeft", "ArrowRight"],
        )
        messages = json.loads(sent[-1])["messages"]
        self.assertEqual(messages[:-1], json.loads(sent[-2])["messages"][:-1])
        results = [m for m in messages if m["role"] == "tool"]
        self.assertEqual(len(results), 2)
        first_call = next(m for m in messages if m.get("tool_calls"))
        self.assertEqual(first_call["tool_calls"][0]["id"], results[0]["tool_call_id"])
        self.assertEqual(first_call["reasoning_content"], "Left first.")
        self.assertEqual(results[0]["tool_call_id"], "a")
        self.assertIn("ArrowLeft", results[0]["content"])
        self.assertIn("ArrowRight", results[1]["content"])
        self.assertNotIn(b"stale tab", sent[-1])
        self.assertIn(b"fresh tab", sent[-1])
        images = [
            chunk["image_url"]["url"]
            for message in messages
            if isinstance(message["content"], list)
            for chunk in message["content"]
            if chunk["type"] == "image_url"
        ]
        self.assertEqual(images, [executor_requests.data_url(b"new")])

    async def test_fast_tab_switch_rejects_out_of_range_indices(self) -> None:
        gateway = Gateway()
        pages = [AsyncMock(), AsyncMock()]
        gateway.tabs = Tabs(pages)
        gateway.task_target = (None, None)
        gateway.executor = MagicMock()
        gateway.executor.allowed = AsyncMock(return_value=True)
        gateway.on_executor_event = AsyncMock()
        gateway.broadcast = AsyncMock()
        try:
            with patched("session", "MACOS", False):
                for index in (0, 3, -1):
                    with self.subTest(index=index):
                        with self.assertRaisesRegex(ValueError, "no tab"):
                            await gateway.fast(
                                {"action": "switch_tab", "index": index}, 0
                            )
                        self.assertEqual(gateway.tabs.index, 0)
                        self.assertEqual(
                            gateway.broadcast.await_args.args[0]["status"], "failed"
                        )
                        for page in pages:
                            page.bring_to_front.assert_not_awaited()
                await gateway.fast({"action": "switch_tab", "index": 2}, 0)
                self.assertEqual(gateway.tabs.index, 1)
                pages[1].bring_to_front.assert_awaited_once()
        finally:
            await gateway.http.aclose()

    async def test_only_a_slow_mac_app_ends_a_fast_action_without_an_error(
        self,
    ) -> None:
        for action, is_error in (
            ({"action": "open_app", "name": "Big Game"}, False),
            ({"action": "type_text", "text": "hello"}, True),
        ):
            with self.subTest(action=action["action"]):
                gateway = Gateway()
                page = unfocused_page()
                page.act.side_effect = checks.Unanswered("still busy")
                gateway.tabs = Tabs([page])
                gateway.task_target = (None, object())
                gateway.executor = MagicMock()
                gateway.executor.allowed = AsyncMock(return_value=True)
                gateway.executor.stopped.is_set.return_value = False
                gateway.on_executor_event = AsyncMock()
                gateway.broadcast = AsyncMock()
                try:
                    with (
                        patched("session", "MACOS", True),
                        patched("session", "CLIENT", False),
                    ):
                        if is_error:
                            with self.assertRaises(checks.Unanswered):
                                await gateway.fast(action, 0)
                        else:
                            await gateway.fast(action, 0)
                    last = gateway.broadcast.await_args.args[0]
                    if is_error:
                        self.assertEqual(last["type"], "action")
                        self.assertEqual(last["status"], "uncertain")
                    else:
                        event = gateway.on_executor_event.await_args.args[0]
                        self.assertEqual(event["status"], "uncertain")
                        self.assertEqual(last["type"], "done")
                    page.act.assert_awaited_once()
                finally:
                    await gateway.http.aclose()

    async def test_an_app_opens_although_another_window_came_to_the_front(
        self,
    ) -> None:
        """ "Open the clock" said while the calculator was opening was cancelled, as the calculator came to the front."""
        for action, is_cancelled in (
            ({"action": "open_app", "name": "Clock"}, False),
            ({"action": "set_system_mute", "state": "muted"}, False),
            ({"action": "press_key", "key": "Enter"}, True),
        ):
            with self.subTest(action=action["action"]):
                gateway = Gateway()
                page = MagicMock()
                page.act = AsyncMock()
                page.page_ready = AsyncMock(return_value=False)
                page.action_hits = AsyncMock(return_value=())
                page.foreground.return_value = "calculator"
                page.security_switch.return_value = None
                page.set_system_mute = lambda muted: muted
                gateway.tabs = Tabs([page])
                gateway.task_target = ("finder", None)
                gateway.executor = agent = executor.Executor(
                    "", "local", gateway.tabs, AsyncMock(), AsyncMock(return_value=True)
                )
                agent.may_act.set()
                agent.is_risky = AsyncMock(return_value=False)
                gateway.on_executor_event = AsyncMock()
                gateway.broadcast = AsyncMock()
                try:
                    with (
                        patched("session", "MACOS", True),
                        patched("session", "DESKTOP", True),
                        patched("session", "CLIENT", False),
                        patched("executor", "MACOS", True),
                        patched("executor", "DESKTOP", True),
                    ):
                        if is_cancelled:
                            with self.assertRaisesRegex(PlaywrightError, "Foreground"):
                                await gateway.fast(action, 0)
                            page.act.assert_not_awaited()
                        else:
                            self.assertTrue(await gateway.fast(action, 0))
                finally:
                    await gateway.http.aclose()

    async def test_manage_desktop_routes_only_one_valid_operation(self) -> None:
        for operation, desktop, rest, expected in (
            ("switch", "2", "", {"action": "switch_desktop", "desktop": "2"}),
            (
                "switch",
                "previous",
                "",
                {"action": "switch_desktop", "desktop": "previous"},
            ),
            (
                "delete",
                "current",
                "",
                {"action": "delete_desktop", "desktop": "current"},
            ),
            ("delete", "3", "", {"action": "delete_desktop", "desktop": "3"}),
            ("create", "", "切换过去，然后打开 VS Code", {"action": "look"}),
            ("delete", "2", "then open Notes", {"action": "look"}),
            ("delete", "", "", None),
            ("delete", "next", "", None),
            ("switch", "0", "", None),
            ("create", "2", "", None),
            ("unknown", "1", "", None),
        ):
            function = {
                "name": "manage_desktop",
                "arguments": {"operation": operation, "desktop": desktop, "rest": rest},
            }
            message = {"tool_calls": [{"function": function}]}
            response = httpx.Response(200, json={"choices": [{"message": message}]})
            with (
                self.subTest(operation=operation, desktop=desktop, rest=rest),
                patch.multiple(router, DESKTOP=True, MACOS=True, CLIENT=False),
                patch.object(router.sys, "platform", "darwin"),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(lambda request: response)
                ) as client:
                    request = route_request(
                        client,
                        "https://example.org/v1",
                        "test",
                        "Manage a desktop",
                        [],
                        "",
                        "",
                    )
                    if expected is None:
                        with self.assertRaises(ValueError):
                            await request
                    else:
                        self.assertEqual(await request, expected)

    async def test_create_desktop_routes_to_the_target_display(self) -> None:
        gateway = Gateway()
        page = unfocused_page()
        page.manage_desktop.return_value = True
        gateway.bar = MagicMock(display_id=9)
        page.desktop_display = MagicMock(side_effect=lambda display: display)
        gateway.tabs = Tabs([page])
        gateway.task_target = (MagicMock(display_id=7), object())
        gateway.executor = MagicMock()
        gateway.executor.allowed = AsyncMock(return_value=True)
        gateway.on_executor_event = AsyncMock()
        gateway.broadcast = AsyncMock()
        gateway.task_text = "帮我创建一个新的桌面"
        function = {
            "name": "manage_desktop",
            "arguments": {"operation": "create", "desktop": "", "rest": ""},
        }
        message = {"tool_calls": [{"function": function}]}
        response = httpx.Response(200, json={"choices": [{"message": message}]})
        try:
            with (
                patch.multiple(router, DESKTOP=True, MACOS=True, CLIENT=False),
                patch.object(router.sys, "platform", "darwin"),
                patched("session", "MACOS", True),
                patched("session", "CLIENT", False),
            ):
                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(lambda request: response)
                ) as client:
                    action = await route_request(
                        client,
                        "https://example.org/v1",
                        "test",
                        gateway.task_text,
                        [],
                        "",
                        "",
                    )
                await gateway.fast(action, 0)
        finally:
            await gateway.http.aclose()
        page.manage_desktop.assert_awaited_once_with(
            9,
            {"action": "create_desktop"},
            None,
            gateway.executor.may_act,
            gateway.executor.stopped,
        )
        page.act.assert_not_awaited()
        self.assertEqual(
            gateway.broadcast.await_args.args[0]["answer"], "已新建一个桌面。"
        )

    async def test_delete_desktop_requires_confirmation_and_honors_decline(
        self,
    ) -> None:
        gateway = Gateway()
        page = unfocused_page()
        gateway.tabs = Tabs([page])
        gateway.bar = MagicMock(display_id=9)
        gateway.task_target = (MagicMock(display_id=7), object())
        page.desktop_display = MagicMock(return_value=9)
        page.desktop_spaces = MagicMock()
        page.desktop_spaces.return_value.resolve.return_value = 2
        gateway.executor = MagicMock()
        gateway.executor.allowed = AsyncMock(return_value=False)
        gateway.on_executor_event = AsyncMock()
        try:
            with patched("session", "MACOS", True), patched("session", "CLIENT", False):
                await gateway.fast(
                    {"action": "delete_desktop", "desktop": "current"}, 0
                )
            prompt = gateway.executor.allowed.await_args.args[0]
            self.assertEqual(prompt, {"action": "delete_desktop", "desktop": 2})
            self.assertTrue(await checks.PageChecks.is_risky(gateway.executor, prompt))
            page.manage_desktop.assert_not_awaited()
        finally:
            await gateway.http.aclose()

    async def test_volume_and_mute_change_the_sound_on_windows_and_macos(self) -> None:
        for action, answer in (
            ({"action": "set_system_volume", "percent": 75}, "System volume is 75%."),
            (
                {"action": "adjust_system_volume", "percent": -5},
                "System volume is 35%.",
            ),
            ({"action": "set_system_mute", "state": "muted"}, "System audio is muted."),
        ):
            for macos in (False, True):
                with self.subTest(action=action["action"], macos=macos):
                    gateway = Gateway()
                    page = unfocused_page()
                    page.set_system_volume = lambda percent, relative: (
                        40 + percent if relative else percent
                    )
                    page.set_system_mute = lambda muted: muted
                    gateway.tabs = Tabs([page])
                    gateway.task_target = (None, object())
                    gateway.executor = MagicMock()
                    gateway.executor.allowed = AsyncMock(return_value=True)
                    gateway.executor.stopped.is_set.return_value = False
                    gateway.on_executor_event = AsyncMock()
                    gateway.broadcast = AsyncMock()
                    try:
                        with (
                            patched("session", "MACOS", macos),
                            patched("session", "CLIENT", False),
                        ):
                            await gateway.fast(action, 0)
                    finally:
                        await gateway.http.aclose()
                    done = gateway.broadcast.await_args.args[0]
                    self.assertEqual(done["answer"], answer)
                    page.act.assert_not_awaited()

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
                    (
                        "Press the left arrow key.",
                        {"action": "press_key", "key": "ArrowLeft"},
                    ),
                    (
                        "Please press right arrow.",
                        {"action": "press_key", "key": "ArrowRight"},
                    ),
                    ("Press arrow up", {"action": "press_key", "key": "ArrowUp"}),
                    (
                        "Press the down arrow!",
                        {"action": "press_key", "key": "ArrowDown"},
                    ),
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
                    "Open Safari and search SGLang",
                    "Press the left arrow key twice.",
                    "Do not press the left arrow key.",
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
                self.assertEqual(len(http_requests), 3)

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
        page = unfocused_page()
        shot = io.BytesIO()
        Image.new("RGB", (128, 80)).save(shot, "JPEG")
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
            patched("executor", "DESKTOP", False),
            patch.object(executor_browser, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", return_value=shot.getvalue()),
            patched("executor", "looks_same", return_value=False),
        ):
            result = await agent.run("Move Lunch")

        self.assertEqual(result, "moved")
        self.assertFalse(executor_actions.is_command("drag the slider to the right"))
        self.assertEqual(
            executor_actions.parse_action("drag 250 500 500 250 Lunch"),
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
            executor_actions.parse_action("drag #3 to 700 300 Move card"),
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

    async def test_tools_record_reasoning_and_xml_text_only_when_requested(
        self,
    ) -> None:
        """The step record missed both stages even when the executor read the XML answer."""
        stream = event({"reasoning_content": "A"}) + event(
            {
                "content": "<function=answer><parameter=content>green</parameter></function>"
            },
            "stop",
        )
        emit = AsyncMock()
        executor_requests.start_turn(emit, "colors")
        with patch.dict(os.environ, SGLIVE_STEP_TIMING="0"):
            await self.stream_actions(stream)
        with patch.dict(os.environ, SGLIVE_STEP_TIMING="1"):
            await self.stream_actions(stream)
            answer = {"name": "answer", "arguments": '{"content":"green"}'}
            tool = {"index": 0, "id": "a", "function": answer}
            alternative = {"index": 1, "delta": {"reasoning": "B", "content": "red"}}
            await self.stream_actions(
                f"data: {json.dumps({'choices': [alternative]})}\n\n"
                + event({"tool_calls": [tool]}, "tool_calls")
            )
        previous, measured, structured = [call.args[0] for call in emit.await_args_list]
        self.assertIsNone(previous["first_text_ms"])
        self.assertNotIn("first_reasoning_ms", previous)
        self.assertLessEqual(measured["first_chunk_ms"], measured["first_reasoning_ms"])
        self.assertLessEqual(measured["first_reasoning_ms"], measured["first_text_ms"])
        self.assertLessEqual(measured["first_text_ms"], measured["elapsed_ms"])
        self.assertIsNone(structured["first_text_ms"])
        self.assertNotIn("first_reasoning_ms", structured)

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

        test_gateway = Gateway()
        await test_gateway.http.aclose()
        test_gateway.http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(test_gateway.http.aclose)
        page = unfocused_page()
        page.screenshot.return_value = b"frame"
        test_gateway.tabs = Tabs([page])
        test_gateway.broadcast = AsyncMock()

        async def run_look(prompt: str) -> str | None:
            await test_gateway.begin_task(prompt, None, vision=True)
            assert test_gateway.executor is not None
            return await test_gateway.executor.run(prompt)

        with patched("executor", "DESKTOP", False):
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
        browser_gateway = Gateway()
        browser_gateway.broadcast = AsyncMock()
        playwright_driver = AsyncMock()
        browser = AsyncMock()
        context = AsyncMock(on=MagicMock())
        browser_page = AsyncMock(on=MagicMock())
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
            patched("session", "DESKTOP", False),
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

    async def test_tools_pixel_mode_updates_prompt_schema_and_converts_once(
        self,
    ) -> None:
        """Opt-in pixel mode prompts and declares frame-sized pixel ranges, converting once to 0-1000."""
        seen_bodies = []
        replies = iter(
            (
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "click",
                                    "arguments": '{"x":57,"y":70}',
                                },
                            }
                        ]
                    },
                    "tool_calls",
                ),
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c2",
                                "type": "function",
                                "function": {
                                    "name": "drag",
                                    "arguments": '{"x":1220,"y":700,"to_x":640,"to_y":360}',
                                },
                            }
                        ]
                    },
                    "tool_calls",
                ),
                event(
                    {
                        "content": "<function=click><parameter=x>1224</parameter><parameter=y>103</parameter></function>"
                    },
                    "stop",
                ),
            )
        )

        def respond(request: httpx.Request) -> httpx.Response:
            seen_bodies.append(json.loads(request.content))
            return httpx.Response(200, text=next(replies) + "data: [DONE]\n\n")

        agent = Executor(
            "https://example.org/v1",
            "deepseek-flash",
            Tabs([unfocused_page()]),
            AsyncMock(),
            AsyncMock(),
        )
        agent.image_size = (1280, 720)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            first = [
                a async for a, _ in agent.ask_tools_model(client, "GitHub", "", "img")
            ]
            # Switch display size on the second step and ensure prompt + tool schemas update.
            agent.image_size = (1280, 800)
            second = [
                a async for a, _ in agent.ask_tools_model(client, "Drag", "", "img")
            ]
            agent.messages.clear()
            agent.image_size = (1280, 720)
            third = [
                a async for a, _ in agent.ask_tools_model(client, "Apps", "", "img")
            ]

        self.assertEqual(first, [{"action": "click", "x": 45, "y": 97}])
        self.assertEqual(
            second,
            [{"action": "drag", "x": 953.125, "y": 875, "to_x": 500, "to_y": 450}],
        )
        self.assertEqual(third, [{"action": "click", "x": 956, "y": 143}])

        # First request: 1280x720 prompt and schema.
        self.assertIn("1280x720", seen_bodies[0]["messages"][0]["content"])
        self.assertIn("[0, 1279]", seen_bodies[0]["messages"][0]["content"])
        self.assertIn("[0, 719]", seen_bodies[0]["messages"][0]["content"])
        click_props = next(
            t["function"]["parameters"]["properties"]
            for t in seen_bodies[0]["tools"]
            if t["function"]["name"] == "click"
        )
        drag_props = next(
            t["function"]["parameters"]["properties"]
            for t in seen_bodies[0]["tools"]
            if t["function"]["name"] == "drag"
        )
        self.assertIn("[0, 1279]", click_props["x"]["description"])
        self.assertIn("[0, 719]", click_props["y"]["description"])
        self.assertIn("[0, 1279]", drag_props["to_x"]["description"])
        self.assertIn("[0, 719]", drag_props["to_y"]["description"])

        # Second request: updated to 1280x800 after display change.
        self.assertIn("1280x800", seen_bodies[1]["messages"][0]["content"])
        self.assertIn("[0, 799]", seen_bodies[1]["messages"][0]["content"])
        click_props_2 = next(
            t["function"]["parameters"]["properties"]
            for t in seen_bodies[1]["tools"]
            if t["function"]["name"] == "click"
        )
        self.assertIn("[0, 799]", click_props_2["y"]["description"])

        # Module-level default tools remain untouched on the 0-1000 grid.
        default_click = next(
            t["function"]["parameters"]["properties"]
            for t in prompts.TOOLS
            if t["function"]["name"] == "click"
        )
        self.assertIn("[0, 1000]", default_click["x"]["description"])
        self.assertIn("[0, 1000]", default_click["y"]["description"])

    async def test_tools_pixel_mode_dispatches_once_and_keeps_pixel_history(
        self,
    ) -> None:
        """Dispatched macOS clicks land on the bookmark row and tool feedback stays in pixels."""
        seen_messages = []
        dispatched: list[tuple[dict, tuple[float, float]]] = []
        replies = iter(
            (
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-bm",
                                "type": "function",
                                "function": {
                                    "name": "click",
                                    "arguments": '{"x":57,"y":70}',
                                },
                            }
                        ]
                    },
                    "tool_calls",
                ),
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-br",
                                "type": "function",
                                "function": {
                                    "name": "click",
                                    "arguments": '{"x":1220,"y":700,"element":"Customize Chrome"}',
                                },
                            },
                            {
                                "index": 1,
                                "id": "call-drag",
                                "type": "function",
                                "function": {
                                    "name": "drag",
                                    "arguments": '{"element":"Reading list","to_y":420,"x":200,"to_x":750,"y":300}',
                                },
                            },
                        ]
                    },
                    "tool_calls",
                ),
                event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-done",
                                "type": "function",
                                "function": {
                                    "name": "answer",
                                    "arguments": '{"content":"done"}',
                                },
                            }
                        ]
                    },
                    "tool_calls",
                ),
            )
        )

        def respond(request: httpx.Request) -> httpx.Response:
            seen_messages.append(json.loads(request.content)["messages"])
            return httpx.Response(200, text=next(replies) + "data: [DONE]\n\n")

        # Secondary 1920x1080 display at x=1440 produces a 1280x720 screenshot.
        class FakeTarget:
            display_id = 2
            display = (1440.0, 0.0, 3360.0, 1080.0)
            size = (1920.0, 1080.0)
            image_size = (1280, 720)

            def point(self, x: int, y: int) -> tuple[float, float]:
                if not (0 <= x <= 1000 and 0 <= y <= 1000):
                    raise executor.PlaywrightError("Click outside the captured display")
                left, top, right, bottom = self.display
                width, height = self.size
                return min(right - 1, left + x * width / 1000), min(
                    bottom - 1, top + y * height / 1000
                )

            def image_point(self, point: tuple[float, float]) -> tuple[float, float]:
                left, top, _, _ = self.display
                width, height = self.size
                image_width, image_height = self.image_size
                return (
                    (point[0] - left) / width * image_width,
                    (point[1] - top) / height * image_height,
                )

        target = FakeTarget()
        page = unfocused_page()
        page.screen_stream = MagicMock(generation=0)
        page.observation = lambda target, permission, current: FakeObservation(
            page, target, permission
        )
        page.stop_capture = AsyncMock()
        page.foreground = MagicMock(return_value=target)
        page.page_ready = AsyncMock(return_value=False)
        page.focus = MagicMock(return_value=None)
        page.elements = AsyncMock(return_value=[])
        page.action_hits = AsyncMock(return_value=())
        page.same_hits = MagicMock(return_value=True)
        page.in_place = MagicMock(return_value=True)
        page.screenshot = AsyncMock(return_value=b"shot")
        page.title = AsyncMock(return_value="Google Chrome — New Tab")
        page.apps_on_other_screens = MagicMock(return_value=[])
        page.windows_on_screen = MagicMock(return_value="")
        page.buttons_within = MagicMock(return_value=[])
        page.security_switch = MagicMock(return_value=None)

        async def record_act(
            fence,
            action,
            entry,
            *,
            may_act,
            stopped,
            expected_hits=None,
            expected_text_focus=None,
            accept_rebuilt_field=False,
            listed_controls=None,
        ):
            desktop_point = fence.point(action["x"], action["y"])
            dispatched.append((action.copy(), fence.image_point(desktop_point)))
            return {"desktop_point": desktop_point}

        page.act = AsyncMock(side_effect=record_act)
        events = []
        agent = Executor(
            "https://example.org/v1",
            "deepseek-flash",
            Tabs([page]),
            AsyncMock(side_effect=events.append),
            AsyncMock(return_value=True),
        )
        agent.may_act.set()
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        # The browser schema loaded at import lacks the desktop's leading element field.
        desktop_fields = {
            name: {"element": "string", **executor_model.EXECUTOR_PARAMETERS[name]}
            for name in ("click", "drag")
        }
        with (
            patch.dict(executor_model.EXECUTOR_PARAMETERS, desktop_fields),
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", True),
            patched("executor", "MACOS", True),
            patch.object(executor_browser, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patched("executor", "looks_same", return_value=False),
            patch.object(checks, "changed_under", return_value=False),
        ):
            result = await agent.run(
                "Click GitHub then Customize Chrome and drag Reading list"
            )

        self.assertEqual(result, "done")
        self.assertEqual(len(dispatched), 3)
        # First click (57, 70) lands on the bookmarks row (y in 63..75), not y=50.4.
        self.assertEqual(dispatched[0][0], {"action": "click", "x": 45, "y": 97})
        self.assertAlmostEqual(dispatched[0][1][0], 57.6, places=1)
        self.assertAlmostEqual(dispatched[0][1][1], 69.84, places=2)
        self.assertTrue(63 <= dispatched[0][1][1] <= 75)
        # Second click (1220, 700) converts once instead of failing x > 1000.
        self.assertEqual(
            dispatched[1][0],
            {"action": "click", "x": 953, "y": 972, "element": "Customize Chrome"},
        )
        self.assertAlmostEqual(dispatched[1][1][0], 1219.84, places=2)
        self.assertAlmostEqual(dispatched[1][1][1], 699.84, places=2)
        # Tool result messages echo the pixel coordinates the model emitted.
        tool_messages = [m for m in seen_messages[1] if m["role"] == "tool"]
        self.assertIn("57 70", tool_messages[0]["content"])
        self.assertNotIn("45 97", tool_messages[0]["content"])
        results = {
            m["tool_call_id"]: m["content"]
            for m in seen_messages[2]
            if m["role"] == "tool"
        }
        self.assertEqual(
            results["call-br"].splitlines()[0], "click 1220 700 Customize Chrome   ok"
        )
        self.assertEqual(
            results["call-drag"].splitlines()[0],
            "drag 200 300 750 420 Reading list   ok",
        )

    async def test_deepseek_xml_tool_call_formats_pixel_history_and_validates_schema(
        self,
    ) -> None:
        """DeepSeek XML tool calls in tools style must pass the schema through tool_line."""
        page = unfocused_page()
        page.url = "https://example.org"
        page.title = AsyncMock(return_value="Example")
        page.evaluate = AsyncMock(return_value=["", False, False])
        screenshot_buffer = io.BytesIO()
        Image.new("RGB", (1280, 800), (255, 255, 255)).save(screenshot_buffer, "JPEG")
        screenshot_bytes = screenshot_buffer.getvalue()
        seen_messages: list[list[dict[str, JsonValue]]] = []
        xml_click = (
            "<function=click><parameter=x>640</parameter>"
            "<parameter=y>400</parameter></function>"
        )
        xml_done = "<function=answer><parameter=content>done</parameter></function>"
        replies = iter(
            (
                event({"content": xml_click}, "stop") + "data: [DONE]\n\n",
                event({"content": xml_done}, "stop") + "data: [DONE]\n\n",
            )
        )

        def respond(request: httpx.Request) -> httpx.Response:
            seen_messages.append(json.loads(request.content)["messages"])
            return httpx.Response(200, text=next(replies))

        agent = Executor(
            "https://example.org/v1",
            "deepseek-flash",
            Tabs([page]),
            AsyncMock(),
            AsyncMock(return_value=True),
        )
        agent.may_act.set()
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            patched_all("executor", STYLE="tools", NOTES=False),
            patched("executor", "DESKTOP", False),
            patch.object(executor_browser, "SETTLE_S", 0),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", return_value=screenshot_bytes),
            patched("executor", "looks_same", return_value=False),
            patch.object(checks, "changed_under", return_value=False),
        ):
            result = await agent.run("Click the center")

        self.assertEqual(result, "done")
        page.mouse.click.assert_awaited_once_with(640.0, 400.0)
        tool_messages = [m for m in seen_messages[1] if m["role"] == "tool"]
        self.assertIn("640 400", tool_messages[0]["content"])
        self.assertNotIn("500 500", tool_messages[0]["content"])
        with self.assertRaises(ValueError):
            agent.tool_line(
                {"action": "click", "x": 500, "y": 500},
                "<function=click><parameter=x>640</parameter></function>",
            )

    async def test_pixel_to_grid_preserves_out_of_bounds_coordinates(self) -> None:
        self.assertLess(executor_model.pixel_to_grid(-1, 2560), 0)
        self.assertGreater(executor_model.pixel_to_grid(2561, 2560), 1000)
        self.assertEqual(executor_model.pixel_to_grid(0, 1280), 0)
        self.assertEqual(executor_model.pixel_to_grid(1280, 1280), 1000)
        self.assertEqual(executor_model.pixel_to_grid(57, 1280), 45)
        self.assertEqual(executor_model.pixel_to_grid(70, 720), 97)
        for model in (
            "claude-sonnet-5-5",
            "deepseek-flash",
            "deepseek-ai/DeepSeek-V4",
            "kimi-k3.1-pro",
            "moonshotai/Kimi-K3",
        ):
            self.assertTrue(model_profile(model).pixel_coordinates)
        for model in ("Qwen/Qwen3.8-27B", "Hcompany/Holo4-27B", "test"):
            self.assertFalse(model_profile(model).pixel_coordinates)

        first = Image.new("RGB", (1280, 720), (255, 255, 255))
        second = first.copy()
        for x in range(50, 60):
            for y in range(65, 75):
                second.putpixel((x, y), (0, 0, 0))
        buf_a, buf_b = io.BytesIO(), io.BytesIO()
        first.save(buf_a, "PNG")
        second.save(buf_b, "PNG")
        sample_a = screen.ScreenSample(buf_a.getvalue())
        sample_b = screen.ScreenSample(buf_b.getvalue())
        self.assertEqual(
            screen.small_change(sample_a, sample_b, pixels=False), "39 90 to 46 104"
        )
        self.assertEqual(
            screen.small_change(sample_a, sample_b, pixels=True), "50 65 to 60 75"
        )

    async def test_deepseek_line_mode_uses_pixel_coordinates_by_default(self) -> None:
        bodies = []

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(
                200, text=event({"content": "click 57 70 GitHub\n"}, "stop")
            )

        agent = Executor(
            "https://example.org/v1",
            "deepseek-flash",
            Tabs([unfocused_page()]),
            AsyncMock(),
            AsyncMock(),
        )
        agent.image_size = (1280, 720)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            actions = [
                a async for a, _ in agent.ask_model(client, "GitHub", [], "", b"shot")
            ]
        self.assertEqual(
            actions, [{"action": "click", "x": 45, "y": 97, "element": "GitHub"}]
        )
        system = bodies[0]["messages"][0]["content"]
        self.assertIn("1280x720", system)
        self.assertNotIn(prompts.GRID_COORDS, system)
