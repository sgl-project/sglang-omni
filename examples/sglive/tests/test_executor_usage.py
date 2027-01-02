"""Check that every executor action reports the prompt and cached tokens of its request."""

import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
from gateway.executor.executor import Executor
from gateway.executor.tabs import Tabs
from patching import patched


def chunk(content: str, usage: dict | None = None) -> str:
    data = {"choices": [{"index": 0, "delta": {"content": content}}]}
    if usage:
        data["usage"] = usage
    return "data: " + json.dumps(data) + "\n\n"


class ExecutorUsageTest(unittest.IsolatedAsyncioTestCase):
    async def test_action_reports_cached_tokens_after_early_stop(self) -> None:
        """Usage only arrived after the last chunk, which an early stop never reads."""
        page = AsyncMock(url="http://site/")
        # The focus check sees no change while the reply streams.
        page.evaluate_handle.return_value.evaluate.return_value = False
        page.evaluate.side_effect = lambda script, *args: (
            None if script.startswith("([x,y,") else ["", False, False]
        )
        emit = AsyncMock()
        agent = Executor(
            "http://127.0.0.1:30000/v1", "test", Tabs([page]), emit, AsyncMock()
        )
        agent.may_act.set()
        usage = {
            "prompt_tokens": 1500,
            "prompt_tokens_details": {"cached_tokens": 1408},
        }
        bodies, streams = [], iter(
            [
                chunk("enter\n", usage) + chunk("click 1 2 Never\n", usage),
                chunk("done finished\n") + "data: [DONE]\n\n",
            ]
        )

        def respond(request: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(request.content))
            return httpx.Response(200, text=next(streams))

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with (
            patched("executor", "STYLE", "line"),
            patched("executor", "DESKTOP", False),
            patched("executor", "DRAFT_STEPS", False),
            patch.object(httpx, "AsyncClient", return_value=client),
            patch.object(agent, "screenshot", side_effect=[b"one", b"two"]),
            patched("executor", "looks_same", return_value=False),
        ):
            await agent.run("Submit the form")
        self.assertEqual(
            bodies[0]["stream_options"],
            {"include_usage": True, "continuous_usage_stats": True},
        )
        action = next(
            call.args[0]
            for call in emit.await_args_list
            if call.args[0]["type"] == "action"
        )
        self.assertEqual(
            (action["prompt_tokens"], action["cached_tokens"]), (1500, 1408)
        )


if __name__ == "__main__":
    unittest.main()
