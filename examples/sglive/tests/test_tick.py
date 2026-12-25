"""Exercise the tick policy's request layout, decision parsing and streamed actions without a model server."""

import json
import unittest
from unittest.mock import AsyncMock

import httpx
from gateway.executor.tick_executor import gated
from gateway.tick import TickConfig, TickPolicy, decision, messages, system_prompt


def stream(text: str, step: int = 3) -> str:
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": text[i : i + step]}}]}
        for i in range(0, len(text), step)
    ]
    chunks.append(
        {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 20}}
    )
    return (
        "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        + "data: [DONE]\n\n"
    )


class DecisionTest(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(decision("WAIT"), ("wait", None))
        self.assertEqual(decision('{"action": "wait"}'), ("wait", None))
        self.assertEqual(
            decision('{"action": "COMPLETE"}'), ("done", {"action": "COMPLETE"})
        )
        self.assertEqual(
            decision('{"action": "ABORT"}'), ("done", {"action": "COMPLETE"})
        )
        self.assertEqual(decision("click the box"), ("invalid", None))
        self.assertEqual(decision('{"action": "FLY"}'), ("invalid", None))

    def test_actions(self):
        self.assertEqual(
            decision('{"action": "TAP", "point": [120, 640]}'),
            ("act", {"action": "CLICK", "point": [120, 640]}),
        )
        # note (luojiaxuan): fields keep the event log's order whatever order the policy wrote them in.
        self.assertEqual(
            decision(
                '{"clear": true, "value": "482913", "point": [500, 230], "action": "TYPE"}'
            ),
            (
                "act",
                {
                    "action": "TYPE",
                    "point": [500, 230],
                    "value": "482913",
                    "clear": True,
                },
            ),
        )
        self.assertEqual(
            decision('{"action": "TYPE", "clear": false}'),
            ("act", {"action": "TYPE", "value": ""}),
        )
        self.assertEqual(
            decision('{"action": "SLIDE", "start": [500, 800], "end": [500, 200]}'),
            ("act", {"action": "SWIPE", "point1": [500, 800], "point2": [500, 200]}),
        )
        self.assertEqual(
            decision('then {"action": "ENTER"} trailing'), ("act", {"action": "ENTER"})
        )
        self.assertEqual(
            decision('{"action": "CLICK", "point": ["a", 3]}'), ("invalid", None)
        )

    def test_gate_actions(self):
        self.assertEqual(
            gated({"action": "CLICK", "point": [10, 20]}),
            {"action": "click", "x": 10, "y": 20},
        )
        self.assertEqual(
            gated({"action": "TYPE", "value": "hi"}), {"action": "type", "text": "hi"}
        )
        self.assertEqual(gated({"action": "ENTER"}), {"action": "enter"})


class MessagesTest(unittest.TestCase):
    def test_layout(self):
        system = system_prompt(TickConfig())
        self.assertIn("每 0.2 秒采样一帧", system)
        self.assertIn("最近 4 帧", system)
        chat = messages(
            system, "Verify", ["t=1.0s 备忘：等验证码"], [(0.8, "a"), (1.0, "b")], 1.0
        )
        content = chat[1]["content"]
        self.assertEqual(
            content[0]["text"], "[任务]\nVerify\n\n[事件记录]\nt=1.0s 备忘：等验证码"
        )
        self.assertEqual(
            [part.get("text") or part["image_url"]["url"] for part in content[1:]],
            ["t=0.8s", "a", "t=1.0s", "b", "现在 t=1.0s。"],
        )
        self.assertEqual(
            messages(system, "Verify", [], [], 0.0)[1]["content"][0]["text"],
            "[任务]\nVerify\n\n[事件记录]\n（无）",
        )


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def play(self, reply: str, gate=None):
        policy = TickPolicy("https://example.org/v1", "test")
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, text=reply)
            )
        )
        phone = AsyncMock()
        times = iter([1.0, 1.3, 1.6, 1.9])
        episode = policy.episode(
            AsyncMock(),
            "Verify",
            phone=phone,
            clock=AsyncMock(side_effect=lambda: next(times)),
            gate=gate,
            client=client,
        )
        done = await episode.decide(5, [(1.0, "data:image/jpeg;base64,")], [None], 1.0)
        await client.aclose()
        return done, episode, phone

    async def test_action_before_memo(self):
        done, episode, phone = await self.play(
            stream(
                '<ANSWER>{"action": "CLICK", "point": [500, 300]}</ANSWER>\n<MEMO>点了输入框</MEMO>'
            )
        )
        self.assertFalse(done)
        phone.run.assert_awaited_once_with({"action": "CLICK", "point": [500, 300]})
        self.assertEqual(
            episode.log,
            [
                't=1.0s 动作：{"action": "CLICK", "point": [500, 300]}',
                "t=1.0s 备忘：点了输入框",
            ],
        )
        rec = episode.requests[0]
        self.assertEqual((rec["kind"], rec["prompt_tokens"]), ("act", 900))
        self.assertLessEqual(rec["answer_s"], rec["latency"])

    async def test_open_answer_and_done(self):
        _, episode, phone = await self.play(
            stream('<ANSWER>{"action": "ENTER"}\n<MEMO>提交')
        )
        phone.run.assert_awaited_once_with({"action": "ENTER"})
        self.assertEqual(episode.log[-1], "t=1.0s 备忘：提交")
        done, _, phone = await self.play(
            stream('<ANSWER>{"action": "COMPLETE"}</ANSWER>')
        )
        self.assertTrue(done)
        phone.run.assert_not_awaited()

    async def test_gate_holds_the_action(self):
        _, episode, phone = await self.play(
            stream('<ANSWER>{"action": "CLICK", "point": [1, 2]}</ANSWER>'),
            gate=AsyncMock(return_value=False),
        )
        phone.run.assert_not_awaited()
        self.assertEqual(episode.log, [])
        self.assertTrue(episode.requests[0]["held"])


if __name__ == "__main__":
    unittest.main()
