# SPDX-License-Identifier: Apache-2.0
import json
import unittest

from sglang_omni.models.sherry_omni.decision import finish_turn, render_turn

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        },
    }
]
CALL = (
    "<tool_call>\n<function=add>\n<parameter=a>\n3\n</parameter>\n"
    "<parameter=b>\n4\n</parameter>\n</function>\n</tool_call>"
)


class DecisionTest(unittest.TestCase):
    def test_round_trip_tool_history(self):
        call = finish_turn("</think>" + CALL, TOOLS).tool_calls[0]
        history = [
            {"role": "assistant", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": call["id"], "content": "7"},
        ]

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["tool_calls"][0]["function"]["arguments"]

        self.assertEqual(
            render_turn(Tokenizer(), history, TOOLS, tool_choice="none"),
            {"a": 3, "b": 4},
        )
        self.assertIsInstance(call["function"]["arguments"], str)

    def test_only_visible_text_is_retokenized(self):
        turn = finish_turn("private</think>\nSiete.<|im_end|>", TOOLS)
        self.assertEqual(turn.reasoning, "private")
        self.assertEqual(turn.speech_ids(lambda text: list(text)), list("Siete."))
        self.assertEqual(finish_turn("Seven.", [], thinking=False).content, "Seven.")

    def test_silent_function_and_result(self):
        turn = finish_turn("private</think>One moment.\n" + CALL + "<|im_end|>", TOOLS)
        self.assertEqual(turn.speech_ids(self.fail), [])
        call = turn.tool_calls[0]
        self.assertTrue(call["id"])
        self.assertEqual(call["function"]["name"], "add")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"a": 3, "b": 4})
        self.assertNotIn("<tool_call>", turn.content)

    def test_no_partial_calls_or_hidden_speech(self):
        for raw in [
            "private",
            "private</think>",
            "private</think>" + CALL[:-4],
            "private</think>" + CALL.replace("=add", "=other"),
            "private</think>" + CALL.replace("4\n</parameter>", "4"),
            "private</think>" + CALL + CALL,
        ]:
            with self.subTest(raw=raw):
                turn = finish_turn(raw, TOOLS)
                self.assertFalse(turn.tool_calls)
                self.assertEqual(turn.speech_ids(self.fail), [])
                self.assertFalse(turn.content)
