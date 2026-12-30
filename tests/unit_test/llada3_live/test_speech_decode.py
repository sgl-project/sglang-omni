"""Speech sampling and session date checks, CPU only."""

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

import torch

from sglang_omni.models.llada3_live.duplex_live.speech_decode import SpeechDecoding
from sglang_omni.models.llada3_live.duplex_live.system_prompt import session_prompt


class SpeechTest(unittest.TestCase):
    def setUp(self):
        engine = SimpleNamespace(
            ids=dict(response=0, backchannel=1, turn_eos=2, listen=3, silence=4),
            delegation_open=5,
            delegation_close=6,
            special={7},
            attributes={8: "dialect"},
            assigned_vocab=160,
            vocab=160,
            device="cpu",
        )
        self.decoder = SpeechDecoding(
            engine, temperature=0.3, repetition_penalty=1.05, history=128
        )

    def test_greedy_boundaries(self):
        for prefix, depth, best in [
            ([], False, 0),
            ([0], False, 8),
            ([0, 12], False, 2),
            ([0], False, 5),
            ([0, 5], False, 10),
            ([0], True, 11),
            ([0, 6], False, 7),
            ([4], False, 7),
        ]:
            row = torch.zeros(160)
            row[best] = 1
            self.decoder.process(row, "a", prefix, depth)
            self.assertEqual(torch.isfinite(row).nonzero().flatten().tolist(), [best])

    def test_history(self):
        d = self.decoder
        d.finish("a", "response", list(range(10, 139)), False, [])
        d.finish("a", "silence", [], False, [])
        self.assertEqual(d.histories["a"], list(range(11, 139)))
        row = torch.ones(160)
        row[138], row[139], row[140] = 2.1, -1.0, 3
        other = row.clone()
        d.process(row, "a", [1, 139, 139], False)
        d.process(other, "b", [0], False)
        self.assertTrue(torch.isneginf(row[:9]).all())
        torch.testing.assert_close(row[[11, 138, 139]], torch.tensor([1.0, 2.0, -1.05]))
        torch.testing.assert_close(other[138:140], torch.tensor([2.1, -1.0]))
        for state, turn, errors in [
            ("listen", False, []),
            ("response", True, []),
            ("response", False, ["bad"]),
        ]:
            d.finish("a", "response", [10], False, [])
            d.finish("a", state, [], turn, errors)
            self.assertNotIn("a", d.histories)

    def test_date(self):
        t = datetime(2026, 12, 23, 16, tzinfo=timezone.utc)
        p = session_prompt(None, "test", t)
        q = session_prompt(p["text"], "", t)
        self.assertEqual(
            q["text"], "test\n\n当前日期（北京时间）：2026年12月24日，星期四。"
        )
        self.assertEqual(p["text"], q["text"])


if __name__ == "__main__":
    unittest.main()
