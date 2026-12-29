"""Protocol, sampling and call-boundary checks for the E40 demo, CPU only."""

import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang_omni.models.llada3_live.duplex_live.duplex_protocol import MAX_DUPLEX_TOKENS
from sglang_omni.models.llada3_live.duplex_live.llada_live_stream import LLaDA3LivePromptMixin
from sglang_omni.models.llada3_live.duplex_live.selfspec_frontend import SelfSpecFrontend
from sglang_omni.models.llada3_live.duplex_live.speech_decode import SpeechDecoding
from sglang_omni.models.llada3_live.duplex_live.thinker_api import DelegationStream, session_prompt


class DuplexBudgetTest(unittest.TestCase):
    def setUp(self):
        # Exercise the request and context checks without starting an engine.
        f = self.frontend = SelfSpecFrontend.__new__(SelfSpecFrontend)
        f.ids = dict(silence=1, response=2, backchannel=3, listen=4, turn_eos=5, im_end=6)
        f.speech_decode = None
        f.default_system_text = "default"
        f.framing = SimpleNamespace(system_ids=lambda text: list(range(len(text))))
        f.tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda token: 42)
        f.chunk = [42] * 5
        f.sequences = {"call": 0}
        f.proposal_width = 8
        f.context_tokens = 32768

    def test_complete_paralanguage_frame(self):
        f = self.frontend
        attrs = dict(enumerate(["喜悦", "语速慢", "语调高", "音量大", "粤语"], 7))
        body = [101, 102, 103, 104, 105]
        frame = [f.ids["response"], *attrs, *body, f.ids["turn_eos"], f.ids["im_end"]]
        self.assertEqual(MAX_DUPLEX_TOKENS, len(frame))
        params = f._body("call", f.chunk, audio_data=[{}])["sampling_params"]
        emitted = frame[:params["max_new_tokens"]]
        parsed = DelegationStream(20, 21).parse(
            emitted, f.ids, set(f.ids.values()) | set(attrs), attrs, lambda ids, **kw: str(ids)
        )
        self.assertEqual(parsed["protocol_errors"], [])
        self.assertEqual(parsed["text_token_ids"], body)
        self.assertTrue(parsed["turn_eos"] and parsed["chunk_eos"])
        self.assertEqual(f._body("call", [1], maximum=0)["sampling_params"]["max_new_tokens"], 0)

    def test_exact_context_boundary(self):
        f = self.frontend
        base = f.context_tokens - len(f.chunk) - MAX_DUPLEX_TOKENS
        LLaDA3LivePromptMixin.prepare_system_prompt(f, "a" * base)
        with self.assertRaises(ValueError):
            LLaDA3LivePromptMixin.prepare_system_prompt(f, "a" * (base + 1))
        limit = base - f.proposal_width
        f.prepare_system_prompt("a" * limit)
        with self.assertRaises(ValueError):
            f.prepare_system_prompt("a" * (limit + 1))
        wave = np.zeros(6400, dtype=np.float32)
        f.tokens = {"call": limit}
        f._chunk("call", wave, "")
        f.tokens["call"] += 1
        with self.assertRaisesRegex(ValueError, "context budget"):
            f._chunk("call", wave, "")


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
        with patch.dict(
            os.environ,
            DUPLEX_SPEECH_TEMPERATURE="0.3",
            DUPLEX_SPEECH_REPETITION_PENALTY="1.05",
            DUPLEX_SPEECH_HISTORY="128",
        ):
            self.decoder = SpeechDecoding(engine)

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
