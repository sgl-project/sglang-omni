"""Run the delivery's packet regressions against the HF routing tables."""

import json
import os
import unittest
from pathlib import Path

from sglang_omni.models.llada3_live.duplex_live.router.qwen_chunk_router import (
    QwenChunkRouter,
)


class BundledRouterTest(unittest.TestCase):
    def test_packets(self):
        router = QwenChunkRouter(
            Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"]).parent / "router"
        )
        cases = json.loads((Path(__file__).with_name("router_cases.json")).read_text())
        self.assertTrue(cases)
        for case in cases:
            with self.subTest(case=case["id"]):
                stream = router.new_stream()
                ids = case["live_ids"]
                for offset in range(0, len(ids), 5):
                    block = ids[offset : offset + 5]
                    stream.push(block, final=len(block) < 5)
                if len(ids) % 5 == 0:
                    stream.finish()
                packets = [packet.to_dict() for packet in iter(stream.read, None)]
                self.assertEqual(packets, case["immediate"]["packets"])

    def test_truncated_utf8_tail(self):
        router = QwenChunkRouter(
            Path(os.environ["DUPLEX_LLADA_LIVE_MODEL"]).parent / "router"
        )
        character = "好".encode()
        head = router.live_bytes.index(character[:2])
        tail = router.live_bytes.index(character[2:])
        stream = router.new_stream()
        # A turn that ends inside a character is rejected before any state changes.
        with self.assertRaises(UnicodeDecodeError):
            stream.push([head], final=True)
        self.assertEqual(stream.status["input_live_tokens"], 0)
        self.assertFalse(stream.status["closed"])
        self.assertIsNone(stream.read())
        stream.push([head, tail], final=True)
        packet = stream.read()
        self.assertTrue(packet.is_final)
        text = b"".join(router.qwen_bytes[i] for i in packet.ids[: packet.text_length])
        self.assertEqual(text, character)


if __name__ == "__main__":
    unittest.main()
