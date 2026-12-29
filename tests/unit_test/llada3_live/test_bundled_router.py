"""Run the delivery's packet regressions against the HF routing tables."""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.mapped_tts import load_router


class BundledRouterTest(unittest.TestCase):
    def test_packets(self):
        router = load_router()
        cases = json.loads(
            (Path(__file__).with_name("router_cases.json")).read_text()
        )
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


if __name__ == "__main__":
    unittest.main()
