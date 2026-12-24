# SPDX-License-Identifier: Apache-2.0
import base64
import io
import unittest
from types import SimpleNamespace

import numpy as np
import soundfile as sf
from sglang.srt.managers.schedule_batch import FINISH_MATCHED_STR

from sglang_omni.models.sherry_omni.config import EntryClass
from sglang_omni.models.sherry_omni.stages import SpeechInputEngine, parse_messages
from sglang_omni.proto.request import OmniRequest, StagePayload


class PipelineTest(unittest.TestCase):
    def test_matched_stop_is_removed_before_talker(self):
        thinker = SpeechInputEngine.__new__(SpeechInputEngine)
        thinker.tokenizer = SimpleNamespace(
            decode=lambda output_ids, skip_special_tokens: "</think>Hola FIN texto"
        )
        _, decode = thinker.make_adapters(None)
        payload = StagePayload("stop", OmniRequest(None), {"prompt": "prompt"})
        result = SimpleNamespace(
            stage_payload=payload,
            output_ids=[1, 2, 3],
            finish_reason="stop",
            req=SimpleNamespace(finished_reason=FINISH_MATCHED_STR("FIN")),
        )
        self.assertEqual(decode(result).data["text"], "Hola")

    def test_audio_in_place(self):
        buf = io.BytesIO()
        sf.write(buf, np.zeros(4000), 16000, format="WAV")
        clip = {
            "type": "input_audio",
            "input_audio": {
                "data": base64.b64encode(buf.getvalue()).decode(),
                "format": "wav",
            },
        }
        text = {"type": "text", "text": "Which intent?"}
        source = [{"role": "user", "content": [text, clip]}]
        messages, audio = parse_messages(source)
        self.assertEqual(messages[0]["content"], [text, {"type": "audio"}])
        self.assertEqual(len(audio[0]), 4000)
        self.assertEqual(source[0]["content"][1]["type"], "input_audio")
        with self.assertRaises(ValueError):
            parse_messages([{"role": "user", "content": [{"type": "audio"}]}])

    def test_colocation(self):
        pipeline = EntryClass(model_path="local")
        processes = {s.name: s.process for s in pipeline.stages}
        self.assertNotEqual(processes["thinker"], processes["talker_ar"])
        self.assertEqual(processes["code2wav"], processes["talker_ar"])
