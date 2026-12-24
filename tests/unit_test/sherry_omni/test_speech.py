# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from sglang_omni.models.sherry_omni.decision import finish_turn
from sglang_omni.models.sherry_omni.speech import pcm16, project_speech, speech_tokens


class SpeechTest(unittest.TestCase):
    def test_pcm_clips_without_wrapping(self):
        samples = torch.tensor([-1.1, 0.0, 0.5, 1.2]).numpy()
        data = {"sample_rate": 24000, "audio_waveform": samples.tobytes()}
        self.assertEqual(pcm16(data), b"\x00\x80\x00\x00\x00\x40\xff\x7f")
        samples[0] = float("nan")
        with self.assertRaises(ValueError):
            pcm16(dict(data, audio_waveform=samples.tobytes()))

    def test_last_user_only(self):
        prompt = "<|im_start|>user\nold<|im_end|><|im_start|>user\nabcdef<|im_end|>"
        encode = list
        limit = len("<|im_start|>user\n<|im_end|>\n") + 11
        text = finish_turn("secret</think>Hola", [])
        user, answer = speech_tokens(prompt, text, encode, limit)
        self.assertEqual("".join(user), "<|im_start|>user\nef<|im_end|>\n")
        self.assertEqual("".join(answer), "Hola")
        audio, _ = speech_tokens(
            prompt.replace("abcdef", "<|audio_pad|>"), text, encode, limit
        )
        self.assertNotIn("audio", "".join(audio))

    def test_silence(self):
        for raw in (
            "secret",
            "</think>",
            "</think>Un momento <to",
            "</think><tool_call>",
        ):
            self.assertIsNone(speech_tokens("", finish_turn(raw, []), self.fail, 30))

    def test_speaker_and_feedback_positions(self):
        rows = torch.arange(8).float().view(8, 1)
        controls = torch.tensor([[10.0], [11.0], [12.0]])
        codec = torch.arange(20, 26).float().view(6, 1)
        prompt, trailing = project_speech(rows, 2, controls, codec)
        self.assertEqual(
            prompt.flatten().tolist(), [0, 1, 2, 3, 4, 32, 33, 34, 35, 34, 30]
        )
        self.assertEqual(trailing.flatten().tolist(), [6, 7, 11])
