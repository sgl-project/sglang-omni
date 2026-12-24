# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch

from sglang_omni.models.sherry_omni.decision import finish_turn
from sglang_omni.models.sherry_omni.speech import (
    SherrySpeech,
    pcm16,
    project_speech,
    speech_tokens,
)
from sglang_omni.proto.request import OmniRequest, StagePayload


class SpeechTest(unittest.TestCase):
    def test_native_codec_budget(self):
        engine = object.__new__(SherrySpeech)
        engine.config = dict(
            tts_bos_token_id=1,
            tts_eos_token_id=2,
            tts_pad_token_id=3,
            talker_config=dict(
                text_config={"vocab_size": 3072},
                codec_eos_token_id=2150,
                speaker_id={"dave": 9},
                codec_nothink_id=1,
                codec_think_bos_id=2,
                codec_think_eos_id=3,
                codec_pad_id=4,
                codec_bos_id=5,
            ),
        )
        engine.tokenizer = SimpleNamespace(
            encode=lambda text, add_special_tokens: [1, 2, 3]
        )
        engine.embedding = torch.ones(10, 4)
        model = SimpleNamespace(
            model=SimpleNamespace(codec_embedding=torch.nn.Embedding(10, 4)),
            text_projection=torch.nn.Identity(),
            activation_dtype=torch.float32,
        )
        build, finish = engine.make_adapters(model)
        for length, limit, expected in [
            (1, None, 32),
            (1, 12, 12),
            (1, 64, 64),
            (300, None, 2048),
        ]:
            params = {} if limit is None else {"talker_max_new_tokens": limit}
            payload = StagePayload(
                "example",
                OmniRequest(inputs={}, params=params),
                {"speech_tokens": ([1], [2] * length)},
            )
            data = build(payload)
            self.assertEqual(data.req.sampling_params.max_new_tokens, expected)
            self.assertEqual(data.max_new_tokens, expected)
            self.assertEqual(
                data.req.sampling_params.repetition_penalty,
                1.15 if length <= 2 else 1.05,
            )
        payload.request.params["talker_repetition_penalty"] = 1.2
        self.assertEqual(build(payload).req.sampling_params.repetition_penalty, 1.2)
        early_eos = build(payload)
        early_eos.output_ids = [2150]
        self.assertEqual(finish(early_eos).data, {"no_speech": True})
        for invalid in [0, -1, 2049]:
            payload.request.params["talker_max_new_tokens"] = invalid
            with self.assertRaises(ValueError):
                build(payload)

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
