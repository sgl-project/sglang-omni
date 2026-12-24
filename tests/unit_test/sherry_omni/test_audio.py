# SPDX-License-Identifier: Apache-2.0
"""Check utterance boundaries and precision in SherryOmni audio prefill."""

import unittest

import torch

from sglang_omni.models.sherry_omni.audio import SherryAudioEncoder


class AudioTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = {
            "acoustic_adapter_rank": 0,
            "acoustic_config": {
                "hidden_size": 16,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "intermediate_size": 32,
                "subsampling_conv_channels": 4,
                "num_mel_bins": 16,
            },
            "projector_hidden_size": 12,
            "thinker_config": {"hidden_size": 24},
        }

    def test_padding_and_odd_tails_are_local(self):
        model = SherryAudioEncoder(self.config).eval()
        features = torch.randn(2, 25, 16)
        lengths = torch.tensor([24, 8])
        first, second = model(features, lengths)
        self.assertEqual(first.shape, (2, 24))
        self.assertEqual(second.shape, (1, 24))
        self.assertEqual(model.project[1].weight.dtype, torch.float32)
        features[0].zero_()
        torch.testing.assert_close(second, model(features, lengths)[1])
        hidden = model.encoder(features, lengths)[1, 0].float()
        norm, up, mid, down, out = model.project
        gate, value = up(norm(torch.cat([hidden, torch.zeros_like(hidden)]))).chunk(2)
        expected = out(down(mid(torch.nn.functional.silu(gate) * value)))
        torch.testing.assert_close(second[0], expected * 0.0115)

    def test_unfused_snapshot_is_rejected(self):
        self.config["acoustic_adapter_rank"] = 8
        with self.assertRaisesRegex(ValueError, "fused"):
            SherryAudioEncoder(self.config)

    def test_invalid_length(self):
        model = SherryAudioEncoder(self.config).eval()
        for count in (0, 26):
            with self.assertRaises(ValueError):
                model(torch.randn(1, 25, 16), torch.tensor([count]))
