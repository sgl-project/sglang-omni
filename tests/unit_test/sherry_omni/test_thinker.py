# SPDX-License-Identifier: Apache-2.0
"""Verify native Qwen4 request and host table configuration."""

import unittest

import torch
from sglang.srt.sampling.sampling_params import SamplingParams

from sglang_omni.models.sherry_omni.thinker import build_request, thinker_config


class ThinkerTest(unittest.TestCase):
    def test_multimodal_prefill_allows_cache_insert(self):
        clip = torch.randn(2, 4)
        req = build_request(
            "turn",
            [7, 248076, 8, 248076],
            [clip, -clip],
            SamplingParams(max_new_tokens=8),
        )
        self.assertEqual(
            list(req.origin_input_ids), [7, 248076, 248076, 8, 248076, 248076]
        )
        self.assertIsNone(req.input_embeds)
        self.assertTrue(req.extra_key)
        self.assertFalse(req.skip_radix_cache_insert)
        self.assertIsNone(req.positional_embed_overrides)
        first, second = req.multimodal_inputs.mm_items
        self.assertEqual(first.offsets, [(1, 2)])
        self.assertEqual(second.offsets, [(4, 5)])
        torch.testing.assert_close(first.precomputed_embeddings, clip)
        torch.testing.assert_close(second.precomputed_embeddings, -clip)

    def test_host_precision(self):
        config = {"thinker_config": {"split_ngram_parts": 128, "hidden_size": 2048}}
        for method in (None, "fp8", "modelopt"):
            if method:
                config["quantization_config"] = {"quant_method": method}
            result = thinker_config(config)
            self.assertTrue(result.language_model_only)
            self.assertTrue(result.text_config.ple_offload_embedding)
            self.assertEqual(result.text_config.split_ngram_parts, 128)
            self.assertEqual(
                result.text_config.ple_embedding_dtype,
                "float8_e4m3fn" if method else None,
            )
        self.assertNotIn("ple_offload_embedding", config["thinker_config"])
