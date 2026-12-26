# SPDX-License-Identifier: Apache-2.0
"""Check isolated language checkpoint and scheduled request boundaries."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from sglang_omni.models.sherry_omni.engine import SherryEngine
from sglang_omni.proto.request import OmniRequest, StagePayload


class EngineTest(unittest.TestCase):
    def test_native_sampling_and_stops(self):
        engine = SherryEngine()
        build, _ = engine.make_adapters(None)
        params = {
            "temperature": 0.6,
            "top_p": 0.8,
            "top_k": 17,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "presence_penalty": 0.3,
            "seed": 37,
            "stop_token_ids": [71, 248044],
        }
        payload = StagePayload(
            "sampling", OmniRequest(None, params=params), {"input_ids": [2]}
        )
        sampling = build(payload).req.sampling_params
        self.assertEqual(sampling.top_p, 0.8)
        self.assertEqual(sampling.top_k, 17)
        self.assertEqual(sampling.min_p, 0.05)
        self.assertEqual(sampling.repetition_penalty, 1.1)
        self.assertEqual(sampling.presence_penalty, 0.3)
        self.assertEqual(sampling.sampling_seed, 37)
        self.assertEqual(sampling.stop_token_ids, {71, 248044, 248046})

    def test_hybrid_state_is_not_reused_as_attention_only(self):
        defaults = SherryEngine().generation_defaults(dtype="bfloat16")
        self.assertTrue(defaults["disable_radix_cache"])

    def test_isolated_view(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            config = {
                "thinker_config": {"num_hidden_layers": 1, "split_ngram_parts": 1}
            }
            (path / "config.json").write_text(json.dumps(config))
            weights = {
                "model.embed_tokens.weight": "model.safetensors",
                "model.layers.0.mlp.experts.gate_up_proj": "model.safetensors",
                "model.layers.0.mlp.experts.down_proj": "model.safetensors",
                "model.layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight": "model.safetensors",
                "lm_head.weight": "model.safetensors",
                "talker.model.norm.weight": "speech.safetensors",
            }
            for name in set(weights.values()):
                (path / name).touch()
            (path / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weights})
            )
            engine = SherryEngine()
            view = Path(engine.resolve_checkpoint(root))
            self.assertTrue(
                (view / "model.safetensors").samefile(path / "model.safetensors")
            )
            self.assertFalse((view / "speech.safetensors").exists())
            self.assertTrue(
                json.loads((view / "config.json").read_text())["language_model_only"]
            )
            engine.cleanup_build_failure()
            self.assertFalse(view.exists())
            self.assertEqual(json.loads((path / "config.json").read_text()), config)

    def test_request_result(self):
        engine = SherryEngine()
        build, finish = engine.make_adapters(None)
        payload = StagePayload(
            "a",
            OmniRequest(inputs={}, params={"max_new_tokens": 16, "temperature": 0.0}),
            {"input_ids": [2, 248076], "clips": [torch.ones(2, 4)]},
        )
        data = build(payload)
        self.assertEqual(data.input_ids.tolist(), [2, 248076, 248076])
        self.assertEqual(data.req.rid, "a")
        self.assertEqual(set(data.req.sampling_params.stop_token_ids), {248044, 248046})
        data.output_ids = [42]
        self.assertEqual(finish(data).data["output_ids"], [42])
