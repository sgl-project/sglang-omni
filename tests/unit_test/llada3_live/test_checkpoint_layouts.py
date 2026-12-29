"""Exercise the single-file Thinker contract on CPU."""

import json
from pathlib import Path
import runpy
import tempfile
import unittest

import torch
from safetensors.torch import save_file


ROOT = Path(__file__).resolve().parents[1]
contract = runpy.run_path(
    str(ROOT / "third_party/sglang/python/sglang/srt/configs/llada_live_contract.py")
)
inspect = contract["inspect_checkpoint"]


class CheckpointLayouts(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        spec = dict(
            algorithm="llada_hybrid_bikda_ar2bd_v1",
            block_size=8,
            block_origin="response",
            full_width_blocks=True,
            valid_vocab_size=32,
            bidirectional_preview=True,
            format_version=2,
        )
        text = dict(
            self_spec_config=spec,
            num_hidden_layers=2,
            layer_group_size=2,
            num_attention_heads=1,
            rope_theta=6000000,
            head_dim=4,
            short_conv_kernel_size=4,
            mask_token_id=3,
            vocab_size=32,
        )
        self.config = dict(
            architectures=["LLaDA3LiveForConditionalGeneration"],
            model_type="llada3_live",
            audio_token_id=4,
            thinker_config=dict(text_config=text, audio_config={}, audio_token_id=4),
        )
        self.weights = {
            f"thinker.language_model.model.layers.0.attention.{k}_conv1d_right.weight": torch.zeros(
                4, 1, 3
            )
            for k in "qkv"
        }
        (self.root / "config.json").write_text(json.dumps(self.config))
        self.file = self.root / "model.safetensors"
        save_file(self.weights, self.file, metadata={"format": "pt"})

    def test_preflight(self):
        report = inspect(self.root)
        self.assertEqual(report["clover_tensor_count"], 3)
        self.assertEqual(report["block_size"], 8)

    def test_only_single_file(self):
        for name in ("model.safetensors.index.json", "other.safetensors"):
            extra = self.root / name
            extra.touch()
            with self.assertRaisesRegex(ValueError, "only model.safetensors"):
                inspect(self.root)
            extra.unlink()
        self.file.unlink()
        with self.assertRaisesRegex(ValueError, "only model.safetensors"):
            inspect(self.root)

    def test_native_text_view(self):
        prepare = runpy.run_path(str(ROOT / "scripts/prepare_llada_live.py"))["prepare"]
        (self.root / "duplex_protocol.json").write_text("{}")
        (self.root / "unrelated.py").touch()
        view = self.root / "view"
        prepare(self.root, view)
        self.assertTrue((view / self.file.name).samefile(self.file))
        self.assertFalse((view / "unrelated.py").exists())
        self.assertEqual(json.loads((view / "config.json").read_text())["head_dim"], 4)
        with self.assertRaisesRegex(ValueError, "separate directory"):
            prepare(self.root, self.root)

    def test_wrong_architecture(self):
        self.config["architectures"] = ["UnrelatedModel"]
        with self.assertRaisesRegex(ValueError, "Thinker"):
            contract["validate_llada_live_contract"](self.config)

    def test_mismatched_audio_token(self):
        self.config["audio_token_id"] += 1
        with self.assertRaisesRegex(ValueError, "audio token"):
            contract["validate_llada_live_contract"](self.config)

    def test_incompatible_tensor_names_and_precision(self):
        save_file(
            {k.removeprefix("thinker."): v for k, v in self.weights.items()}, self.file
        )
        with self.assertRaisesRegex(ValueError, "Thinker-only"):
            inspect(self.root)
        save_file({k: v.bfloat16() for k, v in self.weights.items()}, self.file)
        with self.assertRaisesRegex(ValueError, "FP32"):
            inspect(self.root)


if __name__ == "__main__":
    unittest.main()
