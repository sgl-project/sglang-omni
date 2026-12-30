"""Check the raw graph contract on CPU, without model weights."""

import unittest

import torch
from torch.nn import functional as F

from sglang_omni.models.llada3_live.talker.mtp_streaming.checkpoint import (
    STAGES,
    signature,
    waveform_states,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.graphs import (
    WaveDecoder,
    Weights,
    rotate,
    temporal_rotate,
)
from sglang_omni.models.llada3_live.talker.mtp_streaming.torch_runtime import TorchStage


class TalkerGraphs(unittest.TestCase):
    def test_contract(self):
        for name in STAGES:
            inputs, outputs = signature(name)
            self.assertEqual(len(set(inputs + outputs)), len(inputs + outputs))
        self.assertEqual(len(waveform_states()), 16 + 17 + 4)

    def test_rolling_kv(self):
        from types import SimpleNamespace

        from sglang_omni.models.llada3_live.talker.infer_reindex import (
            LLaDA3LiveTalker,
            ReindexConfig,
            rotate_delta,
        )

        engine = object.__new__(LLaDA3LiveTalker)
        engine.rt = SimpleNamespace(device="cpu")
        cfg = ReindexConfig(
            anchor_frames=2,
            keep_recent_frames=4,
            mtp_keep_recent_frames=2,
            reindex_stride=3,
        )
        prefix, anchor, logical = 2, 4, 11
        tk, tv = (torch.randn(1, 2, logical + 1, 8) for _ in range(2))
        mk, mv = (torch.randn(1, 2, logical, 8) for _ in range(2))
        talk, acoustic, count, changed = engine._apply_reindex(
            [tk, tv], [mk, mv], prefix, anchor, anchor, logical, cfg
        )
        self.assertTrue(changed)
        self.assertEqual(count, 8)
        torch.testing.assert_close(talk[0][:, :, :5], tk[:, :, :5])
        torch.testing.assert_close(
            talk[0][:, :, 5:], rotate_delta(tk[:, :, -4:], torch.full((4,), -3), "half")
        )
        torch.testing.assert_close(talk[1], torch.cat([tv[:, :, :5], tv[:, :, -4:]], 2))
        torch.testing.assert_close(acoustic[0][:, :, :2], mk[:, :, :2])
        torch.testing.assert_close(
            acoustic[0][:, :, 2:],
            rotate_delta(mk[:, :, -2:], torch.full((2,), -7), "interleaved"),
        )
        torch.testing.assert_close(
            acoustic[1], torch.cat([mv[:, :, :2], mv[:, :, -2:]], 2)
        )

    def test_compact_batched_kv(self):
        from sglang_omni.models.llada3_live.talker.infer_reindex import (
            _compact_kv,
            rotate_delta,
        )

        # A row may have left padding and share storage with other callers.
        bank = torch.randn(6, 4, 2, 19, 8)
        original = bank.clone()
        row = bank[:, 2:3, :, -13:]
        cache = list(row.unbind())
        cache[0]._mtp_bank = row
        indices = torch.tensor([0, 1, 2, 9, 10, 11, 12])
        for layout, skip in (("half", 1), ("interleaved", 0)):
            delta = (torch.arange(len(indices)) - indices)[skip:]
            result = _compact_kv(cache, indices, delta, layout, skip)
            expected = row.index_select(3, indices)
            for key in expected[::2]:
                view = key[:, :, skip:]
                view.copy_(rotate_delta(view, delta, layout))
            self.assertTrue(torch.equal(torch.stack(result), expected))
            self.assertTrue(torch.equal(result[0]._mtp_bank, expected))
            self.assertTrue(torch.equal(bank, original))

    def test_eager_stage(self):
        stage = TorchStage("text_embedding", lambda ids: ids[..., None].float())
        ids = torch.arange(8).view(2, 4)
        y = stage.run({"text_ids": ids}, pin=True)
        torch.testing.assert_close(y["text_values"].squeeze(-1), ids.float())

    def test_rotary_layouts(self):
        x = torch.arange(4).float()
        sin = torch.ones(2)
        cos = torch.zeros(2)
        torch.testing.assert_close(
            temporal_rotate(x, cos, sin), torch.tensor([-1.0, 0.0, -3.0, 2.0])
        )
        torch.testing.assert_close(
            rotate(x, cos.repeat(2), sin.repeat(2), 2),
            torch.tensor([-2.0, -3.0, 0.0, 1.0]),
        )

    def test_transpose_and_overlap(self):
        torch.manual_seed(7)
        for rate in (2, 3, 4, 5, 8):
            weight = torch.randn(3, 4, 2 * rate)
            bias = torch.randn(4)
            x = torch.randn(2, 3, 12)
            ref = F.conv_transpose1d(x, weight, bias, stride=rate)
            decoder = Weights(
                {"conv.weight": weight.transpose(0, 1).flip(-1), "conv.bias": bias}
            )
            left, right = [
                WaveDecoder.upsample(decoder, chunk, "conv", rate)
                for chunk in x.chunk(2, -1)
            ]
            joined = torch.cat(
                (
                    left[:, :, :-rate],
                    left[:, :, -rate:] + right[:, :, :rate] - bias[None, :, None],
                    right[:, :, rate:],
                ),
                -1,
            )
            torch.testing.assert_close(joined, ref)


if __name__ == "__main__":
    unittest.main()
