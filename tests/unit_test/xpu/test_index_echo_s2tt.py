# SPDX-License-Identifier: Apache-2.0
"""Intel XPU tests for the Index-Echo S2TT audio frontend."""

from pathlib import Path

import pytest
import torch

from sglang_omni.models.index_translate.frontend import IndexFrontend
from sglang_omni.models.qwen3_asr.audio_lengths import qwen3_asr_num_audio_tokens
from tests.unit_test.fixtures.index_translate import write_audio_package


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_xpu_frontend_encodes_each_recording_like_the_tower_alone(
    tmp_path: Path,
) -> None:
    """The frontend requests the CUDA-only audio layer graphs, so XPU must build without them and keep each recording of a batch separate."""
    reference = write_audio_package(tmp_path)
    model = IndexFrontend(tmp_path, "xpu:0")
    reference.to("xpu:0", torch.bfloat16)
    with torch.inference_mode():
        clips = [torch.randn(128, frames) for frames in (864, 20, 1746)]
        result = model.encode_clips(clips)
        for feature, output in zip(clips, result, strict=True):
            frames = feature.shape[1]
            count = qwen3_asr_num_audio_tokens(frames)
            expected = reference(
                input_features=feature.to("xpu:0", torch.bfloat16),
                feature_lens=torch.tensor([frames], device="xpu:0"),
                cu_seqlens=torch.tensor([0, count], dtype=torch.int32, device="xpu:0"),
            ).last_hidden_state
            assert output.device == expected.device
            assert output.shape == (count, 64)
            torch.testing.assert_close(output, expected, atol=0.005, rtol=0.01)
        other = model.encode_clips([clips[0], clips[1], torch.zeros_like(clips[2])])
        torch.testing.assert_close(result[0], other[0])
        torch.testing.assert_close(result[1], other[1])
