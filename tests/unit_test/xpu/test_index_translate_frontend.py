# SPDX-License-Identifier: Apache-2.0
"""The Index-Translate audio frontend's convolution batches on and off Intel XPU."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoder,
    Qwen3OmniMoeAudioEncoderConfig,
)

from sglang_omni.models.index_translate.frontend import (
    XPU_CONV_CHUNK_BATCH,
    IndexFrontend,
)
from sglang_omni.models.qwen3_asr.audio_lengths import qwen3_asr_num_audio_tokens


def write_audio_package(root: Path) -> Qwen3OmniMoeAudioEncoder:
    torch.manual_seed(2026)
    config = Qwen3OmniMoeAudioEncoderConfig(
        d_model=256,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=512,
        downsample_hidden_size=16,
        output_dim=64,
    )
    (root / "audio_config.json").write_text(config.to_json_string(use_diff=False))
    reference = Qwen3OmniMoeAudioEncoder(config).eval()
    save_file(reference.state_dict(), root / "audio_tower.safetensors")
    save_file({"proj.weight": torch.eye(64)}, root / "connector.safetensors")
    return reference


def test_frontend_keeps_the_tower_convolution_batch_off_xpu(tmp_path: Path) -> None:
    reference = write_audio_package(tmp_path)
    with patch.object(IndexFrontend, "encode_batch") as warmup:
        model = IndexFrontend(tmp_path, "cpu")
    assert model.encoder.audio_tower.conv_chunksize == reference.conv_chunksize
    warmup.assert_not_called()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.xpu.is_available(), reason="XPU is required")
def test_xpu_frontend_runs_tower_convolutions_in_warmed_chunk_batches(
    tmp_path: Path,
) -> None:
    reference = write_audio_package(tmp_path)
    with patch.object(
        IndexFrontend,
        "encode_batch",
        autospec=True,
        side_effect=IndexFrontend.encode_batch,
    ) as warmup:
        model = IndexFrontend(tmp_path, "xpu:0")
    tower = model.encoder.audio_tower
    width = 2 * tower.n_window
    assert tower.conv_chunksize == XPU_CONV_CHUNK_BATCH < reference.conv_chunksize
    assert [call.args[1][0].shape[1] // width for call in warmup.call_args_list] == [
        *range(1, XPU_CONV_CHUNK_BATCH + 1)
    ]
    batches = []
    tower.conv2d1.register_forward_pre_hook(
        lambda module, inputs: batches.append(len(inputs[0]))
    )
    frames = (2 * XPU_CONV_CHUNK_BATCH + 5) * width - 30
    clip = torch.randn(128, frames)
    reference.to("xpu:0", torch.bfloat16)
    with torch.inference_mode():
        (output,) = model.encode_clips([clip])
        count = qwen3_asr_num_audio_tokens(frames)
        expected = reference(
            input_features=clip.to("xpu:0", torch.bfloat16),
            feature_lens=torch.tensor([frames], device="xpu:0"),
            cu_seqlens=torch.tensor([0, count], dtype=torch.int32, device="xpu:0"),
        ).last_hidden_state
    assert batches == [XPU_CONV_CHUNK_BATCH, XPU_CONV_CHUNK_BATCH, 5]
    assert output.shape == (count, 64)
    torch.testing.assert_close(output, expected, atol=0.005, rtol=0.01)
