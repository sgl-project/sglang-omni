# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang_omni.models.fishaudio_drama3.codec_transformer import (
    CodecTransformer,
    codec_transformer,
)
from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac import (
    ModelArgs,
    WindowLimitedTransformer,
)


@pytest.mark.accelerator
@pytest.mark.parametrize("frames", [8, 32])
@torch.inference_mode()
def test_musa_fused_codec_preserves_window(frames):
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires MUSA")
    pytest.importorskip("mate")
    torch.manual_seed(114)
    config = ModelArgs(n_layer=2, n_head=2, dim=128, intermediate_size=384)
    module = (
        WindowLimitedTransformer(config, input_dim=128, window_size=8)
        .eval()
        .to(device="musa", dtype=torch.float16)
    )
    inputs = torch.randn(2, 128, frames, device="musa", dtype=torch.float16)
    fused = codec_transformer(module)
    assert isinstance(fused, CodecTransformer)
    assert fused.mate_attention is not None
    torch.testing.assert_close(fused(inputs), module(inputs), rtol=0.01, atol=0.01)
