# SPDX-License-Identifier: Apache-2.0
import pytest
import torch


@pytest.mark.accelerator
@pytest.mark.parametrize("frames", [8, 32])
@pytest.mark.parametrize("head_dim,n_head", [(64, 2), (128, 1), (256, 1)])
@torch.inference_mode()
def test_musa_fused_codec_preserves_window(frames, head_dim, n_head):
    if not hasattr(torch, "musa") or not torch.musa.is_available():
        pytest.skip("requires MUSA")
    from flash_attn_3.interface import flash_attn_func

    from sglang_omni.models.fishaudio_drama3.codec_transformer import (
        CodecTransformer,
        codec_transformer,
    )
    from sglang_omni.models.fishaudio_s2_pro.fish_speech.models.dac.modded_dac import (
        ModelArgs,
        WindowLimitedTransformer,
    )

    torch.manual_seed(114)
    dim = head_dim * n_head
    config = ModelArgs(n_layer=2, n_head=n_head, dim=dim, intermediate_size=384)
    module = (
        WindowLimitedTransformer(config, input_dim=dim, window_size=8)
        .eval()
        .to(device="musa", dtype=torch.float16)
    )
    inputs = torch.randn(2, dim, frames, device="musa", dtype=torch.float16)
    fused = codec_transformer(module)
    assert isinstance(fused, CodecTransformer)
    assert fused.mate_attention is flash_attn_func
    torch.testing.assert_close(fused(inputs), module(inputs), rtol=0.01, atol=0.01)
