# SPDX-License-Identifier: Apache-2.0
"""Test that the Haru codec gives a live conversation what it gives a whole clip."""

import torch

from sglang_omni.models.haru.codec import VibeVoiceCodec
from sglang_omni.models.haru.codec_stream import open_stream
from sglang_omni.models.haru.model_config import CodecConfig

FRAMES = 4


def test_frames_continue_the_clip_and_a_reset_starts_it_over() -> None:
    torch.manual_seed(0)
    codec = VibeVoiceCodec(
        CodecConfig(base_channels=2, encoder_depths=(1,) * 7, decoder_depths=(1,) * 7)
    ).double()
    for parameter in codec.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    frame_samples = codec.config.frame_samples
    clip = torch.randn(FRAMES * frame_samples)
    clip_latents = codec.encode(clip)
    with torch.no_grad():
        clip_waveform, _ = codec.decoder(clip_latents, codec.decoder.init_state(1))
    stream = open_stream(codec, backend="torch")

    for _ in range(2):
        latents = [stream.encode(frame[None]) for frame in clip.split(frame_samples)]
        waveforms = [stream.decode(latent) for latent in latents]
        stream.reset()

        torch.testing.assert_close(
            torch.cat(latents, dim=1), clip_latents, rtol=1e-3, atol=1e-3
        )
        torch.testing.assert_close(
            torch.cat(waveforms, dim=1), clip_waveform, rtol=1e-3, atol=1e-3
        )
