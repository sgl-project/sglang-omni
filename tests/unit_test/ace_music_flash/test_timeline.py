import torch

from sglang_omni.models.ace_music_flash.timeline import (
    CODEC_TAIL,
    LATENT_CHANNELS,
    SAMPLE_RATE,
    SAMPLES_PER_FRAME,
    Timeline,
)


def test_timeline_stitches_pcm_across_an_overlapping_window() -> None:
    timeline = Timeline(device="cpu")
    available_frames = 300
    output_parts = []

    while window := timeline.next_window(available_frames, closed=True):
        latent = torch.full((window.length, LATENT_CHANNELS), float(window.start))
        sample_count = window.length * SAMPLES_PER_FRAME - CODEC_TAIL
        pcm_start = timeline.pcm_start_for(window)
        pcm = torch.full((sample_count - pcm_start, 2), float(window.start + 1))
        _, delta = timeline.accept(
            window, latent, pcm, pcm_start=pcm_start, codec_tail=CODEC_TAIL
        )
        output_parts.append(delta)

    _, tail = timeline.finish()
    output_parts.append(tail)
    output = torch.cat(output_parts)

    assert tuple(output.shape) == (available_frames * SAMPLES_PER_FRAME - CODEC_TAIL, 2)
    assert int(timeline.latent.shape[0]) == available_frames
    assert torch.isfinite(output).all()
    assert SAMPLE_RATE == 48_000
