# SPDX-License-Identifier: Apache-2.0
import base64
import io
import wave

import numpy as np
import pytest
import torch

from sglang_omni.models.magenta_rt3.controls import MagentaRT3Controls, StyleResolver
from sglang_omni.models.magenta_rt3.engine import waveform_to_int16
from sglang_omni.models.magenta_rt3.offline import (
    CONTENT_LEAD_FRAMES,
    align_output,
    generate_batch,
    prepare_request,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from tests.unit_test.magenta_rt3.conftest import (
    FakeMusicCoCa,
    create_engine,
    music_like_input,
)

FRAMES = 9
FRAME_SAMPLES = 1920


def offline_payload(waveform: torch.Tensor, alignment: str) -> StagePayload:
    flushed = torch.cat([waveform, torch.zeros(1, FRAME_SAMPLES, 2)])
    return StagePayload(
        request_id=alignment,
        request=OmniRequest(inputs=None),
        data={
            "waveform": flushed,
            "controls": MagentaRT3Controls().to_dict(),
            "output_alignment": alignment,
        },
    )


def offline_frames(payload: StagePayload) -> np.ndarray:
    data = payload.data
    samples = np.frombuffer(data["audio_waveform"], "<f4").reshape(
        data["audio_waveform_shape"]
    )
    assert data["sample_rate"] == 48_000
    return samples.T.reshape(-1, FRAME_SAMPLES, 2)


def realtime_frames(waveform: torch.Tensor) -> np.ndarray:
    engine = create_engine(max_rows=2)
    row = engine.open_row(MagentaRT3Controls())
    frames = [
        engine.step([row], waveform[frame : frame + 1])[0]
        for frame in range(len(waveform))
    ]
    return (waveform_to_int16(torch.stack(frames)).float() / 32768).numpy()


def test_offline_output_has_one_frame_per_input_frame_and_matches_the_live_stream():
    waveform = music_like_input(FRAMES, seed=0)
    stream, content = generate_batch(
        create_engine(max_rows=2),
        [offline_payload(waveform, "stream"), offline_payload(waveform, "content")],
    )
    stream_frames = offline_frames(stream)
    content_frames = offline_frames(content)
    live = realtime_frames(waveform)
    assert stream_frames.shape == content_frames.shape == (FRAMES, FRAME_SAMPLES, 2)
    assert not live[0].any()
    np.testing.assert_array_equal(stream_frames[: FRAMES - 1], live[1:])
    assert not content_frames[:CONTENT_LEAD_FRAMES].any()
    np.testing.assert_array_equal(
        content_frames[CONTENT_LEAD_FRAMES:], live[1 : FRAMES - CONTENT_LEAD_FRAMES + 1]
    )


def test_content_alignment_of_a_short_input_is_silent():
    frames = torch.ones(3, FRAME_SAMPLES, 2)
    assert not align_output(frames, "content").any()
    assert torch.equal(align_output(frames, "stream"), frames)


def wav_data_uri(samples: np.ndarray, sample_rate: int) -> str:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(samples.astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_a_mono_recording_becomes_whole_stereo_frames_plus_a_flush_frame():
    samples = (np.arange(int(2.5 * FRAME_SAMPLES)) % 200 - 100) * 100
    payload = StagePayload(
        request_id="r",
        request=OmniRequest(
            inputs={
                "messages": [{"role": "user", "content": ""}],
                "audios": [wav_data_uri(samples, 48_000)],
            },
            params={
                "seed": 5,
                "stage_params": {
                    "preprocessing": {"role": "bass", "output_alignment": "stream"}
                },
            },
        ),
        data={},
    )
    data = prepare_request(payload, StyleResolver(FakeMusicCoCa())).data
    waveform = data["waveform"]
    assert waveform.shape == (4, FRAME_SAMPLES, 2)
    assert torch.equal(waveform[..., 0], waveform[..., 1])
    assert not waveform[3].any()
    assert data["controls"]["seed"] == 5 and data["controls"]["role"] == 0
    assert data["output_alignment"] == "stream"


def test_the_message_text_is_the_style_prompt_and_unknown_alignment_is_refused():
    def request(content: str, alignment: str) -> StagePayload:
        return StagePayload(
            request_id="r",
            request=OmniRequest(
                inputs={
                    "messages": [{"role": "user", "content": content}],
                    "audios": [wav_data_uri(np.zeros(1920), 48_000)],
                },
                params={
                    "stage_params": {"preprocessing": {"output_alignment": alignment}}
                },
            ),
            data={},
        )

    musiccoca = FakeMusicCoCa()
    prepare_request(request("warm jazz", "content"), StyleResolver(musiccoca))
    assert musiccoca.embedded_texts == ["warm jazz"]
    with pytest.raises(ValueError, match="output_alignment"):
        prepare_request(request("", "late"), StyleResolver(musiccoca))
