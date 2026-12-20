# SPDX-License-Identifier: Apache-2.0
"""Magenta RealTime 3 live sessions on one GPU through the public realtime endpoint."""

import asyncio
from collections.abc import Iterator

import numpy as np
import pytest

from tests.test_model.magenta_rt3_client import (
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    stream_session,
    synthesize_loop,
    to_pcm16,
)
from tests.test_model.magenta_rt3_server import start_server
from tests.utils import stop_server

STEREO = 2
FRAME_BYTES = FRAME_SAMPLES * 2


@pytest.fixture(scope="module")
def realtime_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    process, port = start_server(
        tmp_path_factory,
        "magenta_rt3_session",
        ["--variant", "session", "--enable-realtime", "--max_sessions", "2"],
    )
    try:
        yield f"ws://127.0.0.1:{port}/v1/realtime"
    finally:
        stop_server(process)


def duplicated_stereo(samples: np.ndarray) -> bytes:
    """Mono float samples on both channels, the model input of a mono session."""
    return to_pcm16(np.stack([samples, samples], axis=1))


def frames(pcm: bytes, channels: int = 1) -> list[bytes]:
    size = FRAME_BYTES * channels
    return [pcm[index : index + size] for index in range(0, len(pcm), size)]


@pytest.mark.accelerator
def test_a_30_second_session_returns_stereo_accompaniment(realtime_url: str) -> None:
    left = synthesize_loop(30.0, tempo_bpm=110.0)
    right = synthesize_loop(30.0, tempo_bpm=96.0)
    sampling = {"magenta_rt3": {"role": "bass"}}
    result = asyncio.run(
        stream_session(
            realtime_url,
            to_pcm16(np.stack([left, right], axis=1)),
            channels=STEREO,
            sampling=sampling,
        )
    )
    stereo = np.frombuffer(result.audio, "<i2").reshape(-1, STEREO).astype(np.int32)
    assert len(stereo) == 30 * SAMPLE_RATE_HZ
    assert not stereo[:FRAME_SAMPLES].any()
    assert np.abs(stereo).max() > 1000
    assert not np.array_equal(stereo[:, 0], stereo[:, 1])
    round_trip_ms = np.array(result.round_trip_s) * 1000
    print(
        f"30 s session: unit round trip p50 {np.percentile(round_trip_ms, 50):.1f} ms, "
        f"p99 {np.percentile(round_trip_ms, 99):.1f} ms, late units {result.late_frames}"
    )


@pytest.mark.accelerator
def test_a_mono_session_hears_the_downmix_of_a_duplicated_stereo_session(
    realtime_url: str,
) -> None:
    samples = synthesize_loop(8.0, tempo_bpm=110.0)
    mono = asyncio.run(stream_session(realtime_url, to_pcm16(samples)))
    stereo = asyncio.run(
        stream_session(realtime_url, duplicated_stereo(samples), channels=STEREO)
    )
    pairs = np.frombuffer(stereo.audio, "<i2").reshape(-1, STEREO).astype(np.int32)
    assert len(mono.audio) == len(samples) * 2
    assert np.array_equal(
        np.frombuffer(mono.audio, "<i2"), np.floor_divide(pairs.sum(axis=1), 2)
    )


@pytest.mark.accelerator
def test_a_control_change_applies_on_the_next_frame(realtime_url: str) -> None:
    # Note (Junnan Li): Unpaced, so earlier frames still wait in the server's input buffer when the update lands; it must apply from frame change_frame all the same.
    pcm = duplicated_stereo(synthesize_loop(8.0))
    change_frame = 100
    reference = asyncio.run(
        stream_session(realtime_url, pcm, paced=False, channels=STEREO)
    )
    changed = asyncio.run(
        stream_session(
            realtime_url,
            pcm,
            channels=STEREO,
            updates={
                change_frame: {
                    "sglang": {
                        "sampling": {"seed": 7, "magenta_rt3": {"role": "drums"}}
                    }
                }
            },
            paced=False,
        )
    )
    reference_frames = frames(reference.audio, STEREO)
    changed_frames = frames(changed.audio, STEREO)
    assert reference_frames[:change_frame] == changed_frames[:change_frame]
    assert reference_frames[change_frame] != changed_frames[change_frame]


@pytest.mark.accelerator
def test_concurrent_sessions_match_each_alone_and_a_reopen_repeats(
    realtime_url: str,
) -> None:
    first_input = to_pcm16(
        np.stack(
            [
                synthesize_loop(10.0, tempo_bpm=120.0),
                synthesize_loop(10.0, tempo_bpm=100.0),
            ],
            axis=1,
        )
    )
    second_input = duplicated_stereo(synthesize_loop(10.0, tempo_bpm=96.0))

    async def alone_then_together() -> list:
        first_alone = await stream_session(realtime_url, first_input, channels=STEREO)
        second_alone = await stream_session(
            realtime_url, second_input, channels=STEREO, sampling={"seed": 7}
        )
        first_together, second_together = await asyncio.gather(
            stream_session(realtime_url, first_input, channels=STEREO),
            stream_session(
                realtime_url, second_input, channels=STEREO, sampling={"seed": 7}
            ),
        )
        first_again = await stream_session(realtime_url, first_input, channels=STEREO)
        return [first_alone, second_alone, first_together, second_together, first_again]

    first_alone, second_alone, first_together, second_together, first_again = (
        asyncio.run(alone_then_together())
    )
    assert first_together.audio == first_alone.audio
    assert second_together.audio == second_alone.audio
    assert first_again.audio == first_alone.audio
    assert first_alone.audio != second_alone.audio


@pytest.mark.accelerator
def test_text_style_prompts_steer_the_session_and_replay_exactly(
    realtime_url: str,
) -> None:
    pcm = duplicated_stereo(synthesize_loop(8.0))
    change_frame = 100
    mixed_prompts = {
        "magenta_rt3": {
            "style_prompts": [
                {"text": "funky slap bass", "weight": 2.0},
                {"text": "lo-fi hip hop"},
            ]
        }
    }

    async def sessions() -> list:
        return [
            await stream_session(realtime_url, pcm, channels=STEREO),
            await stream_session(
                realtime_url,
                pcm,
                channels=STEREO,
                instructions="warm jazz piano trio",
            ),
            await stream_session(
                realtime_url,
                pcm,
                channels=STEREO,
                instructions="warm jazz piano trio",
            ),
            await stream_session(
                realtime_url,
                pcm,
                channels=STEREO,
                instructions="warm jazz piano trio",
                updates={change_frame: {"sglang": {"sampling": mixed_prompts}}},
            ),
        ]

    unstyled, styled, styled_again, restyled = asyncio.run(sessions())
    assert styled.audio == styled_again.audio
    assert styled.audio != unstyled.audio
    styled_frames = frames(styled.audio, STEREO)
    restyled_frames = frames(restyled.audio, STEREO)
    assert styled_frames[:change_frame] == restyled_frames[:change_frame]
    # Note (Junnan Li): Both sessions draw the same noise, so a new style may leave a frame's sampled codes unchanged; it must change the stream from the update on.
    assert styled_frames[change_frame:] != restyled_frames[change_frame:]
