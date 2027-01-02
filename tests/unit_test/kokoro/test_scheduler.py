# SPDX-License-Identifier: Apache-2.0
"""Kokoro segment ordering, cancellation and empty generation."""

from collections.abc import Iterator

import pytest
import torch

from sglang_omni.models.kokoro.scheduler import KokoroScheduler, split_phonemes
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import OutgoingMessage


@pytest.mark.parametrize("stream", [True, False])
def test_short_final_segment_is_delivered_exactly_once(stream: bool) -> None:
    def segments(text: str, voice: str, speed: float) -> Iterator[torch.Tensor]:
        assert (text, voice, speed) == ("First.\nLast.", "bf_emma", 1.25)
        yield torch.tensor([0.2, 0.3])
        yield torch.tensor([0.1])

    scheduler = KokoroScheduler(segments)
    request = OmniRequest(
        inputs="First.\nLast.",
        params={"stream": stream},
        metadata={"tts_params": {"voice": " BF_EMMA ", "speed": 1.25}},
    )
    result = scheduler.synthesize(StagePayload("r", request, {}))
    assert result.data["sample_rate"] == 24000
    assert result.data["finish_reason"] == "stop"
    if stream:
        assert "audio_waveform" not in result.data
        messages = [scheduler.outbox.get_nowait() for _ in range(2)]
        assert [item.data["audio_waveform_shape"] for item in messages] == [[2], [1]]
        assert all(
            item.request_id == "r" and item.type == "stream" for item in messages
        )
        waveform = b"".join(item.data["audio_waveform"] for item in messages)
    else:
        waveform = result.data["audio_waveform"]
    assert waveform == torch.tensor([0.2, 0.3, 0.1]).numpy().tobytes()
    assert scheduler.outbox.empty()


@pytest.mark.parametrize("stream", [True, False])
def test_abort_discards_inflight_audio_and_stops_next_segment(stream: bool) -> None:
    def segments(text: str, voice: str, speed: float) -> Iterator[torch.Tensor]:
        assert (text, voice, speed) == ("Hello", "af_heart", 1.0)
        scheduler.abort("r")
        yield torch.ones(2)
        pytest.fail("Synthesis continued after cancellation")

    scheduler = KokoroScheduler(segments)
    request = OmniRequest(inputs="Hello", params={"stream": stream})
    payload = StagePayload("r", request, {})
    assert scheduler.synthesize(payload).data == {}
    assert scheduler.outbox.empty()


def test_empty_generation_is_not_a_successful_empty_stream() -> None:
    def segments(text: str, voice: str, speed: float) -> Iterator[torch.Tensor]:
        assert (text, voice, speed) == ("Hello", "af_heart", 1.0)
        return iter(())

    scheduler = KokoroScheduler(segments)
    request = OmniRequest(inputs="Hello", params={"stream": True})
    with pytest.raises(ValueError, match="No pronounceable text"):
        scheduler.synthesize(StagePayload("r", request, {}))
    assert scheduler.outbox.empty()


def test_cancel_after_first_stream_message_skips_next_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def segments(text: str, voice: str, speed: float) -> Iterator[torch.Tensor]:
        assert (text, voice, speed) == ("Hello", "af_heart", 1.0)
        yield torch.ones(2)
        pytest.fail("Started a second segment after the client disconnected")

    def disconnect(message: OutgoingMessage) -> None:
        assert message.type == "stream"
        scheduler.abort(message.request_id)

    scheduler = KokoroScheduler(segments)
    monkeypatch.setattr(scheduler.outbox, "put", disconnect)
    request = OmniRequest(inputs="Hello", params={"stream": True})
    scheduler.synthesize(StagePayload("r", request, {}))
    assert scheduler.is_aborted("r")


@pytest.mark.parametrize(
    ("text", "sizes"),
    [
        ("a" * 510, [510]),
        ("a" * 511, [510, 1]),
        ("a" * 508 + " bbb", [508, 3]),
        ("a" * 510 + " " + "b" * 511, [510, 510, 1]),
    ],
)
def test_phoneme_windows_preserve_the_last_syllable(
    text: str, sizes: list[int]
) -> None:
    segments = list(split_phonemes(text, 510))
    assert [len(segment) for segment in segments] == sizes
    assert "".join(segments) == text.replace(" ", "")
