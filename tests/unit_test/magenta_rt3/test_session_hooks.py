# SPDX-License-Identifier: Apache-2.0
import threading

import numpy as np
import pytest
import torch

from sglang_omni.models.magenta_rt3.controls import StyleResolver
from sglang_omni.models.magenta_rt3.session_hooks import (
    APPLY_FROM_SAMPLE,
    IngestHooks,
    MagentaRT3Hooks,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.proto.streams import (
    CONFIGURE,
    CONTROL,
    PCM16,
    PCM16_STEREO,
    SESSION_CONTROL,
)
from sglang_omni.scheduling.session import AppendArrival, SessionAppend, SessionContext
from tests.unit_test.magenta_rt3.conftest import (
    FakeMusicCoCa,
    create_engine,
    music_like_input,
)

FRAME_SAMPLES = 1920


def pcm16(waveform: torch.Tensor) -> bytes:
    """The left channel of [frames, 1920, 2] float samples as mono PCM16."""
    samples = (waveform[..., 0].reshape(-1) * 32767).round().to(torch.int16)
    return samples.numpy().astype("<i2").tobytes()


def stereo_pcm16(waveform: torch.Tensor) -> bytes:
    """[frames, 1920, 2] float samples as interleaved stereo PCM16."""
    samples = (waveform.reshape(-1) * 32767).round().to(torch.int16)
    return samples.numpy().astype("<i2").tobytes()


class Session:
    def __init__(
        self,
        ingest: IngestHooks,
        generate: MagentaRT3Hooks,
        name: str,
        sampling: dict,
        output_channels: int = 1,
    ):
        self.ingest = ingest
        self.generate = generate
        self.identity = SessionIdentity(name)
        self.emitted: list[TimedChunk] = []
        self.seq = 0
        request = OmniRequest(
            inputs=None,
            params={
                "sampling": sampling,
                "instructions": None,
                "output_channels": output_channels,
            },
        )
        ingest.open(self.identity, request)
        generate.open(self.identity, request)

    def ingest_unit(
        self, pcm: bytes, eos: bool = False, chunk_format: str = PCM16
    ) -> SessionAppend:
        chunk = TimedChunk(
            "audio", self.seq * 40.0, 40.0, self.seq, pcm, format=chunk_format, eos=eos
        )
        context = SessionContext(
            session_identity=self.identity,
            cancelled=threading.Event(),
            emit=self.emitted.append,
        )
        payload = self.ingest.append(
            chunk,
            StagePayload(
                request_id=f"{self.identity.id}-{self.seq}",
                request=OmniRequest(inputs=None),
                data={},
            ),
            context,
        )
        self.seq += 1
        return SessionAppend(chunk=chunk, payload=payload, context=context)

    def configure(
        self,
        sampling: dict,
        instructions: str | None = None,
        apply_from_unit: int | None = None,
    ) -> None:
        apply_from_sample = (
            self.seq if apply_from_unit is None else apply_from_unit
        ) * FRAME_SAMPLES
        self.ingest.control(
            self.identity,
            TimedChunk(
                CONTROL,
                0,
                0,
                0,
                {
                    "type": CONFIGURE,
                    "sampling": sampling,
                    "instructions": instructions,
                    APPLY_FROM_SAMPLE: apply_from_sample,
                },
                format=SESSION_CONTROL,
            ),
        )

    def output(self, chunk_format: str) -> list[np.ndarray]:
        return [
            np.frombuffer(chunk.payload, "<i2")
            for chunk in self.emitted
            if chunk.format == chunk_format
        ]


@pytest.fixture
def hooks():
    return IngestHooks(StyleResolver(FakeMusicCoCa())), MagentaRT3Hooks(
        create_engine(max_rows=2), gather_window_ms=0.0
    )


def test_output_answers_every_input_frame_once_the_end_flushes_the_encoder(hooks):
    ingest, generate = hooks
    mono_session = Session(ingest, generate, "mono", {})
    stereo_session = Session(ingest, generate, "stereo", {}, output_channels=2)
    waveform = music_like_input(4, seed=0)
    for frame in range(4):
        unit = pcm16(waveform[frame : frame + 1])
        generate.append_batch(
            [mono_session.ingest_unit(unit), stereo_session.ingest_unit(unit)]
        )
    generate.append_batch(
        [
            mono_session.ingest_unit(b"", eos=True),
            stereo_session.ingest_unit(b"", eos=True),
        ]
    )
    stereo = stereo_session.output(PCM16_STEREO)
    mono = mono_session.output(PCM16)
    assert mono_session.output(PCM16_STEREO) == stereo_session.output(PCM16) == []
    assert [len(unit) for unit in stereo] == [0] + [2 * FRAME_SAMPLES] * 4
    assert [len(unit) for unit in mono] == [0] + [FRAME_SAMPLES] * 4
    assert not stereo[1].any()
    assert np.concatenate(stereo[2:]).any()
    for stereo_unit, mono_unit in zip(stereo, mono):
        pairs = stereo_unit.reshape(-1, 2).astype(np.int32)
        assert np.array_equal(mono_unit, np.floor_divide(pairs.sum(axis=1), 2))
    for session in (mono_session, stereo_session):
        starts = [chunk.t_start_ms for chunk in session.emitted]
        assert starts == [0.0, 0.0, 40.0, 80.0, 120.0]


def test_stereo_input_reaches_the_encoder_per_channel(hooks, monkeypatch):
    ingest, generate = hooks
    duplicated = Session(ingest, generate, "duplicated", {})
    left_only = Session(ingest, generate, "left", {})
    waveform = music_like_input(3, seed=0)
    left_waveform = waveform.clone()
    left_waveform[..., 1] = 0
    slots = generate.engine.slots
    encode_step = slots.encode_step
    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []

    def record_encode_step(step_input, slot_indices):
        codes = encode_step(step_input, slot_indices)
        encoded.append((step_input[: len(slot_indices)].clone(), codes.clone()))
        return codes

    monkeypatch.setattr(slots, "encode_step", record_encode_step)
    for frame in range(3):
        generate.append_batch(
            [
                duplicated.ingest_unit(pcm16(waveform[frame : frame + 1])),
                left_only.ingest_unit(
                    stereo_pcm16(left_waveform[frame : frame + 1]),
                    chunk_format=PCM16_STEREO,
                ),
            ]
        )
    for frame, (step_input, _) in enumerate(encoded):
        quantized = torch.round(waveform[frame, :, 0] * 32767) / 32768
        torch.testing.assert_close(step_input[0, :, 0], quantized)
        torch.testing.assert_close(step_input[0, :, 1], quantized)
        torch.testing.assert_close(step_input[1, :, 0], quantized)
        assert not step_input[1, :, 1].any()
    for _, codes in encoded[1:]:
        assert not torch.equal(codes[0], codes[1])


def test_stereo_units_must_hold_whole_stereo_frames(hooks):
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {})
    with pytest.raises(ValueError, match="whole 40 ms frames"):
        session.ingest_unit(bytes(FRAME_SAMPLES * 2), chunk_format=PCM16_STEREO)
    waveform = session.ingest_unit(
        bytes(FRAME_SAMPLES * 4), chunk_format=PCM16_STEREO
    ).payload.data["waveform"]
    assert waveform.shape == (1, FRAME_SAMPLES, 2)


def test_a_control_change_takes_effect_on_the_next_unit(hooks):
    ingest, generate = hooks
    steady = Session(ingest, generate, "steady", {})
    changed = Session(ingest, generate, "changed", {})
    waveform = music_like_input(7, seed=0)
    codes: list[list[torch.Tensor]] = []
    for frame in range(7):
        if frame == 4:
            changed.configure(
                {
                    "seed": 1234,
                    "magenta_rt3": {"role": "drums", "style_tokens": [3] * 12},
                }
            )
        else:
            pass
        unit = pcm16(waveform[frame : frame + 1])
        generate.append_batch([steady.ingest_unit(unit), changed.ingest_unit(unit)])
        codes.append(
            [
                generate.engine.state.output_codes[
                    generate.states[session.identity].row
                ].clone()
                for session in (steady, changed)
            ]
        )
    # Note (Junnan Li): Unit 4 answers frame 3, so an update made before frame 4 first shows in unit 5's step.
    for frame in range(1, 5):
        assert torch.equal(*codes[frame])
    assert not torch.equal(*codes[5])


def test_controls_ride_only_on_the_unit_after_a_change(hooks):
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {"seed": 3})
    silence = bytes(FRAME_SAMPLES * 2)
    assert session.ingest_unit(silence).payload.data["controls"]["seed"] == 3
    assert session.ingest_unit(silence).payload.data["controls"] is None
    session.configure({"seed": 3})
    assert session.ingest_unit(silence).payload.data["controls"] is None
    assert session.ingest_unit(silence).payload.data["controls"] is None
    session.configure({"seed": 4})
    assert session.ingest_unit(silence).payload.data["controls"] is None
    assert session.ingest_unit(silence).payload.data["controls"]["seed"] == 4


def test_bad_audio_or_controls_fail_only_their_session(hooks):
    ingest, generate = hooks
    broken = Session(ingest, generate, "broken", {})
    healthy = Session(ingest, generate, "healthy", {})
    with pytest.raises(ValueError, match="whole 40 ms frames"):
        broken.ingest_unit(bytes(FRAME_SAMPLES))
    with pytest.raises(ValueError):
        broken.configure({"top_k": 0})
    generate.append_batch([healthy.ingest_unit(bytes(FRAME_SAMPLES * 2))])
    generate.append_batch([healthy.ingest_unit(bytes(FRAME_SAMPLES * 2))])
    assert [len(unit) for unit in healthy.output(PCM16)] == [0, FRAME_SAMPLES]


def test_an_empty_end_of_input_emits_the_flushed_last_answer(hooks):
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {})
    generate.append_batch([session.ingest_unit(bytes(FRAME_SAMPLES * 2))])
    generate.append_batch([session.ingest_unit(b"", eos=True)])
    final = [chunk for chunk in session.emitted if chunk.format == PCM16][-1]
    assert final.eos and len(final.payload) == FRAME_SAMPLES * 2


def test_a_text_style_update_rides_on_the_next_unit(hooks):
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {})
    silence = bytes(FRAME_SAMPLES * 2)
    session.ingest_unit(silence)
    session.configure({}, instructions="warm jazz")
    session.ingest_unit(silence)
    controls = session.ingest_unit(silence).payload.data["controls"]
    assert controls["style_tokens"][6:] == [-1] * 6
    assert controls["style_tokens"][:6] != [-1] * 6


def test_an_update_applies_from_its_input_position_not_on_arrival(hooks):
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {"seed": 1})
    silence = bytes(FRAME_SAMPLES * 2)
    session.ingest_unit(silence)
    # Units 1 and 2 were accepted before the update and still wait in the runtime's buffer; unit 4 answers frame 3.
    session.configure({"seed": 2}, apply_from_unit=3)
    session.configure({"seed": 3}, apply_from_unit=3)
    for _ in range(3):
        assert session.ingest_unit(silence).payload.data["controls"] is None
    assert session.ingest_unit(silence).payload.data["controls"]["seed"] == 3


def test_the_gather_window_waits_only_for_streams_due_by_the_deadline(hooks):
    """A stream's next unit is due one unit after its last; new, ended, stopped and off-phase sessions are not waited for."""
    _, generate = hooks
    now_seconds = 100.0

    def arrived_ms_ago(milliseconds: float, eos: bool = False) -> AppendArrival:
        return AppendArrival(
            arrival_seconds=now_seconds - milliseconds / 1000,
            duration_ms=40.0,
            eos=eos,
        )

    latest_arrivals = {
        SessionIdentity("no unit yet"): None,
        SessionIdentity("due in 5 ms"): arrived_ms_ago(35),
        SessionIdentity("due at the deadline"): arrived_ms_ago(30),
        SessionIdentity("due in 15 ms"): arrived_ms_ago(25),
        SessionIdentity("15 ms overdue"): arrived_ms_ago(55),
        SessionIdentity("half a unit overdue"): arrived_ms_ago(60),
        SessionIdentity("25 ms overdue"): arrived_ms_ago(65),
        SessionIdentity("ended"): arrived_ms_ago(35, eos=True),
    }

    assert generate.sessions_to_wait_for(
        latest_arrivals, now_seconds, now_seconds + 0.010
    ) == {
        SessionIdentity("due in 5 ms"),
        SessionIdentity("due at the deadline"),
        SessionIdentity("15 ms overdue"),
        SessionIdentity("half a unit overdue"),
    }


@pytest.mark.parametrize("output_channels", [1, 2])
def test_single_format_batch_emits_the_same_samples_as_a_mixed_batch(
    output_channels: int,
) -> None:
    waveform = music_like_input(3, seed=1)
    chunk_format = PCM16_STEREO if output_channels == 2 else PCM16
    ingest_single = IngestHooks(StyleResolver(FakeMusicCoCa()))
    generate_single = MagentaRT3Hooks(create_engine(max_rows=2), gather_window_ms=0.0)
    single_session = Session(
        ingest_single, generate_single, "single", {}, output_channels=output_channels
    )

    ingest_mixed = IngestHooks(StyleResolver(FakeMusicCoCa()))
    generate_mixed = MagentaRT3Hooks(create_engine(max_rows=2), gather_window_ms=0.0)
    mixed_stereo = Session(ingest_mixed, generate_mixed, "s", {}, output_channels=2)
    mixed_mono = Session(ingest_mixed, generate_mixed, "m", {}, output_channels=1)

    for frame in range(3):
        stereo_unit = stereo_pcm16(waveform[frame : frame + 1])
        mono_unit = pcm16(waveform[frame : frame + 1])
        generate_single.append_batch(
            [
                single_session.ingest_unit(
                    stereo_unit if output_channels == 2 else mono_unit,
                    chunk_format=chunk_format,
                )
            ]
        )
        generate_mixed.append_batch(
            [
                mixed_stereo.ingest_unit(stereo_unit, chunk_format=PCM16_STEREO),
                mixed_mono.ingest_unit(mono_unit),
            ]
        )
    generate_single.append_batch(
        [single_session.ingest_unit(b"", chunk_format=chunk_format, eos=True)]
    )
    generate_mixed.append_batch(
        [
            mixed_stereo.ingest_unit(b"", chunk_format=PCM16_STEREO, eos=True),
            mixed_mono.ingest_unit(b"", eos=True),
        ]
    )
    reference = mixed_stereo if output_channels == 2 else mixed_mono
    for single_unit, mixed_unit in zip(
        single_session.output(chunk_format),
        reference.output(chunk_format),
        strict=True,
    ):
        assert np.array_equal(single_unit, mixed_unit)


def test_next_batch_does_not_overwrite_priming_batch_input_buffer(
    hooks, monkeypatch
) -> None:
    """A priming-only batch skips D2H sync, so the next batch must not overwrite the input buffer handed to engine.step."""
    ingest, generate = hooks
    session = Session(ingest, generate, "a", {})
    waveform = music_like_input(2, seed=2)
    step = generate.engine.step
    captured_inputs: list[torch.Tensor] = []

    def record_step(rows: list[int], frame_input: torch.Tensor) -> torch.Tensor:
        captured_inputs.append(frame_input)
        return step(rows, frame_input)

    monkeypatch.setattr(generate.engine, "step", record_step)
    generate.append_batch([session.ingest_unit(pcm16(waveform[0:1]))])
    priming_snapshot = captured_inputs[0].clone()
    generate.append_batch([session.ingest_unit(pcm16(waveform[1:2]))])
    assert not torch.equal(priming_snapshot, captured_inputs[1])
    assert torch.equal(captured_inputs[0], priming_snapshot)
