# SPDX-License-Identifier: Apache-2.0
"""The stages around the LM keep per-call codec state and hand the prompt on once."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.personaplex import mimi_encode_graph
from sglang_omni.models.personaplex.architecture import SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.components.mimi import MimiCodec
from sglang_omni.models.personaplex.mimi_decode_graph import MimiDecodeSlots
from sglang_omni.models.personaplex.mimi_encode_graph import capture_mimi_encoders
from sglang_omni.models.personaplex.payload_types import (
    INPUT_END_FORMAT,
    UNIT_FORMAT,
    PersonaPlexState,
)
from sglang_omni.models.personaplex.session_hooks import (
    AGENT_FRAMES,
    CALLER_FRAMES,
    PERSONAPLEX_REPLY,
    SILENCES_AGENT,
    Code2WavHooks,
    MimiEncodeHooks,
    PreprocessingHooks,
    pcm16_to_waveform,
    waveform_to_pcm16,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from tests.unit_test.fixtures.accelerator import require_device_streams

CALL = SessionIdentity("call")
PROMPT_IDS = [11, 12, 13]


def context(emitted: list[TimedChunk]) -> SessionContext:
    return SessionContext(
        session_identity=CALL, cancelled=threading.Event(), emit=emitted.append
    )


def unit(
    index: int, pcm: bytes | dict[str, bytes | bool] = b"", *, eos: bool = False
) -> TimedChunk:
    return TimedChunk("audio", 80.0 * index, 80.0, index, pcm, "pcm16", eos)


def payload(state: PersonaPlexState | None = None) -> StagePayload:
    return StagePayload(
        "unit",
        request=OmniRequest(inputs=None),
        data={} if state is None else state.to_dict(),
    )


def open_hooks(hooks):
    hooks.open(CALL, OmniRequest(inputs=None))
    return hooks


def test_a_silencing_unit_keeps_the_callers_audio_and_flags_that_unit_only() -> None:
    hooks = open_hooks(PreprocessingHooks(lambda request: PersonaPlexState()))
    pcm = waveform_to_pcm16(torch.linspace(-0.5, 0.5, SAMPLES_PER_FRAME))
    states = []
    for index, unit_audio in enumerate((pcm, {"pcm": pcm, SILENCES_AGENT: True}, pcm)):
        unit_payload = payload()
        hooks.append(unit(index, unit_audio), unit_payload, context([]))
        states.append(PersonaPlexState.from_dict(unit_payload.data))

    assert [state.silences_agent for state in states] == [False, True, False]
    assert torch.equal(states[1].waveform, states[0].waveform)


def test_only_the_first_unit_carries_the_prompt():
    hooks = open_hooks(
        PreprocessingHooks(lambda request: PersonaPlexState(text_prompt_ids=PROMPT_IDS))
    )
    waveform = torch.linspace(-0.5, 0.5, SAMPLES_PER_FRAME)
    states = []
    for index in range(2):
        unit_payload = payload()
        hooks.append(
            unit(index, waveform_to_pcm16(waveform)), unit_payload, context([])
        )
        states.append(PersonaPlexState.from_dict(unit_payload.data))
    hooks.close(CALL)

    assert states[0].text_prompt_ids == PROMPT_IDS
    assert states[1].text_prompt_ids == []
    torch.testing.assert_close(states[1].waveform, waveform, atol=1e-4, rtol=0)


def test_units_must_be_whole_frames_of_pcm16():
    with pytest.raises(ValueError, match="whole 80 ms frames"):
        pcm16_to_waveform(unit(0, b"\0\0" * 10))
    with pytest.raises(ValueError, match="pcm16"):
        pcm16_to_waveform(TimedChunk("audio", 0.0, 0.0, 0, b"", format="wav"))
    with pytest.raises(ValueError, match="whole 80 ms frames"):
        pcm16_to_waveform(unit(0))
    end = TimedChunk("audio", 0.0, 0.0, 0, b"", "pcm16", eos=True)
    assert pcm16_to_waveform(end).numel() == 0


def test_streaming_encode_matches_the_whole_recording(random_codec):
    frames = 3
    waveform = pcm16_to_waveform(
        unit(0, waveform_to_pcm16(torch.randn(frames * SAMPLES_PER_FRAME) * 0.3))
    )
    whole = random_codec.encode(waveform.view(1, 1, -1))[0].T
    voice = torch.randn(2 * SAMPLES_PER_FRAME) * 0.3

    hooks = open_hooks(MimiEncodeHooks(random_codec, torch.device("cpu")))
    streamed = []
    for index in range(frames):
        state = PersonaPlexState(
            waveform=waveform[
                index * SAMPLES_PER_FRAME : (index + 1) * SAMPLES_PER_FRAME
            ],
            voice_waveform=voice if index == 0 else None,
        )
        unit_payload = payload(state)
        hooks.append(unit(index), unit_payload, context([]))
        encoded = PersonaPlexState.from_dict(unit_payload.data)
        assert encoded.waveform is None and encoded.voice_waveform is None
        assert (encoded.voice_codes is not None) == (index == 0)
        streamed.append(encoded.user_codes)
    hooks.close(CALL)

    assert torch.equal(torch.cat(streamed), whole)


def test_an_encoder_with_its_own_session_node_emits_what_it_would_hand_on(
    random_codec: MimiCodec,
) -> None:
    waveform = torch.randn(SAMPLES_PER_FRAME) * 0.3
    handed_on, emitted = payload(PersonaPlexState(waveform=waveform)), []
    last = payload(PersonaPlexState(waveform=waveform))
    open_hooks(MimiEncodeHooks(random_codec, torch.device("cpu"))).append(
        unit(0), handed_on, context([])
    )
    open_hooks(
        MimiEncodeHooks(random_codec, torch.device("cpu"), emits_caller_frames=True)
    ).append(unit(0), last, context(emitted))

    assert last.data == {}
    assert [(chunk.format, chunk.seq) for chunk in emitted] == [(CALLER_FRAMES, 0)]
    codes = PersonaPlexState.from_dict(emitted[0].payload).user_codes
    assert codes.shape == (1, 8)
    assert torch.equal(codes, PersonaPlexState.from_dict(handed_on.data).user_codes)


def test_a_moshi_call_encodes_from_its_second_frame(random_codec) -> None:
    """Moshi skips a call's first frame and matches whole-waveform encoding from frame 1."""
    frames = 3
    waveform = torch.randn(frames * SAMPLES_PER_FRAME) * 0.3
    after_first = random_codec.encode(waveform[SAMPLES_PER_FRAME:].view(1, 1, -1))
    hooks = open_hooks(MimiEncodeHooks(random_codec, torch.device("cpu")))

    streamed = []
    for index in range(frames):
        start = index * SAMPLES_PER_FRAME
        state = PersonaPlexState(
            waveform=waveform[start : start + SAMPLES_PER_FRAME], moshi=index == 0
        )
        unit_payload = payload(state)
        hooks.append(unit(index), unit_payload, context([]))
        streamed.append(PersonaPlexState.from_dict(unit_payload.data).user_codes)
    hooks.close(CALL)

    assert streamed[0].shape == (0, 8)
    assert torch.equal(torch.cat(streamed), after_first[0].T)


@pytest.mark.parametrize("is_last_unit_empty", [False, True])
def test_overlapped_encode_emits_each_unit_and_sends_the_count_ahead(
    random_codec, is_last_unit_empty: bool
) -> None:
    waveform = torch.randn(2 * SAMPLES_PER_FRAME) * 0.3
    whole = random_codec.encode(waveform.view(1, 1, -1))[0].T
    hooks = open_hooks(
        MimiEncodeHooks(random_codec, torch.device("cpu"), overlaps_units=True)
    )
    chunks = [unit(0), unit(1, eos=not is_last_unit_empty)]
    waveforms = list(waveform.split(SAMPLES_PER_FRAME))
    if is_last_unit_empty:
        chunks.append(TimedChunk("audio", 160.0, 0.0, 2, b"", "pcm16", eos=True))
        waveforms.append(torch.zeros(0))
    else:
        pass
    emitted: list[TimedChunk] = []
    for chunk, unit_waveform in zip(chunks, waveforms, strict=True):
        unit_payload = payload(PersonaPlexState(waveform=unit_waveform))
        hooks.append(chunk, unit_payload, context(emitted))
        assert unit_payload.data == {}
    hooks.close(CALL)

    assert [chunk.format for chunk in emitted] == [
        UNIT_FORMAT,
        UNIT_FORMAT,
        INPUT_END_FORMAT,
    ]
    assert not any(chunk.eos for chunk in emitted)
    assert emitted[-1].payload == {"unit_count": 2}
    codes = [
        PersonaPlexState.from_dict(chunk.payload).user_codes for chunk in emitted[:2]
    ]
    assert torch.equal(torch.cat(codes), whole)


@pytest.mark.parametrize("units_before_input_end", [0, 1, 3])
def test_overlapped_decode_ends_once_after_the_last_unit(
    random_codec, units_before_input_end: int
) -> None:
    codes = torch.randint(0, 2048, (3, 8))
    whole = random_codec.decode(codes.T[None])[0, 0]
    chunks = [
        replace(
            unit(index),
            payload=PersonaPlexState(codes=codes[index : index + 1]).to_dict(),
            format=UNIT_FORMAT,
        )
        for index in range(3)
    ]
    input_end = replace(unit(3), payload={"unit_count": 3}, format=INPUT_END_FORMAT)
    chunks.insert(units_before_input_end, input_end)
    hooks = open_hooks(Code2WavHooks(decode_slots(random_codec, 1)))
    emitted: list[TimedChunk] = []
    for chunk in chunks:
        hooks.append_batch(
            [SessionAppend(chunk=chunk, payload=payload(), context=context(emitted))]
        )

    assert [chunk.eos for chunk in emitted] == [False, False, False, True]
    pcm = b"".join(chunk.payload["pcm"] for chunk in emitted)
    spoken = pcm16_to_waveform(unit(0, pcm))
    torch.testing.assert_close(spoken, whole.clamp(-1, 1), atol=1e-3, rtol=0)


def encode_units(
    hooks: MimiEncodeHooks, session: SessionIdentity, units: list[torch.Tensor]
) -> torch.Tensor:
    codes = []
    for index, waveform in enumerate(units):
        unit_payload = payload(PersonaPlexState(waveform=waveform))
        session_context = SessionContext(
            session_identity=session, cancelled=threading.Event(), emit=lambda _: None
        )
        hooks.append(unit(index), unit_payload, session_context)
        codes.append(PersonaPlexState.from_dict(unit_payload.data).user_codes)
    return torch.cat(codes)


class EagerEncoder:
    def __init__(self, codec: MimiCodec) -> None:
        self.codec = codec
        self.state = codec.init_encode_state(batch_size=1)
        self.encoded_frames = 0

    def encode_frame(self, waveform: torch.Tensor) -> torch.Tensor:
        self.encoded_frames += 1
        return self.codec.encode_step(waveform, self.state)


def test_calls_take_turns_on_a_captured_encoder_from_a_fresh_state(
    random_codec: MimiCodec,
) -> None:
    encoder = EagerEncoder(random_codec)
    hooks = MimiEncodeHooks(random_codec, torch.device("cpu"), [encoder])
    hooks.warm_up_serving_thread()
    assert encoder.encoded_frames == 1
    for call_index in range(2):
        waveform = torch.randn(4 * SAMPLES_PER_FRAME) * 0.3
        session = SessionIdentity(f"call-{call_index}")
        hooks.open(session, OmniRequest(inputs=None))
        assert hooks.free_encoders == []
        streamed = encode_units(
            hooks,
            session,
            list(
                waveform.split(
                    [SAMPLES_PER_FRAME, 2 * SAMPLES_PER_FRAME, SAMPLES_PER_FRAME]
                )
            ),
        )
        hooks.close(session)
        assert hooks.free_encoders == [encoder]
        assert torch.equal(streamed, random_codec.encode(waveform.view(1, 1, -1))[0].T)
    assert encoder.encoded_frames == 1 + 2 * 2


def test_platforms_without_encode_graphs_capture_no_encoder(
    random_codec: MimiCodec, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        mimi_encode_graph,
        "current_platform",
        SimpleNamespace(enable_mimi_encode_graph=lambda: False),
    )
    assert capture_mimi_encoders(random_codec, num_sessions=2) == []


@pytest.mark.accelerator
def test_replayed_encode_matches_eager_for_interleaved_and_later_calls(
    random_codec: MimiCodec,
) -> None:
    device = require_device_streams(frozenset({"xpu"}))
    codec = random_codec.to(device)
    replayed = MimiEncodeHooks(
        codec, device, capture_mimi_encoders(codec, num_sessions=2)
    )
    eager = MimiEncodeHooks(codec, device)
    assert len(replayed.free_encoders) == 2 and eager.free_encoders == []
    generator = torch.Generator().manual_seed(7)
    # The first round runs past the transformer's 250-step ring.
    for round_index, num_frames in enumerate((140, 6)):
        sessions = [SessionIdentity(f"{name}-{round_index}") for name in "ab"]
        waveforms = [
            (
                torch.randn(num_frames * SAMPLES_PER_FRAME, generator=generator) * 0.3
            ).split(SAMPLES_PER_FRAME)
            for _ in sessions
        ]
        codes = {}
        for name, hooks in (("replayed", replayed), ("eager", eager)):
            for session in sessions:
                hooks.open(session, OmniRequest(inputs=None))
            codes[name] = torch.stack(
                [
                    encode_units(hooks, session, [waveform[frame]])
                    for frame in range(num_frames)
                    for session, waveform in zip(sessions, waveforms, strict=True)
                ]
            )
            for session in sessions:
                hooks.close(session)
        assert torch.equal(codes["replayed"], codes["eager"])


def decode_slots(codec, num_slots: int) -> MimiDecodeSlots:
    return MimiDecodeSlots(
        codec,
        num_slots=num_slots,
        max_batch_size=num_slots,
        max_graph_frames=0,
        max_chunk_frames=2,
    )


def test_code2wav_decodes_sessions_together_and_emits_each_unit_once(random_codec):
    sessions = [SessionIdentity("a"), SessionIdentity("b")]
    frames_per_unit = {sessions[0]: [2, 1, 1], sessions[1]: [1, 1, 2]}
    codes = {session: torch.randint(0, 2048, (4, 8)) for session in sessions}
    hooks = Code2WavHooks(decode_slots(random_codec, 2))
    emitted: dict[SessionIdentity, list[TimedChunk]] = {}
    for session in sessions:
        hooks.open(session, OmniRequest(inputs=None))
        emitted[session] = []
    starts = dict.fromkeys(sessions, 0)
    for index in range(3):
        appends = []
        for session in sessions:
            count = frames_per_unit[session][index]
            start = starts[session]
            starts[session] += count
            state = PersonaPlexState(
                codes=codes[session][start : start + count], text=f"w{index} "
            )
            appends.append(
                SessionAppend(
                    chunk=unit(index, eos=index == 2),
                    payload=payload(state),
                    context=SessionContext(
                        session_identity=session,
                        cancelled=threading.Event(),
                        emit=emitted[session].append,
                    ),
                )
            )
        hooks.append_batch(appends)
    for session in sessions:
        hooks.close(session)

    for session in sessions:
        chunks = emitted[session]
        whole = random_codec.decode(codes[session].T[None])[0, 0]
        streamed = np.frombuffer(
            b"".join(chunk.payload["pcm"] for chunk in chunks), dtype="<i2"
        )
        expected = np.frombuffer(waveform_to_pcm16(whole), dtype="<i2")
        assert np.abs(streamed.astype(np.int32) - expected).max() <= 1
        assert [chunk.payload["text"] for chunk in chunks] == ["w0 ", "w1 ", "w2 "]
        assert [chunk.eos for chunk in chunks] == [False, False, True]
        widths = [80.0 * count for count in frames_per_unit[session]]
        assert [chunk.t_start_ms for chunk in chunks] == [
            0.0,
            widths[0],
            sum(widths[:2]),
        ]


def test_relayed_agent_frames_carry_each_frames_tokens_and_audio_energy(random_codec):
    hooks = open_hooks(
        Code2WavHooks(decode_slots(random_codec, 1), relays_agent_frames=True)
    )
    codes = torch.randint(0, 2048, (3, 8))
    emitted: list[TimedChunk] = []
    for index, (start, end) in enumerate([(0, 2), (2, 3)]):
        state = PersonaPlexState(
            codes=codes[start:end], text_ids=list(range(start, end)), text="w"
        )
        hooks.append_batch(
            [
                SessionAppend(
                    chunk=unit(index), payload=payload(state), context=context(emitted)
                )
            ]
        )

    relayed = [chunk for chunk in emitted if chunk.format == AGENT_FRAMES]
    assert [chunk.format for chunk in emitted] == [
        PERSONAPLEX_REPLY,
        AGENT_FRAMES,
    ] * 2
    assert [(chunk.t_start_ms, chunk.duration_ms) for chunk in relayed] == [
        (0.0, 160.0),
        (160.0, 80.0),
    ]
    assert [chunk.payload["text_ids"] for chunk in relayed] == [[0, 1], [2]]
    assert [chunk.payload["audio_codes"] for chunk in relayed] == [
        codes[:2].tolist(),
        codes[2:].tolist(),
    ]
    whole = random_codec.decode(codes.T[None])[0, 0].view(3, SAMPLES_PER_FRAME)
    energies = [energy for chunk in relayed for energy in chunk.payload["audio_energy"]]
    assert np.allclose(energies, (whole**2).sum(dim=1).tolist(), rtol=1e-3)


def test_an_empty_end_of_input_emits_only_the_end(random_codec):
    hooks = open_hooks(Code2WavHooks(decode_slots(random_codec, 1)))
    emitted: list[TimedChunk] = []
    state = PersonaPlexState(codes=torch.zeros(0, 8, dtype=torch.long))
    hooks.append_batch(
        [
            SessionAppend(
                chunk=unit(0, eos=True),
                payload=payload(state),
                context=context(emitted),
            )
        ]
    )
    assert [(chunk.eos, chunk.payload) for chunk in emitted] == [
        (True, {"text": "", "pcm": b""})
    ]


def test_warm_up_runs_both_codecs_and_opens_no_call(random_codec):
    encode = MimiEncodeHooks(random_codec, torch.device("cpu"))
    decode = Code2WavHooks(decode_slots(random_codec, 1))
    encode.warm_up_serving_thread()
    decode.warm_up_serving_thread()
    assert encode.states == {} and decode.states == {}
    assert decode.decode_slots.active_slot_count == 0
