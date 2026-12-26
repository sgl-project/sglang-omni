# SPDX-License-Identifier: Apache-2.0
"""The stages around the LM keep per-call codec state and hand the prompt on once."""

import threading

import numpy as np
import pytest
import torch

from sglang_omni.models.personaplex.architecture import SAMPLES_PER_FRAME
from sglang_omni.models.personaplex.mimi_decode_graph import MimiDecodeSlots
from sglang_omni.models.personaplex.payload_types import PersonaPlexState
from sglang_omni.models.personaplex.session_hooks import (
    AGENT_FRAMES,
    PERSONAPLEX_REPLY,
    Code2WavHooks,
    MimiEncodeHooks,
    PreprocessingHooks,
    pcm16_to_waveform,
    waveform_to_pcm16,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext

CALL = SessionIdentity("call")
PROMPT_IDS = [11, 12, 13]


def context(emitted: list[TimedChunk]) -> SessionContext:
    return SessionContext(
        session_identity=CALL, cancelled=threading.Event(), emit=emitted.append
    )


def unit(index: int, pcm: bytes = b"", *, eos: bool = False) -> TimedChunk:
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

    hooks = open_hooks(MimiEncodeHooks(random_codec, torch.device("cpu"), num_slots=1))
    streamed = []
    for index in range(frames):
        state = PersonaPlexState(
            waveform=waveform[
                index * SAMPLES_PER_FRAME : (index + 1) * SAMPLES_PER_FRAME
            ],
            voice_waveform=voice if index == 0 else None,
        )
        unit_payload = payload(state)
        hooks.append_batch(
            [
                SessionAppend(
                    chunk=unit(index), payload=unit_payload, context=context([])
                )
            ]
        )
        encoded = PersonaPlexState.from_dict(unit_payload.data)
        assert encoded.waveform is None and encoded.voice_waveform is None
        assert (encoded.voice_codes is not None) == (index == 0)
        streamed.append(encoded.user_codes)
    hooks.close(CALL)

    assert torch.equal(torch.cat(streamed), whole)


def encode_alone(codec, units: list[torch.Tensor]) -> torch.Tensor:
    """One session's units encoded on its own batch-1 state → codes [F, 8]."""
    state = codec.init_encode_state(batch_size=1)
    return torch.cat(
        [codec.encode_step(waveform.view(1, 1, -1), state)[0].T for waveform in units]
    )


def test_batched_sessions_encode_as_if_alone(small_context_codec):
    """Sessions sharing encode steps at different offsets, past the attention ring, with a slot reused after warm-up and after a close, each get the codes of their own batch-1 stream."""
    codec = small_context_codec
    # a and b start three units apart; b's third unit holds two frames, so it encodes apart from a's one-frame unit of that step. c opens after a closes, takes a's slot and ends with an empty end of input.
    schedule = {
        SessionIdentity("a"): (0, [1] * 8),
        SessionIdentity("b"): (3, [1, 1, 2, 1, 1, 1, 1, 1, 1, 1]),
        SessionIdentity("c"): (8, [1, 1, 1, 1, 0]),
    }
    generator = torch.Generator().manual_seed(0)
    units = {
        session: [
            torch.randn(frames * SAMPLES_PER_FRAME, generator=generator) * 0.3
            for frames in frame_counts
        ]
        for session, (_, frame_counts) in schedule.items()
    }
    hooks = MimiEncodeHooks(codec, torch.device("cpu"), num_slots=2)
    hooks.warm_up_serving_thread()
    encode_shapes: list[tuple[int, int]] = []
    encode_rows = hooks.encode_rows

    def recording_encode_rows(waveform_B1T, slot_indices):
        encode_shapes.append((len(slot_indices), waveform_B1T.shape[-1]))
        return encode_rows(waveform_B1T, slot_indices)

    hooks.encode_rows = recording_encode_rows
    streamed: dict[SessionIdentity, list[torch.Tensor]] = {
        session: [] for session in schedule
    }
    slots: dict[SessionIdentity, int] = {}
    for step in range(13):
        appends = []
        for session, (start, frame_counts) in schedule.items():
            index = step - start
            if index == 0:
                hooks.open(session, OmniRequest(inputs=None))
                slots[session] = hooks.slots[session]
            else:
                pass
            if 0 <= index < len(frame_counts):
                chunk = TimedChunk(
                    "audio",
                    80.0 * index,
                    80.0 * frame_counts[index],
                    index,
                    b"",
                    "pcm16",
                    index == len(frame_counts) - 1,
                )
                appends.append(
                    SessionAppend(
                        chunk=chunk,
                        payload=payload(
                            PersonaPlexState(waveform=units[session][index])
                        ),
                        context=SessionContext(
                            session_identity=session,
                            cancelled=threading.Event(),
                            emit=lambda chunk: None,
                        ),
                    )
                )
            else:
                pass
        for append, unit_payload in zip(
            appends, hooks.append_batch(appends), strict=True
        ):
            encoded = PersonaPlexState.from_dict(unit_payload.data)
            assert encoded.waveform is None
            streamed[append.context.session_identity].append(encoded.user_codes)
        for session, (start, frame_counts) in schedule.items():
            if step == start + len(frame_counts) - 1:
                hooks.close(session)
            else:
                pass

    unit_width = SAMPLES_PER_FRAME
    assert encode_shapes == [
        (1, unit_width),  # steps 0-2: a alone
        (1, unit_width),
        (1, unit_width),
        (2, unit_width),  # steps 3-4: a and b
        (2, unit_width),
        (1, unit_width),  # step 5: a's one frame, then b's two
        (1, 2 * unit_width),
        (2, unit_width),  # steps 6-7: a and b; a closes after step 7
        (2, unit_width),
        (2, unit_width),  # steps 8-11: b and c
        (2, unit_width),
        (2, unit_width),
        (2, unit_width),
        (1, unit_width),  # step 12: b; c's empty end of input skips the encoder
    ]
    assert slots[SessionIdentity("c")] == slots[SessionIdentity("a")]
    assert slots[SessionIdentity("b")] != slots[SessionIdentity("a")]
    for session, session_units in units.items():
        codes = torch.cat(streamed[session])
        assert torch.equal(
            codes,
            encode_alone(
                codec, [waveform for waveform in session_units if waveform.numel()]
            ),
        )
    assert streamed[SessionIdentity("c")][-1].shape == (0, 8)
    assert hooks.slots == {} and len(hooks.free_slots) == 2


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
    encode = MimiEncodeHooks(random_codec, torch.device("cpu"), num_slots=2)
    decode = Code2WavHooks(decode_slots(random_codec, 1))
    encode.warm_up_serving_thread()
    decode.warm_up_serving_thread()
    assert encode.slots == {} and len(encode.free_slots) == 2
    assert decode.states == {}
    assert decode.decode_slots.active_slot_count == 0
