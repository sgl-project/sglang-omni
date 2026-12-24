# SPDX-License-Identifier: Apache-2.0
"""Vocoder sessions: shared per-voice stream caches, turn resets and failed opens."""

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components import tts_runtime as tts_runtime_module
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SAMPLES_PER_MEL_FRAME,
    SILENCE_TOKEN_ID,
    StreamChunk,
    apply_fc_mel_floor,
    apply_fc_turn_start_postprocess,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CODEC_CHUNK_SIZE,
    FC_TURN_START_LEFT_PAD_SAMPLES,
    FC_TURN_START_MEL_FLOOR_FRAMES,
    FC_TURN_START_NOTCH_HALF_MS,
    FC_TURN_START_PREFIX_TOKENS,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from sglang_omni.scheduling.speaker_cache import estimate_cache_bytes

PRE_LOOKAHEAD = 3


class FakeToken2Wav:
    """Counts stream prefills; streaming writes into the caches it is given."""

    def __init__(self) -> None:
        self.flow = SimpleNamespace(pre_lookahead_len=PRE_LOOKAHEAD)
        self.device = torch.device("cpu")
        self.opened = 0

    def open_stream(self, prompt: tuple[torch.Tensor, ...]) -> tuple[dict, dict]:
        self.opened += 1
        return {"estimator_attention_cache": torch.zeros(64)}, {
            "speech": torch.zeros(16)
        }

    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, tuple[dict, dict]]]:
        for chunk in chunks:
            chunk.caches[0]["estimator_attention_cache"].add_(1)
        return [(b"\0\0" * 100, chunk.caches) for chunk in chunks]


class FakeCode2Wav:
    """Stands in for the reference cache of MiniCPMOCode2Wav."""

    def __init__(self) -> None:
        self.token2wav = FakeToken2Wav()
        self.decode_stream = torch.cpu.current_stream()
        self.prepared: list[bytes] = []

    def resolve_reference_key(self, reference: bytes) -> tuple[str, bytes]:
        return f"bytes:{reference.hex()}", reference

    def prepare_references(self, references: list[bytes]) -> list[tuple]:
        if b"invalid" in references:
            raise ValueError("invalid audio")
        else:
            pass
        self.prepared.extend(references)
        return [(torch.zeros(4), torch.zeros(4), torch.ones(8), torch.zeros(1, 6, 80))]


def test_voice_cache_lifecycle() -> None:
    code2wav = FakeCode2Wav()
    runtime = MiniCPMOVocoderRuntime(
        code2wav, max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )

    first = runtime.open_session("a", reference_audio=b"voice-1")
    second = runtime.open_session("b", reference_audio=b"voice-1")
    other = runtime.open_session("c", reference_audio=b"voice-2")

    assert code2wav.prepared == [b"voice-1", b"voice-2"]
    assert code2wav.token2wav.opened == 2
    assert first.speaker is second.speaker and other.speaker is not first.speaker
    assert (
        first.caches[0]["estimator_attention_cache"].data_ptr()
        != second.caches[0]["estimator_attention_cache"].data_ptr()
    )
    shared = estimate_cache_bytes(first.speaker.base_caches)
    own = estimate_cache_bytes((first.caches, first.pending_codec_token_ids))
    assert runtime.held("a").bytes == own + shared
    assert runtime.held("b").bytes == own + shared

    runtime.close_session("a")
    assert runtime.held("b").bytes == own + shared
    runtime.close_session("b")
    runtime.close_session("c")
    with pytest.raises(ValueError, match="invalid audio"):
        runtime.open_session("d", reference_audio=b"invalid")
    assert not runtime.speakers and not runtime.sessions


@pytest.mark.parametrize(("has_existing_session",), [(False,), (True,)])
def test_failed_cache_clone_leaves_no_speaker_owner(
    monkeypatch: pytest.MonkeyPatch, has_existing_session: bool
) -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    if has_existing_session:
        runtime.open_session("existing", reference_audio=b"voice")
    else:
        pass

    with monkeypatch.context() as patch:
        patch.setattr(
            tts_runtime_module,
            "clone_caches",
            Mock(
                spec=tts_runtime_module.clone_caches,
                side_effect=torch.OutOfMemoryError("cache clone failed"),
            ),
        )
        with pytest.raises(torch.OutOfMemoryError, match="cache clone failed"):
            runtime.open_session("failed", reference_audio=b"voice")
    if has_existing_session:
        runtime.close_session("existing")
    else:
        pass

    assert not runtime.speakers and not runtime.sessions
    runtime.open_session("recovered", reference_audio=b"voice")
    runtime.close_session("recovered")
    assert not runtime.speakers and not runtime.sessions


def test_turn_reset_restores_untouched_prompt_caches() -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    state = runtime.open_session("a", reference_audio=b"voice")
    runtime.open_session("b", reference_audio=b"voice")

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="a",
                    codec_token_ids=[1] * (CODEC_CHUNK_SIZE + PRE_LOOKAHEAD),
                    is_turn_start=True,
                    end_of_turn=False,
                )
            ]
        )
    )
    assert state.caches[0]["estimator_attention_cache"].sum() > 0
    assert state.speaker.base_caches[0]["estimator_attention_cache"].sum() == 0

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="a",
                    codec_token_ids=[],
                    is_turn_start=False,
                    end_of_turn=True,
                )
            ]
        )
    )
    assert state.caches[0]["estimator_attention_cache"].sum() == 0


@pytest.mark.parametrize("stream_decode_chunks", [False, True])
def test_speech_unit_pcm_and_final_markers(
    stream_decode_chunks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    hooks = SpeechHooks(
        runtime,
        b"voice",
        gather_window_ms=0,
        stream_decode_chunks=stream_decode_chunks,
    )
    session_identity = SessionIdentity("session")
    request = OmniRequest(inputs=None)
    hooks.open(session_identity, request)

    stream_batch = Mock(wraps=runtime.token2wav.stream_batch)
    monkeypatch.setattr(runtime.token2wav, "stream_batch", stream_batch)
    outputs: list[tuple[TimedChunk, int]] = []

    def emit(chunk: TimedChunk) -> None:
        outputs.append((chunk, stream_batch.call_count))

    payload = StagePayload(
        request_id="unit",
        request=request,
        data={
            "ends_previous_turn": False,
            "end_of_turn": True,
            "codec_tokens": [1] * (2 * CODEC_CHUNK_SIZE),
            "speech_turn_start": False,
            "text": "hello",
            "delegates": ["weather in Nanjing"],
            "is_speech_cut": True,
            "is_listen": False,
        },
    )
    append = SessionAppend(
        chunk=TimedChunk("audio", 0, 1000, 1, None, eos=True),
        payload=payload,
        context=SessionContext(
            session_identity=session_identity, cancelled=Event(), emit=emit
        ),
    )

    assert hooks.append_batch([append]) == [payload]
    assert payload.data is None
    assert [round_count for _, round_count in outputs] == (
        [1, 2, 3] if stream_decode_chunks else [3]
    )
    chunks = [chunk for chunk, _ in outputs]
    assert b"".join(chunk.payload["pcm"] for chunk in chunks) == bytes(600)
    assert "".join(chunk.payload["text"] for chunk in chunks) == "hello"
    assert all(not chunk.payload["delegates"] for chunk in chunks[:-1])
    assert chunks[-1].payload["delegates"] == ["weather in Nanjing"]
    assert [chunk.seq for chunk in chunks] == [1] * len(chunks)
    assert all(chunk.turn == 0 for chunk in chunks)
    assert sum(chunk.duration_ms for chunk in chunks) == pytest.approx(12.5)
    assert chunks[0].t_start_ms == 0
    for previous, current in zip(chunks, chunks[1:]):
        assert current.t_start_ms == pytest.approx(
            previous.t_start_ms + previous.duration_ms
        )
        assert not previous.eos
        assert not previous.payload["end_of_turn"]
        assert not previous.payload["is_speech_cut"]
    assert chunks[-1].eos
    assert chunks[-1].payload["end_of_turn"]
    assert chunks[-1].payload["is_speech_cut"]
    assert not runtime.sessions["session"].has_pending_turn


class RecordingToken2Wav(FakeToken2Wav):
    """Records each stream chunk and returns the reference chunk sample counts."""

    def __init__(self) -> None:
        super().__init__()
        self.chunks: list[StreamChunk] = []

    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, tuple[dict, dict]]]:
        self.chunks.extend(chunks)
        results = []
        for chunk in chunks:
            samples = 6720 if chunk.is_last_chunk else 24000
            results.append((b"\0\0" * samples, chunk.caches))
        return results


def fc_runtime() -> tuple[MiniCPMOVocoderRuntime, RecordingToken2Wav]:
    code2wav = FakeCode2Wav()
    token2wav = RecordingToken2Wav()
    code2wav.token2wav = token2wav
    runtime = MiniCPMOVocoderRuntime(
        code2wav, max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    runtime.open_session("fc", reference_audio=b"voice", fc_mode=True)
    return runtime, token2wav


def test_fc_turn_start_applies_reference_prefix_policy_and_resets() -> None:
    runtime, token2wav = fc_runtime()
    state = runtime.sessions["fc"]
    assert state.fc_mode and state.pending_codec_token_ids == []

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=list(range(1, 26)),
                    is_turn_start=True,
                    end_of_turn=False,
                )
            ]
        )
    )
    first = token2wav.chunks[0]
    assert (
        first.token_ids[:FC_TURN_START_PREFIX_TOKENS]
        == [SILENCE_TOKEN_ID] * FC_TURN_START_PREFIX_TOKENS
    )
    assert len(first.token_ids) == CODEC_CHUNK_SIZE + PRE_LOOKAHEAD
    assert first.fc_mel_floor_frames == FC_TURN_START_MEL_FLOOR_FRAMES
    assert first.fc_seam_notch == (
        2 * FC_TURN_START_PREFIX_TOKENS * SAMPLES_PER_MEL_FRAME,
        round(FC_TURN_START_NOTCH_HALF_MS * 24.0),
    )
    assert first.fc_gate_pos == 0
    assert first.fc_left_pad_samples == FC_TURN_START_LEFT_PAD_SAMPLES
    assert state.fc_first_chunk is False
    assert state.fc_mel_floor_frames == 0
    assert state.fc_gate_pos == 24000 - FC_TURN_START_LEFT_PAD_SAMPLES

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=list(range(26, 51)),
                    is_turn_start=False,
                    end_of_turn=False,
                )
            ]
        )
    )
    second = token2wav.chunks[1]
    assert second.fc_mel_floor_frames == 0
    assert second.fc_left_pad_samples == 0
    assert second.fc_gate_pos == 24000 - FC_TURN_START_LEFT_PAD_SAMPLES

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=[],
                    is_turn_start=False,
                    end_of_turn=True,
                )
            ]
        )
    )
    final = token2wav.chunks[-1]
    assert final.is_last_chunk
    assert final.fc_left_pad_samples == 0
    assert state.fc_turn_armed is False
    assert state.fc_first_chunk is True
    assert state.fc_gate_pos == 0
    assert state.pending_codec_token_ids == []


@pytest.mark.parametrize(
    ("codec_token_count", "is_flushed"),
    [
        (4, False),
        (5, True),
        (9, True),
        (12, True),
        (21, True),
        (24, True),
        (25, True),
    ],
)
def test_fc_turn_start_flushes_an_early_codec_eos_chunk(
    codec_token_count: int, is_flushed: bool
) -> None:
    """An FC spoken unit whose talker stops at a codec EOS before filling a window emits its audio at once instead of holding it until a later unit or the turn end."""
    runtime, token2wav = fc_runtime()
    state = runtime.sessions["fc"]
    token_ids = list(range(1, codec_token_count + 1))

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=token_ids,
                    is_turn_start=True,
                    end_of_turn=False,
                    has_chunk_eos=True,
                )
            ]
        )
    )
    padded_token_ids = [SILENCE_TOKEN_ID] * FC_TURN_START_PREFIX_TOKENS + token_ids
    if is_flushed:
        (chunk,) = token2wav.chunks
        assert chunk.token_ids == padded_token_ids
        assert not chunk.is_last_chunk
        assert chunk.fc_left_pad_samples == FC_TURN_START_LEFT_PAD_SAMPLES
        assert state.pending_codec_token_ids == token_ids[-PRE_LOOKAHEAD:]
    else:
        assert token2wav.chunks == []
        assert state.pending_codec_token_ids == padded_token_ids


def test_fc_partial_flush_carries_the_lookahead_tokens_across_units() -> None:
    """A partial early-EOS chunk, a full mid-turn chunk and the turn-end chunk decode every codec token once in order."""
    runtime, token2wav = fc_runtime()
    first = list(range(1, 13))
    second = list(range(101, 126))

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=first,
                    is_turn_start=True,
                    end_of_turn=False,
                    has_chunk_eos=True,
                )
            ]
        )
    )
    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=second,
                    is_turn_start=False,
                    end_of_turn=False,
                )
            ]
        )
    )
    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=[],
                    is_turn_start=False,
                    end_of_turn=True,
                )
            ]
        )
    )

    decoded_tokens = [
        token_id
        for chunk in token2wav.chunks
        for token_id in (
            chunk.token_ids if chunk.is_last_chunk else chunk.token_ids[:-PRE_LOOKAHEAD]
        )
    ]
    assert (
        decoded_tokens
        == [SILENCE_TOKEN_ID] * FC_TURN_START_PREFIX_TOKENS + first + second
    )
    assert [len(chunk.token_ids) for chunk in token2wav.chunks] == [
        FC_TURN_START_PREFIX_TOKENS + len(first),
        CODEC_CHUNK_SIZE + PRE_LOOKAHEAD,
        PRE_LOOKAHEAD,
    ]
    assert [chunk.is_last_chunk for chunk in token2wav.chunks] == [False, False, True]


def test_fc_partial_flush_continues_after_a_full_chunk() -> None:
    """A later FC chunk that ends at a codec EOS flushes its buffer with the carried lookahead tokens and keeps the newest three as the next lookahead."""
    runtime, token2wav = fc_runtime()
    first = list(range(1, 26))
    second = list(range(101, 111))

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=first,
                    is_turn_start=True,
                    end_of_turn=False,
                )
            ]
        )
    )
    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=second,
                    is_turn_start=False,
                    end_of_turn=False,
                    has_chunk_eos=True,
                )
            ]
        )
    )

    assert len(token2wav.chunks) == 2
    assert token2wav.chunks[1].token_ids == first[-PRE_LOOKAHEAD:] + second
    assert not token2wav.chunks[1].is_last_chunk
    assert runtime.sessions["fc"].pending_codec_token_ids == second[-PRE_LOOKAHEAD:]


def test_fc_turn_end_flushes_the_pending_buffer_as_the_last_chunk() -> None:
    runtime, token2wav = fc_runtime()
    token_ids = list(range(1, 13))

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=token_ids,
                    is_turn_start=True,
                    end_of_turn=True,
                    has_chunk_eos=True,
                )
            ]
        )
    )

    (chunk,) = token2wav.chunks
    assert chunk.is_last_chunk
    assert (
        chunk.token_ids == [SILENCE_TOKEN_ID] * FC_TURN_START_PREFIX_TOKENS + token_ids
    )
    assert chunk.fc_left_pad_samples == 0
    assert runtime.sessions["fc"].pending_codec_token_ids == []


def test_non_fc_session_ignores_a_codec_eos_chunk_end() -> None:
    """A non-FC session still flushes only a full window or the turn end."""
    code2wav = FakeCode2Wav()
    token2wav = RecordingToken2Wav()
    code2wav.token2wav = token2wav
    runtime = MiniCPMOVocoderRuntime(
        code2wav, max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    state = runtime.open_session("chat", reference_audio=b"voice")
    token_ids = list(range(1, 11))

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="chat",
                    codec_token_ids=token_ids,
                    is_turn_start=False,
                    end_of_turn=False,
                    has_chunk_eos=True,
                )
            ]
        )
    )

    assert token2wav.chunks == []
    assert state.pending_codec_token_ids == [SILENCE_TOKEN_ID] * 3 + token_ids


def test_fc_turn_start_arms_when_the_first_unit_emits_no_codec_tokens() -> None:
    runtime, token2wav = fc_runtime()

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=[],
                    is_turn_start=True,
                    end_of_turn=False,
                )
            ]
        )
    )
    assert runtime.sessions["fc"].fc_turn_armed is False
    assert token2wav.chunks == []

    list(
        runtime.synthesize_batch(
            [
                SynthesisRequest(
                    session_id="fc",
                    codec_token_ids=list(range(1, 26)),
                    is_turn_start=False,
                    end_of_turn=False,
                )
            ]
        )
    )
    first = token2wav.chunks[0]
    assert (
        first.token_ids[:FC_TURN_START_PREFIX_TOKENS]
        == [SILENCE_TOKEN_ID] * FC_TURN_START_PREFIX_TOKENS
    )
    assert first.fc_mel_floor_frames == FC_TURN_START_MEL_FLOOR_FRAMES
    assert first.fc_seam_notch == (
        2 * FC_TURN_START_PREFIX_TOKENS * SAMPLES_PER_MEL_FRAME,
        round(FC_TURN_START_NOTCH_HALF_MS * 24.0),
    )
    assert first.fc_left_pad_samples == FC_TURN_START_LEFT_PAD_SAMPLES


def test_fc_mel_floor_replaces_leading_frames_with_channel_minimum() -> None:
    mel = torch.tensor([[[0.0, 5.0, 2.0, 1.0], [9.0, 3.0, 7.0, 4.0]]])
    floored = apply_fc_mel_floor(mel, 2)
    torch.testing.assert_close(
        floored, torch.tensor([[[0.0, 0.0, 2.0, 1.0], [3.0, 3.0, 7.0, 4.0]]])
    )
    torch.testing.assert_close(
        mel, torch.tensor([[[0.0, 5.0, 2.0, 1.0], [9.0, 3.0, 7.0, 4.0]]])
    )


def test_fc_turn_start_postprocess_notches_seam_and_prefixes_zeros() -> None:
    samples = np.ones((1, 10000), dtype=np.float32)
    centre = 2 * FC_TURN_START_PREFIX_TOKENS * SAMPLES_PER_MEL_FRAME
    half = round(FC_TURN_START_NOTCH_HALF_MS * 24.0)
    out = apply_fc_turn_start_postprocess(
        samples,
        notch_centre=centre,
        notch_half=half,
        gate_pos=0,
        left_pad_samples=FC_TURN_START_LEFT_PAD_SAMPLES,
    )
    assert out.shape == (1, 10000 + FC_TURN_START_LEFT_PAD_SAMPLES)
    assert np.all(out[..., :FC_TURN_START_LEFT_PAD_SAMPLES] == 0.0)
    prefix = FC_TURN_START_LEFT_PAD_SAMPLES
    assert out[0, prefix + centre] == pytest.approx(0.0, abs=1e-6)
    assert out[0, prefix] == pytest.approx(1.0)
    assert out[0, prefix + centre + half + 1] == pytest.approx(1.0)
    assert out[0, prefix + 7000] == pytest.approx(1.0)

    later = apply_fc_turn_start_postprocess(
        np.ones((1, 100), dtype=np.float32),
        notch_centre=centre,
        notch_half=half,
        gate_pos=centre + half + 10,
        left_pad_samples=0,
    )
    np.testing.assert_allclose(later, np.ones((1, 100), dtype=np.float32))


def test_speech_hooks_pass_fc_protocol_to_the_vocoder_session() -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(), max_state_bytes_per_session=1 << 30, max_open_sessions=2
    )
    hooks = SpeechHooks(runtime, b"voice", gather_window_ms=0)
    hooks.open(
        SessionIdentity("fc"),
        OmniRequest(inputs=None, params={"duplex_protocol": "fc"}),
    )
    hooks.open(
        SessionIdentity("chat"),
        OmniRequest(inputs=None, params={"duplex_protocol": "chat"}),
    )
    assert runtime.sessions["fc"].fc_mode is True
    assert runtime.sessions["fc"].pending_codec_token_ids == []
    assert runtime.sessions["chat"].fc_mode is False
    assert runtime.sessions["chat"].pending_codec_token_ids == [SILENCE_TOKEN_ID] * 3
