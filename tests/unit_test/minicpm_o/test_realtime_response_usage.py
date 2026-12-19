# SPDX-License-Identifier: Apache-2.0
"""A MiniCPM-o reply reports its usage in response.done: the context its last unit read as input, and the text and audio tokens of all its units as output, stopped replies included."""

import threading
from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.minicpm_o.components.tts_runtime import CODEC_CHUNK_SIZE
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_SPEECH_SETTINGS,
    MiniCPMODuplexWindow,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.models.minicpm_o.session_adapters import OutputConverter
from sglang_omni.models.minicpm_o.talker_session import TalkerAdapter
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionAppend, SessionContext
from sglang_omni.serve.realtime.output import ResponseFinished, ResponseStarted
from tests.unit_test.minicpm_o.test_cut_reply_status import (
    CODEC_VOCAB_SIZE,
    HIDDEN_SIZE,
    TALKER_MAX_REQUEST_LENGTH,
    talker_model,
)
from tests.unit_test.minicpm_o.test_thinker_window import IDENTITY as WINDOW_IDENTITY
from tests.unit_test.minicpm_o.test_thinker_window import make_adapter
from tests.unit_test.minicpm_o.test_vocoder_batch import (
    SPEAKING_TOKENS,
    open_runtime,
    speech_append,
    speech_hooks,
)

IDENTITY = SessionIdentity("session", 0)
CODEC_EOS = CODEC_VOCAB_SIZE - 1


def unit(
    text: str,
    usage: dict[str, int] | None,
    *,
    end_of_turn: bool = False,
    is_speech_cut: bool = False,
    eos: bool = False,
    turn: int = 1,
) -> OutputChunk:
    return OutputChunk(
        IDENTITY,
        0,
        0,
        "voice",
        0,
        1000,
        dict(
            text=text,
            pcm=b"\x00\x00" if text else b"",
            end_of_turn=end_of_turn,
            is_listen=not text,
            model_end_of_turn=end_of_turn,
            is_speech_cut=is_speech_cut,
            delegates=(),
            usage=usage,
        ),
        None,
        eos=eos,
        turn=turn,
    )


def counts(context: int, text: int, audio: int) -> dict[str, int]:
    return dict(context_tokens=context, text_tokens=text, audio_tokens=audio)


def finished_usage(events: list) -> dict | None:
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    return finished.usage


def test_a_finished_reply_reports_its_last_context_and_all_its_output() -> None:
    """response.done of a MiniCPM-o reply carried no usage."""
    converter = OutputConverter()
    converter(unit(" Hello", counts(100, 3, 25)))
    events = converter(unit(" there.", counts(130, 2, 24), end_of_turn=True))
    assert finished_usage(events) == {
        "input_tokens": 130,
        "output_tokens": 54,
        "total_tokens": 184,
        "output_token_details": {"text_tokens": 5, "audio_tokens": 49},
    }


def test_a_stopped_reply_counts_the_units_generated_after_the_stop() -> None:
    """A stopped reply's later units are not played, but the model still generated them."""
    converter = OutputConverter()
    converter(unit(" Hello", counts(100, 3, 25)))
    converter.cancel()
    converter(unit(" there", counts(130, 2, 25)))
    events = converter(unit("", counts(150, 0, 0), end_of_turn=True))
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    assert finished.status == "cancelled"
    assert finished.usage["output_token_details"] == {
        "text_tokens": 5,
        "audio_tokens": 50,
    }
    assert finished.usage["input_tokens"] == 150


def test_listening_units_before_a_reply_count_only_through_its_context() -> None:
    """Units the model only listened to open no response; the reply after them reads them as context."""
    converter = OutputConverter()
    assert converter(unit("", counts(40, 0, 0))) == []
    assert converter(unit("", counts(80, 0, 0))) == []
    events = converter(unit(" Hi.", counts(120, 2, 25), end_of_turn=True))
    assert isinstance(events[0], ResponseStarted)
    assert finished_usage(events) == {
        "input_tokens": 120,
        "output_tokens": 27,
        "total_tokens": 147,
        "output_token_details": {"text_tokens": 2, "audio_tokens": 25},
    }


def test_a_new_reply_that_ends_the_previous_turn_keeps_its_own_tokens() -> None:
    """The chunk that ends the previous turn comes from the new reply's unit, so it carries no counts of its own."""
    converter = OutputConverter()
    converter(unit(" Hello", counts(100, 3, 25)))
    ended = converter(unit("", None, end_of_turn=True, is_speech_cut=True))
    started = converter(unit(" Next", counts(160, 4, 25), turn=2))
    assert finished_usage(ended)["output_token_details"] == {
        "text_tokens": 3,
        "audio_tokens": 25,
    }
    finished = converter(unit(".", counts(190, 1, 10), end_of_turn=True, turn=2))
    assert isinstance(started[0], ResponseStarted)
    assert finished_usage(finished)["output_token_details"] == {
        "text_tokens": 5,
        "audio_tokens": 35,
    }


def test_a_reply_without_counts_leaves_usage_absent() -> None:
    """A pipeline that reports no counts gets no fabricated usage."""
    converter = OutputConverter()
    events = converter(unit(" Hi.", None, end_of_turn=True))
    assert finished_usage(events) is None


def run_natural_finish(*, owes_speech: bool, tail_cap_reached: bool) -> list:
    """One speaking unit, then the empty EOS unit finish_tail ends a natural finish with, through the real stages.

    The scheduler does not generate for that EOS unit: it relays ThinkerAdapter.finish_input(), and the talker either
    drains the speech it still owes the reply or bypasses the unit.
    """
    thinker = make_adapter(MiniCPMODuplexWindow())
    thinker.states[IDENTITY] = thinker.states.pop(WINDOW_IDENTITY)
    talker = TalkerAdapter(talker_model(), max_request_length=TALKER_MAX_REQUEST_LENGTH)
    talker.open(IDENTITY, None)
    hooks = speech_hooks(open_runtime([]))
    hooks.open(IDENTITY, SimpleNamespace(params={}))
    converter = OutputConverter()
    request = SimpleNamespace(
        params=dict(talker_temperature=0.8, talker_repetition_penalty=1.05)
    )
    events: list = []

    def run_unit(chunk: TimedChunk, payload, codec_ids: list[int]) -> None:
        if not talker.prepare_unit(IDENTITY, chunk, payload).bypass_generation:
            request_data = talker.build(IDENTITY, chunk, payload)
            request_data.output_ids = codec_ids
            talker.result(IDENTITY, request_data)
        else:
            pass
        emitted: list[TimedChunk] = []
        hooks.append_batch(
            [
                SessionAppend(
                    chunk=chunk,
                    payload=payload,
                    context=SessionContext(
                        session_identity=IDENTITY,
                        cancelled=threading.Event(),
                        emit=emitted.append,
                    ),
                )
            ]
        )
        for voice in emitted:
            events.extend(
                converter(
                    OutputChunk(
                        IDENTITY,
                        voice.seq,
                        chunk.seq,
                        voice.modality,
                        voice.t_start_ms,
                        voice.duration_ms,
                        voice.payload,
                        None,
                        eos=voice.eos,
                        turn=voice.turn,
                    )
                )
            )

    # note (panxyz123): The speaking unit stands in for ThinkerAdapter.result(), which needs a scheduled SGLang request.
    speaking = SimpleNamespace(
        request_id="unit",
        request=request,
        data=dict(
            text=" hello",
            talker_conditions=[(2, torch.zeros(HIDDEN_SIZE), not owes_speech)],
            is_listen=False,
            end_of_turn=not owes_speech,
            is_interrupted=False,
            hears_user=False,
            delegates=[],
            context_tokens=100,
            text_tokens=3,
        ),
    )
    run_unit(
        TimedChunk("audio", 0, 1000, 0, b"\x00\x00"),
        speaking,
        list(range(CODEC_CHUNK_SIZE)) if owes_speech else list(range(10)) + [CODEC_EOS],
    )
    converter.tail_cap_reached = tail_cap_reached
    input_end = thinker.finish_input(
        IDENTITY, SimpleNamespace(request_id="eos", request=request, data=None)
    )
    run_unit(
        TimedChunk("audio", 1000, 0, 1, b"", eos=True),
        input_end,
        list(range(20)) + [CODEC_EOS],
    )
    return events


@pytest.mark.parametrize("tail_cap_reached", [True, False])
def test_a_natural_finish_counts_the_speech_drained_on_the_input_end(
    tail_cap_reached: bool,
) -> None:
    """The input-end unit carried no counts, so the speech stage failed the session; the reply keeps its context and counts the drained speech."""
    events = run_natural_finish(owes_speech=True, tail_cap_reached=tail_cap_reached)
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    if tail_cap_reached:
        assert (finished.status, finished.reason) == ("incomplete", "max_output_tokens")
    else:
        pass
    assert finished.usage == {
        "input_tokens": 100,
        "output_tokens": 49,
        "total_tokens": 149,
        "output_token_details": {"text_tokens": 3, "audio_tokens": 46},
    }


def test_a_natural_finish_after_the_reply_ended_passes_the_input_end_through() -> None:
    """The talker bypasses an input end after its turn ended; the closed reply's usage is unchanged."""
    events = run_natural_finish(owes_speech=False, tail_cap_reached=True)
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    assert (finished.status, finished.reason) == ("completed", "stop")
    assert finished.usage == {
        "input_tokens": 100,
        "output_tokens": 14,
        "total_tokens": 114,
        "output_token_details": {"text_tokens": 3, "audio_tokens": 11},
    }


def talker_audio_tokens(output_ids: list[int]) -> int:
    adapter = TalkerAdapter(
        talker_model(), max_request_length=TALKER_MAX_REQUEST_LENGTH
    )
    adapter.open(IDENTITY, None)
    payload = SimpleNamespace(
        request_id="unit",
        request=SimpleNamespace(
            params=dict(talker_temperature=0.8, talker_repetition_penalty=1.05)
        ),
        data=dict(
            text="hi",
            talker_conditions=[(2, torch.zeros(HIDDEN_SIZE), False)],
            is_listen=False,
            end_of_turn=False,
            is_interrupted=False,
            hears_user=False,
        ),
    )
    chunk = TimedChunk("text", 0, 1000, 0, None)
    adapter.prepare_unit(IDENTITY, chunk, payload)
    request_data = adapter.build(IDENTITY, chunk, payload)
    request_data.output_ids = output_ids
    adapter.result(IDENTITY, request_data)
    return payload.data["audio_tokens"]


@pytest.mark.parametrize(
    ("output_ids", "audio_tokens"),
    [
        (list(range(10)) + [CODEC_EOS], 11),
        (list(range(CODEC_CHUNK_SIZE)), CODEC_CHUNK_SIZE),
        ([CODEC_EOS], 1),
    ],
    ids=["stopped-at-the-codec-eos", "filled-the-chunk", "eos-only"],
)
def test_the_talkers_audio_count_includes_the_codec_eos(
    output_ids: list[int], audio_tokens: int
) -> None:
    """Like the thinker's turn stop in the text count, the codec EOS is a sampled token and counts."""
    assert talker_audio_tokens(output_ids) == audio_tokens


def test_the_vocoder_passes_unit_counts_on_and_none_on_a_previous_turn_end() -> None:
    """The vocoder rebuilt the voice chunk without the talker's counts, so they never reached response.done."""
    hooks = speech_hooks(open_runtime([]))
    session_identity = SessionIdentity("s")
    hooks.open(session_identity, SimpleNamespace(params={}))
    chunks: list[TimedChunk] = []
    first = speech_append(
        session_identity, chunks, codec_tokens=SPEAKING_TOKENS, is_listen=False
    )
    first.payload.data.update(context_tokens=100, text_tokens=3)
    hooks.append_batch([first])
    new_reply = speech_append(
        session_identity, chunks, codec_tokens=SPEAKING_TOKENS, is_listen=False
    )
    new_reply.payload.data.update(
        context_tokens=160, text_tokens=4, ends_previous_turn=True
    )
    hooks.append_batch([new_reply])
    assert [chunk.payload["usage"] for chunk in chunks] == [
        counts(100, 3, len(SPEAKING_TOKENS)),
        None,
        counts(160, 4, len(SPEAKING_TOKENS)),
    ]


@pytest.mark.parametrize("stream_decode_chunks", [False, True])
def test_a_unit_vocoded_in_partial_chunks_is_counted_once(
    stream_decode_chunks: bool,
) -> None:
    """With partial audio, a unit's voice arrives in several chunks, and only its final chunk carries the unit's counts."""
    hooks = SpeechHooks(
        open_runtime([]),
        b"voice",
        gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms,
        stream_decode_chunks=stream_decode_chunks,
    )
    session_identity = SessionIdentity("s")
    hooks.open(session_identity, SimpleNamespace(params={}))
    converter = OutputConverter()
    for seq, (context, text) in enumerate([(100, 3), (130, 2)]):
        chunks: list[TimedChunk] = []
        append = speech_append(
            session_identity,
            chunks,
            codec_tokens=list(range(2 * CODEC_CHUNK_SIZE)),
            is_listen=False,
        )
        append.payload.data.update(context_tokens=context, text_tokens=text)
        hooks.append_batch([append])
        assert [chunk.payload["usage"] for chunk in chunks] == [None] * (
            len(chunks) - 1
        ) + [counts(context, text, 2 * CODEC_CHUNK_SIZE)]
        assert (len(chunks) > 1) is stream_decode_chunks
        for chunk in chunks:
            converter(
                OutputChunk(
                    session_identity,
                    seq,
                    seq,
                    chunk.modality,
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.payload,
                    None,
                    eos=chunk.eos,
                    turn=chunk.turn,
                )
            )
    reply = converter.reply
    assert (reply.input_tokens, reply.text_tokens, reply.audio_tokens) == (
        130,
        5,
        4 * CODEC_CHUNK_SIZE,
    )


def test_a_unit_whose_final_chunk_has_no_audio_is_still_counted() -> None:
    """When the vocoder's last round for a unit decodes no audio, the unit's final chunk is empty but still carries its counts."""
    runtime = open_runtime([])
    stream_batch = runtime.token2wav.stream_batch
    decode_calls = []

    def stream_batch_without_last_round_audio(chunks):
        decode_calls.append(len(chunks))
        results = stream_batch(chunks)
        if len(decode_calls) % 2 == 0:
            # note (panxyz123): Each unit below decodes in two rounds, so every second call is a unit's last round.
            return [(b"", caches) for _, caches in results]
        else:
            return results

    runtime.token2wav.stream_batch = stream_batch_without_last_round_audio
    hooks = SpeechHooks(
        runtime,
        b"voice",
        gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms,
        stream_decode_chunks=True,
    )
    session_identity = SessionIdentity("s")
    hooks.open(session_identity, SimpleNamespace(params={}))
    converter = OutputConverter()
    for seq, (context, text) in enumerate([(100, 3), (130, 2)]):
        chunks: list[TimedChunk] = []
        append = speech_append(
            session_identity,
            chunks,
            codec_tokens=list(range(2 * CODEC_CHUNK_SIZE)),
            is_listen=False,
        )
        append.payload.data.update(context_tokens=context, text_tokens=text)
        hooks.append_batch([append])
        partial, final = chunks
        assert partial.payload["is_partial_unit"] and partial.payload["pcm"]
        assert not final.payload["is_partial_unit"]
        assert (final.payload["pcm"], final.payload["text"]) == (b"", "")
        assert final.payload["usage"] == counts(context, text, 2 * CODEC_CHUNK_SIZE)
        for chunk in chunks:
            converter(
                OutputChunk(
                    session_identity,
                    seq,
                    seq,
                    chunk.modality,
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.payload,
                    None,
                    eos=chunk.eos,
                    turn=chunk.turn,
                )
            )
    reply = converter.reply
    assert reply.response_id.endswith("-response-0")
    assert (reply.input_tokens, reply.text_tokens, reply.audio_tokens) == (
        130,
        5,
        4 * CODEC_CHUNK_SIZE,
    )
