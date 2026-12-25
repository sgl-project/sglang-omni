# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang_omni.models.minicpm_o.components.code2wav import OUTPUT_SAMPLE_RATE
from sglang_omni.models.minicpm_o.components.token2wav.vocoder import (
    SILENCE_TOKEN_ID,
    StreamCaches,
    StreamChunk,
)
from sglang_omni.models.minicpm_o.components.tts_runtime import (
    CHUNK_GRAPH_MAX_STREAMS,
    CODEC_CHUNK_SIZE,
    SILENCE_PREFIX_LENGTH,
    MiniCPMOVocoderRuntime,
    SynthesisRequest,
)
from sglang_omni.models.minicpm_o.native_config import (
    DEFAULT_MAX_SESSIONS,
    DEFAULT_SPEECH_SETTINGS,
    DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
)
from sglang_omni.models.minicpm_o.native_stages import SpeechHooks
from sglang_omni.models.minicpm_o.session_adapters import OutputConverter
from sglang_omni.proto.session import OutputChunk, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import (
    SessionAppend,
    SessionContext,
    SessionScheduler,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    FunctionCallFinished,
    OutputEvent,
    ResponseEndedBy,
    ResponseFinished,
    ResponseStatus,
    TextDelta,
)
from sglang_omni.serve.realtime.projection import project_output
from tests.unit_test.scheduling.test_session_batch import message, opens

PRE_LOOKAHEAD = 3
UP_RATE = 2
# note (Junnan Li): Large enough that a session's pending-token list is a rounding error next to its caches.
OPENED_HISTORY_FRAMES = 8192
SPEAKING_TOKENS = list(range(CODEC_CHUNK_SIZE))


class FakeToken2Wav:
    def __init__(self) -> None:
        self.flow = SimpleNamespace(pre_lookahead_len=PRE_LOOKAHEAD, up_rate=UP_RATE)
        self.device = torch.device("cpu")
        self.forward_sizes: list[int] = []
        self.captured_graphs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.vocoder_warm_ups: list[tuple[int, int]] = []

    def capture_chunk_graphs(
        self,
        prompt: None,
        caches: StreamCaches,
        *,
        stream_counts: tuple[int, ...],
        frame_counts: tuple[int, ...],
    ) -> None:
        self.captured_graphs.append((stream_counts, frame_counts))

    def warm_up_vocoder(self, max_rows: int, max_chunk_frames: int) -> None:
        self.vocoder_warm_ups.append((max_rows, max_chunk_frames))

    def open_stream(self, prompt: object) -> StreamCaches:
        return {"history": torch.zeros(1, OPENED_HISTORY_FRAMES)}, {
            "speech": torch.zeros(1, 0)
        }

    def stream_batch(
        self, chunks: list[StreamChunk]
    ) -> list[tuple[bytes, StreamCaches]]:
        self.forward_sizes.append(len(chunks))
        results = []
        for chunk in chunks:
            flow_cache, hift_cache = chunk.caches
            history = flow_cache["history"].shape[1]
            pcm = np.array(
                chunk.token_ids + [history, int(chunk.is_last_chunk)], dtype="<i2"
            ).tobytes()
            results.append(
                (pcm, ({"history": torch.zeros(1, history + 1)}, hift_cache))
            )
        return results


class FakeCode2Wav:
    def __init__(self) -> None:
        self.token2wav = FakeToken2Wav()
        self.decode_stream = torch.cpu.Stream()

    def resolve_reference_key(self, reference: bytes) -> tuple[str, bytes]:
        return reference.decode(), reference

    def prepare_references(self, references: list[bytes]) -> list[None]:
        return [None for _ in references]


def open_runtime(
    session_ids: list[str],
    max_state_bytes_per_session: int = DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
) -> MiniCPMOVocoderRuntime:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(),
        max_state_bytes_per_session=max_state_bytes_per_session,
        max_open_sessions=DEFAULT_MAX_SESSIONS,
    )
    for session_id in session_ids:
        runtime.open_session(session_id, reference_audio=b"voice")
    return runtime


def request(
    session_id: str,
    token_ids: list[int],
    *,
    is_turn_start: bool,
    end_of_turn: bool = False,
) -> SynthesisRequest:
    return SynthesisRequest(
        session_id=session_id,
        codec_token_ids=token_ids,
        is_turn_start=is_turn_start,
        end_of_turn=end_of_turn,
    )


UNITS = [
    [
        request("a", list(range(60)), is_turn_start=True),
        request("b", list(range(100, 125)), is_turn_start=True),
        request("c", list(range(200, 210)), is_turn_start=True, end_of_turn=True),
        request("d", [], is_turn_start=False),
    ],
    [
        request("a", list(range(60, 85)), is_turn_start=False),
        request("b", list(range(125, 150)), is_turn_start=False),
        request("c", list(range(210, 235)), is_turn_start=True),
        request("d", list(range(300, 303)), is_turn_start=True, end_of_turn=True),
    ],
]


def test_units_synthesized_together_match_units_synthesized_alone() -> None:
    alone, together = open_runtime(list("abcd")), open_runtime(list("abcd"))
    for requests in UNITS:
        expected: dict[str, np.ndarray | None] = {}
        for unit in requests:
            for index, waveform in alone.synthesize_batch([unit]):
                expected[unit.session_id] = waveform
        received = {
            requests[index].session_id: waveform
            for index, waveform in together.synthesize_batch(requests)
        }
        assert received.keys() == expected.keys()
        for session_id, waveform in expected.items():
            if waveform is None:
                assert received[session_id] is None
            else:
                np.testing.assert_array_equal(received[session_id], waveform)
        for session_id in "abcd":
            assert (
                together.sessions[session_id].pending_codec_token_ids
                == alone.sessions[session_id].pending_codec_token_ids
            )
    assert max(together.token2wav.forward_sizes) > 1


def test_forward_width_follows_the_unheld_state_budget() -> None:
    session_ids = [str(index) for index in range(48)]
    requests = [
        request(session_id, list(range(CODEC_CHUNK_SIZE)), is_turn_start=True)
        for session_id in session_ids
    ]
    runtime = open_runtime(session_ids)
    list(runtime.synthesize_batch(requests))
    assert runtime.token2wav.forward_sizes == [len(session_ids)]

    runtime = open_runtime(session_ids, max_state_bytes_per_session=1)
    list(runtime.synthesize_batch(requests))
    assert runtime.token2wav.forward_sizes == [1] * len(session_ids)


def test_units_finish_before_later_rounds_in_request_order() -> None:
    events: list[tuple[str, object]] = []
    runtime = open_runtime(list("abc"))
    decode = runtime.token2wav.stream_batch

    def recording_stream_batch(
        chunks: list[StreamChunk],
    ) -> list[tuple[bytes, StreamCaches]]:
        events.append(("forward", len(chunks)))
        return decode(chunks)

    runtime.token2wav.stream_batch = recording_stream_batch
    for index, waveform in runtime.synthesize_batch(
        [
            request("a", list(range(2 * CODEC_CHUNK_SIZE)), is_turn_start=True),
            request("b", list(range(CODEC_CHUNK_SIZE)), is_turn_start=True),
            request("c", [], is_turn_start=False),
        ]
    ):
        events.append(("done", "abc"[index]))
    assert events == [
        ("done", "c"),
        ("forward", 2),
        ("done", "b"),
        ("forward", 1),
        ("done", "a"),
    ]


@pytest.mark.parametrize(
    ("max_open_sessions", "chunk_graph_max_streams", "stream_counts", "forward_widths"),
    [
        (1, CHUNK_GRAPH_MAX_STREAMS, (1,), (2,)),
        (2, CHUNK_GRAPH_MAX_STREAMS, (1, 2), (2,)),
        (6, CHUNK_GRAPH_MAX_STREAMS, (1, 2, 4, 6), (2,)),
        (CHUNK_GRAPH_MAX_STREAMS, CHUNK_GRAPH_MAX_STREAMS, (1, 2, 4, 8), (2,)),
        (
            CHUNK_GRAPH_MAX_STREAMS + 1,
            CHUNK_GRAPH_MAX_STREAMS,
            (1, 2, 4, 8),
            (2, CHUNK_GRAPH_MAX_STREAMS + 1),
        ),
        (CHUNK_GRAPH_MAX_STREAMS, 1, (1,), (2,)),
        (CHUNK_GRAPH_MAX_STREAMS + 1, 1, (1,), (2, CHUNK_GRAPH_MAX_STREAMS + 1)),
        (1, 0, (), (2,)),
        (2, 0, (), (2,)),
        (6, 0, (), (2,)),
        (CHUNK_GRAPH_MAX_STREAMS, 0, (), (2,)),
        (CHUNK_GRAPH_MAX_STREAMS + 1, 0, (), (2, CHUNK_GRAPH_MAX_STREAMS + 1)),
    ],
)
def test_warm_up_decodes_equal_and_ragged_forwards_of_every_reachable_width(
    max_open_sessions: int,
    stream_counts: tuple[int, ...],
    forward_widths: tuple[int, ...],
    chunk_graph_max_streams: int,
) -> None:
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(),
        max_state_bytes_per_session=DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
        max_open_sessions=max_open_sessions,
    )
    forwards: list[list[tuple[int, bool, int]]] = []
    decode = runtime.token2wav.stream_batch

    def recording_stream_batch(
        chunks: list[StreamChunk],
    ) -> list[tuple[bytes, StreamCaches]]:
        forwards.append(
            [
                (
                    len(chunk.token_ids),
                    chunk.is_last_chunk,
                    chunk.caches[0]["history"].shape[1],
                )
                for chunk in chunks
            ]
        )
        return decode(chunks)

    runtime.token2wav.stream_batch = recording_stream_batch
    runtime.warm_up(b"voice", chunk_graph_max_streams=chunk_graph_max_streams)
    window = CODEC_CHUNK_SIZE + PRE_LOOKAHEAD
    if stream_counts:
        assert runtime.token2wav.captured_graphs == [
            (stream_counts, (CODEC_CHUNK_SIZE * UP_RATE, (window - 1) * UP_RATE))
        ]
    else:
        assert runtime.token2wav.captured_graphs == []
    expected_forwards = []
    for width in forward_widths:
        expected_forwards += [
            [(window, False, OPENED_HISTORY_FRAMES)] * width,
            [(window, False, OPENED_HISTORY_FRAMES + 1)] * (width - 1)
            + [(PRE_LOOKAHEAD, True, OPENED_HISTORY_FRAMES + 1)],
        ]
    assert forwards == expected_forwards
    assert not runtime.sessions and not runtime.speakers
    assert runtime.token2wav.vocoder_warm_ups == []


def speech_hooks(runtime: MiniCPMOVocoderRuntime) -> SpeechHooks:
    return SpeechHooks(
        runtime, b"voice", gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms
    )


def test_speech_hooks_warm_the_vocoder_for_every_reachable_batch() -> None:
    runtime = open_runtime([])
    speech_hooks(runtime).warm_up_serving_thread()
    assert runtime.token2wav.vocoder_warm_ups == [
        (DEFAULT_MAX_SESSIONS, (CODEC_CHUNK_SIZE + PRE_LOOKAHEAD) * UP_RATE)
    ]


def speech_append(
    session_identity: SessionIdentity,
    emitted: list[TimedChunk],
    *,
    codec_tokens: list[int],
    is_listen: bool,
    end_of_turn: bool = False,
    eos: bool = False,
) -> SessionAppend:
    return SessionAppend(
        chunk=TimedChunk("text", 0, 1000, 0, None, eos=eos),
        payload=SimpleNamespace(
            data=dict(
                text="hi",
                delegates=[],
                codec_tokens=codec_tokens,
                talker_conditions=[] if is_listen else [object()],
                is_listen=is_listen,
                end_of_turn=end_of_turn,
                speech_turn_start=True,
                is_speech_cut=False,
                ends_previous_turn=False,
            )
        ),
        context=SessionContext(
            session_identity=session_identity,
            cancelled=threading.Event(),
            emit=emitted.append,
        ),
    )


@pytest.mark.parametrize(
    ("is_listen", "codec_tokens", "end_of_turn", "eos", "gathers"),
    [
        (True, [], False, False, False),
        (False, list(range(CODEC_CHUNK_SIZE)), False, False, True),
        (True, [], True, False, True),
        (True, [], False, True, True),
    ],
    ids=["listening", "speaking", "turn-end", "input-end"],
)
def test_speech_hooks_gather_peers_only_for_units_the_vocoder_runs(
    is_listen: bool,
    codec_tokens: list[int],
    end_of_turn: bool,
    eos: bool,
    gathers: bool,
) -> None:
    hooks = speech_hooks(open_runtime([]))
    append = speech_append(
        SessionIdentity("s"), [], codec_tokens=codec_tokens, is_listen=is_listen
    )
    append.payload.data["end_of_turn"] = end_of_turn
    chunk = TimedChunk("text", 0, 1000, 0, None, eos=eos)

    assert hooks.gathers_peers(append.payload, chunk) is gathers


@pytest.mark.parametrize("stream_decode_chunks", [False, True])
def test_speech_hooks_emit_voice_chunks_for_the_correct_session(
    stream_decode_chunks: bool,
) -> None:
    runtime = open_runtime([])
    hooks = SpeechHooks(
        runtime,
        b"voice",
        gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms,
        stream_decode_chunks=stream_decode_chunks,
    )
    listening, speaking = SessionIdentity("listening"), SessionIdentity("speaking")
    for session_identity in (listening, speaking):
        hooks.open(session_identity, SimpleNamespace(params={}))
    listening_chunks: list[TimedChunk] = []
    speaking_chunks: list[TimedChunk] = []
    appends = [
        speech_append(listening, listening_chunks, codec_tokens=[], is_listen=True),
        speech_append(
            speaking,
            speaking_chunks,
            codec_tokens=list(range(2 * CODEC_CHUNK_SIZE)),
            is_listen=False,
        ),
    ]

    payloads = hooks.append_batch(appends)

    assert payloads == [append.payload for append in appends]
    assert [chunk.payload["pcm"] for chunk in listening_chunks] == [b""]
    assert not listening_chunks[0].payload["is_partial_unit"]
    first_round_pcm = np.array(
        [SILENCE_TOKEN_ID] * SILENCE_PREFIX_LENGTH
        + SPEAKING_TOKENS
        + [OPENED_HISTORY_FRAMES, 0],
        dtype="<i2",
    )
    final_round_pcm = np.array(
        list(range(CODEC_CHUNK_SIZE - PRE_LOOKAHEAD, 2 * CODEC_CHUNK_SIZE))
        + [OPENED_HISTORY_FRAMES + 1, 0],
        dtype="<i2",
    )
    decoded_pcm = np.concatenate((first_round_pcm, final_round_pcm))
    if stream_decode_chunks:
        assert [chunk.payload["is_partial_unit"] for chunk in speaking_chunks] == [
            True,
            False,
        ]
        assert [chunk.payload["pcm"] for chunk in speaking_chunks] == [
            first_round_pcm.tobytes(),
            final_round_pcm.tobytes(),
        ]
    else:
        assert len(speaking_chunks) == 1
        assert not speaking_chunks[0].payload["is_partial_unit"]
    assert (
        b"".join(chunk.payload["pcm"] for chunk in speaking_chunks)
        == decoded_pcm.tobytes()
    )
    assert sum(chunk.duration_ms for chunk in speaking_chunks) == pytest.approx(
        decoded_pcm.size * 1000 / OUTPUT_SAMPLE_RATE
    )
    assert "".join(chunk.payload["text"] for chunk in speaking_chunks) == "hi"
    assert all(not chunk.payload["is_speech_cut"] for chunk in speaking_chunks)
    assert runtime.token2wav.forward_sizes == [1, 1]


def run_speech_stage(
    *, batch_sessions: bool
) -> tuple[dict[str, list[dict]], list[int]]:
    """Run two units of three sessions through the speech stage; returns each unit's voice chunks and the vocoder forward widths."""
    runtime = MiniCPMOVocoderRuntime(
        FakeCode2Wav(),
        max_state_bytes_per_session=DEFAULT_SPEECH_STATE_BYTES_PER_SESSION,
        max_open_sessions=3,
    )
    scheduler = SessionScheduler(
        speech_hooks(runtime), max_open_sessions=3, batch_sessions=batch_sessions
    )
    appends = []
    for seq, (talker_tokens, end_of_turn) in enumerate(
        [(CODEC_CHUNK_SIZE + PRE_LOOKAHEAD, False), (CODEC_CHUNK_SIZE, True)]
    ):
        for offset, session_id in enumerate("abc"):
            append = message(f"{session_id}{seq}", "append", session_id, seq)
            append.data.data = dict(
                text=session_id,
                delegates=[],
                codec_tokens=list(range(100 * offset, 100 * offset + talker_tokens)),
                talker_conditions=[object()],
                is_listen=False,
                end_of_turn=end_of_turn,
                speech_turn_start=seq == 0,
                is_speech_cut=False,
                ends_previous_turn=False,
            )
            appends.append(append)
    chunks: dict[str, list[dict]] = {append.request_id: [] for append in appends}
    for queued in opens(*"abc") + appends:
        scheduler.inbox.put(queued)
    worker = threading.Thread(target=scheduler.start)
    worker.start()
    try:
        finals = 0
        while finals < len(appends) + 3:
            output = scheduler.outbox.get(timeout=5)
            if output.type == "stream":
                chunks[output.request_id].append(output.data)
            else:
                assert output.type == "result"
                finals += 1
    finally:
        scheduler.stop()
        worker.join(timeout=5)
    return chunks, runtime.token2wav.forward_sizes


def test_speech_stage_emits_the_same_voice_with_or_without_cross_session_batches() -> (
    None
):
    batched_chunks, batched_widths = run_speech_stage(batch_sessions=True)
    alone_chunks, alone_widths = run_speech_stage(batch_sessions=False)

    assert alone_chunks == batched_chunks
    assert all(len(unit_chunks) == 1 for unit_chunks in batched_chunks.values())
    assert max(batched_widths) == 3
    assert set(alone_widths) == {1}


@pytest.mark.parametrize(
    ("units", "expected_turns"),
    [
        (
            (
                ([], True, False, False),
                (SPEAKING_TOKENS, False, False, False),
                (SPEAKING_TOKENS, False, True, False),
                ([], True, False, False),
                (SPEAKING_TOKENS, False, False, False),
            ),
            [0, 0, 0, 1, 1],
        ),
        (
            (
                (SPEAKING_TOKENS, False, False, False),
                ([], True, False, True),
                (SPEAKING_TOKENS, False, False, False),
            ),
            [0, 0, 1],
        ),
    ],
    ids=["model_end_of_turn", "input_end"],
)
def test_speech_hooks_stamp_voice_chunks_with_the_reply_turn(
    units: tuple[tuple[list[int], bool, bool, bool], ...],
    expected_turns: list[int],
) -> None:
    """A reply's chunks share one turn up to its end of turn or the input end; the next reply gets the next turn."""
    hooks = speech_hooks(open_runtime([]))
    session_identity = SessionIdentity("s")
    hooks.open(session_identity, SimpleNamespace(params={}))
    chunks: list[TimedChunk] = []

    for codec_tokens, is_listen, end_of_turn, eos in units:
        hooks.append_batch(
            [
                speech_append(
                    session_identity,
                    chunks,
                    codec_tokens=codec_tokens,
                    is_listen=is_listen,
                    end_of_turn=end_of_turn,
                    eos=eos,
                )
            ]
        )

    assert [chunk.turn for chunk in chunks] == expected_turns


def test_speech_after_the_model_ends_its_turn_stays_in_that_turn_until_a_new_reply_closes_it() -> (
    None
):
    """The talker's speech in units after the model ended its turn was never vocoded, and a new reply that cut it left the old reply open with the old turn's audio state, or put the tasks of the new reply's first unit on the old turn's end instead of that unit's own chunk."""
    hooks = speech_hooks(open_runtime([]))
    session_identity = SessionIdentity("s")
    hooks.open(session_identity, SimpleNamespace(params={}))
    chunks: list[TimedChunk] = []
    new_reply_tokens = list(range(100, 100 + CODEC_CHUNK_SIZE))
    units = [
        (SPEAKING_TOKENS, False, True, False, []),
        (SPEAKING_TOKENS, False, False, False, []),
        (SPEAKING_TOKENS, True, False, False, []),
        (new_reply_tokens, False, True, True, ["weather in Nanjing"]),
    ]
    for (
        codec_tokens,
        is_listen,
        speech_turn_start,
        ends_previous_turn,
        delegates,
    ) in units:
        append = speech_append(
            session_identity, chunks, codec_tokens=codec_tokens, is_listen=is_listen
        )
        append.payload.data["speech_turn_start"] = speech_turn_start
        append.payload.data["ends_previous_turn"] = ends_previous_turn
        append.payload.data["delegates"] = delegates
        hooks.append_batch([append])
    fresh_hooks = speech_hooks(open_runtime([]))
    fresh_hooks.open(session_identity, SimpleNamespace(params={}))
    fresh_chunks: list[TimedChunk] = []
    fresh_hooks.append_batch(
        [
            speech_append(
                session_identity,
                fresh_chunks,
                codec_tokens=new_reply_tokens,
                is_listen=False,
            )
        ]
    )

    assert [
        (chunk.turn, chunk.payload["end_of_turn"], bool(chunk.payload["pcm"]))
        for chunk in chunks
    ] == [
        (0, False, True),
        (0, False, True),
        (0, False, True),
        (0, True, True),
        (1, False, True),
    ]
    assert chunks[3].payload["is_speech_cut"] is True
    assert chunks[4].payload["pcm"] == fresh_chunks[0].payload["pcm"]
    assert [chunk.payload["delegates"] for chunk in chunks[:4]] == [[]] * 4
    assert chunks[4].payload["delegates"] == ["weather in Nanjing"]


def test_a_new_reply_cut_and_an_exhausted_talker_budget_report_distinct_causes() -> (
    None
):
    """The previous reply's vocoder flush used to look like the new reply exhausting its speech budget."""
    hooks = speech_hooks(open_runtime([]))
    identity = SessionIdentity("s")
    hooks.open(identity, SimpleNamespace(params={}))
    chunks: list[TimedChunk] = []
    first_reply = speech_append(
        identity, chunks, codec_tokens=SPEAKING_TOKENS, is_listen=False
    )
    hooks.append_batch([first_reply])
    next_reply = speech_append(
        identity, chunks, codec_tokens=SPEAKING_TOKENS, is_listen=False
    )
    next_reply.payload.data["ends_previous_turn"] = True
    hooks.append_batch([next_reply])
    last_unit = speech_append(
        identity, chunks, codec_tokens=SPEAKING_TOKENS, is_listen=True, end_of_turn=True
    )
    last_unit.payload.data.update(is_speech_cut=True, is_talker_budget_exhausted=True)
    hooks.append_batch([last_unit])

    converter = OutputConverter()
    finished = []
    for chunk in chunks:
        output = OutputChunk.from_dict(
            {
                **chunk.to_dict(),
                "session_identity": identity.to_dict(),
                "input_seq": chunk.seq,
            }
        )
        finished.extend(
            event for event in converter(output) if isinstance(event, ResponseFinished)
        )
    assert [(reply.status, reply.reason, reply.ended_by) for reply in finished] == [
        ("incomplete", "max_output_tokens", None),
        ("incomplete", "max_output_tokens", "talker_budget"),
    ]


@pytest.mark.parametrize(
    ("ended_by", "status", "reason"),
    [
        ("model_turn_end", "completed", "stop"),
        ("input_end", "completed", "stop"),
        ("talker_budget", "incomplete", "max_output_tokens"),
        ("tail_cap", "incomplete", "max_output_tokens"),
        ("client_cancel", "cancelled", "interrupted"),
    ],
)
def test_partial_audio_keeps_the_reply_open_until_its_end_cause_arrives(
    ended_by: ResponseEndedBy,
    status: ResponseStatus,
    reason: str,
) -> None:
    """Partial audio from a terminal unit must reach the client before its sole response.done carries the end cause."""
    runtime = open_runtime([])
    hooks = SpeechHooks(
        runtime,
        b"voice",
        gather_window_ms=DEFAULT_SPEECH_SETTINGS.gather_window_ms,
        stream_decode_chunks=True,
    )
    identity = SessionIdentity("s")
    hooks.open(identity, SimpleNamespace(params={}))
    chunks: list[TimedChunk] = []
    append = speech_append(
        identity,
        chunks,
        codec_tokens=list(range(2 * CODEC_CHUNK_SIZE)),
        is_listen=False,
        end_of_turn=True,
        eos=ended_by == "input_end",
    )
    append.payload.data.update(
        is_speech_cut=ended_by == "talker_budget",
        is_talker_budget_exhausted=ended_by == "talker_budget",
        delegates=["check the weather"],
    )
    hooks.append_batch([append])
    assert len(chunks) >= 2
    converter = OutputConverter()
    converter.tail_cap_reached = ended_by == "tail_cap"
    events: list[OutputEvent] = []
    for chunk in chunks[:-1]:
        assert chunk.payload["is_partial_unit"] and not chunk.eos
        assert not chunk.payload["end_of_turn"]
        assert not chunk.payload["is_speech_cut"]
        assert not chunk.payload["is_talker_budget_exhausted"]
        partial_events = converter(
            OutputChunk.from_dict(
                {
                    **chunk.to_dict(),
                    "session_identity": identity.to_dict(),
                    "input_seq": chunk.seq,
                }
            )
        )
        assert not any(
            isinstance(event, (ResponseFinished, FunctionCallFinished))
            for event in partial_events
        )
        events.extend(partial_events)
    if ended_by == "client_cancel":
        assert converter.cancel() is not None
    else:
        pass
    final_chunk = chunks[-1]
    assert not final_chunk.payload["is_partial_unit"]
    assert final_chunk.payload["end_of_turn"]
    assert [chunk.turn for chunk in chunks] == [0] * len(chunks)
    events.extend(
        converter(
            OutputChunk.from_dict(
                {
                    **final_chunk.to_dict(),
                    "session_identity": identity.to_dict(),
                    "input_seq": final_chunk.seq,
                }
            )
        )
    )
    (finished,) = [event for event in events if isinstance(event, ResponseFinished)]
    assert (finished.status, finished.reason, finished.ended_by) == (
        status,
        reason,
        ended_by,
    )
    assert project_output(finished)["sglang"]["ended_by"] == ended_by
    assert (
        "".join(event.text for event in events if isinstance(event, TextDelta)) == "hi"
    )
    if ended_by == "client_cancel":
        assert b"".join(
            event.pcm for event in events if isinstance(event, AudioDelta)
        ) == b"".join(chunk.payload["pcm"] for chunk in chunks[:-1])
    else:
        assert (
            len([event for event in events if isinstance(event, FunctionCallFinished)])
            == 1
        )
        assert b"".join(
            event.pcm for event in events if isinstance(event, AudioDelta)
        ) == b"".join(chunk.payload["pcm"] for chunk in chunks)
