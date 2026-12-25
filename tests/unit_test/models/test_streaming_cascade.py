# SPDX-License-Identifier: Apache-2.0
"""Cascade component protocols, configuration and launch profiles."""

import asyncio
import base64
import hashlib
import io
import json
import re
import threading
import time
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import onnxruntime
import pytest
import yaml

import sglang_omni.audio.speaker_embedding as speaker_embedding
from sglang_omni.admission import QueueFullError
from sglang_omni.audio.segmentation import UtteranceSegmenter
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.config.session_audio import StageGroup
from sglang_omni.models.fishaudio_drama3.config import Drama3PipelineConfig
from sglang_omni.models.streaming_cascade.alignment import AlignmentConfig
from sglang_omni.models.streaming_cascade.alignment import (
    progress as alignment_progress,
)
from sglang_omni.models.streaming_cascade.base import (
    ChatMessage,
    Replies,
    SpeakerSegment,
    audio_chunk,
    messages_chunk,
    messages_of,
    pause_complete_chunk,
    sentence_end,
    sentences,
    speech_span_end,
    text_chunk,
    transcript_chunk,
)
from sglang_omni.models.streaming_cascade.components import COMPONENTS
from sglang_omni.models.streaming_cascade.config import (
    ComponentGraphConfig,
    StreamingCascadePipelineConfig,
)
from sglang_omni.models.streaming_cascade.dialog import (
    CUT_REPLY_NOTE,
    SHORT_UTTERANCE_NOTE,
    Dialog,
    DialogConfig,
    heard_prefix,
)
from sglang_omni.models.streaming_cascade.generators import ChatChoice, ChatDelta
from sglang_omni.models.streaming_cascade.numerals import spoken_text
from sglang_omni.models.streaming_cascade.recognizers import (
    TURN_END_JUDGE_PROMPT,
    TURN_END_QUESTION,
    TURN_STATE_TOOL,
    OpenAITranscriptionRecognizer,
    UtteranceRecognizer,
    probe_realtime_service,
)
from sglang_omni.models.streaming_cascade.running_transcript import (
    RunningTranscript,
    RunningTranscriptConfig,
)
from sglang_omni.models.streaming_cascade.session import (
    ComponentHooks,
    ComponentSession,
)
from sglang_omni.models.streaming_cascade.speaker_transcription import (
    parse_speaker_segments,
)
from sglang_omni.models.streaming_cascade.synthesizers import OpenAISpeechSynthesizer
from sglang_omni.models.vad.node import vad_stage
from sglang_omni.models.vad.session import boundary_chunk
from sglang_omni.proto import StagePayload
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import (
    GRAPH_INPUT,
    TENTATIVE_BARGE_IN_METADATA_KEY,
    SessionIdentity,
    TentativeBargeInContext,
    TentativeBargeInSources,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    CONFIGURED,
    EARLY_TRANSCRIPT,
    EARLY_TRANSCRIPT_WITHDRAWN,
    HISTORY_PREFIX,
    IMAGE,
    IMAGE_FRAME,
    INTERRUPT,
    MESSAGES,
    PAUSE_COMPLETE,
    PCM16,
    PCM_F32,
    REPLY_DELIVERED,
    REPLY_HEARD,
    REPLY_PROGRESS,
    REPLY_SENTENCE,
    REPLY_SYNTHESIZED,
    REPLY_TRACE,
    RESUME_OUTPUT,
    SEGMENTATION_MODE,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SPEECH_ID,
    SPEECH_PAUSED,
    SPEECH_RESUMED,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TENTATIVE_BARGE_IN_GROUP_COMPLETE,
    TENTATIVE_BARGE_IN_GROUP_ID,
    TENTATIVE_BARGE_IN_SPEECH_IDS,
    TEXT_DELTA,
    TRANSCRIPT_FORMAT,
    TRUNCATE,
    TURN_DONE,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    YIELD_OUTPUT,
    AudioPort,
    ImagePort,
    PluginPort,
    SessionPorts,
    control_type,
)
from sglang_omni.scheduling.message import IncomingMessage
from sglang_omni.scheduling.session import SessionScheduler
from sglang_omni.serve.speech_service import SpeechRequestValidator
from sglang_omni.utils.imports import import_string
from tests.unit_test.fixtures.cascade_backends import CHAT_MODEL
from tests.unit_test.fixtures.cascade_fakes import QUIET, Emitted, build, drain
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import (
    compute_registered,
    operation_metadata,
)

PROFILES = Path("examples/streaming_cascade/profiles")
PROFILE_NAMES = (
    "nemotron-qwen3-tts",
    "nemotron-stage-qwen3-tts",
    "qwen3-asr-qwen3-tts-vivian",
    "qwen3-asr-qwen3-tts-vivian-dflash",
    "qwen3-asr-inkling-2-mini-vivian-tts-tool",
    "qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu",
    "qwen3-asr-qwen3.8-27b-vivian-screen",
    "qwen3-asr-qwen3.8-27b-vivian-styles",
    "qwen3-asr-qwen3.8-27b-vivian-tts-tool",
    "qwen3-asr-streaming-qwen3-tts-vivian",
)
HTTP_PROFILE = PROFILES / "nemotron-qwen3-tts" / "launch.yaml"
CASCADE_PORTS = SessionPorts(
    input=(AudioPort(PCM16, 16000),),
    output=AudioPort(PCM_F32, 24000),
    unit_ms=200,
    controls=frozenset({COMMIT, CONFIGURE, INTERRUPT, TRUNCATE}),
    hot_settings=frozenset({"instructions", "sampling", "turn_detection"}),
    sampling_parameters=("temperature", "max_new_tokens_per_unit"),
    turn_detection_types=("server_vad",),
)


def profile_config(profile: str) -> StreamingCascadePipelineConfig:
    return ConfigManager.from_file(str(PROFILES / profile / "launch.yaml")).config


@pytest.mark.asyncio
async def test_speech_over_a_reply_makes_the_dialog_interrupt_before_turn_interrupted():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk("Hello world.", 1),
            control_chunk(SPEECH_STARTED),
        ],
    )
    assert [control_type(o) for o in outputs] == [
        TURN_QUEUED,
        TURN_STARTED,
        None,
        INTERRUPT,
        TURN_INTERRUPTED,
    ]


@pytest.mark.asyncio
async def test_a_named_interrupt_for_an_old_turn_keeps_the_current_reply_open():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("first", True),
            text_chunk("First answer.", 1),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("second", True),
            text_chunk("Second answer.", 2),
            lambda: dialog.control(control_chunk(INTERRUPT, turn=1)),
        ],
    )

    assert dialog.reply_turn == 2
    assert dialog.reply is not None
    assert INTERRUPT not in [control_type(output) for output in outputs]
    assert TURN_INTERRUPTED not in [control_type(output) for output in outputs]


@pytest.mark.asyncio
async def test_a_truncate_after_turn_done_cuts_the_reply_that_was_still_playing():
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk("Hello world. Second sentence.", 1),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=12, audio_ms=1000)
            ),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=29, audio_ms=2000)
            ),
            control_chunk(TURN_DONE, turn=1),
            control_chunk(TRUNCATE, t_ms=1500),
        ],
    )
    assert dialog.messages[-1].content == "Hello world."
    assert dialog.messages[-1].is_cut
    await drain(dialog, [transcript_chunk("next", True)])
    await drain(dialog, [control_chunk(TRUNCATE, t_ms=0)])
    assert dialog.messages[-2].content == "Hello world."


REPLY = "One two.\nThree four. 五六。七八。"
# Note (Junnan Li): Sentence ends at characters 8, 20 and 24 (and the reply's end, 28), with their audio ending at 1000, 2000 and 2500 ms.
REPLY_PROGRESS_POINTS = [(8, 1000.0), (20, 2000.0), (24, 2500.0)]


@pytest.mark.parametrize(
    "heard_ms, text_end, uncertain",
    [
        (0, 0, False),
        (400, 0, True),
        (1000, 8, False),
        (1500, 8, True),
        (2000, 20, False),
        (2400, 20, True),
        (2500, 24, False),
        (2900, 24, True),
    ],
)
def test_heard_prefix_cuts_at_the_last_sentence_heard_to_its_end(
    heard_ms, text_end, uncertain
):
    assert heard_prefix(REPLY_PROGRESS_POINTS, heard_ms, REPLY) == (
        text_end,
        uncertain,
    )


def test_heard_prefix_is_certain_once_the_whole_reply_was_heard():
    assert heard_prefix([*REPLY_PROGRESS_POINTS, (28, 3000.0)], 3600, REPLY) == (
        28,
        False,
    )
    assert heard_prefix([(8, 1000.0)], 1500, "One two.  ") == (8, False)


def test_forced_alignment_marks_its_progress_boundaries():
    outputs: list[TimedChunk] = []
    alignment_progress(outputs.append, 1, 4, 500.0, aligned=True)
    assert control_type(outputs[0]) == REPLY_PROGRESS
    assert outputs[0].payload == {
        "type": REPLY_PROGRESS,
        "text_end": 4,
        "audio_ms": 500.0,
        "aligned": True,
    }


@pytest.mark.asyncio
async def test_sentences_keep_the_reply_spacing_and_split_cjk_without_spaces():
    deltas = [
        text_chunk(part, 1) for part in ("One two.\nThr", "ee four. 五六。", "七八。")
    ]

    async def stream():
        for delta in deltas:
            yield delta

    spans = [span async for span, _ in sentences(stream(), max_words=24)]
    assert spans == ["One two.", "\nThree four.", " 五六。", "七八。"]
    assert "".join(spans) == REPLY


@pytest.mark.asyncio
async def test_sentences_say_which_spans_end_their_sentence():
    """A span cut by max_words does not end its sentence, also in the reply's last sentence, which is cut only once the reply is complete."""

    async def stream():
        yield text_chunk("Sure. Alpha beta gamma delta.", 1)

    assert [pair async for pair in sentences(stream(), max_words=3)] == [
        ("Sure.", True),
        (" Alpha beta", False),
        (" gamma delta.", True),
    ]


async def spans_of(*parts: str, max_words: int = 24) -> list[str]:
    async def stream():
        for part in parts:
            yield text_chunk(part, 1)

    return [span async for span, _ in sentences(stream(), max_words)]


@pytest.mark.asyncio
async def test_sentences_stream_a_cjk_reply_sentence_by_sentence():
    spans = await spans_of("你好。今天天", "气很好！我们走吧；", "好…再见。")
    assert spans == ["你好。", "今天天气很好！", "我们走吧；", "好…", "再见。"]


@pytest.mark.asyncio
async def test_sentences_end_each_line_of_a_list():
    reply = "Steps:\n- open the door\n- walk in; sit down\n"
    spans = await spans_of(reply)
    assert spans == ["Steps:", "\n- open the door", "\n- walk in;", " sit down", "\n"]
    assert "".join(spans) == reply


@pytest.mark.asyncio
async def test_sentences_split_after_an_abbreviation():
    # Note (Junnan Li): Abbreviations are not recognised; "Dr." ends a sentence of its own, which costs one more speech request but keeps the text.
    assert await spans_of("Dr. Smith is here. ", "Welcome!") == [
        "Dr.",
        " Smith is here.",
        " Welcome!",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, spans",
    [
        (
            "I apologize for the short answer earlier. ",
            ["I apologize for the", " short answer earlier.", " "],
        ),
        (
            "Dolphins recognize their friends, just like people recognize names. ",
            [
                "Dolphins recognize their friends,",
                " just like people recognize names.",
                " ",
            ],
        ),
        (
            "While a full history is too long to give here, the main points are clear. ",
            [
                "While a full history is too",
                " long to give here,",
                " the main points are clear.",
                " ",
            ],
        ),
    ],
    ids=["two-halves", "clause-end", "long-sentence"],
)
async def test_a_long_sentence_is_cut_into_spans_of_at_least_half_the_cap(reply, spans):
    """A sentence one word past the cap left its last word to be synthesized alone, which sometimes ran the speech model to its length limit."""
    assert await spans_of(*(word + " " for word in reply.split()), max_words=6) == spans


def test_incremental_speech_cuts_complete_clause_before_sentence():
    clause = "At the edge of town,"
    sentence = clause + " a rabbit waited."
    assert speech_span_end(clause, 10, 5) is None
    assert speech_span_end(clause + " ", 10, 5) == len(clause)
    assert speech_span_end(sentence, 10, 0, is_complete=True) == len(sentence)
    assert speech_span_end(sentence, 10, 5, is_complete=True) == len(clause)


def test_a_long_sentence_is_cut_once_its_rest_cannot_be_shorter_than_half_the_cap():
    assert sentence_end("one two three four five six ", 6) is None
    assert sentence_end("one two three four five six seven ", 6) is None
    assert sentence_end("one two three four five six seven eight ", 6) == len(
        "one two three four five six"
    )


@pytest.mark.asyncio
async def test_sentences_keep_the_word_cap():
    assert await spans_of("one two three four five", max_words=2) == [
        "one two",
        " three four",
        " five",
    ]


@pytest.mark.asyncio
async def test_a_truncate_after_speech_over_a_reply_keeps_the_heard_sentences_and_marks_the_cut():
    dialog = build({"kind": "dialog"})
    progress = [
        lambda text_end=text_end, audio_ms=audio_ms: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=1, text_end=text_end, audio_ms=audio_ms)
        )
        for text_end, audio_ms in REPLY_PROGRESS_POINTS[:2]
    ]
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            *progress,
            control_chunk(SPEECH_STARTED),
            control_chunk(TRUNCATE, t_ms=2300),
            transcript_chunk("what did you say", True),
        ],
    )
    assert [control_type(o) for o in outputs][3:5] == [INTERRUPT, TURN_INTERRUPTED]
    assert dialog.messages[2].content == "One two.\nThree four."
    assert dialog.messages[2].uncertain
    prompt = [o for o in outputs if o.format == MESSAGES][-1]
    assert prompt.payload["messages"][0]["content"].endswith(CUT_REPLY_NOTE)
    assert prompt.payload["messages"][2] == {
        "role": "assistant",
        "content": "One two.\nThree four.…",
    }
    assert messages_of(prompt)[-1].content == "what did you say"


@pytest.mark.asyncio
async def test_progress_of_the_interrupted_reply_still_counts_after_the_interrupt():
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            control_chunk(SPEECH_STARTED),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
            control_chunk(TRUNCATE, t_ms=1000),
        ],
    )
    assert dialog.messages[2].content == "One two."
    assert not dialog.messages[2].uncertain


@pytest.mark.asyncio
async def test_progress_that_arrives_after_the_truncate_re_cuts_the_interrupted_reply():
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("A question?", True),
            text_chunk(REPLY, 1),
            control_chunk(SPEECH_STARTED, t_ms=900),
            control_chunk(TRUNCATE, t_ms=1000),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
        ],
    )
    assert dialog.messages[2].content == "One two."
    assert not dialog.messages[2].uncertain


@pytest.mark.asyncio
async def test_each_cut_after_the_client_truncate_is_reported_as_reply_heard():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("A question?", True),
            text_chunk(REPLY, 1),
            control_chunk(SPEECH_STARTED, t_ms=900),
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300),
            control_chunk(TRUNCATE, t_ms=1000),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
        ],
    )
    assert [
        (o.turn, o.payload["text_end"])
        for o in outputs
        if control_type(o) == REPLY_HEARD
    ] == [(1, 0), (1, 8)]


def interrupted_dialog(*after: object) -> tuple[object, list[object]]:
    """A dialog whose reply REPLY was interrupted after its first two sentence ends arrived, with after fed next."""
    dialog = build({"kind": "dialog"})
    progress = [
        lambda text_end=text_end, audio_ms=audio_ms: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=1, text_end=text_end, audio_ms=audio_ms)
        )
        for text_end, audio_ms in REPLY_PROGRESS_POINTS[:2]
    ]
    return dialog, [
        transcript_chunk("question", True),
        text_chunk(REPLY, 1),
        *progress,
        control_chunk(SPEECH_STARTED),
        *after,
    ]


@pytest.mark.asyncio
async def test_an_interrupted_reply_keeps_nothing_until_its_delivered_audio_is_known():
    dialog, inputs = interrupted_dialog()
    await drain(dialog, inputs)
    assert (dialog.messages[2].role, dialog.messages[2].content) == ("assistant", "")


@pytest.mark.asyncio
async def test_without_a_truncate_the_interrupted_reply_keeps_the_sentences_delivered_to_their_end():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300)
    )
    await drain(dialog, inputs)
    assert dialog.messages[2].content == "One two.\nThree four."
    assert dialog.messages[2].uncertain


@pytest.mark.asyncio
async def test_a_later_truncate_moves_the_cut_back_but_never_past_the_delivered_audio():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300),
        control_chunk(TRUNCATE, t_ms=1200),
    )
    await drain(dialog, inputs)
    assert dialog.messages[2].content == "One two."
    await drain(dialog, [control_chunk(TRUNCATE, t_ms=2900)])
    assert dialog.messages[2].content == "One two.\nThree four."


def history(dialog) -> list[tuple[str, str]]:
    return [(message.role, message.content) for message in dialog.messages]


def prompts(outputs: list[TimedChunk]) -> list[list[tuple[str, str]]]:
    """The history of each messages chunk the dialog sent to the language model."""
    return [
        [(message.role, message.content) for message in messages_of(o)]
        for o in outputs
        if o.format == MESSAGES
    ]


SECOND_REPLY = "Sure. Here it is."
# note (luojiaxuan): What the history keeps of REPLY interrupted after its first two sentence ends with 2300 ms of its audio delivered.
HEARD = "One two.\nThree four."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "during, after, first, second",
    [
        ([control_chunk(TRUNCATE, turn=1, t_ms=1200)], [], "One two.", SECOND_REPLY),
        ([], [control_chunk(TRUNCATE, turn=1, t_ms=200)], HEARD, SECOND_REPLY),
        ([], [control_chunk(TRUNCATE, turn=2, t_ms=1000)] * 2, HEARD, "Sure."),
        ([], [control_chunk(TRUNCATE, turn=2, t_ms=60000)], HEARD, SECOND_REPLY),
        ([], [control_chunk(TRUNCATE, t_ms=1000)], HEARD, "Sure."),
        ([control_chunk(TRUNCATE, t_ms=1200)], [], HEARD, SECOND_REPLY),
    ],
    ids=["late", "stale", "repeated", "past-the-end", "unnamed", "unnamed-during"],
)
async def test_a_truncate_cuts_only_the_reply_of_its_turn(during, after, first, second):
    """A truncate cut whichever ended reply the dialog still held, so one for an earlier reply cut the next one."""
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300),
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("next", True),
        text_chunk(SECOND_REPLY, 2),
        *during,
        lambda: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=2, text_end=5, audio_ms=800)
        ),
        lambda: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=2, text_end=17, audio_ms=1600)
        ),
        control_chunk(TURN_DONE, turn=2),
        *after,
    )
    await drain(dialog, inputs)
    assert [message.content for message in dialog.messages[2::2]] == [first, second]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interrupt, heard_ms, heard_end, is_cut_in_last_prompt, last_prompt",
    [
        (
            INTERRUPT,
            1500,
            8,
            True,
            [
                ("user", "question"),
                ("assistant", "One two.…"),
                ("user", "next"),
                ("assistant", SECOND_REPLY),
                ("user", "third"),
            ],
        ),
        (
            SPEECH_STARTED,
            1500,
            8,
            True,
            [("user", "question"), ("assistant", "One two.…"), ("user", "next third")],
        ),
        (
            INTERRUPT,
            500,
            0,
            False,
            [("user", "question next"), ("assistant", SECOND_REPLY), ("user", "third")],
        ),
    ],
    ids=["interrupt", "speech", "nothing-heard"],
)
async def test_an_utterance_waiting_when_its_reply_is_interrupted_hears_what_was_delivered(
    interrupt, heard_ms, heard_end, is_cut_in_last_prompt, last_prompt
):
    """An utterance that arrived during a reply got its own reply the moment that reply was interrupted, so its prompt kept nothing of the interrupted reply and joined the two questions, and the delivered audio and the client's truncate that came next were ignored."""
    dialog = build({"kind": "dialog"})
    progress = [
        lambda text_end=text_end, audio_ms=audio_ms: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=1, text_end=text_end, audio_ms=audio_ms)
        )
        for text_end, audio_ms in REPLY_PROGRESS_POINTS[:2]
    ]
    if interrupt == INTERRUPT:
        stop = [lambda: dialog.control(control_chunk(INTERRUPT))]
        second = [
            text_chunk(SECOND_REPLY, 2),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=2, text_end=17, audio_ms=1200)
            ),
        ]
        rest = [control_chunk(TURN_DONE, turn=2)]
    else:
        # note (luojiaxuan): The user is still speaking when the second reply begins, so it ends before its first text.
        stop = [control_chunk(SPEECH_STARTED)]
        second = [control_chunk(REPLY_DELIVERED, turn=2, audio_ms=0)]
        rest = [control_chunk(SPEECH_STOPPED)]
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            *progress,
            transcript_chunk("next", True),
            *stop,
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300),
            *second,
            control_chunk(TRUNCATE, turn=1, t_ms=heard_ms),
            *rest,
            transcript_chunk("third", True),
        ],
    )
    system = ("system", dialog.config.system_prompt)
    cut_system = ("system", f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}")
    assert prompts(outputs) == [
        [system, ("user", "question")],
        [
            cut_system,
            ("user", "question"),
            ("assistant", f"{HEARD}…"),
            ("user", "next"),
        ],
        [cut_system if is_cut_in_last_prompt else system, *last_prompt],
    ]
    assert [
        (o.turn, o.payload["text_end"])
        for o in outputs
        if control_type(o) == REPLY_HEARD
    ] == [(1, heard_end)]


@pytest.mark.asyncio
async def test_a_late_truncate_of_a_reply_that_left_no_entry_changes_nothing():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=600),
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("wait, what?", True),
        control_chunk(TRUNCATE, turn=1, t_ms=1500),
        text_chunk(SECOND_REPLY, 2),
        control_chunk(TURN_DONE, turn=2),
    )
    await drain(dialog, inputs)
    assert history(dialog)[1:] == [
        ("user", "question wait, what?"),
        ("assistant", SECOND_REPLY),
    ]


@pytest.mark.asyncio
async def test_a_reply_interrupted_in_its_first_sentence_leaves_no_answer_and_joins_the_questions():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=600),
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("wait, what?", True),
    )
    outputs = await drain(dialog, inputs)
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question wait, what?"),
    ]


@pytest.mark.asyncio
async def test_a_reply_interrupted_before_any_audio_leaves_no_answer():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("I tried several times,", True),
            control_chunk(SPEECH_STARTED),
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=0),
            control_chunk(SPEECH_STOPPED),
            transcript_chunk("and this is my fourth attempt.", True),
            text_chunk("Sorry to hear that.", 2),
            control_chunk(TURN_DONE, turn=2),
        ],
    )
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "I tried several times, and this is my fourth attempt."),
    ]
    assert history(dialog)[1:] == [
        ("user", "I tried several times, and this is my fourth attempt."),
        ("assistant", "Sorry to hear that."),
    ]


@pytest.mark.asyncio
async def test_a_reply_truncated_to_nothing_leaves_no_answer():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            control_chunk(TURN_DONE, turn=1),
            control_chunk(TRUNCATE, t_ms=0),
            transcript_chunk("hello?", True),
        ],
    )
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question hello?"),
    ]


@pytest.mark.asyncio
async def test_a_reply_that_finished_without_text_leaves_no_answer():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("are you there?", True),
        ],
    )
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question are you there?"),
    ]


@pytest.mark.asyncio
async def test_a_partly_heard_reply_keeps_its_heard_prefix_between_the_questions():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2300),
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("wait, what?", True),
    )
    outputs = await drain(dialog, inputs)
    assert prompts(outputs)[-1] == [
        ("system", f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}"),
        ("user", "question"),
        ("assistant", "One two.\nThree four.…"),
        ("user", "wait, what?"),
    ]


@pytest.mark.asyncio
async def test_utterances_over_unheard_replies_in_a_row_join_one_user_message():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("first", True),
            text_chunk("Reply one.", 1),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=10, audio_ms=1000)
            ),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("second", True),
            control_chunk(SPEECH_STARTED),
            control_chunk(REPLY_DELIVERED, turn=2, audio_ms=0),
            control_chunk(SPEECH_STOPPED),
            transcript_chunk("third", True),
            control_chunk(SPEECH_STARTED),
            control_chunk(REPLY_DELIVERED, turn=3, audio_ms=0),
            control_chunk(SPEECH_STOPPED),
            transcript_chunk("fourth", True),
            text_chunk("Reply four.", 4),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=4, text_end=11, audio_ms=1000)
            ),
            control_chunk(SPEECH_STARTED),
            control_chunk(REPLY_DELIVERED, turn=4, audio_ms=1000),
            control_chunk(SPEECH_STOPPED),
            transcript_chunk("fifth", True),
        ],
    )
    system = ("system", dialog.config.system_prompt)
    assert prompts(outputs) == [
        [system, ("user", "first")],
        [system, ("user", "first"), ("assistant", "Reply one."), ("user", "second")],
        [
            system,
            ("user", "first"),
            ("assistant", "Reply one."),
            ("user", "second third"),
        ],
        [
            system,
            ("user", "first"),
            ("assistant", "Reply one."),
            ("user", "second third fourth"),
        ],
        [
            ("system", f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}"),
            ("user", "first"),
            ("assistant", "Reply one."),
            ("user", "second third fourth"),
            ("assistant", "Reply four.…"),
            ("user", "fifth"),
        ],
    ]


@pytest.mark.asyncio
async def test_the_next_request_to_the_language_model_has_no_empty_answer():
    dialog, inputs = interrupted_dialog(
        control_chunk(TRUNCATE, t_ms=0),
        control_chunk(SPEECH_STOPPED),
        transcript_chunk("wait, what?", True),
    )
    prompt = [o for o in await drain(dialog, inputs) if o.format == MESSAGES][-1]
    bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        events = [
            {"choices": [{"delta": {"content": "Sure."}, "finish_reason": None}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        stream = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, text=f"{stream}data: [DONE]\n\n")

    generator = build({"kind": "openai_chat", **HTTP_SERVICE})
    generator.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    await drain(generator, [prompt])
    assert bodies[0]["messages"] == [
        {"role": "system", "content": dialog.config.system_prompt},
        {"role": "user", "content": "question wait, what?"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_llm_trace_only_reports_the_stream_boundaries_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    enabled: bool,
) -> None:
    if enabled:
        monkeypatch.setenv("SGLANG_OMNI_CASCADE_TRACE", "1")
    else:
        monkeypatch.delenv("SGLANG_OMNI_CASCADE_TRACE", raising=False)

    async def complete(messages, tool_choice):
        yield ChatChoice(delta=ChatDelta())
        yield ChatChoice(delta=ChatDelta(content="First."))
        yield ChatChoice(delta=ChatDelta(content=" Second."))
        yield ChatChoice(delta=ChatDelta(), finish_reason="stop")

    generator = build({"kind": "openai_chat", **HTTP_SERVICE})
    generator.complete = complete
    try:
        chunks = await drain(generator, [messages_chunk([], 3)])
    finally:
        await generator.close()
    assert [
        chunk.payload["stage"] if control_type(chunk) == REPLY_TRACE else chunk.format
        for chunk in chunks
    ] == (
        [
            "llm.start",
            "llm.first_delta",
            TEXT_DELTA,
            TEXT_DELTA,
            "llm.done",
            SESSION_CONTROL,
        ]
        if enabled
        else [TEXT_DELTA, TEXT_DELTA, SESSION_CONTROL]
    )


@pytest.mark.asyncio
async def test_delivered_audio_of_another_turn_does_not_cut_the_reply():
    dialog, inputs = interrupted_dialog(
        control_chunk(REPLY_DELIVERED, turn=7, audio_ms=2300)
    )
    await drain(dialog, inputs)
    assert dialog.messages[2].content == ""


@pytest.mark.asyncio
async def test_a_truncate_past_the_reply_end_keeps_it_whole_and_unmarked():
    dialog = build({"kind": "dialog"})
    progress = [
        lambda text_end=text_end, audio_ms=audio_ms: dialog.control(
            control_chunk(REPLY_PROGRESS, turn=1, text_end=text_end, audio_ms=audio_ms)
        )
        for text_end, audio_ms in [*REPLY_PROGRESS_POINTS, (len(REPLY), 3000.0)]
    ]
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            *progress,
            control_chunk(TURN_DONE, turn=1),
            control_chunk(TRUNCATE, t_ms=3600),
            transcript_chunk("next", True),
        ],
    )
    assert not dialog.messages[2].is_cut
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question"),
        ("assistant", REPLY),
        ("user", "next"),
    ]


@pytest.mark.asyncio
async def test_a_reply_interrupted_after_all_its_text_was_heard_is_still_marked_cut():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk("One two.", 1),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
            control_chunk(SPEECH_STARTED),
            control_chunk(TRUNCATE, t_ms=1500),
            control_chunk(SPEECH_STOPPED),
            transcript_chunk("wait, what?", True),
        ],
    )
    assert dialog.messages[2].is_cut
    assert prompts(outputs)[-1] == [
        ("system", f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}"),
        ("user", "question"),
        ("assistant", "One two.…"),
        ("user", "wait, what?"),
    ]


@pytest.mark.asyncio
async def test_a_finished_reply_the_model_ends_with_an_ellipsis_does_not_read_as_cut():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk("Rome was an empire,…", 1),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("and then?", True),
        ],
    )
    assert dialog.messages[2].content == "Rome was an empire,…"
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question"),
        ("assistant", "Rome was an empire,"),
        ("user", "and then?"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("heard_ms", "cut_reply"),
    [
        (1000, "That is normal.…"),
        (2000, "That is normal. [calm] Breathe slowly.…"),
    ],
)
async def test_the_prompt_puts_back_the_style_tags_of_the_reply_the_history_keeps(
    heard_ms, cut_reply
):
    """The prompts after a styled reply showed it without its tags; the history keeps only the reply text, and a style whose text the cut dropped shows no tag."""
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("I passed!", True),
            text_chunk("Great news! ", 1, style="cheerful"),
            text_chunk("Well done.", 1, style="cheerful"),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("But I feel nervous.", True),
            text_chunk("That is normal. ", 2),
            text_chunk("Breathe slowly.", 2, style="calm"),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=2, text_end=16, audio_ms=1000)
            ),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=2, text_end=31, audio_ms=2000)
            ),
            control_chunk(SPEECH_STARTED),
            control_chunk(TRUNCATE, t_ms=heard_ms),
            transcript_chunk("Thanks.", True),
        ],
    )
    assert dialog.messages[2].content == "Great news! Well done."
    assert prompts(outputs)[-1] == [
        ("system", f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}"),
        ("user", "I passed!"),
        ("assistant", "[cheerful] Great news! Well done."),
        ("user", "But I feel nervous."),
        ("assistant", cut_reply),
        ("user", "Thanks."),
    ]


@pytest.mark.asyncio
async def test_a_reply_that_finished_stays_whole_without_a_truncate():
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            control_chunk(TURN_DONE, turn=1),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
        ],
    )
    assert dialog.messages[2].content == REPLY


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resumed, note, history",
    [
        (
            "before_the_reply_opens",
            "",
            [("user", "Ten companies. That let you teach English online.")],
        ),
        (
            "before_its_audio",
            "",
            [("user", "Ten companies. That let you teach English online.")],
        ),
        (
            "after_its_first_sentence",
            f" {CUT_REPLY_NOTE}",
            [
                ("user", "Ten companies."),
                ("assistant", "One two.…"),
                ("user", "That let you teach English online."),
            ],
        ),
    ],
)
async def test_speech_that_resumes_after_the_utterance_ended_interrupts_its_reply(
    resumed, note, history
):
    dialog = build({"kind": "dialog"})
    question = transcript_chunk("Ten companies.", True)
    speech = control_chunk(SPEECH_STARTED, t_ms=1800)
    reply = {
        "before_the_reply_opens": [speech, question],
        "before_its_audio": [
            question,
            text_chunk(REPLY, 1),
            speech,
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=0),
        ],
        "after_its_first_sentence": [
            question,
            text_chunk(REPLY, 1),
            lambda: dialog.control(
                control_chunk(REPLY_PROGRESS, turn=1, text_end=8, audio_ms=1000)
            ),
            speech,
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=1000),
        ],
    }[resumed]
    outputs = await drain(
        dialog,
        [
            control_chunk(SPEECH_STARTED, t_ms=0),
            control_chunk(SPEECH_STOPPED, t_ms=1000),
            *reply,
            control_chunk(SPEECH_STOPPED, t_ms=4000),
            transcript_chunk("That let you teach English online.", True),
        ],
    )
    assert [control_type(o) for o in outputs if o.turn == 1] == [
        TURN_QUEUED,
        TURN_STARTED,
        None,
        INTERRUPT,
        TURN_INTERRUPTED,
    ]
    assert [control_type(o) for o in outputs if o.turn == 2] == [
        TURN_QUEUED,
        TURN_STARTED,
        None,
    ]
    assert [(m.role, m.content) for m in messages_of(outputs[-1])] == [
        ("system", dialog.config.system_prompt + note),
        *history,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("end", [SPEECH_STOPPED, COMMIT])
async def test_a_reply_opens_once_the_speech_of_its_utterance_ended(end):
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            control_chunk(SPEECH_STARTED, t_ms=0),
            control_chunk(end, t_ms=1000),
            transcript_chunk("question", True),
            text_chunk("Hello world.", 1),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    assert [control_type(o) for o in outputs] == [TURN_QUEUED, TURN_STARTED, None]
    assert dialog.messages[-1].content == "Hello world."


@pytest.mark.asyncio
async def test_replies_forget_interrupted_turns_once_a_later_reply_starts():
    replies = Replies()
    for turn in (1, 2, 4):
        await replies.interrupt(turn)
    replies.start(3, asyncio.sleep(0))
    await replies.finish()
    assert replies.interrupted == {4}


def test_extra_body_cannot_set_the_fields_the_chat_kind_sets():
    with pytest.raises(ValueError, match="extra_body cannot set"):
        COMPONENTS.parse(
            {"kind": "openai_chat", **HTTP_SERVICE, "extra_body": {"stream": False}}
        )
    config = COMPONENTS.parse(
        {
            "kind": "openai_chat",
            **HTTP_SERVICE,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        }
    )
    assert config.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    with pytest.raises(ValueError, match="extra_body cannot set regex"):
        COMPONENTS.parse(
            {
                "kind": "openai_chat",
                **HTTP_SERVICE,
                "extra_body": {"regex": ".*"},
                "constrain_style_tags": True,
            }
        )


def declared(nodes=None, publish=None, **fields) -> StreamingCascadePipelineConfig:
    """The HTTP profile's declaration with nodes and publish replacing its own."""
    data = yaml.safe_load(HTTP_PROFILE.read_text())
    return StreamingCascadePipelineConfig(
        model_path="m",
        session_nodes={**data["session_nodes"], **(nodes or {})},
        session_publish={**data["session_publish"], **(publish or {})},
        **fields,
    )


HTTP_SERVICE = {"base_url": "http://127.0.0.1:8000/v1", "model": "test-model"}
DECLARATION_ERRORS = r"""
- [{nodes: {tts: {kind: openai_speech, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [input]}}}, produces]
- [{nodes: {dialog: {kind: dialog, inputs: ["asr:session", llm]}}}, cannot take]
- [{nodes: {asr: {kind: nope, inputs: [input]}}}, unknown component kind]
- [{nodes: {vad: {stages: [vad], inputs: [input], threshold: 0.5}}}, belong to a node of a kind]
- [{nodes: {asr: {kind: realtime_transcription, base_url: "ws://127.0.0.1:8000", model: test-asr, stages: [asr], inputs: [input]}}}, either stages or a kind]
- [{nodes: {asr: {stages: [ears], inputs: [input]}}}, no stage group]
- [{publish: {ghost: [session]}}, publish names unknown nodes]
- [{publish: {asr: [text_delta]}}, does not produce]
- [{publish: {tts: [pcm_f32le]}}, no published node ends turns]
- [{publish: {llm: [session]}}, turns end twice]
- [{publish: {dialog: []}}, open turns]
- [{nodes: {extra: {kind: tool, inputs: [llm], tools: {}}}}, unknown component kind]
- [{nodes: {tts: {kind: openai_speech, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [llm, "input:session"]}}}, waits for reply.delivered]
- [{nodes: {dialog: {kind: dialog, inputs: [asr, {source: "llm:text_delta", feedback: true, overflow: drop_oldest, capacity: 1024}, "vad:session", "input:session", {kind: control, source: input, event: interrupt}, {kind: control, source: aligner, event: reply.progress}]}}}, waits for reply.delivered]
- [{nodes: {asr: {kind: openai_transcription, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [input, "vad:session"], turn_end_judge: {base_url: "http://127.0.0.1:8000/v1", model: test-model, silence_duration_ms: 600, answer_opening: "finished:"}}}}, each needs the other]
- [{nodes: {vad: {stages: [vad], inputs: [input, {kind: control, source: asr, event: speech.pause.complete}]}}}, each needs the other]
- [{nodes: {asr: {kind: openai_transcription, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [input, "vad:session"], turn_end_judge: {base_url: "http://127.0.0.1:8000/v1", model: test-model, silence_duration_ms: 600, answer_opening: "finished:", extra_body: {temperature: 1}}}, vad: {stages: [vad], inputs: [input, {kind: control, source: asr, event: speech.pause.complete}]}}}, extra_body cannot set]
"""


@pytest.mark.parametrize(
    "declaration, message",
    yaml.safe_load(DECLARATION_ERRORS),
)
def test_declaration_errors(declaration, message):
    with pytest.raises(ValueError, match=message):
        declared(**declaration)


def test_settings_merge_and_standard_names():
    settings = declared().component_graph()
    merged = settings.apply(
        {
            "instructions": "Be terse.",
            "sampling": {"temperature": 0.2, "max_new_tokens_per_unit": 64},
            "turn_detection": {"type": "server_vad", "silence_duration_ms": 800},
            "nodes": {"tts": {"voice": "b"}, "asr": {"timeout_s": 30}},
        }
    )
    assert merged.node("dialog").component.system_prompt == "Be terse."
    llm = merged.node("llm").component
    local = "http://127.0.0.1:8000/v1"
    assert (llm.temperature, llm.max_tokens, llm.base_url) == (0.2, 64, local)
    assert merged.node("tts").component.voice == "b"
    assert merged.node("asr").component.timeout_s == 30
    assert settings.node("dialog").component.system_prompt != "Be terse."
    asr = settings.apply(
        {"nodes": {"asr": {"kind": "openai_transcription", **HTTP_SERVICE}}}
    ).node("asr")
    assert (asr.component.base_url, asr.inputs) == (local, ("input", "vad:session"))
    assert ComponentGraphConfig.model_validate_json(merged.model_dump_json()) == merged
    for update, message in [
        ({"nodes": {"ghost": {}}}, "unknown node"),
        ({"nodes": {"llm": {"inputs": ["input"]}}}, "rewire"),
        ({"nodes": {"tts": {"voice": 3}}}, "voice"),
        ({"nodes": {"llm": {"base_url": "file:///tmp"}}}, "base_url"),
        ({"publish": {}}, "unknown cascade settings"),
        ({"sampling": {"top_k": 3}}, "unsupported sampling"),
        ({"instructions": 3}, "string"),
    ]:
        with pytest.raises(ValueError, match=message):
            settings.apply(update)


@pytest.mark.parametrize("speech_language", ["auto", "English", ""])
def test_a_dialog_language_is_checked_only_against_auto_speech_nodes(speech_language):
    """Under tts.language="auto", an unsupported dialog.language was accepted at load and by configure and failed the session with 400 at Qwen3-TTS, while a fixed or empty tts.language never sends dialog.language to the speech service."""
    nodes = yaml.safe_load(HTTP_PROFILE.read_text())["session_nodes"]
    dialog, tts = nodes["dialog"], nodes["tts"]
    unsupported = "supported_languages of node 'tts'"
    load = {
        "tts": {**tts, "language": speech_language},
        "dialog": {**dialog, "language": "Vietnamese"},
    }
    update = {
        "nodes": {
            "tts": {"language": speech_language},
            "dialog": {"language": "Vietnamese"},
        }
    }
    settings = declared().component_graph()
    if speech_language == "auto":
        with pytest.raises(ValueError, match=unsupported):
            declared(nodes=load)
        with pytest.raises(ValueError, match=unsupported):
            settings.apply(update)
        chinese = settings.apply({"nodes": {"dialog": {"language": "Chinese"}}})
        assert chinese.node("dialog").component.language == "Chinese"
        cantonese = settings.apply(
            {
                "nodes": {
                    "tts": {"supported_languages": ["Cantonese"]},
                    "dialog": {"language": "Cantonese"},
                }
            }
        )
        assert cantonese.node("dialog").component.language == "Cantonese"
    else:
        loaded = declared(nodes=load).component_graph()
        assert (
            loaded.node("tts").component.language,
            loaded.node("dialog").component.language,
        ) == (speech_language, "Vietnamese")
        configured = settings.apply(update)
        assert (
            configured.node("tts").component.language,
            configured.node("dialog").component.language,
        ) == (speech_language, "Vietnamese")
        with pytest.raises(ValueError, match=unsupported):
            configured.apply({"nodes": {"tts": {"language": "auto"}}})


TEXT_ONLY = """
nodes:
  - {name: asr, kind: openai_transcription, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [input]}
  - {name: dialog, kind: dialog, inputs: [asr, llm]}
  - {name: llm, kind: openai_chat, base_url: "http://127.0.0.1:8000/v1", model: test-model, inputs: [dialog]}
publish: {dialog: [session], llm: [text_delta, session]}
"""


TEXT_ONLY_STOPPABLE = TEXT_ONLY.replace(
    "inputs: [asr, llm]}",
    "inputs: [asr, llm, {kind: control, source: input, event: interrupt}]}",
)


@pytest.mark.asyncio
async def test_a_dialog_without_audio_answers_the_next_utterance_after_a_cancelled_reply():
    """A graph that sends no audio never reports reply.delivered, so the next reply must not wait for it."""
    settings = ComponentGraphConfig.model_validate(yaml.safe_load(TEXT_ONLY_STOPPABLE))
    assert settings.delivery_reporters("dialog") == []
    dialog = build({"kind": "dialog"})
    dialog.place(settings, "dialog")
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk(REPLY, 1),
            lambda: dialog.control(control_chunk(INTERRUPT)),
            transcript_chunk("next", True),
        ],
    )
    assert prompts(outputs)[-1] == [
        ("system", dialog.config.system_prompt),
        ("user", "question next"),
    ]


def dialog_stage(identity):
    """The text dialog under its session scheduler, a builder of the stage's operations, and a runner of one on its own thread."""
    settings = ComponentGraphConfig.model_validate(yaml.safe_load(TEXT_ONLY_STOPPABLE))
    scheduler = SessionScheduler(
        ComponentHooks("dialog", settings, timeout_s=5), max_concurrency=2
    )

    def operation(request_id, kind, chunk=None, *, should_preempt=False):
        metadata = operation_metadata(
            kind, identity, chunk, should_preempt=should_preempt
        )
        return StagePayload(request_id, OmniRequest(None, metadata=metadata), {})

    def start(payload):
        scheduler.inbox.put(IncomingMessage(payload.request_id, "new_request", payload))
        message = scheduler.inbox.get_nowait()
        thread = threading.Thread(target=scheduler.compute, args=(message.data,))
        thread.start()
        return thread

    return scheduler, operation, start


def streamed(scheduler):
    """The request id and chunk of each stream message the stage sent so far."""
    messages = []
    while not scheduler.outbox.empty():
        message = scheduler.outbox.get_nowait()
        if message.type == "stream":
            messages.append((message.request_id, TimedChunk.from_dict(message.data)))
    return messages


def test_a_client_cancel_while_a_dialog_append_is_in_flight_keeps_the_session(
    monkeypatch,
):
    """A client cancel preempts the dialog stage's in-flight appends; the dialog still takes the chunk and the session stays open."""
    entered, release = threading.Event(), threading.Event()
    handle = Dialog.handle

    def held_handle(dialog, chunk):
        if chunk.format == TRANSCRIPT_FORMAT and not release.is_set():
            entered.set()
            release.wait(5)
        else:
            pass
        handle(dialog, chunk)

    monkeypatch.setattr(Dialog, "handle", held_handle)
    identity = SessionIdentity("session")
    scheduler, operation, start = dialog_stage(identity)
    compute_registered(scheduler, operation("open", "open"))
    scheduler.inbox.put(
        IncomingMessage("read", "new_request", operation("read", "read"))
    )
    question = start(operation("question", "append", transcript_chunk("hi", True)))
    assert entered.wait(5)
    cancel = start(
        operation("cancel", "control", control_chunk(INTERRUPT), should_preempt=True)
    )
    assert scheduler.append_cancel_events["question"].wait(5)
    # note (luojiaxuan): the dialog takes the chunk only after the preempt has cancelled its append.
    time.sleep(0.1)
    release.set()
    for thread in (question, cancel):
        thread.join(10)
    assert not question.is_alive() and not cancel.is_alive()
    assert identity in scheduler.open_sessions
    assert prompts([chunk for _, chunk in streamed(scheduler)]) == [
        [("system", DialogConfig().system_prompt), ("user", "hi")]
    ]
    later = compute_registered(
        scheduler, operation("later", "append", transcript_chunk("again", True))
    )
    assert later.data == {"accepted": True}
    compute_registered(scheduler, operation("close", "close"))


def test_an_unscoped_stop_waits_for_an_inflight_followup_and_interrupts_its_reply(
    monkeypatch,
):
    """An unscoped stop waits for the append to advance Dialog to the reply it interrupts."""
    entered, release = threading.Event(), threading.Event()
    handle = Dialog.handle

    def held_handle(dialog, chunk):
        handle(dialog, chunk)
        if control_type(chunk) == TURN_DONE and chunk.turn == 1:
            entered.set()
            release.wait(5)

    monkeypatch.setattr(Dialog, "handle", held_handle)
    identity = SessionIdentity("session")
    scheduler, operation, start = dialog_stage(identity)
    compute_registered(scheduler, operation("open", "open"))
    scheduler.inbox.put(
        IncomingMessage("read", "new_request", operation("read", "read"))
    )
    compute_registered(
        scheduler, operation("question-1", "append", transcript_chunk("first", True))
    )
    compute_registered(scheduler, operation("reply", "append", text_chunk("answer", 1)))
    compute_registered(
        scheduler,
        operation("question-2", "append", transcript_chunk("second", True)),
    )
    finishing = start(
        operation("turn-done", "append", control_chunk(TURN_DONE, turn=1))
    )
    threads = [finishing]
    try:
        assert entered.wait(5)
        append_cancelled = scheduler.append_cancel_events["turn-done"]
        stop = start(
            operation(
                "client-stop",
                "control",
                control_chunk(INTERRUPT),
                should_preempt=False,
            )
        )
        threads.append(stop)
        assert not append_cancelled.is_set()
        assert stop.is_alive()
    finally:
        release.set()
        for thread in threads:
            thread.join(10)
    assert all(not thread.is_alive() for thread in threads)
    outputs = streamed(scheduler)
    assert [chunk.turn for _, chunk in outputs if chunk.format == MESSAGES] == [1, 2]
    assert [
        (control_type(chunk), chunk.turn)
        for _, chunk in outputs
        if control_type(chunk) in (INTERRUPT, TURN_INTERRUPTED)
    ] == [(INTERRUPT, 2), (TURN_INTERRUPTED, 2)]
    assert identity in scheduler.open_sessions
    compute_registered(scheduler, operation("close", "close"))


def test_a_client_cancel_while_the_dialog_interrupts_its_reply_keeps_the_interrupt(
    monkeypatch,
):
    """A client cancel that lands as the dialog cuts its reply for speech.started leaves the dialog's interrupt to reach the graph, since every dialog output goes out on the session's read."""
    identity = SessionIdentity("session")
    scheduler, operation, _ = dialog_stage(identity)
    interrupt_reply = Dialog.interrupt_reply

    def preempted_interrupt_reply(dialog):
        scheduler.inbox.put(
            IncomingMessage(
                "cancel",
                "new_request",
                operation(
                    "cancel", "control", control_chunk(INTERRUPT), should_preempt=True
                ),
            )
        )
        assert scheduler.append_cancel_events["speech"].is_set()
        interrupt_reply(dialog)

    monkeypatch.setattr(Dialog, "interrupt_reply", preempted_interrupt_reply)
    compute_registered(scheduler, operation("open", "open"))
    scheduler.inbox.put(
        IncomingMessage("read", "new_request", operation("read", "read"))
    )
    compute_registered(
        scheduler, operation("question", "append", transcript_chunk("hi", True))
    )
    speech = compute_registered(
        scheduler, operation("speech", "append", control_chunk(SPEECH_STARTED))
    )
    assert speech.data == {"accepted": True}
    scheduler.compute(scheduler.inbox.get_nowait().data)
    assert identity in scheduler.open_sessions
    outputs = streamed(scheduler)
    assert [
        (control_type(chunk), chunk.turn)
        for _, chunk in outputs
        if control_type(chunk) in (INTERRUPT, TURN_INTERRUPTED)
    ] == [(INTERRUPT, 1), (TURN_INTERRUPTED, 1)]
    assert {request_id for request_id, _ in outputs} == {"read"}
    compute_registered(scheduler, operation("close", "close"))


def test_the_profile_dialog_waits_for_the_audio_its_synthesizer_delivered():
    assert profile_config(
        "qwen3-asr-qwen3.8-27b-vivian-tts-tool"
    ).component_graph().delivery_reporters("dialog") == ["tts"]


def test_profile_graph_turns_formats_and_ports():
    settings = declared().component_graph()
    assert [n.name for n in settings.nodes if n.opens_turns] == ["dialog"]
    assert [n.name for n in settings.nodes if n.ends_turns] == ["llm", "tts"]
    assert settings.publish["llm"] == [TEXT_DELTA]
    hot_settings = frozenset({"instructions", "sampling"})
    assert settings.ports(200) == replace(
        CASCADE_PORTS, hot_settings=hot_settings, turn_detection_types=()
    )
    assert declared(unit_ms=100).session_ports().unit_ms == 100
    text_only = ComponentGraphConfig.model_validate(yaml.safe_load(TEXT_ONLY)).ports(
        200
    )
    assert (text_only.output, text_only.hot_settings) == (None, hot_settings)
    chat = settings.node("llm")
    assert (chat.consumes, chat.required) == (
        {MESSAGES, HISTORY_PREFIX, SESSION_CONTROL, SESSION_CONTROL_INTERNAL},
        {MESSAGES},
    )
    dialog_formats = {TRANSCRIPT_FORMAT, TEXT_DELTA, SESSION_CONTROL}
    assert settings.node("dialog").required == dialog_formats


def test_a_stage_group_s_plugin_ports_join_the_graph_and_the_session_once_published(
    monkeypatch,
):
    """A stage group's plugin port reaches the graph and the client only once its node publishes its format."""
    motion = PluginPort("motion", "smplh_flame_motion", {"fps": 30})
    motion_stage = vad_stage().model_copy(
        update={"name": "motion", "process": "motion"}
    )
    monkeypatch.setattr(
        StreamingCascadePipelineConfig,
        "stage_groups",
        (
            *StreamingCascadePipelineConfig.stage_groups,
            StageGroup(
                lambda: [motion_stage],
                None,
                SessionPorts(
                    input=(CASCADE_PORTS.audio_input,),
                    output=None,
                    unit_ms=200,
                    plugin_output=(motion,),
                ),
            ),
        ),
    )
    motion_node = {"motion": {"stages": ["motion"], "inputs": ["input:pcm16"]}}
    silent = declared(nodes=motion_node)
    assert silent.session_graph().plugin_streams == frozenset()
    assert silent.session_ports().plugin_output == ()
    moving = declared(nodes=motion_node, publish={"motion": ["smplh_flame_motion"]})
    assert moving.session_graph().plugin_streams == {("motion", "smplh_flame_motion")}
    assert moving.session_ports().plugin_output == (motion,)


def test_a_dialog_without_the_input_interrupt_edge_grants_no_client_stop():
    """A client response.cancel travels the control edges from the input, and a graph without one fails the control, so its ports must not offer it."""
    dialog = yaml.safe_load(HTTP_PROFILE.read_text())["session_nodes"]["dialog"]
    input_interrupt = {"kind": "control", "source": "input", "event": "interrupt"}
    inputs = [entry for entry in dialog["inputs"] if entry != input_interrupt]
    deaf = declared(nodes={"dialog": {**dialog, "inputs": inputs}})
    assert INTERRUPT not in deaf.component_graph().ports(200).controls


def test_segmenter_gates_on_speech_controls():
    segmenter = UtteranceSegmenter()
    first = TimedChunk(AUDIO, 0, 100, 0, QUIET, format=PCM16)
    assert segmenter.step(first) == ["open", first]
    assert segmenter.step(control_chunk(SPEECH_STARTED, t_ms=0)) == []
    assert segmenter.step(control_chunk(SPEECH_STOPPED, t_ms=50)) == ["finish"]
    held = [
        TimedChunk(AUDIO, t, 100, 0, QUIET, format=PCM16) for t in range(100, 2600, 100)
    ]
    for chunk in held:
        assert segmenter.step(chunk) == []
    assert segmenter.pending_audio[0].t_start_ms == 600
    restart = control_chunk(SPEECH_STARTED, t_ms=2350)
    selected = segmenter.step(restart)
    assert selected == [
        "open",
        TimedChunk(AUDIO, 2350, 50, 0, held[-3].payload[1600:], format=PCM16),
        *held[-2:],
    ]
    assert segmenter.step(control_chunk(COMMIT)) == ["finish"]
    assert segmenter.step(control_chunk(COMMIT)) == ["empty"]
    assert segmenter.finish() == []


@pytest.mark.parametrize(
    ("segmentation_enabled", "open_utterance"),
    [
        pytest.param(True, False, id="automatic-held-audio"),
        pytest.param(True, True, id="automatic-open-utterance"),
        pytest.param(False, False, id="manual-mode"),
    ],
)
def test_segmenter_rejects_unsupported_audio_at_ingestion(
    segmentation_enabled: bool, open_utterance: bool
) -> None:
    segmenter = UtteranceSegmenter()
    segmenter.step(
        TimedChunk(
            "control",
            0,
            0,
            0,
            {"type": SEGMENTATION_MODE, "enabled": segmentation_enabled},
            format=SESSION_CONTROL_INTERNAL,
        )
    )
    if open_utterance:
        segmenter.step(control_chunk(SPEECH_STARTED, t_ms=0))
    else:
        pass

    with pytest.raises(
        ValueError, match="utterance audio must be 16 kHz mono pcm16 bytes"
    ):
        segmenter.step(TimedChunk(AUDIO, 0, 100, 0, QUIET, format=PCM_F32))


@pytest.mark.parametrize(
    ("payload", "error_message"),
    [
        pytest.param({"invalid": "payload"}, "16 kHz mono pcm16 bytes", id="non-bytes"),
        pytest.param(b"\x00", "whole samples", id="odd-pcm16"),
    ],
)
def test_segmenter_rejects_malformed_pcm_at_ingestion(
    payload: bytes | dict[str, str], error_message: str
) -> None:
    segmenter = UtteranceSegmenter()

    with pytest.raises(ValueError, match=error_message):
        segmenter.step(TimedChunk(AUDIO, 0, 100, 0, payload, format=PCM16))


class CapturingUtteranceRecognizer(UtteranceRecognizer):
    def __init__(self, *, emit_final: bool = True) -> None:
        super().__init__()
        self.utterances: list[bytes] = []
        self.emit_final = emit_final

    async def utterance(
        self, audio: AsyncIterator[TimedChunk]
    ) -> AsyncIterator[TimedChunk]:
        pcm = bytearray()
        async for chunk in audio:
            if isinstance(chunk.payload, bytes):
                pcm.extend(chunk.payload)
            else:
                pass
        self.utterances.append(bytes(pcm))
        if self.emit_final:
            yield transcript_chunk("captured", True, "English")
        else:
            return


@pytest.mark.asyncio
async def test_cascade_recognizer_receives_sample_sliced_lookback_audio() -> None:
    recognizer = CapturingUtteranceRecognizer()
    leading_audio = np.arange(1600, dtype="<i2").tobytes()
    final = np.arange(1600, 2400, dtype="<i2").tobytes()

    async def inputs() -> AsyncIterator[TimedChunk]:
        yield TimedChunk(
            "control",
            0,
            0,
            0,
            {"type": SEGMENTATION_MODE, "enabled": True},
            format=SESSION_CONTROL_INTERNAL,
        )
        yield TimedChunk(AUDIO, 0, 100, 0, leading_audio, format=PCM16)
        yield control_chunk(SPEECH_STARTED, t_ms=50)
        yield TimedChunk(AUDIO, 100, 50, 1, final, format=PCM16)
        yield replace(control_chunk(COMMIT), format=SESSION_CONTROL_INTERNAL)

    recognizer_outputs: list[TimedChunk] = []
    await recognizer.process(inputs(), recognizer_outputs.append)
    assert recognizer.utterances == [leading_audio[800 * 2 :] + final]
    assert all(SPEECH_ID not in output.payload for output in recognizer_outputs)


async def automatic_utterance_input(
    speech_ids: tuple[int, ...] = (37,),
    image: bytes | None = None,
) -> AsyncIterator[TimedChunk]:
    yield replace(
        control_chunk(SEGMENTATION_MODE, enabled=True),
        format=SESSION_CONTROL_INTERNAL,
    )
    for index, speech_id in enumerate(speech_ids):
        yield replace(
            control_chunk(
                SPEECH_STARTED,
                t_ms=index * 20,
                **{SPEECH_ID: speech_id},
            ),
            format=SESSION_CONTROL_INTERNAL,
        )
        yield TimedChunk(AUDIO, index * 20, 20, index, bytes(640), format=PCM16)
    else:
        pass
    if image is not None:
        yield camera_frame((len(speech_ids) - 1) * 20 + 10, image)
    else:
        pass
    yield replace(
        control_chunk(SPEECH_STOPPED, t_ms=len(speech_ids) * 20),
        format=SESSION_CONTROL_INTERNAL,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("speech_ids", "image"),
    [
        pytest.param((37,), None, id="audio-only"),
        pytest.param((37,), b"\x89PNG camera frame", id="camera-frame"),
        pytest.param((37, 38), b"\x89PNG camera frame", id="shared-utterance"),
    ],
)
async def test_cascade_recognizer_carries_boundary_identity_to_automatic_final(
    speech_ids: tuple[int, ...],
    image: bytes | None,
) -> None:
    recognizer = CapturingUtteranceRecognizer()
    outputs: list[TimedChunk] = []
    await recognizer.process(
        automatic_utterance_input(speech_ids=speech_ids, image=image), outputs.append
    )
    finals = [
        output
        for output in outputs
        if output.format == TRANSCRIPT_FORMAT and output.payload["is_final"]
    ]
    assert len(finals) == 1
    assert finals[0].payload[TENTATIVE_BARGE_IN_SPEECH_IDS] == list(speech_ids)
    assert SPEECH_ID not in finals[0].payload
    assert finals[0].payload["text"] == "captured"
    assert finals[0].payload["language"] == "English"
    if image is None:
        assert "image" not in finals[0].payload
    else:
        assert finals[0].payload["image"] == image


@pytest.mark.asyncio
async def test_cascade_recognizer_without_a_final_fails_instead_of_emitting_empty():
    recognizer = CapturingUtteranceRecognizer(emit_final=False)
    outputs: list[TimedChunk] = []
    with pytest.raises(RuntimeError, match="ended before the final transcript"):
        await recognizer.process(
            automatic_utterance_input(speech_ids=(1,)), outputs.append
        )
    assert all(
        output.format != TRANSCRIPT_FORMAT or not output.payload["is_final"]
        for output in outputs
    )


def pcm_chunk(t_ms: float) -> TimedChunk:
    return TimedChunk(AUDIO, t_ms, 100, 0, QUIET, format=PCM16)


def camera_frame(t_ms: float, image: bytes) -> TimedChunk:
    return TimedChunk(IMAGE, t_ms, 0, 0, image, format=IMAGE_FRAME)


@pytest.mark.parametrize(
    ("inputs", "images"),
    [
        pytest.param(
            [
                pcm_chunk(0),
                camera_frame(0, b"before the first speech"),
                pcm_chunk(100),
                control_chunk(SPEECH_STARTED, t_ms=100),
                pcm_chunk(200),
                control_chunk(SPEECH_STOPPED),
                pcm_chunk(300),
                camera_frame(400, b"second question"),
                pcm_chunk(400),
                control_chunk(SPEECH_STARTED, t_ms=400),
                pcm_chunk(500),
                control_chunk(SPEECH_STOPPED),
            ],
            [None, b"second question"],
            id="speech-events",
        ),
        pytest.param(
            [
                camera_frame(0, b"long before the speech"),
                pcm_chunk(1000),
                control_chunk(COMMIT),
                pcm_chunk(2000),
                camera_frame(2050, b"during the speech"),
                pcm_chunk(2100),
                control_chunk(COMMIT),
            ],
            [None, b"during the speech"],
            id="commits",
        ),
        pytest.param(
            [
                pcm_chunk(0),
                control_chunk(SPEECH_STARTED, t_ms=0),
                camera_frame(100, b"first utterance"),
                pcm_chunk(200),
                control_chunk(SPEECH_STOPPED),
                pcm_chunk(300),
                control_chunk(SPEECH_STARTED, t_ms=300),
                pcm_chunk(400),
                control_chunk(SPEECH_STOPPED),
            ],
            [b"first utterance", None],
            id="frame-not-inherited-by-next-utterance",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_final_transcript_carries_the_newest_frame_captured_during_its_utterance(
    inputs: list[TimedChunk], images: list[bytes | None]
) -> None:
    """A frame from before the user began speaking is a camera the user may have turned off, also in the first utterance, which the session's first audio opens before any speech event; a frame captured before the next speech.started arrives belongs to the next utterance."""

    async def stream() -> AsyncIterator[TimedChunk]:
        for chunk in inputs:
            yield chunk

    outputs: list[TimedChunk] = []
    await CapturingUtteranceRecognizer().process(stream(), outputs.append)
    assert [output.payload.get("image") for output in outputs] == images


@pytest.mark.asyncio
async def test_realtime_transcription_streams_partials_then_final_per_utterance(
    realtime_transcription_server,
):
    base_url, appended, client_events = realtime_transcription_server
    frames = [bytes([index]) * 640 for index in range(4)]
    audio = [
        TimedChunk(AUDIO, index * 20, 20, index, frame, format=PCM16)
        for index, frame in enumerate(frames)
    ]
    spec = {
        "kind": "realtime_transcription",
        "base_url": base_url,
        "model": "nvidia/nemotron-3.5-asr-streaming-0.6b",
    }
    outputs = await drain(build(spec), [*audio, control_chunk(COMMIT)])
    assert [chunk.payload for chunk in outputs] == [
        {"text": "hello", "is_final": False},
        {"text": "hello there", "is_final": False},
        {"text": "hello there", "is_final": True},
    ]
    assert appended == list(enumerate(frames))
    assert client_events == [
        "session.update",
        *["input_audio_buffer.append"] * 4,
        "sglang.input_audio.end",
        "session.close",
    ]


@pytest.mark.asyncio
async def test_streaming_transcription_streams_partials_then_the_final_with_its_language(
    transcription_session_server,
):
    base_url, appended, client_events = transcription_session_server
    frames = [bytes([index]) * 640 for index in range(4)]
    audio = [
        TimedChunk(AUDIO, index * 20, 20, index, frame, format=PCM16)
        for index, frame in enumerate(frames)
    ]
    spec = {
        "kind": "streaming_transcription",
        "base_url": base_url,
        "model": "Qwen/Qwen3-ASR-1.7B",
        "decode_interval_ms": 600,
    }
    outputs = await drain(build(spec), [*audio, control_chunk(COMMIT)])
    assert [chunk.payload for chunk in outputs] == [
        {"text": "hello", "is_final": False},
        {"text": "hello there", "is_final": False},
        {"text": "hello there", "is_final": True, "language": "English"},
    ]
    assert appended == frames
    assert [event["type"] for event in client_events] == [
        "session.update",
        *["input_audio_buffer.append"] * 4,
        "transcription.done",
    ]
    assert client_events[0]["session"] == {
        "turn_detection": None,
        "decode_interval_ms": 600,
    }


@pytest.mark.asyncio
async def test_openai_speech_flushes_each_reply_before_turn_done(backends):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    inputs = [
        text_chunk("Hello wor", 1),
        text_chunk("ld. Second sentence here", 1),
        control_chunk(TURN_DONE, turn=1),
        text_chunk("Again", 2),
        control_chunk(TURN_DONE, turn=2),
    ]
    outputs = await drain(build({**tts, "max_sentence_words": 24}), inputs)
    outputs = [
        o for o in outputs if control_type(o) not in (REPLY_PROGRESS, REPLY_SENTENCE)
    ]
    assert spoken == ["Hello world.", "Second sentence here", "Again"]
    labels = [control_type(o) or o.format for o in outputs]
    runs = [label for i, label in enumerate(labels) if i == 0 or labels[i - 1] != label]
    assert runs == [PCM_F32, REPLY_SYNTHESIZED, TURN_DONE] * 2
    assert [o.turn for o in outputs if o.format == SESSION_CONTROL] == [1, 1, 2, 2]
    samples = [
        np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO
    ]
    assert np.concatenate(samples).tolist() == [0.0, 0.5, -0.5] * 3


class ChunkFeed:
    def __init__(self) -> None:
        self.chunks: asyncio.Queue[tuple[TimedChunk | None, asyncio.Future[None]]] = (
            asyncio.Queue()
        )

    def __aiter__(self):
        return self

    async def __anext__(self) -> TimedChunk:
        chunk, consumed = await self.chunks.get()
        consumed.set_result(None)
        if chunk is None:
            raise StopAsyncIteration
        else:
            return chunk

    async def put(self, chunk: TimedChunk | None) -> None:
        consumed = asyncio.get_running_loop().create_future()
        await self.chunks.put((chunk, consumed))
        await asyncio.wait_for(asyncio.shield(consumed), 10)


def observe_reply_admissions(
    tts: OpenAISpeechSynthesizer,
) -> asyncio.Queue[int]:
    admissions: asyncio.Queue[int] = asyncio.Queue()
    wait = tts.wait_for_reply_admission

    async def observe(turn: int) -> None:
        admissions.put_nowait(turn)
        await wait(turn)

    tts.wait_for_reply_admission = observe
    return admissions


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["tentative_sentences"], indirect=True)
async def test_openai_speech_admits_sentences_around_tentative_hold(
    backends, tentative_tts_events
):
    settings, _, spoken, _ = backends
    tts = build(settings.component_graph().node("tts").component.model_dump())
    tts.enable_reply_admission()
    admissions = observe_reply_admissions(tts)
    feed = ChunkFeed()
    outputs = []
    process = asyncio.create_task(tts.process(feed, outputs.append))
    try:
        await tts.apply_reply_admission(control_chunk(YIELD_OUTPUT, turn=1))
        await feed.put(text_chunk("First. Second. ", 1))
        assert await asyncio.wait_for(admissions.get(), 10) == 1
        assert spoken == []
        await tts.apply_reply_admission(control_chunk(RESUME_OUTPUT, turn=1))
        assert await asyncio.to_thread(tentative_tts_events.first_started.wait, 10)
        await tts.apply_reply_admission(control_chunk(YIELD_OUTPUT, turn=1))
        tentative_tts_events.first_release.set()
        assert await asyncio.wait_for(admissions.get(), 10) == 1
        assert spoken == ["First."]

        await feed.put(text_chunk(" Third. ", 1))
        await feed.put(control_chunk(TURN_DONE, turn=1))
        assert spoken == ["First."]
        await tts.apply_reply_admission(control_chunk(RESUME_OUTPUT, turn=1))
        await feed.put(None)
        await asyncio.wait_for(process, 10)

        assert spoken == ["First.", "Second.", "Third."]
        samples = [
            np.frombuffer(output.payload, dtype="<f4")
            for output in outputs
            if output.format == PCM_F32
        ]
        assert np.concatenate(samples).tolist() == [0.0, 0.5, -0.5] * 3
    finally:
        tentative_tts_events.first_release.set()
        if not process.done():
            process.cancel()
        else:
            pass
        await asyncio.gather(process, return_exceptions=True)
        await tts.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("canonical_first", [False, True])
@pytest.mark.parametrize("backends", ["tentative_sentences"], indirect=True)
async def test_openai_speech_fence_waits_for_canonical_interrupt(
    backends, tentative_tts_events, canonical_first: bool, monkeypatch
):
    settings, _, spoken, _ = backends
    tts = build(settings.component_graph().node("tts").component.model_dump())
    tts.enable_reply_admission()
    admissions = observe_reply_admissions(tts)

    changed = tts.reply_admission_changed
    event_clears: asyncio.Queue[None] = asyncio.Queue()
    clear = changed.clear

    def record_clear() -> None:
        clear()
        event_clears.put_nowait(None)

    monkeypatch.setattr(changed, "clear", record_clear)
    feed = ChunkFeed()
    outputs = []
    await tts.apply_reply_admission(control_chunk(YIELD_OUTPUT, turn=1))
    process = asyncio.create_task(tts.process(feed, outputs.append))
    try:
        await feed.put(text_chunk("Old reply. ", 1))
        assert await asyncio.wait_for(admissions.get(), 10) == 1
        await asyncio.wait_for(event_clears.get(), 10)

        interrupt = control_chunk(INTERRUPT, turn=1)
        resume = control_chunk(RESUME_OUTPUT, turn=1)
        if canonical_first:
            await tts.control(interrupt)
        else:
            await tts.apply_reply_admission(interrupt)
            await tts.apply_reply_admission(resume)
            await asyncio.wait_for(event_clears.get(), 10)
            assert tts.replies.is_running(1)
            assert spoken == []
            await tts.control(interrupt)
        await tts.apply_reply_admission(control_chunk(YIELD_OUTPUT, turn=1))
        await tts.apply_reply_admission(resume)
        assert not tts.replies.is_running(1)
        assert tts.reply_admission_blocked(1)
        assert spoken == []
        await tts.apply_reply_admission(interrupt)

        tentative_tts_events.first_release.set()
        await feed.put(control_chunk(TURN_DONE, turn=1))
        await feed.put(text_chunk("Next. ", 2))
        await feed.put(control_chunk(TURN_DONE, turn=2))
        await feed.put(None)
        await asyncio.wait_for(process, 10)

        assert spoken == ["Next."]
        pcm_outputs = [output for output in outputs if output.format == PCM_F32]
        assert all(output.turn == 2 for output in pcm_outputs)
        samples = [np.frombuffer(output.payload, dtype="<f4") for output in pcm_outputs]
        assert np.concatenate(samples).tolist() == [0.0, 0.5, -0.5]
    finally:
        tentative_tts_events.first_release.set()
        if not process.done():
            process.cancel()
        else:
            pass
        await asyncio.gather(process, return_exceptions=True)
        await tts.close()


@pytest.mark.asyncio
async def test_openai_speech_pauses_before_each_sentence_after_the_first_audio(
    backends,
):
    """A pause goes before each spoken sentence after the reply's first audio, not before that audio, not at a cut inside a sentence even across a span with no word, and not for a sentence with no word, but still when a span with no word sits between two sentences, and reply.progress counts it."""
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    outputs = await drain(
        build({**tts, "max_sentence_words": 2, "sentence_pause_ms": 0.125}),
        [
            text_chunk(
                "😀. Hello there my friend 😀. Second one. 😀 😀 Third one. "
                "Four five 😀 😀 six seven. 😀.",
                1,
            ),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    played = np.concatenate(
        [np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO]
    )
    progress = [o.payload for o in outputs if control_type(o) == REPLY_PROGRESS]
    speech = [0.0, 0.5, -0.5]
    pause = [0.0, 0.0, 0.0]
    assert spoken == [
        "Hello there",
        "my friend",
        "Second one.",
        "Third one.",
        "Four five",
        "six seven.",
    ]
    assert played.tolist() == (
        speech + speech + pause + speech + pause + speech + pause + speech + speech
    )
    assert [point["audio_ms"] for point in progress] == [
        0.0,
        0.125,
        0.25,
        0.25,
        0.5,
        0.5,
        0.75,
        1.0,
        1.0,
        1.125,
        1.125,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reply, skip_screen_blocks, expected_spoken, expected_ms",
    [
        pytest.param(
            "Dr. Smith is here. Welcome!",
            False,
            ["Dr.", "Smith is here.", "Welcome!"],
            [0.125, 0.25, 0.5],
            id="title_before_a_name",
        ),
        pytest.param(
            "Use <screen>Step 1. Step 2</screen> this option. "
            "<screen>Done.</screen> Next one.",
            True,
            ["Use", "this option.", "Next one."],
            [0.125, 0.25, 0.5],
            id="sentence_end_inside_a_screen_block",
        ),
    ],
)
async def test_openai_speech_pauses_only_where_the_heard_words_end_a_sentence(
    backends, reply, skip_screen_blocks, expected_spoken, expected_ms
):
    """No pause goes after a title such as "Dr." or after a sentence end the reply audio leaves out inside a screen block, but a screen block after a spoken sentence end keeps its pause, and reply.progress keeps the offsets of the whole text."""
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    outputs = await drain(
        build(
            {
                **tts,
                "max_sentence_words": 24,
                "sentence_pause_ms": 0.125,
                "skip_screen_blocks": skip_screen_blocks,
            }
        ),
        [text_chunk(reply, 1), control_chunk(TURN_DONE, turn=1)],
    )
    played = np.concatenate(
        [np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO]
    )
    speech = [0.0, 0.5, -0.5]
    pause = [0.0, 0.0, 0.0]
    assert spoken == expected_spoken
    assert played.tolist() == speech + speech + pause + speech
    progress = spoken_progress(outputs)
    assert [audio_ms for _, audio_ms in progress] == expected_ms
    assert progress[-1][0] == len(reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("quiet_samples", [0, 3600], ids=["empty", "quiet"])
async def test_openai_speech_pauses_once_across_a_sentence_that_plays_nothing(
    monkeypatch: pytest.MonkeyPatch, quiet_samples: int
) -> None:
    """drop_quiet_start can drop a whole sentence, which then sends no pause, so the sentences around it get one pause between them and reply.progress does not move for it."""
    sample_rate_hz = 24000
    speech = np.full(1200, 16384, dtype="<i2")
    room_tone = np.full(quiet_samples, 164, dtype="<i2")  # 0.005 of full scale

    def answer(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["input"] == "Middle.":
            audio = room_tone
        else:
            audio = speech
        return httpx.Response(
            200,
            content=audio.tobytes(),
            headers={"X-Sample-Rate": str(sample_rate_hz)},
        )

    monkeypatch.setenv("SGLANG_OMNI_CASCADE_TRACE", "1")
    tts = build(
        {
            "kind": "openai_speech",
            **HTTP_SERVICE,
            "drop_quiet_start": True,
            "sentence_pause_ms": 10,
        }
    )
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    outputs = await drain(
        tts, [text_chunk("First. Middle. Last.", 1), control_chunk(TURN_DONE, turn=1)]
    )
    played = np.concatenate(
        [np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO]
    )
    pause = [0] * 240  # 10 ms at 24 kHz
    assert (played * 32768).round().tolist() == (
        speech.tolist() + pause + speech.tolist()
    )
    progress = [o.payload for o in outputs if control_type(o) == REPLY_PROGRESS]
    assert [point["audio_ms"] for point in progress] == pytest.approx([50, 50, 110])
    traces = [o.payload for o in outputs if control_type(o) == REPLY_TRACE]
    assert [
        (trace["span_text_end"], trace["audio_ms"], trace["inserted_pause_ms"])
        for trace in traces
        if trace["stage"] == "tts.emit"
    ] == [(6, 0, 0), (20, 60, 10)]
    middle = {trace["stage"]: trace for trace in traces if trace["span_text_end"] == 14}
    assert ("tts.first_pcm" in middle) == (quiet_samples > 0)
    assert middle["tts.done"]["audio_ms"] == pytest.approx(
        quiet_samples * 1000 / sample_rate_hz
    )
    assert middle["tts.done"]["leading_quiet_ms"] is None
    assert middle["tts.done"]["trailing_quiet_ms"] is None


@pytest.mark.asyncio
async def test_openai_speech_reports_each_sentence_end_as_a_character_offset(backends):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    deltas = ["Hello wor", "ld.\n  Second  sentence", " here. 你好。再见。"]
    outputs = await drain(
        build({**tts, "max_sentence_words": 24}),
        [*(text_chunk(delta, 1) for delta in deltas), control_chunk(TURN_DONE, turn=1)],
    )
    progress = [o.payload for o in outputs if control_type(o) == REPLY_PROGRESS]
    reply = "".join(deltas)
    assert spoken == ["Hello world.", "Second sentence here.", "你好。", "再见。"]
    assert [reply[: point["text_end"]] for point in progress] == [
        "Hello world.",
        "Hello world.\n  Second  sentence here.",
        "Hello world.\n  Second  sentence here. 你好。",
        reply,
    ]
    sentence_ms = 3 * 1000 / 24000
    assert [point["audio_ms"] for point in progress] == [
        sentence_ms * count for count in (1, 2, 3, 4)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop_spec", "quiet_start_samples", "dropped_samples"),
    [
        pytest.param(
            {"drop_quiet_start": True},
            3600,
            2400,
            id="on-keeps-a-preroll-of-the-quiet-start",
        ),
        pytest.param(
            {"drop_quiet_start": True},
            600,
            0,
            id="on-keeps-a-quiet-start-shorter-than-the-preroll",
        ),
        pytest.param({}, 3600, 0, id="off-by-default-plays-quiet-audio-whole"),
    ],
)
async def test_openai_speech_drops_a_sentence_quiet_start_only_when_asked(
    drop_spec: dict[str, bool],
    quiet_start_samples: int,
    dropped_samples: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Qwen3-TTS Base clone given its reference transcript opened every sentence with about 0.4 s of room tone, so the listener heard each sentence that much later, but another voice may speak below the onset amplitude."""
    sample_rate_hz = 24000
    preroll_samples = 1200  # 50 ms at 24 kHz
    room_tone = np.full(3 * preroll_samples, 164, dtype="<i2")  # 0.005 of full scale
    speech = np.full(preroll_samples, 16384, dtype="<i2")
    samples = np.concatenate(
        [room_tone[:quiet_start_samples], speech, room_tone, speech, room_tone]
    )
    stream = samples.tobytes()

    async def odd_chunks() -> AsyncIterator[bytes]:
        for start in range(0, len(stream), 1001):
            yield stream[start : start + 1001]

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=odd_chunks(), headers={"X-Sample-Rate": str(sample_rate_hz)}
        )

    monkeypatch.setenv("SGLANG_OMNI_CASCADE_TRACE", "1")
    tts = build({"kind": "openai_speech", **HTTP_SERVICE, **drop_spec})
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    outputs = await drain(
        tts, [text_chunk("Hello there.", 1), control_chunk(TURN_DONE, turn=1)]
    )
    played = np.concatenate(
        [np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO]
    )
    kept = samples[dropped_samples:].tolist()
    assert (played * 32768).round().tolist() == kept
    progress = [o.payload for o in outputs if control_type(o) == REPLY_PROGRESS]
    assert progress[-1]["audio_ms"] == pytest.approx(len(kept) * 1000 / sample_rate_hz)
    (finished,) = (
        chunk.payload
        for chunk in outputs
        if control_type(chunk) == REPLY_TRACE and chunk.payload["stage"] == "tts.done"
    )
    assert finished["leading_quiet_ms"] == pytest.approx(
        quiet_start_samples * 1000 / sample_rate_hz
    )
    assert finished["trailing_quiet_ms"] == 150


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reply", "expected_spoken"),
    [
        pytest.param("太好了😄，祝你开心！🎉", ["太好了，祝你开心！"], id="emoji"),
        pytest.param(
            "哈哈😂😂，好！👍🏽✨", ["哈哈，好！"], id="skin_tone_and_symbols"
        ),
        pytest.param("加油\u2764\ufe0f！", ["加油！"], id="variation_selector"),
        pytest.param(
            "Great job! 🎉👨\u200d👩\u200d👧 See you.",
            ["Great job!", "See you."],
            id="joined_emoji",
        ),
        pytest.param("**重点**是多喝水。", ["重点是多喝水。"], id="emphasis"),
        pytest.param(
            "Run `pip install` and read [the docs](https://example.com).",
            ["Run pip install and read the docs."],
            id="code_and_link",
        ),
        pytest.param(
            "今天最高25℃，体感20°。", ["今天最高25℃，体感20°。"], id="unit_symbols_stay"
        ),
        pytest.param(
            "## 睡眠小贴士\n- 保持规律的作息。\n> 睡前别看手机。",
            ["睡眠小贴士", "保持规律的作息。", "睡前别看手机。"],
            id="line_markers",
        ),
        pytest.param(
            "| Feature | Python |\n|---|---|\n| Speed | Slow |",
            ["Feature, Python", "Speed, Slow"],
            id="table_rows",
        ),
        pytest.param(
            "Visit `https://python.org` or https://www.python.org/downloads to get Python.",
            ["Visit python.org or python.org to get Python."],
            id="bare_url",
        ),
        pytest.param(
            "Did you visit https://python.org? Try http://localhost:8000/v1.",
            ["Did you visit python.org?", "Try localhost."],
            id="bare_url_before_punctuation_and_with_port",
        ),
        pytest.param(
            "访问https://www.python.org/downloads下载。",
            ["访问python.org下载。"],
            id="bare_url_between_chinese",
        ),
        pytest.param(
            "两种都行 - 看需求。",
            ["两种都行 - 看需求。"],
            id="dash_inside_a_line_stays",
        ),
    ],
)
async def test_openai_speech_sends_only_the_spoken_words_to_the_speech_service(
    backends, reply, expected_spoken
):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    await drain(
        build({**tts, "max_sentence_words": 24}),
        [text_chunk(reply, 1), control_chunk(TURN_DONE, turn=1)],
    )
    assert spoken == expected_spoken


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wordless_sentence",
    [
        pytest.param("😄😄", id="only_emoji"),
        pytest.param("🎉！", id="emoji_and_punctuation"),
        pytest.param("!?", id="only_punctuation"),
    ],
)
async def test_openai_speech_skips_a_sentence_without_words_but_still_reports_its_end(
    backends, wordless_sentence
):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    outputs = await drain(
        build({**tts, "max_sentence_words": 24}),
        [
            text_chunk("好的。", 1),
            text_chunk(wordless_sentence, 1),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    sentence_ms = 3 * 1000 / 24000
    assert spoken == ["好的。"]
    assert spoken_progress(outputs) == [(3, sentence_ms), (5, sentence_ms)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deltas", "expected_spoken", "expected_progress"),
    [
        pytest.param(
            [
                "命令我放在屏幕上了。\n<screen>\nbrew install python@3.12\n",
                "python3 --version\n</screen>\n装好以后输入 python3 就能用。",
            ],
            ["命令我放在屏幕上了。", "装好以后输入 python3 就能用。"],
            [(10, 1), (19, 1), (44, 1), (62, 1), (72, 1), (92, 2)],
            id="block_on_its_own_lines",
        ),
        pytest.param(
            ["The steps are on screen: <screen>1. Open Settings. 2. Tap Wi-Fi."],
            ["The steps are on screen:"],
            [(35, 1), (50, 1), (53, 1), (64, 1)],
            id="block_left_open_by_the_reply_end",
        ),
        pytest.param(
            ["Look. <scr", "een>1. Open it.</scr", "een> Then you're set."],
            ["Look.", "Then you're set."],
            [(5, 1), (16, 1), (51, 2)],
            id="block_ending_inside_a_spoken_sentence",
        ),
        pytest.param(
            ["Look. <SCREEN>x = 1</Screen> Done.</screen> Bye."],
            ["Look.", "Done. Bye."],
            [(5, 1), (48, 2)],
            id="any_case_and_a_stray_close_tag",
        ),
    ],
)
async def test_openai_speech_never_speaks_a_screen_block_but_counts_it_in_progress(
    backends, deltas, expected_spoken, expected_progress
):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    outputs = await drain(
        build({**tts, "max_sentence_words": 24, "skip_screen_blocks": True}),
        [*(text_chunk(delta, 1) for delta in deltas), control_chunk(TURN_DONE, turn=1)],
    )
    # note (Haoling Pu): the fake speech service returns 3 samples at 24 kHz per sentence, so a sentence of a screen block reports its end without moving the audio.
    sentence_ms = 3 * 1000 / 24000
    assert spoken == expected_spoken
    assert spoken_progress(outputs) == [
        (text_end, sentences_spoken * sentence_ms)
        for text_end, sentences_spoken in expected_progress
    ]


@pytest.mark.asyncio
async def test_openai_speech_speaks_a_screen_tag_without_skip_screen_blocks(backends):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    await drain(
        build({**tts, "max_sentence_words": 24}),
        [
            text_chunk("Wrap the page in a <screen> tag. Then reload it.", 1),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    assert spoken == ["Wrap the page in a <screen> tag.", "Then reload it."]


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["english_tts"], indirect=True)
async def test_openai_speech_tags_each_sentence_with_its_language(backends):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    inputs = [
        text_chunk("Hello world. 你好世界。", 1),
        control_chunk(TURN_DONE, turn=1),
    ]
    await drain(build({**tts, "language": "English"}), inputs)
    assert spoken[-1] == "你好世界。" and " ".join(spoken[:-1]) == "Hello world."


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["english_tts"], indirect=True)
async def test_openai_speech_reads_the_digits_of_an_english_sentence_as_words(
    backends,
):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    await drain(
        build({**tts, "language": "auto", "max_sentence_words": 24}),
        [
            text_chunk("This year is 2024.", 1, "English"),
            control_chunk(TURN_DONE, turn=1),
            text_chunk("今年是2024年。", 2, "Chinese"),
            control_chunk(TURN_DONE, turn=2),
        ],
    )
    assert spoken == ["This year is twenty twenty four.", "今年是2024年。"]


@pytest.mark.parametrize(
    "text, language, spoken, origin",
    [
        ("我有3个", "English", "我有 three 个", [0, 1] + [2] * 7 + [3]),
        ("我有3个", "Chinese", "我有 三 个", [0, 1, 2, 2, 2, 3]),
        ("3.14", "Chinese", "三点一四", [3, 3, 3, 3]),
        ("21", "Japanese", "21", [1, 1]),
        ("In 2024.", "English", "In twenty twenty four.", [0, 1, 2] + [6] * 18 + [7]),
    ],
)
def test_spoken_text_reads_numbers_in_the_sentence_language(
    text, language, spoken, origin
):
    assert spoken_text(text, language) == (spoken, origin)


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        pytest.param(
            "This year is 2024.", "This year is twenty twenty four.", id="year"
        ),
        pytest.param(
            "Built in 1887, 1900, 1905, 2000 and 2005.",
            "Built in eighteen eighty seven, nineteen hundred, nineteen oh five, two thousand and two thousand five.",
            id="years_ending_in_00_to_09",
        ),
        pytest.param(
            "The iPhone 17 costs 799 dollars, or 12,999 yuan.",
            "The iPhone seventeen costs seven hundred ninety nine dollars, or twelve thousand nine hundred ninety nine yuan.",
            id="cardinals_with_a_thousands_separator",
        ),
        pytest.param(
            "Call 138 1234 5678, 13812345678 or 0199.",
            "Call one three eight one two three four five six seven eight, one three eight one two three four five six seven eight or zero one nine nine.",
            id="grouped_long_and_zero_led_digits_are_spelled",
        ),
        pytest.param(
            "Over 21,000 people, about 3.5 million.",
            "Over twenty one thousand people, about three point five million.",
            id="thousands_and_decimals",
        ),
        pytest.param(
            "Codes 007, 001, 00 and 0.",
            "Codes zero zero seven, zero zero one, zero zero and zero.",
            id="multiple_leading_zeros",
        ),
        pytest.param(
            "Version 2.0.1.",
            "Version two point zero . one.",
            id="version_separators",
        ),
        pytest.param(
            "It takes 3-5 days.",
            "It takes three to five days.",
            id="range_separator",
        ),
        pytest.param(
            "The 21st century began on January 1st, 2001, in the 3rd millennium.",
            "The twenty first century began on January first, two thousand one, in the third millennium.",
            id="ordinals",
        ),
    ],
)
def test_spoken_text_reads_english_years_prices_and_phone_numbers(text, spoken):
    spoken_words, origin = spoken_text(text, "English")
    assert spoken_words == spoken
    assert len(origin) == len(spoken) and origin[-1] == len(text) - 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "digits, words",
    [("007", "zero zero seven"), ("001", "zero zero one"), ("00", "zero zero")],
)
async def test_openai_speech_preserves_multiple_leading_zeros(
    digits: str, words: str
) -> None:
    assert await spoken_requests(
        {"language": "English"}, [text_chunk(f"The code is {digits}.", 1, "English")]
    ) == [("English", f"The code is {words}.")]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("It takes 3-5 days.", "It takes three to five days."),
        ("Wait 3 - 5 DAYS.", "Wait three to five DAYS."),
        ("Wait 3\u20135 minutes.", "Wait three to five minutes."),
        ("Walk 3.5-5 kilometers.", "Walk three point five to five kilometers."),
        ("Pay 1,000-2,000 dollars.", "Pay one thousand to two thousand dollars."),
        ("In 2024-2025 years.", "In twenty twenty four to twenty twenty five years."),
        ("Compute 3-5 = -2.", "Compute three - five = - two."),
        ("Version 2.0.1.", "Version two point zero . one."),
        (
            "Call 138-1234-5678.",
            "Call one hundred thirty eight - one thousand two hundred thirty four - five thousand six hundred seventy eight.",
        ),
        ("Model X3-5 days.", "Model X three - five days."),
        ("Code 007-009 days.", "Code zero zero seven - zero zero nine days."),
    ],
)
def test_spoken_text_recognizes_quantity_ranges(text: str, expected: str) -> None:
    spoken, origin = spoken_text(text, "English")
    assert spoken == expected
    assert len(origin) == len(spoken) and origin == sorted(origin)
    assert origin[-1] == len(text) - 1


def test_spoken_range_maps_each_endpoint_and_to_back_to_source() -> None:
    spoken, origin = spoken_text("3-5 days.", "English")
    assert spoken == "three to five days."
    assert origin == [0] * len("three") + [1] * len(" to ") + [2] * len("five") + list(
        range(3, 9)
    )


@pytest.mark.parametrize("language", ["Chinese", "Japanese"])
def test_quantity_range_words_are_only_inserted_for_english(language: str) -> None:
    spoken, origin = spoken_text("3-5 days.", language)
    assert "to" not in spoken
    assert "-" in spoken and len(origin) == len(spoken)


@pytest.mark.asyncio
async def test_openai_speech_reads_a_quantity_range_as_to() -> None:
    assert await spoken_requests(
        {"language": "English"}, [text_chunk("It takes 3-5 days.", 1, "English")]
    ) == [("English", "It takes three to five days.")]


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["unlabeled_rate"], indirect=True)
async def test_openai_speech_refuses_audio_of_an_unnamed_rate(backends):
    tts = backends[0].component_graph().node("tts").component.model_dump()
    with pytest.raises(ValueError, match="X-Sample-Rate"):
        await drain(
            build(tts), [text_chunk("Hello.", 1), control_chunk(TURN_DONE, turn=1)]
        )


@pytest.mark.asyncio
async def test_a_drama3_service_speaks_the_drama3_profile_at_24_khz():
    """A Drama 3 service failed every sentence of a cascade: it streams 44.1 kHz unless the request names another rate, which the node never did, and refuses any field its model does not take, such as the language every Qwen3-TTS profile sends."""
    drama3 = SpeechRequestValidator(
        default_model="fishaudio/drama-3",
        supported_speech_fields=Drama3PipelineConfig.supported_speech_fields,
    )

    def answer(request: httpx.Request) -> httpx.Response:
        body = drama3.parse_raw_request(json.loads(request.content))
        rate = body.sample_rate or 44100
        return httpx.Response(
            200,
            content=np.full(rate // 10, 16384, dtype="<i2").tobytes(),
            headers={"X-Sample-Rate": str(rate)},
        )

    profile = profile_config("qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool")
    tts = build(profile.component_graph().node("tts").component.model_dump())
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    outputs = await drain(
        tts, [text_chunk("Hello.", 1, "English"), control_chunk(TURN_DONE, turn=1)]
    )
    played = [
        np.frombuffer(o.payload, dtype="<f4") for o in outputs if o.modality == AUDIO
    ]
    assert sum(len(samples) for samples in played) == 2400  # 100 ms at 24 kHz


@pytest.mark.asyncio
async def test_realtime_probe_requests_models_over_http(backends):
    """The loopback server answers no realtime endpoint, so a passing probe asked for /v1/models over HTTP."""
    base_url = backends[0].component_graph().node("asr").component.base_url
    ws_url = base_url.replace("http", "ws").removesuffix("/v1")
    await probe_realtime_service(
        COMPONENTS.parse(
            {"kind": "realtime_transcription", "base_url": ws_url, "model": "test-asr"}
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["length_chat"], indirect=True)
async def test_the_chat_probe_streams_one_token_sampled_with_the_node_settings(
    backends, backend_requests
):
    llm = backends[0].component_graph().node("llm").component.model_dump()
    config = COMPONENTS.parse({**llm, "temperature": 0.7, "extra_body": {"top_p": 0.9}})
    await COMPONENTS.kind("openai_chat").probe(config)
    [request] = backend_requests
    assert [message["role"] for message in request.pop("messages")] == ["user"]
    assert request == {
        "model": CHAT_MODEL,
        "stream": True,
        "max_tokens": 1,
        "temperature": 0.7,
        "top_p": 0.9,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("minimum_tokens", [0, 1, 16])
@pytest.mark.parametrize("backends", ["length_chat"], indirect=True)
async def test_the_chat_probe_preserves_the_real_request_minimum_tokens(
    backends, backend_requests, minimum_tokens: int
) -> None:
    llm = backends[0].component_graph().node("llm").component.model_dump()
    config = COMPONENTS.parse(
        {
            **llm,
            "max_tokens": 32,
            "extra_body": {"min_tokens": minimum_tokens, "top_p": 0.9},
        }
    )
    await COMPONENTS.kind("openai_chat").probe(config)
    [request] = backend_requests
    assert request["max_tokens"] == 1 and request["min_tokens"] == 0
    assert request["top_p"] == 0.9
    assert config.max_tokens == 32
    assert config.extra_body == {"min_tokens": minimum_tokens, "top_p": 0.9}


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["failed_probe"], indirect=True)
async def test_the_chat_probe_fails_the_start_when_the_service_cannot_complete(
    backends,
):
    llm = backends[0].component_graph().node("llm").component
    with pytest.raises(RuntimeError, match="LLM stopped"):
        await COMPONENTS.kind("openai_chat").probe(llm)


def loopback_aligner(backends) -> AlignmentConfig:
    """A forced alignment config whose worker is the loopback server."""
    base_url = backends[0].component_graph().node("asr").component.base_url
    return COMPONENTS.parse(
        {
            "kind": "alignment",
            "method": "forced",
            "alignment_url": base_url.removesuffix("/v1"),
        }
    )


@pytest.mark.asyncio
async def test_the_forced_alignment_probe_aligns_one_clip(backends, backend_requests):
    await COMPONENTS.kind("alignment").probe(loopback_aligner(backends))
    [request] = backend_requests
    assert len(base64.b64decode(request.pop("audio"))) == 2 * 24000
    assert request.pop("text")
    assert request == {"sample_rate_hz": 24000, "audio_format": "pcm16"}


@pytest.mark.asyncio
@pytest.mark.parametrize("backends", ["failed_align"], indirect=True)
async def test_the_forced_alignment_probe_fails_the_start_when_the_worker_cannot_align(
    backends,
):
    with pytest.raises(RuntimeError, match="answered 500"):
        await COMPONENTS.kind("alignment").probe(loopback_aligner(backends))


@pytest.mark.asyncio
async def test_running_transcript_cuts_utterances_at_speech_end_plus_tail():
    node = RunningTranscript(RunningTranscriptConfig(tail_ms=400))

    def text(t_ms: float, delta: str, full_text: str) -> TimedChunk:
        payload = {"text": delta, "full_text": full_text, "is_first_output": False}
        return TimedChunk("text", t_ms, 200, 0, payload, format="text")

    def unit(t_ms: float) -> TimedChunk:
        return TimedChunk(AUDIO, t_ms, 200, 0, b"", format=PCM16)

    async def inputs():
        yield text(0, "hello", "hello")
        yield control_chunk(SPEECH_STOPPED, t_ms=200)
        yield unit(200)
        yield text(400, " there", "hello there")
        yield unit(400)
        yield text(1000, "?", "hello there?")
        yield text(1200, " again", "hello there? again")
        for t_ms in (1200, 1400, 1600):
            yield unit(t_ms)
        yield control_chunk(SPEECH_STOPPED, t_ms=1300)

    outputs = [chunk async for chunk in node.run(inputs())]
    assert [(c.payload["text"], c.payload["is_final"]) for c in outputs] == [
        ("hello", False),
        ("hello there", False),
        ("hello there", True),
        ("again", False),
        ("again", True),
    ]
    assert all(c.format == TRANSCRIPT_FORMAT for c in outputs)
    replacement = RunningTranscript(RunningTranscriptConfig(tail_ms=0))
    replacement.adopt(node)
    assert replacement.running() == ""


@pytest.mark.asyncio
async def test_running_transcript_cuts_an_utterance_at_commit_plus_tail():
    node = RunningTranscript(RunningTranscriptConfig(tail_ms=400))

    async def inputs():
        payload = {"text": "hello", "full_text": "hello", "is_first_output": False}
        yield TimedChunk("text", 0, 200, 0, payload, format="text")
        yield TimedChunk(AUDIO, 0, 200, 0, b"", format=PCM16)
        yield control_chunk(COMMIT)
        for t_ms in (200, 400):
            yield TimedChunk(AUDIO, t_ms, 200, 0, b"", format=PCM16)

    outputs = [chunk async for chunk in node.run(inputs())]
    assert [(c.payload["text"], c.payload["is_final"]) for c in outputs] == [
        ("hello", False),
        ("hello", True),
    ]


def test_the_one_gpu_inkling_profile_is_the_two_gpu_profile_with_every_model_on_gpu_0():
    one_gpu = yaml.safe_load(
        (
            PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu/launch.yaml"
        ).read_text()
    )
    two_gpu = yaml.safe_load(
        (PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml").read_text()
    )
    assert one_gpu.pop("model_path") == str(
        PROFILES / "qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu"
    )
    two_gpu.pop("model_path")
    one_gpu_services = {
        service.pop("name"): service for service in one_gpu.pop("services")
    }
    two_gpu_services = {
        service.pop("name"): service for service in two_gpu.pop("services")
    }
    # note (jeffro): The speech models start before the chat model, so their fractions of the free memory buy the budgets they have on the two-GPU profile's second GPU, as in the one-GPU MuseTalk profile.
    assert list(one_gpu_services) == ["asr", "tts", "chat"]
    for name, one_gpu_service in one_gpu_services.items():
        assert one_gpu_service.pop("env") == {"CUDA_VISIBLE_DEVICES": "0"}
        two_gpu_services[name].pop("env")
    one_gpu_chat = one_gpu_services["chat"]["command"]
    two_gpu_chat = two_gpu_services["chat"]["command"]
    # note (jeffro): The one-GPU memory fit was measured with chat at 0.70.
    assert one_gpu_chat.pop(one_gpu_chat.index("--mem-fraction-static") + 1) == "0.70"
    two_gpu_chat.pop(two_gpu_chat.index("--mem-fraction-static") + 1)
    assert one_gpu_services == two_gpu_services
    assert one_gpu.pop("service_startup_policy", "sequential") == "sequential"
    assert two_gpu.pop("service_startup_policy") == "gpu_aware"
    assert one_gpu == two_gpu
    nodes = one_gpu["session_nodes"]
    (speech_tool,) = nodes["llm"]["tools"]
    assert speech_tool["name"] == nodes["dialog"]["speech_tool"]
    assert speech_tool["parameters"]["required"] == ["text"]
    assert speech_tool["parameters"]["properties"]["screen"]["type"] == "string"


def test_the_xpu_profile_is_base_clone_with_each_service_on_its_own_xpu() -> None:
    xpu = yaml.safe_load(
        (PROFILES / "qwen3-asr-qwen3-tts-base-clone-xpu/launch.yaml").read_text()
    )
    base = yaml.safe_load(
        (PROFILES / "qwen3-asr-qwen3-tts-base-clone/launch.yaml").read_text()
    )
    assert xpu.pop("model_path") == str(PROFILES / "qwen3-asr-qwen3-tts-base-clone-xpu")
    base.pop("model_path")
    xpu_services = xpu.pop("services")
    base_services = base.pop("services")
    for card, (xpu_service, base_service) in enumerate(
        zip(xpu_services, base_services, strict=True)
    ):
        assert xpu_service.pop("env") == {"ZE_AFFINITY_MASK": str(card)}
        xpu_command = xpu_service["command"]
        assert xpu_command.pop(xpu_command.index("--mem-fraction-static") + 1) == "0.60"
        base_command = base_service["command"]
        base_command.pop(base_command.index("--mem-fraction-static") + 1)
    assert xpu_services == base_services
    assert xpu == base


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_profiles_expand_components_into_independent_session_nodes(profile):
    config = profile_config(profile)
    graph = config.session_graph()
    assert set(graph.nodes) == set(config.session_nodes)
    assert graph.publish == {
        name: tuple(formats) for name, formats in config.session_publish.items()
    }
    assert graph.reply_owner == "dialog"
    # note (Haoling Pu): the client shows a screen only when the server says its audio skips the blocks, since any other profile speaks a screen tag.
    camera = (
        (ImagePort(IMAGE_FRAME),)
        if profile.startswith("qwen3-asr-inkling-2-mini")
        else ()
    )
    assert config.session_ports() == replace(
        CASCADE_PORTS,
        input=(*CASCADE_PORTS.input, *camera),
        skips_screen_blocks=profile == "qwen3-asr-qwen3.8-27b-vivian-screen",
    )
    assert {
        name
        for name in graph.reading_nodes(GRAPH_INPUT, IMAGE_FRAME)
        if config.session_nodes[name].kind is not None
    } == ({"asr"} if camera else set())
    assert (
        StreamingCascadePipelineConfig.model_validate(
            config.model_dump()
        ).session_graph()
        == graph
    )
    for name, node in config.session_nodes.items():
        if node.kind is not None:
            assert graph.nodes[name].stages == (name,)
            assert config.stage_named(name).process == "cascade"
            assert config.stage_factory_kwargs(name)["name"] == name
        else:
            assert graph.nodes[name].stages == tuple(node.stages)
    assert graph.nodes["dialog"].bound("llm").feedback
    assert graph.nodes["dialog"].bound("tts").feedback


@pytest.mark.parametrize(
    ("profile", "speech_boundary_source", "admission_target"),
    [
        pytest.param("qwen3-asr-qwen3-tts-vivian", "vad", "tts", id="standard-cascade"),
        pytest.param(
            "qwen3-asr-inkling-2-mini-vivian-tts-tool",
            "vad",
            "tts",
            id="tool-call-cascade",
        ),
        pytest.param(
            "qwen3-asr-qwen3-tts-base-clone",
            "turn_detection",
            "tts",
            id="fused-turn-detection",
        ),
        pytest.param(
            "qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk",
            None,
            None,
            id="musetalk-unsupported",
        ),
        pytest.param(
            "qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead",
            None,
            None,
            id="flashhead-unsupported",
        ),
    ],
)
def test_tentative_recovery_sources_are_derived_only_for_supported_profiles(
    profile, speech_boundary_source, admission_target
):
    graph = profile_config(profile).session_graph()

    if admission_target is None:
        assert graph.tentative_barge_in_sources is None
    else:
        assert graph.tentative_barge_in_sources == TentativeBargeInSources(
            speech_boundary_source=speech_boundary_source,
            transcript_source="asr",
            reply_admission_target=admission_target,
        )


def recovery_profile_data(
    profile: str = "qwen3-asr-qwen3-tts-vivian",
) -> dict:
    return yaml.safe_load((PROFILES / profile / "launch.yaml").read_text())


def load_recovery_profile(tmp_path: Path, data: dict) -> StreamingCascadePipelineConfig:
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(data))
    return ConfigManager.from_file(str(path)).config


def test_tentative_recovery_skips_admission_with_two_speech_targets(
    tmp_path: Path,
) -> None:
    profile = recovery_profile_data()
    profile["session_nodes"]["tts2"] = profile["session_nodes"]["tts"]
    profile["session_publish"]["tts2"] = [PCM_F32]
    graph = load_recovery_profile(tmp_path, profile).session_graph()
    assert graph.tentative_barge_in_sources is not None
    assert graph.tentative_barge_in_sources.reply_admission_target is None


@pytest.mark.parametrize(
    ("consumer", "source"),
    [
        ("asr", "vad:session"),
        ("dialog", "vad:session"),
        ("dialog", "asr"),
    ],
)
def test_tentative_recovery_requires_reliable_data_routes(
    tmp_path: Path, consumer: str, source: str
) -> None:
    data = recovery_profile_data()
    inputs = data["session_nodes"][consumer]["inputs"]
    inputs[inputs.index(source)] = {"source": source, "overflow": "drop_oldest"}
    config = load_recovery_profile(tmp_path, data)
    assert config.session_graph().tentative_barge_in_sources is None


@pytest.mark.parametrize(
    ("profile", "source", "event"),
    [
        ("qwen3-asr-qwen3-tts-vivian", "vad", SPEECH_STARTED),
        ("qwen3-asr-qwen3-tts-vivian", "vad", SPEECH_STOPPED),
        ("qwen3-asr-qwen3-tts-vivian", "asr", TRANSCRIPT_FORMAT),
        (
            "qwen3-asr-qwen3-tts-base-clone",
            "turn_detection",
            SEGMENTATION_MODE,
        ),
    ],
)
def test_tentative_recovery_requires_undiverted_events(
    tmp_path: Path, profile: str, source: str, event: str
) -> None:
    data = recovery_profile_data(profile)
    data["session_nodes"]["llm"]["inputs"].append(
        {"kind": "control", "source": source, "event": event}
    )
    config = load_recovery_profile(tmp_path, data)
    assert config.session_graph().tentative_barge_in_sources is None


@pytest.mark.parametrize("consumer", ["asr", "dialog"])
def test_tentative_recovery_requires_supported_boundary_format(
    tmp_path: Path, consumer: str
) -> None:
    data = recovery_profile_data()
    inputs = data["session_nodes"][consumer]["inputs"]
    inputs[inputs.index("vad:session")] = "vad:session_internal"
    config = load_recovery_profile(tmp_path, data)
    assert config.session_graph().tentative_barge_in_sources is None


@pytest.mark.parametrize(
    ("connect_to_dialog", "expected"),
    [
        pytest.param(True, False, id="additional-transcript"),
        pytest.param(False, True, id="unrelated-recognizer"),
    ],
)
def test_tentative_recovery_requires_one_conversation_transcript_producer(
    tmp_path: Path, connect_to_dialog: bool, expected: bool
) -> None:
    data = recovery_profile_data()
    nodes = data["session_nodes"]
    nodes["asr2"] = {
        "kind": "streaming_transcription",
        "inputs": list(nodes["asr"]["inputs"]),
        "base_url": "wss://127.0.0.1:8002",
        "model": "test-model",
    }
    if connect_to_dialog:
        nodes["dialog"]["inputs"].append("asr2:transcript")
    else:
        pass
    config = load_recovery_profile(tmp_path, data)
    assert (config.session_graph().tentative_barge_in_sources is not None) is expected


def recovery_component_settings() -> ComponentGraphConfig:
    settings = profile_config("qwen3-asr-qwen3-tts-vivian").component_graph()
    data = settings.model_dump(mode="json")
    nodes = data["nodes"]
    asr = next(node for node in nodes if node["name"] == "asr")
    unrelated = {
        "name": "asr2",
        "inputs": asr["inputs"],
        "kind": "streaming_transcription",
        "base_url": "wss://127.0.0.1:8002",
        "model": asr["model"],
    }
    nodes.append(unrelated)
    return ComponentGraphConfig.model_validate(data)


@pytest.mark.asyncio
async def test_tentative_recovery_allows_valid_unrelated_component_replacement() -> (
    None
):
    settings = recovery_component_settings()
    session = ComponentSession(
        "asr2",
        settings,
        tentative_barge_in_context=TentativeBargeInContext(
            reply_owner="dialog",
            transcript_source="asr",
            reply_admission_target="tts",
        ),
    )
    outputs: list[TimedChunk] = []
    session.emit = outputs.append
    session.start()

    await session.configure(
        control_chunk(
            CONFIGURE,
            nodes={"asr2": {"kind": "openai_transcription", **HTTP_SERVICE}},
        )
    )

    assert session.pending_settings is None
    assert session.settings.node("asr2").component.kind == "openai_transcription"
    assert control_type(outputs[-1]) == CONFIGURED
    await session.close()


@pytest.mark.asyncio
async def test_tentative_recovery_rejects_incompatible_effective_contracts() -> None:
    settings = recovery_component_settings()
    context = TentativeBargeInContext(
        reply_owner="dialog",
        transcript_source="asr",
        reply_admission_target="tts",
    )
    session = ComponentSession("asr", settings, tentative_barge_in_context=context)
    session.emit = lambda chunk: None
    with pytest.raises(ValueError, match="admitted tentative barge-in contract"):
        await session.configure(
            control_chunk(
                CONFIGURE,
                nodes={
                    "asr": {
                        "kind": "streaming_transcription",
                        "base_url": "wss://127.0.0.1:8002",
                        "model": "test-model",
                    }
                },
            )
        )

    await session.close()


def test_component_hooks_open_parses_tentative_barge_in_context() -> None:
    settings = recovery_component_settings()
    hooks = ComponentHooks("asr2", settings, timeout_s=5)
    identity = SessionIdentity(id="barge-in-open", open_index=0)
    admission_identity = SessionIdentity(id="barge-in-admission", open_index=0)
    context = TentativeBargeInContext(reply_owner="dialog", transcript_source="asr")
    context_with_admission = TentativeBargeInContext(
        reply_owner="dialog",
        transcript_source="asr",
        reply_admission_target="tts",
    )
    try:
        hooks.open(
            identity,
            OmniRequest(None, metadata={TENTATIVE_BARGE_IN_METADATA_KEY: context}),
        )
        assert hooks.sessions[identity].tentative_barge_in_context == context
        hooks.close(identity)

        hooks.open(
            admission_identity,
            OmniRequest(
                None,
                metadata={TENTATIVE_BARGE_IN_METADATA_KEY: context_with_admission},
            ),
        )
        assert (
            hooks.sessions[admission_identity].tentative_barge_in_context
            == context_with_admission
        )
        hooks.close(admission_identity)

        with pytest.raises(ValueError, match=TENTATIVE_BARGE_IN_METADATA_KEY):
            hooks.open(
                SessionIdentity(id="barge-in-invalid-type", open_index=0),
                OmniRequest(
                    None, metadata={TENTATIVE_BARGE_IN_METADATA_KEY: "invalid"}
                ),
            )

        with pytest.raises(ValueError, match="transcript_source"):
            hooks.open(
                SessionIdentity(id="barge-in-missing-fields", open_index=0),
                OmniRequest(
                    None,
                    metadata={
                        TENTATIVE_BARGE_IN_METADATA_KEY: {"reply_owner": "dialog"}
                    },
                ),
            )

        with pytest.raises(ValueError, match="reply_owner"):
            hooks.open(
                SessionIdentity(id="barge-in-invalid-owner-type", open_index=0),
                OmniRequest(
                    None,
                    metadata={
                        TENTATIVE_BARGE_IN_METADATA_KEY: {
                            "reply_owner": 1,
                            "transcript_source": "asr",
                        }
                    },
                ),
            )

        with pytest.raises(ValueError, match="reply_admission_target"):
            hooks.open(
                SessionIdentity(id="barge-in-none-admission", open_index=0),
                OmniRequest(
                    None,
                    metadata={
                        TENTATIVE_BARGE_IN_METADATA_KEY: {
                            "reply_owner": "dialog",
                            "transcript_source": "asr",
                            "reply_admission_target": None,
                        }
                    },
                ),
            )

        with pytest.raises(ValueError, match="reply_admission_target"):
            hooks.open(
                SessionIdentity(id="barge-in-invalid-admission", open_index=0),
                OmniRequest(
                    None,
                    metadata={
                        TENTATIVE_BARGE_IN_METADATA_KEY: {
                            "reply_owner": "dialog",
                            "transcript_source": "asr",
                            "reply_admission_target": 123,
                        }
                    },
                ),
            )

        extra_identity = SessionIdentity(id="barge-in-extra-field", open_index=0)
        hooks.open(
            extra_identity,
            OmniRequest(
                None,
                metadata={
                    TENTATIVE_BARGE_IN_METADATA_KEY: {
                        "reply_owner": "dialog",
                        "transcript_source": "asr",
                        "extra_field": "ignored",
                    }
                },
            ),
        )
        assert hooks.sessions[extra_identity].tentative_barge_in_context == context
        hooks.close(extra_identity)
    finally:
        hooks.close(identity)
        hooks.close(admission_identity)
        hooks.loop.call_soon_threadsafe(hooks.loop.stop)
        hooks.thread.join(timeout=5)


@pytest.mark.asyncio
async def test_same_kind_configuration_adopts_pending_recovery_input() -> None:
    settings = profile_config("qwen3-asr-qwen3-tts-vivian").component_graph()
    session = ComponentSession(
        "dialog",
        settings,
        tentative_barge_in_context=TentativeBargeInContext(
            reply_owner="dialog", transcript_source="asr"
        ),
    )
    outputs: list[TimedChunk] = []
    session.emit = outputs.append
    session.start()

    image = b"\x89PNG pending frame"
    image_url = "data:image/png;base64," + base64.b64encode(image).decode("ascii")
    empty_state_bytes = session.component.state_bytes()
    first = transcript_chunk("What is the weather", True, "English")
    first = replace(
        first,
        payload={
            **first.payload,
            TENTATIVE_BARGE_IN_SPEECH_IDS: [1],
            "image": image,
            TENTATIVE_BARGE_IN_GROUP_ID: 1,
            TENTATIVE_BARGE_IN_GROUP_COMPLETE: False,
        },
    )
    await session.append(first)
    pending_state_bytes = empty_state_bytes + 4 * (
        len("What is the weather") + len(image_url)
    )
    assert session.component.state_bytes() == pending_state_bytes

    await session.append(
        control_chunk(CONFIGURE, nodes={"dialog": {"language": "Chinese"}})
    )
    assert session.component.tentative_barge_in
    assert session.component.config.language == "Chinese"
    assert session.component.state_bytes() == pending_state_bytes

    second = transcript_chunk("in Paris?", True, None)
    second = replace(
        second,
        payload={
            **second.payload,
            TENTATIVE_BARGE_IN_SPEECH_IDS: [2],
            TENTATIVE_BARGE_IN_GROUP_ID: 1,
            TENTATIVE_BARGE_IN_GROUP_COMPLETE: True,
        },
    )
    await session.append(second)

    prompt = next(output for output in outputs if output.format == MESSAGES)
    user = prompt.payload["messages"][-1]
    assert prompt.payload["language"] == "English"
    assert user["content"] == "What is the weather in Paris?"
    assert user["image_url"] == image_url
    assert session.component.state_bytes() == empty_state_bytes + 4 * (
        len("What is the weather in Paris?") + len(image_url)
    )

    await session.append(text_chunk("It is sunny.", 1))
    await session.append(control_chunk(TURN_DONE, turn=1))
    third = transcript_chunk("What about tomorrow?", True, "English")
    third = replace(
        third,
        payload={
            **third.payload,
            TENTATIVE_BARGE_IN_SPEECH_IDS: [3],
            TENTATIVE_BARGE_IN_GROUP_ID: 2,
            TENTATIVE_BARGE_IN_GROUP_COMPLETE: True,
        },
    )
    await session.append(third)
    prompts = [output for output in outputs if output.format == MESSAGES]
    assert len(prompts) == 2
    assert prompts[-1].payload["messages"][-1]["content"] == "What about tomorrow?"
    assert all(
        "image_url" not in message for message in prompts[-1].payload["messages"]
    )
    await session.close()


ALIGNED_PROFILE = PROFILES / "qwen3-asr-qwen3-tts-vivian" / "launch.yaml"
CHUNK_MS = 500
SPOKEN = "One two three four. Five six."


def speech(turn: int = 1) -> TimedChunk:
    return audio_chunk(np.zeros(24000 * CHUNK_MS // 1000), 24000, turn)


def spoken_progress(outputs: list[TimedChunk]) -> list[tuple[int, float]]:
    return [
        (o.payload["text_end"], o.payload["audio_ms"])
        for o in outputs
        if control_type(o) == REPLY_PROGRESS
    ]


def aligner(method: str, **options) -> object:
    return build({"kind": "alignment", "method": method, **options})


def aligned_profile(**dialog_controls) -> StreamingCascadePipelineConfig:
    data = yaml.safe_load(ALIGNED_PROFILE.read_text())
    for source in dialog_controls.get("progress_from", ()):
        data["session_nodes"]["dialog"]["inputs"].append(
            {"kind": "control", "source": source, "event": REPLY_PROGRESS}
        )
    return StreamingCascadePipelineConfig(
        model_path="m",
        session_nodes=data["session_nodes"],
        session_publish=data["session_publish"],
    )


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_every_profile_takes_reply_progress_from_a_forced_aligner(profile):
    settings = profile_config(profile).component_graph()
    assert settings.node("aligner").component.method == "forced"
    assert [
        edge.source
        for edge in settings.node("dialog").controls
        if edge.event == REPLY_PROGRESS
    ] == ["aligner"]


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_every_profile_publishes_the_aligners_reply_progress(profile):
    # note (luojiaxuan): the client's sglang.response.progress, which moves the caption with playback, comes only from a published node.
    assert SESSION_CONTROL in profile_config(profile).session_publish["aligner"]


@pytest.mark.parametrize(
    "profile", sorted(path.parent.name for path in PROFILES.glob("*/launch.yaml"))
)
def test_only_the_screen_profile_skips_screen_blocks_in_its_speech_and_aligner(
    profile,
):
    # note (Haoling Pu): an aligner that skips the blocks its synthesizer speaks, or the other way round, aligns words the audio does not hold.
    settings = profile_config(profile).component_graph()
    skips = profile == "qwen3-asr-qwen3.8-27b-vivian-screen"
    assert settings.node("tts").component.skip_screen_blocks == skips
    assert settings.node("aligner").component.skip_screen_blocks == skips


def test_a_session_skips_screen_blocks_only_when_every_published_speaker_does():
    data = profile_config("qwen3-asr-qwen3.8-27b-vivian-screen").model_dump()
    assert (
        StreamingCascadePipelineConfig.model_validate(data)
        .session_ports()
        .skips_screen_blocks
    )
    data["session_nodes"]["tts_aloud"] = {
        **data["session_nodes"]["tts"],
        "skip_screen_blocks": False,
    }
    assert (
        StreamingCascadePipelineConfig.model_validate(data)
        .session_ports()
        .skips_screen_blocks
    )
    data["session_publish"]["tts_aloud"] = ["pcm_f32le"]
    assert (
        not StreamingCascadePipelineConfig.model_validate(data)
        .session_ports()
        .skips_screen_blocks
    )


def test_the_reference_profile_routes_reply_progress_through_the_aligner():
    settings = aligned_profile().component_graph()
    aligner_node = settings.node("aligner")
    assert aligner_node.component.method == "forced"
    assert aligner_node.component.alignment_url == "http://127.0.0.1:8010"
    assert aligner_node.produces == {SESSION_CONTROL}
    assert [
        edge.source
        for edge in settings.node("dialog").controls
        if edge.event == REPLY_PROGRESS
    ] == ["aligner"]
    with pytest.raises(ValueError, match="one source reports it"):
        aligned_profile(progress_from=["tts"])
    with pytest.raises(ValueError, match=r"reads \['aligner:reply.progress'\] as data"):
        declared(
            nodes={
                "realigner": {
                    "kind": "alignment",
                    "inputs": ["llm:text_delta", "tts:pcm_f32le", "aligner:session"],
                }
            }
        )
    with pytest.raises(ValueError, match="needs alignment_url"):
        COMPONENTS.parse({"kind": "alignment", "method": "forced"})
    with pytest.raises(ValueError, match="belongs to the forced method"):
        COMPONENTS.parse({"kind": "alignment", "alignment_url": "http://127.0.0.1:1"})
    with pytest.raises(ValueError, match="the asr method needs heard_asr_url"):
        COMPONENTS.parse({"kind": "alignment", "method": "asr"})
    with pytest.raises(ValueError, match="go together"):
        COMPONENTS.parse(
            {"kind": "alignment", "method": "asr", "heard_asr_url": HEARD_ASR_URL}
        )
    with pytest.raises(ValueError, match="belongs to the asr and forced methods"):
        COMPONENTS.parse(
            {
                "kind": "alignment",
                "heard_asr_url": HEARD_ASR_URL,
                "heard_asr_model": "asr",
            }
        )


@pytest.mark.asyncio
async def test_the_sentence_method_passes_the_synthesizer_sentence_ends_through():
    outputs = await drain(
        aligner("sentence"),
        [
            text_chunk(SPOKEN, 1),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=19, audio_ms=2000),
            speech(),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=29, audio_ms=2500),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    assert spoken_progress(outputs) == [(19, 2000), (29, 2500)]
    assert all(o.turn == 1 for o in outputs)


def worker_reply(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    assert (body["sample_rate_hz"], body["audio_format"]) == (24000, "pcm16")
    samples = len(base64.b64decode(body["audio"])) // 2
    words = [word.end() for word in re.finditer(r"\S+", body["text"])]
    # Note (Junnan Li): The fake worker ends each word at an equal share of the sentence's audio.
    return httpx.Response(
        200,
        json={
            "boundaries": [
                {
                    "text_end_chars": end,
                    "audio_end_samples": samples * (index + 1) // len(words),
                }
                for index, end in enumerate(words)
            ]
        },
    )


async def forced_aligner(handler, **options) -> object:
    node = aligner("forced", alignment_url="http://aligner:9000", **options)
    await node.client.aclose()
    node.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return node


@pytest.mark.asyncio
async def test_the_forced_method_reports_the_worker_word_ends_and_nothing_of_an_interrupted_sentence():
    texts = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == "http://aligner:9000/align"
        texts.append(json.loads(request.content)["text"])
        return worker_reply(request)

    outputs = await drain(
        await forced_aligner(handler),
        [
            text_chunk(SPOKEN, 1),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=19, audio_ms=2000),
            speech(),
            speech(),
            control_chunk(TURN_INTERRUPTED, turn=1),
        ],
    )
    assert texts == ["One two three four."]
    progress = spoken_progress(outputs)
    assert progress[0] == (19, 2000)
    # Note (Junnan Li): "Five six." never ends, so the worker never sees it.
    assert sorted(progress[1:]) == [(3, 500), (7, 1000), (13, 1500), (19, 2000)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.Response(
            200, json={"boundaries": [{"text_end_chars": 99, "audio_end_samples": 0}]}
        ),
    ],
)
async def test_the_forced_method_keeps_the_sentence_end_when_the_worker_fails(failure):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        else:
            return failure

    outputs = await drain(
        await forced_aligner(handler),
        [
            text_chunk(SPOKEN, 1),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=19, audio_ms=2000),
        ],
    )
    assert spoken_progress(outputs) == [(19, 2000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["Chinese", None])
async def test_the_forced_method_sends_the_language_of_the_reply_deltas(language):
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return worker_reply(request)

    await drain(
        await forced_aligner(handler),
        [
            text_chunk("One two three four.", 1),
            text_chunk(" Five six.", 1, language),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=19, audio_ms=2000),
            *(speech() for _ in range(2)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=29, audio_ms=3000),
        ],
    )
    assert [body["text"] for body in bodies] == ["One two three four.", "Five six."]
    if language is None:
        assert all("language" not in body for body in bodies)
    else:
        assert [body["language"] for body in bodies] == [language, language]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_language, reply, languages",
    [
        ("Chinese", "今年是2024年。 The year is 2024.", ["Chinese", "English"]),
        (None, "今年是2024年。 The year is 2024.", ["Chinese", "English"]),
        (
            "English",
            "请看 https://example.com/a/very/long/path/name 这个网页的说明。",
            ["Chinese"],
        ),
    ],
)
async def test_the_forced_method_aligns_each_sentence_in_the_language_the_synthesizer_spoke_it_in(
    session_language, reply, languages
):
    """The worker aligned a sentence in another language than the speech service spoke it in: "The year is 2024." of a Chinese session in Chinese, reading 2024 as 二千零二十四, every sentence before the session language was known in none, and a Chinese sentence of an English session in English for the URL the speech service never read."""
    deltas = [text_chunk(reply, 1, session_language)]
    speech_requests, speech = await synthesized({"language": "auto"}, deltas)
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return worker_reply(request)

    await drain(await forced_aligner(handler), [*deltas, *speech])
    assert [body["language"] for body in speech_requests] == languages
    assert [body.get("language") for body in bodies] == languages


@pytest.mark.asyncio
async def test_the_forced_method_aligns_a_sentence_without_its_screen_block():
    texts = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts.append(json.loads(request.content)["text"])
        return worker_reply(request)

    reply = "<screen>Open it.</screen> One two three four."
    outputs = await drain(
        await forced_aligner(handler, skip_screen_blocks=True),
        [
            text_chunk(reply, 1),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=len(reply), audio_ms=2000),
        ],
    )
    assert texts == ["One two three four."]
    offset = reply.index("One")
    assert sorted(spoken_progress(outputs)) == [
        (offset + 3, 500),
        (offset + 7, 1000),
        (offset + 13, 1500),
        (len(reply), 2000),
        (len(reply), 2000),
    ]


@pytest.mark.asyncio
async def test_the_forced_method_aligns_a_screen_block_without_skip_screen_blocks():
    texts = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts.append(json.loads(request.content)["text"])
        return worker_reply(request)

    reply = "<screen>Open it.</screen> One two three four."
    await drain(
        await forced_aligner(handler),
        [
            text_chunk(reply, 1),
            *(speech() for _ in range(4)),
            control_chunk(REPLY_PROGRESS, turn=1, text_end=len(reply), audio_ms=2000),
        ],
    )
    assert texts == [reply]


HEARD_ASR_URL = "http://asr:8002/v1"


def heard_frames(request: httpx.Request) -> int:
    """The number of samples in the WAV file of a transcription request."""
    with wave.open(
        io.BytesIO(request.content[request.content.index(b"RIFF") :])
    ) as wav:
        return wav.getnframes()


async def hearing_aligner(method: str, handler, **options) -> object:
    node = aligner(
        method, heard_asr_url=HEARD_ASR_URL, heard_asr_model="asr", **options
    )
    await node.client.aclose()
    node.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return node


def transcribing(transcript: str, requests: list[httpx.Request]):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url == f"{HEARD_ASR_URL}/audio/transcriptions":
            requests.append(request)
            return httpx.Response(200, json={"text": transcript})
        else:
            return worker_reply(request)

    return handler


def interrupted_speech(
    *after: object, language: str | None = None, text: str = SPOKEN
) -> list[object]:
    """Reply audio interrupted after its first sentence and one second of its second."""
    return [
        text_chunk(text, 1, language),
        *(speech() for _ in range(4)),
        control_chunk(REPLY_PROGRESS, turn=1, text_end=19, audio_ms=2000),
        speech(),
        speech(),
        control_chunk(TURN_INTERRUPTED, turn=1),
        *after,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["English", None])
async def test_the_asr_method_keeps_the_prefix_of_the_interrupted_sentence_its_delivered_audio_says(
    language,
):
    requests = []
    outputs = await drain(
        await hearing_aligner("asr", transcribing("five", requests)),
        interrupted_speech(
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600), language=language
        ),
    )
    # Note (Junnan Li): "Five" ends at character 24 of SPOKEN; the cut is 600 ms into " Five six.".
    assert spoken_progress(outputs) == [(19, 2000), (24, 2600)]
    assert [heard_frames(request) for request in requests] == [600 * 24]
    assert b'name="model"\r\n\r\nasr' in requests[0].content
    assert (b'name="language"' in requests[0].content) == (language is not None)


@pytest.mark.asyncio
async def test_the_asr_method_hears_the_interrupted_sentence_after_a_screen_block():
    reply = "One two three four. <screen>Seven eight.</screen> Five six."
    outputs = await drain(
        await hearing_aligner("asr", transcribing("five", []), skip_screen_blocks=True),
        interrupted_speech(
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600), text=reply
        ),
    )
    assert spoken_progress(outputs) == [(19, 2000), (reply.index("Five") + 4, 2600)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sentence, transcript, prefix, language",
    [
        (
            "Buy 350 long-term boxes.",
            "buy three hundred fifty longterm",
            "Buy 350 long-term",
            "English",
        ),
        (
            "Buy 350 long-term boxes.",
            "Buy 350 long-term",
            "Buy 350 long-term",
            "English",
        ),
        ("Buy 21 apples.", "Buy twenty", "Buy", "English"),
        ("Buy twenty apples.", "Buy 21", "Buy", "English"),
        ("Buy 21 apples.", "Buy twenty-one", "Buy 21", "English"),
        (
            "Buy 350 apples.",
            "Buy three hundred fifty apples",
            "Buy 350 apples.",
            "English",
        ),
        ("Wait 3.14 seconds.", "Wait three fourteen", "Wait", "English"),
        ("Wait 3.14 seconds.", "Wait three point one four", "Wait 3.14", "English"),
        ("Buy 1,000 apples.", "Buy 1,00", "Buy", "English"),
        ("Wait 3-5 days.", "Wait three five", "Wait", "English"),
        ("Wait 3-5 days.", "Wait three to five days", "Wait 3-5 days.", "English"),
        ("预算21元。", "预算二十一", "预算21", "English"),
        ("预算3.14元。", "预算三点一", "预算", "Chinese"),
        ("预算3.14元。", "预算三点一四元", "预算3.14元。", "Chinese"),
        ("Count 8 9 10.", "Count 八九十", "Count 8 9 10.", "English"),
    ],
)
async def test_asr_normalization_preserves_complete_original_units(
    sentence: str, transcript: str, prefix: str, language: str
) -> None:
    """Number expansion lost reply offsets or committed a number before its last word."""
    earlier_text = "One two three four."
    outputs = await drain(
        await hearing_aligner("asr", transcribing(transcript, [])),
        interrupted_speech(
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600),
            language=language,
            text=f"{earlier_text} {sentence}",
        ),
    )
    assert spoken_progress(outputs) == [
        (len(earlier_text), 2000),
        (len(earlier_text) + 1 + len(prefix), 2600),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requests_heard, cuts, languages, progress",
    [
        (
            1,
            [control_chunk(REPLY_DELIVERED, turn=1, audio_ms=500)],
            ["English"],
            [(11, 500)],
        ),
        (
            2,
            [
                control_chunk(REPLY_DELIVERED, turn=1, audio_ms=1500),
                control_chunk(TRUNCATE, t_ms=500),
            ],
            ["Chinese", "English"],
            [(19, 1000), (11, 500)],
        ),
    ],
)
async def test_a_cut_in_a_long_sentence_is_heard_in_the_language_its_request_was_spoken_in(
    requests_heard, cuts, languages, progress
):
    """In a Chinese session the first request of a long sentence, English up to a Chinese clause, was spoken in English, but a cut inside it was transcribed in Chinese, the language of the whole sentence."""
    deltas = [text_chunk("Please call me back tomorrow, 我们明天再聊。", 1, "Chinese")]
    speech_requests, speech = await synthesized(
        {"language": "auto", "max_sentence_words": 4}, deltas
    )
    request_ends = [
        index
        for index, chunk in enumerate(speech)
        if control_type(chunk) == REPLY_PROGRESS
    ]
    requests = []
    outputs = await drain(
        await hearing_aligner("asr", transcribing("Please call", requests)),
        [
            *deltas,
            *speech[: request_ends[requests_heard - 1]],
            control_chunk(TURN_INTERRUPTED, turn=1),
            *cuts,
        ],
    )
    assert [(body["input"], body["language"]) for body in speech_requests] == [
        ("Please call me back", "English"),
        ("tomorrow, 我们明天再聊。", "Chinese"),
    ]
    assert [
        re.search(rb'name="language"\r\n\r\n(\w+)', request.content).group(1).decode()
        for request in requests
    ] == languages
    assert spoken_progress(outputs) == progress


@pytest.mark.asyncio
async def test_a_client_truncate_before_the_delivered_audio_moves_the_heard_cut_back():
    requests = []
    outputs = await drain(
        await hearing_aligner("asr", transcribing("five", requests)),
        interrupted_speech(
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2800),
            control_chunk(TRUNCATE, t_ms=2300),
            control_chunk(TRUNCATE, t_ms=2500),
        ),
    )
    assert [heard_frames(request) for request in requests] == [800 * 24, 300 * 24]
    assert spoken_progress(outputs) == [(19, 2000), (24, 2800), (24, 2300)]


@pytest.mark.asyncio
async def test_a_client_truncate_of_another_turn_leaves_the_heard_cut():
    requests = []
    outputs = await drain(
        await hearing_aligner("asr", transcribing("five", requests)),
        interrupted_speech(
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2800),
            control_chunk(TRUNCATE, turn=0, t_ms=2300),
        ),
    )
    assert [heard_frames(request) for request in requests] == [800 * 24]
    assert spoken_progress(outputs) == [(19, 2000), (24, 2800)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("slow"),
        httpx.Response(500),
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"text": "seven eight"}),
    ],
)
async def test_the_interrupted_sentence_stays_unheard_when_its_transcription_fails_or_differs(
    failure,
):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        else:
            return failure

    outputs = await drain(
        await hearing_aligner("asr", handler),
        interrupted_speech(control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600)),
    )
    assert spoken_progress(outputs) == [(19, 2000)]


@pytest.mark.asyncio
@pytest.mark.parametrize("cut_ms, heard", [(1200, False), (2600, True)])
async def test_the_forced_method_recognizes_only_a_cut_its_word_ends_do_not_cover(
    cut_ms, heard
):
    requests = []
    outputs = await drain(
        await hearing_aligner(
            "forced",
            transcribing("five", requests),
            alignment_url="http://aligner:9000",
        ),
        interrupted_speech(control_chunk(REPLY_DELIVERED, turn=1, audio_ms=cut_ms)),
    )
    progress = spoken_progress(outputs)
    assert sorted(progress[1:5]) == [(3, 500), (7, 1000), (13, 1500), (19, 2000)]
    if heard:
        assert progress[5:] == [(24, 2600)]
        assert len(requests) == 1
    else:
        assert progress[5:] == []
        assert requests == []


@pytest.mark.asyncio
async def test_the_dialog_keeps_the_heard_sentences_and_the_heard_prefix_of_the_cut_one():
    outputs = await drain(
        await hearing_aligner("asr", transcribing("five", [])),
        interrupted_speech(control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600)),
    )
    sentence_end, heard = [o for o in outputs if control_type(o) == REPLY_PROGRESS]
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("count", True),
            text_chunk(SPOKEN, 1),
            lambda: dialog.control(sentence_end),
            control_chunk(SPEECH_STARTED),
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=2600),
        ],
    )
    assert dialog.messages[2].content == "One two three four."
    await dialog.control(heard)
    assert dialog.messages[2].content == "One two three four. Five"
    assert not dialog.messages[2].uncertain


@pytest.mark.parametrize(
    "profile",
    [
        "qwen3-asr-qwen3-tts-vivian",
        "qwen3-asr-qwen3-tts-vivian-dflash",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu",
        "qwen3-asr-qwen3.8-27b-vivian-screen",
        "qwen3-asr-qwen3.8-27b-vivian-styles",
        "qwen3-asr-qwen3.8-27b-vivian-tts-tool",
        "qwen3-asr-qwen3-tts-base-clone",
    ],
)
def test_the_qwen3_asr_profiles_hear_cut_sentences_with_their_own_recognizer(profile):
    settings = profile_config(profile).component_graph()
    recognizer = settings.node("asr").component
    aligner_config = settings.node("aligner").component
    assert (aligner_config.heard_asr_url, aligner_config.heard_asr_model) == (
        recognizer.base_url,
        recognizer.model,
    )
    # Note (Junnan Li): Without the client's truncate the aligner hears up to the delivered audio, past what the dialog keeps, and its prefix is dropped.
    assert "input" in profile_config(profile).session_nodes["aligner"].sources


@pytest.mark.asyncio
async def test_a_truncate_cuts_at_the_word_the_aligner_reports(backends):
    settings, _, spoken, _ = backends
    tts = settings.component_graph().node("tts").component.model_dump()
    deltas = [text_chunk("Hello world. Second sentence here.", 1)]
    speech_outputs = await drain(
        build({**tts, "max_sentence_words": 24}),
        [*deltas, control_chunk(TURN_DONE, turn=1)],
    )
    assert spoken == ["Hello world.", "Second sentence here."]
    node = await forced_aligner(worker_reply)
    progress = [
        o
        for o in await drain(node, [*deltas, *speech_outputs])
        if control_type(o) == REPLY_PROGRESS
    ]
    dialog = build({"kind": "dialog"})
    await drain(
        dialog,
        [
            transcript_chunk("question", True),
            *deltas,
            *(lambda point=point: dialog.control(point) for point in progress),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    sentence_ms = 3 * 1000 / 24000
    # Note (Junnan Li): The fake worker ends "Second" one third of the way into the second sentence's audio.
    heard_ms = sentence_ms + sentence_ms / 3
    await drain(dialog, [control_chunk(TRUNCATE, t_ms=heard_ms)])
    assert dialog.messages[-1].content == "Hello world. Second"
    assert not dialog.messages[-1].uncertain


@pytest.mark.asyncio
async def test_openai_transcription_carries_the_language_the_service_reports():
    forms = []

    def answer(request: httpx.Request) -> httpx.Response:
        forms.append(request.content)
        return httpx.Response(
            200, json={"text": " 一二三 ", "language": "Chinese", "duration": 0.1}
        )

    asr = build({"kind": "openai_transcription", **HTTP_SERVICE})
    asr.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    audio = TimedChunk(AUDIO, 0, 100, 0, QUIET, format=PCM16)
    outputs = await drain(asr, [audio, control_chunk(COMMIT)])
    assert [o.payload for o in outputs] == [
        {"text": "一二三", "is_final": True, "language": "Chinese"}
    ]
    assert b"verbose_json" in forms[0]


@pytest.mark.asyncio
async def test_openai_transcription_leaves_the_language_out_when_the_service_names_none():
    def answer(request: httpx.Request) -> httpx.Response:
        assert b'name="response_format"\r\n\r\njson\r\n' in request.content
        return httpx.Response(200, json={"text": "hello"})

    asr = build(
        {"kind": "openai_transcription", **HTTP_SERVICE, "response_format": "json"}
    )
    asr.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    audio = TimedChunk(AUDIO, 0, 100, 0, QUIET, format=PCM16)
    outputs = await drain(asr, [audio, control_chunk(COMMIT)])
    assert [o.payload for o in outputs] == [{"text": "hello", "is_final": True}]


# note (fweilun): each fake speaker holds one sample value and says its word once per 500 ms.
SPEAKER_WORDS = {
    1000: "alpha",
    -1000: "bravo",
    2000: "charlie",
    3000: "delta",
    4000: "echo",
}
# note (fweilun): delta's voice is 0.9 alike to alpha's and 0.2 to bravo's; echo's is 0.5 to alpha's and -0.5 to bravo's; the other voices are unlike any other.
SPEAKER_VOICES = {
    3000: np.array([0.9, 0.2, 0, 0.15**0.5, 0]),
    4000: np.array([0.5, -0.5, 0, 0, 0.5**0.5]),
}
FRAME_MS = 10


@dataclass
class FakeSpeech:
    value: int
    start_ms: float
    end_ms: float
    spoken_ms: float


def speaker_audio(value: int, duration_ms: int) -> bytes:
    return np.full(duration_ms * 16, value, dtype="<i2").tobytes()


def fake_moss_transcribe_diarize(requests_ms: list[float]):
    """A MOSS-TD transcription endpoint whose labels start again at S01 in every request."""

    def answer(request: httpx.Request) -> httpx.Response:
        body = request.content
        with wave.open(io.BytesIO(body[body.index(b"RIFF") :])) as source:
            samples = np.frombuffer(source.readframes(source.getnframes()), "<i2")
        requests_ms.append(len(samples) / 16)
        runs: list[FakeSpeech] = []
        for index, value in enumerate(samples[:: 16 * FRAME_MS]):
            start_ms = index * FRAME_MS
            if value == 0:
                pass
            elif runs and runs[-1].value == value and start_ms == runs[-1].end_ms:
                runs[-1].end_ms = start_ms + FRAME_MS
                runs[-1].spoken_ms += FRAME_MS
            else:
                runs.append(FakeSpeech(value, start_ms, start_ms + FRAME_MS, FRAME_MS))
        values = list(dict.fromkeys(run.value for run in runs))
        markup = "".join(
            f"[{run.start_ms / 1000:.2f}][S{values.index(run.value) + 1:02d}]"
            + " ".join([SPEAKER_WORDS[run.value]] * max(round(run.spoken_ms / 500), 1))
            + f"[{run.end_ms / 1000:.2f}]"
            for run in runs
        )
        return httpx.Response(200, json={"text": markup})

    return answer


@pytest.mark.parametrize(
    "model_path", ["csukuangfj/speaker-embedding-models", "example/qualified-mirror"]
)
def test_speaker_model_download_survives_a_changed_repository_head(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_path: str
) -> None:
    """Keep the qualified model after a provider update, including on a mirror with its own history."""
    qualified_model = tmp_path / "qualified.onnx"
    qualified_model.write_bytes(b"qualified speaker model")
    changed_model = tmp_path / "changed.onnx"
    changed_model.write_bytes(b"updated speaker model")
    monkeypatch.setattr(
        speaker_embedding,
        "SPEAKER_EMBEDDING_SHA256",
        hashlib.sha256(qualified_model.read_bytes()).hexdigest(),
    )

    def download_model(
        repo_id: str, filename: str, *, revision: str | None = None
    ) -> str:
        if repo_id == "example/qualified-mirror":
            if revision is not None:
                raise ValueError("The provider's revision does not exist in the mirror")
            else:
                return str(qualified_model)
        elif revision == "0743f301363dec56491a490f6d6cbc9d67f9a3bf":
            return str(qualified_model)
        else:
            return str(changed_model)

    inference_session = MagicMock(spec=onnxruntime.InferenceSession)
    create_session = MagicMock(return_value=inference_session)
    monkeypatch.setattr(speaker_embedding, "hf_hub_download", download_model)
    monkeypatch.setattr(onnxruntime, "InferenceSession", create_session)
    speaker_embedding.load_speaker_embedding_model.cache_clear()
    try:
        loaded = speaker_embedding.load_speaker_embedding_model(model_path)
        assert loaded.session is inference_session
        assert create_session.call_args.args[0] == str(qualified_model)
    finally:
        speaker_embedding.load_speaker_embedding_model.cache_clear()


class FakeSpeakerModel:
    """A speaker embedding model that tells the fake speakers apart by their sample value."""

    def embed(self, samples: np.ndarray) -> np.ndarray:
        values = list(SPEAKER_WORDS)
        value = round(float(samples[0]) * 32768)
        return SPEAKER_VOICES.get(value, np.eye(len(values))[values.index(value)])


@pytest.fixture
def fake_speaker_model(monkeypatch):
    monkeypatch.setattr(
        "sglang_omni.models.streaming_cascade.speaker_transcription.load_speaker_embedding_model",
        lambda model_path: FakeSpeakerModel(),
    )


async def speaker_transcripts(
    recognizer, utterances: list[list[tuple[int, int]]], requests_ms: list[float]
) -> list[dict[str, object]]:
    """The payloads for utterances 2 s apart on the session clock, each a list of (speaker value, ms) runs closed by a commit."""
    recognizer.client = httpx.AsyncClient(
        transport=httpx.MockTransport(fake_moss_transcribe_diarize(requests_ms))
    )
    inputs = []
    for index, runs in enumerate(utterances):
        pcm = b"".join(speaker_audio(value, duration_ms) for value, duration_ms in runs)
        inputs += [
            TimedChunk(AUDIO, index * 2000, len(pcm) / 32, index, pcm, format=PCM16),
            control_chunk(COMMIT),
        ]
    return [chunk.payload for chunk in await drain(recognizer, inputs)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_speaker_model")
async def test_speaker_transcription_keeps_the_label_of_a_voice_for_the_session():
    """The model numbers the speakers of every request from S01; a voice heard before keeps its session label, however long ago, and a voice never heard gets a new one."""
    sent_ms: list[float] = []
    asr = build({"kind": "speaker_transcription", **HTTP_SERVICE})
    payloads = await speaker_transcripts(
        asr,
        [[(1000, 500), (-1000, 500)], [(-1000, 500)], [(1000, 500)], [(2000, 500)]],
        sent_ms,
    )
    assert payloads == [
        {
            "text": "[S01] alpha\n[S02] bravo",
            "is_final": True,
            "segments": [
                {"speaker": "S01", "start_ms": 0, "end_ms": 500, "text": "alpha"},
                {"speaker": "S02", "start_ms": 500, "end_ms": 1000, "text": "bravo"},
            ],
        },
        {
            "text": "[S02] bravo",
            "is_final": True,
            "segments": [
                {"speaker": "S02", "start_ms": 2000, "end_ms": 2500, "text": "bravo"}
            ],
        },
        {
            "text": "[S01] alpha",
            "is_final": True,
            "segments": [
                {"speaker": "S01", "start_ms": 4000, "end_ms": 4500, "text": "alpha"}
            ],
        },
        {
            "text": "[S03] charlie",
            "is_final": True,
            "segments": [
                {"speaker": "S03", "start_ms": 6000, "end_ms": 6500, "text": "charlie"}
            ],
        },
    ]
    assert sent_ms == [1000, 500, 500, 500]


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_speaker_model")
async def test_a_voice_below_speaker_similarity_does_not_steer_the_speaker_matching():
    """delta keeps alpha's label though matching echo to alpha and delta to bravo has the larger total similarity, as delta's 0.2 to bravo is below the threshold."""
    asr = build({"kind": "speaker_transcription", **HTTP_SERVICE})
    payloads = await speaker_transcripts(
        asr, [[(1000, 500), (-1000, 500)], [(3000, 500), (4000, 500)]], []
    )
    assert payloads[-1]["text"] == "[S01] delta\n[S03] echo"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_speaker_model")
async def test_speech_too_short_to_embed_takes_a_new_label():
    """A known voice's speech shorter than 0.1 s has no embedding to match, so its speaker takes a new label."""
    asr = build({"kind": "speaker_transcription", **HTTP_SERVICE})
    payloads = await speaker_transcripts(
        asr, [[(1000, 500), (-1000, 500)], [(1000, 500), (-1000, 90)]], []
    )
    assert payloads[-1]["text"] == "[S01] alpha\n[S03] bravo"


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_speaker_model")
async def test_speaker_transcription_answers_an_utterance_without_audio_without_a_request():
    sent_ms: list[float] = []
    asr = build({"kind": "speaker_transcription", **HTTP_SERVICE})
    asr.client = httpx.AsyncClient(
        transport=httpx.MockTransport(fake_moss_transcribe_diarize(sent_ms))
    )
    outputs = await drain(
        asr,
        [control_chunk(SPEECH_STARTED, t_ms=0), control_chunk(SPEECH_STOPPED)],
    )
    assert [output.payload for output in outputs] == [{"text": "", "is_final": True}]
    assert sent_ms == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("fake_speaker_model")
async def test_a_replacement_speaker_transcription_keeps_the_session_labels():
    spec = {"kind": "speaker_transcription", **HTTP_SERVICE}
    first = build(spec)
    await speaker_transcripts(first, [[(1000, 500)]], [])
    replacement = build({**spec, "timeout_s": 30})
    replacement.adopt(first)
    payloads = await speaker_transcripts(
        replacement, [[(-1000, 500)], [(1000, 500)]], []
    )
    assert [payload["text"] for payload in payloads] == ["[S02] bravo", "[S01] alpha"]


@pytest.mark.parametrize(
    ("markup", "segments"),
    [
        (
            "[S01] I didn't want to do it,[S01] you know.",
            [
                SpeakerSegment(
                    speaker="S01",
                    start_ms=0,
                    end_ms=3000,
                    text="I didn't want to do it, you know.",
                )
            ],
        ),
        (
            "[10.41][S02][S01] Is mine. [S02] No,[13.67]",
            [
                SpeakerSegment(
                    speaker="S02", start_ms=10410, end_ms=13670, text="Is mine. No,"
                )
            ],
        ),
    ],
)
def test_speaker_segments_keep_the_words_of_malformed_markup_without_its_labels(
    markup, segments
):
    """MOSS-TD returned these: words with labels but no time markers, which no segment matched, and labels inside a segment, which would reach the language model as speakers the session never named."""
    assert parse_speaker_segments(markup, 3000) == segments


@pytest.mark.parametrize(
    ("markup", "segments"),
    [
        (
            "[0.00][S01] First. [1.50][S02] Second.[3.00]",
            [
                SpeakerSegment(speaker="S01", start_ms=0, end_ms=1500, text="First."),
                SpeakerSegment(
                    speaker="S02", start_ms=1500, end_ms=3000, text="Second."
                ),
            ],
        ),
        (
            "[0.00][S01] Item [1] ok.[2.50]",
            [SpeakerSegment(speaker="S01", start_ms=0, end_ms=2500, text="Item ok.")],
        ),
    ],
)
def test_speaker_segments_keep_the_words_after_a_missing_end_or_a_bracketed_number(
    markup, segments
):
    """A segment without its closing time marker, or with a bracketed number in its words, ended at that number, and the words after it were dropped."""
    assert parse_speaker_segments(markup, 3000) == segments


TRANSCRIBER = {
    "kind": "openai_transcription",
    **HTTP_SERVICE,
    "response_format": "json",
}


JUDGED_ASR = {
    **TRANSCRIBER,
    "turn_end_judge": {
        **HTTP_SERVICE,
        "silence_duration_ms": 600,
        "answer_opening": '{"finished":"',
    },
}
ServiceAnswer = Callable[[httpx.Request], httpx.Response | Awaitable[httpx.Response]]


def transcriber(
    answer: ServiceAnswer = lambda request: httpx.Response(200, json={"text": "hello"}),
    judge: ServiceAnswer | None = None,
) -> OpenAITranscriptionRecognizer:
    """An openai_transcription recognizer whose service gives answer, with a turn_end_judge whose service gives judge when one is given."""
    asr = build(TRANSCRIBER if judge is None else JUDGED_ASR)
    asr.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    if judge is not None:
        asr.judge_client = httpx.AsyncClient(transport=httpx.MockTransport(judge))
    else:
        pass
    return asr


def audio_unit(unit: int) -> TimedChunk:
    return TimedChunk(AUDIO, unit * 100, 100, unit, QUIET, format=PCM16)


def paused_utterance(silence_duration_ms: int | None = None) -> list[TimedChunk]:
    return [
        boundary_chunk(SPEECH_STARTED, 0),
        audio_unit(0),
        boundary_chunk(SPEECH_PAUSED, 100, silence_duration_ms),
    ]


@pytest.mark.asyncio
async def test_openai_transcription_sends_the_text_at_a_pause_and_keeps_it_unless_the_speech_resumed():
    requests = []
    entered = asyncio.Event()

    async def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        index = len(requests)
        if index == 2:
            entered.set()
            await asyncio.Event().wait()
        else:
            pass
        return httpx.Response(200, json={"text": f"text {index}"})

    first = [*paused_utterance(), audio_unit(1), boundary_chunk(SPEECH_STOPPED, 100)]
    resumed = [
        boundary_chunk(SPEECH_STARTED, 200),
        audio_unit(2),
        boundary_chunk(SPEECH_PAUSED, 300),
        entered.wait,
        boundary_chunk(SPEECH_RESUMED, 300),
        audio_unit(3),
        boundary_chunk(SPEECH_STOPPED, 400),
    ]
    outputs = await asyncio.wait_for(
        drain(transcriber(answer), [*first, *resumed]), timeout=10
    )
    assert [(output.format, output.payload) for output in outputs] == [
        (SESSION_CONTROL_INTERNAL, {"type": EARLY_TRANSCRIPT, "text": "text 1"}),
        (TRANSCRIPT_FORMAT, {"text": "text 1", "is_final": True}),
        (TRANSCRIPT_FORMAT, {"text": "text 3", "is_final": True}),
    ]
    assert len(requests) == 3


@pytest.mark.asyncio
async def test_speech_after_a_pause_withdraws_the_transcript_that_pause_sent():
    """The speech went on after a pause whose transcript had gone out, and the completion prefetched from that transcript kept decoding while the user talked."""
    inputs = [
        *paused_utterance(),
        Emitted(EARLY_TRANSCRIPT),
        boundary_chunk(SPEECH_RESUMED, 200),
        audio_unit(1),
        boundary_chunk(SPEECH_STOPPED, 200),
    ]
    outputs = await asyncio.wait_for(drain(transcriber(), inputs), timeout=10)
    assert [control_type(output) or output.format for output in outputs] == [
        EARLY_TRANSCRIPT,
        EARLY_TRANSCRIPT_WITHDRAWN,
        TRANSCRIPT_FORMAT,
    ]


@pytest.mark.asyncio
async def test_a_transcript_kept_from_a_pause_keeps_the_frame_of_that_pause():
    """With the camera on, the final request carried a frame the early request did not, so the completion prefetched at the pause never served the turn."""
    transcribed = asyncio.Event()

    def answer(request: httpx.Request) -> httpx.Response:
        transcribed.set()
        return httpx.Response(200, json={"text": "what is this"})

    outputs = await drain(
        transcriber(answer),
        [
            boundary_chunk(SPEECH_STARTED, 0),
            audio_unit(0),
            camera_frame(50, b"mug"),
            boundary_chunk(SPEECH_PAUSED, 100),
            transcribed.wait,
            camera_frame(350, b"after the pause"),
            boundary_chunk(SPEECH_STOPPED, 100),
        ],
    )
    assert [output.payload.get("image") for output in outputs] == [b"mug", b"mug"]


@pytest.mark.asyncio
async def test_a_failed_transcription_at_a_pause_leaves_the_utterance_to_its_own():
    statuses = iter([503, 200])
    asr = transcriber(
        lambda request: httpx.Response(next(statuses), json={"text": "hello"})
    )
    outputs = await drain(
        asr, [*paused_utterance(), boundary_chunk(SPEECH_STOPPED, 100)]
    )
    assert [(output.format, output.payload) for output in outputs] == [
        (TRANSCRIPT_FORMAT, {"text": "hello", "is_final": True})
    ]


@pytest.mark.asyncio
async def test_a_commit_after_a_pause_transcribes_the_whole_utterance():
    """A commit comes with the client's audio, ahead of the VAD's speech.resumed for speech before it, and the utterance kept the text of its pause without the resumed words."""
    requests = []
    paused_request = asyncio.Event()

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        paused_request.set()
        return httpx.Response(200, json={"text": f"text {len(requests)}"})

    inputs = [
        *paused_utterance(),
        paused_request.wait,
        audio_unit(1),
        control_chunk(COMMIT),
    ]
    outputs = await asyncio.wait_for(drain(transcriber(answer), inputs), timeout=10)
    assert [o.payload for o in outputs if o.format == TRANSCRIPT_FORMAT] == [
        {"text": "text 2", "is_final": True}
    ]


# note (wenyao): Event loop turns after a pause's transcript went out; a judge request, when one is due, leaves within the first of them.
JUDGE_REQUEST_LOOP_TURNS = 20


def judge_answer(answer: str) -> httpx.Response:
    """A chat service's stream of a turn_state call whose argument reached the answer."""
    call = {"index": 0, "function": {"arguments": '{"finished":"' + answer}}
    event = {"choices": [{"delta": {"tool_calls": [call]}}]}
    return httpx.Response(200, text=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n")


@pytest.mark.parametrize(
    "transcript, judge_response, judge_requests, is_finished",
    [
        ("Book a flight to Finland.", judge_answer("yes"), 1, True),
        ("Book a flight to Hangzhou.", judge_answer("no"), 1, False),
        ("Book a flight to, um.", judge_answer("yes"), 0, False),
        ("帮我订一张机票，然后～」", judge_answer("yes"), 0, False),
        ("Book a flight to Hangzhou.", httpx.Response(503), 1, False),
    ],
)
@pytest.mark.asyncio
async def test_a_turn_is_finished_when_its_transcript_ends_in_no_filler_and_the_judge_says_yes(
    transcript, judge_response, judge_requests, is_finished
):
    """The judge gets the request it was measured with, the transcript alone and a greedy answer that continues the opening; a transcript whose last word is a filler or a conjunction, whatever marks close it, costs no request, while a word that only ends in one's letters is asked; and a judge that fails reads as unfinished."""
    bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return judge_response

    asr = transcriber(judge=answer)
    try:
        assert await asr.is_finished_turn(transcript) is is_finished
    finally:
        await asr.close()
    assert bodies == judge_requests * [
        {
            "model": HTTP_SERVICE["model"],
            "messages": [
                {"role": "system", "content": TURN_END_JUDGE_PROMPT},
                {
                    "role": "user",
                    "content": TURN_END_QUESTION.format(text=transcript),
                },
                {"role": "assistant", "content": '{"finished":"'},
            ],
            "tools": [TURN_STATE_TOOL],
            "tool_choice": "auto",
            "continue_final_message": True,
            "max_tokens": 3,
            "temperature": 0,
            "stream": True,
        }
    ]


@pytest.mark.asyncio
async def test_a_pause_the_judge_calls_finished_is_marked_for_the_vad_after_its_transcript_went_out():
    asr = transcriber(judge=lambda request: judge_answer("yes"))
    inputs = [
        *paused_utterance(800),
        Emitted(PAUSE_COMPLETE),
        boundary_chunk(SPEECH_STOPPED, 100),
    ]
    outputs = await asyncio.wait_for(drain(asr, inputs), timeout=10)
    assert [(output.format, output.payload) for output in outputs] == [
        (SESSION_CONTROL_INTERNAL, {"type": EARLY_TRANSCRIPT, "text": "hello"}),
        (SESSION_CONTROL_INTERNAL, pause_complete_chunk(100, 600).payload),
        (TRANSCRIPT_FORMAT, {"text": "hello", "is_final": True}),
    ]


@pytest.mark.asyncio
async def test_a_stop_does_not_wait_for_a_judge_that_is_still_answering():
    """A slow judge must cost nothing: the VAD's own stop ends the turn and the utterance keeps the transcript of its pause."""
    asked = asyncio.Event()

    async def never_answers(request: httpx.Request) -> httpx.Response:
        asked.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    inputs = [*paused_utterance(800), asked.wait, boundary_chunk(SPEECH_STOPPED, 100)]
    outputs = await asyncio.wait_for(
        drain(transcriber(judge=never_answers), inputs), timeout=10
    )
    assert [(output.format, output.payload) for output in outputs] == [
        (SESSION_CONTROL_INTERNAL, {"type": EARLY_TRANSCRIPT, "text": "hello"}),
        (TRANSCRIPT_FORMAT, {"text": "hello", "is_final": True}),
    ]


@pytest.mark.asyncio
async def test_a_pause_the_vad_stops_no_later_than_the_judge_would_costs_no_judge_request():
    """A mark only shortens the VAD's stop, yet a session whose stop was no longer than the judge's silence, as a client that asks for 500 ms, sent the chat service a judge request at every pause."""
    judge_requests: list[httpx.Request] = []

    def judge(request: httpx.Request) -> httpx.Response:
        judge_requests.append(request)
        return judge_answer("yes")

    inputs = [
        *paused_utterance(600),
        Emitted(EARLY_TRANSCRIPT),
        *JUDGE_REQUEST_LOOP_TURNS * [lambda: asyncio.sleep(0)],
        boundary_chunk(SPEECH_STOPPED, 100),
    ]
    await asyncio.wait_for(drain(transcriber(judge=judge), inputs), timeout=10)
    assert judge_requests == []


@pytest.mark.asyncio
async def test_a_short_utterance_in_another_language_keeps_the_session_language():
    """A noise recognized as Chinese ("嗯。") switched an English session to Chinese, and the next reply came in Chinese."""
    dialog = build({"kind": "dialog"})
    turns = [
        transcript_chunk("Count to three.", True, "English"),
        transcript_chunk("Okay.", True, "English"),
        transcript_chunk("嗯。", True, "Chinese"),
        transcript_chunk("我们换个话题吧。", True, "Chinese"),
        transcript_chunk("ありがとうございました。", True, "Japanese"),
    ]
    inputs = []
    for turn, utterance in enumerate(turns, 1):
        inputs += [
            utterance,
            text_chunk("Sure.", turn),
            control_chunk(TURN_DONE, turn=turn),
            control_chunk(COMMIT),
        ]
    outputs = await drain(dialog, inputs)
    chunks = [o for o in outputs if o.format == MESSAGES]
    assert [o.payload.get("language") for o in chunks] == [
        "English",
        "English",
        "English",
        "Chinese",
        "Japanese",
    ]
    note = SHORT_UTTERANCE_NOTE.format(language="English")
    assert [messages_of(o)[0].content for o in chunks] == [
        dialog.config.system_prompt
    ] * 5
    assert [messages_of(o)[-1].content for o in chunks] == [
        "Count to three.",
        "Okay.",
        f"嗯。\n\n[{note}]",
        "我们换个话题吧。",
        "ありがとうございました。",
    ]
    replacement = build({"kind": "dialog"})
    replacement.adopt(dialog)
    assert replacement.language == "Japanese"


@pytest.mark.asyncio
async def test_a_short_first_utterance_names_no_language_and_adds_no_note():
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("嗯。", True, "Chinese"),
            text_chunk("Hi.", 1),
            control_chunk(TURN_DONE, turn=1),
            control_chunk(COMMIT),
        ],
    )
    chunk = next(o for o in outputs if o.format == MESSAGES)
    assert chunk.payload.get("language") is None
    assert messages_of(chunk)[0].content == dialog.config.system_prompt


def test_a_short_switch_after_a_cut_reply_adds_both_notes():
    dialog = build({"kind": "dialog"})
    dialog.language = "English"
    dialog.messages += [
        ChatMessage(role="user", content="Tell me a story."),
        ChatMessage(role="assistant", content="Once upon a time", is_cut=True),
    ]
    note = SHORT_UTTERANCE_NOTE.format(language="English")
    _, chunk = dialog.respond(1, "嗯。", "Chinese", None)
    messages = messages_of(chunk)
    assert messages[0].content == f"{dialog.config.system_prompt} {CUT_REPLY_NOTE}"
    assert messages[-1].content == f"嗯。\n\n[{note}]"


@pytest.mark.asyncio
async def test_a_camera_frame_stays_with_its_question_until_a_newer_utterance():
    """A question the user went on speaking before hearing the reply keeps its frame when the two utterances join, and the history keeps the newest question's frame only, since every frame kept would go into each later prompt."""
    desk, mug = b"\x89PNG desk", b"\xff\xd8 mug"

    def question(text: str, image: bytes | None) -> TimedChunk:
        chunk = transcript_chunk(text, True)
        return replace(chunk, payload={**chunk.payload, "image": image})

    outputs = await drain(
        build({"kind": "dialog"}),
        [
            question("What is this", desk),
            text_chunk("It", 1),
            control_chunk(SPEECH_STARTED, 2400),
            control_chunk(REPLY_DELIVERED, turn=1, audio_ms=0),
            control_chunk(SPEECH_STOPPED, 3000),
            transcript_chunk("on my desk?", True),
            text_chunk("A mug.", 2),
            control_chunk(TURN_DONE, turn=2),
            question("And this one?", mug),
        ],
    )
    prompts = [
        [(message.content, message.image_url) for message in messages_of(output)]
        for output in outputs
        if output.format == MESSAGES
    ]
    desk_url = "data:image/png;base64," + base64.b64encode(desk).decode()
    mug_url = "data:image/jpeg;base64," + base64.b64encode(mug).decode()
    assert [prompt[-1] for prompt in prompts] == [
        ("What is this", desk_url),
        ("What is this on my desk?", desk_url),
        ("And this one?", mug_url),
    ]
    assert [image_url for _, image_url in prompts[-1][:-1]] == [None] * (
        len(prompts[-1]) - 1
    )


@pytest.mark.asyncio
async def test_an_explicit_dialog_language_applies_only_to_short_utterances_until_cleared():
    """A clear utterance carries its recognized language, while a short one prefers the configured language until it is cleared."""
    dialog = build({"kind": "dialog", "language": "English"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("嗯。", True, "Chinese"),
            text_chunk("Hi.", 1),
            control_chunk(TURN_DONE, turn=1),
            control_chunk(COMMIT),
            transcript_chunk("Quel temps fait-il aujourd'hui ?", True, "French"),
            text_chunk("Il fait beau.", 2),
            control_chunk(TURN_DONE, turn=2),
            control_chunk(COMMIT),
        ],
    )
    chunks = [o for o in outputs if o.format == MESSAGES]
    note = SHORT_UTTERANCE_NOTE.format(language="English")
    assert [o.payload.get("language") for o in chunks] == ["English", "French"]
    assert [messages_of(o)[-1].content for o in chunks] == [
        f"嗯。\n\n[{note}]",
        "Quel temps fait-il aujourd'hui ?",
    ]
    cleared = build({"kind": "dialog"})
    cleared.adopt(dialog)
    _, chunk = cleared.respond(3, "Okay.", "English", None)
    assert chunk.payload.get("language") == "French"
    assert (
        messages_of(chunk)[-1].content
        == f"Okay.\n\n[{SHORT_UTTERANCE_NOTE.format(language='French')}]"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "configured, tag, content",
    [
        (
            "English",
            "English",
            f"Merci.\n\n[{SHORT_UTTERANCE_NOTE.format(language='English')}]",
        ),
        ("", "French", "Merci."),
    ],
)
async def test_an_untagged_short_utterance_asks_for_the_configured_language(
    configured, tag, content
):
    """With dialog.language set, a short utterance the recognizer named no language for was tagged with the configured language while its prompt asked for none, so a reply in the remembered language was spoken in the configured one."""
    dialog = build({"kind": "dialog", "language": configured})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("Quel temps fait-il aujourd'hui ?", True, "French"),
            text_chunk("Il fait beau.", 1),
            control_chunk(TURN_DONE, turn=1),
            transcript_chunk("Merci.", True),
        ],
    )
    chunk = [o for o in outputs if o.format == MESSAGES][-1]
    assert chunk.payload.get("language") == tag
    assert messages_of(chunk)[-1].content == content


@pytest.mark.asyncio
async def test_history_prefill_is_opt_in():
    assert await drain(Dialog(DialogConfig()), [control_chunk(COMMIT)]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("slow_prefill", [False, True])
async def test_history_prefill_overlaps_transcription_and_never_owns_the_reply(
    slow_prefill,
):
    """ASR must progress beside prefill, the reply must read current instructions even if that prefill has not finished, and prefill must omit the earlier camera frame that the next request drops."""
    asr_started = asyncio.Event()
    prefill_started = asyncio.Event()
    prefill_closed = asyncio.Event()
    prompts = []

    async def transcribe(request):
        asr_started.set()
        await asyncio.wait_for(prefill_started.wait(), timeout=2)
        return httpx.Response(200, json={"text": "New question."})

    async def chat(request):
        body = json.loads(request.content)
        prompts.append(body)
        if not body["stream"]:
            await asyncio.wait_for(asr_started.wait(), timeout=2)
            prefill_started.set()
            try:
                if slow_prefill:
                    await asyncio.Future()
                else:
                    return httpx.Response(200, json={"choices": []})
            finally:
                prefill_closed.set()
        else:
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"New answer."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

    dialog = Dialog(DialogConfig(system_prompt="Before", prefill_history=True))
    image_url = "data:image/png;base64," + base64.b64encode(b"\x89PNG earlier").decode(
        "ascii"
    )
    dialog.messages.extend(
        [
            ChatMessage(role="user", content="Earlier", image_url=image_url),
            ChatMessage(role="assistant", content="Heard."),
        ]
    )
    generator = build({"kind": "openai_chat", **HTTP_SERVICE})
    asr = build({"kind": "openai_transcription", **HTTP_SERVICE})
    asr.client = httpx.AsyncClient(transport=httpx.MockTransport(transcribe))
    generator.client = httpx.AsyncClient(transport=httpx.MockTransport(chat))
    end = control_chunk(COMMIT)

    async def inputs():
        async with asyncio.TaskGroup() as group:
            audio = TimedChunk(AUDIO, 0, 100, 0, QUIET, format=PCM16)
            transcription = group.create_task(drain(asr, [audio, end]))
            [prefix] = await drain(dialog, [end])
            assert prefix.format == HISTORY_PREFIX and prefix.turn is None
            yield prefix
            [final] = await transcription
            updated = Dialog(DialogConfig(system_prompt="After", prefill_history=True))
            updated.adopt(dialog)
            for chunk in await drain(updated, [final]):
                yield chunk

    try:
        outputs = [chunk async for chunk in generator.run(inputs())]
    finally:
        await generator.close()
        await asr.close()
    assert prefill_closed.is_set()
    prefill, reply = prompts
    assert prefill["max_tokens"] == prefill["min_tokens"] == 0
    assert prefill["messages"][0] == {"role": "system", "content": "Before"}
    assert prefill["messages"][1] == {"role": "user", "content": "Earlier"}
    assert prefill["messages"][-1] == {"role": "user", "content": ""}
    assert reply["messages"][0] == {"role": "system", "content": "After"}
    assert reply["messages"][1:-1] == prefill["messages"][1:-1]
    assert reply["messages"][-1] == {"role": "user", "content": "New question."}
    assert [
        chunk.payload["text"] for chunk in outputs if chunk.format == TEXT_DELTA
    ] == ["New answer."]
    assert [chunk.turn for chunk in outputs if control_type(chunk) == TURN_DONE] == [1]


@pytest.mark.asyncio
async def test_history_prefill_does_not_continue_a_tool_call():
    sent = []

    async def chat(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": []})

    opening = '{"name":"tts_start","args":{"text":"'
    generator = build(
        {
            "kind": "openai_chat",
            **HTTP_SERVICE,
            "tools": [{"name": "tts_start"}],
            "required_call_opening": opening,
        }
    )
    history = [ChatMessage(role="system", content="Only speak the answer.")]
    generator.client = httpx.AsyncClient(transport=httpx.MockTransport(chat))
    try:
        await generator.prefill_history(history, "required")
        reply = generator.request_body(
            [*history, ChatMessage(role="user", content="What time is it?")], "required"
        )
    finally:
        await generator.close()
    [warm] = sent
    assert warm["messages"][-1] == {"role": "user", "content": ""}
    assert "continue_final_message" not in warm
    assert warm["max_tokens"] == 0 and not warm["stream"]
    assert warm["tools"] == reply["tools"]
    assert warm["tool_choice"] == reply["tool_choice"] == "auto"
    assert reply["continue_final_message"]
    assert reply["messages"][-1] == {"role": "assistant", "content": opening}


@pytest.mark.asyncio
async def test_prefill_http_failure_keeps_the_completed_transcript_reply():
    warmed = asyncio.Event()

    async def chat(request):
        body = json.loads(request.content)
        if not body["stream"]:
            warmed.set()
            return httpx.Response(503)
        else:
            return httpx.Response(
                200,
                text='data: {"choices":[{"delta":{"content":"Answer."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            )

    generator = build({"kind": "openai_chat", **HTTP_SERVICE})
    generator.client = httpx.AsyncClient(transport=httpx.MockTransport(chat))
    history = [ChatMessage(role="system", content="Prompt")]

    async def inputs():
        yield messages_chunk(history, None)
        await asyncio.wait_for(warmed.wait(), timeout=2)
        yield messages_chunk(
            [*history, ChatMessage(role="user", content="Question")], 1
        )

    try:
        outputs = [chunk async for chunk in generator.run(inputs())]
    finally:
        await generator.close()
    assert [
        chunk.payload["text"] for chunk in outputs if chunk.format == TEXT_DELTA
    ] == ["Answer."]
    assert [chunk.turn for chunk in outputs if control_type(chunk) == TURN_DONE] == [1]


@pytest.mark.asyncio
async def test_chat_deltas_carry_the_language_of_their_messages():
    generator = build({"kind": "openai_chat", **HTTP_SERVICE})

    async def complete(messages, tool_choice):
        for content in ("1, ", "2."):
            yield ChatChoice(delta=ChatDelta(content=content))

    generator.complete = complete
    outputs = await drain(
        generator,
        [
            messages_chunk([ChatMessage(role="user", content="数")], 1, "Chinese"),
            messages_chunk([ChatMessage(role="user", content="count")], 2),
        ],
    )
    deltas = [(o.turn, o.payload) for o in outputs if o.format == TEXT_DELTA]
    assert deltas == [
        (1, {"text": "1, ", "language": "Chinese"}),
        (1, {"text": "2.", "language": "Chinese"}),
        (2, {"text": "1, "}),
        (2, {"text": "2."}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("profile", "reply", "recordings"),
    [
        pytest.param(
            "qwen3-asr-qwen3.8-27b-vivian-styles",
            "Great news! Take a breath. [soon] stays calm. [ca",
            [
                "vivian_cheerful.wav",
                "vivian_calm.wav",
                "vivian_calm.wav",
                "vivian_calm.wav",
            ],
            id="styles",
        ),
        pytest.param(
            "qwen3-asr-qwen3-tts-vivian",
            "[Cheerful] Great news! [calm] Take a breath. [soon] stays calm. [ca",
            ["vivian.wav"] * 4,
            id="no_styles",
        ),
    ],
)
async def test_a_style_tag_leaves_the_reply_text_and_picks_the_recording_of_the_sentences_after_it(
    profile, reply, recordings
):
    """A tag written as [Cheerful] or split across deltas reached the client, the aligner and the speech service as text; each sentence from a tag on clones that style's recording, and a profile without styles keeps every tag as the model wrote it."""
    graph = profile_config(profile).component_graph()
    generator = build(graph.node("llm").component.model_dump())
    generator.place(graph, "llm")

    async def complete(messages, tool_choice):
        for content in (
            "[Che",
            "erful]",
            " Great news",
            "! [calm] Take",
            " a breath. [soon] stays",
            " calm. [ca",
        ):
            yield ChatChoice(delta=ChatDelta(content=content))

    generator.complete = complete
    outputs = await drain(
        generator, [messages_chunk([ChatMessage(role="user", content="hi")], 1)]
    )
    deltas = [o for o in outputs if o.format == TEXT_DELTA]
    bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, content=b"\x00\x00" * 4, headers={"X-Sample-Rate": "24000"}
        )

    tts = build(graph.node("tts").component.model_dump())
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    await drain(tts, [*deltas, control_chunk(TURN_DONE, turn=1)])
    assert "".join(o.payload["text"] for o in deltas) == reply
    assert [
        Path(body["references"][0]["audio_path"]).name for body in bodies
    ] == recordings


def test_the_styles_profile_holds_every_reply_to_a_tag_its_synthesizer_clones():
    """Without the regex Qwen3.8-27B left the brackets off a tag or named a style the speech node lacks, and the speech service read the word out; a reply of the tag alone would stream no text, so the turn would be silent."""
    graph = profile_config("qwen3-asr-qwen3.8-27b-vivian-styles").component_graph()
    regex = str(ComponentSession("llm", graph).component.request_body([])["regex"])
    for style in graph.node("tts").component.styles:
        assert re.fullmatch(regex, f"[{style}] Take a slow breath.")
        assert f"[{style}]" in graph.node("dialog").component.system_prompt
    for reply in (
        "sympathetic That sounds hard.",
        "Cheerful] That is wonderful.",
        "[surprised] Oh, really?",
        "[calm] Take a [slow] breath.",
        "[calm] ",
        "[calm]  ",
    ):
        assert not re.fullmatch(regex, reply)


@pytest.mark.asyncio
async def test_a_configure_that_changes_the_speech_styles_reaches_the_chat_node():
    """A configure that gave the speech node a style left the chat node's style list and the profile's regex as they were, so the regex still forced a tag the speech node no longer had and it was spoken."""
    graph = profile_config("qwen3-asr-qwen3.8-27b-vivian-styles").component_graph()
    session = ComponentSession("llm", graph)
    session.emit = lambda chunk: None
    await session.configure(
        control_chunk(
            CONFIGURE,
            nodes={
                "tts": {"styles": {"whisper": {"audio_path": "w.wav", "text": "Hush."}}}
            },
        )
    )
    assert session.component.styles == ["whisper"]
    regex = str(session.component.request_body([])["regex"])
    assert re.fullmatch(regex, "[whisper] Hush.")
    assert not re.fullmatch(regex, "[calm] Take a breath.")


@pytest.mark.asyncio
async def test_a_sentence_of_a_style_the_speech_node_lacks_clones_its_own_recording():
    """A style the speech node lacks, as from a chat node that also feeds a speech node with other styles, raised KeyError and ended the session."""
    bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, content=b"\x00\x00" * 4, headers={"X-Sample-Rate": "24000"}
        )

    tts = build(
        {
            "kind": "openai_speech",
            **HTTP_SERVICE,
            "reference_audio_path": "vivian.wav",
            "styles": {"calm": {"audio_path": "calm.wav", "text": "Breathe."}},
        }
    )
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    await drain(
        tts,
        [
            text_chunk("Hush now. ", 1, style="whisper"),
            text_chunk("Breathe in.", 1, style="calm"),
            control_chunk(TURN_DONE, turn=1),
        ],
    )
    assert [body["references"][0]["audio_path"] for body in bodies] == [
        "vivian.wav",
        "calm.wav",
    ]


async def synthesized(
    spec: dict, deltas: list[TimedChunk]
) -> tuple[list[dict], list[TimedChunk]]:
    """The speech requests and the outputs of one synthesizer speaking the deltas, whose last turn it closes, one second of audio per request."""
    bodies = []

    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200, content=b"\x00\x00" * 24000, headers={"X-Sample-Rate": "24000"}
        )

    tts = build({"kind": "openai_speech", **HTTP_SERVICE, **spec})
    tts.client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    outputs = await drain(
        tts, [*deltas, control_chunk(TURN_DONE, turn=deltas[-1].turn)]
    )
    return bodies, outputs


async def spoken_requests(
    spec: dict, deltas: list[TimedChunk]
) -> list[tuple[str, str]]:
    """The language tag and the input of each sentence one synthesizer speaks for the deltas."""
    bodies, _ = await synthesized(spec, deltas)
    return [(body["language"], body["input"]) for body in bodies]


async def spoken_languages(spec: dict, deltas: list[TimedChunk]) -> list[str]:
    return [language for language, _ in await spoken_requests(spec, deltas)]


@pytest.mark.asyncio
async def test_a_clear_utterance_uses_its_recognized_language_for_speech():
    dialog = build({"kind": "dialog", "language": "English"})
    _, prompt_chunk = dialog.respond(
        1, "Quel temps fait-il aujourd'hui ?", "French", None
    )
    generator = build({"kind": "openai_chat", **HTTP_SERVICE})

    async def complete(
        prompt_messages: list[ChatMessage],
        tool_choice: object,
    ) -> AsyncIterator[ChatChoice]:
        assert prompt_messages[-1].content == "Quel temps fait-il aujourd'hui ?"
        yield ChatChoice(delta=ChatDelta(content="Il fait 25 degrés aujourd’hui."))

    generator.complete = complete
    deltas = [
        output
        for output in await drain(generator, [prompt_chunk])
        if output.format == TEXT_DELTA
    ]
    assert await spoken_requests({"language": "auto"}, deltas) == [
        ("French", "Il fait 25 degrés aujourd’hui.")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "utterances, tags",
    [
        ([("嗯。", "Chinese")], ["French", "English"]),
        (
            [("¿Qué tiempo hace hoy?", "Spanish"), ("嗯。", "Chinese")],
            ["Spanish", "French", "Spanish"],
        ),
    ],
)
async def test_clearing_the_dialog_language_reaches_the_synthesizer(utterances, tags):
    """A short turn with dialog.language="French" left the synthesizer on French, so after the client cleared dialog.language the reply to the next short turn was still spoken as French instead of in the language the recognizer last heard, or by the English fallback when it heard none."""
    dialog = build({"kind": "dialog", "language": "French"})
    inputs = []
    for turn, (text, language) in enumerate(utterances, 1):
        inputs += [
            transcript_chunk(text, True, language),
            text_chunk("Bien.", turn),
            control_chunk(TURN_DONE, turn=turn),
            control_chunk(COMMIT),
        ]
    outputs = await drain(dialog, inputs)
    cleared = build({"kind": "dialog"})
    cleared.adopt(dialog)
    prompt_chunks = [o for o in outputs if o.format == MESSAGES]
    prompt_chunks += cleared.respond(len(utterances) + 1, "Okay.", "English", None)[1:]
    replies = ["Bien."] * len(utterances) + ["Hello there."]
    deltas = []
    for chunk, reply in zip(prompt_chunks, replies):
        deltas += [
            text_chunk(reply, chunk.turn, chunk.payload.get("language")),
            control_chunk(TURN_DONE, turn=chunk.turn),
        ]
    assert await spoken_requests({"language": "auto"}, deltas[:-1]) == list(
        zip(tags, replies)
    )


@pytest.mark.asyncio
async def test_openai_speech_keeps_the_digits_of_a_chinese_sentence_in_an_english_session():
    deltas = [
        text_chunk("This year is 2024. ", 1, "English"),
        text_chunk("We said 谢谢 in 2024. ", 1, "English"),
        text_chunk("今年是2024年。", 1, "English"),
    ]
    assert await spoken_requests({"language": "auto"}, deltas) == [
        ("English", "This year is twenty twenty four."),
        ("English", "We said 谢谢 in twenty twenty four."),
        ("Chinese", "今年是2024年。"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "language, user_language, tags",
    [
        ("auto", "Chinese", ["Chinese", "Chinese"]),
        ("auto", "Japanese", ["Japanese", "Japanese"]),
        ("auto", None, ["English", "Chinese"]),
        ("English", "Chinese", ["English", "Chinese"]),
    ],
)
async def test_openai_speech_auto_language_follows_the_user(
    language, user_language, tags
):
    deltas = [
        text_chunk("1, 2, 3. ", 1, user_language),
        text_chunk("你好。", 1, user_language),
    ]
    assert await spoken_languages({"language": language}, deltas) == tags


@pytest.mark.parametrize(
    "session_language, sentence, tag",
    [
        ("French", "Bonjour.", "French"),
        ("English", "你好。", "Chinese"),
        ("English", "In Chinese, thank you is 谢谢.", "English"),
        ("English", "In Japanese, hello is こんにちは.", "English"),
        ("English", "In Korean, hello is 안녕하세요.", "English"),
        ("English", "東京へ行きたいです。", "Japanese"),
        ("Chinese", "Hello there.", "English"),
        ("Chinese", "안녕하세요.", "Korean"),
        ("Japanese", "こんにちは、東京。", "Japanese"),
        ("Japanese", "東京大学。", "Japanese"),
        ("Japanese", "Hello there.", "English"),
    ],
)
def test_a_sentence_whose_script_contradicts_the_session_is_tagged_by_its_script(
    session_language, sentence, tag
):
    synthesizer = build({"kind": "openai_speech", **HTTP_SERVICE, "language": "auto"})
    synthesizer.session_language = session_language
    assert synthesizer.sentence_language(sentence) == tag


@pytest.mark.asyncio
async def test_openai_speech_keeps_session_admission_across_replacement():
    settings = profile_config("qwen3-asr-qwen3-tts-vivian").component_graph()
    context = TentativeBargeInContext(
        reply_owner="dialog",
        transcript_source="asr",
        reply_admission_target="tts",
    )
    session = ComponentSession("tts", settings, tentative_barge_in_context=context)
    outputs: list[TimedChunk] = []
    session.emit = outputs.append
    original = session.component
    original.session_language = "Chinese"
    session.start()
    try:
        await original.apply_reply_admission(control_chunk(YIELD_OUTPUT, turn=3))
        await original.apply_reply_admission(control_chunk(INTERRUPT, turn=1))
        await session.configure(control_chunk(CONFIGURE, nodes={"tts": {"voice": "b"}}))

        replacement = session.component
        assert replacement is not original
        assert replacement.sentence_language("1, 2, 3.") == "Chinese"
        assert replacement.reply_admission_blocked(1)
        assert replacement.reply_admission_blocked(3)
        assert control_type(outputs[-1]) == CONFIGURED
        await replacement.apply_reply_admission(control_chunk(RESUME_OUTPUT, turn=3))
        assert not replacement.reply_admission_blocked(3)
        assert replacement.reply_admission_blocked(1)
    finally:
        await session.close()


@pytest.mark.asyncio
async def test_reply_admission_does_not_cross_session_open_index():
    settings = profile_config("qwen3-asr-qwen3-tts-vivian").component_graph()
    hooks = ComponentHooks("tts", settings, timeout_s=5)
    first = SessionIdentity("same-session", 1)
    request = OmniRequest(
        None,
        metadata={
            TENTATIVE_BARGE_IN_METADATA_KEY: TentativeBargeInContext(
                reply_owner="dialog",
                transcript_source="asr",
                reply_admission_target="tts",
            ),
        },
    )
    reopened = SessionIdentity("same-session", 2)
    try:
        hooks.open(first, request)
        await hooks.reply_admission(first, control_chunk(YIELD_OUTPUT, turn=1))
        hooks.close(first)

        hooks.open(reopened, request)
        await hooks.reply_admission(reopened, control_chunk(YIELD_OUTPUT, turn=1))
        with pytest.raises(ValueError, match="unknown or stale component session"):
            await hooks.reply_admission(first, control_chunk(RESUME_OUTPUT, turn=1))
        replacement = hooks.sessions[reopened].component
        assert replacement.reply_admission_blocked(1)
        await hooks.reply_admission(reopened, control_chunk(RESUME_OUTPUT, turn=1))
        assert not replacement.reply_admission_blocked(1)
    finally:
        hooks.close(first)
        hooks.close(reopened)
        hooks.loop.call_soon_threadsafe(hooks.loop.stop)
        hooks.thread.join(5)


@pytest.mark.asyncio
async def test_reply_admission_times_out_and_cancels_component_work(
    monkeypatch: pytest.MonkeyPatch,
):
    settings = profile_config("qwen3-asr-qwen3-tts-vivian").component_graph()
    hooks = ComponentHooks("tts", settings, timeout_s=0.2)
    identity = SessionIdentity("blocked-admission")
    request = OmniRequest(
        None,
        metadata={
            TENTATIVE_BARGE_IN_METADATA_KEY: TentativeBargeInContext(
                reply_owner="dialog",
                transcript_source="asr",
                reply_admission_target="tts",
            ),
        },
    )
    started = threading.Event()
    cancelled = threading.Event()

    async def wait_until_cancelled(event: TimedChunk) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    try:
        hooks.open(identity, request)
        monkeypatch.setattr(
            hooks.sessions[identity], "reply_admission", wait_until_cancelled
        )
        operation = asyncio.create_task(
            hooks.reply_admission(identity, control_chunk(YIELD_OUTPUT, turn=1))
        )
        assert await asyncio.to_thread(started.wait, 1)
        with pytest.raises(TimeoutError):
            await operation
        assert await asyncio.to_thread(cancelled.wait, 1)
    finally:
        hooks.close(identity)
        hooks.loop.call_soon_threadsafe(hooks.loop.stop)
        hooks.thread.join(5)


@pytest.mark.parametrize(
    "profile",
    [
        "qwen3-asr-qwen3.8-27b-vivian-tts-tool",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-one-gpu",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-flashhead",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-liveact",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk",
        "qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu",
        "qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool",
        "qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool-musetalk",
    ],
)
def test_tool_profiles_enable_history_warming_and_a_shorter_opening(
    profile: str,
) -> None:
    graph = profile_config(profile).component_graph()
    assert graph.node("dialog").component.prefill_history
    assert {
        name for name, formats in graph.publish.items() if TEXT_DELTA in formats
    } == {"tts"}
    tts = graph.node("tts").component
    assert (tts.min_cjk_clause_chars, tts.first_cjk_clause_chars) == (6, 3)
    assert tts.prefetch_next


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_profiles_speak_the_user_language(profile):
    config = profile_config(profile)
    assert config.component_graph().node("tts").component.language == "auto"


@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_profiles_cloning_vivian_send_its_transcript_and_drop_the_quiet_start(profile):
    """Only the profiles that clone vivian.wav send its transcript and drop the quiet start."""
    tts = profile_config(profile).component_graph().node("tts").component
    clones_vivian = (
        tts.reference_audio_path == "examples/streaming_cascade/voices/vivian.wav"
    )
    sends_vivian_transcript = (
        tts.reference_text
        == "Hi there, it is nice to meet you, and I am happy to help with whatever you need today."
    )
    assert (sends_vivian_transcript, tts.drop_quiet_start) == (
        clones_vivian,
        clones_vivian,
    )


@pytest.mark.parametrize(
    ("flags", "admitted"), [([], 16), (["--max_sessions", "24"], 24)]
)
def test_node_stages_admit_max_sessions_and_refuse_the_next(flags, admitted):
    manager = ConfigManager(profile_config("qwen3-asr-qwen3.8-27b-vivian-tts-tool"))
    config = manager.merge_config(manager.parse_extra_args(flags))
    stages = {}
    for name in ("vad", "dialog"):
        stage = config.stage_named(name)
        stages[name] = import_string(stage.factory_path)(
            **resolve_stage_factory_args(stage, config)
        )
    assert stages["vad"].max_open_sessions == admitted
    dialog = stages["dialog"]
    sessions = [SessionIdentity(f"session-{index}") for index in range(admitted)]
    try:
        for session in sessions:
            dialog.open_session(session, OmniRequest(None))
        with pytest.raises(QueueFullError):
            dialog.open_session(SessionIdentity("one-more"), OmniRequest(None))
    finally:
        for session in sessions:
            dialog.close_session(session, dialog.open_sessions[session])


def test_incremental_chinese_speech_cuts_at_a_complete_clause():
    clause = "从前有一只小兔子，"
    assert speech_span_end(clause, 10, 5, min_cjk_clause_chars=6) is None
    assert speech_span_end(
        clause + "住在森林里。", 10, 5, min_cjk_clause_chars=6
    ) == len(clause)
    assert (
        speech_span_end("从前，后来才有一只小兔子", 10, 5, min_cjk_clause_chars=6)
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("opening", ["从前啊，", "ここで、", "그래서，"])
async def test_shorter_opening_cjk_clause_applies_only_once(opening: str) -> None:
    async def stream() -> AsyncIterator[TimedChunk]:
        yield text_chunk(opening + "有只兔子，在森林里遇见小狗。", 1)

    spans = [
        span
        async for span, _ in sentences(
            stream(), max_words=24, min_cjk_clause_chars=6, first_cjk_clause_chars=3
        )
    ]
    assert spans == [opening, "有只兔子，在森林里遇见小狗。"]


@pytest.mark.asyncio
async def test_first_chinese_span_cap_uses_a_word_boundary_before_text_finishes():
    delta_yielded = False

    async def stream():
        nonlocal delta_yielded
        yield text_chunk("从前有只小兔子", 1)
        yield text_chunk("在森林", 1)
        delta_yielded = True
        yield text_chunk("里发现被困的小狗。", 1)

    spans = sentences(stream(), 24, 6, first_cjk_span_max_chars=7)
    first, ends_sentence = await anext(spans)
    assert (first, ends_sentence) == ("从前有只小兔子", False)
    assert not delta_yielded
    assert [span async for span in spans] == [("在森林里发现被困的小狗。", True)]


@pytest.mark.asyncio
async def test_short_comma_prefix_does_not_disable_chinese_opening_cap():
    opening = "好的，我将为你讲述一个关于魔法图书馆的奇幻故事。"
    finish = asyncio.Event()

    async def stream():
        for start in range(0, 16, 2):
            yield text_chunk(opening[start : start + 2], 1)
        await finish.wait()
        yield text_chunk(opening[16:], 1)

    async with aclosing(
        sentences(
            stream(),
            24,
            min_cjk_clause_chars=6,
            first_cjk_clause_chars=3,
            first_cjk_span_max_chars=10,
        )
    ) as spans:
        first, ends_sentence = await asyncio.wait_for(anext(spans), timeout=1)
        assert first.startswith("好的，")
        assert 3 <= len(first.rstrip("，")) <= 11
        assert first in opening and not ends_sentence
        finish.set()
        assert first + "".join([span async for span, _ in spans]) == opening


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["", "<screen>屏幕上的句号。</screen>"])
async def test_complete_sentence_goes_to_speech_without_waiting_for_next_delta(prefix):
    sentence = "从前，有一只住在森林深处的小兔子；它每天出门找朋友。"
    next_sentence = "有一天，它听见远处传来一阵哭声！"
    finish = asyncio.Event()

    async def stream():
        yield text_chunk(prefix + sentence[:-1], 1)
        yield text_chunk(sentence[-1:], 1)
        await finish.wait()
        yield text_chunk(next_sentence, 1)

    async with aclosing(
        sentences(
            stream(),
            4,
            min_cjk_clause_chars=3,
            first_cjk_span_max_chars=5,
            max_cjk_span_chars=8,
            skip_screen_blocks=True,
            whole_sentences=True,
        )
    ) as spans:
        assert await asyncio.wait_for(anext(spans), timeout=1) == (
            prefix + sentence,
            True,
        )
        finish.set()
        assert [span async for span in spans] == [(next_sentence, True)]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_cap", [0, 7, 14])
async def test_chinese_span_cap_releases_multiple_spans_before_eof(first_cap):
    reply = (
        "从前有只小兔子在森林深处寻找藏起来的小狗豆豆后来终于找到朋友最后高高兴兴回家"
    )
    finish = asyncio.Event()

    async def stream():
        for start in range(0, len(reply), 2):
            yield text_chunk(reply[start : start + 2], 1)
        await finish.wait()
        yield text_chunk("。", 1)

    later_cap = 10
    async with aclosing(
        sentences(
            stream(),
            24,
            first_cjk_span_max_chars=first_cap,
            max_cjk_span_chars=later_cap,
        )
    ) as spans:
        opening, second = [
            await asyncio.wait_for(anext(spans), timeout=1) for _ in range(2)
        ]
        assert not opening[1] and not second[1]
        assert len(opening[0]) == (first_cap or later_cap)
        assert 0 < len(second[0]) <= later_cap
        finish.set()
        tail = [span async for span in spans]

    assert tail[-1][1]
    assert all(0 < len(span.rstrip("。")) <= later_cap for span, _ in tail)
    assert "".join(span for span, _ in [opening, second, *tail]) == reply + "。"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("opening", "expected"),
    [
        ("从前啊，有只兔子住在森林深处。", ["从前啊，", "有只兔子住在森林深处。"]),
        ("カタカナでかいてください。", ["カタカナでかい", "てください。"]),
        ("안녕하세요반갑습니다。", ["안녕하세요반갑", "습니다。"]),
        (
            "<screen>这是一段供用户阅读不该播报的内容。</screen>从前有只小兔子在森林里。",
            [
                "<screen>这是一段供用户阅读不该播报的内容。",
                "</screen>从前有只小兔子",
                "在森林里。",
            ],
        ),
        ("I know a tale about a rabbit.", ["I know a tale about a rabbit."]),
    ],
)
async def test_first_cjk_span_cap_preserves_punctuation_and_screen_offsets(
    opening: str, expected: list[str]
) -> None:

    async def stream():
        yield text_chunk(opening, 1)

    spans = [
        span
        async for span, _ in sentences(
            stream(),
            24,
            6,
            first_cjk_clause_chars=3,
            first_cjk_span_max_chars=7,
            skip_screen_blocks=True,
        )
    ]
    assert spans == expected
    assert "".join(spans) == opening
