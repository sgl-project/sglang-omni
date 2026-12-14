# SPDX-License-Identifier: Apache-2.0
"""The VAD node of a Session graph: one detector per session, boundaries on the input timeline."""

import sys
import threading
import types

import numpy as np
import pytest
from pydantic import ValidationError

from sglang_omni.audio.vad import (
    VAD_FRAME_SAMPLES,
    Emit,
    StreamingVAD,
    VADConfig,
    VADEvent,
)
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.models.streaming_cascade.base import pause_complete_chunk
from sglang_omni.models.vad.node import (
    SESSION_PORTS,
    VAD_STAGE,
    VADStageConfig,
    vad_stage,
)
from sglang_omni.models.vad.session import (
    SileroSpeechDetector,
    VADHooks,
    create_scheduler,
)
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    TENTATIVE_BARGE_IN_METADATA_KEY,
    SessionIdentity,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    PCM16,
    SESSION_CONTROL,
    SESSION_CONTROL_INTERNAL,
    SPEECH_ID,
    SPEECH_PAUSED,
    SPEECH_RESUMED,
    SPEECH_STARTED,
    SPEECH_STOPPED,
)
from sglang_omni.scheduling.session import SessionContext
from tests.unit_test.fixtures.session_outputs import control_chunk

QUIET = bytes(100 * 32)


@pytest.fixture(autouse=True)
def deterministic_silero(monkeypatch: pytest.MonkeyPatch) -> None:
    silero_module = types.ModuleType("silero_vad")

    def load_silero_vad(*, onnx: bool) -> object:
        assert onnx
        return object()

    def infer(self: StreamingVAD, frame: np.ndarray) -> float:
        return 0.0

    silero_module.load_silero_vad = load_silero_vad
    monkeypatch.setitem(sys.modules, "silero_vad", silero_module)
    monkeypatch.setattr(StreamingVAD, "infer", infer)


class ScriptedDetector:
    """Boundaries read from a script, one entry per audio chunk."""

    def __init__(self, script, config):
        self.script = list(script)
        self.config = config
        self.is_speech = False
        self.last_speech_offset = 0
        self.resets = 0
        self.samples_consumed = 0

    def boundaries(
        self, pcm: bytes, *, is_turn_open: bool | None
    ) -> list[tuple[str, int]]:
        found = self.script.pop(0)
        for event, offset in found:
            self.is_speech = event == SPEECH_STARTED
            self.last_speech_offset = offset
        self.samples_consumed += len(pcm) // 2
        return found

    def finish_utterance(self) -> None:
        self.is_speech = False

    def reset(self, *, preserve_utterance: bool = False) -> None:
        self.resets += 1
        self.is_speech = False
        self.samples_consumed = 0


class Node:
    """One session of the VAD hooks, appended the way the Session scheduler appends."""

    def __init__(
        self,
        hooks: VADHooks,
        name: str,
        params: dict | None = None,
        *,
        tentative_barge_in: bool = False,
    ) -> None:
        self.hooks = hooks
        self.outputs: list[TimedChunk] = []
        self.identity = SessionIdentity(name)
        self.context = SessionContext(
            session_identity=self.identity,
            cancelled=threading.Event(),
            emit=self.outputs.append,
        )
        self.hooks.open(
            self.identity,
            OmniRequest(
                None,
                params=params or {},
                metadata=(
                    {
                        TENTATIVE_BARGE_IN_METADATA_KEY: {
                            "reply_owner": "dialog",
                            "transcript_source": "asr",
                        }
                    }
                    if tentative_barge_in
                    else {}
                ),
            ),
        )

    @property
    def detector(self):
        return self.hooks.sessions[self.identity].detector

    def append(self, chunk: TimedChunk) -> None:
        payload = StagePayload("x", OmniRequest(None), None)
        self.hooks.append(chunk, payload, self.context)

    def audio(self, t_ms: float, *, eos: bool = False) -> None:
        self.append(TimedChunk(AUDIO, t_ms, 100, 0, QUIET, format=PCM16, eos=eos))

    def control(self, kind: str, **fields) -> None:
        self.append(control_chunk(kind, **fields))

    def append_tone(self, unit: int, amplitude: int, origin_ms: float = 0.0) -> None:
        """Append the unit-th 100 ms of the input, a tone of this amplitude, on a timeline that starts at origin_ms."""
        self.append(
            TimedChunk(
                AUDIO, origin_ms + unit * 100, 100, unit, tone(amplitude), format=PCM16
            )
        )

    def boundaries(self) -> list[tuple[str, float, float]]:
        return [
            (o.payload["type"], o.payload["t_ms"], o.t_start_ms) for o in self.outputs
        ]


def scripted(script):
    """VAD hooks whose sessions detect from `script`, and the detectors they built."""
    detectors = []

    def new_detector(config: VADConfig) -> ScriptedDetector:
        detectors.append(ScriptedDetector(script, config))
        return detectors[-1]

    return VADHooks(VADConfig(), new_detector), detectors


def test_boundaries_follow_the_input_timeline_and_commit_resets_the_detector():
    """Empty appends and the eos tick run no detection: the script has one entry per audio unit."""
    hooks, detectors = scripted(
        [
            [(SPEECH_STARTED, 1600)],
            [],
            [(SPEECH_STOPPED, 4800), (SPEECH_STARTED, 6400)],
            [(SPEECH_STARTED, 0)],
            [],
        ]
    )
    node = Node(hooks, "a", tentative_barge_in=True)
    node.append(TimedChunk(AUDIO, 1000, 0, 0, b"", format=PCM16))
    for t_ms in (1000, 1100, 1200):
        node.audio(t_ms)
    node.control(COMMIT)
    node.audio(5000)
    node.audio(5100)
    node.append(TimedChunk(AUDIO, 5200, 0, 1, b"", format=PCM16, eos=True))
    assert node.boundaries() == [
        (SPEECH_STARTED, 1100, 1100),
        (SPEECH_STOPPED, 1300, 1300),
        (SPEECH_STARTED, 1400, 1400),
        (SPEECH_STARTED, 5000, 5000),
        (SPEECH_STOPPED, 5000, 5000),
    ]
    assert [
        output.payload[SPEECH_ID]
        for output in node.outputs
        if output.payload["type"] == SPEECH_STARTED
    ] == [1, 2, 3]
    assert detectors[0].resets == 1 and detectors[0].script == []
    with pytest.raises(ValueError, match="pcm16"):
        node.append(TimedChunk(AUDIO, 0, 100, 2, QUIET, format="pcm_f32le"))
    hooks.close(node.identity)
    assert not hooks.sessions

    disabled_hooks, _ = scripted([[(SPEECH_STARTED, 0)]])
    disabled = Node(disabled_hooks, "disabled")
    disabled.audio(0)
    start = next(
        output
        for output in disabled.outputs
        if output.payload["type"] == SPEECH_STARTED
    )
    assert SPEECH_ID not in start.payload
    disabled_hooks.close(disabled.identity)


def test_configure_changes_the_turn_detection_of_one_session_only():
    hooks, _ = scripted([])
    hooks.config = VADConfig(silence_duration_ms=160)
    a = Node(hooks, "a")
    b = Node(hooks, "b", params={"turn_detection": {"threshold": 0.9}})
    assert (a.detector.config, b.detector.config.threshold) == (
        VADConfig(silence_duration_ms=160),
        0.9,
    )
    turn_detection = {"type": "server_vad", "silence_duration_ms": 800}
    a.control(CONFIGURE, instructions="Be brief.", turn_detection=turn_detection)
    assert a.detector.config == VADConfig(silence_duration_ms=800)
    assert b.detector.config == VADConfig(threshold=0.9, silence_duration_ms=160)
    a.control(CONFIGURE, instructions="Be terse.")
    assert a.detector.config == VADConfig(silence_duration_ms=800)
    a.control(
        CONFIGURE,
        turn_detection={
            "type": "semantic_vad",
            "eagerness": "high",
            "silence_duration_ms": 800,
        },
    )
    assert a.detector.config == VADConfig(silence_duration_ms=160)
    with pytest.raises(ValidationError):
        a.control(CONFIGURE, turn_detection={"min_speech_duration_ms": 1001})
    with pytest.raises(ValueError, match="turn_detection must be an object"):
        a.control(CONFIGURE, turn_detection=3)


def test_the_silero_detector_hears_no_speech_in_silence():
    hooks = create_scheduler(silence_duration_ms=800).session_hooks
    assert isinstance(hooks, VADHooks)
    node = Node(hooks, "a")
    assert node.detector.config == VADConfig(silence_duration_ms=800)
    node.audio(0)
    node.audio(100, eos=True)
    assert node.outputs == []
    hooks.close(node.identity)


def test_the_vad_stage_is_its_own_process():
    stage = vad_stage()
    assert (stage.name, stage.process, stage.terminal) == (VAD_STAGE, VAD_STAGE, True)
    assert stage.factory_path == "sglang_omni.models.vad.session.create_scheduler"
    assert SESSION_PORTS.output is None
    assert SESSION_PORTS.controls == {COMMIT, CONFIGURE}
    assert SESSION_PORTS.hot_settings == {"turn_detection"}
    declared = stage.model_dump()
    tuned = VADStageConfig.model_validate(
        {**declared, "factory": {"silence_duration_ms": 1200}}
    )
    assert tuned.factory.silence_duration_ms == 1200
    with pytest.raises(ValueError, match="threshold"):
        VADStageConfig.model_validate({**declared, "factory": {"threshold": 1.5}})
    with pytest.raises(ValueError, match="pause_duration_ms"):
        VADStageConfig.model_validate({**declared, "factory": {"pause_duration_ms": 0}})


@pytest.mark.parametrize(
    "factory, silence_duration_ms",
    [
        ({}, 800),
        ({"threshold": 0.6}, 800),
        ({"silence_duration_ms": 500}, 500),
    ],
)
def test_the_vad_stage_waits_800_ms_of_silence_unless_its_factory_sets_another(
    factory, silence_duration_ms
):
    stage = VADStageConfig.model_validate(
        {**vad_stage().model_dump(), "factory": factory}
    )
    assert stage.factory.silence_duration_ms == silence_duration_ms


def test_a_null_turn_detection_turns_the_detector_off_until_a_later_configure():
    hooks, detectors = scripted([[(SPEECH_STARTED, 1600)], [(SPEECH_STOPPED, 0)]])
    node = Node(hooks, "a", params={"turn_detection": None})
    node.audio(1000)
    node.audio(1100, eos=True)
    assert node.outputs == []
    node.control(CONFIGURE, turn_detection={"silence_duration_ms": 800})
    assert node.detector.config == VADConfig(silence_duration_ms=800)
    node.audio(2000)
    assert node.boundaries() == [(SPEECH_STARTED, 2100, 2100)]
    node.control(CONFIGURE, turn_detection=None)
    node.audio(2100, eos=True)
    assert node.boundaries() == [(SPEECH_STARTED, 2100, 2100)]
    assert detectors[0].script == [[(SPEECH_STOPPED, 0)]] and detectors[0].resets == 1


class AnySoundIsSpeech(SileroSpeechDetector):
    """The production detector with Silero's score replaced: any non-zero frame is speech."""

    def infer(self, frame: np.ndarray) -> float:
        return 0.9 if np.abs(frame).max() > 0 else 0.0


def tone(amplitude: int) -> bytes:
    return np.full(1600, amplitude, dtype="<i2").tobytes()


@pytest.mark.parametrize(
    "margin_db, boundaries",
    [
        (
            None,
            [
                (SPEECH_STARTED, 0),
                (SPEECH_STOPPED, 608),
                (SPEECH_STARTED, 1300),
                (SPEECH_STOPPED, 2624),
                (SPEECH_STARTED, 3700),
                (SPEECH_STOPPED, 4608),
            ],
        ),
        (
            6.0,
            [
                (SPEECH_STARTED, 0),
                (SPEECH_STOPPED, 608),
                (SPEECH_STARTED, 3700),
                (SPEECH_STOPPED, 4608),
            ],
        ),
    ],
)
def test_a_voice_much_quieter_than_the_last_utterance_starts_no_speech(
    margin_db, boundaries
):
    """The user asks at 8000, a background voice talks at 2000 (-12 dB), then the user interrupts, starting at 2000 and going on at 5000 (-4 dB)."""
    hooks = VADHooks(
        VADConfig(silence_duration_ms=800, background_margin_db=margin_db),
        AnySoundIsSpeech,
    )
    node = Node(hooks, "a")
    script = [8000] * 6 + [0] * 10 + [2000] * 10 + [0] * 14 + [2000] * 2 + [5000] * 4
    for unit, amplitude in enumerate(script):
        node.append(
            TimedChunk(AUDIO, unit * 100, 100, unit, tone(amplitude), format=PCM16)
        )
    node.append(
        TimedChunk(
            AUDIO, len(script) * 100, 100, len(script), tone(0), format=PCM16, eos=True
        )
    )
    assert [(kind, t_ms) for kind, t_ms, _ in node.boundaries()] == boundaries


def test_a_short_silence_pauses_the_speech_inside_the_graph_and_the_stop_ends_at_its_last_pause():
    """A speech.paused carries the stop of its own session, here a client's 500 ms and not the stage's 800 ms, so a recognizer can tell whether a mark could still shorten it."""
    stage = VADStageConfig.model_validate(
        {**vad_stage().model_dump(), "factory": {"pause_duration_ms": 300}}
    )
    config = create_scheduler(**resolve_stage_typed_kwargs(stage)).session_hooks.config
    node = Node(
        VADHooks(config, AnySoundIsSpeech),
        "a",
        params={"turn_detection": {"type": "server_vad", "silence_duration_ms": 500}},
    )
    amplitude_per_100_ms = [5000] * 5 + [0] * 4 + [5000] * 3 + [0] * 10
    for unit, amplitude in enumerate(amplitude_per_100_ms):
        node.append_tone(unit, amplitude)
    paused = {"type": SPEECH_PAUSED, "silence_duration_ms": 500}
    assert [(output.payload, output.format) for output in node.outputs] == [
        ({"type": SPEECH_STARTED, "t_ms": 0}, SESSION_CONTROL),
        ({**paused, "t_ms": 512}, SESSION_CONTROL_INTERNAL),
        ({"type": SPEECH_RESUMED, "t_ms": 896}, SESSION_CONTROL_INTERNAL),
        ({**paused, "t_ms": 1216}, SESSION_CONTROL_INTERNAL),
        ({"type": SPEECH_STOPPED, "t_ms": 1216}, SESSION_CONTROL),
    ]


SPEECH, SILENCE = 5000, 0
# note (wenyao): A session whose audio starts off the sample grid, as a Session's input timeline may.
ORIGIN_MS = 1000.1
MARK = pause_complete_chunk(ORIGIN_MS + 512, 600)
PAUSED = [SPEECH] * 5 + [SILENCE] * 4


@pytest.mark.parametrize(
    "silence_duration_ms, steps, stopped_in_unit",
    [
        (800, PAUSED + [MARK] + [SILENCE] * 8, 11),
        (800, PAUSED + [SILENCE] * 3 + [MARK] + [SILENCE] * 5, 12),
        (500, PAUSED + [MARK] + [SILENCE] * 8, 10),
        (800, PAUSED + [SPEECH] * 3 + [SILENCE] * 4 + [MARK] + [SILENCE] * 8, 20),
        (800, PAUSED + [COMMIT, MARK] + [SPEECH] * 5 + [SILENCE] * 14, 22),
    ],
)
def test_a_pause_marked_complete_ends_the_utterance_sooner_and_a_mark_for_another_pause_changes_nothing(
    silence_duration_ms, steps, stopped_in_unit
):
    """The 100 ms unit whose audio brought the speech.stopped. Marked in time, the pause at 512 ms waits 600 ms (19 frames); marked late it ends on the next frame; a client's shorter silence still wins; and a mark that arrives during the next pause, after the speech resumed, or after a commit leaves the next pause at 800 ms."""
    config = VADConfig(silence_duration_ms=silence_duration_ms, pause_duration_ms=300)
    node = Node(VADHooks(config, AnySoundIsSpeech), "a")
    unit = 0
    stopped_in_units = []
    for step in steps:
        if step is MARK:
            node.hooks.control(node.identity, MARK)
        elif step == COMMIT:
            node.control(COMMIT)
        else:
            node.append_tone(unit, step, ORIGIN_MS)
            if node.outputs and node.outputs[-1].payload["type"] == SPEECH_STOPPED:
                stopped_in_units.append(unit)
                node.outputs.clear()
            else:
                pass
            unit += 1
    assert stopped_in_units == [stopped_in_unit]


def frame(amplitude: int) -> bytes:
    return np.full(VAD_FRAME_SAMPLES, amplitude, dtype="<i2").tobytes()


@pytest.mark.parametrize("min_speech_duration_ms, frames_needed", [(96, 3), (100, 4)])
def test_speech_opens_a_turn_on_the_frame_that_completes_the_minimum_and_reports_its_first_frame(
    min_speech_duration_ms, frames_needed
):
    """A sound one frame short of the minimum opens no turn; longer speech opens one on the frame that completes the minimum, timed at its first frame."""
    detector = AnySoundIsSpeech(
        VADConfig(prefix_padding_ms=0, min_speech_duration_ms=min_speech_duration_ms)
    )
    short_sound = [
        detector.process(frame(amplitude))
        for amplitude in [8000] * (frames_needed - 1) + [0]
    ]
    speech = [detector.process(frame(8000)) for _ in range(frames_needed + 1)]
    assert short_sound == [[]] * frames_needed
    assert speech == [[]] * (frames_needed - 1) + [
        [Emit(VADEvent.SPEECH_STARTED, frames_needed * VAD_FRAME_SAMPLES)],
        [],
    ]


@pytest.mark.parametrize(
    "min_speech_duration_ms, background_events",
    [(0, [VADEvent.SPEECH_STARTED, VADEvent.SPEECH_STOPPED]), (96, [])],
)
def test_one_louder_frame_of_a_background_voice_opens_no_turn_once_a_minimum_is_set(
    min_speech_duration_ms, background_events
):
    """The user speaks at 8000, then a background voice at 2000 (-12 dB) has one frame at 5000 (-4 dB): that frame alone clears the 6 dB margin, the 96 ms around it do not."""
    detector = AnySoundIsSpeech(
        VADConfig(
            silence_duration_ms=64,
            background_margin_db=6.0,
            min_speech_duration_ms=min_speech_duration_ms,
        )
    )
    user = [detector.process(frame(amplitude)) for amplitude in [8000] * 4 + [0] * 2]
    background = [
        detector.process(frame(amplitude))
        for amplitude in [2000] * 4 + [5000] + [2000] * 4 + [0] * 2
    ]
    assert [emit.event_type for emits in user for emit in emits] == [
        VADEvent.SPEECH_STARTED,
        VADEvent.SPEECH_STOPPED,
    ]
    assert [
        emit.event_type for emits in background for emit in emits
    ] == background_events


def test_the_vad_stage_factory_sets_the_minimum_speech_of_its_sessions():
    stage = VADStageConfig.model_validate(
        {**vad_stage().model_dump(), "factory": {"min_speech_duration_ms": 96}}
    )
    hooks = create_scheduler(**resolve_stage_typed_kwargs(stage)).session_hooks
    assert hooks.config.min_speech_duration_ms == 96
    with pytest.raises(ValidationError):
        VADStageConfig.model_validate(
            {**vad_stage().model_dump(), "factory": {"min_speech_duration_ms": 1001}}
        )


def test_the_vad_stage_ignores_background_voices_unless_its_factory_sets_null():
    declared = vad_stage().model_dump()
    for factory, margin_db in (({}, 6.0), ({"background_margin_db": None}, None)):
        stage = VADStageConfig.model_validate({**declared, "factory": factory})
        hooks = create_scheduler(**resolve_stage_typed_kwargs(stage)).session_hooks
        assert hooks.config.background_margin_db == margin_db
