# SPDX-License-Identifier: Apache-2.0
"""The fused turn detection stage and its realtime Session contract."""

import asyncio
import sys
import threading
import types
from collections import deque
from collections.abc import Sequence
from multiprocessing.queues import Queue
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

import sglang_omni.audio.p99_mini as p99_mini
from sglang_omni.audio.p99_mini import (
    P99_MINI_MODEL_FILENAME,
    P99_MINI_OUTPUT_FRAME_COUNT,
    P99_MINI_STEP_SAMPLES,
    P99MiniModel,
    P99MiniStream,
)
from sglang_omni.audio.segmentation import (
    EMPTY_UTTERANCE,
    FINISH_UTTERANCE,
    OPEN_UTTERANCE,
    UtteranceSegmenter,
)
from sglang_omni.audio.semantic_vad import SemanticVADConfig
from sglang_omni.audio.smart_turn import SmartTurnEOU
from sglang_omni.audio.vad import VAD_FRAME_SAMPLES, StreamingVAD, VADConfig
from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_factory_args
from sglang_omni.config.session_audio import (
    AudioSessionPipelineConfig,
    validate_fused_endpoint_graph,
)
from sglang_omni.models.qwen3_omni.payload_types import UNIT_FORMAT
from sglang_omni.models.qwen3_omni.session_input import QwenInputHooks
from sglang_omni.models.streaming_cascade.base import text_chunk, transcript_chunk
from sglang_omni.models.streaming_cascade.config import CascadeSessionNodeConfig
from sglang_omni.models.turn_detection.node import (
    SMART_TURN_MODEL_REPO,
    TURN_DETECTION_STAGE,
    turn_detection_stage,
)
from sglang_omni.models.turn_detection.session import TurnDetectionHooks
from sglang_omni.models.turn_detection.session import (
    create_scheduler as create_turn_scheduler,
)
from sglang_omni.models.vad.node import vad_stage
from sglang_omni.models.vad.session import SileroSpeechDetector, VADHooks
from sglang_omni.proto import OmniRequest, StagePayload
from sglang_omni.proto.session import (
    SessionGraph,
    SessionIdentity,
    SessionNode,
    TimedChunk,
)
from sglang_omni.proto.streams import (
    AUDIO,
    COMMIT,
    CONFIGURE,
    PCM16,
    SEGMENTATION_MODE,
    SEMANTIC_VAD,
    SERVER_VAD,
    SESSION_CONTROL_INTERNAL,
    SPEECH_STARTED,
    SPEECH_STOPPED,
    TURN_INTERRUPTED,
    TURN_QUEUED,
    TURN_STARTED,
    control_type,
)
from sglang_omni.scheduling.session import (
    ChunkEmitter,
    SessionContext,
    SessionHooks,
    SessionScheduler,
)
from sglang_omni.serve.realtime.session_bridge import capabilities_of
from tests.unit_test.fixtures.cascade_fakes import build, drain
from tests.unit_test.fixtures.session_outputs import control_chunk
from tests.unit_test.fixtures.session_pipeline import pipeline

SAMPLE_RATE_HZ = 16000
PROFILE_PATH = (
    "examples/streaming_cascade/profiles/qwen3-asr-qwen3-tts-base-clone/launch.yaml"
)
SERVER_PROFILE_PATH = "examples/streaming_cascade/profiles/qwen3-asr-qwen3.8-27b-vivian-tts-tool/launch.yaml"
FAKE_MINI_STATE_SHAPES: dict[str, tuple[int, ...]] = {
    "state_audio": (1, 2),
    "state_cache": (2, 3),
}
FAKE_MINI_OUTPUT_NAMES = [
    "probs",
    *(f"new_{name}" for name in FAKE_MINI_STATE_SHAPES),
]


def fake_silero_module() -> types.ModuleType:
    silero_module = types.ModuleType("silero_vad")

    def load_silero_vad(*, onnx: bool) -> object:
        assert onnx
        return object()

    silero_module.load_silero_vad = load_silero_vad
    return silero_module


def deterministic_speech_probability(
    detector: StreamingVAD, frame: np.ndarray
) -> float:
    return float(np.any(frame))


@pytest.fixture(autouse=True)
def deterministic_silero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "silero_vad", fake_silero_module())
    monkeypatch.setattr(StreamingVAD, "infer", deterministic_speech_probability)


class FakeEndOfTurn:
    def __init__(self, probabilities: Sequence[float]) -> None:
        self.probabilities = deque(probabilities)
        self.scored_seconds: list[float] = []
        self.scored_pcm: list[bytes] = []

    def predict(self, audio: np.ndarray, sample_rate: int) -> float:
        assert sample_rate == SAMPLE_RATE_HZ
        assert audio.dtype == np.float32
        self.scored_seconds.append(audio.size / sample_rate)
        self.scored_pcm.append(np.rint(audio * 32768).astype("<i2").tobytes())
        return self.probabilities.popleft()


class FakeMiniInferenceSession:
    def __init__(self, probability_steps: Sequence[Sequence[float]] = ()) -> None:
        self.probability_steps = deque(
            np.asarray(probabilities, dtype=np.float32)
            for probabilities in probability_steps
        )
        self.audio_inputs: list[np.ndarray] = []
        self.state_inputs = {name: [] for name in FAKE_MINI_STATE_SHAPES}

    def get_inputs(self) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(
                name="audio",
                shape=[1, P99_MINI_STEP_SAMPLES],
                type="tensor(float)",
            ),
            *[
                types.SimpleNamespace(
                    name=name, shape=list(shape), type="tensor(float)"
                )
                for name, shape in FAKE_MINI_STATE_SHAPES.items()
            ],
        ]

    def get_outputs(self) -> list[types.SimpleNamespace]:
        return [
            types.SimpleNamespace(
                name="probs",
                shape=[P99_MINI_OUTPUT_FRAME_COUNT],
                type="tensor(float)",
            ),
            *[
                types.SimpleNamespace(
                    name=f"new_{name}", shape=list(shape), type="tensor(float)"
                )
                for name, shape in FAKE_MINI_STATE_SHAPES.items()
            ],
        ]

    def run(
        self, output_names: Sequence[str], feed: dict[str, np.ndarray]
    ) -> list[np.ndarray]:
        assert list(output_names) == FAKE_MINI_OUTPUT_NAMES
        self.audio_inputs.append(feed["audio"].copy())
        for name in FAKE_MINI_STATE_SHAPES:
            self.state_inputs[name].append(feed[name].copy())
        probabilities = (
            self.probability_steps.popleft()
            if self.probability_steps
            else np.full(P99_MINI_OUTPUT_FRAME_COUNT, 0.1, dtype=np.float32)
        )
        return [probabilities, feed["state_audio"] + 1, feed["state_cache"] + 2]


def pcm_samples(speech: bool, sample_count: int) -> bytes:
    amplitude = 12000 if speech else 0
    return np.full(sample_count, amplitude, dtype="<i2").tobytes()


def pcm_amplitude(amplitude: int, sample_count: int) -> bytes:
    return np.full(sample_count, amplitude, dtype="<i2").tobytes()


def pcm_frames(speech_frames: Sequence[bool]) -> bytes:
    return b"".join(pcm_samples(speech, VAD_FRAME_SAMPLES) for speech in speech_frames)


def audio_chunk(
    start_ms: float, pcm: bytes, sequence: int, *, eos: bool = False
) -> TimedChunk:
    duration_ms = len(pcm) / 2 * 1000 / SAMPLE_RATE_HZ
    return TimedChunk(
        AUDIO,
        start_ms,
        duration_ms,
        sequence,
        pcm,
        format=PCM16,
        eos=eos,
    )


class Node:
    """One hook session appended using its realtime audio and control inputs."""

    def __init__(
        self,
        probabilities: Sequence[float] = (),
        *,
        eagerness: str = "medium",
        settings: dict[str, object] | None = None,
        mode: str | None = None,
        vad_config: VADConfig | None = None,
        hooks: TurnDetectionHooks | None = None,
        identity: SessionIdentity | None = None,
    ) -> None:
        self.model = FakeEndOfTurn(probabilities)
        if hooks is None:
            initial_settings = settings or {}
            if mode is not None:
                initial_settings = {"turn_detection": {"type": mode}}
            hooks = TurnDetectionHooks(
                self.model,
                eagerness,
                vad_config
                or VADConfig(
                    prefix_padding_ms=0,
                    silence_duration_ms=160,
                    background_margin_db=None,
                ),
                SileroSpeechDetector,
            )
        else:
            self.model = hooks.eou_model
            initial_settings = settings or {}
        self.hooks = hooks
        self.outputs: list[TimedChunk] = []
        self.identity = identity or SessionIdentity("test")
        self.context = SessionContext(
            session_identity=self.identity,
            cancelled=threading.Event(),
            emit=self.outputs.append,
        )
        self.sequence = 0
        self.hooks.open(self.identity, OmniRequest(None, initial_settings))

    @property
    def session(self):
        return self.hooks.sessions[self.identity]

    def append(self, chunk: TimedChunk) -> None:
        self.hooks.append(
            chunk, StagePayload("input", OmniRequest(None), None), self.context
        )

    def audio(self, start_ms: float, pcm: bytes, *, eos: bool = False) -> None:
        self.append(audio_chunk(start_ms, pcm, self.sequence, eos=eos))
        self.sequence += 1

    def frames(self, start_ms: float, speech_frames: Sequence[bool]) -> None:
        self.audio(start_ms, pcm_frames(speech_frames))

    def control(self, event: str, **settings: object) -> None:
        self.append(control_chunk(event, **settings))

    def boundaries(self) -> list[tuple[str, float]]:
        return [
            (chunk.payload["type"], chunk.payload["t_ms"])
            for chunk in self.outputs
            if control_type(chunk) in (SPEECH_STARTED, SPEECH_STOPPED)
        ]


def mini_node(
    probability_steps: Sequence[Sequence[float]] = (),
    *,
    silence_duration_ms: int = 160,
) -> tuple[Node, FakeMiniInferenceSession]:
    inference_session = FakeMiniInferenceSession(probability_steps)
    hooks = TurnDetectionHooks(
        None,
        "high",
        VADConfig(
            prefix_padding_ms=0,
            silence_duration_ms=silence_duration_ms,
            background_margin_db=None,
        ),
        SileroSpeechDetector,
        mini_model=P99MiniModel(inference_session),
    )
    node = Node(hooks=hooks)
    return node, inference_session


def replay_partitioned_audio(
    pcm: bytes,
    partition_samples: Sequence[int],
    *,
    node: Node | None = None,
    eos: bool = True,
) -> Node:
    if node is None:
        node = Node([0.1, 0.99], eagerness="high")
    else:
        pass
    total_samples = len(pcm) // 2
    sample_offset = 0
    partition_index = 0
    while sample_offset < total_samples:
        sample_count = min(
            partition_samples[partition_index % len(partition_samples)],
            total_samples - sample_offset,
        )
        start_byte = sample_offset * 2
        end_byte = (sample_offset + sample_count) * 2
        node.audio(
            sample_offset * 1000 / SAMPLE_RATE_HZ,
            pcm[start_byte:end_byte],
            eos=eos and sample_offset + sample_count == total_samples,
        )
        sample_offset += sample_count
        partition_index += 1
    return node


@pytest.mark.parametrize("resume_in_deadline_frame", [False, True])
def test_resumption_before_or_in_the_deadline_frame_keeps_the_turn_open(
    resume_in_deadline_frame: bool,
) -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    assert node.session.pause_start_ms == 928
    assert node.session.required_silence_ms == 320

    if resume_in_deadline_frame:
        node.frames(1184, [False])
        node.frames(1216, [True])
    else:
        node.frames(1184, [True])
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert node.session.is_open


def test_deadline_commits_before_later_resumption_inside_one_200_ms_append() -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    silence_and_resumption = pcm_frames([False] * 2 + [True] * 4) + pcm_samples(
        True, 128
    )
    node.audio(1184, silence_and_resumption, eos=True)
    assert len(silence_and_resumption) // 2 == 200 * 16
    assert node.boundaries() == [
        (SPEECH_STARTED, 0),
        (SPEECH_STOPPED, 928),
        (SPEECH_STARTED, 1248),
        (SPEECH_STOPPED, 1376),
    ]
    assert len(node.model.scored_pcm) == 1


def test_resumed_utterance_ownership_is_invariant_to_pcm_append_partition() -> None:
    first_speech = pcm_amplitude(7000, 28 * VAD_FRAME_SAMPLES)
    silence = pcm_amplitude(0, 6 * VAD_FRAME_SAMPLES)
    resumed_speech = pcm_amplitude(24000, VAD_FRAME_SAMPLES + 128)
    resumed_append = pcm_amplitude(0, 5 * VAD_FRAME_SAMPLES) + resumed_speech
    pcm = first_speech + silence + resumed_append
    total_samples = len(pcm) // 2
    partitions = (
        (VAD_FRAME_SAMPLES,),
        (80 * 16,),
        (200 * 16,),
        (1, 511, 13, 1000, 2048, 7),
        (total_samples,),
    )
    expected_utterances = [
        first_speech + silence + resumed_append[: 128 * 16 * 2],
        resumed_speech,
    ]
    expected_boundaries = [
        (SPEECH_STARTED, 0),
        (SPEECH_STOPPED, 896 * 16),
        (SPEECH_STARTED, 1248 * 16),
        (SPEECH_STOPPED, 1280 * 16),
    ]
    expected_scores: list[bytes] | None = None

    for partition in partitions:
        node = Node([0.85], eagerness="high")
        sample_offset = 0
        partition_index = 0
        while sample_offset < total_samples:
            sample_count = min(
                partition[partition_index % len(partition)],
                total_samples - sample_offset,
            )
            start_byte = sample_offset * 2
            end_byte = (sample_offset + sample_count) * 2
            node.audio(
                sample_offset * 1000 / SAMPLE_RATE_HZ,
                pcm[start_byte:end_byte],
                eos=sample_offset + sample_count == total_samples,
            )
            sample_offset += sample_count
            partition_index += 1

        segmenter = UtteranceSegmenter()
        utterances: list[bytes] = []
        current_utterance: bytearray | None = None
        for chunk in node.outputs:
            actions = segmenter.step(chunk)
            if chunk.eos:
                actions.extend(segmenter.finish())
            else:
                pass
            for action in actions:
                if action == OPEN_UTTERANCE:
                    current_utterance = bytearray()
                elif action == FINISH_UTTERANCE:
                    assert current_utterance is not None
                    utterances.append(bytes(current_utterance))
                    current_utterance = None
                elif isinstance(action, TimedChunk):
                    assert current_utterance is not None
                    assert isinstance(action.payload, bytes)
                    current_utterance.extend(action.payload)
                else:
                    pass

        boundaries = [
            (event_type, round(time_ms * SAMPLE_RATE_HZ / 1000))
            for event_type, time_ms in node.boundaries()
        ]
        forwarded_pcm = b"".join(
            chunk.payload
            for chunk in node.outputs
            if chunk.modality == AUDIO and isinstance(chunk.payload, bytes)
        )
        assert boundaries == expected_boundaries
        assert forwarded_pcm == pcm
        assert utterances == expected_utterances
        if expected_scores is None:
            expected_scores = node.model.scored_pcm
        else:
            assert node.model.scored_pcm == expected_scores


def test_no_resumption_commits_once_at_the_first_frame_reaching_the_deadline() -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    node.frames(1184, [False] * 2)
    assert node.boundaries() == [
        (SPEECH_STARTED, 0),
        (SPEECH_STOPPED, 928),
    ]


def test_partial_and_empty_pcm_do_not_advance_the_vad_deadline() -> None:
    node = Node([0.99], eagerness="high")
    node.frames(0, [True] * 29)
    node.audio(928, pcm_samples(False, 202 * 16))
    node.audio(1130, b"")
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert node.session.detector_session.completed_frame_end_ms == 1120

    node.audio(1130, pcm_samples(False, 22 * 16))
    assert node.session.detector_session.completed_frame_end_ms == 1152
    assert node.boundaries() == [
        (SPEECH_STARTED, 0),
        (SPEECH_STOPPED, 928),
    ]


def test_multiple_boundaries_in_one_append_are_consumed_in_order() -> None:
    pcm = pcm_frames([True] * 6 + [False] * 5 + [True] * 2 + [False] * 7)
    total_samples = len(pcm) // 2
    expected_scores = [
        pcm_frames([True] * 6 + [False] * 5),
        pcm_frames([True] * 6 + [False] * 5 + [True] * 2 + [False] * 5),
    ]
    partitions = (
        (VAD_FRAME_SAMPLES,),
        (80 * 16,),
        (200 * 16,),
        (1, 511, 13, 1000, 2048, 7),
        (total_samples,),
    )
    expected_boundaries = [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 416)]

    for partition in partitions:
        node = replay_partitioned_audio(pcm, partition)
        assert node.boundaries() == expected_boundaries
        assert [
            (event_type, round(time_ms * SAMPLE_RATE_HZ / 1000))
            for event_type, time_ms in node.boundaries()
        ] == [
            (SPEECH_STARTED, 0),
            (SPEECH_STOPPED, 416 * SAMPLE_RATE_HZ // 1000),
        ]
        assert (
            sum(event_type == SPEECH_STARTED for event_type, _ in node.boundaries())
            == 1
        )
        assert node.model.scored_seconds == [0.352, 0.576]
        assert node.model.scored_pcm == expected_scores
        segmentation_modes = [
            chunk for chunk in node.outputs if control_type(chunk) == SEGMENTATION_MODE
        ]
        assert [chunk.payload["enabled"] for chunk in segmentation_modes] == [True]
        assert (
            b"".join(
                chunk.payload
                for chunk in node.outputs
                if chunk.modality == AUDIO and isinstance(chunk.payload, bytes)
            )
            == pcm
        )
        assert not node.session.is_open


@pytest.mark.parametrize(
    "large_append", [False, True], ids=["streaming", "large-append"]
)
def test_semantic_scoring_uses_eight_second_history_at_candidate_frame(
    large_append: bool,
) -> None:
    node = Node([0.85] if large_append else [0.99], eagerness="high")
    if large_append:
        node.frames(0, [True] * 320)
        node.audio(10240, pcm_frames([False] * 11 + [True] * 2), eos=True)
    else:
        for start_ms in range(0, 12000, 200):
            node.audio(start_ms, pcm_samples(True, 200 * 16))
        node.audio(12000, pcm_samples(False, 200 * 16))
        node.audio(12200, pcm_samples(False, 24 * 16))
    assert node.model.scored_seconds == [SemanticVADConfig.max_utterance_seconds]
    assert node.model.scored_pcm == [pcm_frames([True] * 245 + [False] * 5)]
    if large_append:
        assert node.boundaries() == [
            (SPEECH_STARTED, 0),
            (SPEECH_STOPPED, 10240),
            (SPEECH_STARTED, 10592),
            (SPEECH_STOPPED, 10656),
        ]
    else:
        assert node.boundaries()[-1] == (SPEECH_STOPPED, 12000)


def test_candidate_scoring_slices_audio_before_the_reported_turn_start() -> None:
    node = Node(
        [0.85],
        eagerness="high",
        vad_config=VADConfig(
            prefix_padding_ms=100,
            silence_duration_ms=160,
            background_margin_db=None,
        ),
    )
    node.frames(0, [False] * 20 + [True] * 80 + [False] * 5)
    expected_pcm = pcm_samples(False, 100 * 16) + pcm_frames([True] * 80 + [False] * 5)
    assert node.boundaries() == [(SPEECH_STARTED, 540)]
    assert node.model.scored_pcm == [expected_pcm]


@pytest.mark.parametrize(
    ("factory_overrides", "expected_margin_db", "expected_silence_ms"),
    [
        ({}, 6.0, 800),
        ({"background_margin_db": 3.0}, 3.0, 800),
        ({"background_margin_db": None}, None, 800),
        ({"silence_duration_ms": None}, 6.0, 500),
    ],
)
def test_factory_resolution_preserves_omitted_and_null_defaults(
    monkeypatch: pytest.MonkeyPatch,
    factory_overrides: dict[str, object],
    expected_margin_db: float | None,
    expected_silence_ms: int,
) -> None:
    def load_model(cls: type[SmartTurnEOU], model_path: str) -> FakeEndOfTurn:
        assert model_path == SMART_TURN_MODEL_REPO
        return FakeEndOfTurn([])

    monkeypatch.setattr(SmartTurnEOU, "load", classmethod(load_model))
    stage_document = turn_detection_stage().model_dump()
    stage_document["factory"] = {**stage_document["factory"], **factory_overrides}
    config = AudioSessionPipelineConfig(
        model_path="unused",
        stages=[stage_document],
        session_nodes={
            "turn_detection": {
                "stages": [TURN_DETECTION_STAGE],
                "inputs": ["input:pcm16", "input:session"],
            }
        },
        session_publish={"turn_detection": ["session"]},
    )
    arguments = resolve_stage_factory_args(
        config.stage_named(TURN_DETECTION_STAGE), config
    )
    assert arguments["eou_backend"] == "smart_turn"
    assert arguments["model_path"] == SMART_TURN_MODEL_REPO
    scheduler = create_turn_scheduler(**arguments)
    assert scheduler.session_hooks.vad_config.background_margin_db == expected_margin_db
    assert scheduler.session_hooks.vad_config.silence_duration_ms == expected_silence_ms


def test_factory_loads_only_selected_backend_and_uses_explicit_mini_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mini_model = P99MiniModel(FakeMiniInferenceSession())
    load_smart_turn = Mock()
    load_mini = Mock(return_value=mini_model)
    monkeypatch.setattr(SmartTurnEOU, "load", classmethod(load_smart_turn))
    monkeypatch.setattr(P99MiniModel, "load", classmethod(load_mini))

    config = AudioSessionPipelineConfig(
        model_path="unused",
        stages=[turn_detection_stage().model_dump()],
        session_nodes={
            TURN_DETECTION_STAGE: {
                "stages": [TURN_DETECTION_STAGE],
                "inputs": ["input:pcm16", "input:session"],
            }
        },
        session_publish={"turn_detection": ["session"]},
    )
    manager = ConfigManager(config)
    config = manager.merge_config(
        manager.parse_extra_args(
            [
                "--turn_detection.factory.eou_backend",
                "p99_mini",
                "--turn_detection.factory.model_path",
                "p99lab/turn-1-mini@revision",
            ]
        )
    )
    arguments = resolve_stage_factory_args(
        config.stage_named(TURN_DETECTION_STAGE), config
    )
    scheduler = create_turn_scheduler(**arguments)

    assert arguments["eou_backend"] == "p99_mini"
    assert arguments["model_path"] == "p99lab/turn-1-mini@revision"
    load_mini.assert_called_once_with(P99MiniModel, "p99lab/turn-1-mini@revision")
    load_smart_turn.assert_not_called()
    assert scheduler.session_hooks.eou_model is None
    assert scheduler.session_hooks.mini_model is mini_model


@pytest.mark.parametrize(
    (
        "scores",
        "silence_duration_ms",
        "silence_frame_count",
        "expected_commit_ms",
    ),
    [
        pytest.param((0.1, 0.36), 160, 7, 384, id="fast-endpoint"),
        pytest.param((0.1, 0.1, 0.8), 160, 11, 480, id="latest-refresh"),
        pytest.param((0.1, 0.1), 160, 38, 1376, id="maximum-pause"),
        pytest.param((0.1, 0.8), 160, 6, None, id="resume-in-deadline-frame"),
        pytest.param((0.8, 0.1), 0, 38, 1376, id="zero-candidate-silence"),
    ],
)
def test_mini_endpoint_policy_is_partition_invariant_and_preserves_pcm_ownership(
    scores: Sequence[float],
    silence_duration_ms: int,
    silence_frame_count: int,
    expected_commit_ms: int | None,
) -> None:
    frame_duration_ms = VAD_FRAME_SAMPLES * 1000 // SAMPLE_RATE_HZ
    initial_speech_frame_count = 5
    following_speech_frame_count = 5
    acoustic_stop_ms = initial_speech_frame_count * frame_duration_ms
    resume_ms = (initial_speech_frame_count + silence_frame_count) * frame_duration_ms
    pcm = pcm_frames(
        [True] * initial_speech_frame_count
        + [False] * silence_frame_count
        + [True] * following_speech_frame_count
    )
    probability_steps = [[score] * 8 for score in scores]
    partition_samples = (
        (len(pcm) // 2,),
        (VAD_FRAME_SAMPLES,),
        (1600,),
        (1, 511, 7, 2000, 13),
    )
    expected_boundaries = [(SPEECH_STARTED, 0)]
    if expected_commit_ms is not None:
        expected_boundaries.extend(
            [(SPEECH_STOPPED, acoustic_stop_ms), (SPEECH_STARTED, resume_ms)]
        )
    else:
        pass

    for sample_partitions in partition_samples:
        node, inference_session = mini_node(
            probability_steps, silence_duration_ms=silence_duration_ms
        )
        replay_partitioned_audio(pcm, sample_partitions, node=node, eos=False)
        assert node.boundaries() == expected_boundaries
        assert node.session.is_open
        audio_chunks = [
            chunk
            for chunk in node.outputs
            if chunk.modality == AUDIO and isinstance(chunk.payload, bytes)
        ]
        assert b"".join(chunk.payload for chunk in audio_chunks) == pcm
        stop_index = next(
            (
                i
                for i, chunk in enumerate(node.outputs)
                if control_type(chunk) == SPEECH_STOPPED
            ),
            len(node.outputs),
        )
        pcm_before_stop = b"".join(
            chunk.payload
            for chunk in node.outputs[:stop_index]
            if chunk.modality == AUDIO and isinstance(chunk.payload, bytes)
        )
        if expected_commit_ms is not None:
            expected_commit_sample = expected_commit_ms * SAMPLE_RATE_HZ // 1000
            assert pcm_before_stop == pcm[: expected_commit_sample * 2]
        else:
            assert pcm_before_stop == pcm
            assert [
                float(state.flat[0])
                for state in inference_session.state_inputs["state_audio"]
            ] == [0.0, 1.0, 2.0]
            assert [
                float(state.flat[0])
                for state in inference_session.state_inputs["state_cache"]
            ] == [0.0, 2.0, 4.0]


def test_mini_hot_eagerness_uses_the_new_preset_and_mini_threshold() -> None:
    node, _ = mini_node([[0.1] * 8, [0.8] * 8])
    node.frames(0, [True] * 5)
    node.frames(160, [False] * 5)
    mini_stream = node.session.mini_stream
    assert mini_stream is not None
    node.control(
        CONFIGURE,
        turn_detection={"type": SEMANTIC_VAD, "eagerness": "medium"},
    )
    assert node.session.required_silence_ms == 2000
    assert node.session.policy == SemanticVADConfig.from_eagerness("medium")
    assert node.session.mini_stream is mini_stream

    node.frames(320, [False] * 2)

    assert node.session.is_open
    assert node.boundaries() == [(SPEECH_STARTED, 0)]

    node.frames(384, [False])

    assert node.boundaries() == [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 160)]
    assert not node.session.is_open


@pytest.mark.parametrize(
    ("mode", "gap_ms"),
    [(None, 0), (SERVER_VAD, 0), (None, 32)],
    ids=["manual", "server", "manual_gap"],
)
def test_mini_state_is_cleared_and_rebuilt_from_contiguous_history(
    mode: str | None, gap_ms: int
) -> None:
    block_samples = SAMPLE_RATE_HZ * 160 // 1000
    node, inference_session = mini_node()
    node.audio(0, pcm_amplitude(12000, block_samples))
    original_stream = node.session.mini_stream
    assert original_stream is not None

    next_mode = (
        None if mode is None else {"type": SERVER_VAD, "silence_duration_ms": 800}
    )
    node.control(CONFIGURE, turn_detection=next_mode)
    node.audio(160 + gap_ms, pcm_amplitude(6000, block_samples))
    assert node.session.mini_stream is None
    assert len(inference_session.audio_inputs) == 1

    node.control(
        CONFIGURE,
        turn_detection={"type": SEMANTIC_VAD, "eagerness": "high"},
    )
    node.audio(320 + gap_ms, pcm_amplitude(-12000, block_samples))

    expected_states, expected_audio = {
        0: (
            {"state_audio": [0, 0, 1, 2], "state_cache": [0, 0, 2, 4]},
            [12000, 12000, 6000, -12000],
        ),
        32: (
            {"state_audio": [0, 0, 1], "state_cache": [0, 0, 2]},
            [12000, 6000, -12000],
        ),
    }[gap_ms]
    state_values = {
        name: [float(state.flat[0]) for state in states]
        for name, states in inference_session.state_inputs.items()
    }
    assert state_values == expected_states
    assert all(
        np.all(audio == np.float32(amplitude / 32768.0))
        for audio, amplitude in zip(
            inference_session.audio_inputs, expected_audio, strict=True
        )
    )
    rebuilt_stream = node.session.mini_stream
    assert rebuilt_stream is not None
    assert rebuilt_stream is not original_stream
    assert node.session.is_open
    assert rebuilt_stream.score_sample_index == (480 + gap_ms) * 16


@pytest.mark.parametrize("termination", ["automatic", "commit", "eos"])
def test_mini_stream_lifecycle_releases_state_and_starts_cleanly(
    termination: str,
) -> None:
    node, inference_session = mini_node([[0.1] * 8, [0.8] * 8])
    node.frames(0, [True] * 5)
    previous_stream = node.session.mini_stream
    assert previous_stream is not None
    assert previous_stream.score == pytest.approx(0.1)

    if termination == "automatic":
        node.frames(160, [False] * 7)
        assert node.boundaries() == [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 160)]
        node.frames(384, [True])
    elif termination == "commit":
        node.control(COMMIT)
        node.frames(1000, [True])
    else:
        node.audio(160, pcm_samples(True, VAD_FRAME_SAMPLES), eos=True)
    if termination == "eos":
        assert node.session.mini_stream is None
        assert not node.session.is_open
        return
    else:
        pass

    next_stream = node.session.mini_stream
    assert next_stream is not None
    assert next_stream is not previous_stream
    assert next_stream.score is None
    assert next_stream.score_sample_index is None
    assert not np.any(next_stream.state["state_audio"])
    assert not np.any(next_stream.state["state_cache"])
    if termination == "commit":
        assert len(inference_session.audio_inputs) == 1
    else:
        assert len(inference_session.audio_inputs) == 2


def test_p99_mini_resolves_local_files_directories_and_revisioned_repositories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    checkpoint_dir = tmp_path / "checkpoint"
    model_file = checkpoint_dir / P99_MINI_MODEL_FILENAME
    inference_session = FakeMiniInferenceSession()
    create_session = Mock(return_value=inference_session)

    runtime_module = types.ModuleType("onnxruntime")
    runtime_module.SessionOptions = types.SimpleNamespace
    runtime_module.ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="sequential")
    runtime_module.InferenceSession = create_session
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime_module)
    resolve_repo = Mock(return_value=str(checkpoint_dir))
    monkeypatch.setattr(p99_mini, "resolve_checkpoint", resolve_repo)

    local_model_file = tmp_path / "custom.onnx"
    local_model_file.write_bytes(b"local ONNX artifact")
    model_paths = (
        str(local_model_file),
        str(checkpoint_dir),
        "p99lab/turn-1-mini@test-revision",
    )
    for path in model_paths:
        P99MiniModel.load(path)
    assert [call.args[0] for call in create_session.call_args_list] == [
        str(local_model_file),
        str(model_file),
        str(model_file),
    ]
    assert [call.kwargs["providers"] for call in create_session.call_args_list] == [
        ["CPUExecutionProvider"]
    ] * 3
    assert [args[0] for args, _ in resolve_repo.call_args_list] == [
        str(checkpoint_dir),
        "p99lab/turn-1-mini@test-revision",
    ]


def test_p99_mini_model_accepts_and_rejects_the_fixed_signature() -> None:
    model = P99MiniModel(FakeMiniInferenceSession())
    assert model.state_shapes == FAKE_MINI_STATE_SHAPES
    assert model.output_names == FAKE_MINI_OUTPUT_NAMES

    for invalid_contract in ("audio", "probabilities", "state"):
        inference_session = FakeMiniInferenceSession()
        inputs = inference_session.get_inputs()
        outputs = inference_session.get_outputs()
        if invalid_contract == "audio":
            inputs[0].shape = [1, P99_MINI_STEP_SAMPLES - 1]
        elif invalid_contract == "probabilities":
            outputs[0].shape = [7]
        else:
            next(arg for arg in outputs if arg.name == "new_state_cache").shape = [2, 2]
        inference_session.get_inputs = Mock(return_value=inputs)
        inference_session.get_outputs = Mock(return_value=outputs)
        contract = "input" if invalid_contract == "audio" else "output"
        with pytest.raises(RuntimeError, match=f"ONNX {contract} contract"):
            P99MiniModel(inference_session)


def test_p99_mini_stream_processes_only_complete_steps_and_uses_the_last_probability() -> (
    None
):
    probability_steps = [
        [0.99] * 7 + [0.36],
        [0.99] * 7 + [0.8],
        [0.99] * 7 + [0.7],
        [0.99] * 7 + [0.7],
    ]
    inference_session = FakeMiniInferenceSession(probability_steps)
    model = P99MiniModel(inference_session)
    stream = P99MiniStream(model, 640)

    first_pcm = pcm_amplitude(16384, P99_MINI_STEP_SAMPLES - 1)
    stream.push(640, first_pcm)
    assert stream.score is None
    assert len(stream.pending_pcm) // 2 == P99_MINI_STEP_SAMPLES - 1
    assert inference_session.audio_inputs == []
    with pytest.raises(ValueError, match="must be contiguous"):
        stream.push(640, b"")
    with pytest.raises(ValueError, match="whole 16-bit samples"):
        stream.push(stream.cursor_sample_index, b"\x00")

    stream.push(
        640 + P99_MINI_STEP_SAMPLES - 1,
        pcm_amplitude(-32768, 1),
    )
    assert stream.score == pytest.approx(0.36)

    remaining_pcm = pcm_amplitude(-32768, P99_MINI_STEP_SAMPLES * 2 + 17)
    stream.push(640 + P99_MINI_STEP_SAMPLES, remaining_pcm)

    assert stream.score == pytest.approx(0.7)
    assert stream.score_sample_index == 640 + P99_MINI_STEP_SAMPLES * 3
    assert len(stream.pending_pcm) // 2 == 17
    assert [
        float(state.flat[0]) for state in inference_session.state_inputs["state_audio"]
    ] == [0.0, 1.0, 2.0]
    assert [
        float(state.flat[0]) for state in inference_session.state_inputs["state_cache"]
    ] == [0.0, 2.0, 4.0]
    assert inference_session.audio_inputs[0][0, 0] == pytest.approx(0.5)
    assert inference_session.audio_inputs[0][0, -1] == pytest.approx(-1.0)
    invalid_probability_stream = P99MiniStream(
        P99MiniModel(FakeMiniInferenceSession([[float("nan")] * 8])),
        30000,
    )
    with pytest.raises(RuntimeError, match="invalid probability"):
        invalid_probability_stream.push(
            30000, pcm_samples(False, P99_MINI_STEP_SAMPLES)
        )


def test_server_vad_matches_standalone_vad_across_append_partitions() -> None:
    pcm = pcm_frames([True] * 6 + [False] * 7 + [True] * 4 + [False] * 8)
    total_samples = len(pcm) // 2
    config = VADConfig(
        prefix_padding_ms=0,
        silence_duration_ms=160,
        background_margin_db=None,
    )
    partitions = (
        (VAD_FRAME_SAMPLES,),
        (80 * 16,),
        (200 * 16,),
        (1, 511, 13, 1000, 2048, 7),
        (total_samples,),
    )
    expected = [
        (SPEECH_STARTED, 0),
        (SPEECH_STOPPED, 192),
        (SPEECH_STARTED, 416),
        (SPEECH_STOPPED, 544),
    ]

    for partition_index, partition in enumerate(partitions):
        fused = Node(mode=SERVER_VAD, vad_config=config)
        standalone_hooks = VADHooks(config, SileroSpeechDetector)
        standalone_identity = SessionIdentity(f"standalone-{partition_index}")
        standalone_outputs: list[TimedChunk] = []
        standalone_context = SessionContext(
            session_identity=standalone_identity,
            cancelled=threading.Event(),
            emit=standalone_outputs.append,
        )
        standalone_hooks.open(standalone_identity, OmniRequest(None))
        sample_offset = 0
        partition_offset = 0
        while sample_offset < total_samples:
            sample_count = min(
                partition[partition_offset % len(partition)],
                total_samples - sample_offset,
            )
            start_byte = sample_offset * 2
            end_byte = (sample_offset + sample_count) * 2
            chunk = audio_chunk(
                sample_offset * 1000 / SAMPLE_RATE_HZ,
                pcm[start_byte:end_byte],
                partition_offset,
                eos=sample_offset + sample_count == total_samples,
            )
            fused.append(chunk)
            standalone_hooks.append(
                chunk,
                StagePayload("input", OmniRequest(None), None),
                standalone_context,
            )
            sample_offset += sample_count
            partition_offset += 1
        standalone_boundaries = [
            (chunk.payload["type"], chunk.payload["t_ms"])
            for chunk in standalone_outputs
        ]
        assert fused.boundaries() == expected
        assert standalone_boundaries == expected
        assert fused.model.scored_pcm == []
        standalone_hooks.close(standalone_identity)


def test_client_vad_overrides_apply_without_changing_semantic_candidate_silence() -> (
    None
):
    node = Node(
        mode=SERVER_VAD,
        vad_config=VADConfig(
            threshold=0.5,
            prefix_padding_ms=300,
            silence_duration_ms=160,
            background_margin_db=None,
        ),
    )
    node.control(
        CONFIGURE,
        turn_detection={
            "type": SERVER_VAD,
            "threshold": 0.7,
            "prefix_padding_ms": 80,
            "silence_duration_ms": 800,
        },
    )
    config = node.session.detector_session.detector.config
    assert (config.threshold, config.prefix_padding_ms, config.silence_duration_ms) == (
        0.7,
        80,
        800,
    )
    node.control(
        CONFIGURE,
        turn_detection={
            "type": SEMANTIC_VAD,
            "eagerness": "high",
            "silence_duration_ms": 900,
        },
    )
    semantic_config = node.session.detector_session.detector.config
    assert (
        semantic_config.threshold,
        semantic_config.prefix_padding_ms,
        semantic_config.silence_duration_ms,
    ) == (0.7, 80, 160)

    node.control(
        CONFIGURE,
        turn_detection={"type": SERVER_VAD, "silence_duration_ms": 800},
    )
    assert node.session.detector_session.detector.config.silence_duration_ms == 800
    node.frames(256, [True] * 3)
    node.frames(352, [False] * 24)
    assert node.boundaries()[-1] == (SPEECH_STARTED, 256)
    node.frames(1120, [False])
    assert node.boundaries()[-1] == (SPEECH_STOPPED, 352)
    assert node.model.scored_seconds == []


@pytest.mark.parametrize("resume_before_deadline", [False, True])
def test_switching_a_held_semantic_pause_to_server_vad_waits_for_server_silence(
    resume_before_deadline: bool,
) -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    node.control(
        CONFIGURE,
        turn_detection={"type": SERVER_VAD, "silence_duration_ms": 800},
    )
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert node.session.is_open

    if resume_before_deadline:
        node.frames(1184, [False, False, True])
        assert node.boundaries() == [(SPEECH_STARTED, 0)]
        assert node.session.is_open
    else:
        node.frames(1184, [False] * 16)
        assert node.boundaries() == [(SPEECH_STARTED, 0)]
        assert node.session.is_open
        node.frames(1696, [False])
        assert node.boundaries() == [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 928)]
        assert not node.session.is_open
    assert len(node.model.scored_seconds) == 1


def test_eagerness_update_reuses_a_held_pause_score_until_the_next_audio() -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    node.control(
        CONFIGURE,
        turn_detection={"type": SEMANTIC_VAD, "eagerness": "medium"},
    )
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert len(node.model.scored_seconds) == 1
    assert node.session.required_silence_ms == 2000
    node.frames(1184, [False] * 8)
    assert node.boundaries() == [(SPEECH_STARTED, 0)]


def test_switching_server_back_to_semantic_reuses_the_inherited_pause_score() -> None:
    node = Node([0.85], eagerness="high")
    node.frames(0, [True] * 29)
    node.frames(928, [False] * 8)
    node.control(
        CONFIGURE,
        turn_detection={"type": SERVER_VAD, "silence_duration_ms": 800},
    )
    node.control(
        CONFIGURE,
        turn_detection={"type": SEMANTIC_VAD, "eagerness": "medium"},
    )
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert node.session.required_silence_ms == 2000
    assert len(node.model.scored_seconds) == 1


def test_manual_mode_preserves_an_open_turn_until_commit_and_reenable_is_causal() -> (
    None
):
    node = Node([0.99], eagerness="high")
    first_pcm = pcm_frames([True] * 5)
    manual_pcm = pcm_samples(False, 20 * 16)
    node.audio(0, first_pcm)
    node.control(CONFIGURE, turn_detection=None)
    node.audio(160, manual_pcm)
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    assert node.session.is_open

    # Replay the actual ordered PCM and controls, rather than treating the
    # segmenter's PCM actions as lifecycle strings or selecting the first span.
    segmenter = UtteranceSegmenter()
    actions = [action for chunk in node.outputs for action in segmenter.step(chunk)]
    assert [action for action in actions if isinstance(action, str)] == [OPEN_UTTERANCE]
    assert (
        b"".join(action.payload for action in actions if isinstance(action, TimedChunk))
        == first_pcm + manual_pcm
    )
    assert segmenter.is_open

    previous_outputs = len(node.outputs)
    node.control(COMMIT)
    assert not node.session.is_open
    assert [
        action
        for chunk in node.outputs[previous_outputs:]
        for action in segmenter.step(chunk)
    ] == [FINISH_UTTERANCE]
    assert not segmenter.is_open
    commit_outputs = [chunk for chunk in node.outputs if control_type(chunk) == COMMIT]
    assert len(commit_outputs) == 1
    assert commit_outputs[0].format == SESSION_CONTROL_INTERNAL
    node.control(CONFIGURE, turn_detection={"type": SEMANTIC_VAD, "eagerness": "high"})
    node.frames(1000, [True] * 5)
    node.frames(1160, [False] * 5)
    node.frames(1320, [False, False])
    configure_outputs = [
        chunk for chunk in node.outputs if control_type(chunk) == CONFIGURE
    ]
    assert len(configure_outputs) == 2
    assert all(chunk.format == SESSION_CONTROL_INTERNAL for chunk in configure_outputs)
    segmentation_modes = [
        chunk for chunk in node.outputs if control_type(chunk) == SEGMENTATION_MODE
    ]
    assert [chunk.payload["enabled"] for chunk in segmentation_modes] == [
        True,
        False,
        True,
    ]
    assert node.boundaries() == [
        (SPEECH_STARTED, 0),
        (SPEECH_STARTED, 1000),
        (SPEECH_STOPPED, 1160),
    ]


def test_manual_eos_flushes_pcm_without_an_automatic_speech_stop() -> None:
    node = Node([0.99], eagerness="high")
    first_pcm = pcm_frames([True] * 5)
    manual_pcm = pcm_samples(False, 20 * 16)
    node.audio(0, first_pcm)
    node.control(CONFIGURE, turn_detection=None)
    node.audio(160, manual_pcm, eos=True)
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    eos_markers = [chunk for chunk in node.outputs if chunk.eos]
    assert len(eos_markers) == 1
    assert eos_markers[0].modality == AUDIO and eos_markers[0].payload == b""

    segmenter = UtteranceSegmenter()
    actions = []
    for chunk in node.outputs:
        actions.extend(segmenter.step(chunk))
        if chunk.eos:
            actions.extend(segmenter.finish())
    assert [action for action in actions if isinstance(action, str)] == [
        OPEN_UTTERANCE,
        FINISH_UTTERANCE,
    ]
    assert (
        b"".join(action.payload for action in actions if isinstance(action, TimedChunk))
        == first_pcm + manual_pcm
    )
    assert segmenter.finish() == []


def test_reenabling_detection_while_a_manual_turn_is_open_suppresses_duplicate_start() -> (
    None
):
    node = Node([0.99], eagerness="high")
    node.frames(0, [True] * 5)
    node.control(CONFIGURE, turn_detection=None)
    node.control(CONFIGURE, turn_detection={"type": SEMANTIC_VAD, "eagerness": "high"})
    node.frames(1000, [True] * 5)
    assert node.boundaries() == [(SPEECH_STARTED, 0)]
    node.frames(1160, [False] * 5)
    node.frames(1320, [False, False])
    assert node.boundaries() == [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 1160)]


def test_manual_enable_uses_real_vad_and_a_new_nonzero_origin() -> None:
    node = Node(settings={"turn_detection": None})
    node.frames(0, [False] * 5)
    node.control(CONFIGURE, turn_detection={"type": SEMANTIC_VAD})
    node.frames(400, [True] * 5)
    assert node.boundaries() == [(SPEECH_STARTED, 400)]


@pytest.mark.parametrize(
    ("eos_state", "expected"),
    [
        ("speaking", [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 160)]),
        ("held_pause", [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 160)]),
        ("regular_stop", [(SPEECH_STARTED, 0), (SPEECH_STOPPED, 160)]),
    ],
)
def test_eos_closes_active_semantic_turns_once(
    eos_state: str, expected: list[tuple[str, float]]
) -> None:
    node = Node([0.99], eagerness="high")
    node.frames(0, [True] * 5)
    if eos_state == "speaking":
        node.audio(160, b"", eos=True)
    elif eos_state == "held_pause":
        node.frames(160, [False] * 5)
        node.audio(320, b"", eos=True)
    else:
        node.frames(160, [False] * 5)
        node.frames(320, [False, False, False, False, False, False, False])
        node.audio(544, b"", eos=True)
    assert node.boundaries() == expected


def test_commit_resets_origin_progress_and_semantic_history() -> None:
    node = Node([0.99], eagerness="high")
    node.frames(400, [True] * 5)
    node.control(COMMIT)
    node.frames(10000, [True] * 5)
    assert node.boundaries() == [(SPEECH_STARTED, 400), (SPEECH_STARTED, 10000)]
    assert node.model.scored_seconds == []


def test_contiguity_uses_integer_sample_positions_and_rejects_real_gaps() -> None:
    node = Node(vad_config=VADConfig(background_margin_db=None, prefix_padding_ms=0))
    node.audio(400.1, pcm_samples(True, 1))
    node.audio(400.1625, pcm_samples(True, 1))
    with pytest.raises(ValueError, match="requires contiguous PCM"):
        node.audio(400.3, pcm_samples(True, 1))


def test_interleaved_sessions_have_independent_vad_and_turn_state() -> None:
    hooks = TurnDetectionHooks(
        FakeEndOfTurn([]),
        "medium",
        VADConfig(
            prefix_padding_ms=0, silence_duration_ms=160, background_margin_db=None
        ),
        SileroSpeechDetector,
    )
    first = Node(hooks=hooks, identity=SessionIdentity("first"))
    second = Node(hooks=hooks, identity=SessionIdentity("second"))
    first.frames(0, [True] * 5)
    second.frames(500, [True] * 5)
    assert first.boundaries() == [(SPEECH_STARTED, 0)]
    assert second.boundaries() == [(SPEECH_STARTED, 500)]
    assert first.session is not second.session


def test_interleaved_mini_sessions_share_the_model_without_state_contamination() -> (
    None
):
    inference_session = FakeMiniInferenceSession(
        [[score] * 8 for score in (0.1, 0.2, 0.3, 0.4)]
    )
    mini_model = P99MiniModel(inference_session)
    hooks = TurnDetectionHooks(
        None,
        "high",
        VADConfig(
            prefix_padding_ms=0,
            silence_duration_ms=160,
            background_margin_db=None,
        ),
        SileroSpeechDetector,
        mini_model=mini_model,
    )
    first = Node(hooks=hooks, identity=SessionIdentity("first-mini"))
    second = Node(hooks=hooks, identity=SessionIdentity("second-mini"))

    first.frames(0, [True] * 5)
    second.audio(500, pcm_amplitude(-24000, 5 * VAD_FRAME_SAMPLES))
    first.frames(160, [True] * 5)
    second.audio(660, pcm_amplitude(-24000, 5 * VAD_FRAME_SAMPLES))

    first_stream = first.session.mini_stream
    second_stream = second.session.mini_stream
    assert first_stream is not None
    assert second_stream is not None
    assert first_stream is not second_stream
    assert first_stream.model is mini_model
    assert second_stream.model is mini_model
    assert [
        float(state.flat[0]) for state in inference_session.state_inputs["state_audio"]
    ] == [0.0, 0.0, 1.0, 1.0]
    assert [
        float(state.flat[0]) for state in inference_session.state_inputs["state_cache"]
    ] == [0.0, 0.0, 2.0, 2.0]
    assert inference_session.audio_inputs[0][0, 0] > 0
    assert inference_session.audio_inputs[1][0, 0] < 0
    assert inference_session.audio_inputs[2][0, 0] > 0
    assert inference_session.audio_inputs[3][0, 0] < 0
    assert first_stream.score_sample_index == 5120
    assert second_stream.score_sample_index == 13120
    assert first_stream.score == pytest.approx(0.3)
    assert second_stream.score == pytest.approx(0.4)


@pytest.mark.parametrize("entry_point", ["audio-session", "cascade"])
def test_graph_configs_reject_legacy_split_endpoint(entry_point: str) -> None:
    with pytest.raises(ValueError, match="split VAD -> turn_detection"):
        if entry_point == "audio-session":
            AudioSessionPipelineConfig(
                model_path="unused",
                session_nodes={
                    "audio_vad": {"stages": ["vad"], "inputs": ["input:pcm16"]},
                    "endpoint": {
                        "stages": ["turn_detection"],
                        "inputs": ["input:pcm16", "input:session", "audio_vad:session"],
                    },
                },
                session_publish={"endpoint": ["session"]},
            )
        else:
            config = ConfigManager.from_file(PROFILE_PATH).config
            config.stages.append(vad_stage())
            config.session_nodes["audio_vad"] = CascadeSessionNodeConfig(
                stages=["vad"], inputs=["input:pcm16"]
            )
            config.session_nodes["turn_detection"].inputs.append("audio_vad:session")
            config.check_graph()


@pytest.mark.parametrize(
    ("consumer_inputs", "error_message"),
    [
        pytest.param(
            ("input:pcm16", "turn_detection:session"),
            "combines input PCM with turn_detection controls",
            id="competing-pcm",
        ),
        pytest.param(
            (
                "input:session",
                "turn_detection:pcm16",
                "turn_detection:session_internal",
            ),
            "combines input session controls with turn_detection:session_internal",
            id="duplicate-session-controls",
        ),
    ],
)
def test_fused_graph_rejects_competing_input_edges(
    consumer_inputs: tuple[str, ...], error_message: str
) -> None:
    graph = SessionGraph(
        nodes={
            "turn_detection": SessionNode(
                stages=(TURN_DETECTION_STAGE,),
                inputs=("input:pcm16", "input:session"),
            ),
            "recognizer": SessionNode(stages=("recognizer",), inputs=consumer_inputs),
        },
        publish={"turn_detection": ("session",)},
    )
    with pytest.raises(ValueError, match=error_message):
        validate_fused_endpoint_graph(graph)


def test_profiles_keep_their_fused_and_standalone_vad_defaults() -> None:
    semantic = ConfigManager.from_file(PROFILE_PATH).config
    assert [stage.name for stage in semantic.stages].count("turn_detection") == 1
    assert "vad" not in semantic.session_nodes
    assert semantic.session_nodes["turn_detection"].inputs == [
        "input:pcm16",
        "input:session",
    ]
    assert semantic.session_nodes["asr"].inputs == [
        "turn_detection:pcm16",
        "turn_detection:session",
        "turn_detection:session_internal",
    ]
    assert "input:session" not in semantic.session_nodes["dialog"].inputs
    assert "turn_detection:session_internal" in semantic.session_nodes["dialog"].inputs
    assert semantic.session_publish["turn_detection"] == ["session"]
    assert semantic.session_ports().output is not None
    assert semantic.session_ports().output.format != PCM16
    assert semantic.stage_named("turn_detection").factory.silence_duration_ms == 160
    assert semantic.stage_named("turn_detection").factory.eou_backend == "smart_turn"
    assert semantic.stage_named("turn_detection").factory.background_margin_db == 6.0

    server = ConfigManager.from_file(SERVER_PROFILE_PATH).config
    assert "vad" in server.session_nodes
    assert "turn_detection" not in server.session_nodes
    assert server.stage_named("vad").factory.silence_duration_ms == 800
    assert server.stage_named("vad").factory.background_margin_db == 6.0


def test_fused_capabilities_and_config_round_trip() -> None:
    config = AudioSessionPipelineConfig(
        model_path="unused",
        session_nodes={
            "turn_detection": {
                "stages": [TURN_DETECTION_STAGE],
                "inputs": ["input:pcm16", "input:session"],
            }
        },
        session_publish={"turn_detection": ["session"]},
    )
    rebuilt = AudioSessionPipelineConfig.model_validate(config.model_dump())
    assert rebuilt.session_graph() == config.session_graph()
    assert capabilities_of(rebuilt.session_ports()).turn_control == (
        SERVER_VAD,
        SEMANTIC_VAD,
        None,
    )
    assert rebuilt.session_ports().output is None


def held_pause_then_end() -> list[TimedChunk]:
    node = Node([0.1, 0.99], eagerness="high")
    node.frames(0, [True] * 25)
    node.frames(800, [False] * 8)
    node.frames(1056, [True] * 4)
    node.frames(1184, [False] * 8)
    return node.outputs


@pytest.mark.asyncio
async def test_the_dialog_interrupts_on_turn_start_not_on_a_held_pause() -> None:
    boundaries = [
        chunk
        for chunk in held_pause_then_end()
        if control_type(chunk) in (SPEECH_STARTED, SPEECH_STOPPED)
    ]
    dialog = build({"kind": "dialog"})
    outputs = await drain(
        dialog,
        [
            transcript_chunk("question", True),
            text_chunk("Hello world.", 1),
            *boundaries[1:],
            boundaries[0],
        ],
    )
    assert [control_type(output) for output in outputs] == [
        TURN_QUEUED,
        TURN_STARTED,
        None,
        "interrupt",
        TURN_INTERRUPTED,
    ]


def test_the_qwen_dialog_queues_a_held_pause_as_one_turn() -> None:
    hooks = QwenInputHooks(
        max_utterance_seconds=8, max_queued_turns=2, max_utterance_frames=4
    )
    identity = SessionIdentity("dialog")
    outputs: list[TimedChunk] = []
    hooks.open(identity, OmniRequest(None))
    hooks.attach_output_stream(identity, outputs.append)
    context = SessionContext(
        session_identity=identity,
        cancelled=threading.Event(),
        emit=outputs.append,
    )
    fused_output = held_pause_then_end()
    for chunk in fused_output:
        hooks.append(chunk, StagePayload("input", OmniRequest(None), {}), context)
    expected_pcm = pcm_frames([True] * 25 + [False] * 8 + [True] * 4 + [False] * 7)
    units = [chunk for chunk in outputs if chunk.format == UNIT_FORMAT]
    assert [control_type(chunk) or chunk.format for chunk in outputs] == [
        TURN_QUEUED,
        UNIT_FORMAT,
    ]
    assert len(units) == 1
    assert units[0].payload["pcm"] == expected_pcm


class CapturingRecognizerHooks(SessionHooks):
    def __init__(self, name: str, events: Queue[object]) -> None:
        self.name = name
        self.events = events
        self.segmenters: dict[SessionIdentity, UtteranceSegmenter] = {}
        self.utterances: dict[SessionIdentity, bytearray | None] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.segmenters[session_identity] = UtteranceSegmenter()
        self.utterances[session_identity] = None

    def close(self, session_identity: SessionIdentity) -> None:
        del self.segmenters[session_identity]
        del self.utterances[session_identity]

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        event_type = control_type(chunk)
        if chunk.modality == AUDIO:
            assert isinstance(chunk.payload, bytes)
            self.events.put(
                (
                    "recognizer_delivery",
                    self.name,
                    "audio",
                    chunk.t_start_ms,
                    chunk.duration_ms,
                    chunk.payload,
                )
            )
        elif event_type in (SPEECH_STARTED, SPEECH_STOPPED):
            self.events.put(
                (
                    "recognizer_delivery",
                    self.name,
                    "control",
                    event_type,
                    chunk.t_start_ms,
                )
            )
        else:
            pass
        segmenter = self.segmenters[context.session_identity]
        actions = segmenter.step(chunk)
        if chunk.eos:
            actions.extend(segmenter.finish())
        else:
            pass
        for action in actions:
            if action == OPEN_UTTERANCE:
                self.utterances[context.session_identity] = bytearray()
            elif action == FINISH_UTTERANCE:
                utterance = self.utterances[context.session_identity]
                assert utterance is not None
                self.events.put(("recognizer_utterance", self.name, bytes(utterance)))
                self.utterances[context.session_identity] = None
            elif action == EMPTY_UTTERANCE:
                self.events.put(("recognizer_utterance", self.name, b""))
            else:
                assert isinstance(action, TimedChunk)
                utterance = self.utterances[context.session_identity]
                assert utterance is not None and isinstance(action.payload, bytes)
                utterance.extend(action.payload)
        if chunk.eos:
            self.events.put(("recognizer_complete", self.name))
        else:
            pass
        payload.data = {"accepted": True}
        return payload


class CapturingDialogHooks(QwenInputHooks):
    def __init__(self, events: Queue[object]) -> None:
        super().__init__(
            max_utterance_seconds=8,
            max_queued_turns=4,
            max_utterance_frames=4,
        )
        self.events = events

    def attach_output_stream(
        self, session_identity: SessionIdentity, emit: ChunkEmitter
    ) -> None:
        def capture(chunk: TimedChunk) -> None:
            if chunk.format == UNIT_FORMAT:
                self.events.put(
                    (
                        "dialog_unit",
                        "dialog",
                        chunk.turn,
                        chunk.payload["pcm"],
                        chunk.payload["carried_turns"],
                    )
                )
            emit(chunk)

        super().attach_output_stream(session_identity, capture)

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        payload = super().append(chunk, payload, context)
        if chunk.eos:
            self.events.put(("dialog_complete", "dialog"))
        return payload


def create_graph_turn_scheduler(name: str, events: Queue[object]) -> SessionScheduler:
    sys.modules["silero_vad"] = fake_silero_module()
    StreamingVAD.infer = deterministic_speech_probability
    events.put(("scheduler_ready", name))
    return SessionScheduler(
        TurnDetectionHooks(
            FakeEndOfTurn([0.85]),
            "high",
            VADConfig(
                prefix_padding_ms=0,
                silence_duration_ms=160,
                background_margin_db=None,
            ),
            SileroSpeechDetector,
        )
    )


def create_graph_recognizer_scheduler(
    name: str, events: Queue[object]
) -> SessionScheduler:
    return SessionScheduler(CapturingRecognizerHooks(name, events))


def create_graph_dialog_scheduler(name: str, events: Queue[object]) -> SessionScheduler:
    assert name == "dialog"
    return SessionScheduler(CapturingDialogHooks(events))


@pytest.mark.asyncio
async def test_session_graph_delivers_resumed_pcm_to_second_recognizer_and_dialog_utterance(
    tmp_path: Path,
) -> None:
    graph = SessionGraph(
        nodes={
            "turn_detection": SessionNode(
                stages=("turn_detection",),
                inputs=("input:pcm16", "input:session"),
            ),
            "recognizer": SessionNode(
                stages=("recognizer",),
                inputs=(
                    "turn_detection:pcm16",
                    "turn_detection:session",
                    "turn_detection:session_internal",
                ),
            ),
            "dialog": SessionNode(
                stages=("dialog",),
                inputs=(
                    "turn_detection:pcm16",
                    "turn_detection:session",
                    "turn_detection:session_internal",
                ),
            ),
        },
        publish={"turn_detection": ("session",)},
    )
    async with pipeline(
        tmp_path,
        names=["turn_detection", "recognizer", "dialog"],
        factories={
            "turn_detection": f"{__name__}.create_graph_turn_scheduler",
            "recognizer": f"{__name__}.create_graph_recognizer_scheduler",
            "dialog": f"{__name__}.create_graph_dialog_scheduler",
        },
    ) as (coordinator, events, _):
        coordinator.session_graph = graph
        identity = await coordinator.open_session(OmniRequest(None, {}))
        outputs = coordinator.session_outputs(identity)
        first_speech = pcm_amplitude(7000, 28 * VAD_FRAME_SAMPLES)
        silence = pcm_frames([False] * 6)
        resumed_speech = pcm_amplitude(24000, VAD_FRAME_SAMPLES + 128)
        resume_append = pcm_frames([False] * 5) + resumed_speech
        chunks = (
            audio_chunk(0, first_speech, 0),
            audio_chunk(896, silence, 1),
            audio_chunk(1088, resume_append, 2),
            audio_chunk(1288, b"", 3, eos=True),
        )
        for chunk in chunks:
            await coordinator.append_session(identity, chunk)

        received = []
        while True:
            output = await asyncio.wait_for(anext(outputs), 5)
            received.append(output)
            if output.kind == "input_done" and output.input_seq == 3:
                break
            else:
                pass
        assert [
            (item.payload["type"], item.payload["t_ms"])
            for item in received
            if item.kind == "data"
        ] == [
            (SPEECH_STARTED, 0),
            (SPEECH_STOPPED, 896),
            (SPEECH_STARTED, 1248),
            (SPEECH_STOPPED, 1280),
        ]
        assert [item.input_seq for item in received if item.kind == "input_done"] == [
            0,
            1,
            2,
            3,
        ]
        delivered_events = []
        completed_stages: set[str] = set()
        while completed_stages != {"recognizer", "dialog"}:
            event = events.get(timeout=5)
            delivered_events.append(event)
            if event[0] in ("recognizer_complete", "dialog_complete"):
                completed_stages.add(event[1])
            else:
                pass
        recognizer_pcm = [
            event[2] for event in delivered_events if event[0] == "recognizer_utterance"
        ]
        dialog_units = [
            (event[2], event[3], event[4])
            for event in delivered_events
            if event[0] == "dialog_unit"
        ]
        recognizer_delivery = [
            event
            for event in delivered_events
            if event[0] == "recognizer_delivery" and event[1] == "recognizer"
        ]
        delivery_order = [
            (
                ("audio", event[3], event[4])
                if event[2] == "audio"
                else ("control", event[3], event[4])
            )
            for event in recognizer_delivery
        ]
        append_delivery = [
            event
            for event in recognizer_delivery
            if event[2] == "audio" and event[3] >= 1088
        ]
        append_audio_spans = [
            (round(event[3] * SAMPLE_RATE_HZ / 1000), len(event[5]) // 2)
            for event in append_delivery
        ]
        assert append_audio_spans == [
            (1088 * 16, 128 * 16),
            (1216 * 16, 64 * 16),
            (1280 * 16, 128),
            (1288 * 16, 0),
        ]
        assert b"".join(event[5] for event in append_delivery) == resume_append
        causal_tail = [
            item
            for item in delivery_order
            if (item[0] == "audio" and item[1] >= 1088)
            or (
                item[0] == "control"
                and item[1] in (SPEECH_STARTED, SPEECH_STOPPED)
                and item[2] >= 896
            )
        ]
        assert causal_tail == [
            ("audio", 1088, 128),
            ("control", SPEECH_STOPPED, 896),
            ("audio", 1216, 64),
            ("control", SPEECH_STARTED, 1248),
            ("audio", 1280, 8),
            ("control", SPEECH_STOPPED, 1280),
            ("audio", 1288, 0),
        ]
        expected_first_utterance = (
            first_speech + silence + resume_append[: 128 * 16 * 2]
        )
        assert recognizer_pcm == [expected_first_utterance, resumed_speech]
        # The fake graph has no model reply feedback. The first inference unit
        # is interrupted before its reply starts; carrying it into the second
        # unit is intentional and must not be mistaken for segmentation leakage.
        assert dialog_units == [
            (1, expected_first_utterance, []),
            (2, expected_first_utterance + resumed_speech, [1]),
        ]
        await coordinator.close_session(identity)
