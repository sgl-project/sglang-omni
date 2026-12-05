# SPDX-License-Identifier: Apache-2.0
"""A Duo session's unit protocol: ASR windows, the decode that overlaps the next unit, the reference and the close."""

import io
import threading
import wave
from dataclasses import dataclass, field
from email.parser import BytesParser
from email.policy import default

import httpx
import numpy as np
import pytest
import torch
from PIL import Image

from sglang_omni.models.duo.block_spec import (
    BLOCK_MS,
    BLOCK_OUTPUT_SAMPLES,
    FRAME_MS,
    FRAMES_PER_BLOCK,
)
from sglang_omni.models.duo.intent_planner import IntentPlan
from sglang_omni.models.duo.live import (
    ASR_WINDOW_BYTES,
    AUDIO,
    RESET_REALIZATION_KV,
    VIDEO,
    LiveDuoSessionHooks,
    QwenASR,
)
from sglang_omni.models.duo.realization_session import RealizationBlock
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionContext

HEIGHT, WIDTH = 64, 32
IDENTITY = SessionIdentity("session")
UNIT_PCM = b"\1\0" * 11333


def frame_image(color: int, size: tuple[int, int] = (WIDTH, HEIGHT)) -> bytes:
    encoded = io.BytesIO()
    Image.new("RGB", size, color=(color, color, color)).save(encoded, format="PNG")
    return encoded.getvalue()


@dataclass
class FakePlanner:
    opened: list[dict[str, str]] = field(default_factory=list)
    texts: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)

    def open(self, session_id: str, description: dict[str, str]) -> None:
        self.opened.append(description)

    def append(
        self,
        session_id: str,
        frames: np.ndarray,
        user_text: str,
        block_index: int,
        cancelled: threading.Event,
    ) -> IntentPlan:
        assert len(frames) == FRAMES_PER_BLOCK and frames.shape[-1] == 3
        self.texts.append(user_text)
        return IntentPlan(
            shared_h50=torch.zeros(3, 4),
            plan_h50=torch.full((2, 4), float(block_index)),
            text=f"plan {block_index}",
            description_tokens=1,
            kv_tokens=10,
            reused_tokens=0,
            evicted_tokens=0,
            graph_replays=0,
        )

    def usage(self, session_id: str) -> tuple[int, int]:
        return 10, 100

    def close(self, session_id: str) -> None:
        self.closed.append(session_id)


@dataclass
class FakeRealization:
    blocks: list[RealizationBlock] = field(default_factory=list)
    seeds: list[tuple[int, str]] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    operations: list[str] = field(default_factory=list)
    is_commit_failing: bool = False

    def open(self, session_id: str, seed: int, sample_id: str) -> None:
        self.seeds.append((seed, sample_id))

    def commit(self, session_id: str, block: int) -> None:
        thread = threading.current_thread().name.rsplit("_", 1)[0]
        self.operations.append(f"commit {block} {thread}")
        if self.is_commit_failing:
            raise RuntimeError("rank failed")
        else:
            pass

    def append(
        self, session_id: str, block: int, conditioning: RealizationBlock
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
        self.blocks.append(conditioning)
        self.operations.append(f"append {block}")
        return torch.full((1,), float(block)), torch.zeros(1), {}

    def usage(self, session_id: str) -> tuple[int, int]:
        return 20, 200

    def close(self, session_id: str) -> None:
        self.operations.append("close")
        self.closed.append(session_id)


@dataclass
class FakeCodecs:
    references: list[torch.Tensor] = field(default_factory=list)
    release_decode: threading.Event = field(default_factory=threading.Event)
    closed: list[str] = field(default_factory=list)

    def encode_reference(self, pixels: torch.Tensor) -> torch.Tensor:
        self.references.append(pixels)
        return pixels.float().mean().reshape(1)

    def decode(
        self,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
        *,
        audio_samples: int,
        session_id: str,
    ) -> tuple[list[bytes], torch.Tensor]:
        assert self.release_decode.wait(timeout=10)
        block = int(video_latent[0])
        return (
            [bytes([block, frame]) for frame in range(FRAMES_PER_BLOCK)],
            torch.full((2, audio_samples), 2.0),
        )

    def close_stream(self, session_id: str) -> None:
        self.closed.append(session_id)


@dataclass
class FakeASR:
    windows: list[bytes] = field(default_factory=list)

    def transcribe(self, pcm16: bytes) -> str:
        self.windows.append(pcm16)
        return f"<{len(self.windows)}>"


@dataclass
class Session:
    planner: FakePlanner = field(default_factory=FakePlanner)
    realization: FakeRealization = field(default_factory=FakeRealization)
    codecs: FakeCodecs = field(default_factory=FakeCodecs)
    asr: FakeASR = field(default_factory=FakeASR)
    emitted: list[TimedChunk] = field(default_factory=list)
    cancelled: threading.Event = field(default_factory=threading.Event)
    default_reference: np.ndarray | None = field(
        default_factory=lambda: np.full((HEIGHT, WIDTH, 3), 5, dtype=np.uint8)
    )

    def __post_init__(self) -> None:
        self.codecs.release_decode.set()
        self.hooks = LiveDuoSessionHooks(
            self.planner,
            self.realization,
            self.codecs,
            self.asr,
            height=HEIGHT,
            width=WIDTH,
            max_blocks=3,
            default_reference=self.default_reference,
        )

    def open(self, **params: object) -> None:
        self.hooks.open(IDENTITY, OmniRequest(inputs=None, params=params))
        self.hooks.attach_output_stream(IDENTITY, self.emitted.append)

    def wait_for_decode(self) -> None:
        self.hooks.sessions[IDENTITY].decode.result(timeout=10)

    def append(
        self,
        block: int,
        *,
        frames: int = FRAMES_PER_BLOCK,
        pcm: bytes = UNIT_PCM,
        is_eos: bool = False,
    ) -> None:
        self.hooks.append(
            TimedChunk(
                AUDIO,
                block * BLOCK_MS,
                BLOCK_MS,
                block,
                (
                    {
                        "pcm": pcm,
                        "images": [frame_image(block + 1)] * frames,
                    }
                    if frames
                    else pcm
                ),
                format="pcm16",
                eos=is_eos,
            ),
            StagePayload(request_id="request", request=OmniRequest(None), data=None),
            SessionContext(
                session_identity=IDENTITY,
                cancelled=self.cancelled,
                emit=self.emitted.append,
            ),
        )


def test_block_media_is_emitted_when_its_decode_ends() -> None:
    session = Session()
    session.codecs.release_decode.clear()
    session.open()
    session.append(0)
    assert session.emitted == []
    session.codecs.release_decode.set()
    session.wait_for_decode()
    first_block = list(session.emitted)
    session.append(1)
    session.append(2, frames=0, pcm=b"", is_eos=True)
    session.hooks.close(IDENTITY)

    assert [chunk.modality for chunk in first_block] == [VIDEO] * FRAMES_PER_BLOCK + [
        AUDIO
    ]
    assert [chunk.payload for chunk in first_block[:-1]] == [
        bytes([0, frame]) for frame in range(FRAMES_PER_BLOCK)
    ]
    assert [chunk.t_start_ms for chunk in first_block[:3]] == [
        0,
        FRAME_MS,
        2 * FRAME_MS,
    ]
    assert first_block[-1].duration_ms == BLOCK_MS
    assert (
        first_block[-1].payload
        == np.full(2 * BLOCK_OUTPUT_SAMPLES, 32767, dtype="<i2").tobytes()
    )
    second_block = session.emitted[len(first_block) :]
    assert second_block[0].payload == bytes([1, 0])
    assert second_block[0].t_start_ms == BLOCK_MS
    assert second_block[-1].eos and second_block[-1].t_start_ms == 2 * BLOCK_MS
    assert sum(chunk.eos for chunk in session.emitted) == 1
    assert len(session.realization.blocks) == 2
    assert session.planner.closed == session.realization.closed == session.codecs.closed


def test_default_reference_is_encoded_once_and_opens_the_models_once() -> None:
    session = Session()
    session.open(description={"appearance": "a pilot"}, seed=7)
    session.append(0)
    session.append(1)
    session.hooks.close(IDENTITY)

    assert len(session.codecs.references) == 1
    assert session.codecs.references[0].shape == (HEIGHT, WIDTH, 3)
    assert int(session.codecs.references[0][0, 0, 0]) == 5
    assert session.planner.opened == [
        {
            "appearance": "a pilot",
            "environment": "a neutral room",
            "initial_pose": "facing the camera",
        }
    ]
    assert session.realization.seeds == [(7, "realtime")]
    first, second = session.realization.blocks
    assert first.reference is not None and first.shared_h50 is not None
    assert second.reference is None and second.shared_h50 is None


def test_session_without_a_reference_or_a_default_is_refused_at_open() -> None:
    session = Session(default_reference=None)
    with pytest.raises(ValueError, match="needs a reference image"):
        session.open()
    assert IDENTITY not in session.hooks.sessions
    session.open(reference_image=frame_image(200))
    session.append(0)
    assert int(session.codecs.references[0][0, 0, 0]) == 200


def test_session_reference_replaces_the_default_and_must_match_the_size() -> None:
    session = Session()
    session.open(reference_image=frame_image(200))
    session.append(0)
    assert int(session.codecs.references[0][0, 0, 0]) == 200
    session.hooks.close(IDENTITY)

    session.open(reference_image=frame_image(200, size=(WIDTH, WIDTH)))
    with pytest.raises(ValueError, match="reference must be"):
        session.append(0)
    assert IDENTITY not in session.hooks.sessions


def test_audio_is_transcribed_in_one_second_windows_and_flushed_at_the_end() -> None:
    session = Session()
    session.open()
    session.append(0)
    session.append(1)
    session.append(2, pcm=b"\2\0" * 100, is_eos=True)
    session.hooks.close(IDENTITY)

    assert session.planner.texts == ["", "<1>", "<2>"]
    stream = UNIT_PCM * 2 + b"\2\0" * 100
    assert session.asr.windows == [
        stream[:ASR_WINDOW_BYTES],
        stream[ASR_WINDOW_BYTES:],
    ]


def test_kv_reset_applies_to_the_next_block_only() -> None:
    session = Session()
    session.open()
    session.append(0)
    session.hooks.control(
        IDENTITY, TimedChunk("control", 0.0, 0.0, 1, None, RESET_REALIZATION_KV)
    )
    session.append(1)
    session.append(2)
    session.hooks.close(IDENTITY)

    assert [block.reset_kv for block in session.realization.blocks] == [
        False,
        True,
        False,
    ]


def test_unit_without_its_frames_fails_and_block_limit_ends_the_session() -> None:
    session = Session()
    session.open()
    with pytest.raises(ValueError, match="requires 17 frames"):
        session.append(0, frames=16)
    for block in range(3):
        session.append(block)
    with pytest.raises(ValueError, match="block limit"):
        session.append(3)
    assert IDENTITY not in session.hooks.sessions
    session.hooks.close(IDENTITY)


def test_next_realization_waits_for_the_previous_decode() -> None:
    session = Session()
    session.codecs.release_decode.clear()
    session.open()
    session.append(0)
    next_unit = threading.Thread(target=session.append, args=(1,))
    next_unit.start()
    next_unit.join(timeout=0.2)
    assert next_unit.is_alive()
    assert session.planner.texts == ["", "<1>"]
    assert len(session.realization.blocks) == 1
    session.codecs.release_decode.set()
    next_unit.join(timeout=10)
    assert len(session.realization.blocks) == 2
    session.hooks.close(IDENTITY)


def test_clean_commit_runs_after_the_decode_before_the_next_intent() -> None:
    session = Session()
    session.open()
    session.append(0)
    session.wait_for_decode()
    assert session.realization.operations == ["append 0", "commit 0 duo-decode"]
    session.append(1)
    session.hooks.close(IDENTITY)

    assert session.realization.operations == [
        "append 0",
        "commit 0 duo-decode",
        "append 1",
        "commit 1 duo-decode",
        "close",
    ]
    assert len(session.emitted) == 2 * (FRAMES_PER_BLOCK + 1)


def test_clean_commit_waits_for_its_turn_once_the_next_intent_started() -> None:
    session = Session()
    session.codecs.release_decode.clear()
    session.open()
    session.append(0)
    next_unit = threading.Thread(target=session.append, args=(1,), name="unit")
    next_unit.start()
    next_unit.join(timeout=0.2)
    assert next_unit.is_alive()
    assert session.realization.operations == ["append 0"]
    session.codecs.release_decode.set()
    next_unit.join(timeout=10)
    session.hooks.close(IDENTITY)

    assert session.realization.operations[:3] == [
        "append 0",
        "commit 0 unit",
        "append 1",
    ]


def test_failed_clean_commit_fails_the_next_unit() -> None:
    session = Session()
    session.realization.is_commit_failing = True
    session.open()
    session.append(0)
    assert session.hooks.sessions[IDENTITY].decode.exception(timeout=10) is not None
    with pytest.raises(RuntimeError, match="rank failed"):
        session.append(1)
    assert IDENTITY not in session.hooks.sessions
    assert session.realization.operations == [
        "append 0",
        "commit 0 duo-decode",
        "close",
    ]


def test_usage_adds_intent_and_realization_state() -> None:
    session = Session()
    usage = session.hooks.usage(IDENTITY)
    assert (usage.kv_tokens, usage.bytes) == (30, 300)


@pytest.mark.parametrize("status", [200, 503])
def test_asr_sends_the_pcm_as_wav_and_raises_service_errors(status: int) -> None:
    pcm = np.arange(16000, dtype="<i2").tobytes()

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/audio/transcriptions"
        message = BytesParser(policy=default).parsebytes(
            f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode()
            + request.read()
        )
        audio_part = next(part for part in message.iter_parts() if part.get_filename())
        with wave.open(io.BytesIO(audio_part.get_payload(decode=True))) as reader:
            assert reader.getframerate() == 16000
            assert reader.getnchannels() == 1
            assert reader.readframes(16000) == pcm
        return httpx.Response(status, json={"text": "  are you free now.  "})

    recognizer = QwenASR("http://asr.local/v1/", "duo-asr")
    recognizer.client = httpx.Client(
        base_url="http://asr.local/v1/", transport=httpx.MockTransport(handle)
    )
    if status == 200:
        assert recognizer.transcribe(pcm) == "are you free now"
    else:
        with pytest.raises(httpx.HTTPStatusError):
            recognizer.transcribe(pcm)
