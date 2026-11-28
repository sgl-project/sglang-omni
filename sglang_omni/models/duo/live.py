# SPDX-License-Identifier: Apache-2.0
"""A Duo session: each 17-frame unit runs ASR, Intent and Realization, and its Codec decode overlaps the next unit.

Ported from the Duo release (inclusionAI/Duo).
"""

import hashlib
import io
import logging
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import httpx
import numpy as np
import torch
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field

from sglang_omni.audio.wav import pcm16_wav
from sglang_omni.models.duo.block_spec import (
    BLOCK_MS,
    BLOCK_OUTPUT_SAMPLES,
    FRAME_MS,
    FRAMES_PER_BLOCK,
    INPUT_SAMPLE_RATE_HZ,
)
from sglang_omni.models.duo.intent_planner import IntentPlanner
from sglang_omni.models.duo.media import DuoCodecs
from sglang_omni.models.duo.realization_ranks import RealizationRanks
from sglang_omni.models.duo.realization_session import RealizationBlock
from sglang_omni.models.streaming_cascade.recognizers import TranscriptionResult
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.proto.session import ResourceUsage, SessionIdentity, TimedChunk
from sglang_omni.scheduling.session import SessionContext, SessionHooks

logger = logging.getLogger(__name__)

VIDEO = "video"
AUDIO = "audio"
JPEG = "jpeg"
PCM16 = "pcm16"
RESET_REALIZATION_KV = "reset_realization_kv"
PCM16_BYTES_PER_SAMPLE = 2
# Note (Junnan Li): The Duo release transcribes the user's audio in one-second windows.
ASR_WINDOW_BYTES = INPUT_SAMPLE_RATE_HZ * PCM16_BYTES_PER_SAMPLE
ASR_TIMEOUT_S = 60
REFERENCE_CACHE_ENTRIES = 2


class Description(BaseModel):
    model_config = ConfigDict(extra="forbid")

    appearance: str = "a person"
    environment: str = "a neutral room"
    initial_pose: str = "facing the camera"


class SessionSettings(BaseModel):
    """What a session fixes when it opens; with no reference image, its first camera frame is the reference."""

    model_config = ConfigDict(extra="forbid")

    description: Description = Field(default_factory=Description)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    sample_id: str = "realtime"
    reference_image: bytes | None = None


@dataclass(kw_only=True)
class DecodedBlock:
    block: int
    frames: list[bytes]
    pcm: bytes
    decode_seconds: float


@dataclass(kw_only=True)
class DuoSession:
    settings: SessionSettings
    reference: torch.Tensor | None = None
    next_block: int = 0
    is_shared_sent: bool = False
    pending_audio: bytes = b""
    should_reset_realization_kv: bool = False
    decode: Future[DecodedBlock] | None = None


class QwenASR:
    """Transcribes through the Qwen3-ASR service the pipeline starts."""

    def __init__(self, base_url: str, model_name: str) -> None:
        self.client = httpx.Client(base_url=base_url, timeout=ASR_TIMEOUT_S)
        self.model_name = model_name

    def transcribe(self, pcm16: bytes) -> str:
        response = self.client.post(
            "audio/transcriptions",
            data={"model": self.model_name, "response_format": "json"},
            files={
                "file": (
                    "audio.wav",
                    pcm16_wav(pcm16, INPUT_SAMPLE_RATE_HZ),
                    "audio/wav",
                )
            },
        )
        response.raise_for_status()
        return (
            TranscriptionResult.model_validate_json(response.content)
            .text.strip()
            .rstrip("。．.")
        )


def session_key(session_identity: SessionIdentity) -> str:
    return f"{session_identity.id}-o{session_identity.open_index}"


def decode_frame(image: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(image)) as opened:
        return np.asarray(opened.convert("RGB"), dtype=np.uint8).copy()


class LiveDuoSessionHooks(SessionHooks):
    def __init__(
        self,
        planner: IntentPlanner,
        realization: RealizationRanks,
        codecs: DuoCodecs,
        asr: QwenASR,
        *,
        height: int,
        width: int,
        max_blocks: int,
    ) -> None:
        self.planner = planner
        self.realization = realization
        self.codecs = codecs
        self.asr = asr
        self.height = height
        self.width = width
        self.max_blocks = max_blocks
        # Note (Junnan Li): Realization shares the Codec's GPUs, so a block's decode runs while the next block's ASR and Intent run and must end before its Realization starts.
        self.decode_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="duo-decode"
        )
        self.reference_cache: OrderedDict[bytes, torch.Tensor] = OrderedDict()
        self.sessions: dict[SessionIdentity, DuoSession] = {}

    def open(self, session_identity: SessionIdentity, request: OmniRequest) -> None:
        self.sessions[session_identity] = DuoSession(
            settings=SessionSettings.model_validate(request.params)
        )

    @torch.inference_mode()
    def start(
        self, session_identity: SessionIdentity, session: DuoSession, frame: np.ndarray
    ) -> None:
        """Encode the reference and open Intent and Realization, at the session's first unit."""
        if session.settings.reference_image is not None:
            reference_rgb = decode_frame(session.settings.reference_image)
        elif frame.shape != (self.height, self.width, 3):
            # Note (Junnan Li): A camera seldom has the video's size, so its first frame is cropped around the center to the video's aspect and scaled to it.
            reference_rgb = np.asarray(
                ImageOps.fit(Image.fromarray(frame), (self.width, self.height))
            )
        else:
            reference_rgb = frame
        if reference_rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"The reference must be {self.width}x{self.height}, got {reference_rgb.shape[1]}x{reference_rgb.shape[0]}"
            )
        else:
            pass
        reference_key = hashlib.sha256(reference_rgb.tobytes()).digest()
        cached_reference = self.reference_cache.pop(reference_key, None)
        if cached_reference is None:
            cached_reference = self.codecs.encode_reference(
                torch.from_numpy(reference_rgb)
            )
            if len(self.reference_cache) == REFERENCE_CACHE_ENTRIES:
                self.reference_cache.popitem(last=False)
            else:
                pass
        else:
            pass
        self.reference_cache[reference_key] = cached_reference
        session.reference = cached_reference.clone()
        session_id = session_key(session_identity)
        self.planner.open(session_id, session.settings.description.model_dump())
        self.realization.open(
            session_id, session.settings.seed, session.settings.sample_id
        )

    def emit_decoded(self, session: DuoSession, context: SessionContext) -> float:
        """Wait for the decode in progress and emit its media; the seconds waited."""
        if session.decode is None:
            return 0.0
        else:
            pass
        started = time.monotonic()
        decoded = session.decode.result()
        session.decode = None
        waited = time.monotonic() - started
        start_ms = decoded.block * BLOCK_MS
        for frame_index, frame in enumerate(decoded.frames):
            context.emit(
                TimedChunk(
                    VIDEO,
                    start_ms + frame_index * FRAME_MS,
                    FRAME_MS,
                    decoded.block,
                    frame,
                    format=JPEG,
                )
            )
        context.emit(
            TimedChunk(AUDIO, start_ms, BLOCK_MS, decoded.block, decoded.pcm, PCM16)
        )
        return waited

    def append(
        self, chunk: TimedChunk, payload: StagePayload, context: SessionContext
    ) -> StagePayload:
        session = self.sessions[context.session_identity]
        images = chunk.payload["images"] if isinstance(chunk.payload, dict) else []
        if len(images) == FRAMES_PER_BLOCK:
            try:
                payload.data = self.generate_block(
                    session, chunk.payload["pcm"], images, chunk.eos, context
                )
            except BaseException:
                self.close(context.session_identity)
                raise
        elif not chunk.eos:
            raise ValueError(
                f"Each unit requires {FRAMES_PER_BLOCK} frames, got {len(images)}"
            )
        else:
            # Note (Junnan Li): The input ended inside a block; a block without its 17 frames is not generated.
            payload.data = None
        if chunk.eos:
            self.emit_decoded(session, context)
            context.emit(
                TimedChunk(
                    AUDIO, session.next_block * BLOCK_MS, 0, chunk.seq, b"", PCM16, True
                )
            )
        else:
            pass
        return payload

    @torch.inference_mode()
    def generate_block(
        self,
        session: DuoSession,
        pcm: bytes,
        images: list[bytes],
        is_last: bool,
        context: SessionContext,
    ) -> dict[str, object]:
        session_id = session_key(context.session_identity)
        block = session.next_block
        if block >= self.max_blocks:
            raise ValueError("Duo session block limit reached")
        elif context.cancelled.is_set():
            raise RuntimeError("Duo session cancelled")
        else:
            pass
        started = time.monotonic()
        frames = np.stack([decode_frame(image) for image in images])
        if session.reference is None:
            self.start(context.session_identity, session, frames[0])
        else:
            pass
        user_text = ""
        session.pending_audio += pcm
        while len(session.pending_audio) >= ASR_WINDOW_BYTES or (
            is_last and session.pending_audio
        ):
            window = session.pending_audio[:ASR_WINDOW_BYTES]
            session.pending_audio = session.pending_audio[ASR_WINDOW_BYTES:]
            user_text += self.asr.transcribe(window)
        asr_done = time.monotonic()
        plan = self.planner.append(
            session_id, frames, user_text, block, context.cancelled
        )
        intent_done = time.monotonic()
        decode_barrier_seconds = self.emit_decoded(session, context)
        if context.cancelled.is_set():
            raise RuntimeError("Duo session cancelled")
        else:
            pass
        realization_started = time.monotonic()
        video_latent, audio_latent, realization_metrics = self.realization.append(
            session_id,
            block,
            RealizationBlock(
                plan_h50=plan.plan_h50,
                reset_kv=session.should_reset_realization_kv,
                reference=None if session.is_shared_sent else session.reference,
                shared_h50=None if session.is_shared_sent else plan.shared_h50,
                description_tokens=plan.description_tokens,
            ),
        )
        session.is_shared_sent = True
        session.should_reset_realization_kv = False
        realization_done = time.monotonic()
        session.decode = self.decode_executor.submit(
            self.decode_block, session_id, block, video_latent, audio_latent
        )
        session.next_block += 1
        metrics = {
            "block": block,
            "plan": plan.text,
            "user_text": user_text,
            "intent_kv_tokens": plan.kv_tokens,
            "intent_reused_tokens": plan.reused_tokens,
            "intent_evicted_tokens": plan.evicted_tokens,
            "intent_graph_replays": plan.graph_replays,
            "realization_kv_tokens": self.realization.usage(session_id)[0],
            "frame_decode_and_asr_seconds": asr_done - started,
            "intent_seconds": intent_done - asr_done,
            "decode_barrier_seconds": decode_barrier_seconds,
            "realization_seconds": realization_done - realization_started,
            "generate_seconds": realization_done - started,
            "realization": realization_metrics,
        }
        logger.info("Duo block: %s", metrics)
        return {"block": block, "plan": plan.text, "user_text": user_text}

    @torch.inference_mode()
    def decode_block(
        self,
        session_id: str,
        block: int,
        video_latent: torch.Tensor,
        audio_latent: torch.Tensor,
    ) -> DecodedBlock:
        started = time.monotonic()
        frames, wave = self.codecs.decode(
            video_latent,
            audio_latent,
            audio_samples=BLOCK_OUTPUT_SAMPLES,
            session_id=session_id,
        )
        samples = wave.transpose(0, 1).contiguous().numpy()
        decoded = DecodedBlock(
            block=block,
            frames=frames,
            pcm=(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes(),
            decode_seconds=time.monotonic() - started,
        )
        logger.info("Duo block %d decoded in %.3f s", block, decoded.decode_seconds)
        return decoded

    def control(self, session_identity: SessionIdentity, event: TimedChunk) -> None:
        if event.format == RESET_REALIZATION_KV:
            self.sessions[session_identity].should_reset_realization_kv = True
        else:
            pass

    def close(self, session_identity: SessionIdentity) -> None:
        session = self.sessions.pop(session_identity, None)
        if session is None:
            return
        else:
            pass
        if session.decode is not None:
            # Note (Junnan Li): The Codec stream closes only after the decode that uses it ends; its failure already failed the session.
            session.decode.exception()
        else:
            pass
        if session.reference is not None:
            session_id = session_key(session_identity)
            self.codecs.close_stream(session_id)
            self.planner.close(session_id)
            self.realization.close(session_id)
        else:
            pass

    def usage(self, session_identity: SessionIdentity) -> ResourceUsage:
        session_id = session_key(session_identity)
        intent_tokens, intent_bytes = self.planner.usage(session_id)
        realization_tokens, realization_bytes = self.realization.usage(session_id)
        return ResourceUsage(
            kv_tokens=intent_tokens + realization_tokens,
            bytes=intent_bytes + realization_bytes,
        )
