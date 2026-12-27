"""Code2Wav scheduler: streaming vocoder with inbox/outbox interface.

Receives codec code chunks via inbox (stream_chunk), takes every queued chunk before
it decodes, then decodes the ready windows of one length in one replay.
"""

from __future__ import annotations

import asyncio
import gc
import itertools
import json
import logging
import queue
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from threading import Lock
from typing import TypedDict

import numpy as np
import torch
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCode2Wav,
)

from sglang_omni.models.qwen3_omni.components.code2wav import (
    Qwen3OmniCode2Wav,
    Qwen3OmniIncrementalCodec,
)
from sglang_omni.models.qwen3_omni.components.code2wav_cuda_graph import (
    Code2WavCudaGraphRunner,
    Code2WavRunResult,
    GraphKey,
    GraphKeyStats,
)
from sglang_omni.models.qwen3_omni.components.codec_state_pool import (
    CodecStatePool,
    CodecStateSpec,
)
from sglang_omni.models.qwen3_omni.payload_types import NO_SPEECH, UNIT_FORMAT
from sglang_omni.platforms import current_platform
from sglang_omni.profiler.event_recorder import emit as _emit_event
from sglang_omni.profiler.event_recorder import get_recorder as _get_event_recorder
from sglang_omni.proto import StagePayload
from sglang_omni.proto.session import SessionIdentity, find_session_operation
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.streaming_vocoder import (
    StreamingVocoderBase,
    vocoder_decode_stream_priority,
)
from sglang_omni.utils.audio_payload import audio_waveform_payload
from sglang_omni.utils.cuda_staging import PinnedTransferSlot
from sglang_omni.utils.device import device_guard, resolve_concrete_device
from sglang_omni.utils.snake_beta import fuse_vocoder_decoder

logger = logging.getLogger(__name__)


class IngestProfile(TypedDict):
    run_id: str | None
    messages: int
    accepted_frames: int
    ingest_host_ns: int
    eos_check_host_ns: int
    eos_checks: int
    started_with_frames: int
    ready_emitted: bool


class ExecutionMetadata(TypedDict):
    execution_mode: str
    graph_key: GraphKeyStats | None
    fallback_reason: str | None


def execution_metadata(result: Code2WavRunResult) -> ExecutionMetadata:
    return {
        "execution_mode": str(result.execution_mode),
        "graph_key": None if result.key is None else result.key.stats(),
        "fallback_reason": (
            None if result.fallback_reason is None else str(result.fallback_reason)
        ),
    }


def serial_window_frames(
    stream_chunk_size: int, left_context_size: int, initial_chunk_frames: int = 0
) -> tuple[int, ...]:
    """Window lengths the serial walk actually visits, in visit order.

    Each decode advances by one chunk while its context grows to the
    configured cap. A configured initial_chunk_frames makes the first
    decode advance by less than a chunk, which offsets every window until the
    context saturates, so the walk is replayed here rather than assumed: keys
    derived from the wrong offset miss on exactly the windows that carry
    time-to-first-audio, and a missed key runs eager.
    """
    initial = min(max(int(initial_chunk_frames), 0), stream_chunk_size)
    steady = left_context_size + stream_chunk_size
    frames: list[int] = []
    seen: set[int] = set()
    emitted = 0
    for _ in range(left_context_size + 2):
        step = initial if emitted == 0 and initial else stream_chunk_size
        window = min(left_context_size, emitted) + step
        if window not in seen:
            seen.add(window)
            frames.append(window)
        else:
            pass
        emitted += step
        if window == steady:
            break
        else:
            pass
    return tuple(frames)


def window_graph_keys(
    stream_chunk_size: int,
    left_context_size: int,
    max_replay_rows: int,
    initial_chunk_frames: int = 0,
) -> tuple[GraphKey, ...]:
    """Every window length the walk visits, at every row count up to max_replay_rows."""
    return tuple(
        GraphKey(batch_size=rows, frames=frames)
        for rows in range(1, max_replay_rows + 1)
        for frames in serial_window_frames(
            stream_chunk_size, left_context_size, initial_chunk_frames
        )
    )


def incremental_graph_keys(
    stream_chunk_size: int, max_replay_rows: int, initial_chunk_frames: int = 0
) -> tuple[GraphKey, ...]:
    """The new frames of a stream's first window and of its later ones, decoded from codec
    state slots, at every row count up to max_replay_rows."""
    first_frames = (
        min(max(int(initial_chunk_frames), 0), stream_chunk_size) or stream_chunk_size
    )
    return tuple(
        key
        for rows in range(1, max_replay_rows + 1)
        for key in (
            GraphKey(batch_size=rows, frames=first_frames, decode="first"),
            GraphKey(batch_size=rows, frames=stream_chunk_size, decode="next"),
        )
    )


def load_code2wav_model(
    model_path: str, *, device: str = "cuda", dtype: str | None = None
) -> Qwen3OmniCode2Wav:
    """Load Code2Wav model from HF checkpoint."""
    from transformers import AutoConfig

    from sglang_omni.models.weight_loader import load_module, resolve_dtype

    torch_dtype = resolve_dtype(dtype)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    code2wav_config = config.code2wav_config
    model = Qwen3OmniCode2Wav._from_config(code2wav_config)  # noqa: leading-underscore
    model = load_module(
        model,
        model_path,
        prefix="code2wav.",
        dtype=torch_dtype,
        device=device,
        strict=False,
    )
    if current_platform.is_cuda() and torch.device(device).type == "cuda":
        model.use_channels_last()
        if model.dtype in (torch.bfloat16, torch.float16):
            # note (ratish): a slot decode rotates each frame at its position in the stream,
            # which the talker's context bounds, not the code2wav config.
            model.use_fused_transformer(
                current_platform.get_joint_rope_inplace_kernel(),
                max_positions=int(
                    config.talker_config.text_config.max_position_embeddings
                ),
            )
        else:
            pass
    else:
        pass
    return model.eval()


@dataclass
class PendingWindow:
    """Depth-2 pipeline slot reference held by a stream state.

    The sample count is recorded at launch so the flush never has to read a
    shape back from the device.
    """

    slot: PinnedTransferSlot
    samples: int
    launch_index: int


@dataclass
class RetiredChunks:
    """A dropped request's codec chunks, held until the event recorded after
    their last queued window read completes; freeing them earlier would let the
    producer reuse memory a window is still reading."""

    event: torch.cuda.Event
    chunks: list[torch.Tensor]


@dataclass
class Code2WavStreamState:
    chunks: list[torch.Tensor] = field(default_factory=list)
    emitted: int = 0
    audio_parts: list[np.ndarray] = field(default_factory=list)
    stream_enabled: bool | None = None
    ready_since: float | None = None
    checked: int = 0
    pending: PendingWindow | None = None
    codes_ready_event: torch.Event | None = None
    codec_slot: int | None = None
    is_stateless: bool = False
    _critical_ingest_profile: IngestProfile | None = None
    released_frames: int = 0

    @property
    def next_frame_index(self) -> int:
        """Index of the first undecoded frame in the retained list."""
        return self.emitted - self.released_frames


class Code2WavScheduler(StreamingVocoderBase[Code2WavStreamState, "list[int]"]):
    """Streaming vocoder scheduler. Same inbox/outbox interface as OmniScheduler."""

    MAX_PINNED_SLOTS = 32
    AUDIO_READY_BUDGET_SECONDS = 0.080
    OPEN_WAIT_BUDGET_SECONDS = 0.100
    INBOX_ITERATIONS_PER_AUDIO_STEP = 16
    OPEN_BATCH_BUDGET = 2

    def __init__(
        self,
        model: Qwen3OmniMoeCode2Wav,
        device: str,
        stream_chunk_size: int = 10,
        left_context_size: int = 25,
        sample_rate: int = 24000,
        codec_eos_token_id: int = 2150,
        initial_codec_chunk_frames: int = 0,
        max_replay_rows: int = 8,
        enable_output_overlap: bool = True,
        enable_cuda_graph: bool = False,
        cuda_graph_runner: Code2WavCudaGraphRunner | None = None,
        decode_stream: torch.Stream | None = None,
        incremental_codec: Qwen3OmniIncrementalCodec | None = None,
        codec_pool: CodecStatePool | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.decode_stream = decode_stream
        self.incremental_codec = incremental_codec
        self.codec_pool = codec_pool
        self.stream_chunk_size = max(int(stream_chunk_size), 1)
        self.left_context_size = max(int(left_context_size), 0)
        self.codec_eos_token_id = codec_eos_token_id
        self.total_upsample = int(model.total_upsample)
        self.cuda_graph_runner = cuda_graph_runner if bool(enable_cuda_graph) else None
        super().__init__(
            None,
            sample_rate=sample_rate,
            stream_source_hint="Qwen3-Omni code2wav",
            reply_unit_format=UNIT_FORMAT,
        )
        self.initial_codec_chunk_frames = min(
            max(int(initial_codec_chunk_frames), 0), int(stream_chunk_size)
        )
        self.max_replay_rows = max(int(max_replay_rows), 1)
        self.enable_output_overlap = bool(enable_output_overlap)
        self.eos_lazy_scan = self.enable_output_overlap
        self.pipeline_active = self.eos_lazy_scan and self.device.type == "cuda"
        self.default_slot_samples = self.stream_chunk_size * self.total_upsample
        self.pinned_free: list[PinnedTransferSlot] = []
        self.pinned_created = 0
        self.window_launch_count = 0
        self.pinned_retired: list[PinnedTransferSlot] = []
        self.pinned_quarantined: list[PinnedTransferSlot] = []
        self.retired_chunks: list[RetiredChunks] = []
        self.max_pinned_slots = self.MAX_PINNED_SLOTS + self.max_replay_rows
        self.open_inbox: deque[
            tuple[IncomingMessage, SessionIdentity | None, float]
        ] = deque()
        self.open_inbox_lock = Lock()
        self.open_wakeup_pending = False
        self.queued_opens: dict[SessionIdentity, int] = {}
        self.pending_finalizations: dict[str, float] = {}
        self.inbox_iterations = 0
        self.prefer_finalization = True
        self.prefer_open = True

    def on_serving_start(self) -> None:
        """Every device op of the serving thread runs on the decode stream."""
        if self.decode_stream is not None:
            torch.get_device_module(self.device).set_stream(self.decode_stream)
        else:
            pass

    def wait_codes_ready(self, state: Code2WavStreamState) -> None:
        """Order the decode stream after the producer of the request's newest chunk."""
        if self.decode_stream is None:
            pass
        elif state.codes_ready_event is None:
            # note (ratish): a chunk from another process is made ready on the
            # receiving thread's default stream.
            self.decode_stream.wait_stream(
                torch.get_device_module(self.device).default_stream(self.device)
            )
        else:
            self.decode_stream.wait_event(state.codes_ready_event)

    def claim_codec_slot(self, request_id: str, state: Code2WavStreamState) -> None:
        """Give a stream a codec state slot with its first codes, or leave it stateless for
        life when none is free; a first decode reads no slot state, so none is zeroed.
        """
        if (
            self.codec_pool is None
            or state.codec_slot is not None
            or state.is_stateless
        ):
            return
        else:
            pass
        state.codec_slot = self.codec_pool.acquire()
        if state.codec_slot is None:
            state.is_stateless = True
            logger.warning(
                f"code2wav codec state pool is full ({self.codec_pool.num_slots} slots); "
                f"{request_id} decodes with left context"
            )
        else:
            pass

    def release_codec_slot(self, state: Code2WavStreamState) -> None:
        """Return the stream's slot, whichever thread releases it: its decodes are already
        queued under state_lock on the one stream every later decode of the slot runs on.
        """
        if state.codec_slot is None:
            return
        else:
            pass
        self.codec_pool.release(state.codec_slot)
        state.codec_slot = None

    def decode_incremental(
        self, codes: torch.Tensor, slots: list[int], *, first_decode: bool
    ) -> tuple[torch.Tensor, ExecutionMetadata]:
        """Decode each row's new codes from its slot's state and store the advanced state."""
        with torch.no_grad():
            if self.cuda_graph_runner is not None:
                result = self.cuda_graph_runner.run_slots(
                    codes, slots, first_decode=first_decode
                )
            else:
                result = Code2WavRunResult(
                    output=self.incremental_codec.decode_slots(
                        codes,
                        self.codec_pool,
                        self.codec_pool.stage_index(slots),
                        first_decode=first_decode,
                    ),
                    execution_mode="eager",
                    key=None,
                    fallback_reason=None,
                )
        return (result.output, execution_metadata(result))

    def is_streaming_payload(self, payload: StagePayload) -> bool:
        del payload
        return True

    def create_stream_state(self, request_id: str) -> Code2WavStreamState:
        del request_id
        return Code2WavStreamState()

    def latch_stream_contract(
        self,
        request_id: str,
        state: Code2WavStreamState,
        source: StagePayload | Mapping[str, object],
        *,
        origin: str,
    ) -> None:
        del request_id
        if origin != "stream metadata":
            return
        else:
            pass
        state.codes_ready_event = source.get("codes_ready_event")
        if state.stream_enabled is None:
            state.stream_enabled = bool(source["stream"])
        else:
            pass

    def validate_chunk(
        self, request_id: str, state: Code2WavStreamState, codes: torch.Tensor
    ) -> torch.Tensor:
        del request_id, state
        return codes.to(device=self.device, dtype=torch.long)

    def ingest(
        self, request_id: str, state: Code2WavStreamState, codes: torch.Tensor
    ) -> None:
        self.claim_codec_slot(request_id, state)
        profile = None
        if _get_event_recorder().is_active():
            profile = self.start_ingest_profile(state)
        else:
            pass
        if codes.ndim == 2:
            state.chunks.extend(codes.unbind(0))
            state.checked = len(state.chunks)
        elif self.eos_lazy_scan:
            state.chunks.append(codes)
        elif codes.ndim >= 1:
            self.wait_codes_ready(state)
            if profile is None:
                is_eos = codes[0].item() == self.codec_eos_token_id
            else:
                eos_start_ns = time.perf_counter_ns()
                is_eos = codes[0].item() == self.codec_eos_token_id
                profile[0]["eos_check_host_ns"] += time.perf_counter_ns() - eos_start_ns
                profile[0]["eos_checks"] += 1
            if not is_eos:
                state.chunks.append(codes)
            else:
                pass
        else:
            state.chunks.append(codes)
        if state.ready_since is None and self.ready(state) >= self.window_new_frames(
            state
        ):
            state.ready_since = time.monotonic()
        else:
            pass
        if profile is not None:
            self.finish_ingest_profile(request_id, state, profile)
        else:
            pass

    def start_ingest_profile(
        self, state: Code2WavStreamState
    ) -> tuple[IngestProfile, int, int, int] | None:
        """Called only with event recording active; stop timing after first readiness."""
        if state.emitted > 0:
            return None
        else:
            pass
        run_id = _get_event_recorder().active_run_id()
        profile: IngestProfile | None = (
            state._critical_ingest_profile
        )  # noqa: leading-underscore
        if profile is None or profile["run_id"] != run_id:
            profile = {
                "run_id": run_id,
                "messages": 0,
                "accepted_frames": 0,
                "ingest_host_ns": 0,
                "eos_check_host_ns": 0,
                "eos_checks": 0,
                "started_with_frames": len(state.chunks),
                "ready_emitted": False,
            }
            state._critical_ingest_profile = profile  # noqa: leading-underscore
        else:
            pass
        if profile["ready_emitted"]:
            return None
        else:
            pass
        return (profile, time.time_ns(), time.perf_counter_ns(), len(state.chunks))

    def finish_ingest_profile(
        self,
        request_id: str,
        state: Code2WavStreamState,
        context: tuple[IngestProfile, int, int, int],
    ) -> None:
        profile, start_wall_ns, start_ns, before_frames = context
        profile["messages"] += 1
        profile["accepted_frames"] += len(state.chunks) - before_frames
        profile["ingest_host_ns"] += time.perf_counter_ns() - start_ns
        threshold = self.window_new_frames(state)
        first_ingest = profile["messages"] == 1
        ready = self.ready(state) >= threshold
        if not (first_ingest or ready):
            return
        else:
            pass
        metadata = {
            key: profile[key]
            for key in (
                "messages",
                "accepted_frames",
                "ingest_host_ns",
                "eos_check_host_ns",
                "eos_checks",
                "started_with_frames",
            )
        }
        metadata.update(
            ready_frames=self.ready(state),
            threshold_frames=threshold,
            eos_scan_deferred=self.eos_lazy_scan,
            inbox_depth=self.inbox.qsize(),
            pending_message_depth=len(self.pending_messages),
            active_request_count=len(self.stream_states),
        )
        if first_ingest:
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="code2wav_first_ingest",
                timestamp_ns=start_wall_ns,
                metadata=metadata,
            )
        else:
            pass
        if ready:
            profile["ready_emitted"] = True
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="code2wav_first_window_ready",
                metadata=metadata,
            )
        else:
            pass

    def window_new_frames(self, state: Code2WavStreamState) -> int:
        """Frames the stream's next threshold window decodes past its left context."""
        if state.emitted == 0 and self.initial_codec_chunk_frames:
            return self.initial_codec_chunk_frames
        else:
            return self.stream_chunk_size

    def window_ready(self, state: Code2WavStreamState) -> bool:
        new_frames = self.window_new_frames(state)
        if (
            self.eos_lazy_scan
            and state.checked < len(state.chunks)
            and self.ready(state) >= new_frames
        ):
            self.scan_unchecked(state)
        else:
            pass
        return self.ready(state) >= new_frames

    def scan_unchecked(self, state: Code2WavStreamState) -> None:
        """Batched EOS scan over frames staged by the lazy-ingest path.

        Replays the eager per-frame check exactly: every staged frame whose
        leading code equals the codec EOS id is dropped and every other frame
        keeps its arrival order (0-dim frames bypass the check, as in the
        eager path). One host sync per scan instead of one per frame.

        The producer emits 1-D [num_quantizers] frames; any other rank
        falls back to the per-frame path rather than stacking into a nested
        truthy list that would silently drop malformed chunks.
        """
        chunks = state.chunks
        start = state.checked
        if start >= len(chunks):
            return
        else:
            pass
        unchecked = chunks[start:]
        self.wait_codes_ready(state)
        if all((codes.ndim == 1 for codes in unchecked)):
            heads = torch.stack([codes[0] for codes in unchecked])
            is_eos = (heads == self.codec_eos_token_id).tolist()
        else:
            is_eos = [
                codes.ndim >= 1 and codes[0].item() == self.codec_eos_token_id
                for codes in unchecked
            ]
        if any(is_eos):
            chunks[start:] = [codes for codes, eos in zip(unchecked, is_eos) if not eos]
        else:
            pass
        state.checked = len(chunks)

    def decode_delta(
        self, request_id: str, state: Code2WavStreamState, *, is_final: bool
    ) -> torch.Tensor | None:
        """The frames a finished stream has left, as one window decoded alone."""
        del is_final
        if self.eos_lazy_scan:
            self.scan_unchecked(state)
        else:
            pass
        start, end = state.next_frame_index, len(state.chunks)
        if start >= end:
            self.release_codec_slot(state)
            return None
        else:
            pass
        context = self.context_frames(state)
        profile_metadata = self.window_profile(
            state, "stream_done", end - start, rows=1
        )
        if profile_metadata is not None:
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="code2wav_decode_start",
                metadata=profile_metadata,
            )
        else:
            pass
        self.wait_codes_ready(state)
        window = torch.stack(state.chunks[start - context : end], dim=0)
        codes = window.transpose(0, 1).unsqueeze(0)
        if state.codec_slot is not None and state.emitted > 0:
            wav, execution_metadata = self.decode_incremental(
                codes, [state.codec_slot], first_decode=False
            )
        else:
            # note (ratish): a stream that ends before its first window holds no slot state.
            wav, execution_metadata = self.forward_codes(codes, graph_eligible=True)
        self.release_codec_slot(state)
        wav = wav[..., -(end - start) * self.total_upsample :]
        audio = wav.reshape(-1).detach().cpu().float().numpy().copy()
        if profile_metadata is not None:
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="code2wav_decode_end",
                metadata={
                    **profile_metadata,
                    "audio_samples": int(audio.shape[0]),
                    **execution_metadata,
                    **self.overlap_profile(False, 0),
                },
            )
        else:
            pass
        state.emitted += end - start
        state.ready_since = None
        return self.keep_audio(request_id, state, audio)

    def window_profile(
        self, state: Code2WavStreamState, trigger: str, new_frames: int, *, rows: int
    ) -> dict[str, str | int] | None:
        """Request profiler metadata of one window, None while no profile runs."""
        if not _get_event_recorder().is_active():
            return None
        else:
            pass
        context = self.context_frames(state)
        return {
            "trigger": trigger,
            "start_frame": state.emitted,
            "end_frame": state.emitted + new_frames,
            "new_frames": new_frames,
            "context_frames": context,
            "window_frames": new_frames + context,
            "rows": rows,
            "active_request_count": len(self.stream_states),
            "threshold_ready_request_count": sum(
                self.ready(other) >= self.window_new_frames(other)
                for _, other in self.stream_state_items()
            ),
            "inbox_depth": self.inbox.qsize(),
            "pending_message_depth": len(self.pending_messages),
        }

    def overlap_profile(self, pipelined: bool, wait_ns: int) -> dict[str, bool | int]:
        """Output overlap's end-event keys: whether the window copies asynchronously, and the
        wait for the request's previous window; none while overlap is off."""
        if self.pipeline_active:
            return {"pipelined": pipelined, "d2h_wait_ns": wait_ns}
        else:
            return {}

    def decode_windows(
        self, participants: list[tuple[str, Code2WavStreamState]]
    ) -> list[OutgoingMessage]:
        """Decode one threshold window of every participant, all of one length, in one replay.

        First windows reach the host at once; later ones copy into a pinned slot each and leave when
        their copy completes, after the request's previous window.
        """
        new_frames = self.window_new_frames(participants[0][1])
        profiles = [
            self.window_profile(state, "threshold", new_frames, rows=len(participants))
            for _, state in participants
        ]
        rows = []
        for (request_id, state), profile_metadata in zip(participants, profiles):
            if profile_metadata is not None:
                _emit_event(
                    request_id=request_id,
                    stage=None,
                    event_name="code2wav_decode_start",
                    metadata=profile_metadata,
                )
            else:
                pass
            start = state.next_frame_index
            context = self.context_frames(state)
            self.wait_codes_ready(state)
            rows.append(
                torch.stack(state.chunks[start - context : start + new_frames], dim=1)
            )
        anchor_state = participants[0][1]
        if anchor_state.codec_slot is None:
            wav, execution_metadata = self.forward_codes(
                torch.stack(rows, dim=0), graph_eligible=True
            )
        else:
            wav, execution_metadata = self.decode_incremental(
                torch.stack(rows, dim=0),
                [state.codec_slot for _, state in participants],
                first_decode=anchor_state.emitted == 0,
            )
        wav = wav[..., -new_frames * self.total_upsample :].reshape(
            len(participants), -1
        )
        pipelined = self.pipeline_active and participants[0][1].emitted > 0
        if pipelined:
            host_rows = None
            device_rows = wav.to(torch.float32)
        else:
            host_rows = wav.detach().cpu().float().numpy()
            device_rows = None
        messages: list[OutgoingMessage] = []
        for row, ((request_id, state), profile_metadata) in enumerate(
            zip(participants, profiles)
        ):
            state.emitted += new_frames
            state.ready_since = None
            wait_ns = 0
            if host_rows is None:
                waveforms, wait_ns = self.stage_window(
                    request_id, state, device_rows[row]
                )
                if profile_metadata is not None and state.pending is not None:
                    _emit_event(
                        request_id=request_id,
                        stage=None,
                        event_name="code2wav_decode_launched",
                        metadata={
                            **execution_metadata,
                            "window_frames": profile_metadata["window_frames"],
                            "new_frames": new_frames,
                            "rows": len(participants),
                        },
                    )
                else:
                    pass
            else:
                waveforms = [self.keep_audio(request_id, state, host_rows[row].copy())]
            # note (shichangs): A pending copy still owns the entire window read on the decode stream.
            pending_frames = new_frames if state.pending is not None else 0
            release_frames = (
                state.next_frame_index - self.context_frames(state) - pending_frames
            )
            # note (shichangs): Avoid shifting a large backlog on every window.
            if release_frames > 0 and release_frames >= self.ready(state):
                del state.chunks[:release_frames]
                state.released_frames += release_frames
                state.checked = max(0, state.checked - release_frames)
            else:
                pass
            for waveform in waveforms:
                if waveform is not None:
                    self.mark_stream_emitted(request_id)
                    messages.append(self.stream_chunk_message(request_id, waveform))
                else:
                    pass
            if profile_metadata is not None:
                _emit_event(
                    request_id=request_id,
                    stage=None,
                    event_name="code2wav_decode_end",
                    metadata={
                        **profile_metadata,
                        "audio_samples": int(wav.shape[1]),
                        **execution_metadata,
                        **self.overlap_profile(
                            pipelined and state.pending is not None, wait_ns
                        ),
                    },
                )
            else:
                pass
        return messages

    def stage_window(
        self, request_id: str, state: Code2WavStreamState, waveform: torch.Tensor
    ) -> tuple[list[torch.Tensor | None], int]:
        """Copy one decoded window toward the host through a pinned slot.

        Returns the waveforms to send now, in order (the request's previous window, then this one
        when no slot is free and it copied at once), and the wait for the previous window's copy.
        """
        samples = int(waveform.numel())
        ready: list[torch.Tensor | None] = []
        wait_ns = 0
        slot = self.acquire_slot(samples)
        if slot is None and state.pending is not None:
            wait_ns, previous = self.flush_pending(request_id, state)
            ready.append(previous)
            slot = self.acquire_slot(samples)
        else:
            pass
        if slot is None:
            audio = waveform.detach().cpu().numpy().copy()
            ready.append(self.keep_audio(request_id, state, audio))
            return (ready, wait_ns)
        else:
            pass
        event_recorded = False
        try:
            slot.view(samples).copy_(waveform, non_blocking=True)
            slot.record(torch.cuda.current_stream(self.device))
            event_recorded = True
            if state.pending is not None:
                wait_ns, previous = self.flush_pending(request_id, state)
                ready.append(previous)
            else:
                pass
        except Exception:
            if event_recorded:
                self.retire_slot(slot)
            else:
                self.quarantine_slot(slot)
            raise
        self.window_launch_count += 1
        state.pending = PendingWindow(
            slot=slot, samples=samples, launch_index=self.window_launch_count
        )
        return (ready, wait_ns)

    def keep_audio(
        self, request_id: str, state: Code2WavStreamState, audio: np.ndarray
    ) -> torch.Tensor | None:
        """Add a window's audio to its request; returns the waveform to stream, if it streams."""
        if audio.size == 0:
            return None
        else:
            pass
        if not state.audio_parts:
            _emit_event(
                request_id=request_id,
                stage=None,
                event_name="code2wav_first_audio",
                metadata={"samples": int(audio.shape[0])},
            )
        else:
            pass
        state.audio_parts.append(audio)
        if not state.stream_enabled:
            return None
        else:
            pass
        return torch.from_numpy(audio)

    def decode_and_emit(
        self, request_id: str, state: Code2WavStreamState
    ) -> list[OutgoingMessage]:
        """A chunk only sends its request's finished window; windows decode in the ready steps."""
        pending = state.pending
        if pending is not None and pending.slot.query():
            _, waveform = self.flush_pending(request_id, state)
            if waveform is not None:
                self.mark_stream_emitted(request_id)
                return [self.stream_chunk_message(request_id, waveform)]
            else:
                pass
        else:
            pass
        return []

    def flush_pending(
        self, request_id: str, state: Code2WavStreamState
    ) -> tuple[int, torch.Tensor | None]:
        """Materialize the pending window: wait for its D2H copy, append the
        audio, and return (wait_ns, waveform-or-None). The slot returns to the
        pool only after the audio is copied into owned memory."""
        pending = state.pending
        if pending is None:
            return (0, None)
        else:
            pass
        slot = pending.slot
        wait_start = time.monotonic_ns()
        # note (ratish): synchronize() drops the GIL even for a finished copy, and in
        # the talker's process the talker thread can then hold it for a switch interval.
        if not slot.query():
            slot.synchronize()
        else:
            pass
        wait_ns = time.monotonic_ns() - wait_start
        audio = slot.view(pending.samples).numpy().copy()
        state.pending = None
        self.release_slot(slot)
        return (wait_ns, self.keep_audio(request_id, state, audio))

    def acquire_slot(self, samples: int) -> PinnedTransferSlot | None:
        self.reap_retired()
        if self.pinned_free:
            slot = self.pinned_free.pop()
            try:
                slot.ensure_capacity(samples)
            except Exception:
                self.release_slot(slot)
                raise
            return slot
        else:
            pass
        if self.pinned_created < self.max_pinned_slots:
            slot = PinnedTransferSlot(
                self.device,
                torch.float32,
                initial_capacity=max(samples, self.default_slot_samples),
                blocking=True,
            )
            self.pinned_created += 1
            return slot
        else:
            pass
        return None

    def release_slot(self, slot: PinnedTransferSlot) -> None:
        self.pinned_free.append(slot)

    def retire_slot(self, slot: PinnedTransferSlot) -> None:
        self.pinned_retired.append(slot)

    def quarantine_slot(self, slot: PinnedTransferSlot) -> None:
        self.pinned_quarantined.append(slot)
        self.pipeline_active = False

    def reap_retired(self) -> None:
        """Non-blockingly return completed retired slots to the free pool and
        drop retired chunks the device has finished reading.

        Callers hold state_lock. An event-query error leaves the buffer owned
        by the scheduler but permanently unavailable for reuse.
        """
        self.retired_chunks = [
            held for held in self.retired_chunks if not held.event.query()
        ]
        if not self.pinned_retired:
            return
        else:
            pass
        still_retired: list[PinnedTransferSlot] = []
        for slot in self.pinned_retired:
            try:
                complete = slot.query()
            except Exception:
                logger.exception("code2wav failed to query a retired D2H copy")
                self.quarantine_slot(slot)
                continue
            if complete:
                self.release_slot(slot)
            else:
                still_retired.append(slot)
        self.pinned_retired = still_retired

    def final_result_data(
        self, request_id: str, payload: StagePayload, state: Code2WavStreamState
    ) -> dict[str, bytes | list[int] | str | int]:
        if not state.audio_parts and NO_SPEECH not in payload.data:
            raise RuntimeError(f"code2wav produced no audio for {request_id!r}")
        else:
            pass
        if state.stream_enabled:
            return {"modality": "audio", "sample_rate": self.sample_rate}
        elif not state.audio_parts:
            full = np.zeros(0, dtype=np.float32)
        else:
            full = np.concatenate(state.audio_parts).astype(np.float32, copy=False)
        return audio_waveform_payload(
            full,
            sample_rate=self.sample_rate,
            modality="audio",
            source_hint="Qwen3-Omni code2wav",
        )

    def forward_codes(
        self, codes: torch.Tensor, *, graph_eligible: bool = False
    ) -> tuple[torch.Tensor, ExecutionMetadata]:
        with torch.no_grad():
            if self.device.type != "cpu":
                torch.get_device_module(self.device).set_device(self.device)
            else:
                pass
            if self.cuda_graph_runner is None:
                result = Code2WavRunResult(
                    output=self.model(codes),
                    execution_mode="eager",
                    key=None,
                    fallback_reason=None,
                )
            else:
                result = self.cuda_graph_runner.run(codes, eligible=graph_eligible)
        return (result.output, execution_metadata(result))

    def next_message(self) -> IncomingMessage | None:
        with self.state_lock:
            self.reap_retired()
            failed = self.emit_completed_windows()
            pending_windows = self.streaming_pending_windows()
            earliest_window = pending_windows[0] if pending_windows else None
        for request_id in failed:
            self.cleanup_aborted_request(request_id)
        if self.pending_messages:
            return self.pending_messages.popleft()
        else:
            pass
        if self.inbox.empty() and self.open_inbox:
            return None
        else:
            pass
        if earliest_window is not None and self.inbox.empty():
            # note (ratish): with nothing queued, sleep on the launched window rather
            # than hold its audio until the stream's next codes; the next pass sends it.
            request_id, pending = earliest_window
            try:
                pending.slot.synchronize()
            except Exception as exc:
                logger.exception(f"Qwen3-Omni code2wav failed waiting on {request_id}")
                self.emit_error(request_id, exc)
                self.abort(request_id)
            return None
        else:
            pass
        try:
            message = self.inbox.get(timeout=0.1)
        except queue.Empty:
            return None
        if self.consume_wakeup(message):
            return None
        else:
            return message

    def get_batch_message(self, *, timeout: float = 0.0) -> IncomingMessage:
        message = super().get_batch_message(timeout=timeout)
        while self.consume_wakeup(message):
            # Do not wait for more batch items when there is control work.
            message = super().get_batch_message()
        return message

    def consume_wakeup(self, message: IncomingMessage) -> bool:
        if message.type != "wakeup":
            return False
        else:
            with self.open_inbox_lock:
                self.open_wakeup_pending = False
            return True

    def ready(self, state: Code2WavStreamState) -> int:
        return len(state.chunks) - state.next_frame_index

    def context_frames(self, state: Code2WavStreamState) -> int:
        """Decoded frames a window re-reads: none from a codec state slot, else the left
        context."""
        if state.codec_slot is None:
            return min(self.left_context_size, state.emitted)
        else:
            return 0

    def window_length(self, state: Code2WavStreamState) -> int:
        return self.context_frames(state) + self.window_new_frames(state)

    def ready_streams(self) -> list[tuple[str, Code2WavStreamState]]:
        """Streams with a threshold window ready, each stamped with when it became ready."""
        now = time.monotonic()
        streams = []
        for request_id, state in self.stream_state_items():
            if not self.is_aborted(request_id) and self.window_ready(state):
                if state.ready_since is None:
                    state.ready_since = now
                else:
                    pass
                streams.append((request_id, state))
            else:
                state.ready_since = None
        return streams

    def has_ready_work(self) -> bool:
        with self.state_lock:
            return bool(self.pending_finalizations or self.ready_streams())

    def ready_window_group(
        self, streams: list[tuple[str, Code2WavStreamState]] | None = None
    ) -> list[tuple[str, Code2WavStreamState]]:
        """Group compatible windows around the oldest overdue window or the oldest first window."""
        if streams is None:
            streams = self.ready_streams()
        else:
            pass
        if not streams:
            return []
        else:
            pass
        deadline_seconds = time.monotonic() - self.AUDIO_READY_BUDGET_SECONDS
        anchor = min(
            streams,
            key=lambda stream: (
                stream[1].ready_since >= deadline_seconds,
                stream[1].ready_since >= deadline_seconds and stream[1].emitted > 0,
                stream[1].ready_since,
            ),
        )
        window_frames = self.window_length(anchor[1])
        follows_a_window = anchor[1].emitted > 0
        from_slot = anchor[1].codec_slot is not None
        group = sorted(
            (
                stream
                for stream in streams
                if self.window_length(stream[1]) == window_frames
                and (stream[1].emitted > 0) == follows_a_window
                and (stream[1].codec_slot is not None) == from_slot
            ),
            key=lambda stream: stream[1].ready_since,
        )
        if not from_slot:
            decode = "window"
        elif follows_a_window:
            decode = "next"
        else:
            decode = "first"
        if self.cuda_graph_runner is None:
            rows = min(len(group), self.max_replay_rows)
        else:
            rows = max(
                (
                    size
                    for size in self.cuda_graph_runner.available_batch_sizes(
                        window_frames, decode
                    )
                    if size <= len(group)
                ),
                default=1,
            )
        return group[:rows]

    def run_ready_step(self) -> None:
        """Decode one compatible batch or finish one drained stream."""
        failed: list[str] = []
        with self.state_lock:
            self.inbox_iterations = 0
            self.prefer_open = True
            self.reap_retired()
            failed.extend(self.emit_completed_windows())
            streams = self.ready_streams()
            ready_request_ids = {request_id for request_id, _ in streams}
            final_request_id = next(
                (
                    request_id
                    for request_id in self.pending_finalizations
                    if request_id not in ready_request_ids
                ),
                None,
            )
            if final_request_id is not None and (
                self.prefer_finalization or not streams
            ):
                self.prefer_finalization = False
                participants = []
            else:
                self.prefer_finalization = True
                final_request_id = None
                participants = self.ready_window_group(streams)
            if participants:
                try:
                    messages = self.decode_windows(participants)
                except Exception as exc:
                    failed.extend(self.on_step_failure(participants, exc))
                else:
                    for message in messages:
                        if not self.is_aborted(message.request_id):
                            self.outbox.put(message)
                        else:
                            pass
            else:
                pass
        for request_id in failed:
            self.cleanup_aborted_request(request_id)
        if final_request_id is not None:
            self.finish_deferred_stream(final_request_id)
        else:
            pass

    def streaming_pending_windows(self) -> list[tuple[str, PendingWindow]]:
        """Launched windows of streaming requests that no abort has claimed, in
        launch order. A non-streaming request returns its audio in the final result,
        so sending a window early gains it nothing. Callers hold state_lock."""
        # note (ratish): every window copies on the serving thread's one stream, so
        # launch order is completion order.
        return sorted(
            (
                (request_id, state.pending)
                for request_id, state in self.stream_state_items()
                if state.pending is not None
                and state.stream_enabled
                and not self.is_aborted(request_id)
            ),
            key=lambda request_window: request_window[1].launch_index,
        )

    def emit_completed_windows(self) -> list[str]:
        """Send every streaming window whose host copy has finished. Callers hold
        state_lock and run abort cleanup for the returned failed request ids once
        it is released, as run_ready_step does."""
        failed: list[str] = []
        for request_id, pending in self.streaming_pending_windows():
            try:
                messages = (
                    self.drain_pending_window(request_id)
                    if pending.slot.query()
                    else []
                )
            except Exception as exc:
                logger.exception(f"Qwen3-Omni code2wav failed to send {request_id}")
                self.emit_error(request_id, exc)
                self.abort_state(request_id)
                failed.append(request_id)
                continue
            for message in messages:
                self.outbox.put(message)
        return failed

    def drain_pending_window(self, request_id: str) -> list[OutgoingMessage]:
        state = self.stream_states.get(request_id)
        if state is None or state.pending is None:
            return []
        else:
            pass
        _, waveform = self.flush_pending(request_id, state)
        if waveform is None:
            return []
        else:
            pass
        self.mark_stream_emitted(request_id)
        return [self.stream_chunk_message(request_id, waveform)]

    def enqueue(self, message: IncomingMessage) -> None:
        if message.type == "new_request":
            operation = find_session_operation(message.data.request.metadata)
            if operation is not None and operation.operation in ("open", "close"):
                identity = operation.session_identity
                with self.open_inbox_lock:
                    if operation.operation == "open":
                        self.queued_opens[identity] = (
                            self.queued_opens.get(identity, 0) + 1
                        )
                        self.open_inbox.append((message, identity, time.monotonic()))
                        if not self.open_wakeup_pending:
                            self.open_wakeup_pending = True
                            self.inbox.put(
                                IncomingMessage(request_id="", type="wakeup")
                            )
                        else:
                            pass
                        return
                    elif identity in self.queued_opens:
                        # READ and media require an OPEN ack. An early CLOSE
                        # follows its queued OPEN, including a timed-out OPEN.
                        self.open_inbox.append((message, None, time.monotonic()))
                        return
                    else:
                        pass
            else:
                pass
        else:
            pass
        self.inbox.put(message)

    def service_deferred_work(self, loop: asyncio.AbstractEventLoop) -> bool:
        """Give overdue audio and session operations turns between inbox iterations."""
        now_seconds = time.monotonic()
        with self.state_lock:
            streams = self.ready_streams()
            ready_times = [
                state.ready_since
                for _, state in streams
                if state.ready_since is not None
            ]
            ready_request_ids = {request_id for request_id, _ in streams}
            ready_times.extend(
                pending_seconds
                for request_id, pending_seconds in self.pending_finalizations.items()
                if request_id not in ready_request_ids
            )
            oldest_audio_seconds = min(ready_times, default=None)
            if oldest_audio_seconds is None:
                self.inbox_iterations = 0
            else:
                self.inbox_iterations += 1
        with self.open_inbox_lock:
            oldest_open_seconds = self.open_inbox[0][2] if self.open_inbox else None

        audio_due = oldest_audio_seconds is not None and (
            now_seconds - oldest_audio_seconds >= self.AUDIO_READY_BUDGET_SECONDS
            or self.inbox_iterations >= self.INBOX_ITERATIONS_PER_AUDIO_STEP
        )
        open_due = oldest_open_seconds is not None and (
            now_seconds - oldest_open_seconds >= self.OPEN_WAIT_BUDGET_SECONDS
        )
        if audio_due and (not open_due or not self.prefer_open):
            self.run_ready_step()
            return True
        elif oldest_open_seconds is None or (
            not open_due and oldest_audio_seconds is not None
        ):
            return False
        else:
            self.prefer_open = False

        for _ in range(self.OPEN_BATCH_BUDGET):
            with self.open_inbox_lock:
                if not self.open_inbox:
                    break
                else:
                    message, identity, _ = self.open_inbox.popleft()
                if identity is not None:
                    remaining = self.queued_opens[identity] - 1
                    if remaining:
                        self.queued_opens[identity] = remaining
                    else:
                        del self.queued_opens[identity]
                else:
                    pass
            if self.is_aborted(message.request_id):
                continue
            else:
                pass
            try:
                self.handle_new_request_batch([message], loop)
            except Exception as exc:
                self.emit_error(message.request_id, exc)
                self.abort(message.request_id)
        return False

    def finish_deferred_stream(self, request_id: str) -> None:
        """Send residual audio and the stream result in order."""
        failed = False
        with self.state_lock:
            if self.pending_finalizations.pop(request_id, None) is None:
                return
            elif self.is_aborted(request_id):
                return
            else:
                pass
            try:
                if request_id in self.stream_payloads:
                    messages = self.on_stream_done(request_id)
                    if messages is not None:
                        self.complete_stream_request(request_id, messages)
                    else:
                        pass
                    return
                else:
                    messages = self.on_stream_done_before_payload(request_id)
                for message in messages:
                    if not self.is_aborted(request_id):
                        self.outbox.put(message)
                    else:
                        pass
            except Exception as exc:
                self.emit_error(request_id, exc)
                self.abort_state(request_id)
                failed = True
        if failed:
            self.cleanup_aborted_request(request_id)
        else:
            pass

    def defer_tail_windows(self, request_id: str) -> bool:
        state = self.stream_states.get(request_id)
        if request_id in self.pending_finalizations or (
            state is not None and self.window_ready(state)
        ):
            self.pending_finalizations.setdefault(request_id, time.monotonic())
            return True
        else:
            pass
        return False

    def on_stream_done(self, request_id: str) -> list[OutgoingMessage] | None:
        if self.defer_tail_windows(request_id):
            return None
        else:
            pass
        messages = self.drain_pending_window(request_id)
        messages.extend(self.finish_stream(request_id))
        return messages

    def on_stream_done_before_payload(self, request_id: str) -> list[OutgoingMessage]:
        if self.defer_tail_windows(request_id):
            return []
        else:
            pass
        messages = self.drain_pending_window(request_id)
        state = self.stream_states.get(request_id)
        if state is not None:
            waveform = self.decode_delta(request_id, state, is_final=True)
            if waveform is not None:
                self.mark_stream_emitted(request_id)
                messages.append(self.stream_chunk_message(request_id, waveform))
            else:
                pass
        else:
            pass
        return messages

    def clear_stream_state(self, request_id: str) -> None:
        self.pending_finalizations.pop(request_id, None)
        super().clear_stream_state(request_id)

    def release_stream_resources(
        self, request_id: str, state: Code2WavStreamState
    ) -> None:
        del request_id
        if state.pending is not None:
            self.retire_slot(state.pending.slot)
            state.pending = None
        else:
            pass
        self.release_codec_slot(state)
        if state.chunks and self.device.type == "cuda":
            # note (ratish): windows read the chunks on the decode stream, or on
            # the default stream when the serving thread has none of its own.
            read_stream = self.decode_stream
            if read_stream is None:
                read_stream = torch.cuda.default_stream(self.device)
            else:
                pass
            event = torch.cuda.Event()
            event.record(read_stream)
            self.retired_chunks.append(RetiredChunks(event=event, chunks=state.chunks))
            state.chunks = []
        else:
            pass

    def on_serving_stop(self) -> None:
        """Drain retired slots and chunks at shutdown, when blocking costs no
        latency."""
        retired = self.pinned_retired
        self.pinned_retired = []
        for slot in retired:
            try:
                slot.synchronize()
            except Exception:
                logger.exception(
                    "code2wav failed to synchronize a retired D2H copy on shutdown"
                )
                self.pinned_quarantined.append(slot)
            else:
                self.release_slot(slot)
        for held in self.retired_chunks:
            held.event.synchronize()
        self.retired_chunks = []


def fit_codec_state_slots(
    spec: CodecStateSpec,
    *,
    dtype: torch.dtype,
    device: torch.device,
    total_gpu_memory_fraction: float | None,
    model_footprint_bytes: int,
    default_slots: int,
    requested_slots: int,
    stream_chunk_size: int,
    max_capture_slots: int,
) -> int:
    """Fit serving slots and graph scratch slots within the stage and device budgets."""
    if total_gpu_memory_fraction is None or device.type == "cpu":
        logger.warning(
            f"Code2Wav automatic expansion to {requested_slots} codec state slots "
            "requires a configured stage gpu_memory_fraction budget on an accelerator device; "
            f"keeping the default {default_slots} slots on {device}"
        )
        return default_slots
    else:
        pass
    free_bytes, total_bytes = torch.get_device_module(device).mem_get_info(device)
    usable_bytes = max(
        0,
        min(
            free_bytes,
            int(total_bytes * total_gpu_memory_fraction) - model_footprint_bytes,
        ),
    )
    # note (xiyouzhi): leave half the post-model budget for graph capture or eager activations.
    available_pool_bytes = usable_bytes // 2
    available_pool_slots = available_pool_bytes // spec.bytes_per_slot(
        ring_frames=spec.retained_context + stream_chunk_size, dtype=dtype
    )
    # note (xiyouzhi): n serving slots use min(2 * n, n + max_capture_slots) pool slots.
    fitted_slots = min(
        requested_slots,
        max(available_pool_slots // 2, available_pool_slots - max_capture_slots),
    )
    if fitted_slots <= default_slots:
        logger.warning(
            f"Code2Wav cannot expand to {requested_slots} codec state slots within "
            f"{available_pool_bytes} bytes; keeping the default {default_slots} slots"
        )
        return default_slots
    elif fitted_slots < requested_slots:
        logger.warning(
            f"Code2Wav codec state pool: clamping from {requested_slots} to "
            f"{fitted_slots} slots within {available_pool_bytes} bytes"
        )
    else:
        pass
    return fitted_slots


def is_capacity_graph_shortfall(runner: Code2WavCudaGraphRunner) -> bool:
    """Return whether graph build failed or trimmed keys for memory capacity."""
    capacity_prefixes = (
        "memory_budget_exceeded:",
        "capture_failed: OutOfMemoryError:",
    )
    if not runner.enabled or runner.disable_reason is not None:
        reason = runner.disable_reason or ""
        return reason.startswith(capacity_prefixes)
    else:
        tier1 = runner.memory_stats.get("tier1")
        if isinstance(tier1, dict):
            tier1_reason = tier1.get("disable_reason")
            return tier1_reason is None or (
                isinstance(tier1_reason, str)
                and tier1_reason.startswith(capacity_prefixes)
            )
        else:
            return True


def create_code2wav_scheduler(
    model_path: str,
    *,
    device: str | None = None,
    dtype: str | None = None,
    gpu_id: int | None = None,
    stream_chunk_size: int = 10,
    left_context_size: int = 25,
    initial_codec_chunk_frames: int = 0,
    max_replay_rows: int = 8,
    enable_output_overlap: bool = True,
    enable_cuda_graph: bool = False,
    total_gpu_memory_fraction: float | None = None,
    fused_snake_activation: bool = True,
    talker_in_process: bool = False,
    codec_state_slots: int | None = None,
    default_codec_state_slots: int = 0,
    coordinator_max_in_flight: int | None = None,
) -> Code2WavScheduler:
    """Build the scheduler. A zero default_codec_state_slots leaves bare calls stateless.

    Explicit codec_state_slots bypasses automatic sizing and enables slots only when positive.
    """
    if enable_cuda_graph and total_gpu_memory_fraction is None:
        raise ValueError(
            "Code2Wav device graph requires gpu_memory_fraction on the code2wav stage"
        )
    else:
        pass
    concrete_device = resolve_concrete_device(device, gpu_id)
    device = str(concrete_device)
    stream_chunk_size = max(int(stream_chunk_size), 1)
    left_context_size = max(int(left_context_size), 0)
    max_replay_rows = max(int(max_replay_rows), 1)
    model = load_code2wav_model(model_path, device=device, dtype=dtype)
    if fused_snake_activation:
        replaced = fuse_vocoder_decoder(model.decoder)
        logger.info(f"Code2Wav fused SnakeBeta modules: {replaced}")
    else:
        pass
    if codec_state_slots is not None:
        serving_slots = requested_slots = codec_state_slots
    elif default_codec_state_slots > 0 and coordinator_max_in_flight is not None:
        serving_slots = default_codec_state_slots
        requested_slots = max(default_codec_state_slots, coordinator_max_in_flight)
    else:
        serving_slots = requested_slots = default_codec_state_slots
    has_slot_codec = serving_slots > 0 and Qwen3OmniIncrementalCodec.supports(model)
    incremental_codec = Qwen3OmniIncrementalCodec(model) if has_slot_codec else None
    is_automatic_expansion = (
        incremental_codec is not None and requested_slots > serving_slots
    )
    if enable_cuda_graph or (
        is_automatic_expansion
        and total_gpu_memory_fraction is not None
        and concrete_device.type != "cpu"
    ):
        model_footprint_bytes = sum(
            tensor.nbytes
            for tensor in itertools.chain(model.parameters(), model.buffers())
        )
    else:
        model_footprint_bytes = 0
    if incremental_codec is not None and is_automatic_expansion:
        serving_slots = fit_codec_state_slots(
            incremental_codec.spec,
            dtype=model.dtype,
            device=concrete_device,
            total_gpu_memory_fraction=total_gpu_memory_fraction,
            model_footprint_bytes=model_footprint_bytes,
            default_slots=serving_slots,
            requested_slots=requested_slots,
            stream_chunk_size=stream_chunk_size,
            max_capture_slots=max_replay_rows if enable_cuda_graph else 0,
        )
    elif serving_slots > 0 and not has_slot_codec:
        logger.info(
            "Code2Wav incremental decode off: it needs the fused channels-last code2wav"
        )
    else:
        pass
    decode_stream: torch.Stream | None = None
    # note (ratish): the priority stream only orders code2wav ahead of the
    # talker's stream in the same context; alone in its process code2wav keeps
    # the default stream.
    if talker_in_process and concrete_device.type == "cuda":
        device_module = torch.get_device_module(concrete_device)
        decode_stream = device_module.Stream(
            device=concrete_device,
            priority=vocoder_decode_stream_priority(device_module),
        )
    else:
        pass
    can_rollback_expansion = (
        has_slot_codec
        and is_automatic_expansion
        and serving_slots > default_codec_state_slots
    )
    pool_slots = serving_slots
    can_try_midpoint = can_rollback_expansion
    while True:
        is_expanded_attempt = (
            can_rollback_expansion and pool_slots > default_codec_state_slots
        )
        codec_pool = None
        cuda_graph_runner = None
        pool_bytes = 0
        is_capacity_shortfall = False
        # note (ratish): each replay row holds a slot, so there cannot be more rows than slots.
        slot_replay_rows = min(max_replay_rows, pool_slots)
        try:
            if incremental_codec is not None:
                codec_pool = CodecStatePool(
                    incremental_codec.spec,
                    num_slots=pool_slots,
                    capture_slots=slot_replay_rows if enable_cuda_graph else 0,
                    ring_frames=incremental_codec.spec.retained_context
                    + stream_chunk_size,
                    device=concrete_device,
                    dtype=model.dtype,
                )
                pool_bytes = codec_pool.bytes_per_slot * (
                    codec_pool.num_slots + len(codec_pool.scratch_slots)
                )
            else:
                pass
            if enable_cuda_graph:
                # note (ratish): with slots, stateless windows serve only slotless or short streams.
                graph_keys = window_graph_keys(
                    stream_chunk_size,
                    left_context_size,
                    max_replay_rows if codec_pool is None else 1,
                    initial_codec_chunk_frames,
                )
                # note (ratish): the lengths the threshold keys miss are exactly the final windows.
                final_window_keys = tuple(
                    graph_key
                    for graph_key in (
                        GraphKey(batch_size=1, frames=frames)
                        for frames in range(
                            1, left_context_size + stream_chunk_size + 1
                        )
                    )
                    if graph_key not in graph_keys
                )
                if codec_pool is not None:
                    graph_keys += incremental_graph_keys(
                        stream_chunk_size, slot_replay_rows, initial_codec_chunk_frames
                    )
                    # note (ratish): a stream with a slot ends on fewer new frames than a window.
                    final_window_keys += tuple(
                        GraphKey(batch_size=1, frames=frames, decode="next")
                        for frames in range(1, stream_chunk_size)
                    )
                else:
                    pass
                cuda_graph_runner = Code2WavCudaGraphRunner.build(
                    model,
                    device=concrete_device,
                    num_quantizers=int(model.config.num_quantizers),
                    total_gpu_memory_fraction=total_gpu_memory_fraction,
                    graph_keys=graph_keys,
                    best_effort_keys=final_window_keys,
                    model_footprint_bytes=pool_bytes + model_footprint_bytes,
                    decode_stream=decode_stream,
                    incremental_codec=incremental_codec,
                    codec_pool=codec_pool,
                )
            else:
                pass
        except RuntimeError as exc:
            if not is_expanded_attempt:
                raise
            else:
                is_capacity_shortfall = isinstance(exc, torch.OutOfMemoryError)
                rollback_reason = f"failed allocation or capture ({exc})"
        else:
            if not is_expanded_attempt or not enable_cuda_graph:
                break
            else:
                pass
            assert cuda_graph_runner is not None
            # note (xiyouzhi): expanded keys include every default key, and build counters can include retries.
            requested_graph_keys = graph_keys + final_window_keys
            if (
                not cuda_graph_runner.enabled
                or cuda_graph_runner.disable_reason is not None
            ):
                coverage = cuda_graph_runner.disable_reason or "runner disabled"
            elif all(
                graph_key in cuda_graph_runner.graphs
                for graph_key in requested_graph_keys
            ):
                break
            else:
                coverage = f"published {len(cuda_graph_runner.graphs)}/{len(requested_graph_keys)} exact graphs"
            is_capacity_shortfall = is_capacity_graph_shortfall(cuda_graph_runner)
            rollback_reason = f"reduced CUDA graph coverage ({coverage})"
        if is_capacity_shortfall and can_try_midpoint:
            midpoint_slots = (
                default_codec_state_slots
                + (pool_slots - default_codec_state_slots) // 2
            )
            can_try_midpoint = False
            next_pool_slots = (
                midpoint_slots
                if midpoint_slots > default_codec_state_slots
                else default_codec_state_slots
            )
        else:
            next_pool_slots = default_codec_state_slots
        action = (
            "retrying"
            if next_pool_slots > default_codec_state_slots
            else "rolling back"
        )
        logger.warning(
            f"Code2Wav expanding to {pool_slots} codec state slots {rollback_reason}; "
            f"{action} to {next_pool_slots} slots"
        )
        del cuda_graph_runner, codec_pool
        gc.collect()
        with device_guard(concrete_device):
            torch.get_device_module(concrete_device).empty_cache()
        pool_slots = next_pool_slots
    if codec_pool is not None:
        logger.info(
            f"Code2Wav incremental decode: {codec_pool.num_slots} codec state slots, "
            f"{codec_pool.bytes_per_slot / 2**20:.2f} MiB each, {pool_bytes / 2**20:.1f} MiB"
        )
    else:
        pass
    if cuda_graph_runner is not None:
        graph_stats = json.dumps(
            cuda_graph_runner.stats(), sort_keys=True, separators=(",", ":")
        )
        logger.info(f"Code2Wav device graph startup stats={graph_stats}")
    else:
        pass
    return Code2WavScheduler(
        model,
        device=device,
        stream_chunk_size=stream_chunk_size,
        left_context_size=left_context_size,
        initial_codec_chunk_frames=initial_codec_chunk_frames,
        max_replay_rows=max_replay_rows,
        enable_output_overlap=enable_output_overlap,
        enable_cuda_graph=enable_cuda_graph,
        cuda_graph_runner=cuda_graph_runner,
        decode_stream=decode_stream,
        incremental_codec=incremental_codec,
        codec_pool=codec_pool,
    )
