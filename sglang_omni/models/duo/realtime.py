# SPDX-License-Identifier: Apache-2.0
"""Serves Duo over /v1/realtime: 17 camera frames and their audio in per unit, stereo audio and jpeg_frame video out."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import logging
from functools import partial
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sglang_omni.client.client import Client
from sglang_omni.models.duo.block_spec import (
    BLOCK_INPUT_SAMPLES,
    BLOCK_MS,
    BLOCK_OUTPUT_SAMPLES,
    FRAME_MS,
    FRAMES_PER_BLOCK,
    FRAMES_PER_SECOND,
    INPUT_SAMPLE_RATE_HZ,
    OUTPUT_AUDIO_CHANNELS,
    OUTPUT_SAMPLE_RATE_HZ,
)
from sglang_omni.models.duo.config import DUO_STAGE, DuoPipelineConfig
from sglang_omni.models.duo.live import (
    AUDIO,
    JPEG_FRAME,
    RESET_REALIZATION_KV,
    VIDEO,
    Description,
)
from sglang_omni.proto.request import OmniRequest
from sglang_omni.proto.session import OutputChunk, SessionLimits, TimedChunk
from sglang_omni.proto.streams import PluginPort
from sglang_omni.serve.realtime.adapters import CoordinatorAdapter
from sglang_omni.serve.realtime.control import Closed, Drained, Failure
from sglang_omni.serve.realtime.manager import (
    RealtimeDeployment,
    runtime_limits_for_pipeline,
)
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    OutputEvent,
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
)
from sglang_omni.serve.realtime.runtime import SessionRuntime
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import (
    PCM16_BYTES_PER_SAMPLE,
    Capabilities,
    ProtocolError,
)

logger = logging.getLogger(__name__)

MAX_FRAME_BYTES = 512 * 1024
MAX_REFERENCE_IMAGE_BYTES = 8 * 1024 * 1024
# Note (Junnan Li): A block decoded before its unit is acknowledged waits with that unit, and the session's last unit holds its own block.
MAX_BLOCKS_PER_UNIT = 2
BLOCK_PCM_BYTES = BLOCK_OUTPUT_SAMPLES * OUTPUT_AUDIO_CHANNELS * PCM16_BYTES_PER_SAMPLE
# Note (Junnan Li): The adapter charges an output event its repr, up to four characters a byte.
REPR_BYTES_PER_BYTE = 4
UNIT_OUTPUT_BYTES = (
    MAX_BLOCKS_PER_UNIT
    * (FRAMES_PER_BLOCK * MAX_FRAME_BYTES + BLOCK_PCM_BYTES)
    * REPR_BYTES_PER_BYTE
)
MAX_BUFFERED_UNITS = 2
REFERENCE_IMAGE = "session.sglang.model_options.reference_image"
WARMUP_SESSION_MODEL = "duo"
WARMUP_POLL_S = 0.01


class ModelOptions(BaseModel):
    """sglang.model_options of a Duo session; kv_reset_generation alone may change while it is open."""

    model_config = ConfigDict(extra="forbid", strict=True)

    description: Description = Field(default_factory=Description)
    reference_image: str | None = Field(
        default=None, max_length=(MAX_REFERENCE_IMAGE_BYTES + 2) // 3 * 4
    )
    kv_reset_generation: int = Field(default=0, ge=0)
    # Note (Junnan Li): Each block's noise is seeded from the seed, this id and the block index, as in the Duo release.
    sample_id: str = "realtime"


def model_options_of(session: SessionConfiguration) -> ModelOptions:
    try:
        return ModelOptions.model_validate(
            session.get("sglang", {}).get("model_options", {})
        )
    except ValidationError as exc:
        location = ".".join(str(part) for part in exc.errors()[0]["loc"])
        raise ProtocolError(
            "invalid_request",
            "invalid model options",
            f"session.sglang.model_options.{location}",
        ) from exc


def build_session_request(
    options: ModelOptions,
    seed: int | None,
    *,
    width: int,
    height: int,
    has_default_reference: bool,
) -> OmniRequest:
    params: dict[str, object] = {
        "description": options.description.model_dump(),
        "sample_id": options.sample_id,
    }
    if options.reference_image is not None:
        try:
            reference_image = base64.b64decode(options.reference_image, validate=True)
        except binascii.Error as exc:
            raise ProtocolError(
                "invalid_request", "reference image must be base64", REFERENCE_IMAGE
            ) from exc
        # Note (Junnan Li): The stage reads the reference at the session's first unit, where a bad image could only fail the whole session; refusing it here leaves the client free to send another.
        try:
            with Image.open(io.BytesIO(reference_image)) as image:
                size = image.size
                if size == (width, height):
                    image.load()
                else:
                    pass
        except OSError as exc:
            raise ProtocolError(
                "invalid_request",
                "reference image must be a JPEG or PNG that decodes",
                REFERENCE_IMAGE,
            ) from exc
        if size != (width, height):
            raise ProtocolError(
                "invalid_request",
                f"reference image must be {width}x{height}, got {size[0]}x{size[1]}",
                REFERENCE_IMAGE,
            )
        else:
            params["reference_image"] = reference_image
    elif not has_default_reference:
        raise ProtocolError(
            "invalid_request",
            f"a reference image is required: send {REFERENCE_IMAGE} or start the server with --duo.factory.reference_image",
            REFERENCE_IMAGE,
        )
    else:
        pass
    if seed is not None:
        params["seed"] = seed
    else:
        pass
    return OmniRequest(inputs=None, params=params)


class DuoOutputConverter:
    """A session is one response: every block's frames and audio on the session's output clock, finished when the input ends."""

    def __init__(self) -> None:
        self.response_id: str | None = None

    def __call__(self, output: OutputChunk) -> list[OutputEvent]:
        events: list[OutputEvent] = []
        if self.response_id is None:
            session_identity = output.session_identity
            self.response_id = f"{session_identity.id}-o{session_identity.open_index}"
            events.append(ResponseStarted(self.response_id))
        else:
            pass
        item_id = self.response_id + "-message"
        if output.modality == VIDEO:
            events.append(PluginChunk.from_output(output, self.response_id))
        elif output.modality == AUDIO and output.payload:
            events.append(
                AudioDelta(
                    self.response_id,
                    item_id,
                    output.payload,
                    output.t_start_ms,
                    output.duration_ms,
                )
            )
        else:
            pass
        if output.eos:
            # Note (Junnan Li): The pipeline joins the last block's audio with the end marker that follows it, so the end marker can carry audio.
            events.extend(
                [
                    AudioFinished(self.response_id, item_id),
                    ResponseFinished(
                        self.response_id,
                        item_id,
                        "",
                        True,
                        "completed",
                        "input_audio_ended",
                    ),
                ]
            )
            self.response_id = None
        else:
            pass
        return events


class DuoAdapter(CoordinatorAdapter):
    def __init__(
        self,
        client: Client,
        limits: SessionLimits,
        *,
        width: int,
        height: int,
        has_default_reference: bool,
    ) -> None:
        super().__init__(
            client,
            request_builder=self.open_request,
            output_converter=DuoOutputConverter(),
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            atomic_consumption=True,
            limits=limits,
        )
        self.kv_reset_generation = 0
        self.width = width
        self.height = height
        self.has_default_reference = has_default_reference

    def open_request(self, session: SessionConfiguration) -> OmniRequest:
        options = model_options_of(session)
        self.kv_reset_generation = options.kv_reset_generation
        return build_session_request(
            options,
            session.get("sglang", {}).get("sampling", {}).get("seed"),
            width=self.width,
            height=self.height,
            has_default_reference=self.has_default_reference,
        )

    def unit_index_of(self, output: OutputChunk) -> int:
        # Note (Junnan Li): A block is decoded while later units run, so the pipeline stamps its media with a later input; unit k generates block k, and the media time names the block.
        if output.eos:
            return output.input_seq
        else:
            return int((output.t_start_ms + FRAME_MS / 2) // BLOCK_MS)

    async def update(self, config: SessionConfiguration) -> None:
        generation = model_options_of(config).kv_reset_generation
        if generation < self.kv_reset_generation:
            raise ProtocolError(
                "invalid_request",
                "kv_reset_generation cannot decrease",
                "session.sglang.model_options.kv_reset_generation",
            )
        elif generation > self.kv_reset_generation:
            self.kv_reset_generation = generation
            await self.client.control_session(
                self.session_identity,
                TimedChunk("control", 0.0, 0.0, generation, None, RESET_REALIZATION_KV),
                stages=[DUO_STAGE],
            )
        else:
            pass


def create_realtime_deployment(
    client: Client, pipeline_config: DuoPipelineConfig
) -> RealtimeDeployment:
    session_limits = SessionLimits(
        max_pending_bytes=MAX_BUFFERED_UNITS * FRAMES_PER_BLOCK * MAX_FRAME_BYTES,
        max_output_bytes=UNIT_OUTPUT_BYTES,
    )
    factory = pipeline_config.stage_named(DUO_STAGE).factory
    return RealtimeDeployment(
        capabilities=Capabilities(
            interaction="native",
            input_sample_rate_hz=INPUT_SAMPLE_RATE_HZ,
            output_sample_rate_hz=OUTPUT_SAMPLE_RATE_HZ,
            output_audio_channels=OUTPUT_AUDIO_CHANNELS,
            output_modalities=("audio",),
            input_modalities=("audio", "image"),
            max_image_bytes=MAX_FRAME_BYTES,
            image_frames_per_unit=(FRAMES_PER_BLOCK,),
            native_unit_ms=round(BLOCK_MS),
            native_unit_samples=BLOCK_INPUT_SAMPLES,
            tail_policy="pad",
            sampling_parameters=("seed",),
            model_options=tuple(ModelOptions.model_fields),
            hot_model_options=("kv_reset_generation",),
            plugin_output_ports=(
                PluginPort(
                    VIDEO,
                    JPEG_FRAME,
                    {
                        "fps": FRAMES_PER_SECOND,
                        "width": factory.width,
                        "height": factory.height,
                    },
                ),
            ),
        ),
        adapter_factory=lambda: DuoAdapter(
            client,
            session_limits,
            width=factory.width,
            height=factory.height,
            has_default_reference=factory.reference_image is not None,
        ),
        limits=runtime_limits_for_pipeline(pipeline_config),
        session_limits=session_limits,
        max_connections=1,
        warmup=partial(warm_up, client, pipeline_config),
    )


async def warm_up(
    client: Client, pipeline_config: DuoPipelineConfig, timeout_s: float
) -> None:
    """Run one session before the server reports ready, so the first conversation compiles no kernel; without a sample it is silence over a gray frame."""
    factory = pipeline_config.stage_named(DUO_STAGE).factory
    gray = io.BytesIO()
    Image.new("RGB", (factory.width, factory.height), "gray").save(gray, format="JPEG")
    if pipeline_config.warmup_sample_directory is None:
        frames = [gray.getvalue()]
        audio = b""
    else:
        sample = Path(pipeline_config.warmup_sample_directory)
        frames = [
            path.read_bytes()
            for path in sorted((sample / "frames").glob("*.jpg"))[
                : pipeline_config.warmup_blocks * FRAMES_PER_BLOCK
            ]
        ]
        audio = (sample / "audio.pcm").read_bytes()
    deployment = create_realtime_deployment(client, pipeline_config)
    capabilities = deployment.capabilities
    session_limits = SessionLimits(
        max_pending_bytes=deployment.session_limits.max_pending_bytes,
        max_output_bytes=deployment.session_limits.max_output_bytes,
        operation_timeout_s=timeout_s,
    )
    runtime = SessionRuntime(
        WARMUP_SESSION_MODEL,
        capabilities,
        lambda: DuoAdapter(
            client,
            session_limits,
            width=factory.width,
            height=factory.height,
            has_default_reference=factory.reference_image is not None,
        ),
        deployment.limits,
    )

    async def drain(until: type[Drained] | type[Closed]) -> None:
        async for envelope in runtime.outputs():
            if isinstance(envelope.event, Failure):
                raise RuntimeError(envelope.event.message)
            elif isinstance(envelope.event, until):
                return
            else:
                pass

    drain_task = asyncio.create_task(drain(Drained))
    try:
        await runtime.update(
            {
                "sglang": {
                    "model_options": {
                        "reference_image": base64.b64encode(gray.getvalue()).decode()
                    }
                }
            },
            "warmup-configure",
        )
        for block in range(pipeline_config.warmup_blocks):
            for frame_index in range(FRAMES_PER_BLOCK):
                frame = block * FRAMES_PER_BLOCK + frame_index
                await runtime.append_image(
                    frames[frame % len(frames)],
                    frame * FRAME_MS,
                    f"warmup-frame-{frame}",
                )
            start = capabilities.unit_start_sample(block) * PCM16_BYTES_PER_SAMPLE
            pcm = audio[start : start + capabilities.unit_bytes(block)]
            await runtime.append(
                pcm.ljust(capabilities.unit_bytes(block), b"\0"),
                block,
                None,
                f"warmup-audio-{block}",
            )
            # Note (Junnan Li): Frames may run at most two units ahead of the audio, so each unit is consumed before the next is sent.
            while (
                runtime.consumed_samples < runtime.accepted_samples
                and not drain_task.done()
            ):
                await asyncio.sleep(WARMUP_POLL_S)
        await runtime.end("warmup-end")
        await drain_task
        await runtime.close("warmup_finished")
        await drain(Closed)
    finally:
        await runtime.close("warmup_finished")
        drain_task.cancel()
        await asyncio.gather(drain_task, return_exceptions=True)
