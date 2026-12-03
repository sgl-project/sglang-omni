# SPDX-License-Identifier: Apache-2.0
"""The Duo /v1/realtime deployment: what it grants, what a session opens with, the events a block becomes."""

import asyncio
import base64
import io
from pathlib import Path

import pytest
from PIL import Image
from pydantic import ValidationError

from sglang_omni.client.client import Client
from sglang_omni.models.duo.block_spec import BLOCK_MS, FRAME_MS, FRAMES_PER_BLOCK
from sglang_omni.models.duo.config import (
    ASR_SERVICE,
    DUO_ARCHITECTURE,
    DUO_STAGE,
    DuoFactoryArgs,
    DuoPipelineConfig,
    EntryClass,
)
from sglang_omni.models.duo.live import AUDIO, JPEG_FRAME, RESET_REALIZATION_KV, VIDEO
from sglang_omni.models.duo.realtime import (
    DuoAdapter,
    DuoOutputConverter,
    create_realtime_deployment,
    warm_up,
)
from sglang_omni.proto.session import (
    OutputChunk,
    SessionIdentity,
    SessionLimits,
    TimedChunk,
)
from sglang_omni.serve.realtime.negotiation import SessionNegotiation
from sglang_omni.serve.realtime.output import (
    AudioDelta,
    AudioFinished,
    PluginChunk,
    ResponseFinished,
    ResponseStarted,
)
from sglang_omni.serve.realtime.schema import SessionConfiguration
from sglang_omni.serve.realtime.types import ProtocolError
from tests.unit_test.fixtures.session_client import FakeSessionClient

IDENTITY = SessionIdentity("session")
CONFIG = DuoPipelineConfig(model_path="/models/Duo-1.0-distill")
WIDTH = 576
HEIGHT = 768


class ControlRecorder(FakeSessionClient):
    def __init__(self) -> None:
        super().__init__()
        self.controls: list[tuple[TimedChunk, list[str] | None]] = []

    async def control_session(
        self,
        session_identity: SessionIdentity,
        event: TimedChunk,
        *,
        stages: list[str] | None = None,
        should_preempt: bool = False,
    ) -> None:
        self.controls.append((event, stages))


class WarmupSessionClient(FakeSessionClient):
    """Finishes each unit as it arrives and answers the end of the input with the end marker."""

    async def append_session(
        self,
        session_identity: SessionIdentity,
        chunk: TimedChunk,
        *,
        ready_timestamp_ns: int | None = None,
        ready_run_id: str | None = None,
    ) -> int:
        self.appended.append(chunk)
        if chunk.eos:
            self.outputs.put_nowait(
                OutputChunk(
                    self.identity,
                    0,
                    chunk.seq,
                    AUDIO,
                    chunk.t_start_ms,
                    0,
                    b"",
                    eos=True,
                )
            )
        else:
            pass
        self.done(chunk.seq)
        return chunk.seq


def build_adapter(
    coordinator: FakeSessionClient, *, has_default_reference: bool = True
) -> DuoAdapter:
    return DuoAdapter(
        Client(coordinator),
        SessionLimits(),
        width=WIDTH,
        height=HEIGHT,
        has_default_reference=has_default_reference,
    )


def encoded_image(size: tuple[int, int]) -> tuple[bytes, str]:
    encoded = io.BytesIO()
    Image.new("RGB", size, color=(9, 9, 9)).save(encoded, format="PNG")
    return encoded.getvalue(), base64.b64encode(encoded.getvalue()).decode()


def session(**model_options: object) -> SessionConfiguration:
    return {"sglang": {"model_options": model_options}}


def output(
    modality: str, payload: bytes, t_start_ms: float, *, eos: bool = False
) -> OutputChunk:
    return OutputChunk(
        IDENTITY,
        0,
        0,
        modality,
        t_start_ms,
        FRAME_MS,
        payload,
        JPEG_FRAME if modality == VIDEO else None,
        eos,
    )


def test_config_resolves_and_places_the_release_profile() -> None:
    assert EntryClass.architecture == DUO_ARCHITECTURE
    assert CONFIG.is_realtime_only
    stage = CONFIG.stage_named(DUO_STAGE)
    assert stage.allow_child_processes and stage.runtime_gpu_ids == list(range(8))
    assert stage.factory.intent_gpus == [0, 1, 2, 3]
    assert stage.factory.codec_gpus == [4, 5, 6, 7]
    assert (stage.factory.steps, stage.factory.flow_shift) == (4, 5.0)
    assert (stage.factory.height, stage.factory.width) == (768, 576)


def test_asr_service_follows_its_model_and_the_port() -> None:
    config = DuoPipelineConfig(
        model_path="/models/Duo-1.0-distill",
        asr_model_path="/models/Duo-1.0-causal-base/speech/recognizer",
        asr_port=19000,
    )
    (service,) = config.services
    assert service.name == ASR_SERVICE and service.port == 19000
    assert "/models/Duo-1.0-causal-base/speech/recognizer" in service.command
    assert CONFIG.services[0].command[4:6] == ["--model-path", "Qwen/Qwen3-ASR-1.7B"]
    assert service.command[service.command.index("--port") + 1] == "19000"
    assert service.env == {"CUDA_VISIBLE_DEVICES": "3"}
    rebuilt = DuoPipelineConfig.model_validate(
        {**config.model_dump(), "asr_port": 19001}
    )
    assert [service.port for service in rebuilt.services] == [19001]


def test_deployment_grants_seventeen_frame_units_audio_and_a_jpeg_frame_port() -> None:
    deployment = create_realtime_deployment(Client(FakeSessionClient()), CONFIG)
    capabilities = deployment.capabilities
    granted = capabilities.to_granted_capabilities()
    assert deployment.max_connections == 1
    assert granted["native_unit_ms"] == 708
    assert granted["native_unit_samples"] == {"numerator": 34000, "denominator": 3}
    assert granted["output_audio_format"]["channels"] == 2
    assert granted["output_modalities"] == ["audio"]
    assert granted["plugin_output_ports"] == [
        {
            "modality": "video",
            "format": "jpeg_frame",
            "params": {"fps": 24, "width": WIDTH, "height": HEIGHT},
        }
    ]
    assert granted["input_image_format"]["max_frames_per_unit"] == FRAMES_PER_BLOCK
    assert granted["hot_model_options"] == ["kv_reset_generation"]
    assert capabilities.unit_start_sample(3) == 34000
    adapter = deployment.adapter_factory()
    assert (adapter.width, adapter.height) == (WIDTH, HEIGHT)
    assert not adapter.has_default_reference
    negotiation = SessionNegotiation(
        model="duo", capabilities=capabilities, limits=deployment.limits
    )
    config, _ = negotiation.negotiate({}, "CREATED", {})
    assert config["output_modalities"] == ["audio"]


def test_session_request_carries_description_reference_and_seed() -> None:
    reference_bytes, reference_base64 = encoded_image((WIDTH, HEIGHT))
    adapter = build_adapter(FakeSessionClient())
    request = adapter.open_request(
        {
            "sglang": {
                "sampling": {"seed": 7},
                "model_options": {
                    "description": {"appearance": "a pilot"},
                    "reference_image": reference_base64,
                    "kv_reset_generation": 3,
                    "sample_id": "bench",
                },
            }
        }
    )
    assert request.params == {
        "description": {
            "appearance": "a pilot",
            "environment": "a neutral room",
            "initial_pose": "facing the camera",
        },
        "reference_image": reference_bytes,
        "sample_id": "bench",
        "seed": 7,
    }
    assert adapter.kv_reset_generation == 3
    default_params = adapter.open_request({}).params
    assert "seed" not in default_params and default_params["sample_id"] == "realtime"


def test_a_session_without_a_reference_takes_the_default_or_is_refused() -> None:
    params = build_adapter(FakeSessionClient()).open_request(session()).params
    assert "reference_image" not in params
    adapter = build_adapter(FakeSessionClient(), has_default_reference=False)
    with pytest.raises(ProtocolError) as exc_info:
        adapter.open_request(session())
    assert exc_info.value.code == "invalid_request"
    assert exc_info.value.param == "session.sglang.model_options.reference_image"
    assert "--duo.factory.reference_image" in str(exc_info.value)
    reference_bytes, reference_base64 = encoded_image((WIDTH, HEIGHT))
    request = adapter.open_request(session(reference_image=reference_base64))
    assert request.params["reference_image"] == reference_bytes


def test_a_default_reference_reaches_the_adapter(tmp_path: Path) -> None:
    reference = tmp_path / "portrait.png"
    reference.write_bytes(encoded_image((WIDTH, HEIGHT))[0])
    config = DuoPipelineConfig(model_path="/models/Duo-1.0-distill")
    config.stage_named(DUO_STAGE).factory = DuoFactoryArgs(
        reference_image=str(reference)
    )
    deployment = create_realtime_deployment(Client(FakeSessionClient()), config)
    assert deployment.adapter_factory().has_default_reference


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (None, "not a JPEG or PNG"),
        (b"jpeg", "not a JPEG or PNG"),
        (
            encoded_image((HEIGHT, WIDTH))[0],
            f"is {HEIGHT}x{WIDTH}, not {WIDTH}x{HEIGHT}",
        ),
    ],
)
def test_a_default_reference_that_does_not_fit_fails_the_start(
    tmp_path: Path, content: bytes | None, match: str
) -> None:
    reference = tmp_path / "portrait.png"
    if content is not None:
        reference.write_bytes(content)
    else:
        pass
    with pytest.raises(ValidationError, match=match):
        DuoFactoryArgs(reference_image=str(reference))


def test_block_media_belongs_to_the_unit_that_generated_the_block() -> None:
    adapter = build_adapter(FakeSessionClient())
    last_frame_ms = 2 * BLOCK_MS + (FRAMES_PER_BLOCK - 1) * FRAME_MS
    assert adapter.unit_index_of(output(VIDEO, b"frame", 2 * BLOCK_MS)) == 2
    assert adapter.unit_index_of(output(VIDEO, b"frame", last_frame_ms)) == 2
    assert adapter.unit_index_of(output(AUDIO, b"\0\0", 3 * BLOCK_MS)) == 3
    assert adapter.unit_index_of(output(AUDIO, b"", 4 * BLOCK_MS, eos=True)) == 0


def test_media_of_a_succeeded_block_is_published_while_later_units_run() -> None:
    coordinator = FakeSessionClient()
    adapter = build_adapter(coordinator)
    published = []

    async def sink(event: object, unit: object = None) -> None:
        published.append((event, unit))

    async def read() -> None:
        adapter.session_identity = IDENTITY
        adapter.output_sink = sink
        adapter.succeeded_unit_index = 1
        adapter.is_closing = True
        # Note (Junnan Li): Block 1's frame arrives stamped with input 2, the latest input the pipeline accepted.
        coordinator.outputs.put_nowait(
            OutputChunk(IDENTITY, 0, 2, VIDEO, BLOCK_MS, FRAME_MS, b"frame", JPEG_FRAME)
        )
        coordinator.outputs.put_nowait(None)
        await adapter.read_session_outputs()

    asyncio.run(read())
    assert [type(event) for event, _ in published] == [ResponseStarted, PluginChunk]
    assert all(unit is None for _, unit in published)


@pytest.mark.parametrize(
    ("model_options", "param"),
    [
        ({"description": {"mood": "calm"}}, "description.mood"),
        ({"reference_image": "!!!"}, "reference_image"),
        ({"reference_image": encoded_image((HEIGHT, WIDTH))[1]}, "reference_image"),
        (
            {"reference_image": base64.b64encode(b"\xff\xd8image").decode()},
            "reference_image",
        ),
        ({"kv_reset_generation": -1}, "kv_reset_generation"),
    ],
)
def test_invalid_model_options_are_refused(
    model_options: dict[str, object], param: str
) -> None:
    adapter = build_adapter(FakeSessionClient())
    with pytest.raises(ProtocolError) as exc_info:
        adapter.open_request(session(**model_options))
    assert exc_info.value.param == f"session.sglang.model_options.{param}"
    assert exc_info.value.code == "invalid_request"


def test_raising_the_reset_generation_sends_one_control_to_the_stage() -> None:
    coordinator = ControlRecorder()
    adapter = build_adapter(coordinator)
    adapter.session_identity = IDENTITY
    adapter.open_request(session(kv_reset_generation=1))

    async def update() -> None:
        await adapter.update(session(kv_reset_generation=1))
        await adapter.update(session(kv_reset_generation=2))
        await adapter.update(session(kv_reset_generation=2))
        with pytest.raises(ProtocolError, match="cannot decrease"):
            await adapter.update(session(kv_reset_generation=1))

    asyncio.run(update())
    ((event, stages),) = coordinator.controls
    assert event.format == RESET_REALIZATION_KV and stages == [DUO_STAGE]


def test_a_session_is_one_response_of_timed_frames_and_audio() -> None:
    converter = DuoOutputConverter()
    events = [
        *converter(output(VIDEO, b"frame", BLOCK_MS)),
        *converter(output(AUDIO, b"\0\0\0\0", BLOCK_MS)),
        *converter(output(AUDIO, b"\1\0\1\0", 2 * BLOCK_MS, eos=True)),
    ]
    response_id, item_id = "session-o1", "session-o1-message"
    assert events == [
        ResponseStarted(response_id),
        PluginChunk(response_id, VIDEO, JPEG_FRAME, BLOCK_MS, FRAME_MS, b"frame"),
        AudioDelta(response_id, item_id, b"\0\0\0\0", BLOCK_MS, FRAME_MS),
        AudioDelta(response_id, item_id, b"\1\0\1\0", 2 * BLOCK_MS, FRAME_MS),
        AudioFinished(response_id, item_id),
        ResponseFinished(
            response_id,
            item_id,
            "",
            True,
            "completed",
            "input_audio_ended",
        ),
    ]


def test_default_warmup_is_silence_over_a_gray_frame_of_the_video_size() -> None:
    coordinator = WarmupSessionClient()
    config = DuoPipelineConfig(model_path="/models/Duo-1.0-distill", warmup_blocks=2)
    asyncio.run(warm_up(Client(coordinator), config, 1.0))
    ((request, _, _),) = coordinator.opened
    with Image.open(io.BytesIO(request.params["reference_image"])) as reference:
        assert reference.size == (WIDTH, HEIGHT)
    units = [chunk for chunk in coordinator.appended if chunk.payload]
    assert [unit.seq for unit in units] == [0, 1]
    for unit in units:
        assert len(unit.payload["images"]) == FRAMES_PER_BLOCK
        assert not any(unit.payload["pcm"])
        with Image.open(io.BytesIO(unit.payload["images"][0])) as frame:
            assert frame.size == (WIDTH, HEIGHT)


def test_a_warmup_sample_without_frames_is_refused_with_the_config(
    tmp_path: Path,
) -> None:
    (tmp_path / "frames").mkdir()
    (tmp_path / "audio.pcm").write_bytes(b"\0\0")
    with pytest.raises(ValidationError, match="no frames"):
        DuoPipelineConfig(
            model_path="/models/Duo-1.0-distill", warmup_sample_directory=str(tmp_path)
        )


def test_a_warmup_sample_without_audio_is_refused_with_the_config(
    tmp_path: Path,
) -> None:
    (tmp_path / "frames").mkdir()
    (tmp_path / "frames/000000.jpg").write_bytes(b"jpeg")
    with pytest.raises(ValidationError, match="no audio.pcm"):
        DuoPipelineConfig(
            model_path="/models/Duo-1.0-distill", warmup_sample_directory=str(tmp_path)
        )
