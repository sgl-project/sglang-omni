# SPDX-License-Identifier: Apache-2.0

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pytest
import yaml
from PIL import Image

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.runtime import resolve_stage_typed_kwargs
from sglang_omni.config.schema import PipelineConfig, ServiceConfig
from sglang_omni.models.musetalk.node import (
    SPEECH_VIDEO_STAGE,
    SpeechVideoFactoryArgs,
    speech_video_stage,
)
from sglang_omni.models.qwen3_omni.config import Qwen3OmniSessionPipelineConfig
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME, VIDEO
from sglang_omni.proto.session import ControlEdge
from sglang_omni.proto.streams import INTERRUPT, PCM16, PCM_F32, SESSION_CONTROL
from sglang_omni.serve import launcher

ROOT = Path(__file__).parents[3]
INKLING_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool/launch.yaml"
)
MUSETALK_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk/launch.yaml"
)
MUSETALK_ONE_GPU_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-vivian-tts-tool-musetalk-one-gpu/launch.yaml"
)
DRAMA3_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool/launch.yaml"
)
DRAMA3_MUSETALK_PROFILE = (
    ROOT
    / "examples/streaming_cascade/profiles/qwen3-asr-inkling-2-mini-drama3-vivian-tts-tool-musetalk/launch.yaml"
)
SPEECH_RATE_HZ = 24000
SPEECH_VIDEO_NODE = {
    "stages": [SPEECH_VIDEO_STAGE],
    "inputs": [
        "input:pcm16",
        "tts:pcm_f32le",
        "tts:session",
        {"kind": "control", "source": "dialog", "event": INTERRUPT},
    ],
}
SPEECH_VIDEO_FACTORY = {
    "speech_sample_rate_hz": SPEECH_RATE_HZ,
    "width": 512,
    "height": 512,
    "chunk_ms": 200,
    "render_lead_ms": 130,
}


def test_idle_motion_is_opt_in() -> None:
    stage = speech_video_stage()
    assert resolve_stage_typed_kwargs(stage)["idle_mode"] == "hold"
    stage.factory = SpeechVideoFactoryArgs(idle_mode="loop")
    assert resolve_stage_typed_kwargs(stage)["idle_mode"] == "loop"
    with pytest.raises(ValueError, match="idle_mode"):
        SpeechVideoFactoryArgs(idle_mode="invalid")


def profile_with_speech_video(tmp_path: Path, factory: dict) -> Path:
    profile = yaml.safe_load(INKLING_PROFILE.read_text())
    profile["stages"] = {SPEECH_VIDEO_STAGE: {"gpu": 1, "factory": factory}}
    profile["session_nodes"]["speech_video"] = SPEECH_VIDEO_NODE
    profile["session_publish"]["speech_video"] = [JPEG_FRAME]
    path = tmp_path / "launch.yaml"
    path.write_text(yaml.safe_dump(profile))
    return path


def test_a_cascade_feeds_the_agents_speech_to_the_node_and_publishes_an_input_timeline_port(
    tmp_path,
):
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, SPEECH_VIDEO_FACTORY))
    ).config
    graph = config.session_graph()
    assert "speech_video" in graph.reading_nodes("input", PCM16)
    assert "speech_video" in graph.reading_nodes("tts", PCM_F32)
    assert "speech_video" in graph.reading_nodes("tts", SESSION_CONTROL)
    assert ("speech_video", ControlEdge("dialog", INTERRUPT)) in graph.control_targets(
        "dialog", INTERRUPT
    )
    assert graph.publish["speech_video"] == (JPEG_FRAME,)
    assert graph.plugin_streams == frozenset({("speech_video", JPEG_FRAME)})
    (port,) = config.session_ports().plugin_output
    assert (port.modality, port.format) == (VIDEO, JPEG_FRAME)
    assert (port.params["fps"], port.params["width"], port.params["height"]) == (
        25,
        512,
        512,
    )
    assert port.params["chunk_ms"] == 200
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 130


def test_without_a_render_lead_a_reply_starts_one_chunk_ahead(tmp_path):
    factory = {
        key: value
        for key, value in SPEECH_VIDEO_FACTORY.items()
        if key != "render_lead_ms"
    }
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    (port,) = config.session_ports().plugin_output
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 200


@pytest.mark.parametrize(
    "musetalk_profile, audio_profile",
    [(MUSETALK_PROFILE, INKLING_PROFILE), (DRAMA3_MUSETALK_PROFILE, DRAMA3_PROFILE)],
)
def test_the_musetalk_profile_is_the_inkling_profile_with_a_speech_video_node_on_its_speech(
    musetalk_profile: Path, audio_profile: Path
):
    musetalk = yaml.safe_load(musetalk_profile.read_text())
    inkling = yaml.safe_load(audio_profile.read_text())
    stages = musetalk.pop("stages")
    stages.pop(SPEECH_VIDEO_STAGE)
    assert stages == inkling.pop("stages", {})
    assert musetalk["session_nodes"].pop("speech_video") == SPEECH_VIDEO_NODE
    assert musetalk["session_publish"].pop("speech_video") == [JPEG_FRAME]
    assert musetalk.pop("model_path") == str(musetalk_profile.parent.relative_to(ROOT))
    inkling.pop("model_path")
    assert musetalk == inkling
    config = ConfigManager.from_file(str(musetalk_profile)).config
    assert "speech_video" in config.session_graph().reading_nodes("tts", PCM_F32)
    (port,) = config.session_ports().plugin_output
    assert (port.params["width"], port.params["height"]) == (512, 512)
    assert port.params["reply_media_wait_ms"] == 200 + 80 + 80


def test_the_one_gpu_musetalk_profile_is_the_two_gpu_profile_with_every_model_on_gpu_0():
    one_gpu = yaml.safe_load(MUSETALK_ONE_GPU_PROFILE.read_text())
    two_gpu = yaml.safe_load(MUSETALK_PROFILE.read_text())
    assert one_gpu.pop("model_path") == str(
        MUSETALK_ONE_GPU_PROFILE.parent.relative_to(ROOT)
    )
    two_gpu.pop("model_path")
    assert one_gpu["stages"][SPEECH_VIDEO_STAGE].pop("gpu") == 0
    two_gpu["stages"][SPEECH_VIDEO_STAGE].pop("gpu")
    one_gpu_services = {
        service.pop("name"): service for service in one_gpu.pop("services")
    }
    two_gpu_services = {
        service.pop("name"): service for service in two_gpu.pop("services")
    }
    # note (wenyao): The speech models start before the chat model, so their fractions of the free memory buy the budgets they have on the two-GPU profile's second GPU.
    assert list(one_gpu_services) == ["asr", "tts", "chat"]
    chat_env = one_gpu_services["chat"]["env"]
    assert chat_env.pop("NVCC_APPEND_FLAGS") == "--split-compile=4"
    for name, one_gpu_service in one_gpu_services.items():
        assert one_gpu_service.pop("env") == {"CUDA_VISIBLE_DEVICES": "0"}
        two_gpu_services[name].pop("env")
    one_gpu_chat = one_gpu_services["chat"]["command"]
    two_gpu_chat = two_gpu_services["chat"]["command"]
    # note (wenyao): The one-GPU memory fit was measured with chat at 0.70.
    assert one_gpu_chat.pop(one_gpu_chat.index("--mem-fraction-static") + 1) == "0.70"
    two_gpu_chat.pop(two_gpu_chat.index("--mem-fraction-static") + 1)
    assert one_gpu_services == two_gpu_services
    assert one_gpu.pop("service_startup_policy", "sequential") == "sequential"
    assert two_gpu.pop("service_startup_policy") == "gpu_aware"
    assert one_gpu == two_gpu


def test_the_drama3_profile_is_the_inkling_profile_with_drama3_as_its_speech():
    # note (Wenyao Gao): the two profiles are an A/B of the speech model, so anything else they set must stay the same.
    drama3 = yaml.safe_load(DRAMA3_PROFILE.read_text())
    inkling = yaml.safe_load(INKLING_PROFILE.read_text())
    for profile in (drama3, inkling):
        profile.pop("model_path")
        profile["services"] = [s for s in profile["services"] if s["name"] != "tts"]
        for field in ("model", "language"):
            profile["session_nodes"]["tts"].pop(field)
    assert drama3 == inkling


def test_only_the_streaming_cascade_offers_the_speech_video_stage():
    assert SPEECH_VIDEO_STAGE not in Qwen3OmniSessionPipelineConfig.groups_by_stage()


class StageProcessesStarted(Exception):
    """Stops run_server where the stage processes, and with them the speech_video factory, would start."""


@pytest.fixture
def started_services(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the services a run_server call starts before its stage processes."""
    started: list[str] = []

    @asynccontextmanager
    async def record_services(
        services: list[ServiceConfig],
        service_startup_policy: Literal["sequential", "gpu_aware"],
    ) -> AsyncIterator[None]:
        started.extend(service.name for service in services)
        yield

    def start_stage_processes(pipeline_config: PipelineConfig) -> None:
        raise StageProcessesStarted(f"after the services {started}")

    monkeypatch.setattr(launcher, "find_available_port", lambda host, port: port)
    monkeypatch.setattr(launcher, "export_server_port", lambda port: None)
    monkeypatch.setattr(launcher, "ServiceProcesses", record_services)
    monkeypatch.setattr(launcher, "MultiProcessPipelineRunner", start_stage_processes)
    return started


def avatar_directory(directory: Path, frame_size: tuple[int, int] | None) -> str:
    (directory / "full_imgs").mkdir(parents=True)
    if frame_size is not None:
        Image.new("RGB", frame_size).save(directory / "full_imgs" / "00000000.png")
    else:
        pass
    return str(directory)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("has_avatar_dir", "frame_size", "refusal"),
    [
        (True, (64, 96), "is 512x768 at width 512, not 512x512"),
        (True, None, "is not a complete prepared MuseTalk avatar"),
        (False, None, "needs factory.avatar_dir"),
    ],
    ids=["another-aspect-ratio", "no-frames", "no-avatar"],
)
async def test_a_launch_refuses_an_avatar_the_profile_cannot_show_before_any_service_starts(
    tmp_path: Path,
    started_services: list[str],
    has_avatar_dir: bool,
    frame_size: tuple[int, int] | None,
    refusal: str,
) -> None:
    """A portrait of another aspect ratio was refused by the speech_video stage only after the launch had booted every service, 17 minutes on a cold start."""
    factory = dict(SPEECH_VIDEO_FACTORY)
    if has_avatar_dir:
        factory["avatar_dir"] = avatar_directory(tmp_path / "avatar", frame_size)
    else:
        pass
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    with pytest.raises(ValueError, match=refusal):
        await launcher.run_server(config)
    assert started_services == []


@pytest.mark.asyncio
async def test_a_launch_starts_the_services_for_an_avatar_of_the_profiles_aspect_ratio_at_another_resolution(
    tmp_path: Path, started_services: list[str]
) -> None:
    factory = {
        **SPEECH_VIDEO_FACTORY,
        "avatar_dir": avatar_directory(tmp_path / "avatar", (64, 64)),
    }
    config = ConfigManager.from_file(
        str(profile_with_speech_video(tmp_path, factory))
    ).config
    with pytest.raises(StageProcessesStarted):
        await launcher.run_server(config)
    assert started_services == ["chat", "asr", "tts"]
