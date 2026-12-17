# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.avtr.node import AVTR_STAGE
from sglang_omni.models.personaplex.avtr_config import AvtrPersonaPlexPipelineConfig
from sglang_omni.models.personaplex.realtime import build_session_request
from sglang_omni.models.personaplex.session_hooks import PERSONAPLEX_REPLY
from sglang_omni.models.speech_video_common.formats import JPEG_FRAME
from sglang_omni.proto.streams import PCM16, AudioPort

EXAMPLE = Path(__file__).parents[3] / "examples/configs/personaplex_session_avtr.yaml"


def test_the_example_feeds_both_sides_of_the_call_to_the_avatar_and_publishes_it_beside_the_reply():
    config = ConfigManager.from_file(str(EXAMPLE)).config
    assert type(config) is AvtrPersonaPlexPipelineConfig
    graph = config.session_graph()
    assert "speech_video" in graph.reading_nodes("input", PCM16)
    assert graph.reading_nodes("speech", PERSONAPLEX_REPLY) == ("speech_video",)
    assert graph.is_published("speech", PERSONAPLEX_REPLY)
    assert graph.is_published("speech_video", JPEG_FRAME)
    stage = config.stage_named(AVTR_STAGE)
    assert stage.gpu == 1
    assert (
        stage.factory.speech_sample_rate_hz,
        stage.factory.input_sample_rate_hz,
    ) == (24000, 24000)
    (port,) = config.plugin_output_ports()
    assert port.format == JPEG_FRAME


def test_the_avatar_holds_as_many_sessions_as_the_model():
    config = AvtrPersonaPlexPipelineConfig(model_path="personaplex", max_sessions=3)
    assert config.stage_factory_kwargs(AVTR_STAGE) == {
        "max_open_sessions": 3,
        "max_output_lead_ms": config.max_output_lead_ms,
        "timed_speech_format": PERSONAPLEX_REPLY,
    }
    assert "timed_speech_format" not in config.stage_factory_kwargs("code2wav")


def test_the_avatar_declares_the_user_audio_at_the_models_rate():
    config = AvtrPersonaPlexPipelineConfig(model_path="personaplex")
    assert config.stage_named(AVTR_STAGE).session_ports().input == (
        AudioPort(PCM16, 24000),
    )


def test_a_sessions_avatar_reaches_the_request():
    config = AvtrPersonaPlexPipelineConfig(model_path="personaplex")
    request = build_session_request(
        config, {"sglang": {"avatar": {"seed": 7, "guidance": {"identity": 3.0}}}}
    )
    assert request.params["avatar"] == {"seed": 7, "guidance": {"identity": 3.0}}
    assert "avatar" not in build_session_request(config, {}).params
