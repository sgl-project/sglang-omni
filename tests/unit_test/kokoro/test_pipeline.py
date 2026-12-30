# SPDX-License-Identifier: Apache-2.0
"""Kokoro voice discovery and speech request boundaries."""

from pathlib import Path

import pytest

from sglang_omni.config.manager import ConfigManager
from sglang_omni.config.schema import MAX_SPEECH_INPUT_CHARS
from sglang_omni.models.kokoro.config import KokoroPipelineConfig
from sglang_omni.models.kokoro.request import KokoroSpeechRequestValidator
from sglang_omni.serve.speech_errors import SpeechAPIError
from sglang_omni.utils.imports import import_string


@pytest.fixture
def validator(tmp_path: Path) -> KokoroSpeechRequestValidator:
    directory = tmp_path / "voices"
    directory.mkdir()
    for name in ("bf_emma.pt", "af_heart.pt", "zf_xiaobei.pt", "af_heart.pt.bak"):
        (directory / name).touch()
    config = KokoroPipelineConfig(model_path=str(tmp_path))
    return KokoroSpeechRequestValidator(
        default_model=config.model_path,
        custom_voice_config=config.resolve_custom_voice_config(),
        supported_speech_fields=config.supported_speech_fields,
    )


def test_example_selects_kokoro() -> None:
    config = ConfigManager.from_file("examples/configs/kokoro.yaml").config
    assert isinstance(config, KokoroPipelineConfig)
    assert config.model_path == "hexgrad/Kokoro-82M"
    assert config.terminal_stages == ["synthesis"]
    assert (
        import_string(config.speech_request_validator_factory)
        is KokoroSpeechRequestValidator
    )


def test_missing_default_voice_fails_at_startup(tmp_path: Path) -> None:
    config = KokoroPipelineConfig(model_path=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="af_heart"):
        config.resolve_custom_voice_config()


def test_voice_discovery_and_native_speed(
    validator: KokoroSpeechRequestValidator,
) -> None:
    assert validator.custom_voice_config.speakers == (
        "af_heart",
        "bf_emma",
        "zf_xiaobei",
    )
    request = validator.parse_request(
        {"input": "Room 12", "speaker": "BF_EMMA", "speed": 1.25}
    )
    assert request.voice == "BF_EMMA"
    assert request.speed == 1.25
    assert validator.resolve_encode_speed(request) == 1.0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("voice", "../af_heart.pt"),
        ("voice", "jf_alpha"),
        ("input", "!!!"),
        ("input", "word " * (MAX_SPEECH_INPUT_CHARS // 5 + 1)),
        ("ref_audio", "/audio.wav"),
        ("temperature", 0.5),
    ],
)
def test_invalid_request_never_reaches_worker(
    validator: KokoroSpeechRequestValidator,
    stream: bool,
    field: str,
    value: str | float,
) -> None:
    with pytest.raises(SpeechAPIError) as error:
        validator.parse_request({"input": "Hello", "stream": stream, field: value})
    assert error.value.status_code == 400
    assert error.value.param == field


def test_mandarin_voice_requires_mandarin_text(
    validator: KokoroSpeechRequestValidator,
) -> None:
    request = validator.parse_request({"input": "\u4f60\u597d", "voice": "zf_xiaobei"})
    assert request.voice == "zf_xiaobei"
    with pytest.raises(SpeechAPIError, match="Mandarin"):
        validator.parse_request({"input": "Hello", "voice": "zf_xiaobei"})


@pytest.mark.parametrize(
    ("voice", "line", "unsupported"),
    [
        ("af_heart", "Hello", "\u7b49\u7b49\uff0c\u6539\u641c\u6545\u5bab\u3002"),
        ("zf_xiaobei", "\u4f60\u597d", "Hello"),
    ],
)
def test_every_spoken_line_must_match_the_voice(
    validator: KokoroSpeechRequestValidator,
    voice: str,
    line: str,
    unsupported: str,
) -> None:
    with pytest.raises(SpeechAPIError) as error:
        validator.parse_request(
            {"input": f"{line}\n{unsupported}", "voice": voice, "stream": True}
        )
    assert error.value.status_code == 400
    assert error.value.param == "input"
    text = f"{line}\r\n  \n\uff11\uff12\uff13"
    assert validator.parse_request({"input": text, "voice": voice}).input == text


@pytest.mark.parametrize(("voice", "limit"), [("af_heart", 306), ("zf_xiaobei", 16)])
def test_numbers_exceeding_the_frontend_limit_are_rejected(
    validator: KokoroSpeechRequestValidator, voice: str, limit: int
) -> None:
    validator.parse_request({"input": "9" * limit, "voice": voice})
    with pytest.raises(SpeechAPIError, match="digits"):
        validator.parse_request({"input": "9" * (limit + 1), "voice": voice})
