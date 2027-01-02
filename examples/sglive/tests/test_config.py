"""Launch arguments and the YAML file."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from gateway import config
from gateway.native_client import NativeDesktopClient

ROOT = Path(__file__).parent.parent


def test_argument_wins_over_file(tmp_path: Path) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text("max_steps: 30\nvad_rms: 700\nfront_ws: off\ndump_dir:\n")
    loaded = config.from_command_line(["--config", str(file), "--max-steps", "40"])
    assert (loaded.max_steps, loaded.vad_rms) == (40, 700)
    assert (loaded.front_ws, loaded.dump_dir, loaded.port) == ("", None, 8900)


def test_model_base_urls_ignore_trailing_slashes(tmp_path: Path) -> None:
    """The gateway appends paths and compares the vision and executor endpoints."""
    file = tmp_path / "sglive.yaml"
    file.write_text(
        "executor_base_url: http://router/v1/\nasr_base_url: http://asr/v1/\n"
    )
    loaded = config.from_command_line(
        ["--config", str(file), "--vision-base-url", "http://vision/v1/"]
    )
    assert loaded.executor_base_url == "http://router/v1"
    assert loaded.vision_base_url == "http://vision/v1"
    assert loaded.asr_base_url == "http://asr/v1"


def test_defaults_leave_the_front_off_and_vision_on_the_executor() -> None:
    loaded = config.from_command_line(["--executor-model", "m"])
    assert loaded.front_ws == loaded.tts_base_url == ""
    assert loaded.vision_model == "m"
    assert loaded.vision_base_url == loaded.executor_base_url
    assert config.from_command_line(["--vision-model", "v"]).vision_model == "v"


def test_speech_in_steps_defaults_on_and_can_be_disabled(tmp_path: Path) -> None:
    assert config.from_command_line([]).speech_in_steps
    assert not config.from_command_line(["--no-speech-in-steps"]).speech_in_steps
    file = tmp_path / "sglive.yaml"
    file.write_text("speech_in_steps: false\n")
    arguments = ["--config", str(file)]
    assert not config.from_command_line(arguments).speech_in_steps
    assert config.from_command_line([*arguments, "--speech-in-steps"]).speech_in_steps


def test_client_screen_needs_action_lines(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        config.from_command_line(["--client-screen", "--executor-style", "tools"])
    assert "--client-screen requires --executor-style line" in capsys.readouterr().err


@pytest.mark.parametrize("screen", ["--desktop", "--client-screen"])
def test_the_tick_style_needs_the_browser(screen: str) -> None:
    with pytest.raises(SystemExit):
        config.from_command_line([screen, "--executor-style", "tick"])


@pytest.mark.parametrize(
    ("file_value", "argument", "enabled"),
    [
        ("true", "--no-native-mic-voice-processing", False),
        ("false", "--native-mic-voice-processing", True),
    ],
)
def test_native_voice_processing_argument_overrides_the_file(
    tmp_path: Path, file_value: str, argument: str, enabled: bool
) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text(f"native_mic_voice_processing: {file_value}\n")
    loaded = config.from_command_line(["--config", str(file), argument])
    assert loaded.native_mic_voice_processing is enabled


def test_tts_options_and_command_line_overrides(tmp_path: Path) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text(
        "tts_base_url: http://speech/v1//\ntts_voice: original\n"
        "tts_model: clone\ntts_ref_audio: voice.wav\ntts_progress: false\n"
    )
    loaded = config.from_command_line(
        ["--config", str(file), "--tts-voice", "speaker", "--tts-ref-text", "Hello"]
    )
    assert loaded.tts_base_url == "http://speech/v1"
    assert (loaded.tts_model, loaded.tts_voice) == ("clone", "speaker")
    assert (loaded.tts_ref_audio, loaded.tts_ref_text) == ("voice.wav", "Hello")
    assert not loaded.tts_progress
    assert config.from_command_line(
        ["--config", str(file), "--tts-progress"]
    ).tts_progress
    disabled = config.from_command_line(
        [
            "--config",
            str(file),
            "--tts-base-url",
            " Off ",
            "--desktop",
            "--native-client",
        ]
    )
    assert disabled.tts_base_url == ""


@pytest.mark.parametrize("yaml_value", ["off", "false", '"OFF"'])
def test_yaml_can_disable_tts(tmp_path: Path, yaml_value: str) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text(f"tts_base_url: {yaml_value}\n")
    assert config.from_command_line(["--config", str(file)]).tts_base_url == ""


def test_tts_requires_audio_for_a_reference_transcript(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        config.from_command_line(["--tts-ref-text", "private transcript"])
    error = capsys.readouterr().err
    assert "--tts-ref-text requires --tts-ref-audio" in error
    assert "private transcript" not in error


@pytest.mark.parametrize(
    "line",
    [
        "max_step: 3",
        "max_steps: many",
        "- desktop",
        "off: 1",
        "executor_api_key: hunter2",
        "executor_api_key: hunter2: invalid",
        "executor_api_key: !hunter2 value",
        "executor_api_key: hunter2\x00",
        "tts_api_key: hunter2",
    ],
)
def test_a_bad_file_stops_the_start_without_showing_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str
) -> None:
    file = tmp_path / "sglive.yaml"
    file.write_text(line + "\n")
    with pytest.raises(SystemExit):
        config.from_command_line(["--config", str(file)])
    assert "hunter2" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("arguments", "shown"),
    [
        (["--max-step", "3"], "--max-step"),
        (["--executor-api-key", "hunter2"], "--executor-api-key"),
        (["--executor-api-key=hunter2"], "--executor-api-key"),
        (["--tts-api-key", "hunter2"], "--tts-api-key"),
        (["hunter2"], "extra values"),
    ],
)
def test_an_unknown_argument_stops_the_start_without_showing_its_value(
    capsys: pytest.CaptureFixture[str], arguments: list[str], shown: str
) -> None:
    with pytest.raises(SystemExit):
        config.from_command_line(arguments)
    error = capsys.readouterr().err
    assert error.endswith(f"unrecognized arguments: {shown}\n")
    assert "hunter2" not in error


@pytest.mark.parametrize(
    ("host", "url"),
    [
        ("0.0.0.0", "ws://127.0.0.1:9000/ws"),
        ("::1", "ws://[::1]:9000/ws"),
    ],
)
def test_native_client_url_follows_the_port(host: str, url: str) -> None:
    loaded = config.from_command_line(["--host", host, "--port", "9000"])
    assert loaded.native_client_url == url


def test_the_entry_point_sets_the_arguments_before_they_are_read() -> None:
    code = (
        "import runpy, sys, uvicorn\n"
        "def run(app, **options):\n"
        "    from gateway.executor import executor\n"
        "    from gateway import native_client\n"
        "    print(app, options['port'], executor.MAX_STEPS, native_client.NATIVE_MIC_VOICE_PROCESSING)\n"
        "uvicorn.run = run\n"
        "sys.argv = ['gateway', '--port', '9000', '--max-steps', '7', '--no-native-mic-voice-processing']\n"
        "runpy.run_module('gateway', run_name='__main__')\n"
    )
    shown = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert shown.stdout.split() == [
        "gateway.server:app",
        "9000",
        "7",
        "False",
    ], shown.stderr


@pytest.mark.parametrize(
    ("arguments", "expected_field"),
    [
        (["--port", "-1"], "port"),
        (["--port", "65536"], "port"),
        (["--cdp-port", "0"], "cdp_port"),
        (["--cdp-port", "-5"], "cdp_port"),
        (["--cdp-port", "65536"], "cdp_port"),
        (["--max-steps", "0"], "max_steps"),
        (["--max-steps", "-2"], "max_steps"),
        (["--max-steps", "301"], "max_steps"),
        (["--vad-rms", "0"], "vad_rms"),
        (["--vad-rms", "-10"], "vad_rms"),
        (["--vad-rms", "nan"], "vad_rms"),
        (["--vad-rms", "inf"], "vad_rms"),
        (["--vad-rms=-inf"], "vad_rms"),
        (["--ask-again-seconds", "0"], "ask_again_seconds"),
    ],
)
def test_invalid_numeric_arguments_are_rejected(
    capsys: pytest.CaptureFixture[str], arguments: list[str], expected_field: str
) -> None:
    """Ports, max_steps, and vad_rms must fail fast instead of breaking at runtime."""
    with pytest.raises(SystemExit):
        config.from_command_line(arguments)
    assert f"{expected_field}:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "expected_field"),
    [
        ("port: -1", "port"),
        ("port: 65536", "port"),
        ("port: true", "port"),
        ("port: false", "port"),
        ("port: on", "port"),
        ("cdp_port: 0", "cdp_port"),
        ("cdp_port: -5", "cdp_port"),
        ("cdp_port: 65536", "cdp_port"),
        ("cdp_port: true", "cdp_port"),
        ("cdp_port: on", "cdp_port"),
        ("max_steps: 0", "max_steps"),
        ("max_steps: 301", "max_steps"),
        ("max_steps: true", "max_steps"),
        ("max_steps: yes", "max_steps"),
        ("executor_screens: on", "executor_screens"),
        ("executor_screens: off", "executor_screens"),
        ("vad_rms: 0", "vad_rms"),
        ("vad_rms: .nan", "vad_rms"),
        ("vad_rms: .inf", "vad_rms"),
        ("vad_rms: -.inf", "vad_rms"),
        ("vad_rms: true", "vad_rms"),
        ("vad_rms: yes", "vad_rms"),
        ("reply_seconds: true", "reply_seconds"),
        ("ask_again_seconds: on", "ask_again_seconds"),
        ("tts_barge_in_min_seconds: off", "tts_barge_in_min_seconds"),
    ],
)
def test_invalid_numeric_yaml_values_are_rejected(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    line: str,
    expected_field: str,
) -> None:
    """Out-of-range, non-finite, or boolean YAML numbers must be rejected."""
    file = tmp_path / "sglive.yaml"
    file.write_text(line + "\n")
    with pytest.raises(SystemExit):
        config.from_command_line(["--config", str(file)])
    error = capsys.readouterr().err
    assert f"{expected_field}:" in error
    assert "Value error, " not in error


def test_numeric_boundary_values_are_accepted(tmp_path: Path) -> None:
    ephemeral = config.from_command_line(["--port", "0"])
    assert ephemeral.port == 0
    file = tmp_path / "ephemeral.yaml"
    file.write_text(
        "port: 0\nexecutor_screens: 0\nreply_seconds: 1\ntts_barge_in_min_seconds: 0\n"
    )
    loaded = config.from_command_line(["--config", str(file)])
    assert loaded.port == 0
    assert loaded.executor_screens == 0
    assert (loaded.reply_seconds, loaded.tts_barge_in_min_seconds) == (1, 0)
    low = config.from_command_line(
        ["--port", "1", "--cdp-port", "65535", "--max-steps", "1", "--vad-rms", "0.5"]
    )
    assert (low.port, low.cdp_port, low.max_steps, low.vad_rms) == (1, 65535, 1, 0.5)
    high = config.from_command_line(
        ["--port", "65535", "--cdp-port", "1", "--max-steps", "300"]
    )
    assert (high.port, high.cdp_port, high.max_steps) == (65535, 1, 300)


@pytest.mark.parametrize(
    ("arguments", "yaml_line"),
    [
        (["--front-ws", "OFF"], None),
        (["--front-ws", "Off"], None),
        (["--front-ws", " off "], None),
        ([], 'front_ws: "OFF"'),
        ([], 'front_ws: " Off "'),
        ([], "front_ws: OFF"),
        (["--front-ws", "OFF"], "front_ws: ws://127.0.0.1:28900/v1/realtime"),
        (
            ["--desktop", "--native-client", "--front-ws", "OFF"],
            "front_ws: ws://127.0.0.1:28900/v1/realtime",
        ),
    ],
)
def test_front_ws_off_is_case_insensitive(
    tmp_path: Path, arguments: list[str], yaml_line: str | None
) -> None:
    """Case variants of off must disable front_ws rather than become a literal URL."""
    if yaml_line is not None:
        file = tmp_path / "sglive.yaml"
        file.write_text(yaml_line + "\n")
        loaded = config.from_command_line(["--config", str(file), *arguments])
    else:
        loaded = config.from_command_line(arguments)
    assert loaded.front_ws == ""


def test_reply_seconds_is_unset_or_a_positive_number(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert config.from_command_line([]).reply_seconds is None
    assert config.from_command_line(["--reply-seconds", "20"]).reply_seconds == 20
    for value in ("0", "-1", "inf"):
        with pytest.raises(SystemExit):
            config.from_command_line([f"--reply-seconds={value}"])
        assert "reply_seconds" in capsys.readouterr().err


@pytest.mark.parametrize("color", ["pink", "#e0559", "#e0559aff", "e0559a", "#e0559g"])
def test_bar_color_is_six_hex_digits(color: str) -> None:
    assert config.from_command_line(["--bar-color", "#E0559a"]).bar_color == "#E0559a"
    with pytest.raises(SystemExit):
        config.from_command_line(["--bar-color", color])


def test_front_ws_url_is_preserved() -> None:
    url = "ws://127.0.0.1:28900/v1/realtime"
    assert config.from_command_line(["--front-ws", url]).front_ws == url


@pytest.mark.parametrize(
    ("arguments", "yaml_text", "expected_text"),
    [
        (["--native-client"], None, "--desktop"),
        (["--native-client", "--no-desktop"], "desktop: true\n", "--desktop"),
        (["--desktop", "--native-client", "--no-status-bar"], None, "--status-bar"),
        (["--desktop", "--native-client"], "status_bar: false\n", "--status-bar"),
        (["--desktop", "--native-client", "--port", "0"], None, "--port"),
        ([], "desktop: true\nnative_client: true\nport: 0\n", "--port"),
        (["--desktop", "--native-client", "--host", "192.168.1.5"], None, "--host"),
        (["--desktop", "--native-client", "--host", "127.0.0.2"], None, "--host"),
        (["--desktop", "--native-client", "--host", "[::1]"], None, "--host"),
        (["--desktop", "--native-client", "--host", "hunter2"], None, "--host"),
    ],
)
def test_native_client_rejects_incompatible_settings(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    yaml_text: str | None,
    expected_text: str,
) -> None:
    """Invalid native_client combinations must fail at config load without leaking values."""
    if yaml_text is not None:
        file = tmp_path / "sglive.yaml"
        file.write_text(yaml_text)
        arguments = ["--config", str(file), *arguments]
    else:
        pass
    with pytest.raises(SystemExit):
        config.from_command_line(arguments)
    error = capsys.readouterr().err
    assert expected_text in error
    assert "hunter2" not in error
    assert "error: :" not in error
    assert "Value error, " not in error


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--desktop"], True),
        (["--desktop", "--host", "0.0.0.0", "--front-ws", "OFF"], True),
        ([], False),
        (["--desktop", "--no-native-client"], False),
        (["--desktop", "--client-screen"], False),
        (["--desktop", "--supervised"], False),
        (["--desktop", "--no-status-bar"], False),
        (["--desktop", "--port", "0"], False),
        (["--desktop", "--host", "192.168.1.5"], False),
        (["--desktop", "--tts-base-url", "http://speech/v1"], True),
        (["--desktop", "--front-ws", "ws://127.0.0.1:28900/v1"], True),
    ],
)
def test_desktop_needs_no_web_page_unless_a_setting_does(
    arguments: list[str], expected: bool
) -> None:
    assert config.from_command_line(arguments).native_client is expected


@pytest.mark.parametrize(
    ("host", "front_ws"),
    [
        ("127.0.0.1", "off"),
        ("localhost", "OFF"),
        ("LOCALHOST", " Off "),
        ("::1", ""),
        ("0.0.0.0", "off"),
        ("::", "OFF"),
    ],
)
def test_native_client_accepts_desktop_loopback_hosts_and_off_front(
    host: str, front_ws: str
) -> None:
    loaded = config.from_command_line(
        ["--desktop", "--native-client", "--host", host, "--front-ws", front_ws]
    )
    assert (loaded.desktop, loaded.native_client, loaded.front_ws) == (True, True, "")
    assert NativeDesktopClient(loaded.native_client_url).url == loaded.native_client_url


@pytest.mark.parametrize(
    ("host", "is_allowed"),
    [
        ("127.0.0.1", True),
        ("LOCALHOST", True),
        ("::1", True),
        ("0.0.0.0", False),
        ("::", False),
        ("192.168.1.5", False),
    ],
)
def test_a_browser_profile_is_only_served_to_this_machine(
    capsys: pytest.CaptureFixture[str], host: str, is_allowed: bool
) -> None:
    arguments = ["--browser-profile", "profile", "--host", host]
    if is_allowed:
        assert config.from_command_line(arguments).browser_profile == "profile"
    else:
        with pytest.raises(SystemExit):
            config.from_command_line(arguments)
        assert "--browser-profile requires a loopback --host" in capsys.readouterr().err


def test_non_native_modes_keep_accepting_remote_host_and_front_ws() -> None:
    front = "ws://127.0.0.1:28900/v1/realtime"
    browser = config.from_command_line(["--host", "192.168.1.5", "--front-ws", front])
    desktop = config.from_command_line(
        ["--desktop", "--host", "192.168.1.5", "--front-ws", front]
    )
    assert (browser.host, browser.front_ws) == ("192.168.1.5", front)
    assert (desktop.desktop, desktop.host, desktop.front_ws) == (
        True,
        "192.168.1.5",
        front,
    )


def test_malformed_yaml_reports_location_without_source_values(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Malformed YAML should report its location without echoing source values."""
    file = tmp_path / "sglive.yaml"
    file.write_text("max_steps: 3\nexecutor_api_key: hunter2: invalid\n")
    with pytest.raises(SystemExit) as stopped:
        config.from_command_line(["--config", str(file)])
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    assert "--config: invalid YAML at line 2, column " in error
    assert "hunter2" not in error


def test_decision_options_resolve_at_session_start() -> None:
    script = """
import json, sys
from gateway import config
config.settings = config.from_command_line(sys.argv[1:])
from gateway.session import options as o
print(json.dumps([o.DECISION_URL, o.DECISION_MODEL, o.DECISION_REASONING,
                  o.DECISION_REQUEST_OPTIONS.key_variable if o.DECISION_REQUEST_OPTIONS else None]))
"""
    import json

    def resolve(*args: str) -> list:
        return json.loads(
            subprocess.check_output(
                [
                    sys.executable,
                    "-c",
                    script,
                    "--executor-base-url",
                    "http://router/v1",
                    "--executor-model",
                    "router",
                    "--executor-reasoning",
                    "high",
                    *args,
                ],
                cwd=ROOT,
            )
        )

    assert resolve() == ["http://router/v1", "router", "high", None]
    assert resolve("--decision-model", "other") == [
        "http://router/v1",
        "other",
        None,
        "EXECUTOR_API_KEY",
    ]
    assert resolve("--decision-base-url", "http://decision/v1/") == [
        "http://decision/v1",
        "router",
        None,
        "DECISION_API_KEY",
    ]
    assert resolve(
        "--decision-base-url",
        "http://decision/v1",
        "--decision-model",
        "other",
        "--decision-reasoning",
        "low",
    ) == ["http://decision/v1", "other", "low", "DECISION_API_KEY"]
