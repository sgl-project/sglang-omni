import importlib.util
import socket
import subprocess
import sys
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "scripts" / "voxt_mac.py"
SPEC = importlib.util.spec_from_file_location("voxt_mac", PATH)
voxt_mac = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(voxt_mac)
KEY = "not-a-real-key"


def make_app(folder: Path, content: bytes) -> Path:
    program = folder / "Voxt.app" / "Contents" / "MacOS" / "Voxt"
    program.parent.mkdir(parents=True)
    program.write_bytes(content)
    return folder / "Voxt.app"


def test_an_old_voxt_is_refused_with_the_place_of_a_new_one(tmp_path: Path) -> None:
    app = make_app(tmp_path / "old", b"nothing of the kind")
    with pytest.raises(voxt_mac.Refused, match="too old.*releases"):
        voxt_mac.find_app(str(app))
    app = make_app(tmp_path / "new", b"... VOXTNEW_SGLIVE ...")
    assert voxt_mac.find_app(str(app)) == app
    with pytest.raises(voxt_mac.Refused, match="No Voxt at"):
        voxt_mac.find_app(str(tmp_path / "Voxt.app"))


def test_every_open_voxt_is_found_and_its_helpers_are_not_apps() -> None:
    listing = """/sbin/launchd
/Applications/Voxt.app/Contents/MacOS/Voxt
/Applications/Voxt.app/Contents/Helpers/VoxtNewHelper
/Users/me/My Apps/Voxt SGLive.app/Contents/MacOS/Voxt SGLive
/Applications/Notes.app/Contents/MacOS/Notes"""
    assert voxt_mac.running_voxts(listing) == [
        "/Applications/Voxt.app",
        "/Users/me/My Apps/Voxt SGLive.app",
    ]


@pytest.mark.parametrize(
    "model, address", [("claude-some-model", ""), ("other", "http://127.0.0.1:1/v1")]
)
def test_the_key_is_in_the_environment_of_the_gateway_only(
    monkeypatch, model: str, address: str
) -> None:
    monkeypatch.setenv("SGLIVE_API_KEY", KEY)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.example")
    monkeypatch.setenv("VISION_API_KEY", "of-something-else")
    chosen = ["--model", model, *(["--base-url", address] if address else [])]
    launch, environment = voxt_mac.model_settings(voxt_mac.parse(chosen))
    assert KEY not in " ".join(launch)
    assert environment["EXECUTOR_API_KEY"] == KEY
    assert not {"SGLIVE_API_KEY", "VISION_API_KEY"} & environment.keys()
    if address:
        assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"} & environment.keys()
    else:
        assert environment["ANTHROPIC_API_KEY"] == KEY
        assert environment["ANTHROPIC_BASE_URL"] == "https://api.anthropic.com"


@pytest.mark.parametrize(
    "address", ["example.com/v1", f"https://me:{KEY}@a.example/v1", "file:///v1"]
)
def test_an_address_that_cannot_work_or_holds_a_key_is_refused(
    monkeypatch, address: str
) -> None:
    monkeypatch.setenv("SGLIVE_API_KEY", "")
    arguments = voxt_mac.parse(["--model", "m", "--base-url", address])
    with pytest.raises(voxt_mac.Refused) as refused:
        voxt_mac.model_settings(arguments)
    assert KEY not in str(refused.value)


def test_another_port_is_taken_while_a_gateway_has_the_usual_one(monkeypatch) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        monkeypatch.setattr(voxt_mac, "FIRST_PORT", other.getsockname()[1])
        assert voxt_mac.free_port() not in (0, other.getsockname()[1])


def test_the_gateway_is_stopped_also_if_it_does_not_listen(monkeypatch) -> None:
    monkeypatch.setattr(voxt_mac, "STOP_S", 0.5)
    deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", deaf], stdout=subprocess.PIPE)
    process.stdout.readline()
    voxt_mac.stop(process)
    assert process.poll() is not None
    process.stdout.close()
