import importlib.util
import json
import signal
import socket
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
    assert "--executor-notes" in launch
    assert environment["EXECUTOR_API_KEY"] == KEY
    assert not {"SGLIVE_API_KEY", "VISION_API_KEY"} & environment.keys()
    if address:
        assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL"} & environment.keys()
    else:
        assert environment["ANTHROPIC_API_KEY"] == KEY
        assert environment["ANTHROPIC_BASE_URL"] == "https://api.anthropic.com"


@pytest.mark.parametrize(
    "address",
    [
        f"https://me:{KEY}@a.example/v1",
        f"https://a.example/v1?key={KEY}",
        f"{KEY}@a.example/v1",
        KEY,
        "http://[x/v1",
        "file:///v1",
    ],
)
def test_an_address_that_cannot_work_or_holds_a_key_is_refused(
    monkeypatch, address: str
) -> None:
    monkeypatch.setenv("SGLIVE_API_KEY", "")
    arguments = voxt_mac.parse(["--model", "m", "--base-url", address])
    with pytest.raises(voxt_mac.Refused) as refused:
        voxt_mac.model_settings(arguments)
    assert KEY not in str(refused.value)


def test_an_unknown_option_is_refused_without_its_value(capsys) -> None:
    with pytest.raises(SystemExit):
        voxt_mac.parse(["--api-key", KEY])
    assert KEY not in capsys.readouterr().err


def test_a_status_says_what_to_change() -> None:
    assert "key" in voxt_mac.explain(voxt_mac.VISION, 401)
    assert "pictures" in voxt_mac.explain(voxt_mac.VISION, 400)
    assert "pictures" not in voxt_mac.explain(voxt_mac.ROUTER, 400)
    assert "HTTP 503" in voxt_mac.explain(voxt_mac.ROUTER, 503)


@pytest.mark.parametrize("model", ["claude-nope", "other"])
def test_a_refusal_never_shows_the_reply_of_the_service(
    monkeypatch, capfd, model: str
) -> None:
    """The service sorts requests, and refuses the picture with the key in its reply."""

    class Service(BaseHTTPRequestHandler):
        def log_message(self, *arguments) -> None:
            pass

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            is_router = body["model"] == "router"
            reply = {"choices": [{"message": {"content": ""}}]} if is_router else KEY
            content = json.dumps(reply).encode()
            self.send_response(200 if is_router else 404)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Service)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("SGLIVE_API_KEY", KEY)
    address = f"http://127.0.0.1:{server.server_port}/v1"
    chosen = ["--model", model, "--router-model", "router", "--base-url", address]
    launch, environment = voxt_mac.model_settings(voxt_mac.parse(chosen))
    # Only the request, without the permissions of this Mac.
    code = (
        "import sys, runpy; script = runpy.run_path(sys.argv.pop(1));"
        "script['check'].__globals__['missing_permissions'] = lambda: [];"
        "sys.exit(script['check']())"
    )
    launch.remove("--desktop")
    command = [sys.executable, "-c", code, str(PATH), "--check", *launch]
    checked = subprocess.run(command, env=environment, capture_output=True, text=True)
    server.shutdown()
    server.server_close()
    assert checked.returncode == 1, checked.stderr
    assert "sees the screen: the address or the name of the model" in checked.stderr
    assert KEY not in checked.stderr + checked.stdout
    assert "Traceback" not in checked.stderr


def test_a_proxy_is_not_asked_about_this_mac(monkeypatch) -> None:
    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *arguments) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()

    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Gateway)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    assert voxt_mac.is_up(server.server_port)
    server.shutdown()
    server.server_close()


def test_another_port_is_taken_while_a_gateway_has_the_usual_one(monkeypatch) -> None:
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        monkeypatch.setattr(voxt_mac, "FIRST_PORT", other.getsockname()[1])
        assert voxt_mac.free_port() not in (0, other.getsockname()[1])


@pytest.mark.skipif(sys.platform == "win32", reason="has no SIGHUP")
def test_the_gateway_is_stopped_also_if_it_does_not_listen(monkeypatch) -> None:
    monkeypatch.setattr(voxt_mac, "STOP_S", 0.5)
    deaf = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(flush=True); time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", deaf], stdout=subprocess.PIPE)
    process.stdout.readline()
    before = {
        number: signal.getsignal(number)
        for number in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)
    }
    try:
        voxt_mac.stop(process)
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)
    assert process.poll() is not None
    process.stdout.close()
