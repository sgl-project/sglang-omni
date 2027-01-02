"""The Intel XPU client: its routes and requests (gateway/xpu.py), its modules and its page (client_xpu)."""

import asyncio
import base64
import json
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from gateway import server, xpu
from gateway.front_hooks import FrontHooks
from gateway.front_voice import VoiceFront
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import Page, WebSocketRoute, async_playwright
from test_front_voice import recording

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "client_xpu"
ORIGIN = "http://127.0.0.1:8900"
OTHER_ORIGIN = {"origin": "http://other.example"}


@pytest.fixture
def client() -> TestClient:
    return TestClient(server.app, base_url=ORIGIN, client=("127.0.0.1", 50000))


@pytest.fixture
def hooks(monkeypatch: pytest.MonkeyPatch) -> Iterator[VoiceFront]:
    monkeypatch.delenv("FRONT_VOICE", raising=False)
    monkeypatch.delenv("FRONT_VOICE_DIR", raising=False)
    hooks = VoiceFront(Mock(close_front=AsyncMock()))
    hooks.add_recording("bajie", recording())
    monkeypatch.setattr(server.gateway, "hooks", hooks)
    monkeypatch.setattr(xpu, "FRONT_WS", "ws://127.0.0.1:28900/v1/realtime")
    yield hooks


@pytest.fixture
def model_server(monkeypatch: pytest.MonkeyPatch) -> Mock:
    answer = Mock(return_value=httpx.Response(500))
    http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(server.gateway, "http", http)
    return answer


def test_each_client_has_its_own_page(client: TestClient) -> None:
    assert client.get("/").content == (ROOT / "client" / "index.html").read_bytes()
    page = client.get("/xpu")
    assert page.url.path == "/xpu/"
    assert page.content == (CLIENT / "index.html").read_bytes()


def test_only_browser_mode_has_the_client() -> None:
    code = (
        "import sys\n"
        "from gateway import config\n"
        "config.settings = config.from_command_line(sys.argv[1:])\n"
        "from gateway.server import app\n"
        "print(any(r.path.startswith('/xpu') for r in app.routes if hasattr(r, 'path')))\n"
    )
    for arguments, expected in (([], "True"), (["--client-screen"], "False")):
        shown = subprocess.run(
            [sys.executable, "-c", code, *arguments],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert shown.stdout.strip() == expected, shown.stderr


def test_every_asset_loads(client: TestClient) -> None:
    pending = ["index.html"]
    loaded = set()
    while pending:
        path = pending.pop()
        reply = client.get(f"/xpu/{path}")
        assert reply.status_code == 200, path
        loaded.add(path)
        folder = "js/" if path.startswith("js/") else ""
        for name in re.findall(r'(?:src|href|from|URL\() ?=? ?"([^"]+)"', reply.text):
            asset = folder + name.removeprefix("./")
            if not name.startswith(("/", "data:")) and asset not in loaded:
                pending.append(asset)
    assert loaded == {
        path.relative_to(CLIENT).as_posix()
        for path in CLIENT.rglob("*")
        if path.suffix in (".html", ".css", ".js")
    }


def test_config_repeats_what_the_router_server_reports(
    client: TestClient, model_server: Mock
) -> None:
    reported = {"device": "xpu", "tp_size": 4, "attention_backend": "intel_xpu"}
    model_server.return_value = httpx.Response(200, json=reported)
    config = client.get("/xpu/config").json()
    assert config["backend"] == {"device": "xpu", "cards": 4, "attention": "intel_xpu"}
    assert model_server.call_args.args[0].url.path == "/server_info"
    assert config["selectable"] is False and config["front"] is False


@pytest.mark.parametrize(
    "reply", [httpx.Response(404), httpx.Response(200, json={"model": "other"})]
)
def test_config_guesses_no_device(
    client: TestClient, model_server: Mock, reply: httpx.Response
) -> None:
    model_server.return_value = reply
    assert client.get("/xpu/config").json()["backend"] is None


def test_a_hosted_router_is_not_asked(
    client: TestClient, model_server: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(xpu, "EXECUTOR_URL", "https://api.example.com/v1")
    assert client.get("/xpu/config").json()["backend"] is None
    model_server.assert_not_called()


def test_voice_is_selected_and_uploaded(client: TestClient, hooks: VoiceFront) -> None:
    selected = client.post("/xpu/voice", params={"voice": "bajie"}).json()
    assert selected == {"selectable": True, "voice": "bajie", "voices": ["", "bajie"]}
    hooks.gateway.start_front.assert_called_once_with()
    uploaded = client.post(
        "/xpu/recording", params={"name": "me"}, content=recording(seconds=2)
    ).json()
    assert uploaded["voice"] == "me (uploaded)"
    assert hooks.recordings["me (uploaded)"] == recording(seconds=2)
    sample = client.get("/xpu/sample", params={"voice": "bajie"})
    assert sample.content == hooks.recordings["bajie"]
    assert client.get("/xpu/sample", params={"voice": "nobody"}).status_code == 404
    assert client.post("/xpu/voice").json()["voice"] == ""


def test_clear_forgets_the_session(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = Mock(stop=AsyncMock(), close_front=AsyncMock())
    names = ("stop", "forget_conversations", "close_front", "start_front")
    for name in names:
        monkeypatch.setattr(server.gateway, name, getattr(calls, name))
    assert client.post("/xpu/clear").status_code == 200
    assert [call[0] for call in calls.mock_calls] == list(names)


def test_unusable_voice_changes_nothing(client: TestClient, hooks: VoiceFront) -> None:
    assert client.post("/xpu/voice", params={"voice": "nobody"}).status_code == 404
    refused = client.post("/xpu/recording", params={"name": "me"}, content=b"text")
    assert refused.status_code == 422 and "not a WAV file" in refused.json()["detail"]
    large = client.post(
        "/xpu/recording", params={"name": "me"}, content=bytes(1024 * 1024 + 1)
    )
    assert large.status_code == 413
    assert hooks.voice == "" and list(hooks.recordings) == ["bajie"]
    hooks.gateway.start_front.assert_not_called()


def test_voice_needs_the_hook(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.gateway, "hooks", FrontHooks(server.gateway))
    monkeypatch.setattr(xpu, "FRONT_WS", "ws://127.0.0.1:28900/v1/realtime")
    assert client.post("/xpu/voice").status_code == 409


def test_caption_is_only_returned(
    client: TestClient, model_server: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(server.gateway, "broadcast", AsyncMock())
    model_server.return_value = httpx.Response(200, json={"text": "Fill in"})
    reply = client.post("/xpu/caption", content=bytes(3200))
    assert reply.json() == {"text": "Fill in"}
    told = [call.args[0] for call in server.gateway.broadcast.await_args_list]
    assert [(e["type"], e["stage"]) for e in told] == [("asr_timing", "partial")]
    assert server.gateway.samples["asr_ms"] == []
    model_server.return_value = httpx.Response(400)
    assert client.post("/xpu/caption", content=bytes(3200)).status_code == 502
    large = bytes(xpu.MAX_CAPTION_BYTES + 1)
    assert client.post("/xpu/caption", content=large).status_code == 413


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/xpu/config"),
        ("GET", "/xpu/sample?voice=bajie"),
        ("POST", "/xpu/clear"),
        ("POST", "/xpu/voice"),
        ("POST", "/xpu/recording?name=me"),
        ("POST", "/xpu/caption"),
    ],
)
def test_other_sites_are_refused(
    client: TestClient, hooks: VoiceFront, method: str, path: str
) -> None:
    assert client.request(method, path, headers=OTHER_ORIGIN).status_code == 403


# Under Playwright, Chromium never finishes loading an AudioWorklet module.
STUB_WORKLET = """
AudioWorklet.prototype.addModule = async () => {};
window.AudioWorkletNode = class extends GainNode {
  constructor(context) {
    super(context);
    this.port = {};
    setInterval(() => this.port.onmessage?.({ data: new Int16Array(2048).fill(3000).buffer }), 100);
  }
};
"""


def run_module(tmp_path: Path, script: str) -> None:
    shutil.copytree(CLIENT / "js", tmp_path / "js")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "test.js").write_text('import assert from "node:assert";\n' + script)
    done = subprocess.run(
        ["node", str(tmp_path / "test.js")], capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stderr


needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is missing")


@needs_node
def test_backend_and_voice_texts(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
import { describeBackend, describeVoice } from "./js/config.js";
assert.deepEqual(describeBackend({ device: "xpu", cards: 4, attention: "intel_xpu" }), { text: "Router on xpu, 4 cards, intel_xpu attention", state: "good" });
assert.equal(describeBackend({ device: "cuda", cards: 1, attention: "default" }).state, "bad");
assert.equal(describeBackend(null).text, "Backend: device not reported");
assert.match(describeVoice({ front: false }), /--front-ws/);
assert.match(describeVoice({ front: true, selectable: false }), /VoiceFront/);
assert.equal(describeVoice({ front: true, selectable: true, voice: "" }), "Speaking as: model default.");
""",
    )


@needs_node
def test_connection_recovers_and_stays_closed_when_asked(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
const sockets = [], timers = [], states = [], events = [];
globalThis.WebSocket = class {
  constructor(url) { this.url = url; this.readyState = 0; this.sent = []; sockets.push(this); }
  send(data) { this.sent.push(data); }
  close() { this.readyState = 3; this.onclose({ code: 1000 }); }
  accept() { this.readyState = 1; this.onopen(); }
  fail(code) { this.readyState = 3; this.onclose({ code }); }
};
globalThis.setTimeout = (run, pause) => timers.push({ run, pause });
globalThis.clearTimeout = () => {};
const { Connection } = await import("./js/connection.js");
const connection = new Connection("ws://gateway/ws", (event) => events.push(event), (state) => states.push(state));
connection.connect();
assert.equal(connection.send({ type: "stop" }), false);
sockets[0].accept();
sockets[0].onmessage({ data: '{"type":"ready"}' });
assert.deepEqual(events, [{ type: "ready" }]);
connection.send({ type: "stop" });
connection.send(new ArrayBuffer(4));
assert.deepEqual(sockets[0].sent, ['{"type":"stop"}', new ArrayBuffer(4)]);
sockets[0].fail(1006);
for (let i = 1; i <= 6; i++) { timers.at(-1).run(); sockets[i].fail(1006); }
assert.deepEqual(timers.map((timer) => timer.pause), [500, 1000, 2000, 4000, 8000, 8000, 8000]);
timers.at(-1).run();
sockets[7].accept();
sockets[7].fail(1006);
assert.equal(timers.at(-1).pause, 500);
timers.at(-1).run();
connection.disconnect();
assert.equal(states.at(-1), "offline");
assert.equal(timers.length, 8);
connection.connect();
sockets.at(-1).fail(4001);
assert.equal(states.at(-1), "in use");
assert.equal(timers.length, 8);
""",
    )


@needs_node
def test_audio_conversion(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
import { writeFileSync } from "node:fs";
import { Player, decodePcm, encodeWav, joinWords, level } from "./js/audio.js";
assert.equal([" Sure, I'", " ll fill", " it in", "."].reduce(joinWords, ""), "Sure, I'll fill it in.");
assert.equal(["Okay, I'll fill", "in the form now.", "The", "name"].reduce(joinWords, ""), "Okay, I'll fill in the form now. The name");
assert.equal(["好的", "，正在", "搜索"].reduce(joinWords, ""), "好的，正在搜索");
const starts = [];
globalThis.AudioContext = class {
  sampleRate = 24000; currentTime = 10; destination = null;
  createBuffer(channels, samples, rate) { return { duration: samples / rate, copyToChannel() {} }; }
  createBufferSource() { return { connect() {}, start: (at) => starts.push(Number(at.toFixed(2))) }; }
  close() {}
};
const player = new Player();
const silence = (seconds) => Buffer.alloc(seconds * 48000).toString("base64");
player.play(silence(0.1), 24000); player.play(silence(1), 24000); player.play(silence(1), 24000);
assert.deepEqual(starts, [11, 11.1, 12.1]);
player.context.currentTime = 20; player.play(silence(1), 24000);
assert.equal(starts.at(-1), 20.25);
const pcm = new Int16Array([0, 16384, -32768]);
assert.deepEqual([...decodePcm(Buffer.from(pcm.buffer).toString("base64"))], [0, 0.5, -1]);
assert.equal(level(new Int16Array([16384, -16384]).buffer), 0.5);
assert.equal(level(new ArrayBuffer(0)), 0);
writeFileSync(new URL("voice.wav", import.meta.url), Buffer.from(encodeWav(new Float32Array(16000).fill(0.5), 16000)));
""",
    )
    xpu.VoiceFront(Mock()).add_recording("me", (tmp_path / "voice.wav").read_bytes())


@needs_node
def test_microphone_frames_keep_every_sample(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
let Processor;
const frames = [];
globalThis.AudioWorkletProcessor = class { port = { postMessage: (frame) => frames.push(new Int16Array(frame.slice(0))) }; };
globalThis.registerProcessor = (name, processor) => { Processor = processor; };
await import("./js/microphone-worklet.js");
const processor = new Processor();
for (let block = 0; block < 33; block++) processor.process([[new Float32Array(128).fill(block < 16 ? 0.5 : -2)]]);
assert.equal(processor.process([[]]), true);
assert.deepEqual(frames.map((frame) => frame.length), [2048, 2048]);
assert.deepEqual([frames[0][0], frames[0][2047], frames[1][0]], [16383, 16383, -32767]);
""",
    )


@needs_node
def test_keys_and_suggestions(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
import { keyMessage } from "./js/screen.js";
import { suggestionsFor } from "./js/suggestions.js";
const press = (key, more = {}) => keyMessage({ key, code: "", keyCode: 0, ...more }, true);
assert.equal(press("a").text, "a");
assert.equal(press("Enter").text, "\\r");
assert.deepEqual([press("A", { shiftKey: true }).text, press("A", { shiftKey: true }).modifiers], ["A", 8]);
assert.deepEqual([press("a", { ctrlKey: true }).text, press("a", { ctrlKey: true }).modifiers], ["", 2]);
const altGr = press("@", { ctrlKey: true, altKey: true, getModifierState: () => true });
assert.deepEqual([altGr.text, altGr.modifiers], ["@", 0]);
assert.equal(keyMessage({ key: "a", code: "", keyCode: 0 }, false).text, "");
assert.match(suggestionsFor({ url: "file:///form.html", home: true })[0], /Fill in the form/);
assert.match(suggestionsFor({ url: "https://en.wikipedia.org/wiki/A", home: false })[0], /Search for/);
assert.equal(suggestionsFor({ url: "https://notwikipedia.org", home: false })[0], "Summarize this page");
assert.equal(suggestionsFor({ url: "", home: false }).length, 4);
""",
    )


@needs_node
def test_live_subtitles_and_timing(tmp_path: Path) -> None:
    run_module(
        tmp_path,
        """
let now = 0;
Object.defineProperty(performance, "now", { value: () => now });
const { LiveSubtitles } = await import("./js/subtitles.js");
const { TurnTiming } = await import("./js/timing.js");
const asked = [], shown = [];
const subtitles = new LiveSubtitles((pcm) => new Promise((resolve, reject) => asked.push({ pcm, resolve, reject })), (text) => shown.push(text));
const settle = () => new Promise((resolve) => setImmediate(resolve));
const hear = (at) => { now = at; subtitles.add(new ArrayBuffer(4096)); };
subtitles.begin(); hear(1500);
assert.equal(asked.length, 0);
subtitles.enabled = true;
hear(1600); hear(3000);
assert.equal(asked.length, 1);
assert.equal(asked[0].pcm.size, 2 * 4096);
asked[0].resolve({ text: "Fill" }); await settle();
hear(3100); asked[1].reject(new Error("HTTP 502")); await settle();
hear(4200); subtitles.end(); asked[2].resolve({ text: "late" }); await settle();
assert.deepEqual(shown, ["Fill"]);
for (let i = 0; i < 20; i++) hear(9000);
assert.equal(subtitles.frames.length, 4);

const timing = new TurnTiming();
timing.markVoice(0);
timing.reset();
timing.markVoice(500);
assert.deepEqual(timing.rows(), []);
timing.start(1000);
timing.mark("transcript", 1200); timing.mark("transcript", 5000); timing.markVoice(2600);
assert.deepEqual(timing.rows(), [["Transcript", "0.2 s"], ["First reply audio", "1.6 s"]]);
""",
    )


# A white picture of 2 x 1 pixels.
PICTURE = base64.b64decode(
    "R0lGODlhAgABAIAAAP///wAAACH5BAAAAAAALAAAAAACAAEAAAICBAoAOw=="
)


async def serve_page(
    page: Page, client: TestClient, sockets: list, screens: list[dict]
) -> list[str]:
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))

    async def answer(route) -> None:
        request = route.request
        url = request.url.removeprefix(ORIGIN)
        reply = await asyncio.to_thread(
            client.request, request.method, url, content=request.post_data_buffer
        )
        await route.fulfill(
            status=reply.status_code,
            body=reply.content,
            content_type=reply.headers["content-type"],
        )

    def accept(socket: WebSocketRoute) -> None:
        received: list[str | bytes] = []
        socket.on_message(received.append)
        sockets.append((socket, received))

    await page.route(f"{ORIGIN}/**", answer)

    def show(socket: WebSocketRoute) -> None:
        socket.on_message(lambda data: screens.append(json.loads(data)))
        page_state = {"url": "", "tabs": ["Form"], "active": 0, "home": True}
        socket.send(json.dumps({"type": "page", **page_state}))
        socket.send(PICTURE)

    await page.route_web_socket(re.compile("/ws$"), accept)
    await page.route_web_socket(re.compile("/xpu/screen$"), show)
    await page.goto(f"{ORIGIN}/xpu/")
    return errors


async def drive_page(client: TestClient, hooks: VoiceFront) -> None:
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(
                args=[
                    "--use-fake-ui-for-media-stream",
                    "--use-fake-device-for-media-stream",
                ]
            )
        except PlaywrightError as exc:
            pytest.skip(f"no Chromium for Playwright: {exc}")
        page = await browser.new_page()
        page.set_default_timeout(10000)
        sockets: list[tuple[WebSocketRoute, list[str | bytes]]] = []
        await page.add_init_script(STUB_WORKLET)
        screens: list[dict] = []
        errors = await serve_page(page, client, sockets, screens)

        async def shows(selector: str, text: str) -> None:
            await page.locator(selector, has_text=text).first.wait_for()

        await shows("#connection", "Connected")
        await shows("#backend", "Router on xpu, 4 cards")
        socket, received = sockets[0]

        def tell(**event: object) -> None:
            socket.send(json.dumps(event))

        async def sent(**event: object) -> None:
            async with asyncio.timeout(10):
                while event not in screens:
                    await asyncio.sleep(0.02)

        await page.locator("#screenPlaceholder").wait_for(state="hidden")
        await page.locator("#suggestions button").first.click()
        assert (await page.input_value("#text")).startswith("Fill in the form")
        await page.fill("#address", "en.wikipedia.org")
        await page.click("#go")
        await sent(type="open", url="en.wikipedia.org")
        await page.click("#input")
        await page.keyboard.press("k")
        async with asyncio.timeout(10):
            while not {"move", "down", "up", "key"} <= {e["type"] for e in screens}:
                await asyncio.sleep(0.02)
        pressed = next(event for event in screens if event["type"] == "down")
        assert (round(pressed["x"]), round(pressed["y"])) == (640, 400)
        assert [e["text"] for e in screens if e["type"] == "key"][0] == "k"

        tell(type="front_ready", delegate=False)
        await shows("#front", "ready")
        await page.click("#microphone")
        await shows("#microphoneState", "Listening")
        await page.wait_for_function(
            "parseFloat(document.getElementById('meter').lastChild.style.height) > 3"
        )
        assert any(isinstance(data, bytes) and len(data) == 4096 for data in received)
        assert {"type": "mic_state", "active": True, "pending": False} in [
            json.loads(data) for data in received if isinstance(data, str)
        ]

        tell(type="speech_started")
        tell(type="speech_stopped")
        tell(type="user_text", text="Submit", partial=False, caption_id=0)
        tell(type="speech_started")
        tell(type="speech_stopped")
        tell(type="user_text", text="Submit the form", partial=False, caption_id=0)
        tell(type="task", text="Submit the form", route="look")
        pcm = base64.b64encode(bytes(4800)).decode()
        tell(type="front_audio", pcm=pcm)
        tell(type="front_text", text="On it.")
        tell(
            type="confirm_request",
            id=7,
            desktop=False,
            action={"action": "click", "element": "Submit"},
        )
        await shows("#captions .you", "Submit the form")
        assert await page.locator("#captions .you").count() == 1
        await shows("#captions", "On it.")
        await shows("#state", "Waiting for confirmation")
        await shows("#timing", "First reply audio")
        await shows("#confirmText", "click Submit?")
        await page.click("#yes")
        tell(type="done", status="completed", answer="Submitted.")
        await shows("#taskState", "Done")
        assert {"type": "confirm", "id": 7, "ok": True} in [
            json.loads(data) for data in received if isinstance(data, str)
        ]

        await page.select_option("#voice", "bajie")
        await shows("#voiceState", "Speaking as: bajie.")
        assert hooks.voice == "bajie"
        await page.set_input_files(
            "#recording",
            {
                "name": "me.wav",
                "mimeType": "audio/wav",
                "buffer": recording(rate=48000),
            },
        )
        await shows("#voiceState", "Speaking as: me (uploaded).")
        await page.set_input_files(
            "#recording", {"name": "me.txt", "mimeType": "audio/wav", "buffer": b"text"}
        )
        await shows("#voiceState", "The voice was not changed")
        assert hooks.voice == "me (uploaded)"

        for _ in range(2):
            refused = {"type": "error", "error": {"message": "frame refused"}}
            tell(type="front_event", event=refused)
        tell(type="error", message="front: InvalidStatus: HTTP 503")
        await shows("#front", "retrying")
        assert await page.locator("#captions .error").all_text_contents() == [
            "Voice front: frame refused"
        ]
        tell(type="front_ready", delegate=False)
        await shows("#front", "ready")
        tell(type="voice_page", page="another window")
        await shows("#microphoneState", "another window uses the voice")
        await page.click("#useVoice")
        await page.locator("#useVoice").wait_for(state="hidden")
        await page.click("#microphone")
        await shows("#microphoneState", "Listening")
        tell(type="mic_control", active=False, reason="microphone_in_use")
        await shows("#microphoneState", "in use in another window")
        await page.click("#microphone")
        await shows("#microphoneState", "Listening")
        tell(type="task", text="Submit the form", route="look")
        await shows("#taskState", "Working")
        await socket.close(code=1011)
        await shows("#microphoneState", "turned off because the connection closed")
        await shows("#connection", "Connected")
        await shows("#taskState", "Idle")
        assert len(sockets) == 2
        await page.click("#connect")
        await shows("#connection", "Disconnected")
        assert errors == []
        await browser.close()


def test_page_in_chromium(
    client: TestClient, hooks: VoiceFront, model_server: Mock
) -> None:
    reported = {"device": "xpu", "tp_size": 4, "attention_backend": "intel_xpu"}
    model_server.side_effect = lambda request: httpx.Response(200, json=reported)
    asyncio.run(drive_page(client, hooks))
