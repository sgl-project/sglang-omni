from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import test_client_playback_clock
from gateway import server

CLIENT_HTML = Path(__file__).resolve().parent.parent / "client_xpu" / "index.html"
HARNESS_JS = r"""
const fs = require("fs");
const vm = require("vm");
const script = fs.readFileSync(process.argv[1], "utf8").match(/<script>([\s\S]*?)<\/script>/)[1];
const elements = new Map();
const makeElement = (id) => ({
  id, children: [], style: {}, className: "", textContent: "", value: "", hidden: false, scrollTop: 0, scrollHeight: 0,
  canvas: { width: 1280, height: 800 },
  set innerHTML(html) { if (html === "") this.children = []; this.html = html; },
  get innerHTML() { return this.html || ""; },
  prepend(child) { this.children.unshift(child); },
  appendChild(child) { this.children.push(child); },
  getContext() { return { canvas: this.canvas, clearRect() {}, beginPath() {}, arc() {}, stroke() {}, fillText() {} }; },
});
const $ = (id) => { if (!elements.has(id)) elements.set(id, makeElement(id)); return elements.get(id); };
const sockets = [], timers = [], frames = [], tracks = [];
let now = 0, permission = "granted";
class FakeWebSocket {
  constructor(url) { this.url = url; this.readyState = 1; this.sent = []; sockets.push(this); }
  send(data) { this.sent.push(typeof data === "string" ? JSON.parse(data) : "binary"); }
}
class FakeAudioContext {
  constructor() { this.currentTime = 0; this.destination = {}; this.closed = false; }
  close() { this.closed = true; }
  createScriptProcessor() { const node = { connect() {}, disconnect() { node.disconnected = true; } }; FakeAudioContext.node = node; return node; }
  createMediaStreamSource() { return { connect() {} }; }
  createBuffer(channels, length, rate) { const data = new Float32Array(length); return { duration: length / rate, getChannelData: () => data }; }
  createBufferSource() { return { connect() {}, start() {} }; }
}
const sandbox = {
  document: { getElementById: $, createElement: makeElement },
  location: { host: "127.0.0.1:8900" },
  navigator: { mediaDevices: { async getUserMedia() {
    if (permission !== "granted") { const error = new Error("denied"); error.name = permission; throw error; }
    const track = { stopped: false, stop() { track.stopped = true; } }; tracks.push(track);
    return { getTracks: () => [track] };
  } } },
  WebSocket: FakeWebSocket, AudioContext: FakeAudioContext,
  addEventListener() {}, requestAnimationFrame(fn) { frames.push(fn); }, setTimeout(fn, ms) { timers.push({ fn, ms }); },
  performance: { now: () => now }, atob: (b64) => Buffer.from(b64, "base64").toString("binary"),
};
vm.runInNewContext(script, sandbox);
const tick = () => frames.pop()();
const receive = (event) => sockets[sockets.length - 1].onmessage({ data: JSON.stringify({ ts: 1000, ...event }) });
const bubbles = () => $("captions").children.map((d) => [d.className, d.body ? d.body.textContent : d.textContent]);
const out = {};

(async () => {
  receive({ type: "session", desktop: false, front: true, asr_model: "asr", executor_model: "llm", vision_model: "llm", voices: ["", "nezha"], voice: "", voice_state: "pending", browsers: ["chromium", "cdp"], browser: { engine: "chromium", state: "connected" } });
  out.engines = $("engine").children.map((o) => o.value);
  out.browserState = $("browserstate").textContent;
  out.front = $("frontstate").textContent;
  out.models = $("models").textContent;
  out.voices = [$("voice").children.map((o) => [o.value, o.textContent]), $("voicestate").textContent, $("sample").disabled];

  receive({ type: "speech_started" });
  receive({ type: "user_text", text: "open the", partial: true, live: true, utterance: 1 });
  receive({ type: "user_text", text: "open the", partial: true, utterance: 1, after_speech_ms: 300 });
  receive({ type: "user_text", text: "open the pricing", partial: true, live: true, utterance: 1 });
  out.liveCaption = bubbles();
  receive({ type: "speech_stopped" });
  receive({ type: "user_text", text: "open the pricing page", partial: false, utterance: 1, after_speech_ms: 480, ts: 5480 });
  out.finalCaption = bubbles();
  out.timeline = $("timeline").children.map((row) => row.children.map((cell) => cell.textContent));
  receive({ type: "task", text: "open the pricing page", route: "look", ts: 7000 });
  receive({ type: "action", step: 1, action: { action: "click", x: 5, y: 6, element: "Pricing" }, model_ms: 1200, exec_ms: 10, summary: {}, ts: 9000 });
  tick();
  out.working = [$("state").textContent, $("statedetail").textContent];
  out.timelineAfterAction = $("timeline").children.map((row) => row.children.map((cell) => cell.textContent));

  receive({ type: "front_response", state: "created" });
  receive({ type: "front_text", text: "Sure, " });
  receive({ type: "front_text", text: "one moment." });
  receive({ type: "front_response", state: "done" });
  receive({ type: "front_text", text: "Done." });
  receive({ type: "done", answer: "The price is 9 dollars." });
  out.replies = bubbles().slice(1);

  receive({ type: "speech_started" });
  receive({ type: "speech_stopped" });
  receive({ type: "user_text", text: "thanks", partial: true, utterance: 2, after_speech_ms: 900 });
  receive({ type: "user_text", text: "typed one", partial: false, utterance: null, after_speech_ms: 1 });
  receive({ type: "user_text", text: "typed two", partial: false, utterance: null, after_speech_ms: 1 });
  receive({ type: "ignored", text: "thanks" });
  out.secondTurn = bubbles().filter(([cls]) => cls.includes("you"));
  receive({ type: "voice", voice: "nezha", voices: ["", "nezha"], state: "applying" });
  out.applying = [$("voice").value, $("voicestate").textContent, $("sample").disabled];
  receive({ type: "voice", voice: "", voices: ["", "nezha"], state: "failed", refused: "nezha", message: "invalid PCM WAV reference" });
  out.refused = [$("voice").value, $("voicestate").textContent, bubbles().pop()[1]];
  receive({ type: "browser", state: "disconnected", reason: "the browser closed" });
  out.noBrowser = [$("browserstate").textContent, $("disconnect").disabled, $("go").disabled, $("stage").style.display, $("empty").textContent, bubbles().pop()[1]];
  receive({ type: "no_browser", text: "open the pricing page" });
  out.notActed = bubbles().pop()[1];
  receive({ type: "no_browser", text: "what time is it" });
  out.notedOnce = bubbles().filter(([cls]) => cls === "note").filter(([, text]) => text.startsWith("No browser")).length;
  receive({ type: "browser", engine: "chromium", state: "connected" });
  out.reattached = [$("browserstate").textContent, $("disconnect").disabled, $("go").disabled];

  permission = "NotAllowedError";
  await $("mic").onclick(); tick();
  out.denied = [$("micstate").textContent, $("micstate").className, $("mic").className];
  permission = "granted";
  await $("mic").onclick();
  FakeAudioContext.node.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(2048).fill(0.5) } });
  now = 100; tick();
  out.listening = [$("micstate").textContent, $("mic").textContent, $("state").textContent, $("meter").children[27].style.height];
  out.audioSent = sockets[0].sent.filter((m) => m === "binary").length;
  await $("mic").onclick(); tick();
  out.stopped = [$("micstate").textContent, $("mic").textContent, tracks[0].stopped, FakeAudioContext.node.disconnected, $("meter").children[27].style.height];
  out.micOff = sockets[0].sent.filter((m) => m !== "binary");

  $("url").value = "en.wikipedia.org"; $("gotoform").onsubmit({ preventDefault() {} });
  $("engine").value = "cdp"; $("attach").value = "http://127.0.0.1:9222"; $("connect").onclick();
  $("text").value = "Summarize this page"; $("textform").onsubmit({ preventDefault() {} });
  $("text").value = "   "; $("textform").onsubmit({ preventDefault() {} });
  $("voice").value = "nezha"; $("voice").onchange(); $("sample").onclick(); $("disconnect").onclick();
  out.sent = sockets[0].sent.filter((m) => m !== "binary").slice(out.micOff.length);

  sockets[0].readyState = 3; sockets[0].onclose(); tick();
  out.closed = [$("status").textContent, $("state").textContent, timers.length, timers[0].ms];
  timers[0].fn();
  out.sockets = sockets.length;
  sockets[1].onopen(); tick();
  out.reconnected = $("status").textContent;
  console.log(JSON.stringify(out));
})();
"""


@pytest.fixture(scope="module")
def page() -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run(
        [node, "-e", HARNESS_JS, str(CLIENT_HTML)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_session_fills_browser_choices_and_states(page):
    assert page["engines"] == ["chromium", "cdp"]
    assert page["browserState"] == "Connected: chromium"
    assert page["front"] == "Voice replies: connecting"
    assert page["models"] == "ASR asr · router llm"


def test_partial_and_final_subtitles_share_one_bubble(page):
    assert page["liveCaption"] == [["msg you live", "open the pricing"]]
    assert page["finalCaption"] == [["msg you", "open the pricing page"]]
    assert page["secondTurn"] == [
        ["msg you", "open the pricing page"],
        ["msg you", "thanks"],
        ["msg you", "typed one"],
        ["msg you", "typed two"],
    ]


def test_turn_timeline_counts_from_the_end_of_speech(page):
    assert page["timeline"] == [["Transcript shown", "0.48 s"]]
    assert page["timelineAfterAction"] == [
        ["Transcript shown", "0.48 s"],
        ["Task started", "2.00 s"],
        ["First action", "4.00 s"],
    ]
    assert page["working"] == ["Working", "Step 1: click “Pricing” (5, 6)"]


def test_reply_deltas_join_per_reply(page):
    assert page["replies"] == [
        ["msg front", "Sure, one moment."],
        ["msg front", "Done."],
        ["msg result", "The price is 9 dollars."],
    ]


def test_microphone_states(page):
    assert page["denied"][0].startswith("Microphone permission was denied")
    assert page["denied"][1:] == ["note err", ""]
    assert page["listening"] == [
        "Microphone on, audio streaming to the gateway",
        "Stop listening",
        "Listening",
        "38px",
    ]
    assert page["audioSent"] == 1
    assert page["stopped"] == ["Microphone off", "Start listening", True, True, "3px"]
    assert page["micOff"] == [{"type": "mic_off"}]


def test_controls_send_browser_and_task_messages(page):
    assert page["sent"] == [
        {"type": "goto", "url": "en.wikipedia.org"},
        {"type": "browser", "engine": "cdp", "address": "http://127.0.0.1:9222"},
        {"type": "text", "text": "Summarize this page"},
        {"type": "voice", "voice": "nezha"},
        {"type": "voice_sample", "voice": "nezha"},
        {"type": "browser_close"},
    ]


def test_voice_choice_shows_what_the_front_speaks_in(page):
    assert page["voices"] == [
        [["", "Model default"], ["nezha", "nezha"]],
        "Waiting for the voice server",
        True,
    ]
    assert page["applying"] == ["nezha", "Applying…", False]
    assert page["refused"] == [
        "",
        "Refused",
        "The voice server refused “nezha”: invalid PCM WAV reference; back to “Model default”.",
    ]


def test_voice_conversation_continues_without_a_browser(page):
    assert page["noBrowser"] == [
        "Not connected",
        True,
        True,
        "none",
        "No browser connected. Voice conversation works without one; connect a browser to give it tasks.",
        "Browser disconnected: the browser closed. Voice conversation continues.",
    ]
    assert page["notActed"].startswith("No browser is connected")
    assert page["notedOnce"] == 1
    assert page["reattached"] == ["Connected: chromium", False, False]


def test_closed_socket_reconnects(page):
    assert page["closed"] == ["Disconnected, retrying", "Disconnected", 1, 1000]
    assert page["sockets"] == 2
    assert page["reconnected"] == "Connected"


class XpuPlaybackClockTest(test_client_playback_clock.ClientPlaybackClockTest):
    def setUp(self) -> None:
        patcher = patch.object(test_client_playback_clock, "CLIENT_HTML", CLIENT_HTML)
        patcher.start()
        self.addCleanup(patcher.stop)


def test_gateway_serves_both_pages() -> None:
    original = CLIENT_HTML.parents[1] / "client" / "index.html"
    assert Path(asyncio.run(server.index()).path).resolve() == original
    assert Path(asyncio.run(server.xpu_index()).path).resolve() == CLIENT_HTML
