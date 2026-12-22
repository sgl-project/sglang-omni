"""Regression tests for SGLive client playback, task status and microphone cleanup."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

CLIENT_HTML = Path(__file__).resolve().parent.parent / "client" / "index.html"

HARNESS_SETUP_JS = r"""
const fs = require("fs");
const vm = require("vm");

const html = fs.readFileSync(process.argv[1], "utf8");
const match = html.match(/<script>([\s\S]*?)<\/script>/);
if (!match) {
  throw new Error("Could not find inline <script> in client/index.html");
}

const elements = new Map();
const makeElement = (id) => ({
  id,
  children: [],
  style: {},
  dataset: {},
  _text: "",
  get textContent() { return this._text; },
  set textContent(value) { this._text = value; this.children.length = 0; },
  innerHTML: "",
  value: "",
  hidden: false,
  disabled: false,
  onclick: null,
  onload: null,
  onsubmit: null,
  canvas: { width: 1280, height: 800 },
  prepend(child) { this.children.unshift(child); },
  appendChild(child) { this.children.push(child); },
  get firstChild() {
    const arr = this.children;
    return arr.length ? { remove() { arr.shift(); } } : null;
  },
  get lastChild() {
    const arr = this.children;
    return arr.length ? { remove() { arr.pop(); } } : null;
  },
  getContext() {
    return {
      canvas: this.canvas,
      clearRect() {},
      beginPath() {},
      arc() {},
      stroke() {},
      fillText() {},
    };
  },
});

const getElement = (id) => {
  if (!elements.has(id)) elements.set(id, makeElement(id));
  return elements.get(id);
};

const listeners = new Map();
const sent = [];
let activeWs = null;
const contexts = [];
let firstBuffer;

class FakeWebSocket {
  constructor() {
    this.binaryType = "";
    this.readyState = 1;
    this.onmessage = null;
    this.onopen = null;
    this.onclose = null;
    this.oncloseCount = 0;
    activeWs = this;
  }
  send(data) {
    sent.push(JSON.parse(data));
  }
  close() {
    this.readyState = 3;
    this.oncloseCount++;
    if (this.onclose) this.onclose();
  }
}

class FakeAudioContext {
  constructor(opts) {
    this.sampleRate = opts.sampleRate;
    this.currentTime = 0;
    this.closed = 0;
    this.starts = [];
    this.disconnected = 0;
    this.destination = {};
    contexts.push(this);
  }
  close() {
    this.closed += 1;
  }
  createScriptProcessor() {
    return { connect() {}, disconnect: () => this.disconnected++, onaudioprocess: null };
  }
  createMediaStreamSource() {
    return { connect() {}, disconnect: () => this.disconnected++ };
  }
  createBuffer(channels, length, sampleRate) {
    const data = new Float32Array(length);
    firstBuffer ??= data;
    return {
      duration: length / sampleRate,
      getChannelData: () => data,
    };
  }
  createBufferSource() {
    const ctx = this;
    return {
      buffer: null,
      connect() {},
      start(when) {
        ctx.starts.push(when);
      },
    };
  }
}

const sandbox = {
  document: {
    getElementById: getElement,
    createElement: (tag) => makeElement(tag),
  },
  location: { host: "localhost:8000" },
  WebSocket: FakeWebSocket,
  AudioContext: FakeAudioContext,
  addEventListener(type, fn) {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(fn);
  },
  requestAnimationFrame() {},
  performance: { now: () => 0 },
  setTimeout,
  clearTimeout,
  atob: (b64) => Buffer.from(b64, "base64").toString("binary"),
  Uint8Array,
  Int16Array,
  Float32Array,
  JSON,
  Math,
  Object,
};

vm.runInNewContext(match[1], sandbox, { filename: "client/index.html" });
"""

PLAYBACK_SCENARIO_JS = r"""
const makePcmBase64 = (durationSec, sampleRate = 24000) => {
  const samples = Math.round(durationSec * sampleRate);
  const data = Buffer.alloc(samples * 2);
  [-32768, -1, 0, 1, 32767].forEach((value, i) => data.writeInt16LE(value, 2 * i));
  return data.toString("base64");
};

const sendAudio = (durationSec) => {
  activeWs.onmessage({
    data: JSON.stringify({ type: "front_audio", pcm: makePcmBase64(durationSec) }),
  });
};

const dispatchKey = (key) => {
  for (const fn of listeners.get("keydown") || []) {
    fn({ key });
  }
};
"""

LOCAL_STOP_JS = r"""
// Cycle 1: initial playback semantics (immediate start, back-to-back queueing, jump forward after gap)
sendAudio(0.5);
const ctx0 = contexts[0];
ctx0.currentTime = 0.2;
sendAudio(0.5);
ctx0.currentTime = 5.0;
sendAudio(0.5);

// Stop via STOP button, then immediately receive next reply on a fresh AudioContext starting near zero.
getElement("stop").onclick();
sendAudio(0.25);
const ctx1 = contexts[1];
ctx1.currentTime = 0.01;
sendAudio(0.25);

// Escape key stops and resets playback clock; non-Escape key does not.
dispatchKey("a");
const sentAfterNonEsc = sent.length;
const ctx1ClosedAfterNonEsc = ctx1.closed;
dispatchKey("Escape");
// Double stop while playCtx is already null.
getElement("stop").onclick();

// Cycle 3: fresh context starts slightly above 0 (e.g. 0.02) and plays back immediately.
sendAudio(0.4);
const ctx2 = contexts[2];
ctx2.currentTime = 0.02;
// Because the first chunk started at 0.0 for 0.4s, second chunk queues at 0.4.
sendAudio(0.4);

// Cycle 4: advance time far ahead, stop via Escape, then verify next chunk on new ctx starts at ctx3.currentTime.
ctx2.currentTime = 12.0;
sendAudio(1.0);
dispatchKey("Escape");
const nextCtx = {
  sampleRate: 24000,
  currentTime: 0.03,
  closed: 0,
  starts: [],
  destination: {},
  close() { this.closed += 1; },
  createBuffer(channels, length, sampleRate) {
    const data = new Float32Array(length);
    return { duration: length / sampleRate, getChannelData: () => data };
  },
  createBufferSource() {
    const ctx = this;
    return { buffer: null, connect() {}, start(when) { ctx.starts.push(when); } };
  },
};
sandbox.AudioContext = class {
  constructor() {
    contexts.push(nextCtx);
    return nextCtx;
  }
};
sendAudio(0.3);
sendAudio(0.2);

console.log(JSON.stringify({
  sent,
  sentAfterNonEsc,
  samples: Array.from(firstBuffer.slice(0, 5)),
  ctx1ClosedAfterNonEsc,
  contexts: contexts.map((c) => ({
    sampleRate: c.sampleRate,
    closed: c.closed,
    starts: c.starts,
  })),
}));
"""


UX_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = (event) => activeWs.onmessage({ data: JSON.stringify(event) });
const row = index => getElement("activity").children[index];
const status = index => row(index).children[1].dataset.status;
const taskState = () => getElement("taskState").dataset.state;
const tracks = [];
function makeTrack() {
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {} };
  tracks.push(track);
  return track;
}
function makeStream(track = makeTrack()) { return { getTracks() { return [track]; } }; }

async function run() {
  activeWs.onopen();
  emit({ type: "speech_started" });
  emit({ type: "user_text", text: "打开文档", partial: true });
  assert.equal(getElement("heard").textContent, "打开文档");
  assert.equal(getElement("captions").children.length, 0);
  emit({ type: "user_text", text: "打开文档", partial: false });
  assert.equal(getElement("captions").children.length, 1);
  emit({ type: "task", text: "打开文档", route: "look" });
  emit({ type: "action_started", action_id: 1, action: { action: "click", element: "Open" } });
  assert.equal(status(0), "pending");
  emit({ type: "action", action_id: 1, action: { action: "click", element: "Open" }, status: "failed", message: "Not clickable" });
  assert.equal(status(0), "failed");
  emit({ type: "action_started", action_id: 2, action: { action: "press_key", key: "Return" } });
  emit({ type: "action", action_id: 2, action: { action: "press_key", key: "Return" }, status: "succeeded" });
  emit({ type: "action_feedback", action_id: 2, status: "no_effect", message: "No effect" });
  assert.equal(status(1), "no_effect");
  assert.equal(row(0).children[0].textContent, "点击「Open」");
  emit({ type: "ignored", text: "呃" });
  assert.equal(taskState(), "working");
  emit({ type: "done", status: "stuck", answer: "Stuck: no effect" });
  assert.equal(taskState(), "stuck");
  assert.equal(getElement("task").textContent, "打开文档");
  emit({ type: "task", text: "关闭窗口", route: "look" });
  emit({ type: "action_started", action_id: 1, action: { action: "click", element: "Close" } });
  emit({ type: "confirm_request", id: 1, action: { action: "click", element: "Close" }, desktop: true });
  assert.equal(status(0), "waiting");
  emit({ type: "declined", action: { action: "click", element: "Close" } });
  assert.equal(status(0), "cancelled");
  assert.equal(taskState(), "cancelled");
  emit({ type: "task", text: "打开计算器", route: "open_app" });
  emit({ type: "action", action: { action: "open_app", name: "Calculator" }, status: "succeeded" });
  emit({ type: "done", status: "completed", answer: "" });
  assert.equal(taskState(), "completed");
  assert.equal(getElement("taskResult").textContent, "打开 Calculator");
  emit({ type: "stopped", reason: "button" });
  assert.equal(taskState(), "completed");

  sandbox.navigator = { mediaDevices: { getUserMedia: async () => makeStream() } };
  await getElement("mic").onclick();
  assert.equal(tracks[0].stopped, 0);
  assert.equal(getElement("mic").dataset.listening, "true");
  emit({ type: "speech_started" });
  await getElement("mic").onclick();
  assert.equal(tracks[0].stopped, 1);
  assert.equal(contexts[0].closed, 1);
  assert.equal(contexts[0].disconnected, 2);
  assert.equal(getElement("mic").dataset.listening, "false");
  assert.deepEqual(sent[sent.length - 1], { type: "mic_state", active: false, pending: false });
  emit({ type: "stopped", reason: "button" });
  await getElement("mic").onclick();
  getElement("end").onclick();
  assert.equal(tracks[1].stopped, 1);
  assert.equal(contexts[1].closed, 1);
  assert.equal(contexts[1].disconnected, 2);
  assert.equal(activeWs.readyState, 3);
  assert.equal(getElement("mic").disabled, true);
  assert.equal(getElement("status").textContent, "连接已关闭");
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


MIC_CONTROL_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const lastState = () => sent.filter(event => event.type === "mic_state").at(-1);
const tracks = [];
function makeStream() {
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {} };
  tracks.push(track);
  return { getTracks: () => [track] };
}
async function run() {
  activeWs.onopen();
  assert.equal(lastState(), undefined);
  emit({ type: "session_state", connected: true, native_controls: false });
  assert.equal(getElement("side").hidden, false);
  emit({ type: "session_state", connected: true, native_controls: true });
  assert.equal(getElement("side").hidden, true);
  assert.equal(getElement("desktopSummary").hidden, false);
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: false });
  emit({ type: "mic_state", active: false, message: "麦克风需要网页授权" });
  assert.equal(getElement("side").hidden, true);
  assert.equal(getElement("desktopMicPrompt").hidden, false);
  assert.equal(getElement("desktopSummary").textContent, "麦克风需要网页授权");
  emit({ type: "mic_state", active: true, pending: false });
  assert.equal(getElement("desktopMicPrompt").hidden, true);
  assert.equal(getElement("desktopSummary").textContent, "桌面模式 · 正在监听");
  sandbox.navigator = { mediaDevices: { getUserMedia: async () => makeStream() } };
  const start = emit({ type: "mic_control", active: true });
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: true });
  await start;
  assert.deepEqual(lastState(), { type: "mic_state", active: true, pending: false });
  await emit({ type: "mic_control", active: true });
  assert.equal(contexts.length, 1);
  assert.equal(tracks[0].stopped, 0);
  await emit({ type: "mic_control", active: false });
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: false });
  assert.equal(tracks[0].stopped, 1);
  assert.equal(contexts[0].closed, 1);
  assert.equal(contexts[0].disconnected, 2);
  await emit({ type: "mic_control", active: false });
  assert.equal(tracks[0].stopped, 1);

  let allow;
  sandbox.navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { allow = resolve; });
  const pending = emit({ type: "mic_control", active: true });
  await emit({ type: "mic_control", active: true });
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: true });
  await emit({ type: "mic_control", active: false });
  allow(makeStream());
  await pending;
  assert.equal(tracks[1].stopped, 1);
  assert.equal(contexts.length, 1);
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: false });

  sandbox.navigator.mediaDevices.getUserMedia = async () => { const error = new Error("Permission denied"); error.name = "NotAllowedError"; throw error; };
  await emit({ type: "mic_control", active: true });
  assert.equal(lastState().active, false);
  assert.equal(lastState().pending, false);
  assert.match(lastState().message, /网页点击/);

  sandbox.navigator.mediaDevices.getUserMedia = async () => makeStream();
  sandbox.AudioContext = class extends FakeAudioContext {
    constructor(options) { super(options); this.state = "suspended"; }
    resume() { return Promise.resolve(); }
  };
  await emit({ type: "mic_control", active: true });
  assert.equal(lastState().active, false);
  assert.equal(lastState().pending, false);
  assert.match(lastState().message, /网页点击/);
  assert.equal(tracks[2].stopped, 1);
  assert.equal(contexts[1].closed, 1);

  sandbox.AudioContext = FakeAudioContext;
  sandbox.navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { allow = resolve; });
  const finalStart = emit({ type: "mic_control", active: true });
  emit({ type: "session_end" });
  allow(makeStream());
  await finalStart;
  assert.equal(tracks[3].stopped, 1);
  assert.equal(contexts.length, 2);
  assert.equal(activeWs.readyState, 3);
  assert.equal(getElement("mic").disabled, true);
  assert.deepEqual(lastState(), { type: "mic_state", active: false, pending: false });
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


NATIVE_FALLBACK_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const tracks = [];
function makeStream() {
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {} };
  tracks.push(track);
  return { getTracks: () => [track] };
}
async function run() {
  activeWs.onopen();
  emit({ type: "session_state", connected: true, native_controls: true });
  sandbox.navigator = { mediaDevices: { getUserMedia: async () => makeStream() } };
  await emit({ type: "mic_control", active: true });
  const eventCount = sent.length;
  emit({ type: "session_state", connected: true, native_controls: false });
  assert.equal(getElement("side").hidden, false);
  assert.equal(getElement("desktopSummary").hidden, true);
  assert.equal(getElement("desktopMicPrompt").hidden, true);
  assert.equal(getElement("mic").disabled, false);
  assert.match(getElement("mic").textContent, /暂停监听/);
  assert.equal(tracks[0].stopped, 0);
  assert.equal(sent.length, eventCount + 1);
  await getElement("mic").onclick();
  assert.equal(tracks[0].stopped, 1);
  assert.equal(contexts[0].closed, 1);
  assert.equal(sent.length, eventCount + 2);
  await getElement("mic").onclick();
  activeWs.close();
  assert.equal(tracks[1].stopped, 1);
  assert.equal(getElement("mic").disabled, true);
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


@unittest.skipIf(shutil.which("node") is None, "Node.js is required")
class ClientPlaybackClockTest(unittest.TestCase):
    def run_client_harness(self, scenario: str = PLAYBACK_SCENARIO_JS) -> dict:
        html = CLIENT_HTML.read_text(encoding="utf-8")
        self.assertRegex(html, re.compile(r"<script>[\s\S]*</script>"))
        proc = subprocess.run(
            ["node", "-e", HARNESS_SETUP_JS + scenario, str(CLIENT_HTML)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout)

    def test_stop_resets_playback_clock_across_repeated_cycles(self) -> None:
        result = self.run_client_harness(PLAYBACK_SCENARIO_JS + LOCAL_STOP_JS)
        contexts = result["contexts"]

        self.assertEqual(
            result["samples"], [-1, -1 / 32768, 0, 1 / 32768, 32767 / 32768]
        )
        self.assertEqual(len(contexts), 4)
        self.assertEqual(
            result["sent"],
            [{"type": "stop"}, {"type": "stop"}, {"type": "stop"}, {"type": "stop"}],
        )
        self.assertEqual(result["sentAfterNonEsc"], 1)
        self.assertEqual(result["ctx1ClosedAfterNonEsc"], 0)

        # Cycle 1: existing playback semantics preserved.
        self.assertEqual(contexts[0]["closed"], 1)
        self.assertEqual(contexts[0]["starts"], [0, 0.5, 5.0])

        # Cycle 2: after STOP button, new context starts at 0 (not stale 5.5) and queues seamlessly.
        self.assertEqual(contexts[1]["closed"], 1)
        self.assertEqual(contexts[1]["starts"], [0, 0.25])

        # Cycle 3: after Escape + duplicate STOP, new context starts at 0 and queues seamlessly.
        self.assertEqual(contexts[2]["closed"], 1)
        self.assertEqual(contexts[2]["starts"], [0, 0.4, 12.0])

        # Cycle 4: after Escape with high stale playAt (13.0), new context starting at 0.03 plays immediately.
        self.assertEqual(contexts[3]["closed"], 0)
        self.assertAlmostEqual(contexts[3]["starts"][0], 0.03, places=6)
        self.assertAlmostEqual(contexts[3]["starts"][1], 0.33, places=6)

    def test_gateway_stop_clears_queued_audio(self) -> None:
        """A spoken stop left queued audio playing in the browser."""
        result = self.run_client_harness(
            PLAYBACK_SCENARIO_JS
            + """
            sendAudio(1);
            const stopped = JSON.stringify({
              type: "stopped", reason: "voice", gateway_ms: 1, summary: {}
            });
            activeWs.onmessage({ data: stopped });
            activeWs.onmessage({ data: stopped });
            const closed = contexts[0].closed;

            sendAudio(0.25);
            console.log(JSON.stringify({ closed, starts: contexts[1]?.starts, sent }));
            """
        )
        self.assertEqual(result["closed"], 1)
        self.assertEqual(result["sent"], [])
        self.assertEqual(result["starts"], [0])

    def test_gateway_stopped_clears_queued_playback(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const audio = { type: "front_audio", pcm: Buffer.alloc(24000 * 2).toString("base64") };
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
emit(audio);
emit(audio);
emit({type: "stopped", reason: "bar"});
emit({type: "stopped", reason: "bar"});
assert.equal(contexts[0].closed, 1);
assert.equal(sent.length, 0);
emit(audio);
assert.deepEqual(contexts[1].starts, [0]);
console.log(JSON.stringify({passed: true}));
"""
            ),
            {"passed": True},
        )

    def test_task_status_and_microphone_cleanup(self) -> None:
        self.assertEqual(self.run_client_harness(UX_SCENARIO_JS), {"passed": True})

    def test_native_microphone_state_and_pending_cleanup(self) -> None:
        self.assertEqual(
            self.run_client_harness(MIC_CONTROL_SCENARIO_JS), {"passed": True}
        )

    def test_native_fallback_keeps_browser_controls_and_microphone(self) -> None:
        self.assertEqual(
            self.run_client_harness(NATIVE_FALLBACK_SCENARIO_JS), {"passed": True}
        )


if __name__ == "__main__":
    unittest.main()
