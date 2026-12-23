"""Regression tests for the SGLive client: the playback clock on stop, and the microphone and speaker choice."""

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

CLIENT_HTML = Path(__file__).resolve().parent.parent / "client" / "index.html"

HARNESS_JS = r"""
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
  textContent: "",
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
  replaceChildren(...children) { this.children = children; },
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
  static OPEN = 1;
  constructor() {
    this.binaryType = "";
    this.readyState = 1;
    this.onmessage = null;
    this.onopen = null;
    this.onclose = null;
    activeWs = this;
  }
  send(data) {
    sent.push(JSON.parse(data));
  }
}

class FakeAudioContext {
  constructor(opts) {
    this.sampleRate = opts.sampleRate;
    this.currentTime = 0;
    this.closed = 0;
    this.starts = [];
    this.destination = {};
    this.sinks = [];
    contexts.push(this);
  }
  async setSinkId(id) {
    this.sinks.push(id);
  }
  audioWorklet = {
    addModule: async (source) => {
      this.lockedWhileOpening = getElement("mic").disabled && getElement("microphone").disabled;
      vm.runInNewContext(source, {
        sampleRate: this.sampleRate,
        AudioWorkletProcessor: class {},
        registerProcessor: (name, Processor) => { this.processor = new Processor(); },
      });
    },
  };
  createMediaStreamSource() {
    return { connect() {} };
  }
  close() {
    this.closed += 1;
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
  localStorage: {},
  WebSocket: FakeWebSocket,
  AudioContext: FakeAudioContext,
  addEventListener(type, fn) {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(fn);
  },
  requestAnimationFrame() {},
  performance: { now: () => 0 },
  atob: (b64) => Buffer.from(b64, "base64").toString("binary"),
  Uint8Array,
  Int16Array,
  Float32Array,
  JSON,
  Math,
  Object,
};

vm.runInNewContext(match[1], sandbox, { filename: "client/index.html" });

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

DEVICES_JS = r"""
const plugged = ["default", "usb", "busy"];
let allowed = false;
const requested = [];
const tracks = [];
sandbox.Blob = class { constructor(parts) { this.source = parts.join(""); } };
sandbox.URL = { createObjectURL: (blob) => blob.source };
sandbox.AudioWorkletNode = class {
  constructor(context) {
    this.port = {};
    context.processor.port = { postMessage: (data) => this.port.onmessage({ data }) };
  }
};
sandbox.Option = class { constructor(text, value) { Object.assign(this, { text, value }); } };
sandbox.navigator = { mediaDevices: {
  enumerateDevices: async () => plugged.flatMap((deviceId) => ["audioinput", "audiooutput"].map((kind) => ({ kind, deviceId, label: deviceId }))),
  async getUserMedia({ audio }) {
    const wanted = audio.deviceId.exact;
    if (!allowed) throw Object.assign(new Error(""), { name: "NotAllowedError" });
    requested.push(wanted ?? null);
    if (wanted === "busy") throw Object.assign(new Error(""), { name: "NotReadableError" });
    if (wanted && !plugged.includes(wanted)) throw Object.assign(new Error(""), { name: "OverconstrainedError" });
    const track = { label: wanted ?? "default", stopped: false, stop() { this.stopped = true; }, getSettings: () => ({ deviceId: track.label }) };
    tracks.push(track);
    return { getTracks: () => [track], getAudioTracks: () => [track] };
  },
} };

const latestProcessor = () => contexts.filter((context) => context.processor).at(-1).processor;
const hear = (sample, seconds) => {
  const processor = latestProcessor();
  for (let heard = 0; heard < seconds; heard += 0.128) processor.process([[new Float32Array(2048).fill(sample)]]);
  return getElement("silentMicrophone").hidden ? null : getElement("silentMicrophone").textContent;
};
sandbox.WebSocket.prototype.send = () => {};

(async () => {
  const out = {};
  const { navigator } = sandbox;
  sandbox.navigator = {};
  await getElement("mic").onclick();
  out.plainHttp = [getElement("micError").textContent, getElement("mic").disabled];
  sandbox.navigator = navigator;

  await getElement("mic").onclick();
  out.denied = getElement("micError").textContent;
  allowed = true;
  await getElement("mic").onclick();
  out.allowed = [getElement("micError").textContent, contexts.at(-1).lockedWhileOpening, getElement("microphone").disabled];
  out.quietRoom = hear(1 / 32768, 10);
  out.briefSilence = hear(0, 2);
  out.dead = hear(0, 4);

  const deadProcessor = latestProcessor();
  getElement("microphone").value = "usb";
  await getElement("microphone").onchange();
  deadProcessor.process([[new Float32Array(2048)]]);
  out.lateChunk = getElement("silentMicrophone").hidden;
  out.afterSwitch = [hear(0.1, 1), getElement("microphone").value, tracks.map((track) => track.stopped)];

  getElement("microphone").value = "busy";
  await getElement("microphone").onchange();
  out.busy = [getElement("micError").textContent, getElement("microphone").value, sandbox.localStorage.microphone, tracks.at(-1).stopped];

  getElement("speaker").value = "usb";
  getElement("speaker").onchange();
  sendAudio(0.1);
  getElement("stop").onclick();
  sendAudio(0.1);
  out.sinks = contexts.filter((context) => context.sampleRate === 24000).map((context) => context.sinks);

  plugged.splice(1);
  await getElement("mic").onclick();
  out.afterUnplug = [[...requested], getElement("microphone").value];
  const { createMediaStreamSource } = FakeAudioContext.prototype;
  FakeAudioContext.prototype.createMediaStreamSource = () => { throw new Error("no source"); };
  await getElement("mic").onclick();
  out.halfOpened = [getElement("micError").textContent, tracks.at(-1).stopped, getElement("mic").disabled];
  FakeAudioContext.prototype.createMediaStreamSource = createMediaStreamSource;

  await getElement("mic").onclick();
  hear(0, 4);
  const disconnect = () => { activeWs.readyState = 3; activeWs.onclose({ code: 1006 }); };
  disconnect();
  out.afterDisconnect = [tracks.at(-1).stopped, getElement("microphone").disabled, getElement("silentMicrophone").hidden];

  activeWs.readyState = 1;
  allowed = false;
  const denial = getElement("mic").onclick();
  disconnect();
  await denial;
  out.deniedAfterDisconnect = getElement("micError").textContent;
  console.log(JSON.stringify(out));
})();
"""


@unittest.skipIf(shutil.which("node") is None, "Node.js is required")
class ClientPlaybackClockTest(unittest.TestCase):
    def run_client_harness(self, scenario: str) -> dict:
        html = CLIENT_HTML.read_text(encoding="utf-8")
        self.assertRegex(html, re.compile(r"<script>[\s\S]*</script>"))
        proc = subprocess.run(
            ["node", "-e", HARNESS_JS + scenario, str(CLIENT_HTML)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(proc.stdout)

    def test_a_dead_microphone_is_named_and_can_be_replaced(self) -> None:
        """A virtual default microphone delivered only zeros while the page kept saying it was listening."""
        result = self.run_client_harness(DEVICES_JS)
        self.assertIn("TypeError", result["plainHttp"][0])
        self.assertFalse(result["plainHttp"][1])
        self.assertIn("NotAllowedError", result["denied"])
        self.assertEqual(result["allowed"], ["", True, False])
        self.assertIsNone(result["quietRoom"])
        self.assertIsNone(result["briefSilence"])
        self.assertIn("「default」", result["dead"])
        self.assertTrue(result["lateChunk"])
        self.assertEqual(result["afterSwitch"], [None, "usb", [True, False]])
        self.assertIn("NotReadableError", result["busy"][0])
        self.assertEqual(result["busy"][1:], ["usb", "usb", False])
        # note (Haoling Pu): every reply after a stop gets a new AudioContext, which must go to the chosen speaker too.
        self.assertEqual(result["sinks"], [["usb"], ["usb"]])
        self.assertEqual(
            result["afterUnplug"], [[None, "usb", "busy", "usb", None], "default"]
        )
        self.assertIn("no source", result["halfOpened"][0])
        self.assertEqual(result["halfOpened"][1:], [True, False])
        self.assertEqual(result["afterDisconnect"], [True, True, True])
        self.assertEqual(result["deniedAfterDisconnect"], "")

    def test_stop_resets_playback_clock_across_repeated_cycles(self) -> None:
        result = self.run_client_harness(LOCAL_STOP_JS)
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
            """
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


if __name__ == "__main__":
    unittest.main()
