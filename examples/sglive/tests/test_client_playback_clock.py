"""Regression tests for SGLive client playback, task status, languages, microphone cleanup and the choice of devices."""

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
const drawing = [];
let nextFrame = null, frameTime = 0;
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
  clientWidth: 640, clientHeight: 400, clientLeft: 1, clientTop: 1,
  offsetWidth: 320, offsetHeight: 80,
  getBoundingClientRect() { return { left: 40, top: 60, width: 642, height: 402 }; },
  canvas: {
    width: 1280, height: 800, clientWidth: 640, clientHeight: 400,
    getBoundingClientRect() { return { left: 41, top: 61, width: 640, height: 400 }; },
  },
  prepend(child) { this.children.unshift(child); },
  appendChild(child) { this.children.push(child); },
  replaceChildren(...children) { this.children = children; },
  cloneNode() { return makeElement(this.id); },
  replaceWith(button) { elements.set(this.id, button); },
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
      clearRect() { drawing.length = 0; },
      beginPath() {},
      closePath() {},
      moveTo(x, y) { drawing.push([x, y]); },
      lineTo() {},
      fill() {},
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
const sentPcm = [];
let activeWs = null;
const contexts = [];
const workletNodes = [];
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
    if (typeof data === "string") sent.push(JSON.parse(data));
    else sentPcm.push(data);
  }
  close(code = 1000) {
    this.readyState = 3;
    this.oncloseCount++;
    if (this.onclose) this.onclose({ code });
  }
}

class FakeAudioContext {
  constructor(opts) {
    this.sampleRate = opts.sampleRate;
    this.currentTime = 0;
    this.closed = 0;
    this.starts = [];
    this.stops = [];
    this.buffers = [];
    this.disconnected = 0;
    this.destination = {};
    this.audioWorklet = { async addModule() {} };
    contexts.push(this);
  }
  close() {
    this.closed += 1;
  }
  createMediaStreamSource() {
    return { connect() {}, disconnect: () => this.disconnected++ };
  }
  createBuffer(channels, length, sampleRate) {
    const samples = Array.from({ length: channels }, () => new Float32Array(length));
    this.buffers.push(samples);
    firstBuffer ??= samples[0];
    return {
      duration: length / sampleRate,
      getChannelData: index => samples[index],
    };
  }
  createBufferSource() {
    const ctx = this;
    return {
      buffer: null,
      connect() {},
      start(when) {
        this.startTime = when;
        ctx.starts.push(when);
      },
      stop() {
        ctx.stops.push(this.startTime);
      },
    };
  }
}

class FakeAudioWorkletNode {
  constructor(context) {
    this.context = context;
    this.port = { onmessage: null, close() {} };
    workletNodes.push(this);
  }
  connect() {}
  disconnect() { this.context.disconnected++; }
}

const sandbox = {
  document: {
    documentElement: {},
    getElementById: getElement,
    createElement: (tag) => {
      const element = makeElement(tag);
      elements.set(element, element);
      return element;
    },
    querySelectorAll: (selector) => selector === "*" ? elements.values() : [],
  },
  navigator: { language: "zh-CN" },
  location: { host: "localhost:8000" },
  localStorage: process.argv[2] ? { speaker: process.argv[2] } : {},
  WebSocket: FakeWebSocket,
  AudioContext: FakeAudioContext,
  AudioWorkletNode: FakeAudioWorkletNode,
  Blob,
  URL: { createObjectURL() { return "blob:test"; }, revokeObjectURL() {} },
  addEventListener(type, fn) {
    if (!listeners.has(type)) listeners.set(type, []);
    listeners.get(type).push(fn);
  },
  requestAnimationFrame(callback) { nextFrame = callback; },
  performance: { now: () => frameTime },
  setTimeout(callback, delay) {
    const timer = setTimeout(callback, delay);
    timer.unref();
    return timer;
  },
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

TTS_SETUP_JS = (
    PLAYBACK_SCENARIO_JS
    + r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const speak = speechId => emit({ type: "tts_audio", speech_id: speechId, pcm: makePcmBase64(0.25) });
"""
)

TTS_STEREO_JS = (
    TTS_SETUP_JS
    + r"""
const samples = Buffer.alloc(8);
[-32768, 16384, -8192, 32767].forEach((value, index) => samples.writeInt16LE(value, 2 * index));
const stereo = { type: "tts_audio", speech_id: 1, pcm: samples.toString("base64"), sample_rate: 16000, channels: 2 };
emit(stereo);
emit(stereo);
emit({ type: "tts_done", speech_id: 1 });
assert.equal(contexts.length, 1);
assert.equal(contexts[0].closed, 0);
assert.equal(contexts[0].sampleRate, 16000);
assert.deepEqual(contexts[0].starts, [0, 2 / 16000]);
const [left, right] = contexts[0].buffers[0];
assert.deepEqual([...left], [-1, -0.25]);
assert.deepEqual([...right], [0.5, 32767 / 32768]);
assert.equal(getElement("log").children.length, 0);

sendAudio(0.5);
sendAudio(0.25);
assert.equal(contexts[0].closed, 1);
assert.equal(contexts[1].sampleRate, 24000);
assert.equal(contexts[1].buffers[0].length, 1);
assert.deepEqual(contexts[1].starts, [0, 0.5]);
console.log(JSON.stringify({ passed: true }));
"""
)

TTS_STOP_JS = (
    TTS_SETUP_JS
    + r"""
speak(1);
speak(1);
emit({ type: "tts_stop", speech_id: 1, reason: "superseded" });
assert.equal(contexts[0].closed, 1);
speak(1);
assert.equal(contexts.length, 1);
speak(2);
speak(1);
assert.deepEqual(contexts[1].starts, [0]);
getElement("stop").onclick();
speak(2);
assert.equal(contexts[1].closed, 1);
assert.equal(contexts.length, 2);
assert.deepEqual(sent, [{ type: "stop" }]);
emit({ type: "tts_stop", speech_id: 3 });
speak(3);
assert.equal(contexts.length, 2);
speak(4);
assert.deepEqual(contexts[2].starts, [0]);
emit({ type: "stopped", reason: "voice" });
speak(4);
assert.equal(contexts[2].closed, 1);
assert.equal(contexts.length, 3);
console.log(JSON.stringify({ passed: true }));
"""
)

TTS_BARGE_IN_JS = (
    TTS_SETUP_JS
    + r"""
// Full-duplex front audio keeps playing on speech_started when TTS is off.
sendAudio(0.5);
emit({ type: "speech_started" });
assert.equal(contexts.length, 1);
assert.equal(contexts[0].closed, 0);
sendAudio(0.25);
assert.deepEqual(contexts[0].starts, [0, 0.5]);

// TTS audio keeps playing on speech_started; the gateway sends tts_stop when it interrupts.
speak(1);
speak(1);
emit({ type: "speech_started" });
assert.equal(contexts[0].closed, 0);
speak(1);
assert.equal(contexts[0].closed, 0);
emit({ type: "tts_stop", speech_id: 1 });
assert.equal(contexts[0].closed, 1);
speak(1);
assert.equal(contexts.length, 1);
assert.deepEqual(sent, []);
speak(2);
assert.deepEqual(contexts[1].starts, [0]);

// Switching back to front_audio keeps front audio playing on speech_started.
sendAudio(0.5);
emit({ type: "speech_started" });
assert.equal(contexts[1].closed, 0);
assert.deepEqual(contexts[1].starts, [0, 0.25]);
console.log(JSON.stringify({ passed: true }));
"""
)

TTS_MIXED_STOP_JS = (
    TTS_SETUP_JS
    + r"""
const interrupt = speechId => emit({ type: "tts_stop", speech_id: speechId, reason: "__REASON__" });
sendAudio(1);
speak(1);
speak(1);
emit({ type: "tts_done", speech_id: 1 });
const ctx = contexts[0];
ctx.currentTime = 0.55;
interrupt(1);
assert.equal(ctx.closed, 0);
assert.deepEqual(ctx.stops, [1, 1.25]);
sendAudio(0.25);
assert.equal(ctx.starts.at(-1), 1);

ctx.currentTime = 1.25;
speak(2);
sendAudio(0.5);
interrupt(1);
assert.deepEqual(ctx.stops, [1, 1.25]);
interrupt(2);
assert.equal(ctx.closed, 0);
assert.deepEqual(ctx.stops, [1, 1.25, 1.25]);
sendAudio(0.25);
assert.equal(ctx.starts.at(-1), 2);

ctx.currentTime = 2.25;
speak(3);
ctx.currentTime = 2.5;
interrupt(3);
assert.equal(ctx.closed, 0);
console.log(JSON.stringify({ passed: true }));
"""
)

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
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {}, getSettings: () => ({}) };
  tracks.push(track);
  return track;
}
function makeStream(track = makeTrack()) { return { getTracks() { return [track]; } }; }

async function run() {
  activeWs.onopen();
  const preview = getElement("preview");
  const frame = { type: "frame", jpeg: "first", tabs: ["Mail"], active: 0 };
  const screen = getElement("screen");
  screen.naturalWidth = 1280;
  screen.naturalHeight = 800;
  emit(frame);
  screen.onload();
  assert.equal(screen.hidden, false);
  assert.equal(getElement("tabs").children.length, 1);
  preview.onclick();
  assert.deepEqual(sent.pop(), { type: "hello", frames: false });
  emit(frame);
  screen.onload();
  assert.equal(screen.hidden, true);
  assert.equal(getElement("tabs").children.length, 0);
  preview.onclick();
  assert.deepEqual(sent.pop(), { type: "hello", frames: true });
  assert.equal(getElement("overlay").hidden, true);
  emit({ ...frame, jpeg: "fresh" });
  assert.equal(getElement("overlay").hidden, true);
  screen.onload();
  assert.equal(screen.hidden, false);
  assert.equal(getElement("overlay").hidden, false);
  assert.equal(screen.src, "data:image/jpeg;base64,fresh");
  emit({ type: "speech_started" });
  emit({ type: "user_text", text: "打开文档", partial: true });
  assert.equal(getElement("heard").textContent, "打开文档");
  assert.equal(getElement("captions").children.length, 0);
  emit({ type: "phase", phase: "routing" });
  emit({ type: "speech_stopped" });
  assert.equal(getElement("voiceState").textContent, "正在理解指令…");
  emit({ type: "stopped", reason: "button", new_speech: true });
  assert.equal(getElement("voiceState").textContent, "正在理解指令…");
  assert.equal(vm.runInNewContext("pendingSpeech", sandbox), true);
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
  emit({ type: "action_started", action_id: 3, action: { action: "type", text: "Dear" } });
  emit({ type: "action", action_id: 3, action: { action: "type", text: "Dear" }, status: "succeeded" });
  emit({ type: "action_text", action_id: 3, action: { action: "type", text: "Dear team" } });
  assert.equal(row(2).children[0].textContent, "输入 「Dear team」");
  assert.equal(status(2), "succeeded");
  emit({ type: "ignored", text: "呃" });
  assert.equal(taskState(), "working");
  emit({ type: "ignored", text: "打开日历", reason: "interrupted_by_speech" });
  emit({ type: "speech_started" });
  emit({ type: "speech_stopped" });
  assert.equal(getElement("voiceState").textContent, "正在识别语音…");
  emit({ type: "ignored", text: "", reason: "no_speech" });
  assert.match(getElement("captions").children.at(-1).textContent, /麦克风.*打开日历/);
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

  emit({ type: "task", text: "输入示例", route: "type_text" });
  const typing = { action_id: 1, action: { action: "type_text", text: "示例" } };
  emit({ type: "action_started", ...typing });
  emit({ type: "action", ...typing, status: "uncertain" });
  assert.equal(taskState(), "working");
  assert.equal(getElement("taskState").textContent, "结果待确认");
  emit({ type: "error", terminal: true, message: "请检查输入框。" });
  assert.equal(taskState(), "failed");
  assert.equal(status(0), "uncertain");
  assert.equal(getElement("taskResult").textContent, "请检查输入框。");

  emit({ type: "task", text: "打开计算器", route: "open_app" });
  emit({ type: "action", action: { action: "open_app", name: "Calculator" }, status: "uncertain", message: "应用仍在启动" });
  emit({ type: "done", status: "completed", answer: "" });
  assert.equal(taskState(), "completed");
  assert.equal(getElement("taskResult").textContent, "应用仍在启动");

  emit({ type: "task", text: "向下滚动", route: "look" });
  emit({ type: "assistant_message", kind: "progress", text: "向下滚动中" });
  emit({ type: "speech_started" });
  emit({ type: "stopped", reason: "button", new_speech: true });
  assert.equal(taskState(), "stopped");
  assert.equal(getElement("subtitle").hidden, true);
  assert.equal(getElement("voiceState").textContent, "正在听你说话…");
  assert.equal(vm.runInNewContext("pendingSpeech", sandbox), true);
  emit({ type: "speech_stopped" });
  assert.equal(getElement("voiceState").textContent, "正在识别语音…");

  sandbox.navigator = { mediaDevices: { enumerateDevices: async () => [], getUserMedia: async () => makeStream() } };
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
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {}, getSettings: () => ({}) };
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
  sandbox.navigator = { mediaDevices: { enumerateDevices: async () => [], getUserMedia: async () => makeStream() } };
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
  const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {}, getSettings: () => ({}) };
  tracks.push(track);
  return { getTracks: () => [track] };
}
async function run() {
  activeWs.onopen();
  emit({ type: "session_state", connected: true, native_controls: true });
  sandbox.navigator = { mediaDevices: { enumerateDevices: async () => [], getUserMedia: async () => makeStream() } };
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


LATE_WORKLET_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const track = Object.assign(new EventTarget(), { stopped: 0, stop() { this.stopped++; }, getSettings: () => ({}) });
sandbox.navigator = { mediaDevices: { enumerateDevices: async () => [], getUserMedia: async () => ({ getTracks: () => [track] }) } };
let finishModule, reachedModule;
const modulePending = new Promise(resolve => { reachedModule = resolve; });
sandbox.AudioContext = class extends FakeAudioContext {
  constructor(options) {
    super(options);
    this.audioWorklet = { addModule: () => {
      reachedModule();
      return new Promise(resolve => { finishModule = resolve; });
    } };
  }
};
async function run() {
  activeWs.onopen();
  emit({ type: "session_state", connected: true, native_controls: true });
  const opening = emit({ type: "mic_control", active: true });
  await modulePending;
  if ("__ENDING__" === "mute") await emit({ type: "mic_control", active: false });
  else if ("__ENDING__" === "unplug") track.dispatchEvent(new Event("ended"));
  else activeWs.close();
  finishModule();
  await opening;
  assert.equal(track.stopped, 1);
  assert.equal(contexts[0].closed, 1);
  assert.equal(workletNodes.length, 0);
  assert.equal(sentPcm.length, 0);
  assert.equal(getElement("mic").dataset.listening, "false");
  assert.equal(sent.some(event => event.type === "mic_state" && event.active), false);
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


TASK_TIME_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emitAt = (seconds, event) => {
  frameTime = seconds * 1000;
  activeWs.onmessage({ data: JSON.stringify(event) });
};
const click = { action: "click", element: "Open" };
const shown = () => getElement("taskState").textContent;
activeWs.onopen();
emitAt(0.5, { type: "done", status: "completed", answer: "" });
assert.equal(shown(), "任务完成");
emitAt(1, { type: "user_text", text: "打开", partial: true });
emitAt(2, { type: "user_text", text: "打开文档", partial: false });
emitAt(2.5, { type: "task", text: "打开文档", route: "look" });
for (const id of [1, 2]) {
  emitAt(3 + id, { type: "action_started", action_id: id, action: click });
  emitAt(3.5 + id, { type: "action", action_id: id, action: click, status: "succeeded" });
}
// Words that are not a request do not restart the clock.
emitAt(9, { type: "user_text", text: "嗯", partial: false });
emitAt(9.1, { type: "ignored", text: "嗯" });
emitAt(10.64, { type: "done", status: "completed", answer: "" });
assert.equal(shown(), "任务完成 · 2 步 · 8.6 秒");

// Listen-ahead performs the first action without an id. Feedback updates the second row in place.
emitAt(20, { type: "user_text", text: "点击两盏灯" });
emitAt(21, { type: "task", text: "点击两盏灯", route: "look" });
emitAt(22, { type: "action", from_draft: true, step: -1, action: click, status: "succeeded" });
emitAt(23, { type: "action_started", action_id: 1, action: click });
emitAt(24, { type: "action", action_id: 1, action: click, status: "succeeded" });
emitAt(25, { type: "action_feedback", action_id: 1, status: "no_effect" });
emitAt(26, { type: "done", status: "completed", answer: "" });
assert.equal(getElement("activity").children.length, 2);
assert.equal(shown(), "任务完成 · 2 步 · 6.0 秒");

// The next task counts from its own words, and an answer without an action has no steps to show.
emitAt(60, { type: "user_text", text: "几点了", partial: false });
emitAt(60.2, { type: "task", text: "几点了", route: "look" });
emitAt(61, { type: "done", status: "completed", answer: "三点" });
assert.equal(shown(), "任务完成 · 1.0 秒");

emitAt(70, { type: "user_text", text: "关闭", partial: false });
emitAt(70.2, { type: "task", text: "关闭", route: "look" });
emitAt(75, { type: "done", status: "stuck", answer: "Stuck: no effect" });
assert.equal(shown(), "遇到阻碍");
console.log(JSON.stringify({ passed: true }));
"""


TEXTS_SCENARIO_JS = r"""
const assert = require("assert").strict;
const tables = vm.runInContext("TEXTS", sandbox);
const names = (table) => Object.entries(table).flatMap(([name, text]) =>
  typeof text === "object" ? names(text).map(inner => `${name}.${inner}`) : `${name}: ${typeof text}`);
assert.deepEqual(names(tables.en), names(tables.zh));
const used = [...html.matchAll(/\btexts\.(\w+)/g), ...html.matchAll(/ data-(?:text|title|alt|aria-label)="(\w+)"/g)];
assert.deepEqual([...new Set(used.map(match => match[1]))].sort(), Object.keys(tables.en).sort());
// Words outside the tables, or set without showText, would stay in one language.
const code = html.slice(html.indexOf("let texts;"));
assert.doesNotMatch(code, /[\u4e00-\u9fff]/);
assert.doesNotMatch(code, /\.textContent = [^;]*(?:texts\.|describe\()/);
console.log(JSON.stringify({ passed: true }));
"""


LANGUAGE_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emitAt = (seconds, event) => {
  frameTime = seconds * 1000;
  activeWs.onmessage({ data: JSON.stringify(event) });
};
const choose = (lang) => getElement("languages").onclick({ target: { lang } });
const shown = (id) => getElement(id).textContent;
const row = () => getElement("activity").children[0].children.map(part => part.textContent);
const click = { action: "click", element: "Open" };
activeWs.onopen();
assert.deepEqual(sent, [{ type: "hello", language: "zh" }]);
emitAt(1, { type: "user_text", text: "打开文档", partial: false });
emitAt(1.5, { type: "task", text: "打开文档", route: "look" });
emitAt(2, { type: "action_started", action_id: 1, action: click });
emitAt(3, { type: "confirm_request", id: 7, action: click });
const sentBefore = sent.length;
choose("en");
assert.deepEqual([shown("taskState"), shown("confirmText"), shown("mic")], ["Waiting for your confirmation", "Allow this action: Click “Open”?", "🎤 Start talking"]);
assert.deepEqual(row().slice(0, 2), ["Click “Open”", "Waiting for confirmation"]);
assert.deepEqual([shown("task"), shown("heard"), getElement("captions").children.at(-1).textContent], ["打开文档", "打开文档", "You: 打开文档"]);
assert.deepEqual(sent.slice(sentBefore), [{ type: "hello", language: "en" }]);
assert.deepEqual([activeWs.readyState, sandbox.localStorage.language], [1, "en"]);

// The task that was running before the change goes on, and its earlier texts can change back.
getElement("yes").onclick();
assert.deepEqual(sent.at(-1), { type: "confirm", id: 7, ok: true });
emitAt(4, { type: "action", action_id: 1, action: click, status: "succeeded" });
emitAt(9, { type: "done", status: "completed", answer: "" });
assert.equal(shown("taskState"), "Done · 1 step · 8.0 s");
choose("zh");
assert.equal(shown("taskState"), "任务完成 · 1 步 · 8.0 秒");
assert.deepEqual(row().slice(0, 2), ["点击「Open」", "已执行"]);

// The draft of an answer stays when the language changes.
emitAt(20, { type: "task", text: "发邮件", route: "look" });
emitAt(21, { type: "assistant_message", kind: "question", id: 1, text: "发给谁？" });
getElement("text").value = "张三";
getElement("text").oninput();
choose("en");
assert.deepEqual([getElement("text").placeholder, getElement("text").value, shown("subtitleText")], ["Type your answer", "张三", "发给谁？"]);
assert.equal(shown("subtitleLabel"), "Waiting for your answer · Speak or type");

// The gateway sends the page's own microphone message back to the header of the desktop mode.
emitAt(30, { type: "session_state", connected: true, native_controls: true });
getElement("mic").onclick().then(() => {
  emitAt(31, sent.filter(event => event.type === "mic_state").at(-1));
  assert.match(shown("desktopSummary"), /could not be opened/);
  choose("zh");
  assert.match(shown("desktopSummary"), /无法打开麦克风/);
  console.log(JSON.stringify({ passed: true }));
}).catch(error => { console.error(error); process.exitCode = 1; });
"""


DUPLICATE_PAGE_SCENARIO_JS = r"""
const assert = require("assert").strict;
const track = { stopped: 0, stop() { this.stopped++; }, addEventListener() {}, getSettings: () => ({}) };
sandbox.navigator = { mediaDevices: { enumerateDevices: async () => [], getUserMedia: async () => ({ getTracks: () => [track] }) } };
async function run() {
  activeWs.onopen();
  await getElement("mic").onclick();
  assert.equal(workletNodes.length, 1);
  const worklet = workletNodes[0];
  const deliverAudio = worklet.port.onmessage;
  deliverAudio({ data: { pcm: new Int16Array(2048).buffer, silentSeconds: 0 } });
  assert.equal(sentPcm.length, 1);
  activeWs.close(4001);
  assert.equal(track.stopped, 1);
  assert.equal(contexts[0].closed, 1);
  assert.equal(contexts[0].disconnected, 2);
  assert.equal(worklet.port.onmessage, null);
  assert.equal(getElement("mic").disabled, true);
  assert.match(getElement("status").textContent, /SGLive 正在另一个页面中使用/);
  deliverAudio({ data: { pcm: new Int16Array(2048).buffer, silentSeconds: 0 } });
  assert.equal(sentPcm.length, 1);
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


DIALOGUE_SCENARIO_JS = r"""
const assert = require("assert").strict;
const timers = new Map();
let nextTimer = 0;
sandbox.setTimeout = (callback, delay) => {
  timers.set(++nextTimer, { callback, delay });
  return nextTimer;
};
sandbox.clearTimeout = id => timers.delete(id);
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const input = (text, submit = true) => {
  getElement("text").value = text;
  getElement("text").oninput();
  if (submit) getElement("textform").onsubmit({preventDefault() {}});
};
const show = (text, kind = "progress", id) => emit({type: "assistant_message", kind, text, id});
const begin = () => emit({type: "task", text: "整理报告", route: "look"});

// A message outside an active task cannot revive a finished subtitle.
show("迟到的进度");
assert.notEqual(getElement("subtitle").textContent, "迟到的进度");
begin();
show("报告已经整理好，正在检查收件人。");
assert.equal(getElement("subtitle").hidden, false);
assert.equal(getElement("subtitleText").textContent, "报告已经整理好，正在检查收件人。");
assert.equal(timers.size, 1);
const oldTimer = [...timers.values()][0].callback;
show("报告已经整理好，正在检查收件人。");
oldTimer();
assert.equal(getElement("subtitle").hidden, false);
const timer = [...timers.values()][0];
assert.equal(timer.delay, 8000);
timer.callback();
assert.equal(getElement("subtitle").hidden, true);

const question = "应该发给哪个小组？\n请告诉我完整的名称。";
show(question, "question", 1);
assert.equal(getElement("subtitleText").textContent, question);
assert.equal(getElement("text").placeholder, "输入回答");
const activeTimerCount = timers.size;
emit({type: "speech_started"});
emit({type: "phase", phase: "observing"});
show("不应替换问题的进度");
assert.equal(getElement("subtitleText").textContent, question);
assert.equal(getElement("taskState").textContent, "等待你的回答");
assert.equal(timers.size, activeTimerCount);
emit({type: "question_answered", id: 999});
assert.equal(getElement("subtitle").hidden, false);
input("研发组");
assert.deepEqual(sent.pop(), {type: "question_response", id: 1, text: "研发组"});
assert.equal(getElement("subtitle").hidden, false);
emit({type: "question_answered", id: 1, text: "研发组"});
assert.equal(getElement("subtitle").hidden, true);
assert.equal(getElement("taskState").textContent, "继续执行…");

// Another client can answer while this browser still contains an older draft.
show("请选择报告版本。", "question", 2);
input("旧版本草稿", false);
emit({type: "question_answered", id: 2});
show("请选择接收人。", "question", 3);
const beforeStale = sent.length;
getElement("textform").onsubmit({preventDefault() {}});
assert.equal(sent.length, beforeStale);
assert.equal(getElement("text").value, "旧版本草稿");
assert.match(getElement("voiceState").textContent, /问题已更新.*输入已保留/);
getElement("textform").onsubmit({preventDefault() {}});
assert.equal(sent.length, beforeStale);
input("张三");
assert.deepEqual(sent.pop(), {type: "question_response", id: 3, text: "张三"});
emit({type: "question_answered", id: 2});
assert.equal(getElement("subtitle").hidden, false);
emit({type: "question_answered", id: 3});
show("不应重现的旧问题", "question", 2);
assert.equal(getElement("subtitle").hidden, true);

// A normal command draft survives a question arriving before submission.
begin();
input("正在输入的草稿", false);
show("请选择一份报告。", "question", 4);
const beforeQuestionDraft = sent.length;
getElement("textform").onsubmit({preventDefault() {}});
assert.equal(sent.length, beforeQuestionDraft);
assert.equal(getElement("text").value, "正在输入的草稿");
assert.match(getElement("voiceState").textContent, /问题已更新.*输入已保留/);
assert.equal(getElement("subtitleText").textContent, "请选择一份报告。");
input("修改后的草稿");
assert.deepEqual(sent.pop(), {type: "question_response", id: 4, text: "修改后的草稿"});
emit({type: "question_answered", id: 4});

// Another client approved Send while this browser still held a typed yes.
const sendAction = {action: "click", element: "Send"};
emit({type: "confirm_request", id: 5, action: sendAction});
input("yes", false);
emit({type: "action", action_id: 1, action: sendAction});
emit({type: "confirm_request", id: 6, action: {action: "click", element: "Delete"}});
const beforeConfirmation = sent.length;
getElement("textform").onsubmit({preventDefault() {}});
assert.equal(sent.length, beforeConfirmation);
assert.equal(getElement("text").value, "yes");
assert.match(getElement("voiceState").textContent, /问题已更新.*输入已保留/);
input("no");
assert.deepEqual(sent.pop(), {type: "text", text: "no"});
emit({type: "declined"});
begin();

// Clarification never replaces the independent dangerous-action confirmation.
emit({type: "confirm_request", id: 7, action: {action: "click", target: "删除"}});
show("不能覆盖操作确认", "question", 5);
assert.equal(getElement("subtitle").hidden, true);
assert.equal(getElement("confirm").style.display, "block");
getElement("no").onclick();
assert.deepEqual(sent.pop(), {type: "confirm", id: 7, ok: false});
emit({type: "declined"});
assert.equal(getElement("subtitle").hidden, true);

begin();
show("<img src=x onerror=alert(1)> 已检查完毕");
assert.equal(getElement("subtitleText").textContent, "<img src=x onerror=alert(1)> 已检查完毕");
assert.equal(getElement("subtitleText").innerHTML, "");
getElement("stop").onclick();
show("停止之后迟到的消息");
assert.equal(getElement("subtitle").hidden, true);
begin();
show("这是新任务的问题", "question", 6);
emit({type: "error", terminal: false, message: "暂时没听清"});
assert.equal(getElement("subtitle").hidden, false);
emit({type: "error", terminal: true, message: "会话错误"});
assert.equal(getElement("subtitle").hidden, true);

begin();
emit({type: "done", status: "completed", answer: "报告已整理完成。"});
assert.equal(getElement("subtitleText").textContent, "报告已整理完成。");
assert.equal(getElement("subtitleLabel").textContent, "任务结果");
show("任务结束后迟到的进度");
assert.equal(getElement("subtitleText").textContent, "报告已整理完成。");
emit({type: "assistant_message", kind: "progress", requested: true, side_answer: true, text: "120 分钟"});
assert.equal(getElement("subtitleText").textContent, "120 分钟");
assert.equal(getElement("taskResult").textContent, "报告已整理完成。");
assert.equal(getElement("taskState").dataset.state, "completed");
activeWs.close();
assert.equal(getElement("subtitle").hidden, true);
show("断连之后的消息", "question", 7);
assert.equal(getElement("subtitle").hidden, true);
console.log(JSON.stringify({passed: true}));
"""


ERROR_SUBTITLE_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const begin = () => emit({type: "task", text: "整理报告", route: "look"});
const progress = () => emit({type: "assistant_message", kind: "progress", text: "正在检查文件"});
for (const event of [
  {type: "done", status: "failed", answer: "RuntimeError: private backend failure"},
  {type: "done", status: "stuck", answer: "Internal dispatch diagnostics"},
  {type: "done", answer: "The model gave no usable step. Say it again, or choose another model."},
  {type: "done", answer: "Stuck: failed screen comparison"},
  {type: "done", answer: "The action limit was reached before the task was completed."},
  {type: "done", answer: "The model stopped without completing the task."},
]) {
  begin(); progress();
  assert.equal(getElement("subtitle").hidden, false);
  emit(event);
  assert.equal(getElement("subtitle").hidden, true);
  assert.equal(getElement("subtitleText").textContent, "");
}
begin(); progress();
emit({type: "done", status: "completed", answer: "The model gave no usable step. Say it again, or choose another model."});
assert.equal(getElement("subtitle").hidden, true);
begin(); progress();
emit({type: "error", terminal: false, message: "TimeoutError: internal ASR details"});
assert.equal(getElement("subtitle").hidden, true);
emit({type: "assistant_message", kind: "question", id: 1, text: "应该选择哪个日期？"});
emit({type: "error", terminal: false, message: "ValueError: internal ASR details"});
assert.equal(getElement("subtitle").hidden, false);
assert.equal(getElement("subtitleText").textContent, "应该选择哪个日期？");
emit({type: "error", terminal: true, message: "RuntimeError: secret diagnostic path"});
assert.equal(getElement("subtitle").hidden, true);

// The pause used to appear twice and stay in the result after the task resumed.
begin();
const result = getElement("taskResult");
const resume = {type: "assistant_message", kind: "question", resume: true, text: "原任务已暂停。是否继续？"};
const pause = {type: "error", terminal: false, code: "internal", message: "指令未能确认。" + resume.text};
emit(pause);
assert.equal(result.hidden, false);
emit({...resume, id: 2});
emit(pause);
progress();
getElement("languages").onclick({target: {lang: "en"}});
assert.equal(getElement("subtitleText").textContent, resume.text);
assert.ok(result.hidden);
emit({type: "question_answered", id: 2, text: "继续"});
emit({type: "done", status: "completed", answer: ""});
assert.equal(result.textContent, "");

begin();
emit(pause);
emit({type: "error", message: "front: " + resume.text});
emit({...resume, id: 3});
emit(pause);
assert.equal(result.textContent, "Error: front: " + resume.text);
emit({type: "done", status: "completed", answer: "Counter: 2"});
emit({type: "question_answered", id: 3, text: "继续"});
assert.equal(result.textContent, "Counter: 2");

begin();
emit({type: "error", terminal: false, code: "screen", message: "Page unavailable"});
emit({type: "assistant_message", kind: "question", id: 4, text: "Which page?"});
assert.equal(result.textContent, "Error: Page unavailable");
emit({type: "error", terminal: false, code: "model", message: "Model unavailable"});
assert.equal(result.textContent, "Error: Model unavailable");

for (const status of ["completed", undefined]) {
  begin();
  emit({type: "done", status, answer: "检查完成，没有发现 error 日志。"});
  assert.equal(getElement("subtitle").hidden, false);
  assert.equal(getElement("subtitleText").textContent, "检查完成，没有发现 error 日志。");
}
console.log(JSON.stringify({passed: true}));
"""


SUBTITLE_POSITION_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const paint = () => { nextFrame(); return drawing[0]; };
const subtitle = getElement("subtitle");
const position = () => [parseFloat(subtitle.style.left), parseFloat(subtitle.style.top)];
emit({type: "task", text: "整理报告", route: "look"});
emit({type: "assistant_message", kind: "progress", text: "正在检查收件人"});
paint();
assert.deepEqual(position(), [12, 12]);
emit({type: "session_state", connected: true, px: [100, 100]});
assert.deepEqual(paint(), [100, 100]);
assert.deepEqual(position(), [68, 68]);
emit({type: "action_started", action: {action: "click"}, px: [1100, 700], action_id: 1});
frameTime = 110;
const movingTip = paint();
assert.ok(movingTip[0] > 100 && movingTip[0] < 1100);
assert.ok(movingTip[1] > 100 && movingTip[1] < 700);
assert.equal(position()[0], 12);
assert.equal(position()[1], movingTip[1] / 2 + 18);
frameTime = 220;
assert.deepEqual(paint(), [1100, 700]);
assert.deepEqual(position(), [212, 252]);
// A taller pinned question remains near the pointer and inside the preview.
emit({type: "assistant_message", kind: "question", id: 1, text: "应该发给哪个小组？"});
subtitle.offsetHeight = 280;
paint();
assert.deepEqual(position(), [212, 52]);
emit({type: "session_state", connected: true, px: [0, 0]});
assert.deepEqual(paint(), [0, 0]);
assert.deepEqual(position(), [18, 18]);
// The overlay follows preview resizing, without waiting for another model event.
getElement("stage").clientWidth = 400;
getElement("stage").clientHeight = 250;
getElement("overlay").canvas.getBoundingClientRect = () => ({left: 41, top: 61, width: 400, height: 250});
subtitle.offsetWidth = 260;
subtitle.offsetHeight = 120;
emit({type: "session_state", connected: true, px: [1270, 790]});
paint();
assert.ok(position()[0] >= 12 && position()[0] + 260 <= 388);
assert.ok(position()[1] >= 12 && position()[1] + 120 <= 238);
assert.equal(subtitle.dataset.kind, "question");
assert.equal(getElement("subtitleText").textContent, "应该发给哪个小组？");
console.log(JSON.stringify({passed: true}));
"""


NONTERMINAL_ERROR_CONFIRM_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const lastAction = () => {
  const rows = getElement("activity").children;
  assert.ok(rows.length > 0, "expected at least one action row");
  const item = rows[rows.length - 1];
  return {
    status: item.children[1].dataset.status,
    message: item.children[2].textContent,
  };
};

// 1. Non-terminal error (terminal: false) preserves an open confirmation and waiting row.
emit({type: "task", text: "发送邮件", route: "look"});
emit({type: "action_started", action_id: 1, action: {action: "click", target: "发送"}});
emit({type: "confirm_request", id: 7, desktop: false, action: {action: "click", target: "发送"}});
assert.equal(getElement("confirm").style.display, "block");
assert.equal(getElement("yes").hidden, false);
assert.equal(lastAction().status, "waiting");

emit({type: "error", terminal: false, message: "ConnectTimeout: ASR timeout"});
assert.equal(getElement("confirm").style.display, "block");
assert.equal(getElement("yes").hidden, false);
assert.equal(getElement("taskState").dataset.state, "working");
assert.equal(getElement("taskState").textContent, "等待你的确认");
assert.match(getElement("taskResult").textContent, /ConnectTimeout: ASR timeout/);
assert.equal(getElement("voiceState").textContent, "出现错误");
assert.equal(lastAction().status, "waiting");
assert.equal(lastAction().message, "");

getElement("yes").onclick();
assert.deepEqual(sent.pop(), {type: "confirm", id: 7, ok: true});
assert.equal(getElement("confirm").style.display, "none");
emit({type: "action", action_id: 1, status: "succeeded", action: {action: "click", target: "发送"}});
assert.equal(lastAction().status, "succeeded");
emit({type: "done", status: "completed", answer: "已发送"});

// 2. Omitted-terminal front error preserves desktop confirmation and waiting row.
emit({type: "task", text: "删除草稿", route: "look"});
emit({type: "action_started", action_id: 2, action: {action: "click", target: "删除"}});
emit({type: "confirm_request", id: 8, desktop: true, action: {action: "click", target: "删除"}});
emit({type: "error", message: "front closed: ws closed"});
assert.equal(getElement("confirm").style.display, "block");
assert.equal(getElement("yes").hidden, true);
assert.equal(getElement("taskState").textContent, "等待你的确认");
assert.equal(lastAction().status, "waiting");
emit({type: "declined"});
assert.equal(getElement("confirm").style.display, "none");
assert.equal(lastAction().status, "cancelled");
assert.equal(getElement("taskState").dataset.state, "cancelled");

// 3. Ordinary in-flight action survives both terminal: false and omitted-terminal errors.
emit({type: "task", text: "打开页面", route: "look"});
emit({type: "action_started", action_id: 3, action: {action: "click", target: "链接"}});
emit({type: "error", terminal: false, message: "ConnectTimeout: ASR timeout"});
assert.equal(lastAction().status, "pending");
assert.equal(getElement("taskState").dataset.state, "working");
emit({type: "error", message: "front: RuntimeError: stream closed"});
assert.equal(lastAction().status, "pending");
assert.equal(getElement("taskState").dataset.state, "working");
emit({type: "action", action_id: 3, status: "succeeded", action: {action: "click", target: "链接"}});
assert.equal(lastAction().status, "succeeded");
emit({type: "done", status: "completed", answer: "已打开"});

// 4. Terminal error still dismisses confirmation, fails the pending row, and ends the task.
emit({type: "task", text: "提交表单", route: "look"});
emit({type: "action_started", action_id: 4, action: {action: "click", target: "提交"}});
emit({type: "confirm_request", id: 9, desktop: false, action: {action: "click", target: "提交"}});
emit({type: "error", terminal: true, message: "RuntimeError: browser crashed"});
assert.equal(getElement("confirm").style.display, "none");
assert.equal(lastAction().status, "failed");
assert.equal(lastAction().message, "RuntimeError: browser crashed");
assert.equal(getElement("taskState").dataset.state, "failed");

// 5. Standalone error while idle still reports failure.
emit({type: "error", terminal: false, message: "ConnectTimeout: idle ASR"});
assert.equal(getElement("taskState").dataset.state, "failed");
assert.equal(getElement("taskState").textContent, "发生错误");
emit({type: "error", message: "front: ConnectionError: offline"});
assert.equal(getElement("taskState").dataset.state, "failed");
assert.equal(getElement("taskState").textContent, "发生错误");

console.log(JSON.stringify({passed: true}));
"""


LATE_JOIN_ERROR_CONFIRM_SCENARIO_JS = r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const row = () => {
  const item = getElement("activity").children[0];
  return {
    status: item.children[1].dataset.status,
    message: item.children[2].textContent,
  };
};

// Fresh client joining mid-task (no task event) preserves confirmation across non-terminal errors.
emit({type: "action_started", action_id: 1, action: {action: "click", target: "付款"}});
emit({type: "confirm_request", id: 10, desktop: false, action: {action: "click", target: "付款"}});
emit({type: "error", terminal: false, message: "ConnectTimeout: ASR timeout"});
emit({type: "error", message: "front closed: ws closed"});
assert.equal(getElement("confirm").style.display, "block");
assert.equal(row().status, "waiting");
assert.equal(getElement("taskState").textContent, "等待你的确认");

// A terminal error still dismisses confirmation and fails the waiting row.
emit({type: "error", terminal: true, message: "RuntimeError: session crashed"});
assert.equal(getElement("confirm").style.display, "none");
assert.equal(row().status, "failed");
assert.equal(row().message, "RuntimeError: session crashed");
assert.equal(getElement("taskState").dataset.state, "failed");

console.log(JSON.stringify({passed: true}));
"""


SPEAKER_SCENARIO_JS = r"""
const assert = require("assert").strict;
async function run() {
  activeWs.onopen();
  const scenario = "__CASE__";
  const speaker = getElement("speaker");
  const choose = id => { speaker.value = id; return speaker.onchange(); };
  const play = async () => { sendAudio(0.1); await new Promise(setImmediate); };
  const output = () => contexts.at(-1).sinkId || "default";
  const sinks = [];
  let resolveLate, rejectLate;
  FakeAudioContext.prototype.setSinkId = async function(id) {
    sinks.push(id);
    if (id === "busy") throw new Error("busy");
    if (id === "slow") await new Promise((resolve, reject) => { resolveLate = resolve; rejectLate = reject; });
    this.sinkId = id;
  };

  if (scenario === "unplugged") {
    sandbox.Option = class { constructor(text, value) { this.value = value; } };
    sandbox.navigator.mediaDevices = { enumerateDevices: async () => [{kind:"audiooutput", deviceId:"default", label:"Default"}] };
    let selected;
    Object.defineProperty(speaker, "value", {
      get: () => selected,
      set: id => { selected = speaker.children.some(option => option.value === id) ? id : ""; },
    });
    await sandbox.listDevices();
    assert.equal(speaker.value, "default");
    assert.equal(sandbox.localStorage.speaker, "usb");
  } else if (scenario === "busy") {
    await play();
    assert.deepEqual([speaker.value, output(), sandbox.localStorage.speaker], ["default", "default", "busy"]);
    getElement("stop").onclick();
    await play();
    assert.deepEqual(sinks, ["busy"]);
    const errors = getElement("log").children.filter(line => line.className === "err");
    assert.deepEqual(errors.map(line => line.textContent), [vm.runInContext('texts.speakerFailed("busy")', sandbox)]);
  } else if (scenario === "switch") {
    await choose("usb");
    assert.equal(sandbox.localStorage.speaker, undefined);
    await play();
    await choose("busy");
    assert.deepEqual([speaker.value, output(), sandbox.localStorage.speaker], ["usb", "usb", "usb"]);
    getElement("stop").onclick();
    await play();
    assert.deepEqual(sinks, ["usb", "busy", "usb"]);
    getElement("stop").onclick();
    await choose("busy");
    await play();
    assert.equal(output(), "usb");
  } else {
    await play();
    const switching = choose("slow");
    if (scenario === "stop") {
      getElement("stop").onclick();
      await choose("usb");
      await play();
      resolveLate();
      await switching;
      assert.deepEqual([speaker.value, output(), sandbox.localStorage.speaker], ["usb", "usb", "usb"]);
    } else {
      await choose(scenario === "empty" ? "" : "default");
      if (scenario === "reject") rejectLate(new Error("late"));
      else resolveLate();
      await switching;
      assert.deepEqual([speaker.value, output()], ["default", "default"]);
      assert.equal(sandbox.localStorage.speaker, scenario === "empty" ? undefined : "default");
    }
    if (scenario === "reject") {
      contexts.at(-1).sinkId = "";
      const before = sinks.length;
      await choose("busy");
      assert.deepEqual(sinks.slice(before), ["busy"]);
    }
  }
  console.log(JSON.stringify({passed: true}));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


DEVICES_SCENARIO_JS = r"""
const assert = require("assert").strict;
const plugged = ["default", "usb", "busy"];
const requested = [];
const tracks = [];
const states = () => sent.splice(0).filter((event) => event.type === "mic_state").map((event) => event.active ? "listening" : event.pending ? "opening" : "paused");
let allowed = false;
sandbox.Blob = class { constructor(parts) { this.source = parts.join(""); } };
sandbox.URL = { createObjectURL: (blob) => blob.source, revokeObjectURL() {} };
sandbox.Option = class { constructor(text, value) { Object.assign(this, { text, value }); } };
sandbox.AudioContext = class extends FakeAudioContext {
  constructor(options) {
    super(options);
    this.sinks = [];
    this.audioWorklet.addModule = async (source) => vm.runInNewContext(source, {
      sampleRate: this.sampleRate,
      AudioWorkletProcessor: class {},
      registerProcessor: (name, Processor) => { this.processor = new Processor(); },
    });
  }
  async setSinkId(id) { this.sinks.push(id); }
};
sandbox.navigator = { mediaDevices: {
  enumerateDevices: async () => plugged.flatMap((deviceId) => ["audioinput", "audiooutput"].map((kind) => ({ kind, deviceId, label: deviceId }))),
  async getUserMedia({ audio }) {
    const wanted = audio.deviceId.exact;
    if (!allowed) throw Object.assign(new Error(""), { name: "NotAllowedError" });
    requested.push(wanted ?? null);
    if (wanted === "busy") throw Object.assign(new Error(""), { name: "NotReadableError" });
    if (wanted && !plugged.includes(wanted)) throw Object.assign(new Error(""), { name: "OverconstrainedError" });
    const track = { label: wanted ?? "default", stopped: 0, stop() { this.stopped++; }, addEventListener() {}, getSettings: () => ({ deviceId: track.label }) };
    tracks.push(track);
    return { getTracks: () => [track] };
  },
} };
const hear = (sample, seconds) => {
  const node = workletNodes.at(-1);
  node.context.processor.port = { postMessage: (data) => node.port.onmessage({ data }) };
  for (let heard = 0; heard < seconds; heard += 0.128) node.context.processor.process([[new Float32Array(2048).fill(sample)]]);
  return getElement("silentMicrophone").hidden ? null : getElement("silentMicrophone").textContent;
};
const choose = (id, deviceId) => { getElement(id).value = deviceId; return getElement(id).onchange(); };
const start = () => getElement("mic").onclick();

async function run() {
  activeWs.onopen();
  const { navigator } = sandbox;
  sandbox.navigator = {};
  await start();
  assert.match(getElement("micStatus").textContent, /无法打开麦克风/);
  assert.equal(getElement("mic").disabled, false);
  sandbox.navigator = navigator;

  allowed = true;
  await start();
  assert.match(getElement("micStatus").textContent, /麦克风已开启/);
  assert.equal(hear(1 / 32768, 10), null);
  assert.equal(hear(0, 2), null);
  assert.equal(hear(0.1, 0.1), null);
  assert.equal(hear(0, 2), null);
  assert.match(hear(0, 4), /「default」没有声音/);
  assert.deepEqual(sandbox.localStorage, {});

  states();
  await choose("microphone", "usb");
  assert.deepEqual(states(), ["opening", "listening"]);
  assert.equal(getElement("silentMicrophone").hidden, true);
  assert.equal(hear(0.1, 1), null);
  assert.deepEqual(tracks.map((track) => track.stopped), [1, 0]);

  await choose("microphone", "busy");
  assert.deepEqual(states(), []);
  assert.match(getElement("micStatus").textContent, /无法打开所选麦克风/);
  assert.deepEqual([getElement("microphone").value, getElement("microphone").disabled, sandbox.localStorage.microphone, tracks[1].stopped], ["usb", false, "usb", 0]);

  await start();
  await start();
  assert.equal(requested.at(-1), "usb");
  states();

  const switching = choose("microphone", "default");
  await start();
  await switching;
  assert.deepEqual(states(), ["paused"]);
  assert.deepEqual(tracks.map((track) => track.stopped), [1, 1, 1, 1]);
  assert.equal(sandbox.localStorage.microphone, "usb");
  await choose("microphone", "usb");
  assert.deepEqual([states(), tracks.length], [[], 4]);

  sendAudio(0.1);
  await choose("speaker", "usb");
  getElement("stop").onclick();
  sendAudio(0.1);
  assert.deepEqual(contexts.filter((context) => context.sampleRate === 24000).map((context) => context.sinks), [["usb"], ["usb"]]);

  await start();
  const { getUserMedia } = navigator.mediaDevices;
  let rejectSwitch;
  navigator.mediaDevices.getUserMedia = () => new Promise((_, reject) => { rejectSwitch = reject; });
  const pending = choose("microphone", "busy");
  await start();
  await choose("microphone", "default");
  rejectSwitch(new Error("device busy"));
  await pending;
  navigator.mediaDevices.getUserMedia = getUserMedia;
  assert.equal(getElement("microphone").value, "default");
  await start();
  assert.equal(requested.at(-1), "default");
  assert.equal(sandbox.localStorage.microphone, "default");
  await start();
  await choose("microphone", "usb");

  plugged.splice(1);
  requested.length = 0;
  await start();
  assert.deepEqual(requested, ["usb", null]);
  assert.deepEqual([getElement("microphone").value, sandbox.localStorage.microphone], ["default", "usb"]);
  hear(0, 4);
  activeWs.close();
  assert.deepEqual([tracks.at(-1).stopped, getElement("microphone").disabled, getElement("silentMicrophone").hidden], [1, true, true]);
  console.log(JSON.stringify({ passed: true }));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""


@unittest.skipIf(shutil.which("node") is None, "Node.js is required")
class ClientPlaybackClockTest(unittest.TestCase):
    def run_client_harness(
        self, scenario: str = PLAYBACK_SCENARIO_JS, *, saved_speaker: str = ""
    ) -> dict:
        html = CLIENT_HTML.read_text(encoding="utf-8")
        self.assertRegex(html, re.compile(r"<script>[\s\S]*</script>"))
        proc = subprocess.run(
            [
                "node",
                "-e",
                HARNESS_SETUP_JS + scenario,
                str(CLIENT_HTML),
                saved_speaker,
            ],
            check=True,
            capture_output=True,
            encoding="utf-8",
        )
        return json.loads(proc.stdout)

    def test_subtitle_follows_the_animated_agent_pointer_and_stays_in_bounds(
        self,
    ) -> None:
        self.assertEqual(
            self.run_client_harness(SUBTITLE_POSITION_SCENARIO_JS), {"passed": True}
        )

    def test_failures_stay_in_status_and_preserve_only_a_pending_question(self) -> None:
        self.assertEqual(
            self.run_client_harness(ERROR_SUBTITLE_SCENARIO_JS), {"passed": True}
        )

    def test_nonterminal_errors_preserve_pending_confirmations_and_actions(
        self,
    ) -> None:
        self.assertEqual(
            self.run_client_harness(NONTERMINAL_ERROR_CONFIRM_SCENARIO_JS),
            {"passed": True},
        )
        self.assertEqual(
            self.run_client_harness(LATE_JOIN_ERROR_CONFIRM_SCENARIO_JS),
            {"passed": True},
        )

    def test_changed_question_keeps_the_draft_without_overwriting_new_text(
        self,
    ) -> None:
        """A command that reached the gateway during a new question disappeared from the input."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
const field = getElement("text");
const edit = text => { field.value = text; field.oninput(); };
const submit = () => getElement("textform").onsubmit({preventDefault() {}});
emit({type: "ready", screen: "browser"});
emit({type: "task", text: "Plan the day", route: "look"});
edit("Friday");
submit();
assert.deepEqual(sent.pop(), {type: "text", text: "Friday", question_id: 0});
emit({type: "assistant_message", kind: "question", id: 1, text: "Which day?"});
emit({type: "question_changed", text: "Friday"});
assert.equal(field.value, "Friday");
assert.match(getElement("voiceState").textContent, /问题已更新/);
assert.equal(sent.length, 0);
submit();
assert.deepEqual(sent.pop(), {type: "text", text: "Friday", question_id: 1});
edit("Read notes");
submit();
assert.deepEqual(sent.pop(), {type: "text", text: "Read notes", question_id: 1});
emit({type: "question_answered", id: 1, text: "Friday"});
emit({type: "question_changed", text: "Read notes"});
emit({type: "assistant_message", kind: "question", id: 2, text: "Which note?"});
submit();
assert.equal(sent.length, 0);
assert.equal(field.value, "Read notes");
submit();
assert.deepEqual(sent.pop(), {type: "text", text: "Read notes", question_id: 2});
edit("New draft");
emit({type: "question_changed", text: "Read notes"});
assert.match(getElement("voiceState").textContent, /Read notes/);
console.log(JSON.stringify({draft: field.value}));
"""
            ),
            {"draft": "New draft"},
        )

    def test_both_languages_have_every_text_the_page_uses(self) -> None:
        self.assertEqual(self.run_client_harness(TEXTS_SCENARIO_JS), {"passed": True})

    def test_the_language_changes_in_the_middle_of_a_task(self) -> None:
        """Reloading the page for another language would end the session, so shown texts change in place."""
        self.assertEqual(
            self.run_client_harness(LANGUAGE_SCENARIO_JS), {"passed": True}
        )

    def test_model_subtitles_and_question_bound_replies(self) -> None:
        self.assertEqual(
            self.run_client_harness(DIALOGUE_SCENARIO_JS), {"passed": True}
        )

    def test_stop_and_discard_clear_only_unfinished_speech(self) -> None:
        """The Heard panel kept a cancelled partial after Stop or a microphone pause."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const heard = () => getElement("heard").textContent;
const start = { type: "speech_started" };
const partial = { type: "user_text", text: "Read the", partial: true };
const final = { type: "user_text", text: "Read the report.", partial: false, caption_id: 1 };
for (const reason of ["button", "bar"]) {
  const stop = { type: "stopped", reason };
  emit(start);
  emit(final);
  emit(stop);
  assert.equal(heard(), final.text);
  emit(start);
  emit(stop);
  assert.equal(heard(), "—");
  emit({ type: "dictation", on: true });
  emit(start);
  emit(partial);
  emit({ type: "dictation", on: false });
  emit(stop);
  assert.equal(heard(), "—");
  // A page opened mid-sentence sees the partial without speech_started.
  emit(partial);
  emit({ ...stop, new_speech: true });
  assert.equal(heard(), partial.text);
  emit(stop);
  assert.equal(heard(), "—");
}
for (const end of [{ type: "speech_stopped", discarded: true }, { type: "ignored", reason: "no_speech", text: "" }]) {
  emit(start);
  emit(partial);
  emit(end);
  assert.equal(heard(), "—");
}
console.log(JSON.stringify(getElement("captions").children.map(line => line.textContent)));
"""
            ),
            ["你：Read the report."],
        )

    def test_carried_caption_replaces_only_its_own_final_text(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const say = (text, caption_id, partial = false) => emit({type: "user_text", text, caption_id, partial});
const rows = () => getElement("captions").children.map(line => line.textContent);
say("往上。", 1);
emit({type: "front_text", text: "…"});
say("往上，改成往下。", 1, true);
const first = rows();
say("往上，改成往下。", 1);
emit({type: "speech_started"});
say("下一句", 2, true);
emit({type: "ignored", reason: "not_heard", discarded_caption_id: 1});
const restored = [rows(), getElement("heard").textContent];
say("往上，改成往下。", 1);
say("往上，改成往下。", 2);
say("往上。");
console.log(JSON.stringify([first, restored, rows()]));
"""
            ),
            [
                ["你：往上。", "…"],
                [["你：往上。", "…"], "下一句"],
                ["你：往上，改成往下。", "…", "你：往上，改成往下。", "你：往上。"],
            ],
        )

    def test_unsent_draft_stays_with_its_dictation(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const field = getElement("text");
const dictate = on => activeWs.onmessage({ data: JSON.stringify({ type: "dictation", on }) });
for (const transitions of [[true], [false, true], [false]]) {
  field.value = "保留";
  field.oninput();
  transitions.forEach(dictate);
  getElement("textform").onsubmit({ preventDefault() {} });
  assert.equal(sent.length, 0);
  assert.equal(field.value, "保留");
  field.value = "改写";
  field.oninput();
  getElement("textform").onsubmit({ preventDefault() {} });
  assert.deepEqual(sent.splice(0), [transitions.at(-1)
    ? { type: "text", text: "改写" }
    : { type: "text", text: "改写", question_id: 0 }]);
}
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_only_the_submitted_dictation_turn_can_release_a_draft(self) -> None:
        """A caption or an earlier action ending cannot decide how to use the submitted text."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const field = getElement("text");
const edit = text => { field.value = text; field.oninput(); };
const submit = () => getElement("textform").onsubmit({ preventDefault() {} });
const end = turn => emit({ type: "speech_stopped", dictation_turn: turn });
const resolve = (turn, status = "completed") => emit({ type: "dictation_resolved", dictation_turn: turn, status });
emit({ type: "ready", screen: "browser" });
emit({ type: "dictation", on: true, dictation_turn: 1 });
edit("正文");
submit();
submit();
emit({ type: "user_text", partial: false, text: "上一句", caption_id: 1 });
emit({ type: "done", dictation: true, status: "completed" });
resolve(0);
assert.equal(field.value, "正文");
assert.equal(sent.length, 0);
resolve(1);
resolve(1);
assert.deepEqual(sent.splice(0), [{ type: "text", text: "正文" }]);
end(2);
field.value = "向左"; // Autofill can set the value without firing input.
submit();
emit({ type: "dictation", on: false });
assert.equal(sent.length, 0);
resolve(2);
assert.deepEqual(sent.splice(0), [{ type: "text", text: "向左", question_id: 0 }]);
edit("全选");
submit();
assert.deepEqual(sent.splice(0), [{ type: "text", text: "全选", question_id: 0 }]);
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_pending_dictation_keeps_text_when_the_browser_target_changes(self) -> None:
        """A late success sent a draft after another page muted the mic or a prompt took over."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const field = getElement("text");
const submit = text => {
  field.value = text;
  field.oninput();
  getElement("textform").onsubmit({ preventDefault() {} });
};
emit({ type: "ready", screen: "browser" });
let turn = 0;
for (const target of ["mic", "question", "prompt"]) {
  emit({ type: "dictation", on: true, dictation_turn: ++turn });
  submit("向左");
  if (target === "mic") {
    emit({ type: "dictation", on: false });
    emit({ type: "mic_state", active: false, pending: false });
  } else if (target === "question") {
    emit({ type: "assistant_message", kind: "question", id: 1, text: "哪一天？" });
  } else {
    emit({ type: "confirm_request", id: 2, action: { action: "click", element: "样例" } });
  }
  emit({ type: "dictation_resolved", dictation_turn: turn, status: target === "mic" ? "cancelled" : "completed" });
  assert.equal(field.value, "向左", target);
  assert.equal(sent.length, 0, target);
  if (target === "question") {
    submit("周五");
    assert.deepEqual(sent.pop(), { type: "question_response", id: 1, text: "周五" });
    emit({ type: "question_answered", id: 1 });
  }
}
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_a_prompt_cannot_consume_a_dictation_draft_in_either_order(self) -> None:
        """A prompt could send the text on Enter or leave a submission armed after the prompt closed."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const field = getElement("text");
const submit = () => {
  field.value = "向左";
  field.oninput();
  getElement("textform").onsubmit({ preventDefault() {} });
};
const results = [];
emit({ type: "ready", screen: "browser" });
emit({ type: "dictation", on: true });
for (const id of [1, 2, 3]) {
  emit({ type: "speech_stopped", dictation_turn: id });
  if (id !== 1) submit();
  if (id === 3) {
    emit({ type: "assistant_message", kind: "question", id, text: "哪一天？" });
    emit({ type: "question_answered", id, text: "周五" });
  } else {
    emit({ type: "confirm_request", id, action: { action: "click", element: "样例" } });
    if (id === 1) submit();
    getElement(id === 1 ? "no" : "yes").onclick();
  }
  emit({ type: "dictation_resolved", dictation_turn: id, status: "completed" });
  results.push([field.value, sent.splice(0)]);
}
console.log(JSON.stringify(results));
"""
            ),
            [
                ["向左", [{"type": "confirm", "id": 1, "ok": False}]],
                ["向左", [{"type": "confirm", "id": 2, "ok": True}]],
                ["向左", []],
            ],
        )

    def test_cancelled_or_failed_dictation_keeps_the_browser_draft(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const field = getElement("text");
const edit = text => { field.value = text; field.oninput(); };
emit({ type: "ready", screen: "browser" });
let turn = 0;
for (const reason of ["failed", "cancelled", "edit", "unsent", "stop", "restart", "speech", "disconnect"]) {
  emit({ type: "dictation", on: true });
  emit({ type: "speech_stopped", dictation_turn: ++turn });
  edit("保留");
  if (reason !== "unsent") getElement("textform").onsubmit({ preventDefault() {} });
  if (reason === "edit") { edit("修改"); edit("保留"); }
  if (reason === "stop") getElement("stop").onclick();
  if (reason === "speech") emit({ type: "speech_started" });
  if (reason === "disconnect") activeWs.close();
  if (reason === "restart") {
    emit({ type: "dictation", on: false });
    emit({ type: "dictation", on: true });
  }
  if (reason === "failed") {
    emit({ type: "user_text", text: "上一句", partial: false, caption_id: 1 });
    emit({ type: "action", action: { action: "type_text", text: "上一句" }, status: "failed" });
  }
  if (reason === "cancelled") emit({ type: "user_text", text: "关掉听写", partial: false, caption_id: 2 });
  const status = ["failed", "cancelled"].includes(reason) ? reason : "completed";
  emit({ type: "dictation_resolved", dictation_turn: turn, status });
  if (reason === "cancelled") {
    emit({ type: "dictation", on: false });
    emit({ type: "stopped", reason: "button" });
  }
  if (reason === "failed") {
    assert.match(getElement("voiceState").textContent, /保留/);
    assert.doesNotMatch(getElement("voiceState").textContent, /未能识别/);
  }
  assert.equal(field.value, "保留", reason);
  assert.equal(sent.filter(e => e.type === "text").length, 0, reason);
}
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_dictation_returns_to_listening_without_losing_new_speech(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const voice = () => getElement("voiceState").textContent;
const begin = (action_id, text) => {
  emit({ type: "speech_started" });
  emit({ type: "speech_stopped" });
  emit({ type: "user_text", text, partial: false });
  const action = { action_id, action: { action: "type_text", text } };
  emit({ type: "action_started", ...action });
  return action;
};
emit({ type: "dictation", on: true });
const first = begin(1, "旧句。");
const message = "页面已变化，这句话未输入。";
emit({ type: "action", ...first, status: "failed", message });
emit({ type: "done", dictation: true, status: "stuck", answer: message });
assert.equal(getElement("activity").children[0].children[2].textContent, message);
assert.equal(getElement("taskState").textContent, "听写中");
assert.match(voice(), /^听写中/);
assert.equal(vm.runInNewContext("pendingSpeech", sandbox), false);

begin(2, "第一句。");
emit({ type: "speech_started" });
emit({ type: "speech_stopped" });
emit({ type: "user_text", text: "第二句。", partial: false });
emit({ type: "stopped", reason: "superseded" });
const joined = { action_id: 3, action: { action: "type_text", text: "第一句。第二句。" } };
emit({ type: "action_started", ...joined });
emit({ type: "action", ...joined, status: "succeeded" });
emit({ type: "done", dictation: true, status: "completed" });
assert.equal(vm.runInNewContext("taskActive", sandbox), true);
assert.equal(getElement("taskState").textContent, "听写中");
assert.match(voice(), /^听写中/);

const next = begin(4, "新句。");
emit({ type: "speech_started" });
emit({ type: "action", ...next, status: "succeeded" });
assert.equal(getElement("taskState").textContent, "听写中");
emit({ type: "speech_stopped" });
emit({ type: "assistant_message", kind: "question", id: 1, text: "继续吗？" });
emit({ type: "done", dictation: true, status: "completed" });
assert.equal(voice(), "正在识别语音…");
assert.equal(getElement("subtitleText").textContent, "继续吗？");
emit({ type: "stopped", reason: "superseded" });
assert.equal(vm.runInNewContext("pendingQuestionId", sandbox), null);
assert.equal(getElement("subtitle").hidden, true);
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_dictation_end_keeps_the_next_utterance(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
emit({ type: "dictation", on: true });
emit({ type: "speech_started" });
emit({ type: "dictation", on: false, new_speech: true });
emit({ type: "stopped", reason: "button", new_speech: true });
const listening = getElement("voiceState").textContent;
emit({ type: "speech_stopped" });
console.log(JSON.stringify([listening, getElement("voiceState").textContent,
  vm.runInNewContext("[pendingSpeech, taskActive, dictating]", sandbox)]));
"""
            ),
            ["正在听你说话…", "正在识别语音…", [True, False, False]],
        )

    def test_next_waiting_request_replaces_the_declined_one(self) -> None:
        """The subtitle still asked to start the first request when yes would start the second."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
emit({ type: "task", text: "Read the clock", route: "look" });
emit({ type: "done", status: "completed", answer: '14:25\nYou also said "Click Amber". Do it now? Say yes to start.' });
emit({ type: "ignored", text: "No thanks" });
const next = 'You also said "Click Orion". Do it now? Say yes to start.';
emit({ type: "assistant_message", kind: "progress", offer: true, text: next });
console.log(JSON.stringify([getElement("taskResult").textContent === next,
    getElement("subtitleText").textContent === next, getElement("subtitle").hidden]));
"""
            ),
            [True, True, False],
        )

    def test_only_requested_progress_finishes_the_voice_query(self) -> None:
        """The page kept saying it was processing the question after showing the answer."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
const voice = () => getElement("voiceState").textContent;
emit({ type: "speech_started" });
emit({ type: "assistant_message", kind: "mic_check", requested: true, text: "听到了。" });
assert.equal(voice(), "听到了。");
emit({ type: "task", text: "整理报告", route: "look" });
emit({ type: "action_started", action_id: 1, action: { action: "click", element: "Open" } });
emit({ type: "speech_started" });
emit({ type: "assistant_message", kind: "progress", text: "正在查找报告。" });
emit({ type: "speech_stopped" });
assert.equal(voice(), "正在识别语音…");
emit({ type: "user_text", text: "进度怎么样？", partial: false });
emit({ type: "assistant_message", kind: "progress", requested: true, text: "正在打开报告。" });
assert.equal(voice(), "等待指令");
assert.equal(getElement("subtitleText").textContent, "正在打开报告。");
assert.equal(getElement("task").textContent, "整理报告");
assert.equal(getElement("taskState").dataset.state, "working");
assert.equal(getElement("activity").children[0].children[1].dataset.status, "pending");
emit({ type: "done", status: "completed", answer: "报告已整理。" });
emit({ type: "user_text", text: "进度怎么样？", partial: false });
emit({ type: "ignored", reason: "stale_progress" });
assert.equal(getElement("taskState").dataset.state, "completed");
assert.equal(getElement("subtitleText").textContent, "报告已整理。");
emit({ type: "mic_state", active: false, pending: false });
getElement("languages").onclick({ target: { lang: "en" } });
assert.equal(voice(), "Waiting for a command");
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_tts_stereo_frames_and_front_audio_use_their_own_rates(self) -> None:
        self.assertEqual(self.run_client_harness(TTS_STEREO_JS), {"passed": True})

    def test_tts_discards_late_chunks_after_gateway_or_local_stop(self) -> None:
        self.assertEqual(self.run_client_harness(TTS_STOP_JS), {"passed": True})

    def test_speech_started_does_not_stop_tts_by_itself(self) -> None:
        self.assertEqual(self.run_client_harness(TTS_BARGE_IN_JS), {"passed": True})

    def test_stopping_tts_keeps_front_audio_on_the_same_playback_clock(self) -> None:
        """An interruption stopped the front or missed TTS depending on which arrived last."""
        for reason in ("speech_started", "other conversation", "superseded"):
            with self.subTest(reason=reason):
                self.assertEqual(
                    self.run_client_harness(
                        TTS_MIXED_STOP_JS.replace("__REASON__", reason)
                    ),
                    {"passed": True},
                )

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

    def test_stop_after_joining_a_running_task(self) -> None:
        """After a reload, the page lost progress and still showed a pending action after Stop."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
activeWs.onopen();
emit({ type: "ready", screen: "browser" });
emit({ type: "task", route: "look", text: "Next slide" });
emit({ type: "assistant_message", kind: "progress", text: "Checking the slide" });
const progress = getElement("subtitleText").textContent;
const click = { action: "click", element: "Next" };
emit({ type: "action", action_id: 1, action: click, status: "succeeded" });
emit({ type: "action_started", action_id: 2, action: click });
emit({ type: "stopped", reason: "button" });
const statuses = getElement("activity").children.map(row => row.children[1].dataset.status);
console.log(JSON.stringify([getElement("task").textContent, progress, getElement("taskState").dataset.state, statuses]));
"""
            ),
            ["Next slide", "Checking the slide", "stopped", ["succeeded", "cancelled"]],
        )

    def test_browser_disconnect_during_an_action(self) -> None:
        """The page reported cancellation even though the browser task could continue."""
        self.assertEqual(
            self.run_client_harness(
                r"""
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
activeWs.onopen();
emit({ type: "ready", screen: "browser" });
emit({ type: "task", route: "look", text: "Next slide" });
emit({ type: "action_started", action_id: 1, action: { action: "click", element: "Next" } });
activeWs.close(1006);
console.log(JSON.stringify([getElement("taskResult").textContent,
  getElement("activity").children[0].children[1].dataset.status]));
"""
            ),
            ["结果待确认", "uncertain"],
        )

    def test_a_finished_task_shows_its_steps_and_time(self) -> None:
        self.assertEqual(
            self.run_client_harness(TASK_TIME_SCENARIO_JS), {"passed": True}
        )

    def test_native_microphone_state_and_pending_cleanup(self) -> None:
        self.assertEqual(
            self.run_client_harness(MIC_CONTROL_SCENARIO_JS), {"passed": True}
        )

    def test_a_second_microphone_stops_opening_and_explains_why(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({data: JSON.stringify(event)});
let finish;
const track = { stopped: false, stop() { this.stopped = true; } };
sandbox.navigator = { mediaDevices: { getUserMedia: () => new Promise(resolve => { finish = resolve; }) } };
async function run() {
  activeWs.onopen();
  const opening = getElement("mic").onclick();
  emit({type: "mic_control", active: false, reason: "microphone_in_use"});
  finish({getTracks: () => [track]});
  await opening;
  assert.equal(track.stopped, true);
  assert.match(getElement("micStatus").textContent, /另一个页面/);
  assert.equal(getElement("mic").disabled, false);
  assert.equal(getElement("text").disabled, false);
  assert.equal(sent.at(-1).active, false);
  console.log(JSON.stringify({passed: true}));
}
run().catch(error => { console.error(error); process.exitCode = 1; });
"""
            ),
            {"passed": True},
        )

    def test_microphone_pause_clears_pending_speech_and_preserves_task(self) -> None:
        self.assertEqual(
            self.run_client_harness(
                r"""
const assert = require("assert").strict;
const emit = event => activeWs.onmessage({ data: JSON.stringify(event) });
activeWs.onopen();
emit({ type: "speech_started" });
emit({ type: "speech_stopped" });
assert.equal(getElement("voiceState").textContent, "正在识别语音…");
emit({ type: "mic_state", active: false, pending: true });
assert.equal(getElement("voiceState").textContent, "正在识别语音…");
emit({ type: "mic_state", active: false, pending: false });
assert.equal(getElement("voiceState").textContent, "已暂停监听");
assert.equal(getElement("heard").textContent, "—");
assert.equal(vm.runInNewContext("pendingSpeech", sandbox), false);
emit({ type: "mic_state", active: false, pending: true });
assert.equal(getElement("voiceState").textContent, "已暂停监听");
emit({ type: "mic_state", active: true, pending: false });
assert.equal(getElement("voiceState").textContent, "等待指令");

emit({ type: "task", text: "Existing task", route: "look" });
emit({ type: "speech_started" });
emit({ type: "speech_stopped" });
emit({ type: "mic_state", active: false, pending: false });
assert.equal(getElement("voiceState").textContent, "已暂停监听");
assert.equal(getElement("task").textContent, "Existing task");
assert.equal(vm.runInNewContext("taskActive", sandbox), true);
emit({ type: "user_text", text: "Committed request", partial: false });
emit({ type: "task", text: "Committed request", route: "look" });
emit({ type: "mic_state", active: true, pending: false });
assert.equal(getElement("voiceState").textContent, "指令已接收");
assert.equal(getElement("task").textContent, "Committed request");
assert.equal(vm.runInNewContext("taskActive", sandbox), true);
console.log(JSON.stringify({ passed: true }));
"""
            ),
            {"passed": True},
        )

    def test_native_fallback_keeps_browser_controls_and_microphone(self) -> None:
        self.assertEqual(
            self.run_client_harness(NATIVE_FALLBACK_SCENARIO_JS), {"passed": True}
        )

    def test_late_worklet_setup_cannot_restart_cancelled_capture(self) -> None:
        """Finishing asynchronous worklet loading must not resurrect a cancelled mic."""
        for ending in ("mute", "close", "unplug"):
            with self.subTest(ending=ending):
                self.assertEqual(
                    self.run_client_harness(
                        LATE_WORKLET_SCENARIO_JS.replace("__ENDING__", ending)
                    ),
                    {"passed": True},
                )

    def test_speaker_selection(self) -> None:
        """A failed or superseded switch left the selected output out of sync."""
        for case, saved in (
            ("unplugged", "usb"),
            ("busy", "busy"),
            ("switch", ""),
            ("stop", ""),
            ("empty", ""),
            ("default", ""),
            ("reject", ""),
        ):
            with self.subTest(case=case):
                scenario = SPEAKER_SCENARIO_JS.replace("__CASE__", case)
                self.assertEqual(
                    self.run_client_harness(
                        PLAYBACK_SCENARIO_JS + scenario, saved_speaker=saved
                    ),
                    {"passed": True},
                )

    def test_saved_speaker_without_output_selection(self) -> None:
        """A saved speaker dropped the first audio chunk without output selection."""
        scenario = r"""
sendAudio(0.1);
sendAudio(0.1);
console.log(JSON.stringify(contexts[0].starts));
"""
        self.assertEqual(
            self.run_client_harness(
                PLAYBACK_SCENARIO_JS + scenario, saved_speaker="usb"
            ),
            [0, 0.1],
        )

    def test_a_dead_microphone_is_named_and_can_be_replaced(self) -> None:
        """A virtual default microphone delivered only zeros while the page kept saying it was listening."""
        self.assertEqual(
            self.run_client_harness(PLAYBACK_SCENARIO_JS + DEVICES_SCENARIO_JS),
            {"passed": True},
        )

    def test_duplicate_page_close_releases_capture_and_explains_the_close(self) -> None:
        """A duplicate page must stop audio and retain the specific close reason."""
        self.assertEqual(
            self.run_client_harness(DUPLICATE_PAGE_SCENARIO_JS), {"passed": True}
        )


if __name__ == "__main__":
    unittest.main()
