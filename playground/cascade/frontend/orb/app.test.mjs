import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { ReplyMediaGate } from "./reply_media_gate.js";
import { DuplexSession, drawsPluginFormat, registerPluginRenderer } from "./session.js";
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "./video_frame.js";

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8").replace(/^import .+;$/gm, "");
// The settings panel is the realtime page's module, served under this page's path by playground/cascade/app.py.
const settingsSource = readFileSync(new URL("../../../realtime/frontend/orb/settings.js", import.meta.url), "utf8");
const pageSource = readFileSync(new URL("./index.html", import.meta.url), "utf8");
const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

// The page with a settings panel that answers the given session options; locks records what the page asked the panel to lock
// and panelOptions what it constructed the panel with.
function createApp(sessionOptions) {
  const sockets = [];
  const posted = [];
  const locks = [];
  const panelOptions = [];
  const elements = new Map();
  const processors = new Map();
  let playback = null;
  vm.runInNewContext(workletSource, {
    sampleRate: 24000,
    AudioWorkletProcessor: class { constructor() { this.port = {}; } },
    registerProcessor: (name, processor) => processors.set(name, processor),
  });
  const clock = { ms: 12345 };
  const documentListeners = {};
  const context = vm.createContext({
    DuplexSession,
    drawsPluginFormat,
    registerPluginRenderer,
    ReplyMediaGate,
    JPEG_FRAME,
    VideoFrameView,
    jpegFrameRenderer,
    window: { DEMO_WS_URL: "ws://localhost/v1/realtime", addEventListener() {} },
    location: { search: "" },
    URLSearchParams,
    performance: { now: () => clock.ms },
    navigator: { mediaDevices: { getUserMedia: async () => { throw new Error("No microphone in playback test"); } } },
    document: {
      documentElement: { dataset: {} },
      hidden: false,
      addEventListener(name, listener) { documentListeners[name] = listener; },
      getElementById: (id) => {
        if (!elements.has(id)) elements.set(id, { dataset: {}, addEventListener() {}, setAttribute() {} });
        return elements.get(id);
      },
    },
    matchMedia: () => ({ matches: false }),
    localStorage: { getItem() { return null; } },
    setTimeout() {},
    clearTimeout() {},
    setInterval() {},
    requestAnimationFrame() {},
    ResizeObserver: class { observe() {} },
    Orb: class {},
    Settings: class {
      constructor(ui, options) { panelOptions.push(options); }
      async init() {}
      lock(locked) { locks.push(locked); }
      sessionOptions() { return sessionOptions; }
      micConstraint() { return {}; }
    },
    AudioContext: class {
      constructor({ sampleRate }) {
        this.sampleRate = sampleRate;
        this.audioWorklet = { addModule: async () => {} };
        this.destination = {};
      }
      async resume() {}
      async close() {}
      createAnalyser() { return {}; }
    },
    AudioWorkletNode: class {
      constructor(context, name, options) {
        this.processor = new (processors.get(name))(options);
        this.port = {
          onmessage: null,
          postMessage: (message) => {
            posted.push(message);
            this.processor.port.onmessage?.({ data: message });
          },
        };
        this.processor.port.postMessage = (data) => this.port.onmessage?.({ data });
        if (name === "playback-processor") playback = this.processor;
      }
      connect() { return this; }
    },
    WebSocket: class {
      static OPEN = 1;
      static CLOSING = 2;
      constructor() {
        this.readyState = 0;
        this.listeners = {};
        this.sent = [];
        sockets.push(this);
      }
      addEventListener(name, listener) { this.listeners[name] = listener; }
      send(text) { this.sent.push(JSON.parse(text)); }
      open() {
        this.readyState = 1;
        this.listeners.open();
        this.receive({ type: "session.created", session: { id: "test-session" } });
      }
      receive(event) { this.listeners.message({ data: JSON.stringify(event) }); }
      async close() { this.readyState = 3; await this.listeners.close({ code: 1000 }); }
    },
  });
  vm.runInContext(appSource, context);
  return {
    sockets,
    locks,
    panelOptions,
    posted,
    clock,
    run: (source) => vm.runInContext(source, context),
    hide: () => {
      context.document.hidden = true;
      documentListeners.visibilitychange();
    },
    connect: () => vm.runInContext("connect()", context),
    settled: () => vm.runInContext("eventChain", context),
    renderAudio: (sampleCount) => {
      const output = new Float32Array(sampleCount);
      for (let offset = 0; offset < sampleCount; offset += 128) {
        playback.process([], [[output.subarray(offset, offset + 128)]]);
      }
      return output;
    },
  };
}

async function firstSessionUpdate(app) {
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  await app.settled();
  return { socket, session: socket.sent.find((event) => event.type === "session.update").session };
}

test("the page has every element and every session.js export the shared settings module uses", async () => {
  const usedIds = [...new Set([...settingsSource.matchAll(/\bui\.([A-Za-z]+)/g)].map((match) => match[1]))];
  const pageIds = new Set([...pageSource.matchAll(/\bid="([A-Za-z]+)"/g)].map((match) => match[1]));
  const lookedUpIds = new Set([...appSource.match(/const ids = \[([^\]]*)\]/)[1].matchAll(/"([A-Za-z]+)"/g)].map((match) => match[1]));
  assert.deepEqual(usedIds.filter((id) => !pageIds.has(id)), []);
  assert.deepEqual(usedIds.filter((id) => !lookedUpIds.has(id)), []);
  const importedNames = [...settingsSource.matchAll(/^import \{([^}]+)\} from "\.\/session\.js";/gm)].flatMap((match) => match[1].split(",").map((name) => name.trim()));
  const session = await import("./session.js");
  assert.ok(importedNames.length > 0);
  assert.deepEqual(importedNames.filter((name) => typeof session[name] !== "function"), []);
});

test("the page offers no text-only replies, since its captions and truncate follow audio playback", () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  assert.equal(app.panelOptions.length, 1);
  assert.equal(app.panelOptions[0].offersTextOnly, false);
});

test("the page sends only output_modalities while the panel is empty and the chosen settings otherwise, locked during the call", async () => {
  const empty = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket, session } = await firstSessionUpdate(empty);
  assert.deepEqual(session, { output_modalities: ["audio"] });
  assert.equal(empty.locks.at(-1), true);
  await socket.close();
  assert.equal(empty.locks.at(-1), false);

  const filled = createApp({
    instructions: "Answer in one short English sentence.",
    outputModalities: ["audio"],
    extension: { sampling: { temperature: 0.2, max_new_tokens_per_unit: 128 } },
    turnDetection: { type: "semantic_vad", eagerness: "high" },
  });
  assert.deepEqual((await firstSessionUpdate(filled)).session, {
    output_modalities: ["audio"],
    instructions: "Answer in one short English sentence.",
    audio: { input: { turn_detection: { type: "semantic_vad", eagerness: "high" } } },
    sglang: { sampling: { temperature: 0.2, max_new_tokens_per_unit: 128 } },
  });
});

for (const scenario of ["completed tail", "active reply", "native duplex", "played reply"]) {
  test(`user speech interrupts only a completed turn-based playback tail: ${scenario}`, async () => {
    // The server completed its reply while the client's startup buffer still held its last 200 ms.
    const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
    const { socket } = await firstSessionUpdate(app);
    socket.receive({ type: "session.updated", session: { sglang: { granted: {
      input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 },
      interaction: scenario === "native duplex" ? "native" : "turn_based", supports_truncate: true,
    } } } });
    await app.settled();
    socket.receive({ type: "response.created", response: { id: "reply" } });
    const samples = new Int16Array(24000).fill(8192);
    socket.receive({ type: "response.output_audio.delta", response_id: "reply", item_id: "item", delta: Buffer.from(samples.buffer).toString("base64") });
    await app.settled();
    const playedSamples = scenario === "played reply" ? 24000 : 19200;
    assert.ok(app.renderAudio(playedSamples).every((sample) => sample > 0.2));
    if (scenario === "played reply") {
      assert.ok(app.renderAudio(128).every((sample) => sample === 0));
    } else {}
    if (scenario !== "active reply") {
      socket.receive({ type: "response.done", response: { id: "reply", status: "completed" } });
    } else {}
    socket.receive({ type: "input_audio_buffer.speech_started" });
    await app.settled();
    const tail = app.renderAudio(4800);
    if (scenario === "completed tail") {
      assert.ok(tail.subarray(240).every((sample) => sample === 0), "the completed reply must stop after its 10 ms fade");
      const truncates = socket.sent.filter((event) => event.type === "conversation.item.truncate");
      assert.equal(truncates.length, 1);
      assert.equal(truncates[0].item_id, "item");
      assert.equal(truncates[0].audio_end_ms, 800);
      assert.ok(socket.sent.every((event) => event.type !== "response.cancel"));
    } else if (scenario === "played reply") {
      assert.ok(tail.every((sample) => sample === 0));
      assert.ok(socket.sent.every((event) => event.type !== "conversation.item.truncate"));
    } else {
      assert.ok(tail.every((sample) => sample > 0.2), "an active reply remains under the server's interruption policy");
      assert.ok(socket.sent.every((event) => event.type !== "conversation.item.truncate"));
    }
    await socket.close();
  });
}

// A call whose Session has a drawn port that follows replies, after the first audio of resp_1 arrived; pushes() lists the replies whose audio reached the playback.
async function callWithReplyAudio() {
  registerPluginRenderer("test_frame", () => {});
  const port = { modality: "video", format: "test_frame", params: { fps: 25, reply_media_wait_ms: 600 } };
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, plugin_output_ports: [port] } } } });
  socket.receive({ type: "response.created", response: { id: "resp_1" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: Buffer.alloc(480).toString("base64") });
  await app.settled();
  return { app, socket, pushes: () => app.posted.filter((message) => message.type === "push").map((message) => message.responseId) };
}

test("a reply's audio waits for its first frame of a drawn port that follows replies", async () => {
  const { app, pushes } = await callWithReplyAudio();
  assert.deepEqual(pushes(), []);
  app.run('mediaGate.shown("resp_1")');
  assert.deepEqual(pushes(), ["resp_1"]);
  assert.deepEqual(JSON.parse(app.run("session.exportTrace()")).trace.at(-1), { direction: "local", time_s: 12.345, event: { type: "reply_media.release", responseId: "resp_1", cause: "frame" } });
});

test("a local interrupt, a hang-up and a closed socket each drop the held audio, so a frame that shows afterwards plays none", async () => {
  for (const exit of [(app) => app.run("interrupt()"), (app) => app.run("closeNow()"), (app, socket) => socket.close()]) {
    const { app, socket, pushes } = await callWithReplyAudio();
    await exit(app, socket);
    app.run('mediaGate.shown("resp_1")');
    assert.deepEqual(pushes(), []);
  }
});

test("a held reply plays when the page becomes hidden, and a reply that opens on the hidden page plays on arrival", async () => {
  const { app, socket, pushes } = await callWithReplyAudio();
  app.hide();
  assert.deepEqual(pushes(), ["resp_1"]);
  socket.receive({ type: "response.done", response: { id: "resp_1", status: "completed" } });
  socket.receive({ type: "response.created", response: { id: "resp_2" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "resp_2", item_id: "item_2", delta: Buffer.alloc(480).toString("base64") });
  await app.settled();
  assert.deepEqual(pushes(), ["resp_1", "resp_2"]);
});

test("with a jpeg_frame port, a reply's audio waits for the reply's first frame, and an interrupt drops the reply's frames", async () => {
  const video = { modality: "video", format: "jpeg_frame", params: { fps: 25, reply_media_wait_ms: 1000, width: 512, height: 512 } };
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, plugin_output_ports: [video] } } } });
  socket.receive({ type: "response.created", response: { id: "resp_1" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: Buffer.alloc(480).toString("base64") });
  const jpeg = Buffer.from("jpeg").toString("base64");
  socket.receive({ type: "sglang.output_chunk", response_id: null, modality: "video", format: "jpeg_frame", t_start_ms: 0, duration_ms: 40, payload_b64: jpeg });
  await app.settled();
  const pushes = () => app.posted.filter((message) => message.type === "push" && message.responseId === "resp_1");
  app.clock.ms += 100;
  app.run("videoView.due()");
  assert.equal(pushes().length, 0);
  socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "video", format: "jpeg_frame", t_start_ms: 300, duration_ms: 40, payload_b64: jpeg });
  socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "video", format: "jpeg_frame", t_start_ms: 340, duration_ms: 40, payload_b64: jpeg });
  await app.settled();
  app.run("videoView.due()");
  assert.equal(pushes().length, 1);
  socket.receive({ type: "response.done", response: { id: "resp_1", status: "cancelled" } });
  await app.settled();
  assert.equal(app.run('videoView.queue.filter((entry) => entry.responseId === "resp_1").length'), 0);
});

test("with a jpeg_frame port, frames that arrive after a reply's voice started show the frame the voice has reached", async () => {
  const video = { modality: "video", format: "jpeg_frame", params: { fps: 25, reply_media_wait_ms: 1000 } };
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, plugin_output_ports: [video] } } } });
  await app.settled();
  app.hide();
  socket.receive({ type: "response.created", response: { id: "resp_1" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: Buffer.alloc(480).toString("base64") });
  await app.settled();
  app.clock.ms += 100;
  for (const [name, tStartMs] of [["talk0", 300], ["talk1", 340], ["talk2", 380], ["talk3", 420]]) {
    socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "video", format: "jpeg_frame", t_start_ms: tStartMs, duration_ms: 40, payload_b64: Buffer.from(name).toString("base64") });
  }
  await app.settled();
  assert.equal(Buffer.from(app.run("videoView.due()")).toString(), "talk2");
});
