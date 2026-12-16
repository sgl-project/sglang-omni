import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { CameraControl } from "../../../realtime/frontend/orb/camera.js";
import { clock as formatClock } from "./tasks.js";
import { ReplyMediaGate } from "./reply_media_gate.js";
import { DuplexSession, drawsPluginFormat, registerPluginRenderer } from "./session.js";
import { MotionView, PLAYOUT_DELAY_MS, SMPLH_FLAME_MOTION, smplhFlameMotionRenderer } from "./smplh_flame_motion.js";
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "./video_frame.js";

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8").replace(/^import .+;$/gm, "");
// The settings panel and the camera are the realtime page's modules, served under this page's path by playground/cascade/app.py.
const settingsSource = readFileSync(new URL("../../../realtime/frontend/orb/settings.js", import.meta.url), "utf8");
const cameraSource = readFileSync(new URL("../../../realtime/frontend/orb/camera.js", import.meta.url), "utf8");
const pageSource = readFileSync(new URL("./index.html", import.meta.url), "utf8");

// The page with a settings panel that answers the given session options; locks records what the page asked the panel to lock and panelOptions what it constructed the panel with; pageConfig adds the window.DEMO_* settings a deployment's config.js sets.
function createApp(sessionOptions, capabilities = null, pageConfig = {}) {
  const sockets = [];
  const posted = [];
  const locks = [];
  const panelOptions = [];
  const copied = [];
  const elements = new Map();
  const clock = { ms: 12345 };
  const documentListeners = {};
  const context = vm.createContext({
    DuplexSession,
    clock: formatClock,
    Tasks: class { notice = ""; tick() {} startOver() {} moveOn() { this.moved = true; } },
    drawsPluginFormat,
    registerPluginRenderer,
    ReplyMediaGate,
    JPEG_FRAME,
    VideoFrameView,
    jpegFrameRenderer,
    MotionView,
    PLAYOUT_DELAY_MS,
    SMPLH_FLAME_MOTION,
    smplhFlameMotionRenderer,
    window: { DEMO_WS_URL: "ws://localhost/v1/realtime", addEventListener() {}, ...pageConfig },
    location: { search: "" },
    URLSearchParams,
    performance: { now: () => clock.ms },
    navigator: {
      mediaDevices: { getUserMedia: async () => { throw new Error("No microphone in playback test"); } },
      clipboard: { writeText: async (text) => { copied.push(text); } },
    },
    document: {
      documentElement: { dataset: {} },
      hidden: false,
      addEventListener(name, listener) { documentListeners[name] = listener; },
      getElementById: (id) => {
        if (!elements.has(id)) {
          const attributes = new Map();
          elements.set(id, { dataset: {}, attributes, listeners: {}, addEventListener(name, listener) { this.listeners[name] = listener; }, setAttribute: (name, value) => attributes.set(name, String(value)), toggleAttribute: (name, force) => (force ? attributes.set(name, "") : attributes.delete(name)) });
        }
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
    CameraControl,
    Camera: class {
      constructor() { this.active = false; }
      async start() { this.active = true; }
      stop() { this.active = false; }
      async grab() { return { base64: "/9j/", bytes: 3 }; }
    },
    Settings: class {
      constructor(ui, options) {
        panelOptions.push(options);
        this.capabilities = null;
      }
      async init() { this.capabilities = capabilities; }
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
      constructor() {
        this.port = { onmessage: null, postMessage: (message) => posted.push(message) };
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
    copied,
    clock,
    run: (source) => vm.runInContext(source, context),
    hide: () => {
      context.document.hidden = true;
      documentListeners.visibilitychange();
    },
    connect: () => vm.runInContext("connect()", context),
    settled: () => vm.runInContext("eventChain", context),
    element: (id) => elements.get(id),
  };
}

async function firstSessionUpdate(app) {
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  await app.settled();
  return { socket, session: socket.sent.find((event) => event.type === "session.update").session };
}

test("the page has every element app.js and the shared settings module use, and every session.js export the shared modules import", async () => {
  const usedIds = [...new Set([...settingsSource.matchAll(/\bui\.([A-Za-z]+)/g)].map((match) => match[1]))];
  const pageIds = new Set([...pageSource.matchAll(/\bid="([A-Za-z]+)"/g)].map((match) => match[1]));
  const lookedUpIds = new Set([...appSource.match(/const ids = \[([^\]]*)\]/)[1].matchAll(/"([A-Za-z]+)"/g)].map((match) => match[1]));
  assert.deepEqual(usedIds.filter((id) => !pageIds.has(id)), []);
  assert.deepEqual(usedIds.filter((id) => !lookedUpIds.has(id)), []);
  assert.deepEqual([...lookedUpIds].filter((id) => !pageIds.has(id)), []);
  const session = await import("./session.js");
  for (const source of [settingsSource, cameraSource]) {
    const importedNames = [...source.matchAll(/^import \{([^}]+)\} from "\.\/session\.js";/gm)].flatMap((match) => match[1].split(",").map((name) => name.trim()));
    assert.ok(importedNames.length > 0);
    assert.deepEqual(importedNames.filter((name) => typeof session[name] !== "function"), []);
  }
});

test("the camera button shows only while a call's grant has image input, and the button or the call's end turns the camera off", async () => {
  const imageFormat = { types: ["image/jpeg", "image/png"], max_bytes: 524288 };
  const grant = (inputModalities) => ({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, native_unit_ms: 200, input_modalities: inputModalities, ...(inputModalities.includes("image") ? { input_image_format: imageFormat } : {}) } } } });
  const settle = () => new Promise(setImmediate);
  const blind = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket: blindSocket } = await firstSessionUpdate(blind);
  blindSocket.receive(grant(["audio"]));
  await settle();
  assert.equal(blind.run("ui.cameraBtn.hidden"), true);

  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive(grant(["audio", "image"]));
  await settle();
  assert.equal(app.run("ui.cameraBtn.hidden"), false);
  const cameraState = () => [...app.run('[camera.active, ui.selfView.hidden, ui.cameraBtn.hidden, ui.cameraBtn.attributes.get("aria-pressed"), ui.cameraOn.attributes.has("hidden"), ui.cameraOff.attributes.has("hidden")]')];
  const framesAfterOneUnit = async () => {
    app.run("session.pushInput(new Int16Array(3200))");
    await settle();
    return socket.sent.filter((event) => event.type === "sglang.input_image.append").length;
  };
  await app.run("startCamera()");
  assert.deepEqual(cameraState(), [true, false, false, "true", false, true]);
  assert.equal(await framesAfterOneUnit(), 1);
  app.run("stopCamera()");
  assert.deepEqual(cameraState(), [false, true, false, "false", true, false]);
  assert.equal(await framesAfterOneUnit(), 1);
  await app.run("startCamera()");
  await app.run("closeNow()");
  assert.equal(app.run("camera.active"), false);
  await socket.close();
  assert.deepEqual(cameraState(), [false, true, true, "false", true, false]);
});

test("the card's copy button copies the blocks alone, not the card's label or the button's own text", async () => {
  const app = createApp({});
  app.run('ui.screenText.textContent = "lsof -i :8080"; ui.screenCopy.textContent = "Copy"; ui.screenCopy.listeners.click();');
  await Promise.resolve();
  assert.deepEqual(app.copied, ["lsof -i :8080"]);
  assert.equal(app.run("ui.screenCopy.textContent"), "Copied");
});

test("task output copies a single fenced block without its delimiters and preserves mixed results", () => {
  const app = createApp({});
  const code = "  print('你好')  \n\n  pass";
  const block = "```python\n" + code + "\n```";
  const copy = (result) => app.run(`showTaskScreen(${JSON.stringify(result)}); ui.screenCopy.listeners.click()`);
  copy(block);
  assert.equal(app.element("screenText").textContent, code);
  copy("```\r\n  echo hi\r\n```\r\n");
  const mixed = ["Before\n" + block, block + "\nAfter", block + "\n\n" + block, "```py\nx"];
  mixed.forEach(copy);
  assert.deepEqual(app.copied, [code, "  echo hi", ...mixed]);
});

test("the mute button shows the slashed microphone only while muted", () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const micIcons = () => [...app.run('[ui.micOn.attributes.has("hidden"), ui.micOff.attributes.has("hidden")]')];
  app.run("ui.muteBtn.listeners.click()");
  assert.deepEqual(micIcons(), [true, false]);
  app.run("ui.muteBtn.listeners.click()");
  assert.deepEqual(micIcons(), [false, true]);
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

test("the card keeps what came last, from a reply or a task, until a reply shows something new", () => {
  const app = createApp({});
  const card = () => [app.element("screenText").textContent, app.element("screen").hidden, app.element("screen").dataset.earlier];
  app.run('session = { screen: { text: "a reply", earlier: false } }; renderHeard(); showTaskScreen("a script"); renderHeard()');
  assert.deepEqual(card(), ["a script", false, "false"]);
  app.run('session.screen = { text: "a reply", earlier: true }; renderHeard()');
  assert.deepEqual(card(), ["a script", false, "false"], "an earlier reply's blocks do not take the place of a later result");
  app.run('markTaskEarlier()');
  assert.deepEqual(card(), ["a script", false, "true"]);
  app.run('showTaskScreen("new code")');
  assert.deepEqual(card(), ["new code", false, "false"]);
  app.run('session.screen = { text: "a newer reply", earlier: false }; renderHeard()');
  assert.deepEqual(card(), ["a newer reply", false, "false"]);
});

test("a new conversation starts without the last one's task result, and speaking moves the tasks on", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  app.run('showTaskScreen("from the conversation before")');
  const { socket } = await firstSessionUpdate(app);
  assert.equal(app.element("screen").hidden, true);
  assert.equal(app.run("tasks.moved"), undefined);
  socket.receive({ type: "input_audio_buffer.speech_started" });
  await app.settled();
  assert.equal(app.run("tasks.moved"), true);
});

test("a page whose server offers the ELLSA 2 motion port requests the body when it opens, and a page without the port requests none", async (t) => {
  t.mock.method(console, "info", () => {});
  const requested = [];
  t.mock.method(globalThis, "fetch", async (url) => {
    requested.push(url);
    return { ok: false, text: async () => "no SMPL-X model" };
  });
  const options = { instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null };
  createApp(options, { plugin_output_ports: [{ modality: "video", format: "jpeg_frame", params: {} }] });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(requested, []);
  createApp(options, { plugin_output_ports: [{ modality: "motion", format: "smplh_flame_motion", params: { fps: 30 } }] });
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(requested, ["/api/smplx_body"]);
});

test("with the ELLSA 2 motion port, the page queues a reply's motion frames and an interrupt drops the reply's motion", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  const motion = { modality: "motion", format: "smplh_flame_motion", params: { fps: 30 } };
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, plugin_output_ports: [motion] } } } });
  socket.receive({ type: "response.created", response: { id: "resp_1" } });
  const frames = Buffer.from(new Float32Array(24 * 264).buffer).toString("base64");
  socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "motion", format: "smplh_flame_motion", t_start_ms: 0, duration_ms: 800, payload_b64: frames });
  socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "motion", format: "smplh_flame_motion", t_start_ms: 800, duration_ms: 800, payload_b64: frames });
  await app.settled();
  assert.equal(app.run('motionView.queue.filter((entry) => entry.responseId === "resp_1").length'), 48);
  socket.receive({ type: "response.done", response: { id: "resp_1", status: "cancelled" } });
  await app.settled();
  assert.equal(app.run('motionView.queue.filter((entry) => entry.responseId === "resp_1").length'), 0);
});

test("with the ELLSA 2 motion port, a reply's audio waits for its first motion frame, and the motion after it is timed from the voice", async () => {
  const motion = { modality: "motion", format: "smplh_flame_motion", params: { fps: 30, follows_replies: true, reply_media_wait_ms: 1000 } };
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, plugin_output_ports: [motion] } } } });
  socket.receive({ type: "response.created", response: { id: "resp_1" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: Buffer.alloc(480).toString("base64") });
  await app.settled();
  const pushes = () => app.posted.filter((message) => message.type === "push" && message.responseId === "resp_1");
  assert.equal(pushes().length, 0);
  const frames = Buffer.from(new Float32Array(24 * 264).buffer).toString("base64");
  socket.receive({ type: "sglang.output_chunk", response_id: "resp_1", modality: "motion", format: "smplh_flame_motion", t_start_ms: 800, duration_ms: 800, payload_b64: frames });
  await app.settled();
  app.run("motionView.due()");
  assert.equal(pushes().length, 0);
  app.clock.ms += app.run("PLAYOUT_DELAY_MS");
  app.run("motionView.due()");
  assert.equal(pushes().length, 1);
  assert.equal(app.run('motionView.voiceStartedAtMs.get("resp_1")'), app.clock.ms);
});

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

test("the status counts a call up when the deployment sets no cap, and down to an ended call when it sets one", async () => {
  for (const { pageConfig, callMilliseconds, statusText, isCallOpen } of [
    { pageConfig: {}, callMilliseconds: 660_000, statusText: "11:00", isCallOpen: true },
    { pageConfig: { DEMO_SESSION_CAP_S: 240 }, callMilliseconds: 240_000, statusText: "0:00", isCallOpen: false },
  ]) {
    const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null }, null, pageConfig);
    const { socket } = await firstSessionUpdate(app);
    socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 } } } } });
    await app.settled();
    app.run("tick()");
    app.clock.ms += callMilliseconds;
    app.run("tick()");
    assert.equal(app.run("ui.statusText.textContent"), statusText);
    assert.equal(app.run("ui.warning.textContent") === "Session time limit reached. Start a new conversation to continue.", !isCallOpen);
    await app.settled();
    assert.equal(socket.sent.some((event) => event.type === "session.close"), !isCallOpen);
  }
});

test("a fatal warning survives socket closure until the next connection, and ordinary warnings expire", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 } } } } });
  await app.settled();
  await new Promise((resolve) => setImmediate(resolve));
  app.run("timers = new Map(); setTimeout = (callback, delay) => { timers.set(callback, delay); return callback; }; clearTimeout = (id) => timers.delete(id)");
  socket.receive({ type: "error", error: { code: "temporary", message: "retry" }, sglang: { fatal: false } });
  await app.settled();
  assert.equal(app.run("ui.warning.hidden"), false);
  assert.equal(app.run("Array.from(timers.values()).includes(7000)"), true);
  app.run("for (const callback of timers.keys()) callback(); timers.clear()");
  assert.equal(app.run("ui.warning.hidden"), true);
  socket.receive({ type: "error", error: { code: "internal", message: "session ended" }, sglang: { fatal: true } });
  await app.settled();
  await socket.close();
  app.run("for (const callback of timers.keys()) callback(); timers.clear()");
  assert.equal(app.run("ui.warning.hidden"), false);
  assert.match(app.run("ui.warning.textContent"), /session ended/);
  app.run('warn("Could not stop it. Try again.")');
  assert.match(app.run("ui.warning.textContent"), /Could not stop/);
  app.run("for (const callback of timers.keys()) callback(); timers.clear()");
  assert.equal(app.run("ui.warning.hidden"), false);
  assert.match(app.run("ui.warning.textContent"), /session ended/);
  await app.connect();
  assert.equal(app.run("ui.warning.hidden"), true);
});

test("a temporary task warning cannot clear the server's close reason", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  app.run("timers = new Map(); setTimeout = (callback, delay) => { timers.set(callback, delay); return callback; }; clearTimeout = (id) => timers.delete(id)");
  socket.readyState = 3;
  await socket.listeners.close({ code: 4429 });
  const expected = app.run("ui.warning.textContent");
  assert.ok(expected);
  app.run('warn("Task status lost."); for (const [callback, delay] of timers) if (delay === 7000) callback()');
  assert.equal(app.run("ui.warning.textContent"), expected);
});

test("a repeated screen block from a new reply supersedes a task result", () => {
  const app = createApp({});
  app.run('session = { lastReplyId: "r1", reply: () => null, screen: { text: "A", earlier: false } }; renderHeard()');
  app.run('showTaskScreen("B"); renderHeard(); ui.screenCopy.listeners.click()');
  app.run('session.lastReplyId = "r2"; renderHeard(); ui.screenCopy.listeners.click()');
  assert.deepEqual(app.copied, ["B", "A"]);
});

test("a pair of results can be selected and copied independently, then cleared", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  app.run(`
    document.createElement = () => ({});
    ui.screenSource.replaceChildren = (...options) => { ui.screenSource.options = options; ui.screenSource.value = options[0]?.value || ""; };
    showTaskScreen("甲正文", { id: "a", title: "甲任务" });
    showTaskScreen("乙正文", { id: "b", title: "乙任务" });
    ui.screenCopy.listeners.click();
  `);
  const source = app.element("screenSource");
  assert.equal(source.hidden, false);
  assert.equal(source.value, "b");
  assert.deepEqual(Array.from(source.options, (o) => o.textContent), ["1 · 甲任务", "2 · 乙任务"]);
  app.run('showTaskScreen("乙正文", { id: "b", title: "乙任务" })');
  assert.equal(source.value, "b");
  source.value = "a";
  source.listeners.change();
  app.run("ui.screenCopy.listeners.click()");
  assert.deepEqual(app.copied, ["乙正文", "甲正文"]);
  app.run("markTaskEarlier()");
  assert.equal(app.element("screen").dataset.earlier, "true");
  app.run('showTaskScreen("甲正文修订", { id: "a", title: "甲任务" }); ui.screenCopy.listeners.click()');
  assert.equal(source.options.length, 2);
  assert.equal(app.copied.at(-1), "甲正文修订");
  await firstSessionUpdate(app);
  assert.equal(source.options.length, 0);
  assert.equal(source.hidden, true);
  source.value = "a";
  source.listeners.change();
  assert.equal(app.element("screenText").textContent, "");
});

test("a new reply never inherits a task title or its copy feedback", async () => {
  const app = createApp({});
  app.run(`
    document.createElement = () => ({});
    ui.screenSource.replaceChildren = () => {};
    showTaskScreen("A", { id: "a", title: "甲任务" });
    ui.screenCopy.listeners.click();
    session = { lastReplyId: "r2", reply: () => null, screen: { text: "B", earlier: false } };
    renderHeard();
  `);
  await Promise.resolve();
  assert.equal(app.element("screenSource").hidden, true);
  assert.equal(app.element("screenCopy").textContent, "Copy");
  assert.equal(app.element("screenText").textContent, "B");
});
