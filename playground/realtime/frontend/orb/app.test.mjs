import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { DuplexSession, registerPluginRenderer } from "./session.js";
// The jpeg_frame renderer is the cascade page's module, served under this page's path by playground/realtime/app.py.
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "../../../cascade/frontend/orb/video_frame.js";

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8").replace(/^import .+;$/gm, "");
const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

// elements receives the page's elements by id, so a test can read a control's state or label; microphone grants a fake microphone whose capture node a test feeds frames; the clock is performance.now, advanced by advance(ms); pageConfig adds the window.DEMO_* settings a deployment's config.js sets.
function createApp({ actualSampleRate, outputLatency, loadModule = async () => {}, sessionOptions = {}, elements = new Map(), microphone = false, pageConfig = {} } = {}) {
  const nodes = [];
  const sockets = [];
  const clock = { now: 12345 };
  let microphoneRequests = 0;
  const context = vm.createContext({
    DuplexSession,
    registerPluginRenderer,
    JPEG_FRAME,
    VideoFrameView,
    jpegFrameRenderer,
    SMPLX_MOTION: "smplx_motion",
    SkeletonView: class { push() {} draw() {} reset() {} voiceAt(mediaMs, playing) { this.voice = [mediaMs, playing]; } },
    window: { DEMO_WS_URL: "ws://localhost/v1/realtime", addEventListener() {}, ...pageConfig },
    location: { search: "" },
    URLSearchParams,
    performance: { now: () => clock.now },
    navigator: { mediaDevices: { getUserMedia: async () => {
      microphoneRequests += 1;
      if (!microphone) throw new Error("No microphone in playback test");
      return { getTracks: () => [] };
    } } },
    document: {
      documentElement: { dataset: {} },
      addEventListener() {},
      createElement: () => ({}),
      getElementById: (id) => {
        if (!elements.has(id)) elements.set(id, { dataset: {}, attributes: {}, listeners: {}, addEventListener(name, listener) { this.listeners[name] = listener; }, setAttribute(name, value) { this.attributes[name] = value; }, replaceChildren() {} });
        return elements.get(id);
      },
    },
    matchMedia: () => ({ matches: false }),
    localStorage: { getItem() { return null; } },
    setTimeout() {},
    clearTimeout() {},
    setInterval() {},
    requestAnimationFrame() {},
    Camera: class { stop() {} },
    Orb: class {},
    Settings: class {
      async init() {}
      lock() {}
      sessionOptions() { return sessionOptions; }
      micConstraint() { return {}; }
      async refreshDevices() {}
    },
    AudioContext: class {
      constructor({ sampleRate }) {
        this.sampleRate = actualSampleRate || sampleRate;
        this.outputLatency = outputLatency;
        this.audioWorklet = { addModule: () => loadModule(sampleRate) };
        this.destination = {};
      }
      async resume() {}
      async close() {}
      createAnalyser() { return {}; }
      createMediaStreamSource() { return { connect: (node) => node }; }
      createGain() { return { gain: {} }; }
    },
    AudioWorkletNode: class {
      constructor(audioContext, name) {
        this.context = audioContext;
        this.name = name;
        this.messages = [];
        const node = this;
        const processors = new Map();
        vm.runInNewContext(workletSource, {
          sampleRate: audioContext.sampleRate,
          AudioWorkletProcessor: class {
            constructor() { this.port = { postMessage: (status) => node.port.onmessage?.({ data: status }) }; }
          },
          registerProcessor: (name, processor) => processors.set(name, processor),
        });
        this.processor = new (processors.get("playback-processor"))({});
        this.port = { onmessage: null, postMessage: (message) => {
          this.messages.push(message);
          this.processor.port.onmessage({ data: message });
        } };
        nodes.push(this);
      }
      connect() { return this; }
      render(sampleCount) {
        const output = new Float32Array(sampleCount);
        for (let offset = 0; offset < sampleCount; offset += 128) {
          this.processor.process([], [[output.subarray(offset, offset + 128)]]);
        }
        return output;
      }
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
    run: (code) => vm.runInContext(code, context),
    advance: (milliseconds) => { clock.now += milliseconds; },
    nodes,
    sockets,
    get microphoneRequests() { return microphoneRequests; },
    get session() { return vm.runInContext("session", context); },
    connect: () => vm.runInContext("connect()", context),
    settled: () => vm.runInContext("eventChain", context),
    interrupt: () => vm.runInContext("interrupt()", context),
  };
}

function grant(socket, unitMilliseconds, outputSampleRate = 24000, interaction = "native") {
  socket.receive({ type: "session.updated", session: { sglang: { granted: {
    native_unit_ms: unitMilliseconds,
    interaction,
    input_audio_format: { rate: 16000 },
    output_audio_format: { rate: outputSampleRate },
  } } } });
}

function status(generation) {
  return { type: "status", generation, droppedMs: 10, rate: 1, queueMs: 500, targetMs: 300, playedMs: 1000, buffering: false, underruns: 2, outputRms: 0.2, responseOpen: true, responseId: "unattributed" };
}

test("a registered renderer draws sglang.output_chunk of its format and other formats are dropped", () => {
  const session = new DuplexSession({ transport: () => {}, now: () => 0 });
  const drawn = [];
  registerPluginRenderer("image_asset", (event, owner) => drawn.push([event.payload.url, owner === session]));
  session.handle({ type: "sglang.output_chunk", response_id: null, modality: "image", format: "image_asset", t_start_ms: 0, duration_ms: 0, payload: { url: "a.png" } });
  session.handle({ type: "sglang.output_chunk", response_id: "resp_0", modality: "motion", format: "smplx_motion", t_start_ms: 0, duration_ms: 80, payload_b64: "cG9zZQ==" });
  assert.deepEqual(drawn, [["a.png", true]]);
});

test("reused nodes restore each granted profile and attribute status only to its session", async () => {
  const app = createApp({ actualSampleRate: 48000 });
  let previousSession;
  let previousGeneration;
  let previousHandler;
  for (const unitMilliseconds of [200, 1000, 200]) {
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    grant(socket, unitMilliseconds);
    await app.settled();
    assert.equal(app.nodes.length, 1);
    const node = app.nodes[0];
    const configuration = node.messages.findLast((message) => message.type === "config");
    const streaming = unitMilliseconds === 200;
    assert.equal(configuration.initialSamples, streaming ? 19200 : 14400);
    assert.equal(configuration.maxJitterSamples, streaming ? 43200 : 14400);
    assert.equal(configuration.maxSamples, streaming ? 168000 : 120000);
    assert.equal(configuration.keepSamples, streaming ? 105600 : 72000);
    assert.deepEqual({ ...configuration.catchUp }, streaming
      ? { slow: 0.5, fast: 1.0, skip: 2.0, slowRate: 1.06, fastRate: 1.12 }
      : { slow: 0.2, fast: 0.7, skip: 1.5, slowRate: 1.12, fastRate: 1.25 });
    assert.equal(configuration.nativeUnitSamples, streaming ? 9600 : 48000);
    const generation = node.messages.findLast((message) => message.type === "reset").generation;
    if (previousSession) {
      const previousRows = previousSession.trace.length;
      node.port.onmessage({ data: status(previousGeneration) });
      previousHandler({ data: status(previousGeneration) });
      assert.equal(previousSession.trace.length, previousRows);
      assert.equal(app.session.trace.filter((row) => row.direction === "local").length, 0);
    }
    node.port.onmessage({ data: status(generation) });
    const row = JSON.parse(app.session.exportTrace()).trace.at(-1);
    assert.equal(row.direction, "local");
    assert.equal(row.time_s, 12.345);
    assert.equal(row.event.type, "playback.status");
    assert.equal(row.event.generation, generation);
    assert.equal(row.event.underruns, 2);
    assert.equal(row.event.responseOpen, true);
    assert.equal("responseId" in row.event, false);
    socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(48000, 32).toString("base64") });
    await app.settled();
    assert.equal(node.messages.at(-1).samples.length, 48000);
    const resets = node.messages.filter((message) => message.type === "reset").length;
    grant(socket, unitMilliseconds);
    await app.settled();
    assert.equal(node.messages.filter((message) => message.type === "reset").length, resets);
    previousSession = app.session;
    previousGeneration = generation;
    previousHandler = node.port.onmessage;
    await socket.close();
  }
});

test("backend switches preserve turn-based buffered replies and restore native catch-up", async () => {
  const app = createApp();
  for (const [interaction, unitMilliseconds] of [["turn_based", 200], ["native", 1000], ["turn_based", 1000], ["native", 200], ["turn_based", 200]]) {
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    grant(socket, unitMilliseconds, 24000, interaction);
    await app.settled();
    assert.equal(app.nodes.length, 1);
    const node = app.nodes[0];
    node.render(240);
    socket.receive({ type: "response.created", response: { id: "first" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: Buffer.alloc(48000, 32).toString("base64") });
    socket.receive({ type: "response.done", response: { id: "first", status: "completed" } });
    socket.receive({ type: "response.created", response: { id: "next" } });
    socket.receive({ type: "sglang.unit.done", unit_id: "listen", decision: "listen" });
    await app.settled();
    const output = node.render(24000);
    if (interaction === "turn_based") {
      assert.ok(output.every((sample) => sample === 0));
    } else {
      assert.ok(output.filter((sample) => sample === 0).length >= 12000);
    }

    socket.receive({ type: "response.output_audio.delta", response_id: "next", delta: Buffer.alloc(144000, 32).toString("base64") });
    await app.settled();
    node.render(2400);
    const status = app.session.trace.findLast((row) => row.event.type === "playback.status").event;
    if (interaction === "turn_based") {
      assert.equal(status.rate, 1);
      assert.equal(status.droppedMs, 0);
    } else {
      assert.ok(status.rate > 1);
      assert.ok(status.droppedMs > 0);
    }
    socket.receive({ type: "response.done", response: { id: "next", status: "cancelled" } });
    await app.settled();
    assert.ok(node.render(480).subarray(240).every((sample) => sample === 0));
    socket.receive({ type: "response.created", response: { id: "stop" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "stop", delta: Buffer.alloc(48000, 32).toString("base64") });
    await app.settled();
    node.render(128);
    app.interrupt();
    assert.ok(node.render(480).subarray(240).every((sample) => sample === 0));
    socket.receive({ type: "response.output_audio.delta", response_id: "stop", delta: Buffer.alloc(48000, 32).toString("base64") });
    await app.settled();
    assert.ok(node.render(24000).every((sample) => sample === 0));
    // Note (ruoyu): After a stop only the user's next utterance lifts the mute, so the reply that plays follows one.
    app.advance(100);
    if (interaction === "turn_based") {
      socket.receive({ type: "input_audio_buffer.speech_started", item_id: "item_user", audio_start_ms: 0 });
    } else {
      app.run("lastInputSpeechAt = performance.now()");
    }
    socket.receive({ type: "response.created", response: { id: "resume" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "resume", delta: Buffer.alloc(24000, 32).toString("base64") });
    socket.receive({ type: "response.done", response: { id: "resume", status: "completed" } });
    await app.settled();
    assert.equal(node.render(12240).filter((sample) => sample === 0x2020 / 32768).length, 12000);
    await socket.close();
  }
});

test("a turn-based reply plays untrimmed at 1.0x and its unplayed tail is dropped when the next reply opens", async () => {
  const app = createApp();
  await app.connect();
  const socket = app.sockets[0];
  socket.open();
  grant(socket, 200, 24000, "turn_based");
  await app.settled();
  const node = app.nodes[0];
  const fadeSamples = 240;
  const oldSample = 0x2020 / 32768;
  const newSample = 0x1010 / 32768;
  node.render(fadeSamples);
  socket.receive({ type: "response.created", response: { id: "old" } });
  // note (luojiaxuan): four seconds, past the 3.5 s queue cap at which catch-up playback starts trimming.
  socket.receive({ type: "response.output_audio.delta", response_id: "old", delta: Buffer.alloc(192000, 32).toString("base64") });
  socket.receive({ type: "response.done", response: { id: "old", status: "completed" } });
  await app.settled();
  assert.ok(node.render(24000).every((sample) => sample === oldSample));

  socket.receive({ type: "response.created", response: { id: "new" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "new", delta: Buffer.alloc(48000, 16).toString("base64") });
  socket.receive({ type: "response.done", response: { id: "new", status: "completed" } });
  await app.settled();
  const answer = node.render(48000);
  assert.ok(answer.subarray(fadeSamples, fadeSamples + 24000).every((sample) => sample === newSample));
  assert.ok(answer.subarray(fadeSamples + 24000).every((sample) => sample === 0));
  const statuses = app.session.trace.filter((row) => row.event.type === "playback.status").map((row) => row.event);
  assert.ok(statuses.length > 0 && statuses.every((status) => status.rate === 1 && status.droppedMs === 0));
});

test("audio waits for a replacement node to be configured and old node status is ignored", async () => {
  const moduleReady = Promise.withResolvers();
  const moduleLoading = Promise.withResolvers();
  const app = createApp({ loadModule: (sampleRate) => {
    if (sampleRate !== 48000) return Promise.resolve();
    moduleLoading.resolve();
    return moduleReady.promise;
  } });
  await app.connect();
  const socket = app.sockets[0];
  socket.open();
  grant(socket, 1000);
  await app.settled();
  const oldNode = app.nodes[0];
  const oldHandler = oldNode.port.onmessage;
  const oldGeneration = oldNode.messages.findLast((message) => message.type === "reset").generation;
  grant(socket, 1000, 48000);
  socket.receive({ type: "response.created", response: { id: "reply" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(96000, 32).toString("base64") });
  await moduleLoading.promise;
  assert.equal(oldNode.port.onmessage, null);
  assert.ok(oldNode.messages.every((message) => message.type !== "push"));
  moduleReady.resolve();
  await app.settled();
  const node = app.nodes.at(-1);
  assert.notEqual(node, oldNode);
  const messages = node.messages.map((message) => message.type);
  assert.ok(messages.indexOf("config") < messages.indexOf("push"));
  assert.ok(messages.indexOf("reset") < messages.indexOf("push"));
  assert.equal(node.messages.at(-1).samples.length, 48000);
  const rows = app.session.trace.length;
  oldHandler({ data: status(oldGeneration) });
  assert.equal(app.session.trace.length, rows);
});

test("a grant finishing during reconnect cannot configure or start the next session", async () => {
  const moduleReady = Promise.withResolvers();
  const moduleLoading = Promise.withResolvers();
  const app = createApp({ loadModule: (sampleRate) => {
    if (sampleRate !== 48000) return Promise.resolve();
    moduleLoading.resolve();
    return moduleReady.promise;
  } });
  await app.connect();
  const oldSocket = app.sockets[0];
  oldSocket.open();
  grant(oldSocket, 200, 48000);
  oldSocket.receive({ type: "response.output_audio.delta", response_id: "old", delta: "" });
  await moduleLoading.promise;
  await oldSocket.close();
  const reconnect = app.connect();
  moduleReady.resolve();
  await reconnect;
  assert.equal(app.microphoneRequests, 0);
  assert.ok(app.nodes.every((node) => node.messages.every((message) => !["config", "push"].includes(message.type))));
  const socket = app.sockets.at(-1);
  socket.open();
  grant(socket, 1000);
  await app.settled();
  assert.equal(app.microphoneRequests, 1);
  const node = app.nodes.at(-1);
  assert.equal(node.context.sampleRate, 24000);
  assert.equal(node.messages.find((message) => message.type === "config").nativeUnitSamples, 24000);
});

test("the first session.update carries what the settings panel chose, turn detection included", async () => {
  const app = createApp({ sessionOptions: {
    instructions: "Answer briefly.",
    outputModalities: ["audio"],
    extension: { voice: "NATM1", sampling: { temperature: 0.5 } },
    turnDetection: { type: "server_vad", silence_duration_ms: 800 },
  } });
  await app.connect();
  const socket = app.sockets[0];
  socket.open();
  await app.settled();
  assert.deepEqual(socket.sent.find((event) => event.type === "session.update").session, {
    output_modalities: ["audio"],
    instructions: "Answer briefly.",
    audio: { input: { turn_detection: { type: "server_vad", silence_duration_ms: 800 } } },
    sglang: { voice: "NATM1", sampling: { temperature: 0.5 } },
  });
});

// The stop button follows the grant: it stops the reply on the server where supports_cancel is true and only mutes playback
// elsewhere. Either way the mute outlives the response id, since a stopped model may continue its answer under a new one, and
// lifts only when the user speaks again: the server's speech_started on a turn-based deployment, the microphone on a native one.
test("the stop button cancels only where granted, mutes every response id until the user speaks again, and reports Stopped only after the cancelled response.done", async () => {
  const speech = Buffer.alloc(48000, 32).toString("base64");
  const quiet = Buffer.alloc(48000, 0).toString("base64");
  for (const [interaction, supportsCancel] of [["turn_based", true], ["native", false]]) {
    const elements = new Map();
    const app = createApp({ elements, microphone: true });
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    socket.receive({ type: "session.updated", session: { sglang: { granted: { interaction, native_unit_ms: 1000, input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, supports_cancel: supportsCancel } } } });
    await app.settled();
    // The microphone starts after the grant, outside the event chain.
    await new Promise((resolve) => setTimeout(resolve, 0));
    const capture = app.nodes.find((node) => node.name === "capture-processor");
    const playback = app.nodes[0];
    const button = elements.get("interruptBtn");
    const cancels = () => socket.sent.filter((event) => event.type === "response.cancel").length;
    const pushes = () => playback.messages.filter((message) => message.type === "push").length;
    const line = () => app.run("mood(0, 0, performance.now()).line");
    const microphone = (rms) => capture.port.onmessage({ data: { type: "frame", frame: new Int16Array(1280).buffer, rms } });
    assert.equal(button.title, supportsCancel ? "Stop the current answer" : "Mute the current answer here (the model keeps talking)");
    assert.equal(button.attributes["aria-label"], button.title);

    socket.receive({ type: "response.created", response: { id: "first" } });
    await app.settled();
    app.run("tick()");
    // A reply the server can stop is offered before it is audible; a local mute has nothing to mute yet.
    assert.equal(button.disabled, !supportsCancel);
    socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: speech });
    await app.settled();
    assert.equal(pushes(), 1);
    app.advance(100);
    button.listeners.click();
    button.listeners.click();
    assert.equal(cancels(), supportsCancel ? 1 : 0);
    assert.equal(line(), supportsCancel ? "Stopping…" : "Muted until you speak");
    socket.receive({ type: "response.done", response: { id: "first", status: supportsCancel ? "cancelled" : "completed" } });
    await app.settled();
    assert.equal(line(), supportsCancel ? "Stopped" : "Muted until you speak");

    // The model goes on under a new response id while the microphone carries only silence: nothing is played.
    app.advance(1200);
    microphone(0);
    socket.receive({ type: "response.created", response: { id: "continued" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: speech });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: quiet });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: speech });
    await app.settled();
    assert.equal(pushes(), 1);
    app.advance(2000);
    assert.equal(line(), "Muted until you speak");
    socket.receive({ type: "response.done", response: { id: "continued", status: "completed" } });
    await app.settled();

    // A genuinely new utterance lifts the mute and its reply plays.
    app.advance(5000);
    if (supportsCancel) {
      socket.receive({ type: "input_audio_buffer.speech_started", item_id: "item_user_1", audio_start_ms: 9000 });
      socket.receive({ type: "input_audio_buffer.speech_stopped", item_id: "item_user_1", audio_end_ms: 10000 });
    } else {
      microphone(0.3);
    }
    socket.receive({ type: "response.created", response: { id: "answer" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "answer", delta: speech });
    await app.settled();
    assert.equal(pushes(), 2);
    // The reply is heard again: the orb follows the open reply on a turn-based server and the microphone on a native one.
    assert.equal(app.run("mood(0, 0, performance.now()).mood"), supportsCancel ? "speaking" : "listening");
    if (supportsCancel) {
      // A reply that ends on its own while its stop is pending was not stopped by the server.
      app.advance(100);
      button.listeners.click();
      assert.equal(cancels(), 2);
      assert.equal(line(), "Stopping…");
      socket.receive({ type: "response.done", response: { id: "answer", status: "completed" } });
      await app.settled();
      assert.equal(line(), "Muted until you speak");
    }
    await socket.close();
  }
});

test("the muted line clears as soon as the user speaks after a stop, before the next reply's audio", async () => {
  const speech = Buffer.alloc(48000, 32).toString("base64");
  for (const [interaction, supportsCancel] of [["turn_based", true], ["native", true], ["native", false]]) {
    const elements = new Map();
    const app = createApp({ elements, microphone: true });
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    socket.receive({ type: "session.updated", session: { sglang: { granted: { interaction, native_unit_ms: 1000, input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 }, supports_cancel: supportsCancel } } } });
    await app.settled();
    await new Promise((resolve) => setTimeout(resolve, 0));
    const capture = app.nodes.find((node) => node.name === "capture-processor");
    const line = () => app.run("mood(0, 0, performance.now()).line");
    socket.receive({ type: "response.created", response: { id: "first" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: speech });
    await app.settled();
    app.advance(100);
    elements.get("interruptBtn").listeners.click();
    if (supportsCancel) {
      socket.receive({ type: "response.done", response: { id: "first", status: "cancelled" } });
      await app.settled();
    }
    app.advance(5000);
    assert.equal(line(), "Muted until you speak");
    if (interaction === "turn_based") {
      socket.receive({ type: "input_audio_buffer.speech_started", item_id: "item_user_1", audio_start_ms: 9000 });
    } else {
      capture.port.onmessage({ data: { type: "frame", frame: new Int16Array(1280).buffer, rms: 0.3 } });
    }
    await app.settled();
    assert.notEqual(line(), "Muted until you speak");
    await socket.close();
  }
});

test("a stop's mute does not carry into the next session", async () => {
  const speech = Buffer.alloc(48000, 32).toString("base64");
  const elements = new Map();
  const app = createApp({ elements });
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  socket.receive({ type: "session.updated", session: { sglang: { granted: { interaction: "native", native_unit_ms: 1000, input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 } } } } });
  socket.receive({ type: "response.created", response: { id: "first" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: speech });
  await app.settled();
  app.advance(100);
  elements.get("interruptBtn").listeners.click();
  await socket.close();

  await app.connect();
  const next = app.sockets.at(-1);
  next.open();
  next.receive({ type: "session.updated", session: { sglang: { granted: { interaction: "native", native_unit_ms: 1000, input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 } } } } });
  next.receive({ type: "response.created", response: { id: "opening" } });
  next.receive({ type: "response.output_audio.delta", response_id: "opening", delta: speech });
  await app.settled();
  const playback = app.nodes[0];
  assert.equal(playback.messages.filter((message) => message.type === "push").length, 2);
  assert.notEqual(app.run("mood(0, 0, performance.now()).line"), "Muted until you speak");
});

const JPEG_FRAME_PORT = { modality: "video", format: "jpeg_frame", params: { fps: 24, width: 576, height: 768 } };

test("a video deployment gets every frame of a unit before the audio that completes it", async () => {
  const sent = [];
  const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0 });
  const unitSamples = { numerator: 34000, denominator: 3 };
  await session.handle({ type: "session.created", session: { id: "duo" } });
  await session.handle({ type: "session.updated", session: { sglang: { granted: {
    interaction: "native",
    input_audio_format: { type: "audio/pcm", rate: 16000 },
    input_modalities: ["audio", "image"],
    output_modalities: ["audio"],
    plugin_output_ports: [JPEG_FRAME_PORT],
    native_unit_ms: 708,
    native_unit_samples: unitSamples,
    input_image_format: { types: ["image/jpeg"], max_bytes: 524288, max_frames_per_unit: 17, max_slice_nums: 1 },
  } } } });
  session.setFrameSource(async () => ({ base64: "AA==", bytes: 1 }));
  for (let packet = 0; packet < 30; packet += 1) {
    session.pushInput(new Int16Array(1280));
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const unitStart = (unit) => Math.floor((unit * unitSamples.numerator) / unitSamples.denominator);
  const unitOf = (sample) => {
    let unit = 0;
    while (unitStart(unit + 1) <= sample) unit += 1;
    return unit;
  };
  let frames = 0;
  let audioSamples = 0;
  for (const event of sent) {
    if (event.type === "sglang.input_image.append") {
      assert.equal(unitOf(Math.floor(event.sglang.t_ms * 16)), Math.floor(frames / 17));
      frames += 1;
    } else if (event.type === "input_audio_buffer.append") {
      audioSamples += 1280;
      assert.ok(frames >= 17 * unitOf(audioSamples), `audio up to sample ${audioSamples} sent after ${frames} frames`);
    }
  }
  assert.ok(frames >= 3 * 17 && audioSamples >= 3 * 11333);
});

test("jpeg_frame chunks are drawn on their own clock and a new session starts without the old frames", async () => {
  const app = createApp();
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  socket.receive({ type: "session.updated", session: { sglang: { granted: { interaction: "native", native_unit_ms: 708, input_audio_format: { rate: 16000 }, output_audio_format: { rate: 32000, channels: 2 }, plugin_output_ports: [JPEG_FRAME_PORT] } } } });
  const frame = (name, tStartMs) => ({ type: "sglang.output_chunk", response_id: "duo-o1", modality: "video", format: "jpeg_frame", t_start_ms: tStartMs, duration_ms: 1000 / 24, payload_b64: Buffer.from(name).toString("base64") });
  socket.receive(frame("first", 0));
  socket.receive(frame("second", 1000 / 24));
  await app.settled();
  assert.equal(Buffer.from(app.run("videoView.due()")).toString(), "first");
  assert.equal(app.run("videoView.due()"), null);
  app.advance(1000 / 24);
  assert.equal(Buffer.from(app.run("videoView.due()")).toString(), "second");
  socket.receive(frame("late", 2000 / 24));
  await socket.close();
  app.advance(1000);
  assert.equal(app.run("videoView.due()"), null);
});

test("the skeleton follows the voice the playback has reached, and holds while it stalls", async () => {
  const app = createApp();
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  grant(socket, 80);
  await app.settled();
  const node = app.nodes[0];
  socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(48000).toString("base64") });
  await app.settled();
  node.render(12000);
  const [mediaMs, playing] = app.run("skeleton.voice");
  const { playedMs } = app.session.trace.findLast((row) => row.event.type === "playback.status").event;
  assert.ok(playing);
  assert.ok(Math.abs(mediaMs - playedMs) < 20);
  node.render(24000);
  assert.deepEqual([...app.run("skeleton.voice")], [1000, false]);
});

test("the video follows the heard voice, net of the device's output latency, and the skeleton the played voice", async () => {
  const app = createApp({ outputLatency: 0.05 });
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  grant(socket, 80);
  await app.settled();
  const node = app.nodes[0];
  socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(48000).toString("base64") });
  await app.settled();
  node.render(12000);
  const [voiceMs, playing] = app.run("skeleton.voice");
  assert.ok(playing);
  assert.equal(app.run("videoView.voiceMs"), voiceMs - 50);
  node.render(24000);
  assert.deepEqual([...app.run("skeleton.voice")], [1000, false]);
  assert.equal(app.run("videoView.voiceMs"), 950);
});

test("a native session's caption shows the end of its reply, and a turn-based one keeps its opening lines", async () => {
  for (const [interaction, follow, scrollTop] of [["native", "true", 332], ["turn_based", "false", 0]]) {
    const elements = new Map();
    const app = createApp({ elements });
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    grant(socket, 80, 24000, interaction);
    await app.settled();
    const caption = elements.get("caption");
    caption.scrollHeight = 332;
    socket.receive({ type: "response.output_audio_transcript.delta", delta: "There are five cars in the picture." });
    await app.settled();
    assert.equal(caption.textContent, "There are five cars in the picture.");
    assert.equal(caption.dataset.follow, follow);
    assert.equal(caption.scrollTop, scrollTop);
  }
});

test("the status counts a call up when the deployment sets no cap, and down to an ended call when it sets one", async () => {
  for (const { pageConfig, callMilliseconds, statusText, isCallOpen } of [
    { pageConfig: {}, callMilliseconds: 660_000, statusText: "11:00", isCallOpen: true },
    { pageConfig: { DEMO_SESSION_CAP_S: 240 }, callMilliseconds: 240_000, statusText: "0:00", isCallOpen: false },
  ]) {
    const app = createApp({ pageConfig });
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open();
    grant(socket, 100);
    await app.settled();
    app.run("tick()");
    app.advance(callMilliseconds);
    app.run("tick()");
    assert.equal(app.run("ui.statusText.textContent"), statusText);
    assert.equal(app.run("ui.warning.textContent") === "Session time limit reached. Start a new conversation to continue.", !isCallOpen);
    await app.settled();
    assert.equal(socket.sent.some((event) => event.type === "session.close"), !isCallOpen);
  }
});
