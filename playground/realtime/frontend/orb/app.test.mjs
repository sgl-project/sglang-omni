import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { CameraControl, FrameFeed } from "./camera.js";
import { DuplexSession, registerPluginRenderer } from "./session.js";

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8").replace(/^import .+;$/gm, "");
const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

// elements receives the page's elements by id, so a test can read a control's state or label; microphone grants a fake microphone whose capture node a test feeds frames; the clock is performance.now, advanced by advance(ms), and runTimers() fires the timeouts still pending; pageConfig adds the window.DEMO_* settings a deployment's config.js sets.
function createApp({ actualSampleRate, loadModule = async () => {}, closeCaptureContext = async () => {}, sessionOptions = {}, elements = new Map(), microphone = false, pageConfig = {} } = {}) {
  const nodes = [];
  const timers = new Map();
  let timerCount = 0;
  const sockets = [];
  const clock = { now: 12345 };
  const captureReady = Promise.withResolvers();
  let microphoneRequests = 0;
  const context = vm.createContext({
    DuplexSession,
    registerPluginRenderer,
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
        if (!elements.has(id)) elements.set(id, { dataset: {}, attributes: {}, listeners: {}, addEventListener(name, listener) { this.listeners[name] = listener; }, setAttribute(name, value) { this.attributes[name] = value; }, toggleAttribute(name, force) { if (force) this.attributes[name] = ""; else delete this.attributes[name]; }, replaceChildren() {} });
        return elements.get(id);
      },
    },
    matchMedia: () => ({ matches: false }),
    localStorage: { getItem() { return null; } },
    setTimeout: (callback) => {
      timers.set(++timerCount, callback);
      return timerCount;
    },
    clearTimeout: (timer) => timers.delete(timer),
    setInterval() {},
    requestAnimationFrame() {},
    Camera: class { stop() {} },
    CameraControl,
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
        this.captureContext = false;
        this.audioWorklet = { addModule: () => loadModule(sampleRate) };
        this.destination = {};
      }
      async resume() {}
      async close() { if (this.captureContext) await closeCaptureContext(this); }
      createAnalyser() { return {}; }
      createMediaStreamSource() { this.captureContext = true; return { connect: (node) => node }; }
      createGain() { return { gain: {} }; }
    },
    AudioWorkletNode: class {
      constructor(audioContext, name) {
        this.context = audioContext;
        this.name = name;
        this.messages = [];
        const node = this;
        const processors = new Map();
        const renderClock = vm.createContext({
          sampleRate: audioContext.sampleRate,
          currentFrame: 0,
          currentTime: 0,
          AudioWorkletProcessor: class {
            constructor() { this.port = { postMessage: (status) => node.port.onmessage?.({ data: status }) }; }
          },
          registerProcessor: (name, processor) => processors.set(name, processor),
        });
        vm.runInContext(workletSource, renderClock);
        this.processor = new (processors.get("playback-processor"))({});
        this.renderClock = renderClock;
        let messageHandler = null;
        this.port = {
          get onmessage() { return messageHandler; },
          set onmessage(handler) {
            messageHandler = handler;
            if (name === "capture-processor" && handler) captureReady.resolve();
          },
          postMessage: (message) => {
            this.messages.push(message);
            this.processor.port.onmessage({ data: message });
          },
        };
        nodes.push(this);
      }
      connect() { return this; }
      render(sampleCount) {
        const output = new Float32Array(sampleCount);
        for (let offset = 0; offset < sampleCount; offset += 128) {
          this.renderClock.currentTime = this.renderClock.currentFrame / this.context.sampleRate;
          this.processor.process([], [[output.subarray(offset, offset + 128)]]);
          this.renderClock.currentFrame += 128;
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
      open(sglang = {}) {
        this.readyState = 1;
        this.listeners.open();
        this.receive({ type: "session.created", session: { id: "test-session", sglang } });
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
    captureReady: captureReady.promise,
    get session() { return vm.runInContext("session", context); },
    connect: () => vm.runInContext("connect()", context),
    settled: () => vm.runInContext("eventChain", context),
    interrupt: () => vm.runInContext("interrupt()", context),
    runTimers: () => {
      for (const [timer, callback] of [...timers]) {
        timers.delete(timer);
        callback();
      }
    },
  };
}

function grant(socket, unitMilliseconds, outputSampleRate = 24000, interaction = "native", extension = {}) {
  const { granted: grantedOverrides = {}, ...sessionExtension } = extension;
  socket.receive({ type: "session.updated", session: { sglang: { ...sessionExtension, granted: {
    native_unit_ms: unitMilliseconds,
    interaction,
    input_audio_format: { rate: 16000 },
    output_audio_format: { rate: outputSampleRate },
    ...grantedOverrides,
  } } } });
}

const CONTROLLED_GRANT = {
  priority_output_control: true,
  granted: {
    supports_cancel: true,
    supports_priority_output_control: true,
    tentative_barge_in: true,
  },
};

const CONTROLLED_SUPPORT = {
  supports_priority_output_control: true,
  supports_tentative_barge_in: true,
};

async function connectTurnBased(app, controlled = true) {
  await app.connect();
  const socket = app.sockets.at(-1);

  socket.open(controlled ? CONTROLLED_SUPPORT : {});
  grant(
    socket,
    1000,
    24000,
    "turn_based",
    controlled ? CONTROLLED_GRANT : { granted: { supports_cancel: true } },
  );

  await app.settled();
  return socket;
}

async function appWithDelayedCaptureClose(controlled = true) {
  const closeStarted = Promise.withResolvers();
  const release = Promise.withResolvers();
  let delayedContext;
  const app = createApp({
    microphone: true,
    pageConfig: { DEMO_TENTATIVE_PLAYBACK: true },
    closeCaptureContext: (context) => {
      if (context !== delayedContext) return;
      closeStarted.resolve();
      return release.promise;
    },
  });
  const socket = await connectTurnBased(app, controlled);
  await app.captureReady;

  delayedContext = app.nodes.find((node) => node.name === "capture-processor").context;
  const node = app.nodes.find((node) => node.name === "playback-processor");
  return {
    app,
    socket,
    node,
    closeStarted: closeStarted.promise,
    releaseClose: release.resolve,
  };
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
    assert.equal(configuration.initialSamples, streaming ? 19200 : 52800);
    assert.equal(configuration.maxJitterSamples, streaming ? 43200 : 144000);
    assert.equal(configuration.maxSamples, 2880000);
    assert.equal(configuration.keepSamples, 2160000);
    assert.deepEqual({ ...configuration.catchUp }, streaming
      ? { slow: 0.5, fast: 1.0, skip: null, slowRate: 1.06, fastRate: 1.12 }
      : { slow: 0.2, fast: 0.7, skip: null, slowRate: 1.12, fastRate: 1.25 });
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
      // The queued reply plays through; catch-up may speed it up without trimming it.
      assert.ok(output.filter((sample) => sample === 0x2020 / 32768).length >= 21000);
    }

    socket.receive({ type: "response.output_audio.delta", response_id: "next", delta: Buffer.alloc(144000, 32).toString("base64") });
    await app.settled();
    node.render(2400);
    const status = app.session.trace.findLast((row) => row.event.type === "playback.status").event;
    if (interaction === "turn_based") {
      assert.equal(status.rate, 1);
    } else {
      assert.ok(status.rate > 1);
    }
    assert.equal(status.droppedMs, 0);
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
  // note (luojiaxuan): four seconds of a turn-based reply remains queued untrimmed until its response id ends.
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

test("speech still queued when a native reply ends on a pause plays on in the next reply", async () => {
  const speechSample = 0x2020 / 32768;
  for (const reason of ["pause", "stop"]) {
    const app = createApp();
    await app.connect();
    const socket = app.sockets[0];
    socket.open();
    grant(socket, 400);
    await app.settled();
    const node = app.nodes[0];
    node.render(240);
    // note (Haoling Pu): Haru ends a reply after 2 s of quiet output, so 0.3 s of speech is still queued at the rollover and plays on under the next reply.
    socket.receive({ type: "response.created", response: { id: "spoken" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "spoken", delta: Buffer.alloc(14400, 32).toString("base64") });
    socket.receive({ type: "response.output_audio.delta", response_id: "spoken", delta: Buffer.alloc(96000).toString("base64") });
    socket.receive({ type: "response.done", response: { id: "spoken", status: "completed", status_details: { reason } } });
    socket.receive({ type: "response.created", response: { id: "next" } });
    await app.settled();
    const speechPlayed = node.render(24000).filter((sample) => sample > speechSample / 2).length;
    const droppedMs = app.session.trace.findLast((row) => row.event.type === "playback.status").event.droppedMs;
    assert.ok(speechPlayed > 6000, `${reason}: ${speechPlayed} samples of speech played`);
    assert.equal(droppedMs, 0);
  }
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

test("the mute button shows the slashed microphone only while muted", () => {
  const app = createApp();
  const micIcons = () => [...app.run('["micOn", "micOff"].map((id) => "hidden" in ui[id].attributes)')];
  app.run("ui.muteBtn.listeners.click()");
  assert.deepEqual(micIcons(), [true, false]);
  app.run("ui.muteBtn.listeners.click()");
  assert.deepEqual(micIcons(), [false, true]);
});

test("controlled local End rejects presentation while capture cleanup is pending", async () => {
  const { app, socket, node, closeStarted, releaseClose } = await appWithDelayedCaptureClose();
  const speech = Buffer.alloc(48000, 32).toString("base64");
  socket.receive({ type: "response.created", response: { id: "old-reply" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "old-reply", delta: speech });
  await app.settled();
  assert.ok(node.processor.queuedSamples > 0);

  const closeRequest = app.run("closeNow()");
  await closeStarted;
  assert.equal(socket.readyState, 1);
  assert.equal(app.session.state, "closing");
  assert.equal(node.processor.controlPlayback, false);
  assert.equal(node.processor.activeResponseId, null);
  const messageCount = node.messages.length;
  grant(socket, 1000, 24000, "turn_based", CONTROLLED_GRANT);
  socket.receive({ type: "response.created", response: { id: "late-reply" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "late-reply", delta: speech });
  socket.receive({ type: "sglang.output.pause", response_id: "late-reply" });
  socket.receive({ type: "sglang.output.resume", response_id: "late-reply" });
  socket.receive({ type: "sglang.output.stop", response_id: "late-reply" });
  await app.settled();
  assert.equal(node.messages.length, messageCount);
  assert.ok(node.render(512).every((sample) => sample === 0));

  releaseClose();
  await closeRequest;
  await socket.close();
});

for (const [name, localEnd] of [
  ["a transport disconnect cannot reset replacement controlled playback", false],
  ["legacy local End cannot clear or close a replacement session", true],
]) {
  test(name, async () => {
    const {
      app,
      socket: oldSocket,
      node,
      closeStarted,
      releaseClose,
    } = await appWithDelayedCaptureClose(!localEnd);
    const speech = Buffer.alloc(48000, 32).toString("base64");
    oldSocket.receive({ type: "response.created", response: { id: "old-reply" } });
    oldSocket.receive({ type: "response.output_audio.delta", response_id: "old-reply", delta: speech });
    await app.settled();
    assert.ok(node.render(512).some((sample) => sample !== 0));

    const oldCleanup = localEnd ? app.run("closeNow()") : oldSocket.close();
    await closeStarted;
    if (localEnd) await oldSocket.close();

    const newSocket = await connectTurnBased(app);
    newSocket.receive({ type: "response.created", response: { id: "new-reply" } });
    newSocket.receive({ type: "response.output_audio.delta", response_id: "new-reply", delta: speech });
    await app.settled();
    assert.equal(node.processor.activeResponseId, "new-reply");
    assert.ok(node.render(512).some((sample) => sample !== 0));
    const messageCount = node.messages.length;

    releaseClose();
    await oldCleanup;
    assert.equal(node.messages.length, messageCount);
    assert.equal(node.processor.activeResponseId, "new-reply");
    assert.equal(newSocket.readyState, 1);
    assert.equal(app.session.state, "ready");
    assert.equal(newSocket.sent.some((event) => event.type === "session.close"), false);
    assert.ok(node.render(512).some((sample) => sample !== 0));
    await newSocket.close();
  });
}

test("controlled playback drains held PCM after input EOS", async () => {
  const app = createApp({ microphone: true, pageConfig: { DEMO_TENTATIVE_PLAYBACK: true } });
  const socket = await connectTurnBased(app);
  await app.captureReady;
  const node = app.nodes.find((candidate) => candidate.name === "playback-processor");
  const first = new Float32Array(512).fill(8224 / 32768);
  const second = new Float32Array(512).fill(16448 / 32768);
  const pcm = (samples, byteValue) => Buffer.alloc(samples * 2, byteValue).toString("base64");

  socket.receive({ type: "response.created", response: { id: "draining" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "draining", delta: pcm(first.length, 32) });
  await app.settled();
  socket.receive({ type: "sglang.output.pause", response_id: "draining" });
  await app.settled();
  assert.equal(node.processor.paused, true);

  app.run("session.endInput()");
  assert.equal(app.session.state, "ending");
  assert.ok(socket.sent.some((event) => event.type === "sglang.input_audio.end"));
  grant(socket, 1000, 24000, "turn_based", CONTROLLED_GRANT);
  await app.settled();
  assert.equal(app.nodes.filter((candidate) => candidate.name === "capture-processor").length, 1);

  socket.receive({ type: "sglang.output.resume", response_id: "draining" });
  socket.receive({ type: "response.output_audio.delta", response_id: "draining", delta: pcm(second.length, 64) });
  socket.receive({ type: "response.done", response: { id: "draining", status: "completed" } });
  await app.settled();
  const applied = app.session.trace.filter((row) => row.event.type === "playback.control.applied");
  assert.deepEqual(applied.map((row) => row.event.command), ["pause", "resume"]);
  assert.ok(applied.every((row) => row.event.accepted));
  assert.deepEqual(node.render(first.length + second.length), Float32Array.from([...first, ...second]));
  await socket.close();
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

test("the Playground requests recovery only with advertised support, audio output, and automatic turns", async () => {
  const cases = [
    { enabled: true, outputModalities: ["audio"], turnDetection: undefined, supported: true, expected: true },
    { enabled: true, outputModalities: ["audio"], turnDetection: undefined, supported: false, expected: false },
    { enabled: false, outputModalities: ["audio"], turnDetection: undefined, supported: true, expected: false },
    { enabled: true, outputModalities: ["text"], turnDetection: undefined, supported: true, expected: false },
    { enabled: true, outputModalities: ["audio"], turnDetection: null, supported: true, expected: false },
  ];
  for (const entry of cases) {
    const extension = { sampling: { temperature: 0.5 } };
    const app = createApp({
      sessionOptions: { outputModalities: entry.outputModalities, extension, turnDetection: entry.turnDetection },
      pageConfig: { DEMO_TENTATIVE_PLAYBACK: entry.enabled },
    });
    await app.connect();
    const socket = app.sockets[0];
    socket.open(entry.supported ? CONTROLLED_SUPPORT : {});
    await app.settled();
    const update = socket.sent.find((event) => event.type === "session.update").session;
    assert.equal(update.sglang?.priority_output_control === true, entry.expected);
    assert.equal(update.sglang?.tentative_barge_in === true, entry.expected);
    assert.deepEqual(update.sglang.sampling, { temperature: 0.5 });
    assert.deepEqual(extension, { sampling: { temperature: 0.5 } });
    if (entry.turnDetection === null) {
      assert.deepEqual(update.audio, { input: { turn_detection: null } });
    } else {
      assert.equal("audio" in update, false);
    }
    if (entry.expected) assert.deepEqual(update.sglang, { sampling: { temperature: 0.5 }, priority_output_control: true, tentative_barge_in: true });
  }
});

test("priority playback controls retain adaptive jitter state and correlate actual wire events", async () => {
  const app = createApp({ pageConfig: { DEMO_TENTATIVE_PLAYBACK: true } });
  await app.connect();
  const socket = app.sockets[0];
  socket.open(CONTROLLED_SUPPORT);
  await app.settled();

  grant(socket, 200, 24000, "turn_based", {
    priority_output_control: true,
    granted: {
      supports_priority_output_control: true,
      tentative_barge_in: false,
    },
  });
  await app.settled();
  assert.equal(app.session.controlledPlayback, true);
  const node = app.nodes[0];
  assert.equal(node.messages.find((message) => message.type === "config").controlPlayback, true);

  socket.receive({ type: "response.created", response: { id: "reply" } });
  const initialSamples = 9600;
  const firstPcmValue = 8224 / 32768;
  socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(initialSamples * 2, 32).toString("base64") });
  await app.settled();
  const underrun = node.render(initialSamples + 128);
  assert.ok(underrun.subarray(0, initialSamples).every((sample) => sample === Math.fround(firstPcmValue)));
  assert.ok(underrun.subarray(initialSamples).every((sample) => sample === 0));
  assert.equal(node.processor.underruns, 1);
  assert.equal(node.processor.target, initialSamples + 2400);
  node.render(128);
  const adaptedTarget = node.processor.target;
  const adaptationClock = node.processor.sinceUnderrun;
  const resetCount = node.messages.filter((message) => message.type === "reset").length;
  const configCount = node.messages.filter((message) => message.type === "config").length;
  app.advance(7);
  socket.receive({ type: "sglang.output.pause", response_id: "reply" });
  app.advance(2);
  await app.settled();
  assert.equal(node.processor.paused, true);

  const held = new Float32Array(12288).fill(16448 / 32768);
  socket.receive({ type: "response.output_audio.delta", response_id: "reply", delta: Buffer.alloc(held.length * 2, 64).toString("base64") });
  await app.settled();
  assert.equal(node.processor.queuedSamples, held.length);
  socket.receive({ type: "session.updated", session: { instructions: "unrelated update", sglang: {
    priority_output_control: true,
    granted: {
      interaction: "turn_based",
      native_unit_ms: 200,
      input_audio_format: { rate: 16000 },
      output_audio_format: { rate: 24000 },
      supports_priority_output_control: true,
      tentative_barge_in: false,
    },
  } } });
  await app.settled();
  const playedWhilePaused = node.processor.playedSamples;
  assert.ok(node.render(256).every((sample) => sample === 0));
  assert.equal(node.processor.paused, true);
  assert.equal(node.processor.playedSamples, playedWhilePaused);
  assert.equal(node.processor.queuedSamples, held.length);
  assert.equal(node.processor.target, adaptedTarget);
  assert.equal(node.processor.sinceUnderrun, adaptationClock);
  assert.equal(node.messages.filter((message) => message.type === "reset").length, resetCount);
  assert.equal(node.messages.filter((message) => message.type === "config").length, configCount);

  socket.receive({ type: "sglang.output.resume", response_id: "reply" });
  app.advance(3);
  await app.settled();
  assert.deepEqual(node.render(held.length), held);
  app.advance(3);
  socket.receive({ type: "sglang.output.stop", response_id: "reply" });
  app.advance(2);
  await app.settled();
  socket.receive({ type: "response.done", response: { id: "reply", status: "cancelled" } });
  await app.settled();

  assert.deepEqual(
    node.messages
      .filter((message) => ["open", "push", "pause", "resume", "stop"].includes(message.type))
      .map((message) => message.type),
    ["open", "push", "pause", "push", "resume", "stop"],
  );
  assert.equal(socket.sent.filter((event) => event.type === "response.cancel").length, 0);
  const received = app.session.trace.filter((row) => row.event.type === "playback.control.received");
  assert.deepEqual(received.map((row) => row.event.received_time_ms), [12352, 12354, 12360]);
  assert.deepEqual(received.map((row) => row.event.forwarded_time_ms), [12354, 12357, 12362]);
  const receivedIds = received.map((row) => row.event.control_id);
  assert.ok(receivedIds.every((id) => typeof id === "string" && id.length > 0));
  assert.equal(new Set(receivedIds).size, receivedIds.length);
  const applied = app.session.trace.filter((row) => row.event.type === "playback.control.applied");
  assert.deepEqual(applied.map((row) => row.event.command), ["pause", "resume", "stop"]);
  assert.ok(applied.every((row) => row.event.accepted === true));
  assert.deepEqual(applied.map((row) => row.event.control_id), receivedIds);
  assert.deepEqual(applied.map((row) => row.event.acknowledged_time_ms), [12354, 12357, 12362]);
  assert.ok(applied.every((row) => Number.isInteger(row.event.worklet_frame) && Number.isFinite(row.event.worklet_time_s)));
});

// Legacy playback keeps its cross-response mute; controlled playback stops only the named local owner.
test("Stop preserves legacy muting and uses response-scoped local stop when playback is controlled", async () => {
  const speech = Buffer.alloc(48000, 32).toString("base64");
  const quiet = Buffer.alloc(48000, 0).toString("base64");
  for (const [interaction, supportsCancel, controlled] of [["turn_based", true, false], ["native", false, false], ["turn_based", true, true]]) {
    const elements = new Map();
    const app = createApp({ elements, microphone: true, pageConfig: { DEMO_TENTATIVE_PLAYBACK: controlled } });
    await app.connect();
    const socket = app.sockets.at(-1);
    socket.open(controlled ? CONTROLLED_SUPPORT : {});
    grant(socket, 1000, 24000, interaction, {
      ...(controlled ? { priority_output_control: true } : {}),
      granted: {
        supports_cancel: supportsCancel,
        ...(controlled ? { supports_priority_output_control: true, tentative_barge_in: true } : {}),
      },
    });
    await app.settled();
    await app.captureReady;
    const capture = app.nodes.find((node) => node.name === "capture-processor");
    const playback = app.nodes[0];
    const button = elements.get("interruptBtn");
    const cancels = () => socket.sent.filter((event) => event.type === "response.cancel").length;
    const pushes = () => playback.messages.filter((message) => message.type === "push").length;
    const localStops = () => playback.messages.filter((message) => message.type === "stop");
    const localClears = () => playback.messages.filter((message) => message.type === "clear");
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
    if (controlled) assert.ok(playback.render(512).some((sample) => sample !== 0));
    app.advance(100);
    button.listeners.click();
    button.listeners.click();
    assert.equal(cancels(), supportsCancel ? 1 : 0);
    assert.equal(localStops().length > 0, controlled);
    assert.equal(localClears().length > 0, !controlled);
    assert.equal(line(), supportsCancel ? "Stopping…" : "Muted until you speak");
    if (controlled) {
      assert.ok(playback.render(512).every((sample) => sample === 0));
      socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: speech });
      await app.settled();
      assert.equal(playback.processor.queuedSamples, 0);
      assert.ok(playback.render(512).every((sample) => sample === 0));
      const messageCount = playback.messages.length;
      socket.receive({ type: "response.done", response: { id: "old", status: "cancelled" } });
      await app.settled();
      assert.equal(app.session.responseOpen, true);
      assert.equal(app.session.responseId, "first");
      assert.equal(app.session.stopPending, true);
      assert.equal(line(), "Stopping…");
      assert.equal(playback.messages.length, messageCount);
      assert.equal(cancels(), 1);
    }
    socket.receive({ type: "response.done", response: { id: "first", status: supportsCancel ? "cancelled" : "completed" } });
    await app.settled();
    assert.equal(line(), supportsCancel ? "Stopped" : "Muted until you speak");
    if (controlled) {
      assert.equal(app.session.responseOpen, false);
      assert.equal(app.session.stopPending, false);
      const received = app.session.trace.filter((row) => row.event.type === "playback.control.received");
      const applied = app.session.trace.filter((row) => row.event.type === "playback.control.applied");
      assert.equal(applied.length, localStops().length);
      assert.equal(new Set(received.map((row) => row.event.control_id)).size, localStops().length);
    }

    // The model goes on under a new response id while the microphone carries only silence: nothing is played.
    app.advance(1200);
    microphone(0);
    socket.receive({ type: "response.created", response: { id: "continued" } });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: speech });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: quiet });
    socket.receive({ type: "response.output_audio.delta", response_id: "continued", delta: speech });
    await app.settled();
    if (controlled) {
      socket.receive({ type: "response.done", response: { id: "continued", status: "completed" } });
      await app.settled();
      assert.ok(playback.render(2048).some((sample) => sample !== 0));
      await socket.close();
      continue;
    }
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

test("sustained microphone speech cancels an open native reply for barge-in", async () => {
  const speech = Buffer.alloc(48000, 32).toString("base64");
  const elements = new Map();
  const app = createApp({ elements, microphone: true });
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open({ supports_cancel: true });
  grant(socket, 1000, 24000, "native", { granted: { supports_cancel: true } });
  await app.settled();
  await app.captureReady;
  const capture = app.nodes.find((node) => node.name === "capture-processor");
  const playback = app.nodes[0];
  const cancels = () => socket.sent.filter((event) => event.type === "response.cancel").length;
  const microphone = (rms) => capture.port.onmessage({ data: { type: "frame", frame: new Int16Array(1280).buffer, rms } });

  socket.receive({ type: "response.created", response: { id: "first" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "first", delta: speech });
  await app.settled();
  microphone(0.3);
  microphone(0.3);
  assert.equal(cancels(), 0);
  microphone(0.3);
  assert.equal(cancels(), 1);
  assert.ok(playback.messages.some((message) => message.type === "clear"));
  microphone(0.3);
  assert.equal(cancels(), 1);
  socket.receive({ type: "response.done", response: { id: "first", status: "cancelled" } });
  await app.settled();
  assert.equal(app.session.responseOpen, false);
  assert.equal(app.session.stopPending, false);
  await socket.close();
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

test("a high-refresh session stamps one camera frame per slot of each unit; a default session one per unit", async () => {
  for (const [stackFrames, stamps] of [[null, [80, 1040, 2000]], [5, [80, 240, 400, 640, 800, 1040, 1200, 1440, 1600, 1840, 2000]]]) {
    const sent = [];
    const extension = stackFrames ? { stack_frames: stackFrames } : null;
    const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0, extension });
    await session.handle({ type: "session.created", session: { id: "s" } });
    const granted = { input_audio_format: { type: "audio/pcm", rate: 16000 }, native_unit_ms: 1000, input_modalities: ["audio", "image"], input_image_format: { types: ["image/jpeg"], max_bytes: 1024, max_frames_per_unit: stackFrames || 4 } };
    await session.handle({ type: "session.updated", session: { sglang: { ...extension, granted } } });
    session.frameFeed = new FrameFeed(async () => ({ base64: "AA==", bytes: 1 }));
    for (let packet = 0; packet < 25; packet += 1) {
      session.pushInput(new Int16Array(1280));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    assert.deepEqual(sent.filter((event) => event.type === "sglang.input_image.append").map((event) => event.sglang.t_ms), stamps);
  }
});

test("settings the server rejects end the call with its reason instead of leaving the page at Connecting", async () => {
  const elements = new Map();
  const app = createApp({ elements, sessionOptions: { outputModalities: ["audio"], extension: { max_slice_nums: 5, stack_frames: 5 } } });
  await app.connect();
  const socket = app.sockets[0];
  socket.open();
  await app.settled();
  const update = socket.sent.find((event) => event.type === "session.update");
  socket.receive({ type: "error", sglang: { fatal: false }, error: { type: "invalid_request_error", code: "invalid_request", message: "stacked frames need max_slice_nums 4 or lower", event_id: update.event_id, param: "session.sglang.stack_frames" } });
  await app.settled();
  assert.equal(socket.sent.at(-1).type, "session.close");

  socket.receive({ type: "session.closed", reason: "client_closed" });
  await app.settled();
  await socket.close();
  app.runTimers();
  assert.equal(elements.get("startBtn").hidden, false);
  assert.equal(elements.get("warning").hidden, false);
  assert.equal(elements.get("warning").textContent, "The server rejected these settings: stacked frames need max_slice_nums 4 or lower (session.sglang.stack_frames)");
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
