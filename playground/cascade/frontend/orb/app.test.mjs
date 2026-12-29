import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

import { CameraControl } from "../../../realtime/frontend/orb/camera.js";
import { initInterruptFade } from "./interrupt_fade.js";
import { ReplyMediaGate } from "./reply_media_gate.js";
import { currentCaptionWord, DuplexSession, drawsPluginFormat, registerPluginRenderer } from "./session.js";
import { MotionView, PLAYOUT_DELAY_MS, SMPLH_FLAME_MOTION, smplhFlameMotionRenderer } from "./smplh_flame_motion.js";
import { CascadeTimeline } from "./timeline.js";
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "./video_frame.js";

const appSource = readFileSync(new URL("./app.js", import.meta.url), "utf8").replace(/^import .+;$/gm, "");
// The settings panel and the camera are the realtime page's modules, served under this page's path by playground/cascade/app.py.
const settingsSource = readFileSync(new URL("../../../realtime/frontend/orb/settings.js", import.meta.url), "utf8");
const cameraSource = readFileSync(new URL("../../../realtime/frontend/orb/camera.js", import.meta.url), "utf8");
const pageSource = readFileSync(new URL("./index.html", import.meta.url), "utf8");
const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

// The page with a settings panel that answers the given session options; locks records what the page asked the panel to lock and panelOptions what it constructed the panel with; pageConfig adds the window.DEMO_* settings a deployment's config.js sets.
function createApp(sessionOptions, capabilities = null, pageConfig = {}, search = "", renderPlayback = false) {
  if (typeof capabilities === "string") {
    search = capabilities;
    capabilities = null;
  }
  const sockets = [];
  const posted = [];
  const locks = [];
  const panelOptions = [];
  const copied = [];
  const elements = new Map();
  let playback = null;
  const clock = { ms: 12345 };
  const documentListeners = {};
  const context = vm.createContext({
    currentCaptionWord,
    DuplexSession,
    drawsPluginFormat,
    registerPluginRenderer,
    initInterruptFade,
    ReplyMediaGate,
    CascadeTimeline,
    JPEG_FRAME,
    VideoFrameView,
    jpegFrameRenderer,
    MotionView,
    PLAYOUT_DELAY_MS,
    SMPLH_FLAME_MOTION,
    smplhFlameMotionRenderer,
    window: { DEMO_WS_URL: "ws://localhost/v1/realtime", addEventListener() {}, ...pageConfig },
    location: { search },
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
      constructor(context, name, options) {
        this.options = options;
        this.port = { onmessage: null, postMessage: (message) => posted.push(message) };
        if (renderPlayback && name === "playback-processor") {
          playback = makePlaybackWorklet(options.processorOptions.initialSamples);
          playback.processor.port.postMessage = data => this.port.onmessage?.({ data });
          this.port.postMessage = message => {
            posted.push(message);
            playback.processor.port.onmessage({ data: message });
          };
        }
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
    renderAudio: (sampleCount) => {
      const output = new Float32Array(sampleCount);
      for (let offset = 0; offset < sampleCount; offset += 128) {
        const block = output.subarray(offset, offset + 128);
        playback.processor.process([], [[block]]);
        playback.scope.currentFrame += block.length;
      }
      return output;
    },
  };
}

test("the playback comparison sets the worklet reserve without changing the default", async () => {
  for (const [query, milliseconds] of [["", 300], ["100", 100], ["200", 200], ["300", 300], ["-1", 300], ["abc", 300]]) {
    const page = createApp(undefined, `?playbackBufferMs=${query}`);
    await page.run("ensurePlayback(24000)");
    assert.equal(page.run("playbackNode.options.processorOptions.initialSamples"), milliseconds * 24);
  }
});

test("an explicit jitter target overrides presets without changing the default", async () => {
  for (const [value, ms] of [["0", 0], ["90", 90], ["", 300], ["2001", 300], ["bad", 300]]) {
    const page = createApp(undefined, `?playbackBufferMs=100&jitter_ms=${value}`);
    await page.run("ensurePlayback(24000)");
    assert.equal(page.run("playbackNode.options.processorOptions.initialSamples"), ms * 24);
  }
});

test("endpoint-only captions scroll to the heard prefix, not the pending text", () => {
  const page = createApp();
  page.run(`
    document.createElement = () => ({
      getBoundingClientRect() { return { bottom: this.textContent === "Already heard" ? 210 : 350 }; },
    });
    ui.caption.replaceChildren = () => {};
    ui.caption.getBoundingClientRect = () => ({ bottom: 70 });
    session = new DuplexSession({ now: () => 0 });
    session.handle({ type: "response.created", response: { id: "reply" } });
    session.handle({ type: "response.output_audio_transcript.delta", response_id: "reply", delta: "Already heard and still to come" });
    session.handle({ type: "sglang.response.progress", response_id: "reply", text_end: 13, audio_ms: 1000, aligned: true });
    renderHeard();
  `);
  assert.equal(page.run("ui.caption.scrollTop"), 0);
  assert.equal(page.run('session.played("reply", 1000, false); renderHeard(); ui.caption.scrollTop'), 140);
});

test("captions follow device time and stop advancing through a playback underrun", async () => {
  const page = createApp();
  await page.run(`
    let outputTime = 1.05;
    const samples = [];
    const reply = { queuedMs: 600 };
    AudioContext.prototype.getOutputTimestamp = () => ({
      contextTime: outputTime,
      performanceTime: performance.now() - 10,
    });
    AudioContext.prototype.state = "running";
    session = {
      reply: () => reply,
      played: (id, ms, cut) => samples.push([id, Math.round(ms), cut]),
    };
    ensurePlayback(24000);
  `);
  assert.deepEqual(JSON.parse(page.run(`
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "reply", running: true,
      samples: 0, contextTime: 1,
    } });
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "reply", running: false,
      samples: 2400, contextTime: 1.1,
    } });
    playbackNode.port.onmessage({ data: {
      type: "played", responseId: "reply", samples: 2400, cut: false,
    } });
    syncPlaybackClock();
    outputTime = 1.2;
    syncPlaybackClock();
    outputTime = 1.3;
    syncPlaybackClock();
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "reply", running: true,
      samples: 2400, contextTime: 1.3,
    } });
    syncPlaybackClock();
    playbackNode.port.onmessage({ data: {
      type: "played", responseId: "reply", samples: 3000, cut: true,
    } });
    JSON.stringify(samples);
  `)), [
    ["reply", 60, false], ["reply", 100, false], ["reply", 110, false],
    ["reply", 125, true],
  ]);
});

async function firstSessionUpdate(app) {
  await app.connect();
  const socket = app.sockets.at(-1);
  socket.open();
  await app.settled();
  return { socket, session: socket.sent.find((event) => event.type === "session.update").session };
}

test("the opt-in timeline separates server timing, acoustic gaps and browser underruns without carrying payloads", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  const responseId = "resp_1";
  const receive = async (event, advanceMs = 0) => {
    app.clock.ms += advanceMs;
    socket.receive(event);
    await app.settled();
  };
  const trace = (stage, serverMs, fields = {}, advanceMs = 0) => receive({
    type: "sglang.response.trace", response_id: responseId, stage, server_ms: serverMs,
    transcript: "private text", ...fields,
  }, advanceMs);
  const pcm = () => receive({
    type: "response.output_audio.delta", response_id: responseId, item_id: "private item",
    delta: Buffer.alloc(4800).toString("base64"),
  });
  const playback = (running, samples, time, reason) => app.run(`
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "${responseId}", running: ${running},
      samples: ${samples}, contextTime: ${time}, reason: ${JSON.stringify(reason)}, queuedSamples: ${running ? 2400 : 0},
    } });
  `);

  await receive({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 } } } } });
  await receive({ type: "input_audio_buffer.speech_stopped" });
  assert.deepEqual(JSON.parse(app.run("JSON.stringify(timeline.snapshot())")).events, []);
  app.run("timeline.record(true)");
  await receive({ type: "input_audio_buffer.speech_stopped" }, 5);
  await receive({ type: "response.created", response: { id: responseId } }, 2);
  await trace("llm.first_delta", 50001);
  await trace("tts.emit", 50010, { span_text_end: 11, audio_ms: 0, audible_end_ms: 85 }, 10);
  await pcm();
  assert.equal(app.posted.find((packet) => packet.type === "push").spanStarts[0].offsetSamples, 0);
  playback(true, 0, 1);
  playback(false, 2400, 1.1, "empty");
  await trace("speech.span_ready", 50000, { span_text_end: 21 });
  await trace("tts.request", 50002, { span_text_end: 21 });
  await trace("tts.first_pcm", 50102, { span_text_end: 21 });
  await trace("tts.pcm_progress", 50110, { span_text_end: 21, audio_ms: 45 });
  await trace("tts.quiet_trimmed", 50130, { span_text_end: 21, audio_ms: 200 });
  await trace("tts.pcm_progress", 50160, { span_text_end: 21, audio_ms: 80 });
  await trace("tts.done", 50198, { span_text_end: 21, audio_ms: 95, leading_quiet_ms: 15, trailing_quiet_ms: 20 });
  await trace("align.start", 50200, { span_text_end: 21 });
  await trace("align.done", 50225, { span_text_end: 21 });
  await trace("tts.emit", 50229, { span_text_end: 21, audio_ms: 105, audible_start_ms: 125, inserted_pause_ms: 5 }, 303);
  await pcm();
  const secondPacket = app.posted.filter((packet) => packet.type === "push").at(-1);
  assert.equal(secondPacket.spanStarts[0].offsetSamples, 120);
  app.run(`playbackNode.port.onmessage({ data: {
    type: "playback-span-queued", responseId: "${responseId}", contextTime: 1.2,
    spans: [{ spanTextEnd: 21, queuedSamples: 120 }],
  } });`);
  await trace("llm.done", 50245);
  playback(true, 2400, 1.3);
  playback(false, 4800, 1.4, "empty");
  await receive({ type: "response.done", response: { id: responseId, status: "completed" } });

  const exported = app.run("JSON.stringify(timeline.snapshot())");
  assert.doesNotMatch(exported, /private|transcript|delta":|AAAA/);
  const { events, responses } = JSON.parse(exported);
  assert.deepEqual(events[0], { stage: "input.speech_stopped", response_id: responseId, elapsed_ms: 5 });
  assert.equal(events.find((event) => event.stage === "llm.first_delta").server_ms, 50001);
  assert.deepEqual(events.filter((event) => event.stage === "tts.pcm_progress")
    .map((event) => [event.span_text_end, event.server_ms, event.audio_ms]), [[21, 50110, 45], [21, 50160, 80]]);
  assert.deepEqual(events.filter((event) => event.stage.startsWith("playback.")).map((event) => [event.stage, event.queued_audio_ms]),
    [["playback.start", 100], ["playback.stall", 0], ["playback.span_queued", 5], ["playback.resume", 100], ["playback.drained", 0]]);
  assert.deepEqual(responses[0].playback_stalls, [{ audio_ms: 100, start_worklet_ms: 1100, duration_ms: 200 }]);
  const second = responses[0].sentences[1];
  assert.equal(second.span_ready_server_ms, 50000);
  assert.equal(second.span_ready_to_tts_ms, 2);
  assert.equal(second.tts_first_pcm_ms, 100);
  assert.equal(second.tts_duration_ms, 196);
  assert.equal(second.align_duration_ms, 25);
  assert.equal(second.emit_interval_ms, 219);
  assert.equal(second.pcm_arrival_interval_ms, 303);
  assert.equal(second.between_aligned_words_ms, 40);
  assert.equal(second.first_aligned_word_ms, 20);
  assert.equal(second.leading_quiet_ms, 15);
  assert.equal(second.trailing_quiet_ms, 20);
  assert.equal(second.quiet_trimmed_ms, 200);
  assert.equal(second.inserted_pause_ms, 5);
  assert.equal(second.worklet_buffer_before_span_ms, 5);
});

test("the timeline sums completed alignment calls per span without counting gaps", () => {
  const timeline = new CascadeTimeline(() => 0, () => {});
  timeline.record(true);
  timeline.receive({ type: "response.created", response: { id: "reply" } }, 0);
  const trace = (stage, serverMs, textEnd) => timeline.receive({
    type: "sglang.response.trace", response_id: "reply", stage, server_ms: serverMs, span_text_end: textEnd,
  }, 0);
  trace("align.start", 0, 11);
  trace("align.start", 2, 21);
  trace("align.done", 5, 11);
  trace("align.done", 8, 11);
  trace("align.start", 10, 11);
  trace("align.done", 22, 11);
  timeline.receive({ type: "response.done", response: { id: "reply", status: "cancelled" } }, 23);
  const [first, second] = timeline.snapshot().responses[0].sentences;
  assert.equal(first.align_duration_ms, 17);
  assert.equal(second.align_duration_ms, null);
});

function makePlaybackWorklet(initialSamples = 1) {
  const posted = [];
  const processors = new Map();
  const scope = vm.createContext({
    sampleRate: 24000,
    currentFrame: 0,
    registerProcessor: (name, Processor) => processors.set(name, Processor),
    AudioWorkletProcessor: class {
      constructor() { this.port = { postMessage: (event) => posted.push(event) }; }
    },
  });
  vm.runInContext(workletSource, scope);
  const processor = new (processors.get("playback-processor"))({ processorOptions: { initialSamples } });
  return { processor, posted, scope };
}

test("identical PCM delivery trades earlier start for a refill at the lower reserve", () => {
  for (const [reserveMs, expectedStarts] of [[100, [0, 200]], [300, [200]]]) {
    const { processor, scope, posted } = makePlaybackWorklet(reserveMs * 24);
    for (let ms = 0; ms < 350; ms += 10) {
      scope.currentFrame = ms * 24;
      if (ms === 0 || ms === 200) {
        const samples = new Float32Array((ms === 0 ? 100 : 200) * 24).fill(0.5);
        processor.port.onmessage({ data: { type: "push", samples, responseId: "reply" } });
      }
      processor.process([], [[new Float32Array(240)]]);
    }
    const clocks = posted.filter(e => e.type === "playback-clock");
    assert.deepEqual(clocks.filter(e => e.running).map(e => e.contextTime * 1000), expectedStarts);
    assert.deepEqual(clocks.filter(e => e.reason === "empty").map(e => e.contextTime * 1000),
      reserveMs === 100 ? [100] : []);
  }
});

test("the playback Worklet measures audio ahead of every span boundary in a packet", () => {
  const { processor, posted, scope } = makePlaybackWorklet();
  processor.port.onmessage({ data: { type: "push", samples: new Float32Array(2400), responseId: "reply" } });
  assert.equal(posted.length, 0);
  processor.process([], [[new Float32Array(128)]]);
  scope.currentFrame = 128;
  processor.port.onmessage({ data: {
    type: "push", samples: new Float32Array(2400), responseId: "reply",
    spanStarts: [{ spanTextEnd: 12, offsetSamples: 0 }, { spanTextEnd: 24, offsetSamples: 120 }],
  } });
  const measured = posted.find((event) => event.type === "playback-span-queued");
  assert.equal(measured.contextTime, 128 / 24000);
  assert.equal(measured.spans[0].queuedSamples, 2272);
  assert.equal(measured.spans[1].queuedSamples, 2392);
});

test("interrupt fade uses the selected character count on the next interruption", () => {
  const select = { value: "" };
  const durationMs = initInterruptFade(select, "?interruptFadeChars=2");
  assert.equal(durationMs(), 360);
  select.value = "0.5";
  assert.equal(durationMs(), 90);
  select.value = "1.5";
  assert.equal(durationMs(), 270);
  select.value = "0";
  assert.equal(durationMs(), 0);
  assert.equal(initInterruptFade(null, "?interruptFadeChars=invalid")(), 180);
});

test("interrupt fade updates the heard prefix when the fade reaches the output device", async () => {
  const page = createApp();
  await page.run(`
    let outputTime = 1.05;
    const played = [];
    AudioContext.prototype.getOutputTimestamp = () => ({ contextTime: outputTime, performanceTime: performance.now() });
    AudioContext.prototype.state = "running";
    session = {
      reply: () => ({ queuedMs: 1000 }),
      played: (id, ms, cut) => played.push([id, Math.round(ms), cut]),
    };
    ensurePlayback(24000);
  `);
  assert.deepEqual(JSON.parse(page.run(`
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "reply", running: true,
      samples: 0, contextTime: 1,
    } });
    playbackNode.port.onmessage({ data: {
      type: "playback-clock", responseId: "reply", running: false,
      reason: "cancel", samples: 4320, contextTime: 1.18, fadeSamples: 2160,
    } });
    playbackNode.port.onmessage({ data: {
      type: "played", responseId: "reply", samples: 4320, cut: true, fadeSamples: 2160,
    } });
    syncPlaybackClock();
    outputTime = 1.2;
    syncPlaybackClock();
    JSON.stringify(played);
  `)), [["reply", 50, false], ["reply", 180, true]]);
});

test("interrupt fades only the already queued tail, reports its played position and rejects late PCM", () => {
  const { processor, posted, scope } = makePlaybackWorklet();
  const send = (data) => processor.port.onmessage({ data });
  const push = (responseId, length, value) => send({
    type: "push", responseId, samples: new Float32Array(length).fill(value),
  });
  function render(length) {
    const output = new Float32Array(length);
    processor.process([], [[output]]);
    scope.currentFrame += length;
    return output;
  }
  push("old", 9600, 0.75);
  assert.equal(render(128)[127], 0.75);
  send({ type: "cancel", responseId: "old", fadeMs: 180 });
  send({ type: "cancel", responseId: "old", fadeMs: 360 });
  push("old", 2400, 0.75);
  push("new", 2400, 0.5);
  assert.equal(posted.filter((event) => event.cut).length, 0);
  const fade = render(4321);
  assert.equal(fade[0], 0.75);
  assert.ok(fade[2160] > 0.18 && fade[2160] < 0.19);
  assert.equal(fade[4319], 0);
  assert.equal(fade[4320], 0.5);
  send({ type: "cancel", responseId: "old", fadeMs: 180 });
  assert.deepEqual(posted.filter((event) => event.cut).map(({ responseId, samples }) => [responseId, samples]), [["old", 4448]]);
});

test("interrupt shortens the fade to buffered PCM and drops unplayed responses", () => {
  const { processor, posted } = makePlaybackWorklet();
  const send = (data) => processor.port.onmessage({ data });
  send({ type: "push", responseId: "old", samples: new Float32Array(130).fill(0.75) });
  send({ type: "push", responseId: "unplayed", samples: new Float32Array(256).fill(1) });
  send({ type: "cancel", responseId: "unplayed", fadeMs: 360 });
  processor.process([], [[new Float32Array(128)]]);
  send({ type: "cancel", responseId: "old", fadeMs: 360 });
  const tail = new Float32Array(128);
  processor.process([], [[tail]]);
  assert.equal(tail[0], 0.75);
  assert.ok(tail.subarray(1).every((sample) => sample === 0));
  assert.deepEqual(posted.filter((event) => event.cut).map(({ responseId, samples }) => [responseId, samples]), [["unplayed", 0], ["old", 130]]);
});

test("a manual interrupt fades the playing reply even when the next one has opened", async () => {
  const app = createApp({ outputModalities: ["audio"] });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: {
    interaction: "turn_based", input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 },
  } } } });
  socket.receive({ type: "response.created", response: { id: "playing" } });
  socket.receive({ type: "response.output_audio.delta", response_id: "playing", item_id: "item", delta: Buffer.alloc(19200, 64).toString("base64") });
  socket.receive({ type: "response.done", response: { id: "playing", status: "completed" } });
  socket.receive({ type: "response.created", response: { id: "next" } });
  await app.settled();
  const { processor, posted } = makePlaybackWorklet();
  for (const data of app.posted) processor.port.onmessage({ data });
  const first = new Float32Array(128);
  processor.process([], [[first]]);
  assert.ok(first[127] > 0);
  app.run("interrupt()");
  assert.equal(socket.sent.at(-1).type, "response.cancel");
  processor.port.onmessage({ data: app.posted.at(-1) });
  const tail = new Float32Array(4800);
  processor.process([], [[tail]]);
  assert.equal(tail[0], first[127]);
  assert.ok(tail.subarray(4320).every(sample => sample === 0));
  assert.equal(posted.find(event => event.cut && event.responseId === "playing")?.samples, 4448);
});

test("manual and server-driven interruptions use the live fade setting", async () => {
  const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null });
  const { socket } = await firstSessionUpdate(app);
  socket.receive({ type: "session.updated", session: { sglang: { granted: {
    interaction: "turn_based", input_audio_format: { rate: 16000 }, output_audio_format: { rate: 24000 },
  } } } });
  await app.settled();
  socket.receive({ type: "response.created", response: { id: "manual" } });
  await app.settled();
  app.run('ui.interruptFadeChars.value = "2"; interrupt()');
  assert.equal(socket.sent.at(-1).type, "response.cancel");
  assert.equal(app.posted.at(-1).type, "cancel");
  assert.equal(app.posted.at(-1).fadeMs, 360);

  socket.receive({ type: "response.created", response: { id: "spoken" } });
  app.run('ui.interruptFadeChars.value = "0.5"');
  socket.receive({ type: "response.done", response: { id: "spoken", status: "cancelled" } });
  await app.settled();
  assert.equal(app.posted.at(-1).responseId, "spoken");
  assert.equal(app.posted.at(-1).fadeMs, 90);
});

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

test("a new utterance clears the card even before the next reply and late playback cannot restore it", () => {
  const app = createApp({});
  app.run(`
    document.createElement = () => ({});
    ui.caption.replaceChildren = () => {};
    session = new DuplexSession({ now: () => 0, listeners: sessionListeners() });
    session.handle({ type: "response.created", response: { id: "first" } });
    session.handle({ type: "sglang.response.screen", response_id: "first", text: "123456" });
  `);
  const card = () => [...app.run("[ui.screen.hidden, ui.screenText.textContent]")];
  assert.deepEqual(card(), [false, "123456"]);
  app.run('ui.caption.textContent = "Code displayed"');
  app.run('session.handle({ type: "input_audio_buffer.speech_started" })');
  assert.deepEqual(card(), [true, ""]);
  assert.equal(app.run("ui.caption.textContent"), "");
  app.run(`
    session.handle({ type: "input_audio_buffer.speech_stopped" });
    session.played("first", 250, false);
  `);
  assert.deepEqual(card(), [true, ""]);
  app.run(`
    session.handle({ type: "response.created", response: { id: "second" } });
    session.played("first", 500, false);
  `);
  assert.deepEqual(card(), [true, ""]);
  app.run('session.handle({ type: "sglang.response.screen", response_id: "second", text: "OK" })');
  assert.deepEqual(card(), [false, "OK"]);
});

test("the card's copy button copies the blocks alone, not the card's label or the button's own text", async () => {
  const app = createApp({});
  app.run('ui.screenText.textContent = "lsof -i :8080"; ui.screenCopy.textContent = "Copy"; ui.screenCopy.listeners.click();');
  await Promise.resolve();
  assert.deepEqual(app.copied, ["lsof -i :8080"]);
  assert.equal(app.run("ui.screenCopy.textContent"), "Copied");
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

for (const scenario of ["completed tail", "active reply", "native duplex", "played reply"]) {
  test(`user speech interrupts only a completed turn-based playback tail: ${scenario}`, async () => {
    // The server completed its reply while the client's startup buffer still held its last 200 ms.
    const app = createApp({ instructions: "", outputModalities: ["audio"], extension: {}, turnDetection: null }, null, {}, "", true);
    app.run(`
      document.createElement = () => ({ getBoundingClientRect: () => ({ bottom: 0 }) });
      ui.caption.replaceChildren = () => {};
      ui.caption.getBoundingClientRect = () => ({ bottom: 0 });
    `);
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
    }
    if (scenario !== "active reply") {
      socket.receive({ type: "response.done", response: { id: "reply", status: "completed" } });
    }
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
