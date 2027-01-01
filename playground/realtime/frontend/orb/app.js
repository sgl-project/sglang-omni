// Voice page for a /v1/realtime session (native full duplex or turn based), proxied by playground/realtime/app.py.
import { DuplexSession, registerPluginRenderer } from "./session.js";
import { Camera, CameraControl } from "./camera.js";
import { Orb } from "./orb.js";
import { Settings } from "./settings.js";
import { SMPLX_MOTION, SkeletonView } from "./smplx_motion.js";

const JITTER_MS = 300;
const STATUS_POLL_MS = 5000;
const SESSION_CAP_S = window.DEMO_SESSION_CAP_S || null;
// RMS below the floor reads as silence; above it the level rises to 1 at about -14 dBFS.
const LEVEL_FLOOR = 0.008;
const LEVEL_GAIN = 5;
const MIC_TALK_LEVEL = 0.12;
const MODEL_TALK_LEVEL = 0.04;
const CAPTION_FADE_MS = 5000;
// The stop button is offered while the model has been audible this recently.
const INTERRUPT_WINDOW_MS = 1500;
// The server's confirmation of a stop stays on the status line this long.
const STOPPED_HOLD_MS = 2000;
// Speech has gaps between syllables; a mood holds this long after the last loud frame.
const MODEL_HOLD_MS = 700;
const MIC_HOLD_MS = 400;

const ids = ["brandName", "statusPill", "statusText", "transcriptBtn", "traceBtn", "themeBtn", "warning", "selfView", "cameraPreview", "frameCount", "orb", "orbCanvas", "statusLine", "caption", "note", "startBtn", "dock", "cameraBtn", "cameraOn", "cameraOff", "muteBtn", "micOn", "micOff", "interruptBtn", "endBtn", "hint", "sheet", "sheetClose", "transcript", "settingsBtn", "settingsPanel", "settingsClose", "settingsForm", "settingsLocked", "presetRow", "setPreset", "setPrompt", "voiceRow", "setVoice", "voicePreview", "voiceInfo", "voiceFile", "voiceNameRow", "setVoiceName", "outputRow", "setOutput", "setMic", "turnRow", "setTurnType", "silenceRow", "setSilence", "eagernessRow", "setEagerness", "setThreshold", "thresholdHint", "setMinSpeech", "minSpeechHint", "advanced", "greedyRow", "setGreedy", "samplingFields", "sliceRow", "setSlices", "stackRow", "setStack", "stackHint", "settingsReset", "skeletonView"];
const ui = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
const skeleton = new SkeletonView(ui.skeletonView);
registerPluginRenderer(SMPLX_MOTION, (event) => skeleton.push(event));

function wsUrl() {
  const base = window.DEMO_WS_URL || "";
  const token = new URLSearchParams(location.search).get("token");
  if (!token) return base;
  return `${base}${base.includes("?") ? "&" : "?"}token=${encodeURIComponent(token)}`;
}

const CLOSE_MESSAGES = {
  4401: "This demo needs an access link with a token.",
  4408: "The session time limit was reached. Thanks for trying the demo!",
  4429: "Someone else is talking to the model right now, please try again in a minute.",
};

let socket = null;
let session = null;
// The most recent session, kept after it closes so its trace can still be downloaded.
let lastSession = null;
let connecting = false;
let startingMic = false;
let micGeneration = 0;
let captureContext = null;
let captureStream = null;
let captureNode = null;
let micAnalyser = null;
let playbackContext = null;
let playbackNode = null;
let playbackGeneration = 0;
let playbackAnalyser = null;
let playbackRate = 24000;
let lastResponseId = null;
let playbackControlSequence = 0;
let eventChain = Promise.resolve();
let remoteBusy = false;
let serverUp = null;
let sessionStart = null;
let muted = false;
let mutedResponse = false;
// When the stop button was pressed; the mute lasts until the user speaks after it.
let mutedAt = -Infinity;
// When a microphone frame last carried speech, from the capture worklet's own level.
let lastInputSpeechAt = -Infinity;
// A response is open but has not produced audio yet.
let awaitingAudio = false;
// The open response has not produced text yet.
let awaitingText = false;
// When the server last confirmed a stop with a cancelled response.done.
let stoppedAt = -Infinity;
let lastSpokeAt = 0;
let lastModelLoudAt = -Infinity;
let lastMicLoudAt = -Infinity;
let warnTimer = null;
// The camera is offered only when the server declares image input in
// session.updated; window.DEMO_CAMERA = false hides it even then.
const OFFER_CAMERA = window.DEMO_CAMERA !== false;
const camera = new CameraControl(new Camera(ui.cameraPreview), ui);
const orb = new Orb(ui.orbCanvas);
// /v1/realtime/capabilities next to the WebSocket endpoint, unless config.js names it.
const capabilitiesUrl = window.DEMO_CAPABILITIES_URL || (window.DEMO_WS_URL || "").replace(/^ws/, "http").replace(/\/v1\/realtime.*$/, "/v1/realtime/capabilities");
const settings = new Settings(ui, { capabilitiesUrl, defaultInstructions: window.DEMO_INSTRUCTIONS || "", editableInstructions: window.DEMO_EDITABLE_INSTRUCTIONS !== false });
const darkQuery = matchMedia("(prefers-color-scheme: dark)");

if (window.DEMO_NOTE) ui.note.textContent = window.DEMO_NOTE;

function isOpen() {
  return Boolean(socket) && socket.readyState === WebSocket.OPEN;
}

function isReady() {
  return Boolean(session) && session.state === "ready" && isOpen();
}

function inCall() {
  return isOpen() || connecting;
}

function isDark() {
  const forced = document.documentElement.dataset.theme;
  return forced ? forced === "dark" : darkQuery.matches;
}

function warn(message, sticky = false) {
  clearTimeout(warnTimer);
  ui.warning.textContent = message;
  ui.warning.hidden = !message;
  if (message && !sticky) warnTimer = setTimeout(() => { ui.warning.hidden = true; }, 7000);
}

function setButtons() {
  const call = inCall();
  ui.startBtn.hidden = call;
  ui.dock.hidden = !call;
  ui.note.hidden = call;
  ui.caption.hidden = !call;
  ui.startBtn.disabled = remoteBusy || serverUp === false;
  ui.orb.setAttribute("aria-label", call ? "Show transcript" : "Start conversation");
  ui.muteBtn.disabled = !captureStream;
  ui.muteBtn.setAttribute("aria-pressed", String(muted));
  ui.muteBtn.setAttribute("aria-label", muted ? "Unmute microphone" : "Mute microphone");
  ui.muteBtn.title = muted ? "Unmute microphone" : "Mute microphone";
  // note (wenyao): hidden is an HTML property that SVG elements do not reflect, so the icons toggle the attribute.
  ui.micOn.toggleAttribute("hidden", muted);
  ui.micOff.toggleAttribute("hidden", !muted);
  // Note (ruoyu): The button stops the reply on the server only where the grant says so; elsewhere it mutes playback and the model keeps talking.
  const stopLabel = session && session.cancellable ? "Stop the current answer" : "Mute the current answer here (the model keeps talking)";
  ui.interruptBtn.title = stopLabel;
  ui.interruptBtn.setAttribute("aria-label", stopLabel);
  camera.render(OFFER_CAMERA && Boolean(session && session.imageGranted && isReady()));
  settings.lock(call);
}

// Level (0..1) from an analyser's current time-domain window.
const levelBuffer = new Float32Array(2048);
function levelOf(analyser) {
  if (!analyser) return 0;
  const samples = levelBuffer.subarray(0, analyser.fftSize);
  analyser.getFloatTimeDomainData(samples);
  let energy = 0;
  for (let index = 0; index < samples.length; index += 1) energy += samples[index] * samples[index];
  return levelOfRms(Math.sqrt(energy / samples.length));
}

function levelOfRms(rms) {
  return Math.min(1, Math.max(0, (rms - LEVEL_FLOOR) * LEVEL_GAIN) ** 0.7);
}

function spokeSinceMute(activeSession) {
  return activeSession.turnBased ? activeSession.lastSpeechStartedAt > mutedAt : lastInputSpeechAt > mutedAt;
}

// What the orb and the status line show, derived every frame.
function mood(micLevel, modelLevel, now) {
  if (session && session.state === "error") return { mood: "error", level: 0, line: "Something went wrong" };
  if (connecting || (isOpen() && !isReady())) return { mood: "thinking", level: 0, line: "Connecting…" };
  if (!isOpen()) {
    if (serverUp === false) return { mood: "idle", level: 0, line: "The demo is offline right now" };
    if (remoteBusy) return { mood: "idle", level: 0, line: "Someone else is talking to it, try again soon" };
    return { mood: "idle", level: 0, line: "" };
  }
  if (session.stopPending) return { mood: "thinking", level: 0, line: "Stopping…" };
  if (now - stoppedAt < STOPPED_HOLD_MS) return { mood: "listening", level: micLevel, line: "Stopped" };
  // Nothing of the model is heard while the stop button's mute lasts, so the line says what lifts it.
  if (mutedResponse && !spokeSinceMute(session)) return { mood: "listening", level: micLevel, line: "Muted until you speak" };
  if (session.turnBased) return turnMood(micLevel, modelLevel, now);
  if (now - lastModelLoudAt < MODEL_HOLD_MS) return { mood: "speaking", level: modelLevel, line: "" };
  if (muted) return { mood: "idle", level: 0, line: "Microphone muted" };
  if (!captureStream) return { mood: "idle", level: 0, line: startingMic ? "Allow the microphone to start" : "Microphone off" };
  if (now - lastMicLoudAt < MIC_HOLD_MS) return { mood: "user", level: micLevel, line: "Listening" };
  if (session.responseOpen && awaitingAudio && awaitingText) return { mood: "thinking", level: 0, line: "Thinking…" };
  return { mood: "listening", level: micLevel, line: "Listening" };
}

// Turn-based servers announce the user's speech and the reply, so the orb follows those events;
// the output level only covers the tail still playing after response.done.
function turnMood(micLevel, modelLevel, now) {
  if (session.userSpeaking) return { mood: "user", level: micLevel, line: "Listening" };
  if (session.responseOpen && awaitingAudio && awaitingText) return { mood: "thinking", level: 0, line: "Thinking…" };
  if (session.responseOpen || now - lastModelLoudAt < MODEL_HOLD_MS) return { mood: "speaking", level: modelLevel, line: "" };
  if (muted) return { mood: "idle", level: 0, line: "Microphone muted" };
  if (!captureStream) return { mood: "idle", level: 0, line: startingMic ? "Allow the microphone to start" : "Microphone off" };
  return { mood: "listening", level: micLevel, line: "Listening" };
}

function render(now) {
  const micLevel = muted ? 0 : levelOf(micAnalyser);
  const modelLevel = levelOf(playbackAnalyser);
  if (modelLevel > MODEL_TALK_LEVEL) lastModelLoudAt = now;
  if (micLevel > MIC_TALK_LEVEL) lastMicLoudAt = now;
  const state = mood(micLevel, modelLevel, now);
  if (state.mood === "speaking") lastSpokeAt = now;
  orb.frame(now, state.level, state.mood);
  skeleton.draw();
  if (!ui.skeletonView.hidden && !ui.orb.hidden) ui.orb.hidden = true;
  if (ui.statusLine.textContent !== state.line) ui.statusLine.textContent = state.line;
  ui.caption.dataset.fade = String(!(session && session.responseOpen) && now - lastSpokeAt > CAPTION_FADE_MS);
  requestAnimationFrame(render);
}

function tick() {
  const audible = performance.now() - lastModelLoudAt <= INTERRUPT_WINDOW_MS;
  // A server stop is offered for the whole reply; a local mute only while there is something to hear.
  const stoppable = Boolean(session) && session.cancellable && session.responseOpen;
  ui.interruptBtn.disabled = mutedResponse || !isOpen() || !(audible || stoppable);
  let label;
  let pill;
  if (isOpen() && sessionStart !== null) {
    const elapsedSeconds = Math.floor((performance.now() - sessionStart) / 1000);
    const shownSeconds = SESSION_CAP_S === null ? elapsedSeconds : Math.max(0, SESSION_CAP_S - elapsedSeconds);
    label = `${Math.floor(shownSeconds / 60)}:${String(shownSeconds % 60).padStart(2, "0")}`;
    pill = "live";
    if (SESSION_CAP_S !== null && shownSeconds === 0) {
      sessionStart = null;
      closeNow().catch((error) => warn(error.message));
      warn("Session time limit reached. Start a new conversation to continue.");
    }
  } else if (inCall()) {
    label = "connecting";
    pill = "connecting";
  } else if (serverUp === null) {
    label = "checking…";
    pill = "idle";
  } else if (serverUp === false) {
    label = "offline";
    pill = "error";
  } else if (remoteBusy) {
    label = "busy";
    pill = "busy";
  } else {
    label = "available";
    pill = "idle";
  }
  ui.statusText.textContent = label;
  ui.statusPill.dataset.state = pill;
  ui.hint.textContent = isOpen() && sessionStart !== null ? "Just talk. Interrupt it any time by speaking." : "";
}

async function pollStatus() {
  if (!window.DEMO_STATUS_URL) {
    serverUp = true;
    return;
  }
  try {
    const response = await fetch(window.DEMO_STATUS_URL, { cache: "no-store" });
    const body = await response.json();
    serverUp = Boolean(body.ok);
    remoteBusy = Boolean(body.busy) && !isOpen();
  } catch {
    serverUp = false;
  }
  setButtons();
}

function renderTranscript() {
  const text = session ? session.transcript : "";
  const paragraphs = text.split("\n").filter((line) => line.trim());
  // Audio-only models never send text; the transcript control appears with the first words.
  ui.transcriptBtn.hidden = !paragraphs.length;
  if (!paragraphs.length) {
    ui.transcript.innerHTML = '<p class="empty">What the model says will appear here.</p>';
    ui.caption.textContent = "";
    return;
  }
  ui.transcript.replaceChildren(...paragraphs.map((line) => {
    const paragraph = document.createElement("p");
    paragraph.textContent = line;
    return paragraph;
  }));
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
  // The caption follows the answer being spoken, or the last one once it ends.
  ui.caption.textContent = paragraphs.at(-1);
  // note (ratish): A native call can be one paragraph, so its caption follows the end; turn-based text arrives ahead of its voice.
  ui.caption.dataset.follow = String(!session.turnBased);
  ui.caption.scrollTop = session.turnBased ? 0 : ui.caption.scrollHeight;
}

function renderFrames() {
  if (!session) return;
  const { sent, accepted, rejected } = session.frameStats;
  ui.frameCount.textContent = `${accepted}/${sent} frames${rejected ? ` · ${rejected} rejected` : ""}`;
}

function setSheet(open) {
  ui.sheet.dataset.open = String(open);
  ui.transcriptBtn.setAttribute("aria-expanded", String(open));
}

async function startCamera() {
  if (!session || !session.imageGranted) return;
  const activeSession = session;
  const started = camera.start(activeSession, () => session === activeSession && isReady());
  setButtons();
  try {
    if (await started) renderFrames();
  } finally {
    setButtons();
  }
}

function stopCamera() {
  camera.stop();
  setButtons();
}

async function ensurePlayback(rate) {
  if (playbackContext && playbackRate === rate) {
    await playbackContext.resume();
    return;
  }
  if (playbackNode) playbackNode.port.onmessage = null;
  if (playbackContext) await playbackContext.close().catch(() => {});
  playbackRate = rate;
  playbackContext = new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
  await playbackContext.audioWorklet.addModule("worklet.js");
  playbackNode = new AudioWorkletNode(playbackContext, "playback-processor", {
    outputChannelCount: [1],
    processorOptions: { initialSamples: Math.max(1, Math.round(playbackContext.sampleRate * JITTER_MS / 1000)) },
  });
  playbackNode.connect(playbackContext.destination);
  // A side tap for the orb; it measures exactly what reaches the speaker.
  playbackAnalyser = playbackContext.createAnalyser();
  playbackAnalyser.fftSize = 2048;
  playbackNode.connect(playbackAnalyser);
  await playbackContext.resume();
}

// Sub-second streaming units stall on every network hiccup, so they get a deeper adaptive jitter buffer.
const STREAMING_UNIT_MS = 500;
const NATIVE_PLAYBACK = { jitterMs: JITTER_MS, maxJitterMs: JITTER_MS, maxMs: 2500, keepMs: 1500, catchUp: { slow: 0.2, fast: 0.7, skip: 1.5, slowRate: 1.12, fastRate: 1.25 } };
const STREAMING_PLAYBACK = { jitterMs: 400, maxJitterMs: 900, maxMs: 3500, keepMs: 2200, catchUp: { slow: 0.5, fast: 1.0, skip: 2.0, slowRate: 1.06, fastRate: 1.12 } };
// MiniCPM-o 5.5 starts with most of one 1 s unit buffered, adapts upward on underruns,
// and keeps long replies intact unless a low-latency skip policy is explicitly configured.
const MINICPMO55_NATIVE_PLAYBACK = { jitterMs: 900, maxJitterMs: 3000, maxMs: 60000, keepMs: 45000, catchUp: { slow: 0.2, fast: 0.7, skip: null, slowRate: 1.12, fastRate: 1.25 } };
const MINICPMO55_STREAMING_PLAYBACK = { jitterMs: 400, maxJitterMs: 900, maxMs: 60000, keepMs: 45000, catchUp: { slow: 0.5, fast: 1.0, skip: null, slowRate: 1.06, fastRate: 1.12 } };

function usesMiniCPMO55Playback() {
  const model = String((settings.capabilities && settings.capabilities.model) || "").toLowerCase();
  return model.includes("minicpm-o-5_5") || model.includes("minicpm-o-5.5");
}

function configurePlayback(unitMs, turnBased, controlPlayback) {
  if (!playbackNode) return;
  const samples = (ms) => Math.round((playbackContext.sampleRate * ms) / 1000);
  const nativeUnitSamples = Number.isFinite(unitMs) && unitMs > 0 ? samples(unitMs) : 0;
  const miniCPMO55 = !turnBased && usesMiniCPMO55Playback();
  const profile = nativeUnitSamples > 0 && unitMs < STREAMING_UNIT_MS
    ? miniCPMO55 ? MINICPMO55_STREAMING_PLAYBACK : STREAMING_PLAYBACK
    : miniCPMO55 ? MINICPMO55_NATIVE_PLAYBACK : NATIVE_PLAYBACK;
  const { jitterMs, maxJitterMs, maxMs, keepMs, catchUp } = profile;
  playbackNode.port.postMessage({ type: "config", initialSamples: samples(jitterMs), maxJitterSamples: samples(maxJitterMs), maxSamples: samples(maxMs), keepSamples: samples(keepMs), catchUp, nativeUnitSamples, turnBased, controlPlayback });
}

function resetPlayback() {
  if (playbackNode) playbackNode.port.postMessage({ type: "reset", generation: ++playbackGeneration });
}

function forwardPlaybackControl(activeSession, { command, responseId, eventId, receivedAtMs }) {
  if (!playbackNode) return;
  const controlId = eventId || `local-${++playbackControlSequence}`;
  const forwardedAtMs = performance.now();
  activeSession.record("local", {
    type: "playback.control.received",
    control_id: controlId,
    command,
    response_id: responseId,
    received_time_ms: receivedAtMs,
    forwarded_time_ms: forwardedAtMs,
  });
  playbackNode.port.postMessage({ type: command, responseId, controlId, receivedAtMs, forwardedAtMs });
}

function pcm16ToFloat(bytes, sourceRate, targetRate) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const source = new Float32Array(bytes.byteLength >> 1);
  for (let index = 0; index < source.length; index += 1) source[index] = view.getInt16(index * 2, true) / 32768;
  if (targetRate === sourceRate || source.length < 2) return source;
  const target = new Float32Array(Math.max(1, Math.round(source.length * targetRate / sourceRate)));
  const ratio = sourceRate / targetRate;
  for (let index = 0; index < target.length; index += 1) {
    const position = Math.min(index * ratio, source.length - 1);
    const left = Math.floor(position);
    const right = Math.min(left + 1, source.length - 1);
    const weight = position - left;
    target[index] = source[left] * (1 - weight) + source[right] * weight;
  }
  return target;
}

function sessionListeners(activeSession) {
  let boundPlaybackNode = null;
  let afterPause = false;
  let skippedMs = 0;
  const canPresent = () =>
    session === activeSession &&
    isOpen() &&
    (!activeSession.controlledPlayback ||
      activeSession.state === "ready" ||
      activeSession.state === "ending");
  return {
    state: (state) => {
      if (session !== activeSession) return;
      if (activeSession.controlledPlayback && ["closing", "closed", "error"].includes(state)) {
        resetPlayback();
        stopCamera();
        const cleanup = stopInput();
        setButtons();
        return cleanup;
      }
      if (state !== "ready") stopCamera();
      if (state === "closed" || state === "error") stopInput();
      setButtons();
    },
    granted: async () => {
      if (session !== activeSession || !isReady()) return;
      sessionStart = performance.now();
      await ensurePlayback(activeSession.outputRate);
      if (session !== activeSession || !isReady()) return;
      const node = playbackNode;
      if (node !== boundPlaybackNode) {
        boundPlaybackNode = node;
        const generation = ++playbackGeneration;
        node.port.onmessage = ({ data }) => {
          if (session !== activeSession || playbackNode !== node || generation !== playbackGeneration || data.generation !== generation) return;
          if (data.type === "control.applied") {
            activeSession.record("local", {
              type: "playback.control.applied",
              control_id: data.controlId,
              command: data.command,
              response_id: data.responseId,
              received_time_ms: data.receivedAtMs,
              forwarded_time_ms: data.forwardedAtMs,
              acknowledged_time_ms: performance.now(),
              accepted: data.accepted,
              worklet_frame: data.workletFrame,
              worklet_time_s: data.workletTimeS,
              paused: data.paused,
            });
            return;
          }
          if (data.type !== "status") return;
          const { droppedMs, rate, queueMs, targetMs, playedMs, pushedMs, buffering, underruns, outputRms, responseOpen } = data;
          skeleton.voiceAt(skippedMs + pushedMs - queueMs, !buffering);
          activeSession.record("local", { type: "playback.status", generation, droppedMs, rate, queueMs, targetMs, playedMs, buffering, underruns, outputRms, responseOpen, paused: data.paused });
        };
        node.port.postMessage({ type: "reset", generation });
        configurePlayback(activeSession.unitMs, activeSession.turnBased, activeSession.controlledPlayback);
      }
      setButtons();
      // One tap starts everything: the microphone follows the grant.
      startMic().catch((error) => warn(`Microphone: ${error.message}`, true));
    },
    audio: ({ bytes, responseId }) => {
      if (!canPresent() || !playbackNode) return;
      awaitingAudio = false;
      const samples = pcm16ToFloat(bytes, activeSession.outputRate, playbackContext.sampleRate);
      if (!activeSession.controlledPlayback && mutedResponse) {
        // Note (ruoyu): A new response id is no proof of a new answer, a stopped model can continue the old one under it; only the user's next utterance lifts the mute, the server's speech_started where it has turn detection, the microphone's own level on a native model.
        if (!spokeSinceMute(activeSession)) {
          skippedMs += (samples.length / playbackContext.sampleRate) * 1000;
          return;
        }
        mutedResponse = false;
      }
      playbackNode.port.postMessage({ type: "push", samples, responseId }, [samples.buffer]);
    },
    playbackControl: ({ command, responseId, eventId, receivedAtMs }) => {
      if (canPresent()) forwardPlaybackControl(activeSession, { command, responseId, eventId, receivedAtMs });
    },
    response: ({ open, id, status, reason, stopConfirmed }) => {
      if (!canPresent()) return;
      // Only the server's cancelled response.done confirms a stop.
      if (stopConfirmed) stoppedAt = performance.now();
      awaitingAudio = open;
      awaitingText = open;
      setButtons();
      if (playbackNode) {
        if (open && !activeSession.controlledPlayback && activeSession.turnBased && lastResponseId !== null) {
          // Turn-based legacy playback drops the previous reply before replacement.
          playbackNode.port.postMessage({ type: "cancel", responseId: lastResponseId });
        }
        if (open) playbackNode.port.postMessage({ type: "open", responseId: id });
        else if (status === "cancelled") playbackNode.port.postMessage({ type: "cancel", responseId: id });
        else playbackNode.port.postMessage({ type: "flush", responseId: id });
        if (open) lastResponseId = id;
      }
      if (!usesMiniCPMO55Playback()) {
        // A new answer means whatever is still queued belongs to the previous one.
        // note (Haoling Pu): After a response that ended on a pause the model's audio goes on in the next one, so what is queued still plays.
        if (open && playbackNode && !activeSession.turnBased && !afterPause) playbackNode.port.postMessage({ type: "trim", keepSamples: Math.round(playbackContext.sampleRate * 0.5) });
        afterPause = !open && status === "completed" && reason === "pause";
      } else {
        // A native MiniCPM-o 5.5 reply keeps its queued audio across a new response: only an explicit stop or cancel clears it.
      }
      renderTranscript();
    },
    text: () => {
      awaitingText = false;
      renderTranscript();
    },
    unit: (unit) => {
      // The model stopped talking (a unit without audio): what is still queued was
      // generated before that decision, keep at most one unit of it.
      if (!usesMiniCPMO55Playback() && canPresent() && unit && unit.decision === "listen" && playbackNode) playbackNode.port.postMessage({ type: "trim", keepSamples: Math.round(playbackContext.sampleRate * 1.0) });
    },
    drained: () => {},
    image: () => setButtons(),
    frame: renderFrames,
    warning: (message) => warn(message),
    // A failure ends the call, so its reason stays up until the next call.
    failed: (message) => warn(message, true),
  };
}

async function connect() {
  if (connecting || isOpen()) return;
  if (!window.DEMO_WS_URL) throw new Error("This page is not configured with a server address.");
  lastResponseId = null;
  connecting = true;
  await stopInput();
  stopCamera();
  sessionStart = null;
  muted = false;
  mutedResponse = false;
  mutedAt = -Infinity;
  stoppedAt = -Infinity;
  session = null;
  skeleton.reset();
  ui.skeletonView.hidden = true;
  ui.orb.hidden = false;
  renderTranscript();
  warn("");
  resetPlayback();
  setButtons();
  let activeSocket = null;
  try {
    await eventChain;
    // Open playback inside the click so Chrome's autoplay policy lets it run.
    await ensurePlayback(playbackRate);
    activeSocket = new WebSocket(wsUrl());
    socket = activeSocket;
    const options = settings.sessionOptions();
    const activeSession = new DuplexSession({
      transport: (event) => activeSocket.send(JSON.stringify(event)),
      now: () => performance.now(),
      outputModalities: options.outputModalities,
      instructions: options.instructions,
      extension: options.extension,
      turnDetection: options.turnDetection,
      tentativePlayback: window.DEMO_TENTATIVE_PLAYBACK === true,
    });
    activeSession.listeners = sessionListeners(activeSession);
    session = activeSession;
    lastSession = activeSession;
    ui.traceBtn.hidden = false;
    eventChain = Promise.resolve();
    activeSocket.addEventListener("open", () => {
      if (socket !== activeSocket) return;
      connecting = false;
      remoteBusy = false;
      setButtons();
    });
    activeSocket.addEventListener("message", (message) => {
      const receivedAtMs = performance.now();
      eventChain = eventChain.then(async () => {
        if (socket !== activeSocket) return;
        await activeSession.handle(JSON.parse(message.data), receivedAtMs);
      }).catch((error) => warn(`Server event: ${error.message}`));
    });
    activeSocket.addEventListener("error", () => {
      if (socket !== activeSocket) return;
      warn("Could not reach the demo server. It may be offline; please try again later.", true);
    });
    activeSocket.addEventListener("close", async (event) => {
      if (socket !== activeSocket) return;
      connecting = false;
      socket = null;
      lastResponseId = null;
      resetPlayback();
      stopCamera();
      await stopInput();
      if (CLOSE_MESSAGES[event.code]) warn(CLOSE_MESSAGES[event.code], true);
      if (event.code === 4429) remoteBusy = true;
      setButtons();
      pollStatus();
    });
  } catch (error) {
    connecting = false;
    if (activeSocket && activeSocket.readyState < WebSocket.CLOSING) activeSocket.close();
    socket = null;
    warn(error.message, true);
    setButtons();
  }
}

function feedInput(frame) {
  if (!isReady()) return;
  // Muting sends silence rather than stopping, so the unit clock and camera frames keep going.
  if (muted) frame.fill(0);
  session.pushInput(frame);
}

async function startMic() {
  if (startingMic || captureStream || !isReady()) return;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error("Microphone capture needs Chrome on an HTTPS page.");
  startingMic = true;
  const generation = micGeneration;
  const activeSocket = socket;
  setButtons();
  let pendingStream = null;
  let pendingContext = null;
  const stale = () => generation !== micGeneration || socket !== activeSocket || !isReady();
  try {
    pendingStream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true, ...settings.micConstraint() }, video: false });
    // Device names are only visible once the microphone permission is granted.
    settings.refreshDevices().catch(() => {});
    if (stale()) throw new Error("the session changed while the microphone permission was pending");
    pendingContext = new AudioContext({ latencyHint: "interactive" });
    await pendingContext.audioWorklet.addModule("worklet.js");
    if (stale()) throw new Error("the session changed while the microphone was starting");
    const source = pendingContext.createMediaStreamSource(pendingStream);
    const pendingNode = new AudioWorkletNode(pendingContext, "capture-processor", {
      processorOptions: { sourceRate: pendingContext.sampleRate, targetRate: session.inputRate, frameSamples: session.packetSamples },
    });
    const silent = pendingContext.createGain();
    silent.gain.value = 0;
    source.connect(pendingNode).connect(silent).connect(pendingContext.destination);
    const analyser = pendingContext.createAnalyser();
    analyser.fftSize = 2048;
    source.connect(analyser);
    await pendingContext.resume();
    if (stale()) throw new Error("the session changed while the microphone was starting");
    captureStream = pendingStream;
    captureContext = pendingContext;
    captureNode = pendingNode;
    micAnalyser = analyser;
    pendingStream = null;
    pendingContext = null;
    pendingNode.port.onmessage = ({ data }) => {
      if (data.type !== "frame" || captureNode !== pendingNode) return;
      if (!muted && levelOfRms(data.rms) > MIC_TALK_LEVEL) lastInputSpeechAt = performance.now();
      feedInput(new Int16Array(data.frame));
    };
  } finally {
    if (pendingStream) pendingStream.getTracks().forEach((track) => track.stop());
    if (pendingContext) await pendingContext.close().catch(() => {});
    startingMic = false;
    setButtons();
  }
}

async function stopInput() {
  micGeneration += 1;
  // Frames ride on the microphone clock; drop any grab still in flight.
  camera.dropGrab();
  const stream = captureStream;
  const context = captureContext;
  if (stream) stream.getTracks().forEach((track) => track.stop());
  captureStream = null;
  captureNode = null;
  micAnalyser = null;
  captureContext = null;
  if (context) await context.close().catch(() => {});
  setButtons();
}

async function closeNow() {
  const activeSession = session;
  const activeSocket = socket;
  if (activeSession && isOpen() && activeSession.controlledPlayback) {
    await activeSession.close();
  } else {
    await stopInput();
    if (session !== activeSession || socket !== activeSocket) return;
    stopCamera();
    if (playbackNode) {
      if (activeSession && activeSession.controlledPlayback) resetPlayback();
      else playbackNode.port.postMessage({ type: "clear" });
    }
    if (
      activeSession &&
      activeSocket &&
      activeSocket.readyState === WebSocket.OPEN
    ) activeSession.close();
    else if (activeSocket) activeSocket.close();
  }
  setButtons();
}

function interrupt() {
  if (session && session.controlledPlayback) {
    const responseId = session.responseId || lastResponseId;
    if (responseId) {
      forwardPlaybackControl(session, {
        command: "stop",
        responseId,
        receivedAtMs: performance.now(),
      });
    }
    if (session) session.cancelReply();
    setButtons();
    return;
  }
  mutedResponse = true;
  mutedAt = performance.now();
  if (session) session.cancelReply();
  if (playbackNode) playbackNode.port.postMessage({ type: "clear" });
  setButtons();
}

const start = () => connect().catch((error) => warn(error.message, true));
ui.startBtn.addEventListener("click", start);
ui.orb.addEventListener("click", () => {
  if (inCall()) setSheet(!ui.transcriptBtn.hidden && ui.sheet.dataset.open !== "true");
  else if (!ui.startBtn.disabled) start();
});
ui.muteBtn.addEventListener("click", () => {
  muted = !muted;
  setButtons();
});
ui.cameraBtn.addEventListener("click", () => (camera.active ? stopCamera() : startCamera().catch((error) => warn(`Camera: ${error.message}`))));
ui.interruptBtn.addEventListener("click", interrupt);
ui.endBtn.addEventListener("click", () => closeNow().catch((error) => warn(error.message)));
ui.transcriptBtn.addEventListener("click", () => setSheet(ui.sheet.dataset.open !== "true"));
ui.sheetClose.addEventListener("click", () => setSheet(false));
ui.themeBtn.addEventListener("click", () => {
  const next = isDark() ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch {}
});
function setPanel(open) {
  ui.settingsPanel.dataset.open = String(open);
  ui.settingsBtn.setAttribute("aria-expanded", String(open));
  if (open) setSheet(false);
}
ui.settingsBtn.addEventListener("click", () => setPanel(ui.settingsPanel.dataset.open !== "true"));
ui.settingsClose.addEventListener("click", () => setPanel(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    setSheet(false);
    setPanel(false);
  }
});
try {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch {}
window.addEventListener("beforeunload", () => { if (session && isOpen()) session.close(); });
setInterval(tick, 250);
setInterval(pollStatus, STATUS_POLL_MS);
pollStatus();
setButtons();
tick();
requestAnimationFrame(render);
settings.init().then(() => {
  const model = (window.DEMO_MODEL_NAME || settings.capabilities?.model || "").split("/").pop();
  if (model) {
    ui.brandName.textContent = model;
    document.title = `${model} Live`;
  }
}).catch((error) => warn(`Settings: ${error.message}`));

ui.traceBtn.addEventListener("click", () => {
  if (!lastSession) return;
  const blob = new Blob([lastSession.exportTrace()], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `duplex-trace-${lastSession.sessionId || "session"}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
});
