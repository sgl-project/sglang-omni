// Voice page for a /v1/realtime session (native full duplex or turn based), proxied by playground/realtime/app.py.
import { DuplexSession, drawsPluginFormat, registerPluginRenderer } from "./session.js";
import { Camera, CameraControl } from "./camera.js";
import { ReplyMediaGate } from "./reply_media_gate.js";
import { SMPLH_FLAME_MOTION, MotionView, smplhFlameMotionRenderer } from "./smplh_flame_motion.js";
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "./video_frame.js";
import { Orb } from "./orb.js";
import { Settings } from "./settings.js";
import { Tasks, clock } from "./tasks.js";

const JITTER_MS = 300;
const STATUS_POLL_MS = 5000;
const SESSION_CAP_S = window.DEMO_SESSION_CAP_S || null;
// RMS below the floor reads as silence; above it the level rises to 1 at about -14 dBFS.
const LEVEL_FLOOR = 0.008;
const LEVEL_GAIN = 5;
const MIC_TALK_LEVEL = 0.12;
const MODEL_TALK_LEVEL = 0.04;
const CAPTION_FADE_MS = 5000;
const COPY_LABEL_MS = 1500;
// Output quieter than this counts as silence when deciding to end a local interrupt.
const QUIET_RMS = 0.01;
const UNMUTE_QUIET_MS = 400;
// The stop button is offered while the model has been audible this recently.
const INTERRUPT_WINDOW_MS = 1500;
// Speech has gaps between syllables; a mood holds this long after the last loud frame.
const MODEL_HOLD_MS = 700;
const MIC_HOLD_MS = 400;

const ids = ["brandName", "statusPill", "statusText", "transcriptBtn", "traceBtn", "themeBtn", "warning", "selfView", "cameraPreview", "orb", "orbCanvas", "statusLine", "caption", "taskList", "taskRow", "screen", "screenSource", "screenText", "screenCopy", "note", "startBtn", "dock", "cameraBtn", "cameraOn", "cameraOff", "muteBtn", "micOn", "micOff", "interruptBtn", "endBtn", "hint", "sheet", "sheetClose", "transcript", "settingsBtn", "settingsPanel", "settingsClose", "settingsForm", "settingsLocked", "presetRow", "setPreset", "setPrompt", "voiceRow", "setVoice", "voicePreview", "voiceInfo", "voiceFile", "voiceNameRow", "setVoiceName", "outputRow", "setOutput", "setMic", "turnRow", "setTurnType", "silenceRow", "setSilence", "eagernessRow", "setEagerness", "setThreshold", "thresholdHint", "setMinSpeech", "minSpeechHint", "advanced", "greedyRow", "setGreedy", "samplingFields", "sliceRow", "setSlices", "stackRow", "setStack", "stackHint", "settingsReset", "avatarView", "motionView"];
const ui = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));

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
const mediaGate = new ReplyMediaGate({
  post: (message, transfer) => {
    // note (ratish): A reply's first audio reaching the playback is the start of its voice, from which the avatar's frames are timed.
    if (message.type === "push") videoView.voiceStarted(message.responseId);
    if (message.type === "push") motionView.voiceStarted(message.responseId);
    playbackNode.port.postMessage(message, transfer);
  },
  record: (event) => session.record("local", event),
  isPageHidden: () => document.hidden,
});
const videoView = new VideoFrameView(ui.avatarView, { now: () => performance.now(), onReplyShown: (responseId) => mediaGate.shown(responseId) });
registerPluginRenderer(JPEG_FRAME, jpegFrameRenderer(videoView));
const motionView = new MotionView(ui.motionView, { now: () => performance.now(), onReplyShown: (responseId) => mediaGate.shown(responseId) });
registerPluginRenderer(SMPLH_FLAME_MOTION, smplhFlameMotionRenderer(motionView));
let playbackAnalyser = null;
let playbackRate = 24000;
let eventChain = Promise.resolve();
let remoteBusy = false;
let serverUp = null;
let sessionStart = null;
let muted = false;
let mutedResponse = false;
// The card keeps what a task showed until a reply shows something new.
let taskScreen = null;
const taskResults = new Map();
let copyAttempt = 0;
let replyScreen = null;
// Quiet output heard since a local interrupt; enough of it ends the mute.
let mutedQuietMs = 0;
// A response is open but has not produced audio yet.
let awaitingAudio = false;
let lastSpokeAt = 0;
let lastModelLoudAt = -Infinity;
let lastMicLoudAt = -Infinity;
let warnTimer = null;
let sessionNotice = "";
const camera = new CameraControl(new Camera(ui.cameraPreview), ui);
const orb = new Orb(ui.orbCanvas);
const capabilitiesUrl = window.DEMO_CAPABILITIES_URL || (window.DEMO_WS_URL || "").replace(/^ws/, "http").replace(/\/v1\/realtime.*$/, "/v1/realtime/capabilities");
// Note (ruoyu): an empty field is not sent, so a fresh page sends only output_modalities and the profile's prompt and
// turn detection apply; filled fields are kept per deployment model in this browser until Reset to defaults. No text-only
// replies: the captions and conversation.item.truncate follow audio playback, so without audio the caption stays faint
// and a barge-in truncates at 0 ms.
const settings = new Settings(ui, { capabilitiesUrl, defaultInstructions: window.DEMO_INSTRUCTIONS || "", offersTextOnly: false });
const tasks = new Tasks({ list: ui.taskList, template: ui.taskRow, show: showTaskScreen, markEarlier: markTaskEarlier, warn });
// Only a page whose server passes /tasks on to a harness bridge has tasks.
if (window.DEMO_TASKS) tasks.open();
const darkQuery = matchMedia("(prefers-color-scheme: dark)");

// Deployment-specific text comes from config.js, so one page serves any duplex model.
if (window.DEMO_MODEL_NAME) {
  ui.brandName.textContent = window.DEMO_MODEL_NAME;
  document.title = `${window.DEMO_MODEL_NAME} Live`;
}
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
  if (message && !sticky) warnTimer = setTimeout(() => warn(sessionNotice, true), 7000);
}

// A temporary task warning must not erase the reason the call ended.
function showSessionNotice(message) {
  sessionNotice = message;
  warn(message, true);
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
  camera.render(Boolean(session && session.image && isReady()));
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
  const rms = Math.sqrt(energy / samples.length);
  return Math.min(1, Math.max(0, (rms - LEVEL_FLOOR) * LEVEL_GAIN) ** 0.7);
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
  if (session.turnBased) return turnMood(micLevel, modelLevel, now);
  if (now - lastModelLoudAt < MODEL_HOLD_MS) return { mood: "speaking", level: modelLevel, line: "" };
  if (muted) return { mood: "idle", level: 0, line: "Microphone muted" };
  if (!captureStream) return { mood: "idle", level: 0, line: startingMic ? "Allow the microphone to start" : "Microphone off" };
  if (now - lastMicLoudAt < MIC_HOLD_MS) return { mood: "user", level: micLevel, line: "Listening" };
  if (session.responseOpen && awaitingAudio) return { mood: "thinking", level: 0, line: "Thinking…" };
  return { mood: "listening", level: micLevel, line: "Listening" };
}

// Turn-based servers announce the user's speech and the reply, so the orb follows those events;
// the output level only covers the tail still playing after response.done.
function turnMood(micLevel, modelLevel, now) {
  if (session.userSpeaking) return { mood: "user", level: micLevel, line: "Listening" };
  if (session.responseOpen && awaitingAudio) return { mood: "thinking", level: 0, line: "Thinking…" };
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
  videoView.draw();
  if (!ui.avatarView.hidden && !ui.orb.hidden) ui.orb.hidden = true;
  motionView.draw();
  if (!ui.motionView.hidden && !ui.orb.hidden) ui.orb.hidden = true;
  if (ui.statusLine.textContent !== state.line) ui.statusLine.textContent = state.line;
  ui.caption.dataset.fade = String(!(session && session.responseOpen) && now - lastSpokeAt > CAPTION_FADE_MS);
  requestAnimationFrame(render);
}

function tick() {
  ui.interruptBtn.disabled = mutedResponse || !isOpen() || performance.now() - lastModelLoudAt > INTERRUPT_WINDOW_MS;
  let label;
  let pill;
  if (isOpen() && sessionStart !== null) {
    const elapsedSeconds = Math.floor((performance.now() - sessionStart) / 1000);
    const shownSeconds = SESSION_CAP_S === null ? elapsedSeconds : Math.max(0, SESSION_CAP_S - elapsedSeconds);
    label = clock(shownSeconds);
    pill = "live";
    if (SESSION_CAP_S !== null && shownSeconds === 0) {
      sessionStart = null;
      closeNow().catch((error) => warn(error.message));
      showSessionNotice("Session time limit reached. Start a new conversation to continue.");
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
  ui.hint.textContent = tasks.notice || (isOpen() && sessionStart !== null ? "Just talk. Interrupt it any time by speaking." : "");
  tasks.tick();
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
  let text = session ? session.transcript : "";
  // The transcript keeps the text of screen blocks, without the tags around them, when the reply audio skips them.
  if (session && session.skipsScreenBlocks) text = text.replace(/<\/?screen>/gi, "");
  const paragraphs = text.split("\n").filter((line) => line.trim());
  // Audio-only models never send text; the transcript control appears with the first words.
  ui.transcriptBtn.hidden = !paragraphs.length;
  if (!paragraphs.length) {
    ui.transcript.innerHTML = '<p class="empty">What the model says will appear here.</p>';
    ui.caption.textContent = "";
    delete ui.caption.dataset.key;
    renderHeard();
    return;
  }
  ui.transcript.replaceChildren(...paragraphs.map((line) => {
    const paragraph = document.createElement("p");
    paragraph.textContent = line;
    return paragraph;
  }));
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
  renderHeard();
}

// Keep results separate when a single snapshot completes several tasks.
ui.screenSource.addEventListener("change", () => {
  const result = taskResults.get(ui.screenSource.value);
  if (!result) return;
  taskScreen = result;
  renderHeard();
});

function showTaskScreen(text, source) {
  // Display and copy the same code. Leave prose and multiple blocks intact.
  const block = /^```[^`\r\n]*\r?\n([\s\S]*?)\r?\n```[ \t]*(?:\r?\n)?$/.exec(text);
  if (block && !/^[ \t]*```/m.test(block[1])) text = block[1];
  taskScreen = { text, earlier: false, id: source?.id };
  if (source?.id) {
    const previous = taskResults.get(source.id);
    const option = previous?.option || document.createElement("option");
    option.value = source.id;
    const number = previous?.number ?? taskResults.size + 1;
    option.textContent = `${number} · ${source.title || "Task"}`;
    taskResults.set(source.id, { ...taskScreen, number, option });
    ui.screenSource.replaceChildren(...Array.from(taskResults.values(), (result) => result.option));
  }
  renderHeard();
}

function markTaskEarlier() {
  const changed = taskScreen && !taskScreen.earlier;
  for (const result of taskResults.values()) result.earlier = true;
  if (!changed) return;
  taskScreen.earlier = true;
  renderHeard();
}

// The caption shows the latest reply, the part already heard set apart from the rest; a cut reply keeps only the heard part.
// The screen shows the blocks a played progress point has passed, so it follows playback too. An earlier reply's blocks stay for follow-up questions, dimmed so that a newer reply without blocks never seems to own them.
function renderHeard() {
  let screen = session ? session.screen : { text: "", earlier: false };
  if (screen.earlier || !screen.text) replyScreen = null;
  if (screen.text && !screen.earlier && (screen.text !== replyScreen?.text || session.lastReplyId !== replyScreen?.id)) {
    replyScreen = { text: screen.text, id: session.lastReplyId };
    taskScreen = null;
  }
  if (taskScreen) screen = taskScreen;
  ui.screen.hidden = !screen.text;
  ui.screen.dataset.earlier = String(screen.earlier);
  ui.screenSource.hidden = !taskScreen?.id;
  const source = taskScreen?.id || "";
  if (source && ui.screenSource.value !== source) ui.screenSource.value = source;
  if (ui.screenText.textContent !== screen.text || ui.screen.dataset.source !== source) {
    ui.screen.dataset.source = source;
    ui.screenText.textContent = screen.text;
    ui.screenText.scrollTop = 0;
    ++copyAttempt;
    ui.screenCopy.textContent = "Copy";
  }
  const id = session && session.lastReplyId;
  const reply = id && session.reply(id);
  if (!reply || !reply.text) return;
  const parts = session.captionParts(id);
  const key = `${id}:${parts.heard.length}:${parts.pending.length}`;
  if (ui.caption.dataset.key === key) return;
  const sameReply = (ui.caption.dataset.key || "").startsWith(`${id}:`);
  ui.caption.dataset.key = key;
  const heard = document.createElement("span");
  heard.className = "heard";
  heard.textContent = parts.heard;
  const pending = document.createElement("span");
  pending.className = "pending";
  pending.textContent = parts.pending;
  ui.caption.replaceChildren(heard, pending);
  // Before the server reports progress the whole reply counts as heard, so the caption stays at its start, where playback starts.
  const lineHeight = parseFloat(getComputedStyle(ui.caption).lineHeight);
  let heardBottom;
  if (reply.progress.length || reply.keptEnd !== null) {
    heardBottom = heard.getBoundingClientRect().bottom - ui.caption.getBoundingClientRect().top + ui.caption.scrollTop;
  } else {
    heardBottom = 0;
  }
  // The line after the heard one stays in view too, unless only two lines fit: then the heard line is the last one, clear of both fades.
  const lookahead = ui.caption.clientHeight >= 3 * lineHeight ? lineHeight : 0;
  const lineTop = Math.ceil((heardBottom + lookahead - ui.caption.clientHeight) / lineHeight) * lineHeight;
  const maxTop = ui.caption.scrollHeight - ui.caption.clientHeight;
  const top = Math.min(Math.max(0, lineTop), maxTop);
  ui.caption.scrollTo({ top, behavior: sameReply ? "smooth" : "auto" });
  ui.caption.dataset.above = String(top > 0);
  ui.caption.dataset.below = String(lookahead > 0 && top < maxTop - 1);
}

async function startCamera() {
  if (!session || !session.image) return;
  const activeSession = session;
  const started = camera.start(activeSession, () => session === activeSession && isReady());
  setButtons();
  try {
    await started;
  } finally {
    setButtons();
  }
}

function stopCamera() {
  camera.stop();
  setButtons();
}

function setSheet(open) {
  ui.sheet.dataset.open = String(open);
  ui.transcriptBtn.setAttribute("aria-expanded", String(open));
}

async function ensurePlayback(rate) {
  if (playbackContext && playbackRate === rate) {
    await playbackContext.resume();
    return;
  }
  if (playbackContext) await playbackContext.close().catch(() => {});
  playbackRate = rate;
  playbackContext = new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
  await playbackContext.audioWorklet.addModule("worklet.js");
  playbackNode = new AudioWorkletNode(playbackContext, "playback-processor", {
    outputChannelCount: [1],
    processorOptions: { initialSamples: Math.max(1, Math.round(playbackContext.sampleRate * JITTER_MS / 1000)) },
  });
  playbackNode.port.onmessage = ({ data }) => {
    if (data.type === "played" && session) session.played(data.responseId, (data.samples * 1000) / playbackContext.sampleRate, data.cut);
  };
  playbackNode.connect(playbackContext.destination);
  // A side tap for the orb; it measures exactly what reaches the speaker.
  playbackAnalyser = playbackContext.createAnalyser();
  playbackAnalyser.fftSize = 2048;
  playbackNode.connect(playbackAnalyser);
  await playbackContext.resume();
}

function rmsOf(samples) {
  let energy = 0;
  for (let index = 0; index < samples.length; index += 1) energy += samples[index] * samples[index];
  return samples.length ? Math.sqrt(energy / samples.length) : 0;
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

function sessionListeners() {
  return {
    state: (state) => {
      if (state !== "ready") stopCamera();
      if (state === "closed" || state === "error") stopInput();
      setButtons();
    },
    granted: async () => {
      sessionStart = performance.now();
      // Note (Junnan Li): Follow before the await, as a reply's audio may arrive while the playback starts.
      mediaGate.follow(session.pluginOutputPorts, drawsPluginFormat);
      await ensurePlayback(session.outputRate);
      setButtons();
      // One tap starts everything: the microphone follows the grant.
      startMic().catch((error) => warn(`Microphone: ${error.message}`, true));
    },
    audio: ({ bytes, responseId }) => {
      if (!playbackNode) return;
      awaitingAudio = false;
      const samples = pcm16ToFloat(bytes, session.outputRate, playbackContext.sampleRate);
      // After a local interrupt, drop what the model is still saying. Models that
      // answer in turns lift the mute at the next response.created; models that
      // stream one response for the whole session lift it once they fall quiet.
      if (mutedResponse) {
        if (session.turnBased) return;
        mutedQuietMs = rmsOf(samples) < QUIET_RMS ? mutedQuietMs + (samples.length * 1000) / playbackContext.sampleRate : 0;
        if (mutedQuietMs < UNMUTE_QUIET_MS) return;
        mutedResponse = false;
      }
      mediaGate.audio(samples, responseId);
    },
    response: ({ open, id, status }) => {
      if (open) mutedResponse = false;
      if (open) mediaGate.open(id);
      awaitingAudio = open;
      setButtons();
      // A cancelled reply stops now; a completed one plays out what is buffered.
      if (playbackNode && !open) mediaGate.end(id, status);
      if (!open && status === "cancelled") {
        videoView.drop(id);
        motionView.drop(id);
      }
      renderTranscript();
    },
    text: renderTranscript,
    progress: renderHeard,
    played: renderHeard,
    drained: () => {},
    // note (Xinhao Tan): a fatal error ends the conversation, so its notice stays until the next one starts.
    warning: (message) => session.state === "error" ? showSessionNotice(message) : warn(message),
  };
}

async function connect() {
  if (connecting || isOpen()) return;
  if (!window.DEMO_WS_URL) throw new Error("This page is not configured with a server address.");
  connecting = true;
  await stopInput();
  stopCamera();
  sessionStart = null;
  muted = false;
  taskScreen = null;
  replyScreen = null;
  taskResults.clear();
  ui.screenSource.replaceChildren?.();
  tasks.startOver();
  session = null;
  renderTranscript();
  showSessionNotice("");
  if (playbackNode) playbackNode.port.postMessage({ type: "reset" });
  mediaGate.clear();
  videoView.reset();
  motionView.reset();
  ui.motionView.hidden = true;
  ui.avatarView.hidden = true;
  ui.orb.hidden = false;
  setButtons();
  let activeSocket = null;
  try {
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
      listeners: sessionListeners(),
    });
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
      eventChain = eventChain.then(async () => {
        if (socket !== activeSocket) return;
        const event = JSON.parse(message.data);
        activeSession.handle(event);
        if (event.type === "input_audio_buffer.speech_started") tasks.moveOn();
      }).catch((error) => warn(`Server event: ${error.message}`));
    });
    activeSocket.addEventListener("error", () => {
      if (socket !== activeSocket) return;
      showSessionNotice("Could not reach the demo server. It may be offline; please try again later.");
    });
    activeSocket.addEventListener("close", async (event) => {
      if (socket !== activeSocket) return;
      connecting = false;
      socket = null;
      await stopInput();
      if (connecting || session !== activeSession) return;
      stopCamera();
      if (CLOSE_MESSAGES[event.code]) showSessionNotice(CLOSE_MESSAGES[event.code]);
      if (event.code === 4429) remoteBusy = true;
      if (playbackNode) playbackNode.port.postMessage({ type: "reset" });
      mediaGate.clear();
      setButtons();
      pollStatus();
    });
  } catch (error) {
    connecting = false;
    if (activeSocket && activeSocket.readyState < WebSocket.CLOSING) activeSocket.close();
    socket = null;
    showSessionNotice(error.message);
    setButtons();
  }
}

function feedInput(frame) {
  if (!isReady()) return;
  // Muting sends silence rather than stopping, so the unit clock keeps going.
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
    // Note (ruoyu): device names are only visible once the microphone permission is granted.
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
  if (captureStream) captureStream.getTracks().forEach((track) => track.stop());
  captureStream = null;
  captureNode = null;
  micAnalyser = null;
  if (captureContext) await captureContext.close().catch(() => {});
  captureContext = null;
  setButtons();
}

async function closeNow() {
  await stopInput();
  if (playbackNode) playbackNode.port.postMessage({ type: "clear" });
  mediaGate.clear();
  if (session && isOpen()) session.close();
  else if (socket) socket.close();
  setButtons();
}

function interrupt() {
  mutedResponse = true;
  mutedQuietMs = 0;
  if (session) session.cancelReply();
  if (playbackNode) playbackNode.port.postMessage({ type: "clear" });
  mediaGate.clear();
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
// A browser that refuses the clipboard gets the card's text selected instead, for the user to copy.
ui.screenCopy.addEventListener("click", () => {
  const attempt = ++copyAttempt;
  navigator.clipboard.writeText(ui.screenText.textContent).then(
    () => { if (attempt === copyAttempt) ui.screenCopy.textContent = "Copied"; },
    () => {
      if (attempt !== copyAttempt) return;
      document.getSelection().selectAllChildren(ui.screenText);
      ui.screenCopy.textContent = "Selected";
    },
  ).then(() => setTimeout(() => {
    if (attempt === copyAttempt) ui.screenCopy.textContent = "Copy";
  }, COPY_LABEL_MS));
});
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
document.addEventListener("visibilitychange", () => {
  if (document.hidden) mediaGate.pageHidden();
});
try {
  const saved = localStorage.getItem("theme");
  if (saved) document.documentElement.dataset.theme = saved;
} catch {}
window.addEventListener("beforeunload", () => { if (session && isOpen()) session.close(); });
// The caption's room changes with the window and with what the stage and the dock show around it.
new ResizeObserver(() => {
  delete ui.caption.dataset.key;
  renderHeard();
}).observe(ui.caption);
setInterval(tick, 250);
setInterval(pollStatus, STATUS_POLL_MS);
pollStatus();
setButtons();
tick();
requestAnimationFrame(render);
settings.init().then(() => {
  // note (ratish): The 20 MB body loads with the page, since a download that began with a call's first motion took the tunnel the call's stream needs and held its motion back for seconds.
  const ports = (settings.capabilities && settings.capabilities.plugin_output_ports) || [];
  if (ports.some((port) => port.format === SMPLH_FLAME_MOTION)) motionView.loadBody();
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
