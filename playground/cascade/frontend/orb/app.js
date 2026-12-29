// Voice page for a /v1/realtime session (native full duplex or turn based), proxied by playground/realtime/app.py.
import { currentCaptionWord, DuplexSession, drawsPluginFormat, registerPluginRenderer } from "./session.js";
import { Camera, CameraControl } from "./camera.js";
import { ReplyMediaGate } from "./reply_media_gate.js";
import { SMPLH_FLAME_MOTION, MotionView, smplhFlameMotionRenderer } from "./smplh_flame_motion.js";
import { JPEG_FRAME, VideoFrameView, jpegFrameRenderer } from "./video_frame.js";
import { Orb } from "./orb.js";
import { Settings } from "./settings.js";
import { CascadeTimeline } from "./timeline.js";
import { initInterruptFade } from "./interrupt_fade.js";

// Keep the production reserve unless a playback comparison explicitly selects a lower one.
function playbackJitterMs(search) {
  const params = new URLSearchParams(search);
  const raw = params.get("jitter_ms");
  if (raw === null) {
    const preset = params.get("playbackBufferMs");
    return ["100", "200"].includes(preset) ? Number(preset) : 300;
  }
  const ms = Number(raw);
  return raw.trim() && Number.isFinite(ms) && ms >= 0 && ms <= 2000 ? ms : 300;
}
const playbackBufferMs = playbackJitterMs(location.search);
function pushPlaybackAudio({ samples, responseId, spanStarts }) {
  mediaGate.audio(samples, responseId, spanStarts);
}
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

const ids = ["brandName", "statusPill", "statusText", "transcriptBtn", "traceBtn", "themeBtn", "warning", "selfView", "cameraPreview", "orb", "orbCanvas", "statusLine", "caption", "screen", "screenText", "screenCopy", "note", "startBtn", "dock", "cameraBtn", "cameraOn", "cameraOff", "muteBtn", "micOn", "micOff", "interruptBtn", "endBtn", "hint", "sheet", "sheetClose", "transcript", "settingsBtn", "settingsPanel", "settingsClose", "settingsForm", "settingsLocked", "presetRow", "setPreset", "setPrompt", "voiceRow", "setVoice", "voicePreview", "voiceInfo", "voiceFile", "voiceNameRow", "setVoiceName", "outputRow", "setOutput", "setMic", "turnRow", "setTurnType", "silenceRow", "setSilence", "eagernessRow", "setEagerness", "setThreshold", "thresholdHint", "setMinSpeech", "minSpeechHint", "advanced", "greedyRow", "setGreedy", "samplingFields", "sliceRow", "setSlices", "stackRow", "setStack", "stackHint", "settingsReset", "avatarView", "motionView", "timelineBtn", "timelinePanel", "timelineClose", "timelineRecord", "interruptFadeChars", "timelineReply", "timelineExport", "timelineStatus", "timelineSpans", "timelineSpanRows", "timelineEvents", "timelineEventRows"];
const ui = Object.fromEntries(ids.map((id) => [id, document.getElementById(id)]));
const interruptFadeMs = initInterruptFade(ui.interruptFadeChars, location.search);
let timelineDirty = false;
const timeline = new CascadeTimeline(() => performance.now(), () => { timelineDirty = true; });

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
let activeCaption = null;
let playbackClock = null;
const playbackTransitions = [];
const mediaGate = new ReplyMediaGate({
  post: (message, transfer) => {
    // note (ratish): A reply's first audio reaching the playback is the start of its voice, from which the avatar's frames are timed.
    if (message.type === "push") {
      session.queued(message.responseId, (message.samples.length * 1000) / playbackContext.sampleRate);
      videoView.voiceStarted(message.responseId);
      motionView.voiceStarted(message.responseId);
    }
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
// Quiet output heard since a local interrupt; enough of it ends the mute.
let mutedQuietMs = 0;
// A response is open but has not produced audio yet.
let awaitingAudio = false;
let lastSpokeAt = 0;
let lastModelLoudAt = -Infinity;
let lastMicLoudAt = -Infinity;
let lastUserTextAt = -Infinity;
let warnTimer = null;
const camera = new CameraControl(new Camera(ui.cameraPreview), ui);
const orb = new Orb(ui.orbCanvas);
const capabilitiesUrl = window.DEMO_CAPABILITIES_URL || (window.DEMO_WS_URL || "").replace(/^ws/, "http").replace(/\/v1\/realtime.*$/, "/v1/realtime/capabilities");
// Note (ruoyu): an empty field is not sent, so a fresh page sends only output_modalities and the profile's prompt and
// turn detection apply; filled fields are kept per deployment model in this browser until Reset to defaults. No text-only
// replies: the captions and conversation.item.truncate follow audio playback, so without audio the caption stays faint
// and a barge-in truncates at 0 ms.
const settings = new Settings(ui, { capabilitiesUrl, defaultInstructions: window.DEMO_INSTRUCTIONS || "", offersTextOnly: false });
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
  syncPlaybackClock();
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
  ui.caption.dataset.fade = String(!(session && session.responseOpen) && now - Math.max(lastSpokeAt, lastUserTextAt) > CAPTION_FADE_MS);
  requestAnimationFrame(render);
}

function tick() {
  if (document.hidden) syncPlaybackClock();
  if (timelineDirty && ui.timelinePanel.dataset.open === "true") renderTimeline();
  ui.interruptBtn.disabled = mutedResponse || !isOpen() || performance.now() - lastModelLoudAt > INTERRUPT_WINDOW_MS;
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
  const lines = session ? session.lines.filter((line) => line.text.trim()) : [];
  // Audio-only models never send text; the transcript control appears with the first words.
  ui.transcriptBtn.hidden = !lines.length;
  if (!lines.length) {
    ui.transcript.innerHTML = '<p class="empty">The conversation will appear here.</p>';
    ui.caption.textContent = "";
    activeCaption = null;
    delete ui.caption.dataset.key;
    delete ui.caption.dataset.speaker;
    ui.screen.hidden = true;
    ui.screenText.textContent = "";
    return;
  }
  ui.transcript.replaceChildren(...lines.map((line) => {
    const paragraph = document.createElement("p");
    paragraph.dataset.role = line.role;
    if (line.role === "user") {
      // An utterance still being recognized reads as provisional until its final transcript replaces it.
      paragraph.dataset.final = String(Boolean(session.userItems.get(line.id)?.final));
      paragraph.textContent = line.text;
    } else {
      // The transcript keeps the text of screen blocks, without the tags around them, when the reply audio skips them.
      paragraph.textContent = session.skipsScreenBlocks ? line.text.replace(/<\/?screen>/gi, "") : line.text;
    }
    return paragraph;
  }));
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
  renderHeard();
}

// The caption shows the user's words while they are the latest line, the part the recognizer may still rewrite set apart,
// and kept at its end, where the new words arrive.
function renderUserCaption(user) {
  const key = `user:${user.id}:${user.final}:${user.stable.length}:${user.stable}${user.tail}`;
  if (ui.caption.dataset.key === key) return;
  ui.caption.dataset.key = key;
  ui.caption.dataset.speaker = "user";
  const stable = document.createElement("span");
  stable.textContent = user.stable;
  const tail = document.createElement("span");
  tail.className = "pending";
  tail.textContent = user.tail;
  ui.caption.replaceChildren(stable, tail);
  const top = Math.max(0, ui.caption.scrollHeight - ui.caption.clientHeight);
  ui.caption.scrollTo({ top, behavior: "auto" });
  ui.caption.dataset.above = String(top > 0);
  ui.caption.dataset.below = "false";
}

// The live caption follows playback. Screen blocks wait for their timed anchors.
function renderHeard() {
  const screen = session?.screen;
  const text = screen && !screen.earlier ? screen.text : "";
  ui.screen.hidden = !text;
  if (ui.screenText.textContent !== text) {
    ui.screenText.textContent = text;
    ui.screenText.scrollTop = 0;
  }
  if (session?.userCaption) {
    activeCaption = null;
    renderUserCaption(session.userCaption);
    return;
  }
  delete ui.caption.dataset.speaker;
  if (ui.caption.dataset.key?.startsWith("user:")) {
    delete ui.caption.dataset.key;
  }
  const id = session && session.lastReplyId;
  if (id && session.screenReplyId === null) {
    ui.caption.textContent = "";
    activeCaption = null;
    delete ui.caption.dataset.key;
    return;
  }
  const { heard, pending } = session
    ? session.captionParts(id)
    : { heard: "", pending: "" };
  const word = currentCaptionWord(session?.reply(id));
  const key = JSON.stringify([id, heard, pending, word?.start, word?.end]);
  const fill = word ? `${(word.fill * 100).toFixed(1)}%` : "";
  if (ui.caption.dataset.key === key) {
    if (activeCaption) activeCaption.style.setProperty("--caption-fill", fill);
    return;
  }
  const sameReply = ui.caption.dataset.reply === id;
  if (!sameReply) ui.caption.scrollTop = 0;
  ui.caption.dataset.reply = id ?? "";
  ui.caption.dataset.key = key;
  const spoken = document.createElement("span");
  const upcoming = document.createElement("span");
  upcoming.className = "caption-pending";
  activeCaption = null;
  if (word) {
    activeCaption = document.createElement("span");
    activeCaption.className = "caption-active";
    activeCaption.style.setProperty("--caption-fill", fill);
    const text = heard + pending;
    const spokenEnd = Math.min(heard.length, word.start);
    spoken.textContent = text.slice(0, spokenEnd);
    activeCaption.textContent = text.slice(word.start, word.end);
    upcoming.append(text.slice(spokenEnd, word.start), activeCaption, text.slice(word.end));
  } else {
    spoken.textContent = heard;
    upcoming.textContent = pending;
  }
  ui.caption.replaceChildren(spoken, upcoming);
  // Endpoint-only progress has a heard prefix but no active word.
  const anchor = activeCaption ?? spoken;
  if (anchor.textContent) {
    const overrun = anchor.getBoundingClientRect().bottom - ui.caption.getBoundingClientRect().bottom;
    if (overrun > 0) ui.caption.scrollTop += overrun;
  }
  ui.caption.dataset.above = String(ui.caption.scrollTop > 0);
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
  if (open) setTimelinePanel(false);
}

function setTimelinePanel(open) {
  ui.timelinePanel.dataset.open = String(open);
  ui.timelineBtn.setAttribute("aria-expanded", String(open));
  if (open) {
    setSheet(false);
    setPanel(false);
    renderTimeline();
  }
}

const TIMELINE_LABELS = {
  "input.speech_stopped": "User speech ended",
  "response.created": "Reply created",
  "response.done": "Reply finished",
  "response.cancel_requested": "Cancel requested",
  "llm.request": "LLM request",
  "llm.start": "LLM request",
  "llm.first_delta": "LLM first delta",
  "llm.done": "LLM stream ended",
  "speech.span_ready": "Speech span ready",
  "tts.request": "TTS request",
  "tts.first_pcm": "TTS first PCM",
  "tts.done": "TTS finished",
  "tts.quiet_trimmed": "TTS leading quiet trimmed",
  "tts.leading_quiet": "TTS leading quiet",
  "tts.trailing_quiet": "TTS trailing quiet",
  "align.start": "Qwen aligner started",
  "align.done": "Qwen aligner finished",
  "tts.emit": "Span released to playback",
  "pcm.first_received": "First PCM received",
  "pcm.span_received": "Span PCM received",
  "playback.span_queued": "Span queued in Worklet",
  "playback.start": "Playback started",
  "playback.stall": "Playback stalled",
  "playback.resume": "Playback resumed",
  "playback.buffer_empty": "Playback buffer empty",
  "playback.drained": "Playback drained",
  "playback.stop": "Playback stopped",
};

function timelineRow(cells) {
  const row = document.createElement("tr");
  for (const cell of cells) {
    const column = document.createElement("td");
    column.textContent = cell;
    row.append(column);
  }
  return row;
}

function formatMilliseconds(milliseconds) {
  return Number.isFinite(milliseconds) ? Math.round(milliseconds).toLocaleString() : "—";
}

function renderTimeline() {
  timelineDirty = false;
  const { events, responses, dropped_events: droppedEvents } = timeline.snapshot();
  const selected = ui.timelineReply.value ?? "";
  const responseIds = responses.map((reply) => reply.response_id);
  const replyOptions = ui.timelineReply.options;
  if (replyOptions.length !== responses.length + 1 || responseIds.some((id, index) => replyOptions[index + 1].value !== id)) {
    const latest = document.createElement("option");
    latest.textContent = "Latest reply";
    latest.value = "";
    ui.timelineReply.replaceChildren(latest, ...responseIds.map((responseId, index) => {
      const option = document.createElement("option");
      option.value = responseId;
      option.textContent = `Reply ${index + 1}`;
      return option;
    }));
    ui.timelineReply.value = responseIds.includes(selected) ? selected : "";
  }
  const response = responses.find((reply) => reply.response_id === ui.timelineReply.value) ?? responses.at(-1);
  const replyEvents = events.filter((event) => event.response_id === (response?.response_id ?? null));
  const sentences = response?.sentences ?? [];
  const serverTimes = replyEvents.map((event) => event.server_ms).filter(Number.isFinite);
  const firstServerMs = Math.min(...serverTimes);
  const firstClientMs = replyEvents[0]?.elapsed_ms ?? 0;
  const spanNumber = new Map(sentences.map((span, index) => [span.span_text_end, String(index + 1)]));

  ui.timelineReply.disabled = !responses.length;
  ui.timelineExport.disabled = !events.length;
  ui.timelineSpans.hidden = !sentences.length;
  ui.timelineEvents.hidden = !replyEvents.length;
  const status = [];
  if (!events.length) status.push(timeline.enabled ? "Waiting for the next turn." : "Enable recording before the next turn.");
  if (response && !serverTimes.length) status.push("Waiting for server timings. They require server-side tracing.");
  const stalls = response?.playback_stalls ?? [];
  if (stalls.length) {
    const longestMs = Math.max(...stalls.map((stall) => stall.duration_ms));
    status.push(`Playback stalled ${stalls.length} ${stalls.length === 1 ? "time" : "times"}. Longest stall ${formatMilliseconds(longestMs)} ms.`);
  }
  if (replyEvents.length) status.push("Client and server times use separate clocks. Audio ms is the position in the reply for playback and span release. TTS finish and quiet events report durations.");
  if (droppedEvents) status.push(`Recording limit reached. ${droppedEvents} events omitted.`);
  ui.timelineStatus.textContent = status.join(" ");
  ui.timelineSpanRows.replaceChildren(...sentences.map((span, index) => timelineRow([
    String(index + 1), ...[
      span.span_ready_to_tts_ms, span.tts_first_pcm_ms, span.tts_duration_ms, span.align_duration_ms,
      span.emit_interval_ms, span.pcm_arrival_interval_ms, span.worklet_buffer_before_span_ms,
      span.between_aligned_words_ms, span.inserted_pause_ms,
    ].map(formatMilliseconds), `${formatMilliseconds(span.leading_quiet_ms)} / ${formatMilliseconds(span.trailing_quiet_ms)}`,
  ])));
  ui.timelineEventRows.replaceChildren(...replyEvents.map((event) => {
    const label = TIMELINE_LABELS[event.stage] ?? event.stage;
    const row = timelineRow([
      formatMilliseconds(event.elapsed_ms - firstClientMs), formatMilliseconds(event.server_ms - firstServerMs),
      event.status ? `${label} (${event.status})` : label, spanNumber.get(event.span_text_end) ?? "—",
      formatMilliseconds(event.audio_ms), formatMilliseconds(event.queued_audio_ms), formatMilliseconds(event.gap_ms),
      formatMilliseconds(event.fade_ms),
    ]);
    if (event.stage === "playback.stall" || Number.isFinite(event.gap_ms)) row.dataset.stall = "";
    return row;
  }));
}

async function ensurePlayback(rate) {
  if (playbackContext && playbackRate === rate) {
    await playbackContext.resume();
    return;
  }
  if (playbackContext) await playbackContext.close().catch(() => {});
  resetPlaybackClock();
  playbackRate = rate;
  playbackContext = new AudioContext({ sampleRate: rate, latencyHint: "interactive" });
  await playbackContext.audioWorklet.addModule("worklet.js");
  playbackNode = new AudioWorkletNode(playbackContext, "playback-processor", {
    outputChannelCount: [1],
    processorOptions: { initialSamples: Math.round(playbackContext.sampleRate * playbackBufferMs / 1000) },
  });
  const context = playbackContext;
  const hasOutputClock = typeof context.getOutputTimestamp === "function";
  playbackNode.port.onmessage = ({ data }) => {
    if (!session || playbackContext !== context) return;
    if (data.type === "playback-clock") {
      timeline.playback(data, context.sampleRate);
      if (hasOutputClock) playbackTransitions.push(data);
    }
    if (data.type === "playback-span-queued") timeline.spanQueued(data, context.sampleRate);
    if (data.type === "underrun") session.underrun(data.responseId, data.samples * 1000 / context.sampleRate);
    if (data.type === "played" && (!hasOutputClock || (data.cut && !data.fadeSamples))) {
      session.played(data.responseId, data.samples * 1000 / context.sampleRate, data.cut);
    }
  };
  playbackNode.connect(playbackContext.destination);
  // A side tap for the orb; it measures exactly what reaches the speaker.
  playbackAnalyser = playbackContext.createAnalyser();
  playbackAnalyser.fftSize = 2048;
  playbackNode.connect(playbackAnalyser);
  await playbackContext.resume();
}

function resetPlaybackClock() {
  playbackClock = null;
  playbackTransitions.length = 0;
}

function syncPlaybackClock() {
  if (!session || playbackContext?.state !== "running"
    || (!playbackClock && !playbackTransitions.length)) return;
  const { contextTime, performanceTime } = playbackContext.getOutputTimestamp();
  if (!(performanceTime > 0) || !Number.isFinite(contextTime)) return;
  const outputTime = contextTime + (performance.now() - performanceTime) / 1000;
  // Worklet transitions map output frames to reply PCM through each underrun.
  const rate = playbackContext.sampleRate;
  while (playbackTransitions[0]?.contextTime <= outputTime) {
    const transition = playbackTransitions.shift();
    playbackClock = transition.running ? transition : null;
    if (!transition.running) {
      session.played(transition.responseId, transition.samples * 1000 / rate, transition.fadeSamples > 0);
    }
  }
  if (!playbackClock) return;
  const reply = session.reply(playbackClock.responseId);
  if (!reply || reply.stopped) return;
  const playedMs = playbackClock.samples * 1000 / rate
    + (outputTime - playbackClock.contextTime) * 1000;
  session.played(playbackClock.responseId, Math.min(playedMs, reply.queuedMs), false);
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
    audio: ({ bytes, responseId, receivedMs }) => {
      const spanStarts = receivedMs === undefined ? undefined
        : timeline.audio(responseId, (bytes.byteLength / 2) * 1000 / session.outputRate, receivedMs);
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
      const spanSampleOffsets = spanStarts?.map(({ spanTextEnd, offsetMs }) => ({
        spanTextEnd, offsetSamples: Math.min(samples.length, Math.round(offsetMs * playbackContext.sampleRate / 1000)),
      }));
      pushPlaybackAudio({ samples, responseId, spanStarts: spanSampleOffsets });
    },
    response: ({ open, id, status }) => {
      if (open) {
        mutedResponse = false;
        mediaGate.open(id);

      }
      awaitingAudio = open;
      setButtons();
      // A completed reply plays out its buffer. An interrupted turn keeps only the fade tail.
      if (playbackNode && !open) {
        const fadeMs = status === "cancelled" && session.turnBased ? interruptFadeMs() : undefined;
        mediaGate.end(id, status, fadeMs);
      }
      if (!open && status === "cancelled") {
        videoView.drop(id);
        motionView.drop(id);
      }
      renderTranscript();
    },
    text: renderTranscript,
    userText: () => {
      lastUserTextAt = performance.now();
      renderTranscript();
    },
    screenDismissed: renderHeard,
    progress: renderHeard,
    played: renderHeard,
    drained: () => {},
    warning: (message) => warn(message),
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
  session = null;
  renderTranscript();
  warn("");
  resetPlaybackClock();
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
      const receivedMs = timeline.enabled ? performance.now() : undefined;
      eventChain = eventChain.then(async () => {
        if (socket !== activeSocket) return;
        const event = JSON.parse(message.data);
        if (receivedMs !== undefined) timeline.receive(event, receivedMs);
        activeSession.handle(event, receivedMs);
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
      activeSession.dismissScreen();
      await stopInput();
      stopCamera();
      if (CLOSE_MESSAGES[event.code]) warn(CLOSE_MESSAGES[event.code], true);
      if (event.code === 4429) remoteBusy = true;
      resetPlaybackClock();
      if (playbackNode) playbackNode.port.postMessage({ type: "reset" });
      mediaGate.clear();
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
  session?.dismissScreen();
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
  const replyId = session?.lastReplyId;
  if (timeline.enabled && replyId) timeline.mark("response.cancel_requested", replyId);
  session?.cancelReply();
  mediaGate.clear();
  if (playbackNode && session?.turnBased && replyId) {
    playbackNode.port.postMessage({ type: "cancel", responseId: replyId, allQueued: true, fadeMs: interruptFadeMs() });
    videoView.drop(replyId);
  } else if (playbackNode) {
    playbackNode.port.postMessage({ type: "clear" });
  }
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
  navigator.clipboard.writeText(ui.screenText.textContent).then(
    () => { ui.screenCopy.textContent = "Copied"; },
    () => {
      document.getSelection().selectAllChildren(ui.screenText);
      ui.screenCopy.textContent = "Selected";
    },
  ).then(() => setTimeout(() => { ui.screenCopy.textContent = "Copy"; }, COPY_LABEL_MS));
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
  if (open) {
    setSheet(false);
    setTimelinePanel(false);
  }
}
ui.settingsBtn.addEventListener("click", () => setPanel(ui.settingsPanel.dataset.open !== "true"));
ui.settingsClose.addEventListener("click", () => setPanel(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    setSheet(false);
    setPanel(false);
    setTimelinePanel(false);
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

function downloadJson(json, filename) {
  const blob = new Blob([json], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = filename;
  link.click();
  URL.revokeObjectURL(link.href);
}

ui.traceBtn.addEventListener("click", () => {
  if (lastSession) downloadJson(lastSession.exportTrace(), `duplex-trace-${lastSession.sessionId || "session"}.json`);
});
ui.timelineBtn.addEventListener("click", () => setTimelinePanel(ui.timelinePanel.dataset.open !== "true"));
ui.timelineClose.addEventListener("click", () => setTimelinePanel(false));
ui.timelineReply.addEventListener("change", renderTimeline);
ui.timelineRecord.addEventListener("change", () => timeline.record(ui.timelineRecord.checked));
ui.timelineExport.addEventListener("click", () => {
  downloadJson(JSON.stringify({ ...timeline.snapshot(), playback_buffer_ms: playbackBufferMs }, null, 2), "cascade-timeline.json");
});
if (new URLSearchParams(location.search).get("timeline") === "1") {
  ui.timelineRecord.checked = true;
  timeline.record(true);
}
