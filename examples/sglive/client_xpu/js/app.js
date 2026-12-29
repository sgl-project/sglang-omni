// Connects the page's controls to the gateway.

import { Microphone, Player, joinWords, level, recordingToWav } from "./audio.js";
import { captionSpeech, clearSession, describeBackend, describeVoice, loadConfig, loadSample, selectVoice, uploadRecording } from "./config.js";
import { Connection } from "./connection.js";
import { Screen } from "./screen.js";
import { LiveSubtitles } from "./subtitles.js";
import { SITES, suggestionsFor } from "./suggestions.js";
import { TurnTiming } from "./timing.js";

const $ = (id) => document.getElementById(id);
const CONNECTION_STATES = {
  connecting: ["Connecting", "busy"],
  online: ["Connected", "good"],
  lost: ["Connection lost, trying again", "bad"],
  offline: ["Disconnected", ""],
  "in use": ["Another page uses this session", "bad"],
};
const MOST_CAPTIONS = 60;
const METER_BARS = 28;
const PAGE_NAME = crypto.randomUUID();

const front = new Player();
const speech = new Player();
const timing = new TurnTiming();
const actions = new Map();
let config = null;
let heard = null;
let reply = null;
let confirmationId = null;
let questionId = null;
let stoppedSpeechId = 0;
let frontError = null;
let hasVoice = true;
let hearing = false;
let detail = "";
let page = { url: "", tabs: [], active: 0, home: false };

function pill(id, text, state = "") {
  $(id).textContent = text;
  $(id).dataset.state = state;
}

// One line that says what the assistant is doing now.
function showState() {
  const talking = front.playing || speech.playing;
  let state = microphone.active ? "Listening" : "Idle";
  if ($("taskState").dataset.state === "busy") state = $("taskState").textContent;
  if (talking) state = "Speaking";
  if (hearing) state = "Hearing you";
  if (!connection.online) state = "Disconnected";
  $("state").textContent = state;
  $("stateDetail").textContent = detail;
  $("meter").className = microphone.active ? hearing ? "voice" : "on" : "";
}

function showLevel(value) {
  const bars = $("meter").children;
  for (let i = 0; i < bars.length - 1; i++) bars[i].style.height = bars[i + 1].style.height;
  bars[bars.length - 1].style.height = `${3 + Math.min(31, value * 220)}px`;
}

function showNotice(text) {
  const usual = "Click and type on the screen yourself at any time. A running task stops when you do.";
  $("screenNote").textContent = text ?? usual;
  $("screenNote").classList.toggle("error", Boolean(text) && text !== "Opening…");
}

function chip(text, onclick, title = text) {
  return Object.assign(document.createElement("button"), { type: "button", textContent: text, title, onclick });
}

function showPage(event) {
  if (event.url !== page.url || event.home !== page.home) {
    // After a failed address the tab shows an error page; what the user typed is more useful than its name.
    if (document.activeElement !== $("address") && !event.url.startsWith("chrome-error:")) $("address").value = event.home ? "" : event.url;
    $("suggestions").replaceChildren(...suggestionsFor(event).map((text) => chip(text, () => {
      $("text").value = text;
      $("text").focus();
    })));
  }
  page = event;
  const tabs = event.tabs.flatMap((title, index) => {
    const tab = chip(title, () => screen.send({ type: "tab", index }));
    tab.classList.toggle("active", index === event.active);
    if (event.tabs.length === 1) return [tab];
    const close = chip("×", () => screen.send({ type: "close_tab", index }), `Close ${title}`);
    close.className = "close";
    return [tab, close];
  });
  $("tabs").replaceChildren(...tabs, chip("+", () => screen.send({ type: "new_tab" }), "New tab"));
}

function openAddress(url) {
  showNotice(null);
  screen.send({ type: "open", url });
}

function addCaption(text, kind) {
  const line = document.createElement("p");
  line.className = kind;
  line.textContent = text;
  $("captions").append(line);
  while ($("captions").childElementCount > MOST_CAPTIONS) $("captions").firstElementChild.remove();
  $("captions").scrollTop = $("captions").scrollHeight;
  return line;
}

function showHeard(text, partial, captionId) {
  // The gateway sends a transcript again when the user goes on with the same sentence.
  const earlier = captionId != null && [...$("captions").children].find((line) => line.dataset.id === String(captionId));
  if (earlier && earlier !== heard) {
    heard?.remove();
    heard = earlier;
  }
  heard ??= addCaption("", "you");
  if (captionId != null) heard.dataset.id = captionId;
  heard.textContent = text;
  heard.className = partial ? "you partial" : "you";
  $("captions").scrollTop = $("captions").scrollHeight;
  if (!partial) heard = null;
}

function showTiming() {
  $("timing").replaceChildren();
  for (const [name, value] of timing.rows()) {
    const row = $("timing").insertRow();
    row.insertCell().textContent = name;
    row.insertCell().textContent = value;
  }
}

function showAction(event, status) {
  let line = actions.get(event.action_id);
  if (!line) {
    line = document.createElement("li");
    $("actions").append(line);
    if (event.action_id != null) actions.set(event.action_id, line);
  }
  const { action, element, target, text, option, url, key } = event.action ?? {};
  const subject = [element ?? target, text ?? option ?? url ?? key].filter(Boolean).join(": ");
  detail = `${action ?? "action"} ${subject}`;
  line.textContent = `${action ?? "action"} ${subject} (${[status, event.message].filter(Boolean).join(": ")})`;
}

function showConfirm(event) {
  $("confirmPanel").hidden = !event;
  if (!event) return;
  confirmationId = event.id;
  const { action, element, label } = event.action ?? {};
  $("confirmText").textContent = `${action ?? "Go on"} ${element ?? label ?? ""}?`;
  // On a desktop the click itself would change the window in front, so a yes is spoken there.
  $("yes").hidden = Boolean(event.desktop);
}

function showConfig(update) {
  config = { ...config, ...update };
  const backend = describeBackend(config.backend);
  pill("backend", backend.text, backend.state);
  showFront(config.front_ready);
  const voices = config.voices.map((voice) => new Option(voice || "Model default", voice));
  $("voice").replaceChildren(...voices);
  $("voice").value = config.voice;
  $("voice").disabled = $("recording").disabled = !config.selectable;
  $("sample").disabled = !config.voice;
  $("models").textContent = `Speech ${config.models.asr} · Router ${config.models.router}` + (config.models.vision === config.models.router ? "" : ` · Screen ${config.models.vision}`);
  $("recording").parentElement.hidden = !config.selectable;
  $("voiceState").textContent = describeVoice(config);
}

function showFront(ready, problem = "") {
  config.front_ready = ready;
  const state = ready ? "ready" : problem ? "retrying" : "opening";
  if (!config.front) pill("front", "Voice replies: off");
  else pill("front", `Voice replies: ${state}`, ready ? "good" : "busy");
  $("front").title = problem;
}

function stopPlayback() {
  front.stop();
  speech.stop();
}

const handlers = {
  voice_page(event) {
    hasVoice = event.page === PAGE_NAME;
    $("useVoice").hidden = hasVoice;
    if (hasVoice) return;
    stopPlayback();
    if (microphone.active) {
      microphone.stop();
      showMicrophone("The microphone was turned off because another window uses the voice.");
    }
  },
  mic_control(event) {
    if (event.active || !microphone.active) return;
    microphone.stop();
    showMicrophone("The microphone is in use in another window.");
  },
  front_ready() { if (config) showFront(true); },
  front_audio(event) {
    front.play(event.pcm, 24000);
    timing.markVoice(performance.now());
    showTiming();
  },
  front_text(event) {
    reply ??= addCaption("", "");
    reply.textContent = joinWords(reply.textContent, event.text);
    $("captions").scrollTop = $("captions").scrollHeight;
  },
  front_event(event) {
    if (event.event.type !== "error") return;
    const { code, message = "error" } = event.event.error ?? {};
    // While the microphone is off the front refuses further screen frames, and it ends an idle session, which is opened again. Neither needs the user.
    if (["buffer_overflow", "idle_timeout"].includes(code) && !microphone.active) return;
    if (message !== frontError) addCaption(`Voice front: ${message}`, "error");
    frontError = message;
  },
  tts_audio(event) {
    if ((event.speech_id ?? Infinity) <= stoppedSpeechId || (event.channels ?? 1) !== 1) return;
    speech.play(event.pcm, event.sample_rate ?? 24000);
    timing.markVoice(performance.now());
  },
  tts_stop(event) {
    stoppedSpeechId = Math.max(stoppedSpeechId, event.speech_id ?? 0);
    speech.stop();
  },
  speech_started() {
    hearing = true;
    timing.reset();
    subtitles.begin();
    reply = null;
    showHeard("…", true);
  },
  speech_stopped(event) {
    hearing = false;
    subtitles.end();
    if (event.discarded) {
      heard?.remove();
      heard = null;
    } else {
      timing.start(performance.now());
    }
  },
  user_text(event) {
    if (event.text) showHeard(event.text, event.partial, event.caption_id);
    if (!event.partial) timing.mark("transcript", performance.now());
    showTiming();
  },
  task(event) {
    actions.clear();
    $("actions").replaceChildren();
    pill("taskState", event.route === "dictation" ? "Dictating" : "Working", "busy");
    detail = event.text ?? "";
    timing.mark("task", performance.now());
    showTiming();
  },
  dictation(event) { pill("taskState", event.on ? "Dictating" : "Idle", event.on ? "busy" : ""); },
  action_started(event) { showAction(event, "running"); },
  action(event) {
    showConfirm(null);
    showAction(event, event.status ?? (event.failed ? "failed" : "succeeded"));
    if (event.px) screen.mark(event.px[0], event.px[1], event.action?.element ?? event.action?.target ?? event.action?.action ?? "");
    timing.mark("action", performance.now());
    showTiming();
  },
  action_feedback(event) { showAction(event, event.status ?? "skipped"); },
  confirm_request(event) {
    showConfirm(event);
    pill("taskState", "Waiting for confirmation", "busy");
  },
  assistant_message(event) {
    if (event.kind === "question") questionId = event.id;
    addCaption(event.text, "");
  },
  question_answered() { questionId = null; },
  ignored() { pill("taskState", actions.size ? $("taskState").textContent : "Not a request"); },
  declined() {
    showConfirm(null);
    pill("taskState", "Declined");
  },
  stopped(event) {
    showConfirm(null);
    stopPlayback();
    questionId = null;
    detail = event.reason === "user input" ? "You took over the screen" : "";
    pill("taskState", "Stopped");
  },
  done(event) {
    showConfirm(null);
    questionId = null;
    const completed = (event.status ?? "completed") === "completed";
    pill("taskState", completed ? "Done" : event.status, completed ? "good" : "bad");
    detail = "";
    if (event.answer) addCaption(event.answer, "result");
    timing.mark("done", performance.now());
    showTiming();
  },
  error(event) {
    // The gateway opens the front session again by itself, also after a voice change.
    if (config?.front && String(event.message).startsWith("front")) return showFront(false, event.message);
    addCaption(`Error: ${event.message}`, "error");
  },
};

function socketAddress(path) {
  const address = new URL(path, location.href);
  address.protocol = address.protocol.replace("http", "ws");
  return address.href;
}

const connection = new Connection(socketAddress("/ws"), (event) => {
  handlers[event.type]?.(event);
  showState();
}, showConnection);
const screen = new Screen({
  stage: $("stage"),
  input: $("input"),
  list: $("list"),
  placeholder: $("screenPlaceholder"),
  context: $("screen").getContext("2d"),
  marksContext: $("overlay").getContext("2d"),
}, socketAddress("/xpu/screen"), showPage, showNotice);
const subtitles = new LiveSubtitles(captionSpeech, (text) => showHeard(text, true));
const microphone = new Microphone((pcm) => {
  connection.send(pcm);
  subtitles.add(pcm);
  showLevel(level(pcm));
}, () => showMicrophone("The microphone was disconnected."));

function showMicrophone(note) {
  $("microphone").textContent = microphone.active ? "Stop talking" : "Start talking";
  $("microphone").classList.toggle("on", microphone.active);
  $("microphoneState").textContent = note;
  for (const bar of $("meter").children) bar.style.height = "";
  connection.send({ type: "mic_state", active: microphone.active, pending: false });
  if (!microphone.active) {
    subtitles.end();
    hearing = false;
  }
  showState();
}

async function showConnection(state) {
  pill("connection", ...CONNECTION_STATES[state]);
  $("connect").textContent = state === "offline" || state === "in use" ? "Connect" : "Disconnect";
  for (const id of ["microphone", "stop", "text", "clear"]) $(id).disabled = state !== "online";
  showState();
  if (state !== "online") {
    if (microphone.active) {
      microphone.stop();
      showMicrophone("The microphone was turned off because the connection closed.");
    }
    stopPlayback();
    showConfirm(null);
    questionId = null;
    if (!$("taskState").dataset.state.match(/good|bad/)) pill("taskState", "Idle");
    if (config) showFront(false);
    return;
  }
  // The screen has a faster socket of its own.
  connection.send({ type: "hello", language: "en", frames: false });
  if (hasVoice) connection.send({ type: "voice_page", page: PAGE_NAME });
  try {
    showConfig(await loadConfig());
  } catch (error) {
    pill("backend", `Backend: ${error.message}`, "bad");
  }
}

async function changeVoice(change) {
  stopPlayback();
  $("voice").disabled = $("recording").disabled = true;
  $("voiceState").textContent = "Applying: the voice session is opened again.";
  try {
    showConfig({ ...(await change()), front_ready: false });
  } catch (error) {
    showConfig({});
    $("voiceState").textContent = `The voice was not changed: ${error.message}.`;
  }
  // The session may have opened before the answer to this request arrived.
  loadConfig().then(({ front_ready }) => { if (front_ready) showFront(true); }, () => {});
}

function takeVoice() {
  hasVoice = true;
  $("useVoice").hidden = true;
  connection.send({ type: "voice_page", page: PAGE_NAME });
}

function stopEverything() {
  connection.send({ type: "stop" });
  stopPlayback();
}

$("connect").onclick = () => {
  const change = $("connect").textContent === "Disconnect" ? "disconnect" : "connect";
  connection[change]();
  screen[change]();
};
$("useVoice").onclick = takeVoice;
$("microphone").onclick = async () => {
  if (microphone.active) {
    microphone.stop();
    return showMicrophone("The microphone is off.");
  }
  $("microphone").disabled = true;
  if (!hasVoice) takeVoice();
  try {
    await microphone.start();
    showMicrophone("Listening.");
  } catch (error) {
    showMicrophone(`The microphone did not open: ${error.message}`);
  }
  $("microphone").disabled = !connection.online;
};
$("stop").onclick = stopEverything;
addEventListener("keydown", (event) => { if (event.key === "Escape") stopEverything(); });
$("liveSubtitles").onchange = () => { subtitles.enabled = $("liveSubtitles").checked; };
$("yes").onclick = () => answerConfirm(true);
$("no").onclick = () => answerConfirm(false);
function answerConfirm(ok) {
  connection.send({ type: "confirm", id: confirmationId, ok });
  showConfirm(null);
}
$("textForm").onsubmit = (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;
  timing.reset();
  timing.start(performance.now());
  reply = null;
  if (connection.send(questionId === null ? { type: "text", text } : { type: "question_response", id: questionId, text })) $("text").value = "";
};
$("addressForm").onsubmit = (event) => {
  event.preventDefault();
  openAddress($("address").value);
  $("address").blur();
};
for (const action of ["back", "forward", "reload"]) $(action).onclick = () => screen.send({ type: action });
$("sites").replaceChildren(...SITES.map(({ name, url }) => chip(name, () => openAddress(url), url || name)));
$("clear").onclick = async () => {
  stopPlayback();
  $("captions").replaceChildren();
  $("actions").replaceChildren();
  actions.clear();
  heard = reply = questionId = null;
  timing.reset();
  showTiming();
  await clearSession().catch((error) => addCaption(`Error: ${error.message}`, "error"));
  pill("taskState", "Idle");
  showState();
};
$("sample").onclick = async () => {
  try {
    const url = URL.createObjectURL(await loadSample($("voice").value));
    const sample = new Audio(url);
    sample.onended = () => URL.revokeObjectURL(url);
    await sample.play();
  } catch (error) {
    $("voiceState").textContent = `The sample did not play: ${error.message}.`;
  }
};
$("voice").onchange = () => changeVoice(() => selectVoice($("voice").value));
$("recording").onchange = () => {
  const [file] = $("recording").files;
  $("recording").value = "";
  if (file) changeVoice(async () => uploadRecording(file.name.replace(/\.[^.]*$/, ""), await recordingToWav(file)));
};
addEventListener("pagehide", () => {
  microphone.stop();
  connection.disconnect();
  screen.disconnect();
});

for (let i = 0; i < METER_BARS; i++) $("meter").append(document.createElement("i"));
// The end of a reply is only known from the player.
setInterval(showState, 250);
connection.connect();
screen.connect();
