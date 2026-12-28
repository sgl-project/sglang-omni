// Connects the page's controls to the gateway.

import { Microphone, Player, level, recordingToWav } from "./audio.js";
import { captionSpeech, describeBackend, describeVoice, loadConfig, selectVoice, uploadRecording } from "./config.js";
import { Connection } from "./connection.js";
import { LiveSubtitles } from "./subtitles.js";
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
let previewing = true;

function pill(id, text, state = "") {
  $(id).textContent = text;
  $(id).dataset.state = state;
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

function showHeard(text, partial) {
  heard ??= addCaption("", "");
  heard.textContent = `You: ${text}`;
  heard.className = partial ? "partial" : "";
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
  frame(event) {
    if (!previewing) return;
    $("screen").src = `data:image/jpeg;base64,${event.jpeg}`;
    $("screen").hidden = false;
    $("screenPlaceholder").hidden = true;
    $("tabs").replaceChildren(...(event.tabs ?? []).map((title, i) => {
      const tab = document.createElement("span");
      tab.className = "pill";
      tab.textContent = title;
      if (i === event.active) tab.dataset.state = "good";
      return tab;
    }));
  },
  front_ready() { if (config) showFront(true); },
  front_audio(event) {
    front.play(event.pcm, 24000);
    timing.markVoice(performance.now());
    showTiming();
  },
  front_text(event) {
    reply ??= addCaption("SGLive: ", "");
    reply.textContent += event.text;
  },
  front_event(event) {
    if (event.event.type !== "error") return;
    const message = event.event.error?.message ?? "error";
    // The front refuses every further screen frame while the microphone is off; once is enough to read.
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
    timing.reset();
    subtitles.begin();
    reply = null;
    showHeard("…", true);
  },
  speech_stopped(event) {
    subtitles.end();
    if (event.discarded) {
      heard?.remove();
      heard = null;
    } else {
      timing.start(performance.now());
    }
  },
  user_text(event) {
    if (event.text) showHeard(event.text, event.partial);
    if (!event.partial) timing.mark("transcript", performance.now());
    showTiming();
  },
  task(event) {
    actions.clear();
    $("actions").replaceChildren();
    pill("taskState", event.route === "dictation" ? "Dictating" : "Working", "busy");
    timing.mark("task", performance.now());
    showTiming();
  },
  dictation(event) { pill("taskState", event.on ? "Dictating" : "Idle", event.on ? "busy" : ""); },
  action_started(event) { showAction(event, "running"); },
  action(event) {
    showConfirm(null);
    showAction(event, event.status ?? (event.failed ? "failed" : "succeeded"));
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
    addCaption(`SGLive: ${event.text}`, "");
  },
  question_answered() { questionId = null; },
  ignored() { pill("taskState", actions.size ? $("taskState").textContent : "Not a request"); },
  declined() {
    showConfirm(null);
    pill("taskState", "Declined");
  },
  stopped() {
    showConfirm(null);
    stopPlayback();
    questionId = null;
    pill("taskState", "Stopped");
  },
  done(event) {
    showConfirm(null);
    questionId = null;
    const completed = (event.status ?? "completed") === "completed";
    pill("taskState", completed ? "Done" : event.status, completed ? "good" : "bad");
    if (event.answer) addCaption(`SGLive: ${event.answer}`, "");
    timing.mark("done", performance.now());
    showTiming();
  },
  error(event) {
    // The gateway opens the front session again by itself, also after a voice change.
    if (config?.front && String(event.message).startsWith("front")) return showFront(false, event.message);
    addCaption(`Error: ${event.message}`, "error");
  },
};

const address = new URL("/ws", location.href);
address.protocol = address.protocol.replace("http", "ws");
const connection = new Connection(address.href, (event) => handlers[event.type]?.(event), showConnection);
const subtitles = new LiveSubtitles(captionSpeech, (text) => showHeard(text, true));
const microphone = new Microphone((pcm) => {
  connection.send(pcm);
  subtitles.add(pcm);
  $("level").value = level(pcm);
}, () => showMicrophone("The microphone was disconnected."));

function showMicrophone(note) {
  $("microphone").textContent = microphone.active ? "Stop talking" : "Start talking";
  $("microphoneState").textContent = note;
  $("level").value = 0;
  connection.send({ type: "mic_state", active: microphone.active, pending: false });
  if (!microphone.active) subtitles.end();
}

async function showConnection(state) {
  pill("connection", ...CONNECTION_STATES[state]);
  $("connect").textContent = state === "offline" || state === "in use" ? "Connect" : "Disconnect";
  for (const id of ["microphone", "stop", "text", "preview"]) $(id).disabled = state !== "online";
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
  connection.send({ type: "hello", language: "en", frames: previewing });
  try {
    showConfig(await loadConfig());
  } catch (error) {
    pill("backend", `Backend: ${error.message}`, "bad");
  }
}

async function changeVoice(change) {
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

$("connect").onclick = () => connection.socket || $("connect").textContent === "Disconnect" ? connection.disconnect() : connection.connect();
$("microphone").onclick = async () => {
  if (microphone.active) {
    microphone.stop();
    return showMicrophone("The microphone is off.");
  }
  $("microphone").disabled = true;
  try {
    await microphone.start();
    showMicrophone("Listening.");
  } catch (error) {
    showMicrophone(`The microphone did not open: ${error.message}`);
  }
  $("microphone").disabled = !connection.online;
};
$("stop").onclick = () => {
  connection.send({ type: "stop" });
  stopPlayback();
};
$("preview").onclick = () => {
  previewing = !previewing;
  connection.send({ type: "hello", frames: previewing });
  $("preview").textContent = previewing ? "Pause preview" : "Resume preview";
  $("screen").hidden = !previewing;
};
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
$("voice").onchange = () => changeVoice(() => selectVoice($("voice").value));
$("recording").onchange = () => {
  const [file] = $("recording").files;
  $("recording").value = "";
  if (file) changeVoice(async () => uploadRecording(file.name.replace(/\.[^.]*$/, ""), await recordingToWav(file)));
};
addEventListener("pagehide", () => {
  microphone.stop();
  connection.disconnect();
});

connection.connect();
