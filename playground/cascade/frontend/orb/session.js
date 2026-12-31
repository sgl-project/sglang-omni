// Protocol state for one realtime session (native full duplex or turn based); no DOM, no audio.
// app.js wires it to the page; the Node tests drive it with a fake socket.

// The server grants the input rate in session.updated; this is only the fallback.
export const DEFAULT_INPUT_RATE = 16000;
export const PACKET_MS = 80;
const MAX_UNITS_SHOWN = 200;
const MAX_REPLIES_KEPT = 20;
const MAX_USER_ITEMS_KEPT = 20;

export function bytesToBase64(bytes) {
  let binary = "";
  const stride = 0x8000;
  for (let offset = 0; offset < bytes.length; offset += stride) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + stride));
  }
  return btoa(binary);
}

// Renderers of plugin formats, the sglang.output_chunk events, by format: the page registers the formats it draws; an unknown format is logged once and dropped.
const pluginRenderers = new Map();
const unknownPluginFormats = new Set();
export function registerPluginRenderer(format, render) {
  pluginRenderers.set(format, render);
}

export function drawsPluginFormat(format) {
  return pluginRenderers.has(format);
}

export function base64ToBytes(encoded) {
  const binary = atob(encoded);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
  return bytes;
}

// note (Haoling Pu): the server sums audio_ms chunk by chunk and the player divides its sample count once, so a reply's last point can sit a rounding error, about 1e-11 ms, past the played ms; 0.01 ms is under one 24 kHz sample.
const PLAYED_ROUNDING_MS = 0.01;

// How much of a reply's text the listener has heard: the largest text_end whose audio ends by playedMs.
export function heardTextEnd(progress, playedMs) {
  let textEnd = 0;
  for (const point of progress) {
    if (point.audioMs <= playedMs) textEnd = Math.max(textEnd, point.textEnd);
  }
  return textEnd;
}

// note (Haoling Pu): the server counts text_end in code points, while String.slice counts UTF-16 code units.
function codeUnitOffset(text, codePoints) {
  let offset = 0;
  let count = 0;
  for (const char of text) {
    if (count === codePoints) break;
    offset += char.length;
    count += 1;
  }
  return offset;
}

// A screen tag still arriving at the end of the text, such as "<scr" or "</scre".
const SCREEN_TAG_ARRIVING = String.raw`<\/?(?:s(?:c(?:r(?:e(?:e(?:n)?)?)?)?)?)?$`;
// note (Haoling Pu): a reply shows what it writes between <screen> and </screen> and never speaks it; a block still streaming runs to the end, and so does a tag still arriving.
const SCREEN_BLOCK = new RegExp(String.raw`<screen>[\s\S]*?(?:<\/screen>|$)|<\/screen>|${SCREEN_TAG_ARRIVING}`, "gi");
// The text of each screen block, without a tag still arriving at its end, and its closing tag when it has one.
const SCREEN_TEXT = new RegExp(String.raw`<screen>([\s\S]*?)(?:(<\/screen>)|${SCREEN_TAG_ARRIVING}|$)`, "gi");

// A completed timing milestone reveals the text up to its end. Endpoint-only
// milestones are useful here, even though they cannot identify an active word.
export function playingTextEnd(text, progress, playedMs, groupWords = false) {
  const offset = heardTextEnd(progress, playedMs);
  const textEnd = codeUnitOffset(text, offset);
  if (!groupWords) return textEnd;
  const point = progress.find(p => p.textEnd === offset && p.audioMs <= playedMs
    && p.aligned && Number.isInteger(p.textStart));
  if (!point) return textEnd;
  const word = timedWordRange(text, point, progress);
  return word.end > textEnd ? word.start : textEnd;
}

// Backend word intervals are half-open and offsets are Unicode code points.
// Pending text may have arrived before its timing or may still be streaming.
const captionWords = new Intl.Segmenter("zh", { granularity: "word" });
const MAX_WORD_GAP_MS = 80;

function timedWordRange(text, point, progress) {
  const start = codeUnitOffset(text, point.textStart);
  const end = codeUnitOffset(text, point.textEnd);
  const spanEnd = point.spanTextEnd;
  if (!Number.isInteger(spanEnd) || spanEnd < point.textEnd
      || end - start !== 1 || !/\p{Script=Han}/u.test(text[start])) return { start, end };
  const span = text.slice(0, codeUnitOffset(text, spanEnd));
  if ([...span].length !== spanEnd) return { start, end };
  const word = captionWords.segment(span).containing(start);
  if (!word?.isWordLike || !/^\p{Script=Han}{2,}$/u.test(word.segment)) return { start, end };
  const first = [...span.slice(0, word.index)].length;
  let previousEnd = null;
  let nextStartMs = null;
  for (let offset = first; offset < first + word.segment.length; offset++) {
    const char = progress.find(p => p.spanTextEnd === spanEnd && p.aligned
      && p.textStart === offset && p.textEnd === offset + 1
      && Number.isFinite(p.audioStartMs) && p.audioStartMs < p.audioMs);
    if (!char || (previousEnd !== null && char.audioStartMs - previousEnd > MAX_WORD_GAP_MS)) {
      return { start, end };
    }
    if (offset === point.textEnd) nextStartMs = char.audioStartMs;
    previousEnd = char.audioMs;
  }
  return { start: word.index, end: word.index + word.segment.length, nextStartMs };
}

export function currentCaptionWord(reply) {
  if (!reply || reply.stopped || !(reply.playedMs > 0)) return null;
  if (reply.status && reply.status !== "completed") return null;
  const textLength = [...reply.text].length;
  for (const point of reply.progress) {
    if (!point.aligned || !Number.isInteger(point.textStart)
      || point.textStart < 0 || point.textStart >= point.textEnd || point.textEnd > textLength
      || !Number.isFinite(point.audioStartMs) || point.audioStartMs < 0
      || point.audioStartMs >= point.audioMs || reply.playedMs < point.audioStartMs
      || reply.playedMs - point.audioMs >= MAX_WORD_GAP_MS) continue;
    const start = codeUnitOffset(reply.text, point.textStart);
    const end = codeUnitOffset(reply.text, point.textEnd);
    const group = timedWordRange(reply.text, point, reply.progress);
    const word = group.start >= (reply.captionEnd ?? 0) ? group : { start, end };
    const elapsed = (reply.playedMs - point.audioStartMs) / (point.audioMs - point.audioStartMs);
    // Keep the completed part of a grouped word visible during a short gap
    // between its characters. The fill resumes with the next character.
    if (elapsed < 1 || (Number.isFinite(word.nextStartMs) && reply.playedMs < word.nextStartMs)) {
      const fill = (start - word.start + Math.min(1, elapsed) * (end - start))
        / (word.end - word.start);
      return { start: word.start, end: word.end, fill };
    }
  }
  return null;
}

// How many UTF-16 code units two hypotheses of one utterance share from their start, counted in whole code points.
export function sharedPrefixEnd(previous, next) {
  let end = 0;
  for (const char of next) {
    if (!previous.startsWith(char, end)) break;
    end += char.length;
  }
  return end;
}

// The recognizer ends every hypothesis as if the utterance ended there; the next one takes that punctuation back.
const HYPOTHESIS_END = /[\s.,;:!?。，、；：！？…]+$/u;

export class DuplexSession {
  // transport(event) sends one JSON-serialisable client event; now() returns ms.
  constructor({ transport, now, outputModalities = ["audio"], instructions = "", extension = null, turnDetection = null, listeners = {} }) {
    this.transport = transport;
    this.now = now;
    this.outputModalities = outputModalities;
    this.instructions = instructions;
    this.extension = extension;
    this.turnDetection = turnDetection;
    this.listeners = listeners;
    this.state = "connecting";
    this.sessionId = null;
    this.granted = null;
    this.eventSequence = 0;
    this.trace = [];
    this.packets = [];
    this.nextSeq = 0;
    this.sentSamples = 0;
    this.pending = new Int16Array(0);
    this.inputPaused = false;
    this.abandoned = new Set();
    this.units = [];
    this.unitAudio = new Map();
    this.responseOpen = false;
    this.responseId = null;
    // Turn-based servers report the user's speech from their VAD.
    this.userSpeaking = false;
    this.transcript = "";
    // Per user item: its transcript so far, how much of it the latest hypothesis kept from the one before, whether it is final,
    // when the client sent the utterance's first audio and how long after that its first words arrived.
    this.userItems = new Map();
    // The conversation in the order its lines began: one line per user utterance with words and one per reply with text.
    this.lines = [];
    this.lastFirstTextMs = null;
    this.lastLatencyMs = null;
    this.playbackUnderruns = [];
    this.playbackUnderrunCount = 0;
    this.errors = [];
    this.drained = null;
    this.closeReason = null;
    // Per response: its text, item, the server's sglang.response.progress points and how much of its audio has played.
    this.replies = new Map();
    this.lastReplyId = null;
    this.screenReplyId = null;
    this.image = null;
    this.frameFeed = null;
    this.framesInFlight = new Set();
  }

  get unitMs() {
    return this.granted.native_unit_ms;
  }

  get inputClockMs() {
    return ((this.sentSamples + this.pending.length) * 1000) / this.inputRate;
  }

  reply(responseId) {
    return this.replies.get(responseId) || null;
  }

  // Characters of a reply's text the listener has heard; fixed once the reply stops playing.
  heardEnd(responseId) {
    const reply = this.reply(responseId);
    return reply ? Math.min(heardTextEnd(reply.progress, reply.playedMs + PLAYED_ROUNDING_MS), reply.text.length) : 0;
  }

  // The voice caption follows the player. A completed reply can reveal its
  // untimed tail after the player consumes all of the audio that was queued.
  advanceCaption(reply) {
    if (reply.stopped || (reply.status !== null && reply.status !== "completed")) return;
    const audioOutput = this.outputModalities.includes("audio");
    const fullyPlayed = reply.status === "completed" && reply.queuedMs > 0
      && reply.playedMs + PLAYED_ROUNDING_MS >= reply.queuedMs;
    const end = !audioOutput || fullyPlayed
      ? reply.text.length
      : playingTextEnd(reply.text, reply.progress, reply.playedMs + PLAYED_ROUNDING_MS, true);
    // Late progress cannot take away text that playback already completed.
    reply.captionEnd = Math.max(reply.captionEnd, end);
  }

  captionParts(responseId) {
    const reply = this.reply(responseId);
    if (!reply) return { heard: "", pending: "" };
    const cut = (reply.status !== null && reply.status !== "completed") || reply.stopped;
    let end = reply.captionEnd;
    if (cut && this.outputModalities.includes("audio")) {
      if (reply.playedMs <= 0) end = 0;
      else if (reply.keptEnd !== null) end = codeUnitOffset(reply.text, reply.keptEnd);
    }
    // Screen blocks turn into spaces of the same length, so the offsets into the reply still fit.
    const spoken = this.skipsScreenBlocks ? reply.text.replace(SCREEN_BLOCK, (block) => " ".repeat(block.length)) : reply.text;
    return { heard: spoken.slice(0, end), pending: cut ? "" : spoken.slice(end) };
  }

  queued(responseId, audioMs) {
    const reply = this.reply(responseId);
    if (reply) reply.queuedMs += audioMs;
  }

  dismissScreen() {
    if (!this.screenReplyId) return;
    this.screenReplyId = null;
    this.emit("screenDismissed");
  }

  // What the screen shows when the reply audio skips screen blocks: the played screen blocks of the latest reply
  // that has any, and whether a newer turn has started since. A block has played once a progress point past its
  // closing tag has played, or, after a cut, once its closing tag lies in the prefix the server's history kept, which
  // is when that history keeps it whole, so a reply cut before or inside its block never shows it. A block the reply
  // left open ends with the reply once it has completed.
  get screen() {
    for (const [responseId, reply] of [...this.replies.entries()].reverse()) {
      const earlier = responseId !== this.screenReplyId;
      if (reply.screen) return { text: reply.screen, earlier };
      if (!this.skipsScreenBlocks) continue;
      const cut = (reply.status !== null && reply.status !== "completed") || reply.stopped;
      let reachedEnd;
      if (cut && reply.keptEnd !== null) {
        reachedEnd = reply.keptEnd;
      } else {
        reachedEnd = heardTextEnd(reply.progress, reply.playedMs + PLAYED_ROUNDING_MS);
      }
      const reached = codeUnitOffset(reply.text, reachedEnd);
      // note (Haoling Pu): the server reports a progress point at each line of a block, so a block is matched in the whole text, not in the played prefix, where a block cut short would match as one ending there.
      const blocks = [...reply.text.matchAll(SCREEN_TEXT)]
        .filter((match) => (match[2] !== undefined || reply.status === "completed") && match.index + match[0].length <= reached)
        .map((match) => match[1].trim())
        .filter(Boolean);
      if (blocks.length) return { text: blocks.join("\n\n"), earlier };
    }
    return { text: "", earlier: false };
  }

  userItem(itemId) {
    if (!this.userItems.has(itemId)) {
      this.userItems.set(itemId, { text: "", stableEnd: 0, final: false, speechSentMs: null, firstTextMs: null });
      if (this.userItems.size > MAX_USER_ITEMS_KEPT) this.userItems.delete(this.userItems.keys().next().value);
    }
    return this.userItems.get(itemId);
  }

  // The words of a user utterance, partial or final. A partial carries the whole hypothesis so far and replaces the one before it,
  // since the recognizer rewrites its tail; the part both share is the stable one. A partial is shown without the punctuation
  // at its end, which only the final transcript settles. An utterance without words has no line.
  setUserText(itemId, transcript, final) {
    const index = this.lines.findIndex((line) => line.role === "user" && line.id === itemId);
    // A final line outlives the bounded cache of live hypotheses.
    if (index >= 0 && this.lines[index].final) return;
    const item = this.userItem(itemId);
    if (item.final) return;
    const text = final ? transcript : transcript.replace(HYPOTHESIS_END, "");
    item.stableEnd = final ? text.length : sharedPrefixEnd(item.text, text);
    item.text = text;
    item.final = final;
    if (!text.trim()) {
      if (index >= 0) this.lines.splice(index, 1);
    } else if (index >= 0) {
      this.lines[index].text = text;
      this.lines[index].final = final;
    } else {
      if (item.speechSentMs !== null && item.firstTextMs === null) {
        // The wait for the first words, on the trace row of the event that carried them.
        item.firstTextMs = this.now() - item.speechSentMs;
        this.lastFirstTextMs = item.firstTextMs;
        this.trace[this.trace.length - 1].first_text_ms = item.firstTextMs;
      }
      this.lines.push({ role: "user", id: itemId, text, final });
    }
    this.emit("userText", itemId);
  }

  // What the caption shows of the user's words: the latest utterance, until a reply's text follows it.
  // The tail is the part the latest hypothesis changed, which the next one may change again.
  get userCaption() {
    const line = this.lines.at(-1);
    if (!line || line.role !== "user") return null;
    const item = this.userItems.get(line.id);
    if (!item) return null;
    return { id: line.id, stable: item.text.slice(0, item.stableEnd), tail: item.text.slice(item.stableEnd), final: item.final };
  }

  // The player's count of a reply's audio; a cut reply tells the server how much was heard.
  played(responseId, playedMs, cut) {
    const reply = this.reply(responseId);
    if (!reply || reply.stopped) return;
    reply.playedMs = Math.max(reply.playedMs, playedMs);
    if (cut) {
      // Capture the final player position without taking the normal completion
      // shortcut. The server can replace this estimate with the prefix it kept.
      reply.captionEnd = Math.max(
        reply.captionEnd,
        playingTextEnd(reply.text, reply.progress, reply.playedMs),
      );
      reply.stopped = true;
      if (this.state === "ready" && this.granted.supports_truncate && reply.itemId) {
        this.send("conversation.item.truncate", { item_id: reply.itemId, content_index: 0, audio_end_ms: reply.playedMs });
      }
    } else {
      this.advanceCaption(reply);
    }
    this.emit("played", responseId);
  }

  underrun(responseId, playedMs) {
    this.playbackUnderrunCount += 1;
    if (this.playbackUnderruns.length === 100) this.playbackUnderruns.shift();
    this.playbackUnderruns.push({ responseId, playedMs });
    this.emit("underrun", responseId);
  }

  // note (Haoling Pu): only a turn-based server stops its open reply on response.cancel; the player's truncate then cuts its history.
  cancelReply() {
    if (this.state === "ready" && this.turnBased && this.responseOpen) this.send("response.cancel");
  }

  get turnBased() {
    return Boolean(this.granted) && this.granted.interaction === "turn_based";
  }

  // note (Haoling Pu): only a profile whose reply audio skips screen blocks has a screen; in any other a screen tag is spoken, so the caption keeps it.
  get skipsScreenBlocks() {
    return Boolean(this.granted) && this.granted.skips_screen_blocks === true;
  }

  // The plugin output ports the server granted; a Session without any sends no such key.
  get pluginOutputPorts() {
    return this.granted.plugin_output_ports || [];
  }

  // Input PCM rate the server granted; the microphone is resampled to it.
  get inputRate() {
    const format = this.granted && this.granted.input_audio_format;
    return format && format.rate ? format.rate : DEFAULT_INPUT_RATE;
  }

  get packetSamples() {
    return Math.round((this.inputRate * PACKET_MS) / 1000);
  }

  get outputRate() {
    const format = this.granted && this.granted.output_audio_format;
    return format && format.rate ? format.rate : 24000;
  }

  emit(name, payload) {
    const listener = this.listeners[name];
    if (listener) listener(payload);
  }

  record(direction, event, extra = null) {
    this.trace.push({ direction, time_s: this.now() / 1000, event, ...extra });
  }

  send(type, payload = {}, traced = null) {
    const event = { type, event_id: `web-${++this.eventSequence}`, ...payload };
    this.record("send", traced ? traced(event) : event);
    this.transport(event);
    return event;
  }

  // Microphone or file PCM16 at 16 kHz, any length; sent as 80 ms packets.
  pushInput(samples) {
    if (this.state !== "ready") return 0;
    const merged = new Int16Array(this.pending.length + samples.length);
    merged.set(this.pending);
    merged.set(samples, this.pending.length);
    let offset = 0;
    let sent = 0;
    const size = this.packetSamples;
    while (merged.length - offset >= size) {
      this.queuePacket(merged.slice(offset, offset + size));
      offset += size;
      sent += 1;
    }
    this.pending = merged.slice(offset);
    this.pump();
    this.maybeCaptureFrame();
    return sent;
  }

  maybeCaptureFrame() {
    if (!this.image || !this.frameFeed || this.inputPaused || this.state !== "ready") return;
    this.frameFeed.tick(this.inputClockMs, this.unitMs, (frame, tMs) => frame && this.sendFrame(frame, tMs), (error) => this.emit("warning", `camera frame: ${error.message}`));
  }

  sendFrame(frame, tMs) {
    const unit = Math.floor(tMs / this.unitMs);
    if (this.state !== "ready" || this.inputClockMs >= (unit + 1) * this.unitMs) return;
    const event = this.send("sglang.input_image.append", { image: frame.base64, sglang: { t_ms: tMs } }, (sent) => ({ ...sent, image: `<${frame.bytes} bytes>` }));
    this.framesInFlight.add(event.event_id);
  }

  queuePacket(pcm) {
    const seq = this.nextSeq++;
    const tStartMs = (this.sentSamples * 1000) / this.inputRate;
    this.sentSamples += pcm.length;
    this.packets.push({ seq, tStartMs, samples: pcm.length, pcm, sendMs: null, eventId: null, acked: false });
  }

  pump() {
    if (this.inputPaused || this.state !== "ready") return;
    for (const packet of this.packets) {
      if (packet.eventId !== null) continue;
      const event = this.send("input_audio_buffer.append", {
        audio: bytesToBase64(new Uint8Array(packet.pcm.buffer, packet.pcm.byteOffset, packet.pcm.byteLength)),
        sglang: { seq: packet.seq, t_start_ms: packet.tStartMs },
      });
      packet.eventId = event.event_id;
      packet.sendMs = this.now();
    }
  }

  endInput() {
    if (this.state !== "ready") return;
    if (this.pending.length) {
      this.queuePacket(this.pending);
      this.pending = new Int16Array(0);
    }
    this.pump();
    this.send("sglang.input_audio.end");
    this.state = "ending";
    this.emit("state", this.state);
  }

  close() {
    if (["closing", "closed"].includes(this.state)) return;
    this.send("session.close");
    this.state = "closing";
    this.emit("state", this.state);
  }

  // Everything this session sent and received, audio included and plugin payloads by their size, for replaying a report offline.
  exportTrace() {
    return JSON.stringify({ session_id: this.sessionId, granted: this.granted, close_reason: this.closeReason, trace: this.trace });
  }

  packetFor(eventId) {
    return this.packets.find((packet) => packet.eventId === eventId) || null;
  }

  // Last input packet whose audio overlaps [.., endMs): the unit could not complete earlier.
  lastPacketBefore(endMs) {
    let found = null;
    for (const packet of this.packets) {
      if (packet.tStartMs < endMs - 1e-6 && packet.sendMs !== null) found = packet;
      else if (packet.tStartMs >= endMs) break;
    }
    return found;
  }

  handle(event, receivedMs) {
    // note (ratish): A plugin chunk is traced with the size of its payload, as the pictures of a call would otherwise stay in memory until it ends.
    if (event.type === "sglang.output_chunk" && event.payload_b64) {
      const { payload_b64: payload, ...traced } = event;
      this.record("receive", { ...traced, payload_b64_length: payload.length });
    } else this.record("receive", event);
    const extension = event.sglang || {};
    switch (event.type) {
      case "session.created": {
        this.sessionId = event.session && event.session.id;
        this.state = "negotiating";
        const session = { output_modalities: this.outputModalities };
        if (this.instructions) session.instructions = this.instructions;
        if (this.turnDetection) session.audio = { input: { turn_detection: this.turnDetection } };
        if (this.extension && Object.keys(this.extension).length) session.sglang = this.extension;
        this.send("session.update", { session });
        break;
      }
      case "session.updated": {
        this.granted = event.session.sglang.granted;
        for (const rejection of this.granted.rejections || []) {
          this.emit("warning", `setting ${rejection.field} not applied: ${rejection.reason}`);
        }
        const inputRate = this.granted.input_audio_format && this.granted.input_audio_format.rate;
        if (!(inputRate > 0)) {
          this.fail(`server granted no usable input rate (${inputRate})`);
          break;
        }
        if (this.state === "negotiating") this.state = "ready";
        if (this.granted.input_modalities?.includes("image")) {
          const format = this.granted.input_image_format;
          this.image = { format: format.types[0], maxBytes: format.max_bytes };
        }
        this.emit("granted", this.granted);
        break;
      }
      case "sglang.input_audio.accepted": {
        const packet = this.packetFor(event.client_event_id);
        if (packet) {
          // Acked packets are kept for latency lookups only; drop their PCM.
          packet.acked = true;
          packet.pcm = null;
        }
        break;
      }
      case "sglang.input_image.accepted":
        this.framesInFlight.delete(event.client_event_id);
        break;
      case "input_audio_buffer.speech_started": {
        this.userSpeaking = true;
        this.dismissScreen();
        // The packet that carried the utterance's first audio: its send time is where the wait for the first words starts.
        const packet = Number.isFinite(event.audio_start_ms) ? this.lastPacketBefore(event.audio_start_ms + 1e-3) : null;
        if (event.item_id && packet) this.userItem(event.item_id).speechSentMs = packet.sendMs;
        break;
      }
      case "input_audio_buffer.speech_stopped":
        this.userSpeaking = false;
        break;
      case "conversation.item.input_audio_transcription.delta":
        if (event.item_id) this.setUserText(event.item_id, event.delta || "", false);
        break;
      case "conversation.item.input_audio_transcription.completed":
        if (event.item_id) this.setUserText(event.item_id, event.transcript || "", true);
        break;
      case "response.created":
        this.responseOpen = true;
        this.responseId = (event.response && event.response.id) || null;
        this.replies.set(this.responseId, { text: "", screen: "", itemId: null, progress: [], playedMs: 0, queuedMs: 0, captionEnd: 0, stopped: false, status: null, keptEnd: null });
        this.lastReplyId = this.responseId;
        this.screenReplyId = this.responseId;
        if (this.replies.size > MAX_REPLIES_KEPT) this.replies.delete(this.replies.keys().next().value);
        this.emit("response", { open: true, id: this.responseId });
        break;
      case "response.output_audio.delta": {
        const bytes = base64ToBytes(event.delta || "");
        const unitId = extension.unit_id || "unknown";
        this.unitAudio.set(unitId, (this.unitAudio.get(unitId) || 0) + bytes.byteLength / 2);
        const reply = this.reply(event.response_id);
        if (reply) reply.itemId = event.item_id;
        this.emit("audio", { bytes, responseId: event.response_id || this.responseId, receivedMs });
        break;
      }
      case "response.output_text.delta":
      case "response.output_audio_transcript.delta": {
        this.transcript += event.delta || "";
        const reply = this.reply(event.response_id);
        if (reply) {
          reply.text += event.delta || "";
          this.advanceCaption(reply);
        }
        if (event.delta) {
          const id = event.response_id || this.responseId;
          const line = this.lines.findLast((candidate) => candidate.role === "assistant" && candidate.id === id);
          if (line) line.text += event.delta;
          else this.lines.push({ role: "assistant", id, text: event.delta });
        }
        this.emit("text", event.delta || "");
        break;
      }
      case "sglang.response.progress": {
        const reply = this.reply(event.response_id);
        if (reply && !reply.stopped && (reply.status === null || reply.status === "completed")
          && Number.isInteger(event.text_end) && event.text_end >= 0
          && Number.isFinite(event.audio_ms) && event.audio_ms >= 0) {
          reply.progress.push({
            textStart: event.text_start,
            textEnd: event.text_end,
            spanTextEnd: event.span_text_end,
            audioStartMs: event.audio_start_ms,
            audioMs: event.audio_ms,
            aligned: event.aligned === true,
          });
          this.advanceCaption(reply);
        }
        this.emit("progress", event.response_id);
        break;
      }
      case "sglang.response.screen": {
        const reply = this.reply(event.response_id);
        if (reply && !reply.stopped && !reply.screen && (reply.status === null || reply.status === "completed")) {
          reply.screen = event.text;
          this.emit("progress", event.response_id);
        }
        break;
      }
      case "sglang.response.heard": {
        const reply = this.reply(event.response_id);
        if (reply) reply.keptEnd = event.text_end;
        this.emit("progress", event.response_id);
        break;
      }
      case "response.done": {
        const reply = this.reply(event.response && event.response.id);
        if (reply) {
          reply.status = event.response.status || null;
          this.advanceCaption(reply);
        }
        this.responseOpen = false;
        this.responseId = null;
        if (this.transcript && !this.transcript.endsWith("\n")) this.transcript += "\n";
        this.emit("response", { open: false, id: event.response && event.response.id, status: event.response && event.response.status });
        break;
      }
      case "sglang.output_chunk": {
        const render = pluginRenderers.get(event.format);
        if (render) render(event, this);
        else if (!unknownPluginFormats.has(event.format)) {
          unknownPluginFormats.add(event.format);
          console.info(`no renderer for plugin format ${event.modality}/${event.format}; registerPluginRenderer(format, render) adds one`);
        }
        break;
      }
      case "sglang.unit.done":
        this.completeUnit(event);
        break;
      case "sglang.input_audio.ended":
        this.emit("state", this.state);
        break;
      case "sglang.input_audio.drained":
        this.drained = event;
        this.emit("drained", event);
        this.close();
        break;
      case "error":
        this.handleError(event);
        break;
      case "session.closed":
        this.state = "closed";
        this.closeReason = event.reason || "unknown";
        this.emit("state", this.state);
        break;
      default:
        break;
    }
    return event;
  }

  completeUnit(event) {
    const extension = event.sglang || {};
    const unitId = event.unit_id || extension.unit_id;
    const media = extension.media_time || null;
    const audioSamples = this.unitAudio.get(unitId) || 0;
    this.unitAudio.delete(unitId);
    // The shared runtime reports `decision` when server timing is on; otherwise infer from audio.
    const decision = event.decision && event.decision !== "unknown"
      ? event.decision
      : audioSamples > 0 ? "speak" : "listen";
    let latencyMs = null;
    if (media) {
      const packet = this.lastPacketBefore(media.t_start_ms + Math.max(media.duration_ms, 1e-3));
      if (packet) latencyMs = this.now() - packet.sendMs;
    }
    if (latencyMs !== null) this.lastLatencyMs = latencyMs;
    const unit = {
      unitId,
      decision,
      inferred: !event.decision || event.decision === "unknown",
      audioMs: (audioSamples * 1000) / this.outputRate,
      mediaStartMs: media ? media.t_start_ms : null,
      mediaDurationMs: media ? media.duration_ms : null,
      latencyMs,
      computeMs: Number.isFinite(event.compute_ms) ? event.compute_ms : null,
    };
    this.units.push(unit);
    if (this.units.length > MAX_UNITS_SHOWN) this.units.splice(0, this.units.length - MAX_UNITS_SHOWN);
    if (this.inputPaused) {
      this.inputPaused = false;
      this.pump();
    }
    this.emit("unit", unit);
  }

  handleError(event) {
    const error = event.error || {};
    const extension = event.sglang || {};
    if (!extension.fatal && error.event_id && this.abandoned.has(error.event_id)) return;
    if (!extension.fatal && this.framesInFlight.delete(error.event_id)) {
      // note (wenyao): a frame too late or one too many for its unit is dropped and the audio goes on; a warning for each would cover the page, as frames come five times a second.
      this.errors.push(error);
      return;
    }
    const packet = error.event_id ? this.packetFor(error.event_id) : null;
    if (!extension.fatal && packet && error.code === "buffer_overflow") {
      // pressure_policy "reject": rewind to the first unacked packet and resend
      // after the next unit completes. Appends already in flight will be
      // rejected as non-contiguous; their errors are ignored.
      this.inputPaused = true;
      for (const pending of this.packets) {
        if (!pending.acked && pending.eventId !== null) {
          this.abandoned.add(pending.eventId);
          pending.eventId = null;
          pending.sendMs = null;
        }
      }
      this.emit("warning", `append seq ${packet.seq} rejected (buffer_overflow); resending after the next unit`);
      return;
    }
    this.errors.push(error);
    if (extension.fatal) {
      this.state = "error";
      this.emit("state", this.state);
    }
    this.emit("warning", `${error.code || "error"}: ${error.message || "unknown error"}`);
  }

  fail(message) {
    this.errors.push({ code: "client", message });
    this.emit("warning", message);
    this.close();
  }

  traceJsonl() {
    return this.trace.map((row) => JSON.stringify(row)).join("\n") + (this.trace.length ? "\n" : "");
  }
}
