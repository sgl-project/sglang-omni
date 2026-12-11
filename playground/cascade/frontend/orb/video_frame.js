import { base64ToBytes } from "./session.js";

export const JPEG_FRAME = "jpeg_frame";

export class VideoFrameView {
  constructor(canvas, { now = () => performance.now(), onReplyShown = () => {}, decode = null, onError = (error) => console.error("jpeg_frame decode failed", error) } = {}) {
    this.canvas = canvas;
    this.now = now;
    this.onReplyShown = onReplyShown;
    this.onError = onError;
    this.decode = decode || ((bytes) => createImageBitmap(new Blob([bytes], { type: "image/jpeg" })));
    this.reset();
  }

  push(event) {
    if (event.response_id && this.dropped.has(event.response_id)) return;
    const responseId = event.response_id || null;
    // note (ratish): A reply's frames are timed from the start of its voice, which its first frame releases unless the wait did, so a late first frame of the Session delays no later reply.
    if (this.originMs === null || (responseId && !this.timed.has(responseId))) {
      this.originMs = ((responseId && this.voiceStartedAtMs.get(responseId)) ?? this.now()) - event.t_start_ms;
      for (const entry of this.queue) entry.atMs = this.originMs + entry.startMs;
      this.timed.add(responseId);
    }
    const bytes = event.payload_b64 ? base64ToBytes(event.payload_b64) : new Uint8Array(0);
    this.queue.push({ atMs: this.originMs + event.t_start_ms, startMs: event.t_start_ms, bytes, responseId });
    // note (ratish): A hidden page draws nothing and still receives every frame, so the frames that came due leave the queue here and only their newest picture is kept.
    this.takeDue();
  }

  takeDue() {
    const now = this.now();
    const voiceMs = this.voiceMs === null ? null : this.voiceMs + (this.voicePlaying ? now - this.voiceAtMs : 0);
    while (this.queue.length && (voiceMs === null ? this.queue[0].atMs <= now : this.queue[0].startMs <= voiceMs)) {
      const entry = this.queue.shift();
      // Note (Junnan Li): An empty frame keeps the previous picture.
      if (entry.bytes.length) this.duePicture = entry;
      if (entry.responseId && !this.shown.has(entry.responseId)) this.dueReplies.add(entry.responseId);
    }
  }

  // Note (Junnan Li): Where the page reports where playback is, frames follow the voice's played position, so a stall in the audio stalls the picture instead of letting it run ahead.
  voiceAt(mediaMs, playing) {
    this.voiceMs = mediaMs;
    this.voiceAtMs = this.now();
    this.voicePlaying = playing;
  }

  voiceStarted(responseId) {
    if (!this.voiceStartedAtMs.has(responseId)) this.voiceStartedAtMs.set(responseId, this.now());
  }

  due() {
    this.takeDue();
    for (const responseId of this.dueReplies) {
      this.shown.add(responseId);
      // Note (Junnan Li): The media gate plays the reply's audio from here, so voice and lips start together.
      this.onReplyShown(responseId);
    }
    this.dueReplies.clear();
    const picture = this.duePicture;
    this.duePicture = null;
    return picture === null ? null : picture.bytes;
  }

  drop(responseId) {
    this.dropped.add(responseId);
    this.queue = this.queue.filter((entry) => entry.responseId !== responseId);
    if (this.duePicture !== null && this.duePicture.responseId === responseId) this.duePicture = null;
    this.dueReplies.delete(responseId);
  }

  reset() {
    this.queue = [];
    this.duePicture = null;
    this.dueReplies = new Set();
    this.originMs = null;
    this.timed = new Set();
    this.voiceStartedAtMs = new Map();
    this.voiceMs = null;
    this.shown = new Set();
    this.dropped = new Set();
    // Note (Junnan Li): The newest decode wins; an older one finishing later is not drawn.
    this.sequence = 0;
  }

  draw() {
    const bytes = this.due();
    if (bytes === null) return;
    const sequence = ++this.sequence;
    this.decode(bytes).then((picture) => {
      if (sequence === this.sequence) {
        this.canvas.width = picture.width;
        this.canvas.height = picture.height;
        this.canvas.getContext("2d").drawImage(picture, 0, 0);
        this.canvas.hidden = false;
      }
      // Note (Junnan Li): An ImageBitmap holds its pixels until closed, drawn or not.
      if (picture.close) picture.close();
    }).catch((error) => this.onError(error));
  }
}

export function jpegFrameRenderer(view) {
  return (event) => view.push(event);
}
