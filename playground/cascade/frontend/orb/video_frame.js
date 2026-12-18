import { base64ToBytes } from "./session.js";

export const JPEG_FRAME = "jpeg_frame";

// note (wenyao): Already buffered device audio still plays through a pause.
function holdsFirstPicture(reply) {
  return reply?.paused && reply.playedMs === 0;
}

export class VideoFrameView {
  constructor(canvas, { now = () => performance.now(), reply = () => null, record = () => {}, onReplyShown = () => {}, decode = null, onError = (error) => console.error("jpeg_frame decode failed", error) } = {}) {
    this.canvas = canvas;
    this.now = now;
    this.reply = reply;
    this.record = record;
    this.onReplyShown = onReplyShown;
    this.onError = onError;
    this.decode = decode || ((bytes) => createImageBitmap(new Blob([bytes], { type: "image/jpeg" })));
    this.sequence = 0;
    this.reset();
  }

  push(event) {
    if (event.response_id && this.dropped.has(event.response_id)) return;
    const responseId = event.response_id || null;
    if (this.originMs === null || (responseId && !this.firstFrameMs.has(responseId))) {
      this.originMs = ((responseId && this.voiceStartedAtMs.get(responseId)) ?? this.now()) - event.t_start_ms;
      for (const entry of this.queue) entry.atMs = this.originMs + entry.startMs;
      this.firstFrameMs.set(responseId, event.t_start_ms);
    }
    const bytes = event.payload_b64 ? base64ToBytes(event.payload_b64) : new Uint8Array(0);
    this.queue.push({ atMs: this.originMs + event.t_start_ms, startMs: event.t_start_ms, bytes, responseId });
    // note (ratish): A hidden page draws nothing and still receives every frame, so the frames that came due leave the queue here and only their newest picture is kept.
    this.takeDue();
  }

  get playingId() {
    const reply = this.reply(this.activeId);
    return reply && reply.playedMs < reply.queuedMs ? this.activeId : null;
  }

  takeDue() {
    const now = this.now();
    while (this.queue.length) {
      const entry = this.queue[0];
      const reply = this.reply(entry.responseId);
      if (reply) {
        if (this.activeId !== entry.responseId && this.playingId) break;
        // note (wenyao): Frame zero releases held audio, and the mouth can keep closing after the last sample.
        const tailMs = reply.status && !reply.paused && reply.playedMs >= reply.queuedMs ? now - reply.playedAtMs : 0;
        const offsetMs = entry.startMs - this.firstFrameMs.get(entry.responseId);
        if (holdsFirstPicture(reply) || offsetMs > reply.playedMs + tailMs) break;
      } else if (entry.atMs > now) break;
      this.queue.shift();
      if (reply && this.activeId !== entry.responseId) {
        if (this.activeId) this.drop(this.activeId);
        this.activeId = entry.responseId;
      }
      // Note (Junnan Li): An empty frame keeps the previous picture.
      if (entry.bytes.length) this.duePicture = entry;
    }
  }

  voiceStarted(responseId) {
    if (this.reply(responseId) && !this.dropped.has(responseId)) this.activeId = responseId;
    if (!this.voiceStartedAtMs.has(responseId)) this.voiceStartedAtMs.set(responseId, this.now());
  }

  due() {
    this.takeDue();
    const picture = this.duePicture;
    if (holdsFirstPicture(this.reply(picture?.responseId))) return null;
    this.duePicture = null;
    return picture;
  }

  drop(responseId) {
    this.dropped.add(responseId);
    this.queue = this.queue.filter((entry) => entry.responseId !== responseId);
    if (this.duePicture !== null && this.duePicture.responseId === responseId) this.duePicture = null;
    if (this.activeId === responseId) this.activeId = null;
  }

  reset() {
    this.queue = [];
    this.duePicture = null;
    this.activeId = null;
    this.originMs = null;
    this.firstFrameMs = new Map();
    this.voiceStartedAtMs = new Map();
    this.shown = new Set();
    this.dropped = new Set();
    // Note (Junnan Li): The newest decode wins; an older one finishing later is not drawn.
    this.sequence++;
  }

  draw() {
    const frame = this.due();
    if (frame === null) return;
    const { responseId, startMs } = frame;
    const sequence = ++this.sequence;
    this.decode(frame.bytes).then((picture) => {
      try {
        if (sequence !== this.sequence || this.dropped.has(responseId)) return;
        const reply = this.reply(responseId);
        if (holdsFirstPicture(reply)) {
          this.duePicture ??= frame;
          return;
        }
        this.canvas.width = picture.width;
        this.canvas.height = picture.height;
        this.canvas.getContext("2d").drawImage(picture, 0, 0);
        this.canvas.hidden = false;
        this.record({
          type: "avatar.frame", response_id: responseId, t_start_ms: startMs,
          frame_ms: reply ? startMs - this.firstFrameMs.get(responseId) : null, played_ms: reply?.playedMs ?? null,
        });
        if (responseId && !this.shown.has(responseId)) {
          this.shown.add(responseId);
          this.onReplyShown(responseId);
        }
      } finally {
        picture.close?.();
      }
    }).catch((error) => this.onError(error));
  }
}

export function jpegFrameRenderer(view) {
  return (event) => view.push(event);
}
