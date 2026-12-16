export class ReplyMediaGate {
  constructor({ post, record, isPageHidden }) {
    this.post = post;
    this.record = record;
    this.isPageHidden = isPageHidden;
    this.isGating = false;
    this.waitMs = 0;
    this.replies = new Map();
  }

  clear() {
    for (const reply of this.replies.values()) clearTimeout(reply.timer);
    this.replies = new Map();
  }

  follow(ports, draws) {
    const waits = ports.filter((port) => "reply_media_wait_ms" in port.params && draws(port.format)).map((port) => port.params.reply_media_wait_ms);
    this.isGating = waits.length > 0;
    this.waitMs = Math.max(0, ...waits);
  }

  open(responseId) {
    this.replies.set(responseId, { isHeld: this.isGating && !this.isPageHidden(), timer: null, samples: [], isEnded: false });
  }

  // note (ratish): A hidden page draws no frame, so no reply waits for one: the held replies play, and none that opens is held until the page shows again.
  pageHidden() {
    for (const responseId of this.replies.keys()) this.release(responseId, "hidden");
  }

  audio(samples, responseId) {
    const reply = this.replies.get(responseId);
    if (reply && reply.isHeld) {
      reply.timer ??= setTimeout(() => this.release(responseId, "wait"), this.waitMs);
      reply.samples.push(samples);
    } else this.post({ type: "push", samples, responseId }, [samples.buffer]);
  }

  end(responseId, status) {
    const reply = this.replies.get(responseId);
    if (status === "cancelled") {
      clearTimeout(reply?.timer);
      this.replies.delete(responseId);
      this.post({ type: "cancel", responseId });
    } else if (reply && reply.isHeld && reply.samples.length > 0) reply.isEnded = true;
    else {
      this.replies.delete(responseId);
      this.post({ type: "flush", responseId });
    }
  }

  // Note (Junnan Li): A full-duplex model's one response starts with the session and its frames name no response, so the first picture starts the voice, and both run on from there on their own stamps.
  pictureStarted() {
    for (const responseId of this.replies.keys()) this.release(responseId, "frame");
  }

  shown(responseId) {
    this.release(responseId, "frame");
  }

  // note (ratish): The session trace keeps what ended each wait; a wait that runs out on every reply means no frame is shown.
  release(responseId, cause) {
    const reply = this.replies.get(responseId);
    if (!reply || !reply.isHeld) return;
    clearTimeout(reply.timer);
    reply.isHeld = false;
    this.record({ type: "reply_media.release", responseId, cause });
    for (const samples of reply.samples) this.post({ type: "push", samples, responseId }, [samples.buffer]);
    reply.samples = [];
    if (reply.isEnded) {
      this.replies.delete(responseId);
      this.post({ type: "flush", responseId });
    }
  }
}
