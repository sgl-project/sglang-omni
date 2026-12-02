export class ReplyMediaGate {
  constructor({ post }) {
    this.post = post;
    this.isGating = false;
    this.waitMs = 0;
    this.replies = new Map();
    this.clear();
  }

  clear() {
    for (const reply of this.replies.values()) clearTimeout(reply.timer);
    this.replies = new Map();
    this.latestReply = null;
  }

  follow(ports, draws) {
    const waits = ports.filter((port) => "reply_media_wait_ms" in port.params && draws(port.format)).map((port) => port.params.reply_media_wait_ms);
    this.isGating = waits.length > 0;
    this.waitMs = Math.max(0, ...waits);
  }

  open(responseId) {
    this.replies.set(responseId, { isShown: !this.isGating, timer: null, samples: [], isEnded: false });
    this.latestReply = responseId;
  }

  // Note (Junnan Li): The wait runs on a timer because a hidden page gets no animation frames.
  audio(samples, responseId) {
    const reply = this.replies.get(responseId);
    if (reply && !reply.isShown) {
      reply.timer ??= setTimeout(() => this.shown(responseId), this.waitMs);
      reply.samples.push(samples);
    } else this.post({ type: "push", samples, responseId }, [samples.buffer]);
  }

  end(responseId, status) {
    const reply = this.replies.get(responseId);
    if (status === "cancelled") {
      clearTimeout(reply?.timer);
      this.replies.delete(responseId);
      this.post({ type: "cancel", responseId });
    } else if (reply && !reply.isShown && reply.samples.length > 0) reply.isEnded = true;
    else {
      this.replies.delete(responseId);
      this.post({ type: "flush", responseId });
    }
  }

  shown(responseId) {
    const reply = this.replies.get(responseId);
    if (!reply || reply.isShown) return;
    clearTimeout(reply.timer);
    reply.isShown = true;
    for (const samples of reply.samples) this.post({ type: "push", samples, responseId }, [samples.buffer]);
    reply.samples = [];
    if (reply.isEnded) {
      this.replies.delete(responseId);
      // Note (Junnan Li): A newer reply has opened the playback since, and flushing now would close it.
      if (this.latestReply === responseId) this.post({ type: "flush", responseId });
    }
  }
}
