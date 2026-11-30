// Holds a reply's audio until a renderer shows the reply's first frame of a plugin output port that follows replies
// (params.follows_replies), so the voice never leads the picture, or until the port's params.reply_media_wait_ms passes
// without one. An interrupted reply drops its held audio with its frames, by response id.
// No DOM, no audio: app.js hands it the playback worklet's postMessage; the Node tests drive it with a fake clock.

export class ReplyMediaGate {
  // now(): ms; post(message, transfer): the playback worklet's postMessage.
  constructor({ now, post }) {
    this.now = now;
    this.post = post;
    this.isGating = false;
    this.waitMs = 0;
    this.clear();
  }

  // Forgets every open reply and drops its held audio, as a hang-up or a local interrupt stops all playback.
  clear() {
    // responseId -> { isShown, sinceMs, samples, isEnded }, from the reply's response.created to its end.
    this.replies = new Map();
    this.latestReply = null;
  }

  // The plugin output ports session.updated advertised; draws(format) says whether the page renders a format. With several
  // such ports a reply waits for the longest of their waits.
  follow(ports, draws) {
    const waits = ports.filter((port) => port.params.follows_replies && draws(port.format)).map((port) => port.params.reply_media_wait_ms);
    this.isGating = waits.length > 0;
    this.waitMs = Math.max(0, ...waits);
  }

  open(responseId) {
    this.replies.set(responseId, { isShown: !this.isGating, sinceMs: null, samples: [], isEnded: false });
    this.latestReply = responseId;
  }

  audio(samples, responseId) {
    const reply = this.replies.get(responseId);
    if (reply && !reply.isShown) {
      reply.sinceMs ??= this.now();
      reply.samples.push(samples);
    } else this.post({ type: "push", samples, responseId }, [samples.buffer]);
  }

  // The reply ended: a cancelled one stops with its held audio, a completed one plays out once released.
  end(responseId, status) {
    const reply = this.replies.get(responseId);
    if (status === "cancelled") {
      this.replies.delete(responseId);
      this.post({ type: "cancel", responseId });
    } else if (reply && !reply.isShown) reply.isEnded = true;
    else {
      this.replies.delete(responseId);
      this.post({ type: "flush", responseId });
    }
  }

  // A renderer showed the reply's first frame.
  shown(responseId) {
    const reply = this.replies.get(responseId);
    if (!reply || reply.isShown) return;
    reply.isShown = true;
    for (const samples of reply.samples) this.post({ type: "push", samples, responseId }, [samples.buffer]);
    reply.samples = [];
    if (reply.isEnded) {
      this.replies.delete(responseId);
      // A newer reply has opened the playback since; flushing now would close that reply's.
      if (this.latestReply === responseId) this.post({ type: "flush", responseId });
    }
  }

  // Called every animation frame: a reply held past the wait plays without its picture.
  tick() {
    const now = this.now();
    for (const [responseId, reply] of this.replies) {
      if (!reply.isShown && reply.sinceMs !== null && now - reply.sinceMs >= this.waitMs) this.shown(responseId);
    }
  }
}
