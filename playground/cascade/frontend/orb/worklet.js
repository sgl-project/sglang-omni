class CaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const config = options.processorOptions || {};
    this.sourceRate = config.sourceRate || sampleRate;
    this.targetRate = config.targetRate || 16000;
    this.frameSamples = config.frameSamples || 1280;
    this.input = [];
    this.sourcePosition = 0;
    this.frame = new Int16Array(this.frameSamples);
    this.frameOffset = 0;
  }

  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (!channel) return true;
    for (let index = 0; index < channel.length; index += 1) this.input.push(channel[index]);
    const step = this.sourceRate / this.targetRate;
    while (this.sourcePosition <= this.input.length - 2) {
      const left = Math.floor(this.sourcePosition);
      const weight = this.sourcePosition - left;
      const sample = this.input[left] * (1 - weight) + this.input[left + 1] * weight;
      const clipped = Math.max(-1, Math.min(1, sample));
      this.frame[this.frameOffset] = clipped < 0 ? clipped * 32768 : clipped * 32767;
      this.frameOffset += 1;
      this.sourcePosition += step;
      if (this.frameOffset === this.frameSamples) {
        let energy = 0;
        for (const value of this.frame) energy += (value / 32768) ** 2;
        const frame = this.frame;
        this.port.postMessage({ type: "frame", frame, rms: Math.sqrt(energy / frame.length) }, [frame.buffer]);
        this.frame = new Int16Array(this.frameSamples);
        this.frameOffset = 0;
      }
    }
    const discard = Math.max(0, Math.floor(this.sourcePosition) - 1);
    if (discard) {
      this.input.splice(0, discard);
      this.sourcePosition -= discard;
    }
    return true;
  }
}

// Plays replies at exactly 1.0x: playback starts once initialSamples are queued (or the
// reply has ended), an underrun plays silence until the buffer refills, and queued audio
// is dropped only when a reply is interrupted (clear / cancel) or the session resets.
class PlaybackProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const config = options.processorOptions || {};
    this.initialSamples = config.initialSamples ?? Math.round(sampleRate * 0.3);
    this.queue = [];
    this.headOffset = 0;
    this.queuedSamples = 0;
    this.started = false;
    this.lastSample = 0;
    this.fadeRemaining = 0;
    this.fadeLength = Math.max(1, Math.round(sampleRate * 0.01));
    this.interruptFade = null;
    this.cancelledReplies = new Set();
    // Keep periodic reports for clients without a device output clock.
    this.playingId = null;
    this.playingSamples = 0;
    this.clockRunning = false;
    this.ended = false;
    this.reportEvery = Math.max(1, Math.round(sampleRate * 0.02));
    this.sinceReport = 0;
    this.port.onmessage = ({ data }) => {
      if (data.type === "push" && data.samples) {
        if (!data.samples.length || this.cancelledReplies.has(data.responseId)) return;
        if (data.spanStarts) {
          this.port.postMessage({
            type: "playback-span-queued",
            responseId: data.responseId,
            contextTime: currentFrame / sampleRate,
            spans: data.spanStarts.map(({ spanTextEnd, offsetSamples }) => ({
              spanTextEnd, queuedSamples: this.queuedSamples + offsetSamples,
            })),
          });
        }
        // Each chunk remembers its response so a cancel drops only that reply.
        data.samples.responseId = data.responseId;
        this.queue.push(data.samples);
        this.queuedSamples += data.samples.length;
        this.ended = false;
      } else if (data.type === "flush") {
        // The reply has ended: play what is left even if it is shorter than the buffer target.
        if (this.cancelledReplies.has(data.responseId)) return;
        if (!this.queue.length || !data.responseId || this.queue.at(-1).responseId === data.responseId) this.ended = true;
        if (this.queuedSamples > 0) this.started = true;
      } else if (data.type === "cancel") {
        // A manual interrupt can arrive after the server has opened the next reply.
        if (data.allQueued) {
          const queuedIds = new Set(this.queue.map(chunk => chunk.responseId));
          for (const id of queuedIds) this.cancel(id, data.fadeMs);
        }
        this.cancel(data.responseId, data.fadeMs);
      } else if (data.type === "clear") {
        if (this.queuedSamples > 0) this.report(true);
        this.drop("clear");
      } else if (data.type === "reset") {
        this.drop("reset");
        this.playingId = null;
        this.cancelledReplies.clear();
      }
    };
  }

  drop(reason) {
    this.reportClock(false, 0, reason);
    this.queue = [];
    this.headOffset = 0;
    this.queuedSamples = 0;
    this.started = false;
    this.fadeRemaining = this.fadeLength;
    this.interruptFade = null;
    this.ended = true;
  }

  report(cut) {
    if (this.playingId !== null) this.port.postMessage({ type: "played", responseId: this.playingId, samples: this.playingSamples, cut });
    this.sinceReport = 0;
  }

  reportClock(running, index, reason, fadeSamples) {
    if (running === this.clockRunning) return;
    this.clockRunning = running;
    this.port.postMessage({
      type: "playback-clock",
      responseId: this.playingId,
      samples: this.playingSamples,
      queuedSamples: this.queuedSamples,
      contextTime: (currentFrame + index) / sampleRate,
      running,
      reason,
      ...(fadeSamples === undefined ? {} : { fadeSamples }),
    });
  }

  cancel(responseId, fadeMs) {
    if (this.cancelledReplies.has(responseId)) return;
    this.cancelledReplies.add(responseId);
    if (this.cancelledReplies.size > 32) this.cancelledReplies.delete(this.cancelledReplies.values().next().value);

    if (this.clockRunning && this.playingId === responseId && fadeMs > 0) {
      const limit = Math.round(sampleRate * Math.min(fadeMs, 360) / 1000);
      let available = -this.headOffset;
      for (const chunk of this.queue) {
        if (chunk.responseId !== responseId || available >= limit) break;
        available += chunk.length;
      }
      const length = Math.min(available, limit);
      if (length > 1) {
        this.interruptFade = { remaining: length, length };
        return;
      }
    }
    if (this.clockRunning && this.playingId === responseId) this.fadeRemaining = this.fadeLength;
    this.finishCancel(responseId, 0);
  }

  // Audio of a later response keeps its place.
  finishCancel(responseId, index, fadeSamples = 0) {
    const samples = this.playingId === responseId ? this.playingSamples : 0;
    if (this.playingId === responseId) {
      this.reportClock(false, index, "cancel", fadeSamples);
      this.playingId = null;
      this.sinceReport = 0;
    }
    this.port.postMessage({ type: "played", responseId, samples, cut: true, fadeSamples });
    if (this.queue.length && this.queue[0].responseId === responseId) {
      this.headOffset = 0;
    }
    this.queue = this.queue.filter((chunk) => chunk.responseId !== responseId);
    this.queuedSamples = this.queue.reduce((total, chunk) => total + chunk.length, 0) - this.headOffset;
    if (this.queuedSamples === 0) this.started = false;
  }

  takeSample(index) {
    if (this.queuedSamples === 0) return null;
    const chunk = this.queue[0];
    if (chunk.responseId !== this.playingId) {
      this.reportClock(false, index, "response_changed");
      this.report(false);
      this.playingId = chunk.responseId;
      this.playingSamples = 0;
    }
    if (!this.clockRunning) this.reportClock(true, index);
    this.playingSamples += 1;
    const value = chunk[this.headOffset];
    this.headOffset += 1;
    this.queuedSamples -= 1;
    if (this.headOffset === chunk.length) {
      this.queue.shift();
      this.headOffset = 0;
    }
    return value;
  }

  process(_inputs, outputs) {
    const output = outputs[0][0];
    if (!this.started && this.queuedSamples > 0 && this.queuedSamples >= this.initialSamples) this.started = true;
    for (let index = 0; index < output.length; index += 1) {
      let value = 0;
      if (this.fadeRemaining > 0) {
        value = this.lastSample * (this.fadeRemaining / this.fadeLength);
        this.fadeRemaining -= 1;
      } else if (this.started) {
        const next = this.takeSample(index);
        if (next === null) {
          this.started = false;
          this.reportClock(false, index, "empty");
          this.report(false);
          if (!this.ended && this.playingId !== null) {
            this.port.postMessage({ type: "underrun", responseId: this.playingId, samples: this.playingSamples });
          }
        } else {
          value = next;
          const fade = this.interruptFade;
          if (fade) {
            fade.remaining -= 1;
            const gain = fade.remaining / (fade.length - 1);
            value *= gain * gain;
            if (fade.remaining === 0) {
              this.interruptFade = null;
              this.finishCancel(this.playingId, index + 1, fade.length);
            }
          }
          if (this.playingSamples === 1) this.report(false);
        }
      }
      output[index] = value;
      this.lastSample = value;
    }
    this.sinceReport += output.length;
    if (this.started && this.sinceReport >= this.reportEvery) this.report(false);
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
registerProcessor("playback-processor", PlaybackProcessor);
