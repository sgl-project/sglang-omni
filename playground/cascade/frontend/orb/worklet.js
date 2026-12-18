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
    this.initialSamples = config.initialSamples || Math.round(sampleRate * 0.3);
    this.queue = [];
    this.headOffset = 0;
    this.queuedSamples = 0;
    this.started = false;
    this.lastSample = 0;
    this.fadeRemaining = 0;
    this.fadeLength = Math.max(1, Math.round(sampleRate * 0.01));
    // Samples played of the current response.
    this.playingId = null;
    this.playingSamples = 0;
    this.reportEvery = Math.round(sampleRate / 10);
    this.sinceReport = 0;
    this.pausedId = null;
    this.port.onmessage = ({ data }) => {
      if (data.type === "push" && data.samples) {
        this.avatar = data.avatar;
        // Each chunk remembers its response so a cancel drops only that reply.
        data.samples.responseId = data.responseId;
        this.queue.push(data.samples);
        this.queuedSamples += data.samples.length;
      } else if (data.type === "flush") {
        // The reply has ended: play what is left even if it is shorter than the buffer target.
        if (this.queuedSamples > 0) this.started = true;
      } else if (data.type === "pause") {
        this.pausedId = data.responseId;
        if (data.responseId === this.playingId) this.report(false);
      } else if (data.type === "resume") {
        if (data.responseId === this.pausedId) this.pausedId = null;
      } else if (data.type === "cancel") {
        if (data.responseId === this.pausedId) this.pausedId = null;
        this.cancel(data.responseId);
      } else if (data.type === "clear") {
        if (this.queuedSamples > 0) this.report(true);
        this.drop();
      } else if (data.type === "reset") {
        this.drop();
        this.playingId = null;
      }
    };
  }

  drop() {
    this.pausedId = null;
    this.queue = [];
    this.headOffset = 0;
    this.queuedSamples = 0;
    this.started = false;
    this.fadeRemaining = this.fadeLength;
  }

  report(cut, index = 0) {
    if (this.playingId !== null) this.port.postMessage({ type: "played", responseId: this.playingId, samples: this.playingSamples, cut, contextTime: (currentFrame + index) / sampleRate });
    this.sinceReport = 0;
  }

  // Drops every queued sample of one response; audio of a later response keeps its place.
  cancel(responseId) {
    const samples = this.playingId === responseId ? this.playingSamples : 0;
    this.port.postMessage({ type: "played", responseId, samples, cut: true, contextTime: currentFrame / sampleRate });
    if (this.queue.length && this.queue[0].responseId === responseId) {
      this.headOffset = 0;
      this.fadeRemaining = this.fadeLength;
    }
    this.queue = this.queue.filter((chunk) => chunk.responseId !== responseId);
    this.queuedSamples = this.queue.reduce((total, chunk) => total + chunk.length, 0) - this.headOffset;
    if (this.queuedSamples === 0) this.started = false;
  }

  takeSample(index) {
    if (this.queuedSamples === 0) return null;
    const chunk = this.queue[0];
    if (chunk.responseId !== this.playingId) {
      if (this.avatar) this.report(false, index);
      this.playingId = chunk.responseId;
      this.playingSamples = 0;
    }
    this.playingSamples += 1;
    if (this.avatar && this.playingSamples === 1) this.report(false, index);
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
    if (!this.started && this.queuedSamples >= this.initialSamples) this.started = true;
    for (let index = 0; index < output.length; index += 1) {
      let value = 0;
      if (this.fadeRemaining > 0) {
        value = this.lastSample * (this.fadeRemaining / this.fadeLength);
        this.fadeRemaining -= 1;
      } else if (this.started) {
        if (this.pausedId && this.queue[0]?.responseId === this.pausedId) {
          this.lastSample = 0;
          break;
        }
        const next = this.takeSample(index);
        if (next === null) {
          this.started = false;
          this.report(false, index);
        } else value = next;
      }
      output[index] = value;
      this.lastSample = value;
    }
    this.sinceReport += output.length;
    // note (wenyao): A 25 fps avatar needs a playback update within each 40 ms frame.
    const reportEvery = this.avatar ? sampleRate / 50 : this.reportEvery;
    if (this.started && this.playingId !== this.pausedId && this.sinceReport >= reportEvery) this.report(false, output.length);
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);
registerProcessor("playback-processor", PlaybackProcessor);
