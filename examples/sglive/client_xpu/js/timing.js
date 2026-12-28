// When the stages of one request reached this page, counted from the end of speech or from a typed request.

const STAGES = { transcript: "Transcript", task: "Task", action: "First action", voice: "First reply audio", done: "Finished" };
const REPLY_GAP_MS = 1000;

export class TurnTiming {
  constructor() {
    this.voiceAt = -Infinity;
    this.reset();
  }

  reset() {
    this.startedAt = null;
    this.times = {};
  }

  start(now) { this.startedAt = now; }

  mark(stage, now) { this.times[stage] ??= now; }

  // Audio that continues an earlier reply is not the first audio of this one.
  markVoice(now) {
    if (now - this.voiceAt > REPLY_GAP_MS) this.mark("voice", now);
    this.voiceAt = now;
  }

  rows() {
    if (this.startedAt === null) return [];
    return Object.entries(STAGES)
      .filter(([stage]) => stage in this.times)
      .map(([stage, name]) => [name, `${((this.times[stage] - this.startedAt) / 1000).toFixed(1)} s`]);
  }
}
