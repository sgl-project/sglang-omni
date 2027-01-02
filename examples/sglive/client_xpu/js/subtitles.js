// Live subtitles: transcribes the speech so far about once a second, for display only.

const PERIOD_MS = 1000;
const LONGEST_FRAMES = 230;
// The gateway reports speech after it began, so a few frames before the report belong to it.
const FRAMES_BEFORE_SPEECH = 4;

export class LiveSubtitles {
  constructor(transcribe, onText) {
    this.transcribe = transcribe;
    this.onText = onText;
    this.enabled = false;
    this.frames = [];
    this.speaking = this.waiting = false;
    this.utterance = 0;
    this.askedAt = 0;
  }

  begin() {
    this.speaking = true;
    this.utterance++;
    this.askedAt = performance.now();
  }

  end() {
    this.speaking = false;
    this.frames = [];
  }

  async add(pcm) {
    this.frames.push(pcm);
    while (this.frames.length > (this.speaking ? LONGEST_FRAMES : FRAMES_BEFORE_SPEECH)) this.frames.shift();
    if (!this.enabled || !this.speaking || this.waiting || performance.now() - this.askedAt < PERIOD_MS) return;
    const utterance = this.utterance;
    this.waiting = true;
    this.askedAt = performance.now();
    try {
      const { text } = await this.transcribe(new Blob(this.frames));
      // A late answer must not replace the transcript that the gateway acted on.
      if (text && this.speaking && utterance === this.utterance) this.onText(text);
    } catch {
      // The gateway's own transcript still arrives when the user stops speaking.
    } finally {
      this.waiting = false;
    }
  }
}
