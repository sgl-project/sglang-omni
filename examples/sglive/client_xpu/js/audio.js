// Microphone capture, reply playback and the conversion of a voice recording.

export const MICROPHONE_RATE = 16000;
const LONGEST_RECORDING_S = 30;
// The front speaks one piece of up to a second every second. A reply that begins with a short piece waits for the
// next one, because a pause before the first word is not heard and one inside it is.
const PIECE_PERIOD_S = 1.1;
const SHORTEST_WAIT_S = 0.25;

export function level(pcm) {
  const samples = new Int16Array(pcm);
  let sum = 0;
  for (const sample of samples) sum += (sample / 32768) ** 2;
  return Math.sqrt(sum / Math.max(1, samples.length));
}

export function decodePcm(base64) {
  const bytes = Uint8Array.from(atob(base64), (character) => character.charCodeAt(0));
  return Float32Array.from(new Int16Array(bytes.buffer, 0, bytes.length >> 1), (sample) => sample / 32768);
}

export function encodeWav(samples, sampleRate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const text = (offset, value) => [...value].forEach((character, i) => view.setUint8(offset + i, character.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVEfmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, sample)) * 32767, true));
  return view.buffer;
}

export async function recordingToWav(file) {
  const decoded = await new OfflineAudioContext(1, 1, MICROPHONE_RATE).decodeAudioData(await file.arrayBuffer());
  const frames = Math.min(decoded.length, LONGEST_RECORDING_S * MICROPHONE_RATE);
  const mono = new OfflineAudioContext(1, frames, MICROPHONE_RATE);
  const source = mono.createBufferSource();
  source.buffer = decoded;
  source.connect(mono.destination);
  source.start();
  return encodeWav((await mono.startRendering()).getChannelData(0), MICROPHONE_RATE);
}

// The front puts a space before every piece of its words or before none, also inside a word such as I' + ll.
export function joinWords(text, piece) {
  const next = piece.trimStart();
  const glued = !text || !next || /['’\s]$/.test(text) || /^[\s.,!?;:'’。，！？、]/.test(next) || /[\u3040-\u9fff]$/.test(text);
  return text + (glued ? "" : " ") + next;
}

export class Microphone {
  constructor(onPcm, onEnded) {
    this.onPcm = onPcm;
    this.onEnded = onEnded;
    this.stream = this.context = null;
  }

  get active() { return this.stream !== null; }

  async start() {
    // A page opened over plain http from another machine has no mediaDevices.
    if (!navigator.mediaDevices) throw new Error("the browser allows the microphone only on 127.0.0.1 or HTTPS");
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 } });
    this.stream = stream;
    try {
      this.context = new AudioContext({ sampleRate: MICROPHONE_RATE });
      await this.context.audioWorklet.addModule(new URL("microphone-worklet.js", import.meta.url));
      const node = new AudioWorkletNode(this.context, "microphone");
      node.port.onmessage = ({ data }) => { if (this.active) this.onPcm(data); };
      this.context.createMediaStreamSource(stream).connect(node).connect(this.context.destination);
      stream.getTracks()[0].onended = () => {
        this.stop();
        this.onEnded();
      };
    } catch (error) {
      this.stop();
      throw error;
    }
  }

  stop() {
    this.stream?.getTracks().forEach((track) => track.stop());
    this.context?.close();
    this.stream = this.context = null;
  }
}

export class Player {
  constructor() {
    this.context = null;
    this.endsAt = 0;
  }

  get playing() { return this.context !== null && this.endsAt > this.context.currentTime; }

  play(base64, sampleRate) {
    if (this.context?.sampleRate !== sampleRate) {
      this.stop();
      this.context = new AudioContext({ sampleRate });
    }
    const samples = decodePcm(base64);
    if (!samples.length) return;
    const buffer = this.context.createBuffer(1, samples.length, sampleRate);
    buffer.copyToChannel(samples, 0);
    const source = this.context.createBufferSource();
    source.buffer = buffer;
    source.connect(this.context.destination);
    const now = this.context.currentTime;
    if (this.endsAt < now) this.endsAt = now + Math.max(SHORTEST_WAIT_S, PIECE_PERIOD_S - buffer.duration);
    source.start(this.endsAt);
    this.endsAt += buffer.duration;
  }

  stop() {
    this.context?.close();
    this.context = null;
    this.endsAt = 0;
  }
}
