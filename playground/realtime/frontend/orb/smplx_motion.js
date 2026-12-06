// Note (Junnan Li): Hand-set rest offsets stand in for the SMPL-X model's joints when the playground has no SMPL-X model to send.
import { base64ToBytes } from "./session.js";
import { MeshRenderer, ROOT_TRANSLATION, axisAngleToMatrix, multiply, parseBody } from "./smplx_body.js";

export const SMPLX_MOTION = "smplx_motion";
export const FEATURES_PER_FRAME = 271;
export const MOTION_FPS = 25;
const NUM_JOINTS = 55;

export const SMPLX_PARENTS = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15,
  20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38,
  21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53,
];

// Note (Junnan Li): Offsets are in meters with x to the body's left, y up and z forward.
const LEFT_HAND = [
  [0.09, -0.01, 0.025], [0.035, 0, 0], [0.025, 0, 0],
  [0.095, -0.01, 0.005], [0.035, 0, 0], [0.027, 0, 0],
  [0.08, -0.015, -0.035], [0.022, 0, 0], [0.018, 0, 0],
  [0.088, -0.012, -0.015], [0.03, 0, 0], [0.024, 0, 0],
  [0.025, -0.015, 0.03], [0.03, -0.005, 0.02], [0.025, 0, 0.015],
];
export const REST_OFFSETS_M = [
  [0, 0, 0], [0.06, -0.09, 0], [-0.06, -0.09, 0], [0, 0.11, -0.02], [0.04, -0.38, 0], [-0.04, -0.38, 0],
  [0, 0.13, 0], [-0.01, -0.4, -0.04], [0.01, -0.4, -0.04], [0, 0.05, 0.02], [0.02, -0.06, 0.12], [-0.02, -0.06, 0.12],
  [0, 0.21, -0.03], [0.07, 0.11, -0.01], [-0.07, 0.11, -0.01], [0, 0.09, 0.05], [0.11, 0.03, -0.02], [-0.11, 0.03, -0.02],
  [0.26, -0.01, -0.02], [-0.26, -0.01, -0.02], [0.25, 0.01, 0], [-0.25, 0.01, 0],
  [0, -0.01, 0.05], [0.03, 0.06, 0.08], [-0.03, 0.06, 0.08],
  ...LEFT_HAND,
  ...LEFT_HAND.map(([x, y, z]) => [-x, y, z]),
];

export function decodeFrames(payloadBase64) {
  const bytes = base64ToBytes(payloadBase64);
  const values = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  const frames = [];
  for (let start = 0; start < values.length; start += FEATURES_PER_FRAME) {
    frames.push(values.subarray(start, start + FEATURES_PER_FRAME));
  }
  return frames;
}

export function jointPositions(frame) {
  const rotations = [];
  const positions = [];
  for (let joint = 0; joint < NUM_JOINTS; joint += 1) {
    const local = axisAngleToMatrix(frame[3 * joint], frame[3 * joint + 1], frame[3 * joint + 2]);
    const parent = SMPLX_PARENTS[joint];
    if (parent < 0) {
      rotations.push(local);
      positions.push([frame[ROOT_TRANSLATION], frame[ROOT_TRANSLATION + 1], frame[ROOT_TRANSLATION + 2]]);
    } else {
      const rotation = rotations[parent];
      const [x, y, z] = REST_OFFSETS_M[joint];
      const base = positions[parent];
      positions.push([
        base[0] + rotation[0] * x + rotation[1] * y + rotation[2] * z,
        base[1] + rotation[3] * x + rotation[4] * y + rotation[5] * z,
        base[2] + rotation[6] * x + rotation[7] * y + rotation[8] * z,
      ]);
      rotations.push(multiply(rotation, local));
    }
  }
  return positions;
}

export class SkeletonView {
  constructor(canvas, { now = () => performance.now(), fetchBody = () => fetch("/api/smplx_body") } = {}) {
    this.canvas = canvas;
    this.now = now;
    this.fetchBody = fetchBody;
    this.renderer = undefined;
    this.reset();
  }

  reset() {
    this.queue = [];
    this.passedFrame = null;
    this.voiceMs = null;
    this.voiceAtMs = 0;
    this.voicePlaying = false;
  }

  push(event) {
    if (this.renderer === undefined) {
      this.renderer = this.fetchBody()
        .then(async (response) => {
          if (!response.ok) throw new Error(await response.text());
          return MeshRenderer.create(this.canvas, parseBody(await response.arrayBuffer())) || Promise.reject(new Error("this browser has no WebGL2"));
        })
        .then((renderer) => (this.renderer = renderer))
        .catch((error) => {
          console.info(`SMPL-X motion is drawn as a skeleton: ${error.message}`);
          this.renderer = null;
        });
    }
    decodeFrames(event.payload_b64).forEach((frame, index) => {
      this.queue.push({ mediaMs: event.t_start_ms + (index * 1000) / MOTION_FPS, frame });
    });
    // note (ratish): A hidden page draws nothing and still receives every frame, so the frames the voice has passed leave the queue here and only the newest of them is kept.
    this.takePassed();
  }

  takePassed() {
    if (this.voiceMs === null) return;
    const mediaMs = this.voiceMs + (this.voicePlaying ? this.now() - this.voiceAtMs : 0);
    while (this.queue.length && this.queue[0].mediaMs <= mediaMs) this.passedFrame = this.queue.shift().frame;
  }

  // Note (Junnan Li): Motion shares the voice's timeline, so it follows where playback is rather than when chunks arrive, which runs ahead of the jitter buffer and through its stalls.
  voiceAt(mediaMs, playing) {
    this.voiceMs = mediaMs;
    this.voiceAtMs = this.now();
    this.voicePlaying = playing;
  }

  due() {
    this.takePassed();
    const frame = this.passedFrame;
    this.passedFrame = null;
    return frame;
  }

  draw() {
    const frame = this.due();
    if (frame === null || this.renderer instanceof Promise) return;
    this.canvas.hidden = false;
    if (this.renderer) {
      this.renderer.draw(frame);
      return;
    }
    const positions = jointPositions(frame);
    const context = this.canvas.getContext("2d");
    const { width, height } = this.canvas;
    const scale = height / 2.2;
    const [rootX, rootY] = positions[0];
    context.clearRect(0, 0, width, height);
    context.strokeStyle = "#3f8f86";
    context.lineWidth = 6;
    context.beginPath();
    for (let joint = 1; joint < NUM_JOINTS; joint += 1) {
      const [x, y] = positions[joint];
      const [parentX, parentY] = positions[SMPLX_PARENTS[joint]];
      context.moveTo(width / 2 - (parentX - rootX) * scale, height * 0.55 - (parentY - rootY) * scale);
      context.lineTo(width / 2 - (x - rootX) * scale, height * 0.55 - (y - rootY) * scale);
    }
    context.stroke();
  }
}
