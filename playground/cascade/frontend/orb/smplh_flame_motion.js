import { base64ToBytes } from "./session.js";
import { EXPRESSION_FEATURES, MeshRenderer, POSE_FEATURES, ROOT_TRANSLATION, axisAngleToMatrix, multiply, parseBody } from "./smplx_body.js";

export const SMPLH_FLAME_MOTION = "smplh_flame_motion";
export const FEATURES_PER_FRAME = 264;
export const MOTION_FPS = 30;
// Note (Junnan Li): Blocks reach the page about 800 ms apart with up to about 120 ms of jitter through a tunnel, so a block's first frame is due this long after it arrives.
export const PLAYOUT_DELAY_MS = 150;
const NUM_JOINTS = 52;
const JAW = 156 + 103;
const JAW_OPEN_RAD = 0.3;

export const SMPLH_PARENTS = [
  -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19,
  20, 22, 23, 20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35,
  21, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50,
];

// Note (Junnan Li): Hand-set rest offsets in meters (x to the body's left, y up, z forward) stand in for the SMPL-H model's joints when the playground has no SMPL-X model to send.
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

const SMPLH_BODY_FEATURES = 3 * 22;
const SMPLH_HAND_FEATURES = 3 * 30;
const SMPLX_HAND_START = 3 * 25;
const MOTION_CODE = 3 * NUM_JOINTS;

// Note (Junnan Li): This is the reference's SMPL-X rendering (evaluation/render.py, load_face): SMPL-H's body and hand joints keep their order, the jaw opens about x from motion code 103 and the eyes turn by 104 to 107.
export function smplxFrame(frame) {
  const smplx = new Float32Array(ROOT_TRANSLATION + 3);
  smplx.set(frame.subarray(0, SMPLH_BODY_FEATURES));
  smplx[SMPLH_BODY_FEATURES] = frame[MOTION_CODE + 103];
  smplx.set(frame.subarray(MOTION_CODE + 104, MOTION_CODE + 106), SMPLH_BODY_FEATURES + 3);
  smplx.set(frame.subarray(MOTION_CODE + 106, MOTION_CODE + 108), SMPLH_BODY_FEATURES + 6);
  smplx.set(frame.subarray(SMPLH_BODY_FEATURES, SMPLH_BODY_FEATURES + SMPLH_HAND_FEATURES), SMPLX_HAND_START);
  smplx.set(frame.subarray(MOTION_CODE, MOTION_CODE + EXPRESSION_FEATURES), POSE_FEATURES);
  return smplx;
}

export function jointPositions(frame) {
  const rotations = [];
  const positions = [];
  for (let joint = 0; joint < NUM_JOINTS; joint += 1) {
    const local = axisAngleToMatrix(frame[3 * joint], frame[3 * joint + 1], frame[3 * joint + 2]);
    const parent = SMPLH_PARENTS[joint];
    if (parent < 0) {
      rotations.push(local);
      positions.push([0, 0, 0]);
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

// Note (Junnan Li): onReplyShown fires when a reply's first frame is due, so a media gate can start that reply's audio together with its motion.
export class MotionView {
  constructor(canvas, { now = () => performance.now(), onReplyShown = () => {}, fetchBody = () => fetch("/api/smplx_body") } = {}) {
    this.canvas = canvas;
    this.now = now;
    this.onReplyShown = onReplyShown;
    this.fetchBody = fetchBody;
    this.renderer = undefined;
    this.reset();
  }

  loadBody() {
    if (this.renderer !== undefined) return;
    this.renderer = this.fetchBody()
      .then(async (response) => {
        if (!response.ok) throw new Error(await response.text());
        return MeshRenderer.create(this.canvas, parseBody(await response.arrayBuffer())) || Promise.reject(new Error("this browser has no WebGL2"));
      })
      .then((renderer) => (this.renderer = renderer))
      .catch((error) => {
        console.info(`ELLSA 2 motion is drawn as a stick figure: ${error.message}`);
        this.renderer = null;
      });
  }

  push(event) {
    this.loadBody();
    if (event.response_id && this.dropped.has(event.response_id)) return;
    const responseId = event.response_id || null;
    const now = this.now();
    // Note (Junnan Li): A reply's motion is timed from the start of its voice, so a reply whose audio the page held or whose first block came late moves with its voice rather than with the first chunk's arrival.
    if (this.originMs === null || (responseId && !this.timed.has(responseId))) {
      this.originMs = ((responseId && this.voiceStartedAtMs.get(responseId)) ?? now + PLAYOUT_DELAY_MS) - event.t_start_ms;
      for (const entry of this.queue) entry.atMs = this.originMs + entry.startMs;
      this.timed.add(responseId);
    } else if (!responseId && this.originMs + event.t_start_ms < now) {
      // Note (Junnan Li): Outside a reply nothing else keeps the motion's time, so a block that comes after its first frame was due moves the clock back by its lateness and the playout delay, and the body holds once instead of skipping at every block.
      this.originMs = now + PLAYOUT_DELAY_MS - event.t_start_ms;
    }
    decodeFrames(event.payload_b64).forEach((frame, index) => {
      const startMs = event.t_start_ms + (index * 1000) / MOTION_FPS;
      this.queue.push({ atMs: this.originMs + startMs, startMs, frame, responseId });
    });
    // note (ratish): A hidden page draws nothing and still receives every frame, so the frames that came due leave the queue here and only the newest of them is kept.
    this.takeDue();
  }

  takeDue() {
    const now = this.now();
    while (this.queue.length && this.queue[0].atMs <= now) {
      const entry = this.queue.shift();
      this.dueFrame = entry;
      if (entry.responseId && !this.shown.has(entry.responseId)) this.dueReplies.add(entry.responseId);
    }
  }

  voiceStarted(responseId) {
    if (!this.voiceStartedAtMs.has(responseId)) this.voiceStartedAtMs.set(responseId, this.now());
  }

  due() {
    this.takeDue();
    for (const responseId of this.dueReplies) {
      this.shown.add(responseId);
      this.onReplyShown(responseId);
    }
    this.dueReplies.clear();
    const entry = this.dueFrame;
    this.dueFrame = null;
    return entry === null ? null : entry.frame;
  }

  drop(responseId) {
    this.dropped.add(responseId);
    this.queue = this.queue.filter((entry) => entry.responseId !== responseId);
    if (this.dueFrame !== null && this.dueFrame.responseId === responseId) this.dueFrame = null;
    this.dueReplies.delete(responseId);
  }

  reset() {
    this.queue = [];
    this.dueFrame = null;
    this.dueReplies = new Set();
    this.originMs = null;
    this.timed = new Set();
    this.voiceStartedAtMs = new Map();
    this.shown = new Set();
    this.dropped = new Set();
  }

  draw() {
    const frame = this.due();
    if (frame === null || this.renderer instanceof Promise) return;
    this.canvas.hidden = false;
    if (this.renderer) {
      this.renderer.draw(smplxFrame(frame));
      return;
    }
    const positions = jointPositions(frame);
    const context = this.canvas.getContext("2d");
    const { width, height } = this.canvas;
    const scale = height / 1.6;
    const [rootX, rootY] = positions[0];
    context.clearRect(0, 0, width, height);
    context.strokeStyle = "#3f8f86";
    context.lineWidth = 6;
    context.beginPath();
    for (let joint = 1; joint < NUM_JOINTS; joint += 1) {
      const [x, y] = positions[joint];
      const [parentX, parentY] = positions[SMPLH_PARENTS[joint]];
      context.moveTo(width / 2 - (parentX - rootX) * scale, height * 0.7 - (parentY - rootY) * scale);
      context.lineTo(width / 2 - (x - rootX) * scale, height * 0.7 - (y - rootY) * scale);
    }
    context.stroke();
    const jawOpen = Math.min(Math.max(frame[JAW] / JAW_OPEN_RAD, 0), 1);
    context.fillStyle = "#3f8f86";
    context.fillRect(width - 14, height * (1 - jawOpen) - 4, 8, height * jawOpen);
  }
}

export function smplhFlameMotionRenderer(view) {
  return (event) => view.push(event);
}
