// Note (Junnan Li): The realtime page's smplx_motion layout and skeleton, timed as this page times ELLSA 2's motion: a reply's frames follow the start of its voice and its audio waits for its first frame.
import { base64ToBytes } from "./session.js";
import { MotionView } from "./smplh_flame_motion.js";
import { ROOT_TRANSLATION, axisAngleToMatrix, multiply } from "./smplx_body.js";

export const SMPLX_MOTION = "smplx_motion";
export const FEATURES_PER_FRAME = 271;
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

export class SmplxMotionView extends MotionView {
  push(event) {
    // Note (Junnan Li): The parent places a chunk on the reply's clock without reading its frames, so it gets the chunk without them and the frames, whose spacing the chunk's duration gives for any fps, are queued here.
    super.push({ ...event, payload_b64: "" });
    if (event.response_id && this.dropped.has(event.response_id)) return;
    const responseId = event.response_id || null;
    const frames = decodeFrames(event.payload_b64);
    frames.forEach((frame, index) => {
      const startMs = event.t_start_ms + (index * event.duration_ms) / frames.length;
      this.queue.push({ atMs: this.originMs + startMs, startMs, frame, responseId });
    });
    this.takeDue();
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

export function smplxMotionRenderer(view) {
  return (event) => view.push(event);
}
