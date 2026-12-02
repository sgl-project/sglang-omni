import test from "node:test";
import assert from "node:assert/strict";

import { bytesToBase64 } from "./session.js";
import {
  FEATURES_PER_FRAME,
  REST_OFFSETS_M,
  SMPLX_PARENTS,
  SkeletonView,
  jointPositions,
} from "./smplx_motion.js";

const LEFT_ELBOW = 18;
const LEFT_WRIST = 20;

function payload(frames) {
  const values = new Float32Array(frames.length * FEATURES_PER_FRAME);
  frames.forEach((frame, index) => values.set(frame, index * FEATURES_PER_FRAME));
  return bytesToBase64(new Uint8Array(values.buffer));
}

function restFrame(root = [0, 1.3, 0]) {
  const frame = new Float32Array(FEATURES_PER_FRAME);
  frame.set(root, 265);
  return frame;
}

test("every joint but the root has a parent earlier in SMPL-X order", () => {
  assert.equal(SMPLX_PARENTS.length, 55);
  assert.equal(REST_OFFSETS_M.length, 55);
  SMPLX_PARENTS.forEach((parent, joint) => assert.ok(joint === 0 ? parent === -1 : parent >= 0 && parent < joint));
});

test("a bent elbow swings the wrist about the elbow and leaves the shoulder chain alone", () => {
  const rest = jointPositions(restFrame());
  const bent = restFrame();
  bent.set([0, 0, Math.PI / 2], 3 * LEFT_ELBOW);
  const posed = jointPositions(bent);
  const forearm = REST_OFFSETS_M[LEFT_WRIST];
  assert.deepEqual(posed[LEFT_ELBOW], rest[LEFT_ELBOW]);
  const swung = [posed[LEFT_WRIST][0] - posed[LEFT_ELBOW][0], posed[LEFT_WRIST][1] - posed[LEFT_ELBOW][1]];
  assert.ok(Math.abs(swung[0] + forearm[1]) < 1e-6 && Math.abs(swung[1] - forearm[0]) < 1e-6);
});

function chunk(tStartMs, roots) {
  return { format: "smplx_motion", t_start_ms: tStartMs, duration_ms: 40 * roots.length, payload_b64: payload(roots.map((y) => restFrame([0, y, 0]))) };
}

test("frames wait for the voice and then play on its media clock, not from their arrival", () => {
  let nowMs = 1000;
  const view = new SkeletonView(null, { now: () => nowMs });
  view.push(chunk(0, [1, 2]));
  view.push(chunk(80, [3, 4]));
  assert.equal(view.due(), null);
  nowMs = 1400;
  view.voiceAt(0, true);
  assert.equal(view.due()[266], 1);
  nowMs = 1485;
  assert.equal(view.due()[266], 3);
  assert.equal(view.due(), null);
  assert.equal(view.queue.length, 1);
});

test("while the voice stalls the motion holds, and frames that arrive late show the frame the voice has reached", () => {
  let nowMs = 0;
  const view = new SkeletonView(null, { now: () => nowMs });
  view.push(chunk(0, [1, 2]));
  view.voiceAt(0, true);
  assert.equal(view.due()[266], 1);
  nowMs = 50;
  view.voiceAt(50, false);
  assert.equal(view.due()[266], 2);
  nowMs = 1000;
  view.push(chunk(80, [3, 4, 5, 6]));
  assert.equal(view.due(), null);
  view.voiceAt(160, true);
  assert.equal(view.due()[266], 5);
  nowMs = 1040;
  assert.equal(view.due()[266], 6);
});

test("a new session's frames wait for its own voice, not the last session's clock", () => {
  let nowMs = 1000;
  const view = new SkeletonView(null, { now: () => nowMs });
  view.push(chunk(0, [1, 2]));
  view.voiceAt(0, true);
  nowMs = 5000;
  view.reset();
  view.push(chunk(0, [5, 6]));
  assert.equal(view.due(), null);
  view.voiceAt(0, true);
  assert.equal(view.due()[266], 5);
  nowMs = 5045;
  assert.equal(view.due()[266], 6);
});
