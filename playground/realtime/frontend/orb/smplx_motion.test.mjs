import test from "node:test";
import assert from "node:assert/strict";
import { mock } from "node:test";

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

const missingBody = async () => ({ ok: false, text: async () => "no SMPL-X model" });

function chunk(tStartMs, roots) {
  return { format: "smplx_motion", t_start_ms: tStartMs, duration_ms: 40 * roots.length, payload_b64: payload(roots.map((y) => restFrame([0, y, 0]))) };
}

test("frames wait for the voice and then play on its media clock, not from their arrival", () => {
  let nowMs = 1000;
  const view = new SkeletonView(null, { now: () => nowMs, fetchBody: missingBody });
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
  const view = new SkeletonView(null, { now: () => nowMs, fetchBody: missingBody });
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

test("a page that draws nothing keeps the newest frame the voice has passed, not every frame", () => {
  let nowMs = 0;
  const view = new SkeletonView(null, { now: () => nowMs, fetchBody: missingBody });
  view.voiceAt(0, true);
  for (let index = 0; index < 50; index += 1) {
    nowMs = index * 80 + 100;
    view.push(chunk(index * 80, [2 * index, 2 * index + 1]));
  }
  assert.equal(view.queue.length, 0);
  assert.equal(view.due()[266], 99);
  assert.equal(view.due(), null);
});

test("a frame the voice passed and no draw showed does not carry into the next session", () => {
  const view = new SkeletonView(null, { now: () => 100, fetchBody: missingBody });
  view.voiceAt(0, true);
  view.push(chunk(0, [1, 2]));
  view.reset();
  view.voiceAt(0, true);
  assert.equal(view.due(), null);
});

test("a new session's frames wait for its own voice, not the last session's clock", () => {
  let nowMs = 1000;
  const view = new SkeletonView(null, { now: () => nowMs, fetchBody: missingBody });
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

function emptyBody() {
  const names = ["template", "pose_dirs", "pose_dirs_scale", "expression_dirs", "expression_dirs_scale"];
  const json = JSON.stringify(Object.fromEntries(names.map((name) => [name, { dtype: "float32", shape: [0], offset: 0 }])));
  const header = new TextEncoder().encode(json.padEnd(Math.ceil(json.length / 4) * 4));
  const buffer = new ArrayBuffer(4 + header.length);
  new DataView(buffer).setUint32(0, header.length, true);
  new Uint8Array(buffer, 4).set(header);
  return buffer;
}

function recordingCanvas() {
  const strokes = [];
  return {
    strokes,
    width: 640,
    height: 640,
    hidden: true,
    getContext: (kind) => (kind === "2d" ? { clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke: () => strokes.push(kind) } : null),
  };
}

for (const [name, fetchBody, reason] of [
  ["without the SMPL-X model", missingBody, "no SMPL-X model"],
  ["without WebGL2", async () => ({ ok: true, arrayBuffer: async () => emptyBody() }), "this browser has no WebGL2"],
]) {
  test(`${name} the motion is drawn as a skeleton, and the console says why once`, async () => {
    const info = mock.method(console, "info", () => {});
    const canvas = recordingCanvas();
    const view = new SkeletonView(canvas, { now: () => 0, fetchBody });
    view.push(chunk(0, [1]));
    view.push(chunk(40, [2]));
    await view.renderer;
    view.voiceAt(40, true);
    view.draw();
    info.mock.restore();
    assert.equal(canvas.hidden, false);
    assert.deepEqual(canvas.strokes, ["2d"]);
    assert.deepEqual(info.mock.calls.map((call) => call.arguments[0]), [`SMPL-X motion is drawn as a skeleton: ${reason}`]);
  });
}
