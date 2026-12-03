import test from "node:test";
import assert from "node:assert/strict";

import { bytesToBase64 } from "./session.js";
import { FEATURES_PER_FRAME, MotionView, SMPLH_PARENTS, jointPositions } from "./smplh_flame_motion.js";

function chunk(tStartMs, frames, responseId = null, fill = () => 0) {
  const values = new Float32Array(frames * FEATURES_PER_FRAME);
  values.forEach((_, index) => { values[index] = fill(index % FEATURES_PER_FRAME, Math.floor(index / FEATURES_PER_FRAME)); });
  return { t_start_ms: tStartMs, response_id: responseId, payload_b64: bytesToBase64(new Uint8Array(values.buffer)) };
}

test("at rest the hands hang below the shoulders and every joint has a parent in the tree", () => {
  const positions = jointPositions(new Float32Array(FEATURES_PER_FRAME));
  assert.equal(SMPLH_PARENTS.length, 52);
  assert.ok(SMPLH_PARENTS.every((parent, joint) => parent < joint));
  assert.ok(positions[22][0] > positions[16][0] && positions[37][0] < positions[17][0]);
});

test("a bent elbow moves the wrist and the hand after it, not the shoulder", () => {
  const rest = jointPositions(new Float32Array(FEATURES_PER_FRAME));
  const frame = new Float32Array(FEATURES_PER_FRAME);
  frame[3 * 18 + 2] = 1.2;
  const bent = jointPositions(frame);
  assert.deepEqual(bent[16], rest[16]);
  assert.notDeepEqual(bent[20], rest[20]);
  assert.notDeepEqual(bent[24], rest[24]);
});

test("frames play on the media clock, and a reply's first chunk that comes before its voice is shown on arrival, once", () => {
  let now = 1000;
  const shown = [];
  const view = new MotionView(null, { now: () => now, onReplyShown: (id) => shown.push(id) });
  view.push(chunk(0, 24));
  now = 1100;
  assert.equal(view.due()[0], 0);
  now = 1300;
  view.push(chunk(800, 24, "resp_1", (index) => (index === 0 ? 0.5 : 0)));
  assert.equal(view.due()[0], 0.5);
  assert.deepEqual(shown, ["resp_1"]);
  now = 1400;
  view.due();
  assert.deepEqual(shown, ["resp_1"]);
});

test("a reply's motion is timed from the start of its voice, not from its first chunk's arrival", () => {
  let now = 1000;
  const view = new MotionView(null, { now: () => now });
  view.push(chunk(0, 24));
  view.voiceStarted("resp_1");
  now = 1200;
  view.push(chunk(800, 24, "resp_1", (index, frame) => (index === 0 ? frame : 0)));
  assert.equal(view.due()[0], 6);
  now = 1200 + 100;
  assert.equal(view.due()[0], 9);
});

test("a later reply is timed from its own voice, so a late first block of the Session delays no later reply", () => {
  let now = 0;
  const view = new MotionView(null, { now: () => now });
  view.voiceStarted("resp_1");
  now = 2000;
  view.push(chunk(0, 24, "resp_1"));
  now = 3000;
  view.voiceStarted("resp_2");
  view.push(chunk(4000, 24, "resp_2", (index, frame) => (index === 0 ? frame + 1 : 0)));
  assert.equal(view.due()[0], 1);
});

test("an interrupted reply's motion freezes on its last shown pose: its frames not yet due and later chunks of it are dropped", () => {
  let now = 1000;
  const view = new MotionView(null, { now: () => now });
  view.push(chunk(0, 24, "resp_1", () => 0.25));
  now = 1000 + 400;
  assert.equal(view.due()[0], 0.25);
  view.drop("resp_1");
  view.push(chunk(800, 24, "resp_1", () => 0.5));
  view.push(chunk(1600, 24, null, () => 0.75));
  now = 1000 + 1599;
  assert.equal(view.due(), null);
  now = 1000 + 1600;
  assert.equal(view.due()[0], 0.75);
});
