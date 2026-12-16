import test from "node:test";
import assert from "node:assert/strict";

import { bytesToBase64 } from "./session.js";
import { PLAYOUT_DELAY_MS } from "./smplh_flame_motion.js";
import { FEATURES_PER_FRAME, SMPLX_PARENTS, SmplxMotionView, jointPositions } from "./smplx_motion.js";
import { ROOT_TRANSLATION } from "./smplx_body.js";

const noBody = () => Promise.resolve({ ok: false, text: async () => "no SMPL-X model" });

function chunk(tStartMs, durationMs, frames, responseId = null, fill = () => 0) {
  const values = new Float32Array(frames * FEATURES_PER_FRAME);
  values.forEach((_, index) => { values[index] = fill(index % FEATURES_PER_FRAME, Math.floor(index / FEATURES_PER_FRAME)); });
  return { t_start_ms: tStartMs, duration_ms: durationMs, response_id: responseId, payload_b64: bytesToBase64(new Uint8Array(values.buffer)) };
}

test("the skeleton stands on the root translation and every joint has a parent in the tree", () => {
  const frame = new Float32Array(FEATURES_PER_FRAME);
  frame[ROOT_TRANSLATION + 1] = 0.5;
  const positions = jointPositions(frame);
  assert.equal(SMPLX_PARENTS.length, 55);
  assert.ok(SMPLX_PARENTS.every((parent, joint) => parent < joint));
  assert.deepEqual(positions[0], [0, 0.5, 0]);
});

test("a chunk's frames are spread over its duration, play a playout delay after the first chunk, and a reply's frames are timed from its voice", (t) => {
  t.mock.method(console, "info", () => {});
  let now = 1000;
  const shown = [];
  const view = new SmplxMotionView(null, { fetchBody: noBody, now: () => now, onReplyShown: (id) => shown.push(id) });
  view.push(chunk(0, 500, 15, null, (_, frame) => frame));
  assert.deepEqual(view.queue.map((entry) => entry.startMs).slice(0, 2), [0, 500 / 15]);
  now = 1000 + PLAYOUT_DELAY_MS - 1;
  assert.equal(view.due(), null);
  now = 1000 + PLAYOUT_DELAY_MS;
  assert.equal(view.due()[0], 0);
  view.voiceStarted("resp_1");
  view.push(chunk(500, 500, 15, "resp_1", () => 7));
  // Note (Junnan Li): The reply's first frame is due with its voice and left the queue, so its second is next.
  assert.ok(Math.abs(view.queue.find((entry) => entry.responseId === "resp_1").atMs - (now + 500 / 15)) < 1e-9);
  assert.equal(view.due()[0], 7);
  assert.deepEqual(shown, ["resp_1"]);
  view.drop("resp_1");
  view.push(chunk(1000, 500, 15, "resp_1"));
  assert.equal(view.queue.length, 0);
});
