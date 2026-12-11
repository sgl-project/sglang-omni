import test from "node:test";
import assert from "node:assert/strict";

import { bytesToBase64 } from "./session.js";
import { FEATURES_PER_FRAME, MotionView, PLAYOUT_DELAY_MS, SMPLH_PARENTS, jointPositions, smplxFrame } from "./smplh_flame_motion.js";
import { POSE_FEATURES, ROOT_TRANSLATION } from "./smplx_body.js";

const noBody = () => Promise.resolve({ ok: false, text: async () => "no SMPL-X model" });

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

test("frames play a playout delay after the first block arrives, and a reply's first chunk that comes before its voice is shown that delay after it arrives, once", () => {
  let now = 1000;
  const shown = [];
  const view = new MotionView(null, { fetchBody: noBody, now: () => now, onReplyShown: (id) => shown.push(id) });
  view.push(chunk(0, 24));
  now = 1000 + PLAYOUT_DELAY_MS - 1;
  assert.equal(view.due(), null);
  now = 1000 + PLAYOUT_DELAY_MS;
  assert.equal(view.due()[0], 0);
  now = 1300;
  view.push(chunk(800, 24, "resp_1", (index) => (index === 0 ? 0.5 : 0)));
  view.due();
  assert.deepEqual(shown, []);
  now = 1300 + PLAYOUT_DELAY_MS;
  assert.equal(view.due()[0], 0.5);
  assert.deepEqual(shown, ["resp_1"]);
  now = 1400 + PLAYOUT_DELAY_MS;
  view.due();
  assert.deepEqual(shown, ["resp_1"]);
});

test("a listening block that comes after its first frame was due moves the clock back, so the body holds once and then plays every frame in turn", () => {
  let now = 0;
  const view = new MotionView(null, { fetchBody: noBody, now: () => now });
  view.push(chunk(0, 24, null, (index, frame) => (index === 0 ? frame : 0)));
  now = 800 + PLAYOUT_DELAY_MS + 60;
  view.push(chunk(800, 24, null, (index, frame) => (index === 0 ? 24 + frame : 0)));
  assert.equal(view.due()[0], 23);
  now += PLAYOUT_DELAY_MS - 1;
  assert.equal(view.due(), null);
  const shown = [];
  for (let frame = 0; frame < 24; frame += 1) {
    now = 800 + PLAYOUT_DELAY_MS + 60 + PLAYOUT_DELAY_MS + (frame * 1000) / 30 + 0.01;
    shown.push(view.due()[0]);
  }
  assert.deepEqual(shown, Array.from({ length: 24 }, (_, frame) => 24 + frame));
  now = 1600 + 2 * PLAYOUT_DELAY_MS + 60;
  view.push(chunk(1600, 24, null, (index, frame) => (index === 0 ? 48 + frame : 0)));
  now += 1;
  assert.equal(view.due()[0], 48);
});

test("a late block of a reply keeps the reply's clock, which follows its voice", () => {
  let now = 0;
  const view = new MotionView(null, { fetchBody: noBody, now: () => now });
  view.voiceStarted("resp_1");
  view.push(chunk(0, 24, "resp_1"));
  now = 900;
  view.push(chunk(800, 24, "resp_1", (index, frame) => (index === 0 ? 24 + frame : 0)));
  assert.equal(view.due()[0], 24 + 3);
});

test("a reply's motion is timed from the start of its voice, not from its first chunk's arrival", () => {
  let now = 1000;
  const view = new MotionView(null, { fetchBody: noBody, now: () => now });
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
  const view = new MotionView(null, { fetchBody: noBody, now: () => now });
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
  const view = new MotionView(null, { fetchBody: noBody, now: () => now });
  view.voiceStarted("resp_1");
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

test("a page that draws nothing keeps one frame of the motion that came due, and shows it and its reply at the next draw", () => {
  let now = 0;
  const shown = [];
  const view = new MotionView(null, { fetchBody: noBody, now: () => now, onReplyShown: (id) => shown.push(id) });
  view.voiceStarted("resp_1");
  for (let block = 0; block < 50; block += 1) {
    now = block * 800;
    view.push(chunk(block * 800, 24, "resp_1", (index, frame) => (index === 0 ? block * 24 + frame : 0)));
  }
  assert.equal(view.queue.length, 23);
  assert.deepEqual(shown, []);
  assert.equal(view.due()[0], 49 * 24);
  assert.deepEqual(shown, ["resp_1"]);
});

test("a cut reply's frame that came due before a draw is not drawn and does not show the reply", () => {
  const shown = [];
  const view = new MotionView(null, { fetchBody: noBody, now: () => 0, onReplyShown: (id) => shown.push(id) });
  view.voiceStarted("resp_1");
  view.push(chunk(0, 24, "resp_1"));
  view.drop("resp_1");
  assert.equal(view.due(), null);
  assert.deepEqual(shown, []);
});

test("a new conversation draws no frame of the last one and shows none of its replies", () => {
  const shown = [];
  const view = new MotionView(null, { fetchBody: noBody, now: () => 0, onReplyShown: (id) => shown.push(id) });
  view.voiceStarted("resp_1");
  view.push(chunk(0, 24, "resp_1"));
  view.reset();
  assert.equal(view.due(), null);
  assert.deepEqual(shown, []);
});

test("a frame maps to SMPL-X as the reference renders it: body and hands keep their joints, the face takes the motion code", () => {
  const frame = new Float32Array(FEATURES_PER_FRAME).map((_, index) => index + 1);
  const smplx = smplxFrame(frame);
  assert.equal(smplx.length, ROOT_TRANSLATION + 3);
  assert.deepEqual([...smplx.subarray(0, 66)], [...frame.subarray(0, 66)]);
  assert.deepEqual([...smplx.subarray(66, 75)], [156 + 103 + 1, 0, 0, 156 + 104 + 1, 156 + 105 + 1, 0, 156 + 106 + 1, 156 + 107 + 1, 0]);
  assert.deepEqual([...smplx.subarray(75, POSE_FEATURES)], [...frame.subarray(66, 156)]);
  assert.deepEqual([...smplx.subarray(POSE_FEATURES, ROOT_TRANSLATION)], [...frame.subarray(156, 256)]);
  assert.deepEqual([...smplx.subarray(ROOT_TRANSLATION)], [0, 0, 0]);
});

function canvas() {
  const calls = [];
  const context = new Proxy({}, { get: (target, name) => (name in target ? target[name] : (...args) => calls.push(name)), set: (target, name, value) => { target[name] = value; return true; } });
  return { calls, hidden: true, width: 640, height: 640, getContext: (type) => (type === "2d" ? context : null) };
}

test("a body that began loading before the first motion is not requested again by the motion", async (t) => {
  t.mock.method(console, "info", () => {});
  const requests = [];
  const fetchBody = () => {
    requests.push("body");
    return noBody();
  };
  const view = new MotionView(canvas(), { fetchBody, now: () => 0 });
  view.loadBody();
  view.push(chunk(0, 24));
  await new Promise((resolve) => setImmediate(resolve));
  view.push(chunk(800, 24));
  assert.deepEqual(requests, ["body"]);
});

test("without the SMPL-X model, or with a body it cannot draw, the motion is drawn as a stick figure after one console line, and a reply's first frame still releases its audio", async (t) => {
  const info = t.mock.method(console, "info", () => {});
  const body = () => Promise.resolve({ ok: true, arrayBuffer: async () => { throw new Error("unreadable body"); } });
  for (const fetchBody of [noBody, body]) {
    let now = 0;
    const shown = [];
    const target = canvas();
    const view = new MotionView(target, { fetchBody, now: () => now, onReplyShown: (id) => shown.push(id) });
    view.push(chunk(0, 24, "resp_1"));
    now = PLAYOUT_DELAY_MS;
    view.draw();
    assert.deepEqual(shown, ["resp_1"]);
    assert.equal(target.hidden, true);
    await new Promise((resolve) => setImmediate(resolve));
    assert.equal(view.renderer, null);
    now = PLAYOUT_DELAY_MS + 100;
    view.draw();
    assert.equal(target.hidden, false);
    assert.ok(target.calls.includes("stroke"));
  }
  assert.equal(info.mock.callCount(), 2);
  assert.match(info.mock.calls[0].arguments[0], /stick figure: no SMPL-X model/);
});
