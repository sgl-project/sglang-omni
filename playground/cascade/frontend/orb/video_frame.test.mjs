import test from "node:test";
import assert from "node:assert/strict";

import { VideoFrameView } from "./video_frame.js";

function frame(name, tStartMs, responseId = null) {
  return { t_start_ms: tStartMs, duration_ms: 40, response_id: responseId, payload_b64: name ? btoa(name) : "" };
}

function view(now) {
  const shown = [];
  const frames = new VideoFrameView(null, { now: () => now.ms, onReplyShown: (id) => shown.push([id, now.ms]) });
  const due = () => {
    const bytes = frames.due();
    return bytes === null ? null : new TextDecoder().decode(bytes);
  };
  return { frames, shown, due };
}

function deferredDecodeView(now = { ms: 0 }) {
  const drawn = [];
  const closed = [];
  const finish = [];
  const canvas = { hidden: true, getContext: () => ({ drawImage: (picture) => drawn.push(picture.name) }) };
  const frames = new VideoFrameView(canvas, {
    now: () => now.ms,
    decode: (bytes) => new Promise((resolve) => {
      const name = new TextDecoder().decode(bytes);
      finish.push(() => resolve({ name, width: 4, height: 2, close: () => closed.push(name) }));
    }),
  });
  return { frames, canvas, drawn, closed, finish };
}

test("frames play on their media clock from the first frame's arrival, the newest due one drawn", () => {
  const now = { ms: 1000 };
  const { frames, due } = view(now);
  for (const [name, tStartMs] of [["a", 200], ["b", 240], ["c", 280]]) frames.push(frame(name, tStartMs));
  assert.equal(due(), "a");
  now.ms = 1039;
  assert.equal(due(), null);
  now.ms = 1040;
  assert.equal(due(), "b");
  now.ms = 1200;
  assert.equal(due(), "c");
});

test("a late frame shows on arrival and an empty frame keeps the previous picture", () => {
  const now = { ms: 0 };
  const { frames, due } = view(now);
  frames.push(frame("a", 0));
  assert.equal(due(), "a");
  now.ms = 120;
  frames.push(frame("", 40));
  frames.push(frame("c", 80));
  assert.equal(due(), "c");
  frames.push(frame("", 120));
  assert.equal(due(), null);
});

test("a reply is shown once, at its first frame's arrival, held frames included", () => {
  const now = { ms: 0 };
  const { frames, shown, due } = view(now);
  frames.push(frame("idle", 0));
  frames.push(frame("", 40, "resp_1"));
  frames.push(frame("talk", 80, "resp_1"));
  assert.equal(due(), "idle");
  assert.deepEqual(shown, [["resp_1", 0]]);
  now.ms = 39;
  assert.equal(due(), null);
  now.ms = 40;
  assert.equal(due(), "talk");
  assert.deepEqual(shown, [["resp_1", 0]]);
});

test("a late first frame of the Session does not hold a later reply: the reply is timed from its own first frame", () => {
  const now = { ms: 300 };
  const { frames, shown, due } = view(now);
  frames.push(frame("idle", 0));
  assert.equal(due(), "idle");
  now.ms = 2050;
  frames.push(frame("talk0", 2000, "resp_1"));
  frames.push(frame("talk1", 2040, "resp_1"));
  assert.equal(due(), "talk0");
  assert.deepEqual(shown, [["resp_1", 2050]]);
  now.ms = 2090;
  assert.equal(due(), "talk1");
});

test("a reply whose voice started before its first frame arrived shows the frame the voice has reached", () => {
  const now = { ms: 0 };
  const { frames, due } = view(now);
  frames.push(frame("idle", 0));
  assert.equal(due(), "idle");
  now.ms = 1000;
  frames.voiceStarted("resp_1");
  now.ms = 1100;
  for (const [name, tStartMs] of [["talk0", 5000], ["talk1", 5040], ["talk2", 5080], ["talk3", 5120]]) frames.push(frame(name, tStartMs, "resp_1"));
  assert.equal(due(), "talk2");
  now.ms = 1120;
  assert.equal(due(), "talk3");
});

test("an interrupted reply keeps its last shown picture: its frames not yet due and later ones of it are dropped", () => {
  const now = { ms: 0 };
  const { frames, due } = view(now);
  frames.push(frame("t0", 0, "resp_1"));
  frames.push(frame("t1", 40, "resp_1"));
  assert.equal(due(), "t0");
  frames.drop("resp_1");
  frames.push(frame("t2", 80, "resp_1"));
  frames.push(frame("idle", 120));
  now.ms = 119;
  assert.equal(due(), null);
  now.ms = 120;
  assert.equal(due(), "idle");
});

test("a page that draws nothing keeps one picture of the frames that came due, and shows it and their reply at the next draw", () => {
  const now = { ms: 0 };
  const { frames, shown, due } = view(now);
  for (let index = 0; index < 50; index += 1) {
    now.ms = index * 40;
    frames.push(frame(`f${index}`, index * 40, index < 25 ? null : "resp_1"));
  }
  assert.equal(frames.queue.length, 0);
  assert.deepEqual(shown, []);
  assert.equal(due(), "f49");
  assert.deepEqual(shown, [["resp_1", 1960]]);
});

test("a cut reply's frame that came due before a draw is not drawn and does not show the reply", () => {
  const now = { ms: 0 };
  const { frames, shown, due } = view(now);
  frames.push(frame("t0", 0, "resp_1"));
  frames.drop("resp_1");
  assert.equal(due(), null);
  assert.deepEqual(shown, []);
});

test("draw decodes the due picture and only the newest decode reaches the canvas", async () => {
  const now = { ms: 0 };
  const { frames, canvas, drawn, closed, finish } = deferredDecodeView(now);
  frames.push(frame("a", 0));
  frames.draw();
  now.ms = 40;
  frames.push(frame("b", 40));
  frames.draw();
  finish[1]();
  finish[0]();
  await new Promise(setImmediate);
  assert.deepEqual(drawn, ["b"]);
  assert.deepEqual(closed.sort(), ["a", "b"]);
  assert.equal(canvas.hidden, false);
  assert.equal(canvas.width, 4);
});

test("a frame that does not decode is reported, not dropped silently", async () => {
  const errors = [];
  const frames = new VideoFrameView({ hidden: true }, {
    now: () => 0,
    decode: () => Promise.reject(new Error("not a JPEG")),
    onError: (error) => errors.push(error.message),
  });
  frames.push(frame("x", 0));
  frames.draw();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.deepEqual(errors, ["not a JPEG"]);
});

test("reset discards a pending decode even before the next draw", async () => {
  const { frames, canvas, drawn, closed, finish } = deferredDecodeView();
  frames.push(frame("previous", 0));
  frames.draw();
  frames.reset();
  finish[0]();
  await new Promise(setImmediate);
  assert.deepEqual(drawn, []);
  assert.deepEqual(closed, ["previous"]);
  assert.equal(canvas.hidden, true);
});

test("a decode from before reset cannot paint over the next session", async () => {
  const { frames, drawn, closed, finish } = deferredDecodeView();
  frames.push(frame("previous", 0));
  frames.draw();
  frames.reset();
  frames.push(frame("current", 0));
  frames.draw();
  finish[1]();
  finish[0]();
  await new Promise(setImmediate);
  assert.deepEqual(drawn, ["current"]);
  assert.deepEqual(closed.sort(), ["current", "previous"]);
});

test("the first picture is told once, and again after a reset", () => {
  const now = { ms: 0 };
  let told = 0;
  const frames = new VideoFrameView(null, { now: () => now.ms, onFirstPicture: () => told++ });
  frames.push(frame("", 0));
  frames.due();
  assert.equal(told, 0);
  frames.push(frame("a", 0));
  frames.push(frame("b", 0));
  frames.due();
  frames.push(frame("c", 0));
  frames.due();
  assert.equal(told, 1);
  frames.reset();
  frames.push(frame("d", 0));
  frames.due();
  assert.equal(told, 2);
});
