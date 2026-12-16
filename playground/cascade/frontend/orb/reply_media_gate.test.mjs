import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { runInNewContext } from "node:vm";

import { ReplyMediaGate } from "./reply_media_gate.js";

const WAIT_MS = 600;
const FOLLOWING = { modality: "motion", format: "test_motion", params: { fps: 30, reply_media_wait_ms: WAIT_MS } };

function gate(t, ports = [FOLLOWING], draws = () => true) {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const posted = [];
  const released = [];
  const page = { hidden: false };
  const mediaGate = new ReplyMediaGate({
    post: (message) => posted.push([message.type, message.responseId]),
    record: (event) => released.push([event.type, event.responseId, event.cause]),
    isPageHidden: () => page.hidden,
  });
  mediaGate.follow(ports, draws);
  return { posted, released, page, mediaGate };
}

test("a reply's audio waits until its first frame shows, then plays and plays out once the reply ended", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "completed");
  assert.deepEqual(posted, []);
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["push", "resp_1"], ["push", "resp_1"], ["flush", "resp_1"]]);
  t.mock.timers.tick(WAIT_MS);
  assert.deepEqual(posted, [["push", "resp_1"], ["push", "resp_1"], ["flush", "resp_1"]]);
});

test("a cancelled reply drops its held audio, and one whose frame never shows plays after its port's wait from its first audio", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "cancelled");
  t.mock.timers.tick(WAIT_MS);
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["cancel", "resp_1"]]);
  mediaGate.open("resp_2");
  t.mock.timers.tick(WAIT_MS);
  mediaGate.audio(new Float32Array(4), "resp_2");
  t.mock.timers.tick(WAIT_MS - 1);
  assert.deepEqual(posted, [["cancel", "resp_1"]]);
  t.mock.timers.tick(1);
  assert.deepEqual(posted, [["cancel", "resp_1"], ["push", "resp_2"]]);
});

test("a held reply plays after its wait when no frame shows, and plays out if it ended meanwhile", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "completed");
  t.mock.timers.tick(WAIT_MS);
  assert.deepEqual(posted, [["push", "resp_1"], ["flush", "resp_1"]]);
});

test("a reply that ends holding no audio plays out at its end", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.end("resp_1", "completed");
  assert.deepEqual(posted, [["flush", "resp_1"]]);
  mediaGate.open("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  assert.deepEqual(posted, [["flush", "resp_1"]]);
});

test("no audio waits without a drawn port that follows replies, nor audio outside an open reply", (t) => {
  const unfollowed = { ...FOLLOWING, params: { fps: 30 } };
  for (const [ports, draws, responseId] of [[[unfollowed], () => true, "resp_1"], [[FOLLOWING], () => false, "resp_1"], [[FOLLOWING], () => true, null]]) {
    const { posted, released, mediaGate } = gate(t, ports, draws);
    mediaGate.open("resp_1");
    mediaGate.audio(new Float32Array(4), responseId);
    assert.deepEqual(posted, [["push", responseId]]);
    assert.deepEqual(released, []);
    t.mock.timers.reset();
  }
});

test("with several ports that follow replies a reply waits for the longest of their waits", (t) => {
  const port = (format, wait) => ({ ...FOLLOWING, format, params: { ...FOLLOWING.params, reply_media_wait_ms: wait } });
  const { posted, mediaGate } = gate(t, [port("test_motion", 1000), port("test_video", 800)]);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  t.mock.timers.tick(999);
  assert.deepEqual(posted, []);
  t.mock.timers.tick(1);
  assert.deepEqual(posted, [["push", "resp_1"]]);
});

test("a hang-up or an interrupt drops the held audio, which never plays after it", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.clear();
  t.mock.timers.tick(WAIT_MS);
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, []);
});

test("an ended reply released after a newer reply opened still plays out, and a shown reply is forgotten at its end", (t) => {
  const { posted, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "completed");
  mediaGate.open("resp_2");
  assert.deepEqual(posted, []);
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["push", "resp_1"], ["flush", "resp_1"]]);
  mediaGate.shown("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  mediaGate.end("resp_2", "completed");
  assert.deepEqual(posted, [["push", "resp_1"], ["flush", "resp_1"], ["push", "resp_2"], ["flush", "resp_2"]]);
  assert.equal(mediaGate.replies.size, 0);
});

test("the trace gets what ended each held reply's wait: its first frame, or the wait running out", (t) => {
  const { released, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.shown("resp_1");
  mediaGate.end("resp_1", "completed");
  mediaGate.open("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  t.mock.timers.tick(WAIT_MS);
  mediaGate.shown("resp_2");
  assert.deepEqual(released, [["reply_media.release", "resp_1", "frame"], ["reply_media.release", "resp_2", "wait"]]);
});

test("a hidden page holds no reply: the held one plays when the page hides, and one that opens while it is hidden plays on arrival", (t) => {
  const { posted, released, page, mediaGate } = gate(t);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  page.hidden = true;
  mediaGate.pageHidden();
  assert.deepEqual(posted, [["push", "resp_1"]]);
  mediaGate.end("resp_1", "completed");
  mediaGate.open("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  assert.deepEqual(posted, [["push", "resp_1"], ["flush", "resp_1"], ["push", "resp_2"]]);
  mediaGate.end("resp_2", "completed");
  page.hidden = false;
  mediaGate.open("resp_3");
  mediaGate.audio(new Float32Array(4), "resp_3");
  assert.deepEqual(posted, [["push", "resp_1"], ["flush", "resp_1"], ["push", "resp_2"], ["flush", "resp_2"]]);
  assert.deepEqual(released, [["reply_media.release", "resp_1", "hidden"]]);
});

function playback() {
  const reports = [];
  let Playback;
  runInNewContext(readFileSync(new URL("./worklet.js", import.meta.url), "utf8"), {
    sampleRate: 24000,
    AudioWorkletProcessor: class {
      port = { postMessage: ({ responseId, samples, cut }) => reports.push([responseId, samples, cut]) };
    },
    registerProcessor(name, processor) {
      if (name === "playback-processor") Playback = processor;
    },
  });
  const player = new Playback({ processorOptions: { initialSamples: 256 } });
  const send = (type, responseId, size) => player.port.onmessage({ data: { type, responseId, samples: size && new Float32Array(size) } });
  const draw = () => player.process([], [[new Float32Array(128)]]);
  return { reports, send, draw };
}

test("clearing an unstarted reply removes it from heard history exactly once", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 96);
  draw();
  send("clear");
  send("clear");
  assert.deepEqual(reports, [["a", 0, true]]);
});

test("an interruption reports the playing prefix and zero for each queued reply", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 320);
  send("push", "b", 32);
  send("push", "b", 64);
  send("push", "c", 128);
  draw();
  send("clear");
  assert.deepEqual(reports, [["a", 128, true], ["b", 0, true], ["c", 0, true]]);
});

test("a drained reply stays complete when the next reply is cut during buffering", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 85);
  send("flush", "a");
  draw();
  send("push", "b", 32);
  send("clear");
  assert.deepEqual(reports, [["a", 85, false], ["b", 0, true]]);
});

test("adjacent replies each report their full duration across a shared output block", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 36);
  send("push", "a", 127);
  send("push", "b", 100);
  draw();
  draw();
  draw();
  assert.deepEqual(reports, [["a", 163, false], ["b", 100, false]]);
});

test("the last block of a reply can land exactly on the render boundary", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 128);
  send("flush", "a");
  draw();
  send("push", "b", 96);
  send("flush", "b");
  draw();
  assert.deepEqual(reports, [["a", 128, false], ["b", 96, false]]);
});

test("cancelling a queued reply keeps the playing reply and its sample offset", () => {
  const { reports, send, draw } = playback();
  send("push", "a", 196);
  send("push", "b", 70);
  draw();
  send("cancel", "b");
  draw();
  assert.deepEqual(reports, [["b", 0, true], ["a", 196, false]]);
});
