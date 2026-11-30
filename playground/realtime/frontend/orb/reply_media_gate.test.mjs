import assert from "node:assert/strict";
import test from "node:test";

import { ReplyMediaGate } from "./reply_media_gate.js";

const WAIT_MS = 600;
const FOLLOWING = { modality: "motion", format: "test_motion", params: { fps: 30, follows_replies: true, reply_media_wait_ms: WAIT_MS } };

function gate(ports = [FOLLOWING], draws = () => true) {
  const clock = { ms: 0 };
  const posted = [];
  const mediaGate = new ReplyMediaGate({ now: () => clock.ms, post: (message) => posted.push([message.type, message.responseId]) });
  mediaGate.follow(ports, draws);
  return { clock, posted, mediaGate };
}

test("a reply's audio waits until its first frame shows, then plays and plays out once the reply ended", () => {
  const { posted, mediaGate } = gate();
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "completed");
  assert.deepEqual(posted, []);
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["push", "resp_1"], ["push", "resp_1"], ["flush", "resp_1"]]);
  assert.equal(mediaGate.replies.size, 0);
});

test("a cancelled reply drops its held audio, and one whose frame never shows plays after its port's wait", () => {
  const { clock, posted, mediaGate } = gate();
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "cancelled");
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["cancel", "resp_1"]]);
  mediaGate.open("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  clock.ms = WAIT_MS - 1;
  mediaGate.tick();
  assert.deepEqual(posted, [["cancel", "resp_1"]]);
  clock.ms = WAIT_MS;
  mediaGate.tick();
  assert.deepEqual(posted, [["cancel", "resp_1"], ["push", "resp_2"]]);
});

test("no audio waits without a drawn port that follows replies, nor audio outside an open reply", () => {
  const unfollowed = { ...FOLLOWING, params: { fps: 30 } };
  for (const [ports, draws, responseId] of [[[unfollowed], () => true, "resp_1"], [[FOLLOWING], () => false, "resp_1"], [[FOLLOWING], () => true, null]]) {
    const { posted, mediaGate } = gate(ports, draws);
    mediaGate.open("resp_1");
    mediaGate.audio(new Float32Array(4), responseId);
    assert.deepEqual(posted, [["push", responseId]]);
  }
});

test("with several ports that follow replies a reply waits for the longest of their waits", () => {
  const port = (format, wait) => ({ ...FOLLOWING, format, params: { ...FOLLOWING.params, reply_media_wait_ms: wait } });
  const { clock, posted, mediaGate } = gate([port("test_motion", 1000), port("test_video", 800)]);
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  clock.ms = 999;
  mediaGate.tick();
  assert.deepEqual(posted, []);
  clock.ms = 1000;
  mediaGate.tick();
  assert.deepEqual(posted, [["push", "resp_1"]]);
});

test("a hang-up or an interrupt drops the held audio, which never plays after it", () => {
  const { clock, posted, mediaGate } = gate();
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.clear();
  clock.ms = WAIT_MS;
  mediaGate.tick();
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, []);
});

test("an ended reply released after a newer reply opened does not close the newer one, and a shown reply is forgotten at its end", () => {
  const { posted, mediaGate } = gate();
  mediaGate.open("resp_1");
  mediaGate.audio(new Float32Array(4), "resp_1");
  mediaGate.end("resp_1", "completed");
  mediaGate.open("resp_2");
  mediaGate.shown("resp_1");
  assert.deepEqual(posted, [["push", "resp_1"]]);
  mediaGate.shown("resp_2");
  mediaGate.audio(new Float32Array(4), "resp_2");
  mediaGate.end("resp_2", "completed");
  assert.deepEqual(posted, [["push", "resp_1"], ["push", "resp_2"], ["flush", "resp_2"]]);
  assert.equal(mediaGate.replies.size, 0);
});
