import assert from "node:assert/strict";
import test from "node:test";

import { appendTranscriptDelta, DuplexSession } from "./session.js";

test("transcript deltas recover spaces lost at unit boundaries", () => {
  const units = [
    "The platinum card",
    "offers higher reward",
    "multipliers,",
    "including",
    "annual account fees,",
    "travel insurance",
    "and access",
    "to airport lounge",
    "s.",
    "If you travel frequently,",
    "the benefits",
    "can easily",
    "offset the cost.",
  ];
  const transcript = units.reduce(appendTranscriptDelta, "");
  assert.equal(
    transcript,
    "The platinum card offers higher reward multipliers, including annual account fees, travel insurance and access to airport lounges. If you travel frequently, the benefits can easily offset the cost.",
  );
});

test("transcript deltas keep split words and contractions intact", () => {
  assert.equal(appendTranscriptDelta("It'", " s"), "It's");
  assert.equal(appendTranscriptDelta("It", "' s"), "It's");
  assert.equal(appendTranscriptDelta("", "It' s fine"), "It's fine");
  assert.equal(appendTranscriptDelta("don'", "t"), "don't");
  assert.equal(appendTranscriptDelta("to airport lounge", "s."), "to airport lounges.");
  assert.equal(appendTranscriptDelta("lounge", "s"), "lounges");
});

test("transcript deltas preserve Chinese text without inserting spaces", () => {
  const transcript = ["你好", "，今天", "天气", "怎么样？"].reduce(appendTranscriptDelta, "");
  assert.equal(transcript, "你好，今天天气怎么样？");
  assert.equal(appendTranscriptDelta("中文", "测试"), "中文测试");
});

test("transcript deltas do not double existing spaces", () => {
  assert.equal(appendTranscriptDelta("Hello", " world"), "Hello world");
  assert.equal(appendTranscriptDelta("Hello ", "world"), "Hello world");
  assert.equal(appendTranscriptDelta("Hello ", " world"), "Hello world");
});

test("a session normalizes transcript deltas across units", async () => {
  const sent = [];
  const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0 });
  await session.handle({ type: "session.created", session: { id: "s" } });
  for (const delta of ["The platinum card", "offers higher reward", "multipliers,", "including", "to airport lounge", "s."]) {
    await session.handle({ type: "response.output_audio_transcript.delta", delta });
  }
  assert.equal(
    session.transcript,
    "The platinum card offers higher reward multipliers, including to airport lounges.",
  );
});
