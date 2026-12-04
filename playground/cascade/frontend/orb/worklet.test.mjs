import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");
const SAMPLE_RATE = 24000;

function createPlayback() {
  const processors = new Map();
  vm.runInNewContext(workletSource, {
    sampleRate: SAMPLE_RATE,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { postMessage() {} };
      }
    },
    registerProcessor: (name, processor) => processors.set(name, processor),
  });
  const processor = new (processors.get("playback-processor"))({});
  const render = (sampleCount) => {
    const output = new Float32Array(sampleCount);
    for (let offset = 0; offset < sampleCount; offset += 128) processor.process([], [[output.subarray(offset, offset + 128)]]);
    return output;
  };
  const send = (message) => processor.port.onmessage({ data: message });
  return {
    send,
    push: (durationMs, responseId) => send({ type: "push", samples: new Float32Array(durationMs * SAMPLE_RATE / 1000).fill(0.2), responseId }),
    render,
    playOut: () => render(SAMPLE_RATE),
  };
}

function queuedMsAtStart(playback, responseId) {
  for (let queuedMs = 10; queuedMs <= 1000; queuedMs += 10) {
    playback.push(10, responseId);
    if (playback.render(128).some((sample) => sample !== 0)) return queuedMs;
  }
  return null;
}

test("a reply plays once 100 ms of it is queued, and each underrun inside a reply adds 100 ms up to 300 ms until the session resets", () => {
  const playback = createPlayback();
  assert.equal(queuedMsAtStart(playback, "reply"), 100);
  playback.playOut();
  assert.equal(queuedMsAtStart(playback, "reply"), 200);
  playback.playOut();
  assert.equal(queuedMsAtStart(playback, "reply"), 300);
  playback.playOut();
  assert.equal(queuedMsAtStart(playback, "reply"), 300);
  playback.playOut();
  playback.send({ type: "reset" });
  assert.equal(queuedMsAtStart(playback, "next session"), 100);
});

test("a reply whose audio plays out at its end, before or after its response.done, does not raise the buffer", () => {
  const playback = createPlayback();
  assert.equal(queuedMsAtStart(playback, "first"), 100);
  playback.send({ type: "flush", responseId: "first" });
  playback.playOut();
  assert.equal(queuedMsAtStart(playback, "second"), 100);
  playback.playOut();
  playback.send({ type: "flush", responseId: "second" });
  assert.equal(queuedMsAtStart(playback, "third"), 100);
});
