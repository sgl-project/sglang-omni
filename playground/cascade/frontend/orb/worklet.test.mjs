import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const source = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

function loadProcessor() {
  const posted = [];
  let Processor;
  class AudioWorkletProcessor {
    constructor() {
      this.port = {
        onmessage: null,
        postMessage: (message) => posted.push(message),
      };
    }
  }
  vm.runInNewContext(source, {
    AudioWorkletProcessor,
    currentFrame: 0,
    sampleRate: 10,
    registerProcessor: (_name, processor) => {
      Processor = processor;
    },
  });
  return { Processor, posted };
}

function push(processor, responseId, samples) {
  processor.port.onmessage({
    data: { type: "push", responseId, samples: Float32Array.from(samples) },
  });
}

function block(processor, length = 4) {
  const output = [new Float32Array(length)];
  processor.process([], [[output[0]]]);
  return output[0];
}

test("the worklet waits for its configured jitter target", () => {
  const { Processor, posted } = loadProcessor();
  const processor = new Processor({ processorOptions: { initialSamples: 4 } });
  push(processor, "resp_0", [1, 1]);
  assert.deepEqual([...block(processor)], [0, 0, 0, 0]);
  assert.equal(processor.started, false);
  assert.equal(posted.some((message) => message.type === "underrun"), false);

  push(processor, "resp_0", [1, 1]);
  assert.deepEqual([...block(processor)], [1, 1, 1, 1]);
  assert.equal(processor.started, true);
});

test("running dry before a flush reports one underrun at the played position", () => {
  const { Processor, posted } = loadProcessor();
  const processor = new Processor({ processorOptions: { initialSamples: 4 } });
  push(processor, "resp_0", [1, 1, 1, 1]);
  block(processor);
  block(processor);
  const underruns = posted.filter((message) => message.type === "underrun");
  assert.equal(underruns.length, 1);
  assert.equal(underruns[0].responseId, "resp_0");
  assert.equal(underruns[0].samples, 4);
});

test("a flushed short reply drains without being counted as an underrun", () => {
  const { Processor, posted } = loadProcessor();
  const processor = new Processor({ processorOptions: { initialSamples: 4 } });
  push(processor, "resp_0", [1, 1]);
  processor.port.onmessage({ data: { type: "flush" } });
  block(processor);
  assert.equal(posted.some((message) => message.type === "underrun"), false);
});
