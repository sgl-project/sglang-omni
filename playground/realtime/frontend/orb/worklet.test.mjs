import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const workletSource = readFileSync(new URL("./worklet.js", import.meta.url), "utf8");

function createPlayback(sampleRate) {
  const statuses = [];
  const processors = new Map();
  const workletContext = vm.createContext({
    sampleRate,
    currentFrame: 0,
    currentTime: 0,
    AudioWorkletProcessor: class {
      constructor() {
        this.port = { postMessage: (status) => statuses.push(status) };
      }
    },
    registerProcessor: (name, processor) => processors.set(name, processor),
  });
  vm.runInContext(workletSource, workletContext);
  const processor = new (processors.get("playback-processor"))({});
  return {
    statuses,
    processor,
    send: (message) => processor.port.onmessage({ data: message }),
    render: (sampleCount = 128) => {
      const output = new Float32Array(sampleCount);
      for (let offset = 0; offset < sampleCount; offset += 128) {
        workletContext.currentTime = workletContext.currentFrame / sampleRate;
        processor.process([], [[output.subarray(offset, offset + 128)]]);
        workletContext.currentFrame += output.subarray(offset, offset + 128).length;
      }
      return output;
    },
  };
}

function createControlledPlayback(initialSamples = 128) {
  const playback = createPlayback(1000);
  playback.send({
    type: "config",
    turnBased: true,
    controlPlayback: true,
    initialSamples,
    maxJitterSamples: initialSamples,
  });
  return playback;
}

function replayCadence(sampleRate, intervalSeconds = 1) {
  const playback = createPlayback(sampleRate);
  playback.send({ type: "config", nativeUnitSamples: sampleRate });
  playback.send({ type: "open" });
  const gaps = [];
  let nextChunk = 0;
  let sounded = false;
  let gapSamples = 0;
  let audibleSamples = 0;
  for (let offset = 0; offset < sampleRate * 12; offset += 128) {
    if (offset >= nextChunk) {
      playback.send({ type: "push", samples: new Float32Array(sampleRate).fill(0.2), responseId: "reply" });
      nextChunk += sampleRate * intervalSeconds;
    }
    for (const sample of playback.render()) {
      if (Math.abs(sample) > 0.001) {
        audibleSamples += 1;
        sounded = true;
        if (gapSamples) gaps.push(gapSamples);
        gapSamples = 0;
      } else if (sounded) gapSamples += 1;
    }
  }
  return { gaps, audibleSamples, statuses: playback.statuses };
}

for (const sampleRate of [24000, 48000]) {
  test(`one-second native chunks stay continuous at ${sampleRate} Hz`, () => {
    const { gaps, audibleSamples, statuses } = replayCadence(sampleRate);
    const gapMilliseconds = gaps.map((samples) => Math.round(samples / sampleRate * 1000));
    assert.ok(gaps.every((samples) => samples <= 128), `interior gaps in milliseconds: ${JSON.stringify(gapMilliseconds)}`);
    assert.ok(audibleSamples >= sampleRate * 12 - 128 * 12, `only ${audibleSamples / sampleRate} audible seconds from 12 seconds of PCM`);
    assert.ok(statuses.every((status) => status.rate === 1), "nominal chunks must not trigger catch-up");
    assert.equal(statuses.at(-1).droppedMs, 0);
  });
}

test("a native buffer waits for its target and adapts upward after an underrun", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", initialSamples: 26400, maxJitterSamples: 72000, nativeUnitSamples: 24000 });
  playback.send({ type: "open" });
  playback.send({ type: "push", samples: new Float32Array(8640).fill(0.2), responseId: "reply" });
  assert.ok(playback.render(2400).every((sample) => sample === 0));
  playback.send({ type: "push", samples: new Float32Array(24000).fill(0.2), responseId: "reply" });
  assert.ok(playback.render(24000).every((sample) => Math.abs(sample - 0.2) < 1e-6));
  assert.equal(playback.statuses.at(-1).targetMs, 1100);

  const adaptive = createPlayback(24000);
  adaptive.send({ type: "config", initialSamples: 7200, maxJitterSamples: 9600, nativeUnitSamples: 24000 });
  adaptive.send({ type: "open" });
  adaptive.send({ type: "push", samples: new Float32Array(7200).fill(0.2), responseId: "reply" });
  adaptive.render(7200);
  adaptive.render(2400);
  assert.equal(adaptive.statuses.at(-1).targetMs, 400);
  adaptive.send({ type: "push", samples: new Float32Array(9600).fill(0.2), responseId: "reply" });
  adaptive.render(9600);
  adaptive.render(2400);
  assert.equal(adaptive.statuses.at(-1).targetMs, 400);
});

test("backlog accelerates without dropping unless a skip policy is configured and the hard cap still applies", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", nativeUnitSamples: 24000 });
  playback.send({ type: "push", samples: new Float32Array(48000).fill(0.2) });
  playback.render();
  assert.equal(playback.statuses.at(-1).rate, 1.25);
  assert.equal(playback.statuses.at(-1).droppedMs, 0);

  const skipping = createPlayback(24000);
  skipping.send({ type: "config", nativeUnitSamples: 24000, maxSamples: 96000, catchUp: { skip: 1.5 } });
  skipping.send({ type: "push", samples: new Float32Array(72000).fill(0.2) });
  skipping.render();
  assert.equal(skipping.statuses.at(-1).droppedMs, 1300);
  assert.ok(skipping.statuses.at(-1).queueMs > 1600);

  const capped = createPlayback(24000);
  capped.send({ type: "config", nativeUnitSamples: 240000, maxSamples: 60000, keepSamples: 36000 });
  capped.send({ type: "push", samples: new Float32Array(72000).fill(0.2) });
  capped.render();
  assert.equal(capped.statuses.at(-1).droppedMs, 1500);
  assert.ok(capped.statuses.at(-1).queueMs <= 1500);
});

test("genuinely late chunks still report underruns", () => {
  const { gaps, statuses } = replayCadence(24000, 1.2);
  assert.ok(gaps.some((samples) => samples >= 24000 * 0.15));
  assert.ok(statuses.at(-1).underruns >= 5);
  assert.equal(statuses.at(-1).responseOpen, true);
});

test("unknown or invalid native units retain the default catch-up policy", () => {
  for (const nativeUnitSamples of [undefined, 0, -1, NaN, Infinity, 1.5, "24000"]) {
    const playback = createPlayback(24000);
    playback.send({ type: "config", nativeUnitSamples });
    playback.send({ type: "push", samples: new Float32Array(24000).fill(0.2) });
    playback.render();
    assert.equal(playback.statuses.at(-1).rate, 1.12);
  }
});

test("flush drains a short response without counting terminal silence as an underrun", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "open" });
  playback.send({ type: "push", samples: new Float32Array(2400).fill(0.2) });
  playback.send({ type: "flush" });
  const output = playback.render(4800);
  assert.equal(output.filter((sample) => sample > 0.1).length, 2400);
  assert.equal(playback.statuses.at(-1).underruns, 0);
  assert.equal(playback.statuses.at(-1).responseOpen, false);
});

test("pause freezes the playback cursor and resume preserves PCM that arrives during the hold", () => {
  const playback = createControlledPlayback();
  const { processor } = playback;
  playback.send({ type: "open", responseId: "reply" });
  const first = Float32Array.from({ length: 512 }, (_, index) => (index + 1) / 1000);
  const held = new Float32Array(200).fill(0.6);
  playback.send({ type: "push", samples: first, responseId: "reply" });
  assert.deepEqual(playback.render(128), first.slice(0, 128));

  playback.send({ type: "pause", responseId: "reply", controlId: "pause-1" });
  playback.send({ type: "push", samples: held, responseId: "reply" });
  const heldQueue = processor.queuedSamples;
  const playedSamples = processor.playedSamples;
  const adaptationClock = processor.sinceUnderrun;
  const target = processor.target;
  const underruns = processor.underruns;
  assert.ok(playback.render(256).every((sample) => sample === 0));
  assert.equal(processor.queuedSamples, heldQueue);
  assert.equal(processor.playedSamples, playedSamples);
  assert.equal(processor.sinceUnderrun, adaptationClock);
  assert.equal(processor.target, target);
  assert.equal(processor.underruns, underruns);
  const status = playback.statuses.filter((message) => message.type === "status").at(-1);
  assert.equal(status.paused, true);
  assert.equal(status.outputRms, 0);

  playback.send({ type: "resume", responseId: "reply", controlId: "resume-1" });
  assert.deepEqual(playback.render(584), Float32Array.from([...first.slice(128), ...held]));
});

test("pause before PCM keeps startup threshold and a short flushed response drains after resume", () => {
  const playback = createControlledPlayback(300);
  const { processor } = playback;
  playback.send({ type: "open", responseId: "short" });
  playback.send({ type: "pause", responseId: "short" });
  const samples = Float32Array.from({ length: 250 }, (_, index) => (index + 1) / 1000);
  playback.send({ type: "push", samples: samples.slice(0, 200), responseId: "short" });
  assert.ok(playback.render(256).every((sample) => sample === 0));
  assert.equal(processor.started, false);
  assert.equal(processor.queuedSamples, 200);
  playback.send({ type: "resume", responseId: "short" });
  assert.ok(playback.render(128).every((sample) => sample === 0));
  assert.equal(processor.started, false);

  playback.send({ type: "pause", responseId: "short" });
  playback.send({ type: "push", samples: samples.slice(200), responseId: "short" });
  playback.send({ type: "flush", responseId: "short" });
  assert.equal(processor.responseOpen, false);
  assert.equal(processor.paused, true);
  assert.ok(playback.render(128).every((sample) => sample === 0));
  assert.equal(processor.queuedSamples, 250);
  playback.send({ type: "resume", responseId: "short" });
  const output = playback.render(256);
  assert.deepEqual(output.slice(0, 250), samples);
  assert.ok(output.slice(250).every((sample) => sample === 0));
  assert.equal(playback.statuses.filter((message) => message.type === "status").at(-1).underruns, 0);
});

test("stop while paused discards one response and stale controls cannot affect its replacement", () => {
  const playback = createControlledPlayback();
  const { processor } = playback;
  playback.send({ type: "open", responseId: "old" });
  playback.send({ type: "push", samples: new Float32Array(400).fill(0.25), responseId: "old" });
  assert.ok(playback.render(128).every((sample) => sample === Math.fround(0.25)));
  const adaptationClock = processor.sinceUnderrun;
  playback.send({ type: "pause", responseId: "old" });
  playback.send({ type: "push", samples: new Float32Array(100).fill(0.4), responseId: "old" });
  assert.ok(playback.render(256).every((sample) => sample === 0));

  playback.send({ type: "stop", responseId: "old", controlId: "stop-old" });
  assert.equal(processor.sinceUnderrun, adaptationClock);
  assert.equal(processor.activeResponseId, null);
  assert.equal(processor.paused, false);
  assert.equal(processor.responseOpen, false);
  playback.send({ type: "push", samples: new Float32Array(80).fill(0.75), responseId: "old" });
  playback.send({ type: "resume", responseId: "old", controlId: "stale-resume" });
  assert.equal(processor.queuedSamples, 0);

  playback.send({ type: "open", responseId: "next" });
  assert.equal(processor.sinceUnderrun, adaptationClock);
  const next = Float32Array.from({ length: 300 }, (_, index) => (index + 1) / 2000);
  playback.send({ type: "push", samples: next, responseId: "next" });
  playback.send({ type: "pause", responseId: "next" });
  playback.send({ type: "resume", responseId: "old", controlId: "stale-resume-next" });
  playback.send({ type: "stop", responseId: "old", controlId: "stale-stop" });
  playback.send({ type: "cancel", responseId: "old", controlId: "stale-cancel" });
  playback.send({ type: "flush", responseId: "old" });
  assert.ok(playback.render(128).every((sample) => sample === 0));
  assert.equal(processor.responseOpen, true);
  assert.equal(processor.paused, true);
  playback.send({ type: "resume", responseId: "next" });
  assert.deepEqual(playback.render(128), next.slice(0, 128));
  assert.ok(playback.statuses.some((message) => message.type === "control.applied" && message.command === "resume" && message.accepted === false));
});

test("buffered tails remain response-owned after flush and a stop can discard them", () => {
  const playback = createControlledPlayback(300);
  const { processor } = playback;
  playback.send({ type: "open", responseId: "finished" });
  const finished = Float32Array.from({ length: 120 }, (_, index) => (index + 1) / 1000);
  playback.send({ type: "push", samples: finished, responseId: "finished" });
  playback.send({ type: "flush", responseId: "finished" });
  playback.send({ type: "push", samples: new Float32Array(64).fill(0.9), responseId: "finished" });
  assert.equal(processor.queuedSamples, finished.length);
  assert.equal(processor.activeResponseId, "finished");
  assert.equal(processor.responseOpen, false);
  const output = playback.render(128);
  assert.deepEqual(output.slice(0, finished.length), finished.slice());
  assert.ok(output.slice(finished.length).every((sample) => sample === 0));

  playback.send({ type: "open", responseId: "tail" });
  playback.send({ type: "push", samples: finished, responseId: "tail" });
  playback.send({ type: "flush", responseId: "tail" });
  assert.equal(processor.queuedSamples, finished.length);
  assert.equal(processor.activeResponseId, "tail");
  playback.send({ type: "stop", responseId: "tail" });
  assert.ok(playback.render(128).every((sample) => sample === 0));
  assert.equal(processor.activeResponseId, null);
});

test("cancel removes only its response and clear stops all queued audio", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", nativeUnitSamples: 24000 });
  playback.send({ type: "push", samples: new Float32Array(12000).fill(0.2), responseId: "old" });
  playback.send({ type: "push", samples: new Float32Array(12000).fill(-0.2), responseId: "new" });
  playback.render();
  playback.send({ type: "cancel", responseId: "old" });
  const output = playback.render(12000);
  assert.ok(output.filter((sample) => sample > 0).length <= 240);
  assert.ok(output.filter((sample) => sample < -0.1).length >= 11760);
  playback.send({ type: "clear" });
  assert.ok(playback.render(480).subarray(240).every((sample) => sample === 0));
});

test("reset starts a fresh generation with fresh counters and status energy", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", maxSamples: 48000, keepSamples: 24000 });
  playback.send({ type: "open" });
  playback.send({ type: "push", samples: new Float32Array(72000).fill(0.2) });
  playback.render();
  assert.ok(playback.statuses.at(-1).droppedMs > 0);
  playback.render();
  const previousCount = playback.statuses.length;
  playback.send({ type: "reset", generation: 7 });
  const output = playback.render();
  assert.equal(playback.statuses.length, previousCount + 1);
  const status = playback.statuses.at(-1);
  assert.equal(status.generation, 7);
  assert.equal(status.responseOpen, false);
  for (const counter of ["droppedMs", "underruns", "playedMs", "queueMs"]) assert.equal(status[counter], 0);
  assert.equal(status.rate, 1);
  assert.equal(status.buffering, true);
  const energy = output.reduce((total, sample) => total + sample * sample, 0);
  assert.ok(Math.abs(status.outputRms - Math.sqrt(energy / output.length)) < 1e-8);
});

for (const sampleRate of [24000, 48000]) {
  test(`turn-based cold, bursty and long replies keep every sample at ${sampleRate} Hz`, () => {
    const playback = createPlayback(sampleRate);
    playback.send({ type: "config", turnBased: true, nativeUnitSamples: sampleRate / 5 });
    playback.send({ type: "open" });
    assert.ok(playback.render(sampleRate).every((sample) => sample === 0));

    const speech = Float32Array.from({ length: sampleRate * 12 }, (_, index) => (index % 1000 + 1) / 1024);
    playback.send({ type: "push", samples: speech.slice(0, sampleRate / 10), responseId: "reply" });
    assert.ok(playback.render().every((sample) => sample === 0));
    playback.send({ type: "push", samples: speech.slice(sampleRate / 10, sampleRate), responseId: "reply" });
    const rendered = new Float32Array(speech.length);
    rendered.set(playback.render(sampleRate));
    // The next burst arrives after playback has run dry.
    assert.ok(playback.render(sampleRate).every((sample) => sample === 0));
    for (let offset = sampleRate; offset < speech.length; offset += sampleRate * 2) {
      playback.send({ type: "push", samples: speech.slice(offset, offset + sampleRate * 2), responseId: "reply" });
    }
    playback.send({ type: "trim", keepSamples: sampleRate / 2 });
    playback.send({ type: "flush" });
    for (let offset = sampleRate; offset < rendered.length; offset += 128) {
      rendered.set(playback.render(Math.min(128, rendered.length - offset)), offset);
    }
    assert.equal(rendered.findIndex((sample, index) => sample !== speech[index]), -1, "playback must preserve the complete sample sequence");
    assert.ok(playback.statuses.every((status) => status.rate === 1 && status.droppedMs === 0));
    assert.ok(playback.render().every((sample) => sample === 0));
  });
}

test("turn-based cancellation preserves the next reply and clear stops playback", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", turnBased: true });
  playback.send({ type: "push", samples: new Float32Array(72000).fill(0.2), responseId: "old" });
  playback.send({ type: "push", samples: new Float32Array(48000).fill(-0.2), responseId: "new" });
  playback.render();
  playback.send({ type: "cancel", responseId: "old" });
  const output = playback.render(48240);
  assert.ok(output.subarray(240).every((sample) => sample === Math.fround(-0.2)));
  assert.equal(playback.statuses.at(-1).droppedMs, 0);
  playback.send({ type: "push", samples: new Float32Array(72000).fill(0.2), responseId: "new" });
  playback.send({ type: "clear" });
  assert.ok(playback.render(480).subarray(240).every((sample) => sample === 0));
});

test("audio a stall's catch-up skips counts as passed, so pushedMs minus queueMs is where the voice is", () => {
  const playback = createPlayback(24000);
  playback.send({ type: "config", maxSamples: 24000, keepSamples: 12000 });
  playback.send({ type: "push", samples: new Float32Array(36000).fill(0.2), responseId: "reply" });
  playback.render(2400);
  const { pushedMs, queueMs, playedMs, droppedMs } = playback.statuses.at(-1);
  assert.equal(droppedMs, 1000);
  assert.ok(Math.abs(pushedMs - queueMs - (droppedMs + playedMs)) < 20);
});
