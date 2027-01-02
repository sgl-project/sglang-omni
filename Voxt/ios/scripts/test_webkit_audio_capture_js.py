import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SWIFT_FILE = ROOT / "Voxt/ios/App/Keyboard/ExperimentalWebKit/WebKitAudioCapture.swift"


def extract_capture_js() -> str:
    text = SWIFT_FILE.read_text(encoding="utf-8")
    m = re.search(r"<script>(.*?)</script>", text, flags=re.S)
    if not m:
        raise AssertionError(f"Could not find <script> block in {SWIFT_FILE}")
    return m.group(1)


def run_node_harness(test_body: str) -> str:
    js_src = extract_capture_js()
    harness = (
        r"""
const assert = require('node:assert/strict');

function makeHarness(config) {
  const posted = [];
  let enumerateCalls = 0;
  let audioCtxCreated = 0;
  let activeStream = null;
  let nextStreamRate = config.initialRate || 48000;
  let nextStreamLabel = config.initialLabel || 'iPhone Microphone';
  let currentInputs = config.inputs || [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone' },
  ];
  let getUserMediaCalls = [];
  let rejectNextGetUserMedia = false;
  let activeProcessor = null;

  function makeStream(label, rate) {
    let stopped = false;
    const track = {
      label,
      stop() { stopped = true; },
      getSettings() {
        return { sampleRate: rate, echoCancellation: false, noiseSuppression: false };
      },
      isStopped() { return stopped; }
    };
    return {
      __label: label,
      __rate: rate,
      getTracks() { return [track]; },
      getAudioTracks() { return [track]; },
      isStopped() { return stopped; }
    };
  }

  class FakeAudioContext {
    constructor() {
      audioCtxCreated += 1;
      this.state = 'running';
      this.sampleRate = nextStreamRate;
      this.destination = {};
      this.onstatechange = null;
      this.closed = false;
    }
    async resume() {
      this.state = 'running';
    }
    async close() {
      this.closed = true;
      this.state = 'closed';
    }
    createMediaStreamSource(stream) {
      return {
        stream,
        connect() {},
        disconnect() {}
      };
    }
    createScriptProcessor() {
      const node = {
        onaudioprocess: null,
        connect() {},
        disconnect() {}
      };
      activeProcessor = node;
      return node;
    }
  }

  const windowObj = {
    AudioContext: FakeAudioContext,
    webkitAudioContext: FakeAudioContext,
    webkit: {
      messageHandlers: {
        voxtAudio: {
          postMessage(msg) { posted.push(msg); }
        }
      }
    }
  };

  const navigatorObj = {
    mediaDevices: {
      async enumerateDevices() {
        enumerateCalls += 1;
        return currentInputs.slice();
      },
      async getUserMedia(constraints) {
        getUserMediaCalls.push(constraints);
        if (rejectNextGetUserMedia) {
          rejectNextGetUserMedia = false;
          throw new Error('device busy');
        }
        const audio = constraints && constraints.audio ? constraints.audio : {};
        if (typeof config.onGetUserMedia === 'function') {
          const custom = config.onGetUserMedia(audio, currentInputs);
          if (custom) {
            nextStreamRate = custom.rate;
            nextStreamLabel = custom.label;
            activeStream = makeStream(custom.label, custom.rate);
            return activeStream;
          }
        }
        const exactId = audio.deviceId && audio.deviceId.exact;
        const idealId = audio.deviceId && audio.deviceId.ideal;
        let chosen = null;
        if (exactId) {
          chosen = currentInputs.find(d => d.deviceId === exactId);
          if (!chosen) throw new Error('OverconstrainedError');
        } else if (idealId) {
          chosen = currentInputs.find(d => d.deviceId === idealId) || currentInputs[0];
        } else {
          chosen = currentInputs.find(d => d.label === nextStreamLabel) || currentInputs[0];
        }
        const rate = chosen.rate || nextStreamRate;
        nextStreamRate = rate;
        activeStream = makeStream(chosen.label, rate);
        return activeStream;
      }
    }
  };

  let perfNow = 0;
  const performanceObj = { now() { perfNow += 100; return perfNow; } };

  const fn = new Function('window', 'navigator', 'performance', 'btoa', __VOXT_JS__);
  fn(windowObj, navigatorObj, performanceObj, (str) => Buffer.from(str, 'binary').toString('base64'));

  function decodeAllPCM16() {
    const bufs = [];
    for (const msg of posted) {
      if (msg.type === 'chunk' && msg.pcmBase64) {
        bufs.push(Buffer.from(msg.pcmBase64, 'base64'));
      }
      if (msg.type === 'audio' && msg.trailingPcmBase64) {
        bufs.push(Buffer.from(msg.trailingPcmBase64, 'base64'));
      }
    }
    const merged = Buffer.concat(bufs);
    const out = new Int16Array(Math.floor(merged.length / 2));
    for (let i = 0; i < out.length; i++) {
      out[i] = merged.readInt16LE(i * 2);
    }
    return out;
  }

  function emitSine(freqHz, durationSec, sampleRate, amp = 0.5) {
    assert(activeProcessor && typeof activeProcessor.onaudioprocess === 'function', 'processor not attached');
    const totalFrames = Math.round(durationSec * sampleRate);
    const blockSize = 1024;
    let emitted = 0;
    while (emitted < totalFrames) {
      const n = Math.min(blockSize, totalFrames - emitted);
      const data = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        data[i] = amp * Math.sin(2 * Math.PI * freqHz * ((emitted + i) / sampleRate));
      }
      activeProcessor.onaudioprocess({
        inputBuffer: {
          sampleRate,
          getChannelData() { return data; }
        }
      });
      emitted += n;
    }
  }

  return {
    window: windowObj,
    posted,
    get enumerateCalls() { return enumerateCalls; },
    get audioCtxCreated() { return audioCtxCreated; },
    get getUserMediaCalls() { return getUserMediaCalls; },
    setRejectNextSwitch() { rejectNextGetUserMedia = true; },
    setInputs(next) { currentInputs = next; },
    decodeAllPCM16,
    emitSine,
  };
}

function dominantFreqHz(samples, start, len, sampleRate) {
  let zeroCrossings = 0;
  for (let i = start + 1; i < start + len; i++) {
    if ((samples[i - 1] < 0 && samples[i] >= 0) || (samples[i - 1] >= 0 && samples[i] < 0)) {
      zeroCrossings += 1;
    }
  }
  return (zeroCrossings / 2) / (len / sampleRate);
}

(async () => {
"""
        + test_body
        + r"""
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    )
    harness = harness.replace("__VOXT_JS__", repr(js_src))
    with tempfile.NamedTemporaryFile(
        "w", suffix=".js", delete=False, encoding="utf-8"
    ) as f:
        f.write(harness)
        js_path = f.name
    try:
        res = subprocess.run(
            ["node", js_path], capture_output=True, text=True, timeout=15
        )
        if res.returncode != 0:
            raise AssertionError(
                f"Node harness failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return res.stdout.strip()
    finally:
        Path(js_path).unlink(missing_ok=True)


class WebKitAudioCaptureJSTests(unittest.TestCase):
    def test_builtin_preference_not_hijacked_by_tesla_car_bt(self):
        run_node_harness(
            r"""
const h = makeHarness({
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
    { deviceId: 'tesla-id', kind: 'audioinput', label: 'Tesla Model 3 Hands-Free', rate: 16000 },
  ],
  onGetUserMedia(audio) {
    // Simulate iOS WebKit ignoring { ideal: builtin-id } and defaulting to Tesla HFP first.
    if (audio.deviceId && audio.deviceId.ideal === 'builtin-id') {
      return { label: 'Tesla Model 3 Hands-Free', rate: 16000 };
    }
    return null;
  }
});
await h.window.__voxtStart(false, true, 'builtin', 'iPhone Microphone');
const started = h.posted.find(m => m.type === 'started');
assert(started, 'expected started message');
assert.equal(started.micLabel, 'iPhone Microphone', `got hijacked mic: ${started.micLabel}`);
assert(
  h.getUserMediaCalls.some(c => c.audio && c.audio.deviceId && c.audio.deviceId.exact === 'builtin-id'),
  'expected exact fallback constraint for built-in mic'
);
"""
        )

    def test_auto_mode_picks_airpods_when_external_connected(self):
        run_node_harness(
            r"""
const h = makeHarness({
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
    { deviceId: 'airpods-id', kind: 'audioinput', label: 'AirPods Pro', rate: 24000 },
  ]
});
await h.window.__voxtStart(false, true, 'auto', '');
const started = h.posted.find(m => m.type === 'started');
assert(started, 'expected started message');
assert.equal(started.micLabel, 'AirPods Pro');
"""
        )

    def test_mid_recording_hotswap_16khz_to_48khz_preserves_samples_and_pitch(self):
        run_node_harness(
            r"""
const h = makeHarness({
  initialLabel: 'Tesla Model 3 Hands-Free',
  initialRate: 16000,
  inputs: [
    { deviceId: 'tesla-id', kind: 'audioinput', label: 'Tesla Model 3 Hands-Free', rate: 16000 },
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
  ]
});
await h.window.__voxtStart(false, true, 'external', 'Tesla Model 3 Hands-Free');
const ctxBefore = h.audioCtxCreated;
h.emitSine(440, 0.5, 16000, 0.5);

await h.window.__voxtSwitchInput('builtin', 'iPhone Microphone');
const switched = h.posted.find(m => m.type === 'switched');
assert(switched, 'expected switched message');
assert.equal(switched.micLabel, 'iPhone Microphone');
assert(h.audioCtxCreated > ctxBefore, 'expected fresh AudioContext on 16kHz -> 48kHz sample rate change');

h.emitSine(880, 0.5, 48000, 0.5);
h.window.__voxtStop();

const audioMsg = h.posted.find(m => m.type === 'audio');
assert(audioMsg, 'expected audio message');
const pcm = h.decodeAllPCM16();
assert(pcm.length >= 15200 && pcm.length <= 16800, `unexpected total samples: ${pcm.length}`);
assert(Math.abs(audioMsg.duration - 1.0) < 0.05, `unexpected duration: ${audioMsg.duration}`);

const f1 = dominantFreqHz(pcm, 1000, 6000, 16000);
const f2 = dominantFreqHz(pcm, pcm.length - 7000, 6000, 16000);
assert(Math.abs(f1 - 440) < 20, `first half freq mismatch: ${f1}`);
assert(Math.abs(f2 - 880) < 20, `second half freq mismatch: ${f2}`);
"""
        )

    def test_failed_switch_preserves_active_stream_and_audio(self):
        run_node_harness(
            r"""
const h = makeHarness({
  initialLabel: 'iPhone Microphone',
  initialRate: 48000,
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
    { deviceId: 'airpods-id', kind: 'audioinput', label: 'AirPods Pro', rate: 24000 },
  ]
});
await h.window.__voxtStart(false, true, 'builtin', 'iPhone Microphone');
h.emitSine(440, 0.25, 48000, 0.4);
h.setRejectNextSwitch();
await h.window.__voxtSwitchInput('external', 'AirPods Pro');
const swErr = h.posted.find(m => m.type === 'switch_error');
assert(swErr, 'expected switch_error');
h.emitSine(440, 0.25, 48000, 0.4);
h.window.__voxtStop();
const pcm = h.decodeAllPCM16();
assert(pcm.length >= 7400 && pcm.length <= 8600, `unexpected samples after failed switch: ${pcm.length}`);
"""
        )

    def test_auto_builtin_fast_path_skips_enumerate_devices(self):
        run_node_harness(
            r"""
const h = makeHarness({
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
  ]
});
await h.window.__voxtStart(false, false, 'auto', '');
const started = h.posted.find(m => m.type === 'started');
assert(started, 'expected started message');
assert.equal(h.enumerateCalls, 0, 'fast path must skip enumerateDevices IPC');
"""
        )

    def test_started_emits_structured_devices_when_external_connected(self):
        run_node_harness(
            r"""
const h = makeHarness({
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
    { deviceId: 'tesla-id', kind: 'audioinput', label: 'Tesla Model 3 Hands-Free', rate: 16000 },
  ]
});
await h.window.__voxtStart(false, true, 'auto', '');
const started = h.posted.find(m => m.type === 'started');
assert(started, 'expected started message');
assert(Array.isArray(started.devices), 'expected structured devices array on started');
assert.equal(started.devices.length, 2, `expected 2 devices, got ${JSON.stringify(started.devices)}`);
assert(started.devices.some(d => d.isBuiltIn && d.label === 'iPhone Microphone'), 'missing built-in entry');
assert(started.devices.some(d => !d.isBuiltIn && d.label === 'Tesla Model 3 Hands-Free'), 'missing external entry');
"""
        )

    def test_fast_path_falls_back_to_post_enumerate_if_external_mic_selected(self):
        run_node_harness(
            r"""
const h = makeHarness({
  initialLabel: 'Tesla Model 3 Hands-Free',
  initialRate: 16000,
  inputs: [
    { deviceId: 'builtin-id', kind: 'audioinput', label: 'iPhone Microphone', rate: 48000 },
    { deviceId: 'tesla-id', kind: 'audioinput', label: 'Tesla Model 3 Hands-Free', rate: 16000 },
  ]
});
await h.window.__voxtStart(false, false, 'auto', '');
// Allow non-blocking post-start promise to flush.
await new Promise(r => setTimeout(r, 20));
const started = h.posted.find(m => m.type === 'started');
assert(started, 'expected started message');
const inputsMsg = h.posted.find(m => m.type === 'inputs');
assert(inputsMsg && Array.isArray(inputsMsg.devices), 'expected post-start inputs message when external mic picked on fast path');
assert.equal(inputsMsg.devices.length, 2, `expected 2 devices, got ${JSON.stringify(inputsMsg.devices)}`);
"""
        )


if __name__ == "__main__":
    unittest.main()
