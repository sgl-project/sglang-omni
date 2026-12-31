import test from "node:test";
import assert from "node:assert/strict";

import { CameraControl, FrameFeed } from "../../../realtime/frontend/orb/camera.js";
import { currentCaptionWord, DuplexSession, heardTextEnd, playingTextEnd, registerPluginRenderer, sharedPrefixEnd } from "./session.js";

const PROGRESS = [
  { textEnd: 2, audioMs: 400 },
  { textEnd: 5, audioMs: 900 },
  { textEnd: 9, audioMs: 1500 },
];

test("the heard text is the largest text_end whose audio has played, stepwise", () => {
  assert.deepEqual(
    [0, 399, 400, 899, 900, 1499, 1500, 9000].map((playedMs) => heardTextEnd(PROGRESS, playedMs)),
    [0, 0, 2, 2, 5, 5, 9, 9],
  );
  let previous = 0;
  for (let playedMs = 0; playedMs <= 2000; playedMs += 10) {
    const end = heardTextEnd(PROGRESS, playedMs);
    assert.ok(end >= previous);
    previous = end;
  }
});

test("an endpoint-only caption advances only at the reported endpoint", () => {
  const { session } = openSession("One, two, three. Four five.", [
    { textEnd: 16, audioMs: 1000 }, { textEnd: 27, audioMs: 2000 },
  ]);
  assert.deepEqual([0, 500, 999, 1000, 1500, 2000].map(ms => {
    session.played("resp_0", ms, false);
    return session.captionParts("resp_0").heard;
  }), ["", "", "", "One, two, three.", "One, two, three.", "One, two, three. Four five."]);
});

test("the last played sample highlights a word even when chunk durations round up", () => {
  const rate = 24000;
  const chunks = Array(15).fill(320);
  const audioMs = chunks.reduce((ms, samples) => ms + samples * 1000 / rate, 0);
  const frames = chunks.reduce((total, samples) => total + samples, 0);
  const { session } = openSession("Hello", [{ textEnd: 5, audioMs }]);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  session.played("resp_0", (frames - 1) * 1000 / rate, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "", pending: "Hello" });
  session.played("resp_0", frames * 1000 / rate, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "Hello", pending: "" });
  assert.equal(session.heardEnd("resp_0"), 5);
});

test("underrun positions are reply-scoped and only recent events are retained", () => {
  const { session } = openSession();
  for (let playedMs = 0; playedMs < 101; playedMs++) session.underrun("resp_0", playedMs);
  assert.equal(session.playbackUnderrunCount, 101);
  assert.equal(session.playbackUnderruns.length, 100);
  assert.deepEqual(session.playbackUnderruns[0], { responseId: "resp_0", playedMs: 1 });
  assert.deepEqual(session.playbackUnderruns.at(-1), { responseId: "resp_0", playedMs: 100 });
});

test("a cut reply's caption stays where it stopped until the server reports what it kept", () => {
  const { session } = openSession("One, two, three.", [{ textEnd: 8, audioMs: 900 }]);
  session.played("resp_0", 900, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One, two", pending: ", three." });
  session.played("resp_0", 950, true);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One, two", pending: "" });
  session.handle({ type: "sglang.response.heard", response_id: "resp_0", item_id: "item_0", text_end: 3 });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One", pending: "" });
});

function openSession(text = "One, two, three.", progress = PROGRESS, { skipsScreenBlocks = false } = {}) {
  const sent = [];
  const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0 });
  session.handle({ type: "session.created", session: { id: "s" } });
  session.handle({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, supports_truncate: true, skips_screen_blocks: skipsScreenBlocks } } } });
  session.handle({ type: "response.created", response: { id: "resp_0" } });
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_0", delta: text });
  session.handle({ type: "response.output_audio.delta", response_id: "resp_0", item_id: "item_0", delta: "" });
  for (const point of progress) {
    session.handle({ type: "sglang.response.progress", response_id: "resp_0", item_id: "item_0", output_index: 0, content_index: 0, text_end: point.textEnd, audio_ms: point.audioMs });
  }
  return { session, sent };
}

test("a registered renderer draws sglang.output_chunk of its format and other formats are dropped", () => {
  const { session } = openSession();
  const drawn = [];
  registerPluginRenderer("image_asset", (event, owner) => drawn.push([event.payload.url, owner === session]));
  session.handle({ type: "sglang.output_chunk", response_id: "resp_0", modality: "image", format: "image_asset", t_start_ms: 0, duration_ms: 0, payload: { url: "a.png" } });
  session.handle({ type: "sglang.output_chunk", response_id: "resp_0", modality: "motion", format: "smplx_motion", t_start_ms: 0, duration_ms: 80, payload_b64: "cG9zZQ==" });
  assert.deepEqual(drawn, [["a.png", true]]);
  assert.equal(session.state, "ready");
});

test("the trace keeps the size of a plugin chunk's payload in place of the payload", () => {
  const { session } = openSession();
  const chunk = { type: "sglang.output_chunk", response_id: "resp_0", modality: "video", format: "jpeg_frame", t_start_ms: 80, duration_ms: 40 };
  session.handle({ ...chunk, payload_b64: "cGljdHVyZQ==" });
  assert.deepEqual(session.trace.at(-1).event, { ...chunk, payload_b64_length: 12 });
});

test("an interruption freezes the heard text where the truncate cuts the reply", () => {
  const { session, sent } = openSession();
  session.played("resp_0", 600, false);
  assert.equal(session.heardEnd("resp_0"), 2);
  session.played("resp_0", 950, true);
  assert.equal(session.heardEnd("resp_0"), 5);
  assert.deepEqual(sent.at(-1), { type: "conversation.item.truncate", event_id: sent.at(-1).event_id, item_id: "item_0", content_index: 0, audio_end_ms: 950 });
  session.played("resp_0", 1600, false);
  session.handle({ type: "sglang.response.progress", response_id: "resp_0", item_id: "item_0", text_end: 12, audio_ms: 1400 });
  assert.equal(session.heardEnd("resp_0"), 5);
  assert.equal(sent.filter((event) => event.type === "conversation.item.truncate").length, 1);
});

test("a reply played to its end sends no truncate and is heard in full", () => {
  const { session, sent } = openSession();
  session.played("resp_0", 2000, false);
  assert.equal(session.heardEnd("resp_0"), 9);
  assert.ok(sent.every((event) => event.type !== "conversation.item.truncate"));
});

test("a reply that ends cut keeps only its heard prefix, nothing when none of it played", () => {
  const { session } = openSession();
  session.played("resp_0", 950, true);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One, ", pending: "" });
  session.handle({ type: "response.done", response: { id: "resp_0", status: "cancelled" } });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One, ", pending: "" });

  const silent = openSession().session;
  silent.played("resp_0", 0, true);
  silent.handle({ type: "response.done", response: { id: "resp_0", status: "cancelled" } });
  assert.deepEqual(silent.captionParts("resp_0"), { heard: "", pending: "" });
});

test("a session sends only output_modalities unless instructions, turn detection or sglang settings are given", () => {
  const sent = [];
  const transport = (event) => sent.push(JSON.parse(JSON.stringify(event)));
  new DuplexSession({ transport, now: () => 0 }).handle({ type: "session.created", session: { id: "s" } });
  assert.deepEqual(sent.at(-1).session, { output_modalities: ["audio"] });
  new DuplexSession({ transport, now: () => 0, outputModalities: ["text"], instructions: "Answer briefly.", extension: { sampling: { temperature: 0.2 } }, turnDetection: { type: "server_vad", silence_duration_ms: 800 } }).handle({ type: "session.created", session: { id: "s" } });
  assert.deepEqual(sent.at(-1).session, {
    output_modalities: ["text"],
    instructions: "Answer briefly.",
    audio: { input: { turn_detection: { type: "server_vad", silence_duration_ms: 800 } } },
    sglang: { sampling: { temperature: 0.2 } },
  });
});

// The interrupted replies below come from a recorded session of the qwen3-asr-qwen3-tts-customvoice profile.
const STOCK_REPLY = "I cannot access live stock market data, but I can explain trading basics or discuss recent market trends.";
const MODEL_REPLY = "I’m Qwen, a large language model independently developed by Alibaba Group’s Tongyi Lab.";

function interrupt(session, playedMs) {
  session.played("resp_0", playedMs, true);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "cancelled" } });
}

// The characters of the cut reply the server's history kept, sent again whenever the cut moves.
function heard(session, textEnd) {
  session.handle({ type: "sglang.response.heard", response_id: "resp_0", item_id: "item_0", text_end: textEnd });
}

test("a reply cut before any progress does not show its unplayed text as heard", () => {
  const { session } = openSession(STOCK_REPLY, []);
  interrupt(session, 128);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "", pending: "" });
  heard(session, 1);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "I", pending: "" });
});

test("a reply cut inside its first sentence keeps the prefix the history kept", () => {
  const { session } = openSession(MODEL_REPLY, [{ textEnd: 87, audioMs: 6560 }]);
  interrupt(session, 2352);
  heard(session, 3);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "I’m", pending: "" });
});

test("a completed reply the player stops keeps the prefix the history kept", () => {
  const { session } = openSession(MODEL_REPLY, [{ textEnd: 87, audioMs: 6560 }]);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  session.played("resp_0", 2352, true);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "", pending: "" });
  heard(session, 3);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "I’m", pending: "" });
});

test("text_end counts code points, so a character outside the BMP is kept whole", () => {
  const { session } = openSession("A𠮷B", [{ textEnd: 2, audioMs: 400 }]);
  session.played("resp_0", 500, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "A𠮷", pending: "B" });
  interrupt(session, 500);
  heard(session, 3);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "A𠮷B", pending: "" });
});

test("late updates after a cut neither erase the heard text nor restore cancelled text", () => {
  const { session } = openSession(MODEL_REPLY, [{ textEnd: 87, audioMs: 6560 }]);
  interrupt(session, 2352);
  heard(session, 3);
  session.handle({ type: "sglang.response.progress", response_id: "resp_0", item_id: "item_0", text_end: 40, audio_ms: 3000 });
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_0", delta: " More." });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "I’m", pending: "" });
});

test("an audio caption waits for timing and reveals only what has played", () => {
  const { session } = openSession("One, two, three.", []);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "", pending: "One, two, three." });
  session.queued("resp_0", 2000);
  session.played("resp_0", 600, false);
  assert.equal(session.captionParts("resp_0").heard, "");
  session.handle({ type: "sglang.response.progress", response_id: "resp_0", text_end: 9, audio_ms: 500 });
  assert.equal(session.captionParts("resp_0").heard, "One, two,");
  session.handle({ type: "sglang.response.progress", response_id: "resp_0", text_end: 1, audio_ms: 800 });
  assert.equal(session.captionParts("resp_0").heard, "One, two,");
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  assert.equal(session.captionParts("resp_0").heard, "One, two,");
  session.played("resp_0", 2000, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One, two, three.", pending: "" });
});

test("completion after audio drains still reveals the untimed tail", () => {
  const { session } = openSession();
  session.queued("resp_0", 2000);
  session.played("resp_0", 2000, false);
  assert.equal(session.captionParts("resp_0").heard, "One, two,");
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  assert.equal(session.captionParts("resp_0").heard, "One, two, three.");
});

test("a text-only reply remains visible before any audio or timing", () => {
  const session = new DuplexSession({ outputModalities: ["text"], now: () => 0 });
  session.handle({ type: "response.created", response: { id: "resp_0" } });
  session.handle({ type: "response.output_text.delta", response_id: "resp_0", delta: "Text only." });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "Text only.", pending: "" });
});

test("a reply played to its end is heard to its last word, though its last point sits a rounding error past the played ms", () => {
  for (const text of ["北京今天晴，最高气温十五度。", "我最近在读 Dune，你读过吗？"]) {
    const length = [...text].length;
    // The server sums audio_ms chunk by chunk, so the last point can sit a rounding error past the player's count.
    const { session } = openSession(text, [{ textEnd: 6, audioMs: 900 }, { textEnd: length, audioMs: 2000.0000000000002 }]);
    session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
    session.played("resp_0", 2000, false);
    assert.deepEqual(session.captionParts("resp_0"), { heard: text, pending: "" });
    assert.equal(session.heardEnd("resp_0"), length);
  }
});

// The caption parts with each run of spaces left by a screen block read as one space.
function captionWords(session, responseId) {
  const { heard, pending } = session.captionParts(responseId);
  return { heard: heard.replace(/\s+/g, " ").trim(), pending: pending.replace(/\s+/g, " ").trim() };
}

test("a speech tool card is independent of its audio caption and playback offsets", () => {
  const { session } = openSession("Hello.", [{ textEnd: 6, audioMs: 500 }]);
  session.handle({ type: "sglang.response.screen", response_id: "resp_0", text: "Full details." });
  assert.deepEqual(session.screen, { text: "Full details.", earlier: false });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "", pending: "Hello." });
  session.played("resp_0", 500, false);
  assert.deepEqual(session.captionParts("resp_0"), { heard: "Hello.", pending: "" });
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  session.handle({ type: "sglang.response.screen", response_id: "resp_0", text: "Late." });
  assert.deepEqual(session.screen, { text: "Full details.", earlier: false });
  session.handle({ type: "response.created", response: { id: "resp_1" } });
  assert.deepEqual(session.screen, { text: "Full details.", earlier: true });
});

test("a completed reply still receives its last word boundary and its card after the next turn starts", () => {
  const { session } = openSession("One two", [{ textEnd: 3, audioMs: 300 }]);
  session.played("resp_0", 700, false);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  session.handle({ type: "response.created", response: { id: "resp_1" } });
  session.handle({ type: "sglang.response.progress", response_id: "resp_0", item_id: "item_0", text_end: 7, audio_ms: 700, aligned: true });
  assert.deepEqual(session.captionParts("resp_0"), { heard: "One two", pending: "" });
  session.handle({ type: "sglang.response.screen", response_id: "resp_0", item_id: "item_0", text: "Details." });
  assert.deepEqual(session.screen, { text: "Details.", earlier: true });
  session.handle({ type: "response.done", response: { id: "resp_1", status: "cancelled" } });
  session.handle({ type: "sglang.response.screen", response_id: "resp_1", item_id: "item_1", text: "Cancelled." });
  assert.deepEqual(session.screen, { text: "Details.", earlier: true });
});

test("a screen block stays out of the caption, heard or still to play, and the server's offsets still fit", () => {
  const text = "On screen. <screen>\nbrew install python\n</screen>\nThen run it.";
  const blockEnd = text.indexOf("Then");
  const { session } = openSession(text, [
    { textEnd: 10, audioMs: 500 },
    { textEnd: blockEnd, audioMs: 500 },
    { textEnd: text.length, audioMs: 1500 },
  ], { skipsScreenBlocks: true });
  session.played("resp_0", 500, false);
  assert.deepEqual(captionWords(session, "resp_0"), { heard: "On screen.", pending: "Then run it." });
  session.played("resp_0", 1500, false);
  assert.deepEqual(captionWords(session, "resp_0"), { heard: "On screen. Then run it.", pending: "" });
});

test("the caption waits for a tag still arriving instead of showing it", () => {
  const { session } = openSession("Look here <scr", [], { skipsScreenBlocks: true });
  assert.deepEqual(captionWords(session, "resp_0"), { heard: "", pending: "Look here" });
});

test("the screen shows a reply's blocks once a progress point past them has played, so it never runs ahead of the audio", () => {
  const { session } = openSession("Here. <screen>a</screen>", [{ textEnd: 24, audioMs: 400 }], { skipsScreenBlocks: true });
  session.played("resp_0", 400, false);
  assert.deepEqual(session.screen, { text: "a", earlier: false });
  // The text arrives before the first progress event and stays hidden until playback.
  const text = "Run this. <screen>lsof -i :8080</screen> Then check.";
  session.handle({ type: "response.created", response: { id: "resp_1" } });
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_1", delta: text });
  session.handle({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: "" });
  assert.deepEqual(session.screen, { text: "a", earlier: true });
  // The server sums audio_ms chunk by chunk, so the last point can sit a rounding error past the player's count.
  for (const [textEnd, audioMs] of [[9, 500], [text.length, 1500.0000000000002]]) {
    session.handle({ type: "sglang.response.progress", response_id: "resp_1", item_id: "item_1", output_index: 0, content_index: 0, text_end: textEnd, audio_ms: audioMs });
  }
  // The next span and screen block become visible at the confirmed endpoint.
  session.played("resp_1", 1400, false);
  assert.equal(session.captionParts("resp_1").heard, "Run this.");
  assert.deepEqual(session.screen, { text: "a", earlier: true });
  session.played("resp_1", 1500, false);
  assert.deepEqual(session.screen, { text: "lsof -i :8080", earlier: false });
});

test("a newer reply without a block leaves the earlier block on the screen marked as earlier, not as its own", () => {
  // A reply to a Node.js question that wrote no block showed the previous reply's prime-number function under it as if it were the answer.
  const first = "Here it is. <screen>def is_prime(n): ...</screen>";
  const { session } = openSession(first, [{ textEnd: first.length, audioMs: 900 }], { skipsScreenBlocks: true });
  session.played("resp_0", 900, false);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  const text = "Download the LTS installer from the official site.";
  session.handle({ type: "response.created", response: { id: "resp_1" } });
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_1", delta: text });
  session.handle({ type: "response.output_audio.delta", response_id: "resp_1", item_id: "item_1", delta: "" });
  session.handle({ type: "sglang.response.progress", response_id: "resp_1", item_id: "item_1", output_index: 0, content_index: 0, text_end: text.length, audio_ms: 2000 });
  session.played("resp_1", 2000, false);
  session.handle({ type: "response.done", response: { id: "resp_1", status: "completed" } });
  assert.deepEqual(session.screen, { text: "def is_prime(n): ...", earlier: true });
});

test("after a cut the screen shows the blocks in the prefix the server's history kept", () => {
  const text = "Run this. <screen>lsof -i :8080</screen> Then check.";
  const { session } = openSession(text, [{ textEnd: 9, audioMs: 500 }, { textEnd: text.length, audioMs: 1500 }], { skipsScreenBlocks: true });
  session.played("resp_0", 1500, true);
  assert.equal(session.screen.text, "lsof -i :8080");
  session.handle({ type: "sglang.response.heard", response_id: "resp_0", item_id: "item_0", output_index: 0, content_index: 0, text_end: 9 });
  assert.equal(session.screen.text, "");
});

test("a block shows once its closing tag has played or was kept, though the server reports a point at each of its lines", () => {
  // The block on its own lines from test_openai_speech_never_speaks_a_screen_block_but_counts_it_in_progress, which ends at 72.
  const text = "命令我放在屏幕上了。\n<screen>\nbrew install python@3.12\npython3 --version\n</screen>\n装好以后输入 python3 就能用。";
  const point = (textEnd) => ({ type: "sglang.response.progress", response_id: "resp_0", item_id: "item_0", output_index: 0, content_index: 0, text_end: textEnd, audio_ms: 100 });
  const { session } = openSession(text, [10, 19, 44].map((textEnd) => ({ textEnd, audioMs: 100 })), { skipsScreenBlocks: true });
  session.played("resp_0", 100, false);
  assert.equal(session.screen.text, "");
  session.handle(point(62));
  session.handle(point(72));
  assert.equal(session.screen.text, "brew install python@3.12\npython3 --version");
  const { session: cut } = openSession(text, [10, 19, 44, 62, 72].map((textEnd) => ({ textEnd, audioMs: 100 })), { skipsScreenBlocks: true });
  cut.played("resp_0", 100, true);
  cut.handle({ type: "sglang.response.heard", response_id: "resp_0", item_id: "item_0", output_index: 0, content_index: 0, text_end: 44 });
  assert.equal(cut.screen.text, "");
});

test("a block the reply left open shows once the completed reply's end has played", () => {
  const text = "The steps are on screen: <screen>1. Open Settings. 2. Tap Wi-Fi.";
  const { session } = openSession(text, [35, 50, 53, text.length].map((textEnd) => ({ textEnd, audioMs: 100 })), { skipsScreenBlocks: true });
  session.played("resp_0", 100, false);
  assert.equal(session.screen.text, "");
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  assert.equal(session.screen.text, "1. Open Settings. 2. Tap Wi-Fi.");
});

test("without skips_screen_blocks the caption shows a screen tag as the audio says it and the screen stays empty", () => {
  // AkazaAkane's case on #4235: a profile that speaks every word reads this reply whole.
  const text = "Wrap the page in a <screen> tag. Then reload it.";
  const { session } = openSession(text, [{ textEnd: 32, audioMs: 1000 }, { textEnd: text.length, audioMs: 2000 }]);
  session.played("resp_0", 2000, false);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  assert.deepEqual(session.captionParts("resp_0"), { heard: text, pending: "" });
  assert.equal(session.screen.text, "");
});

function openGranted(interaction) {
  const sent = [];
  const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0 });
  session.handle({ type: "session.created", session: { id: "s" } });
  session.handle({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, interaction } } } });
  return { session, cancels: () => sent.filter((event) => event.type === "response.cancel").length };
}

test("a local interrupt cancels the open reply of a turn-based server only", () => {
  const { session, cancels } = openGranted("turn_based");
  session.cancelReply();
  assert.equal(cancels(), 0);
  session.handle({ type: "response.created", response: { id: "resp_0" } });
  session.cancelReply();
  assert.equal(cancels(), 1);
  session.handle({ type: "response.done", response: { id: "resp_0", status: "cancelled" } });
  session.cancelReply();
  assert.equal(cancels(), 1);

  const native = openGranted("native");
  native.session.handle({ type: "response.created", response: { id: "resp_0" } });
  native.session.cancelReply();
  assert.equal(native.cancels(), 0);
});

const PARTIAL = "conversation.item.input_audio_transcription.delta";
const FINAL = "conversation.item.input_audio_transcription.completed";

// A granted turn-based session with a clock the test moves, and the user's turns as the server reports them.
function openConversation() {
  const clock = { ms: 0 };
  const heard = [];
  const session = new DuplexSession({ transport: () => {}, now: () => clock.ms, listeners: { userText: (itemId) => heard.push(itemId) } });
  session.handle({ type: "session.created", session: { id: "s" } });
  session.handle({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, interaction: "turn_based" } } } });
  const partial = (itemId, delta) => session.handle({ type: PARTIAL, item_id: itemId, content_index: 0, delta });
  const final = (itemId, transcript) => session.handle({ type: FINAL, item_id: itemId, content_index: 0, transcript });
  const reply = (id, ...deltas) => {
    session.handle({ type: "response.created", response: { id } });
    for (const delta of deltas) session.handle({ type: "response.output_audio_transcript.delta", response_id: id, delta });
  };
  const lines = () => session.lines.map((line) => `${line.role}: ${line.text}`);
  return { session, clock, heard, partial, final, reply, lines };
}

test("two hypotheses share their start in whole code points", () => {
  assert.equal(sharedPrefixEnd("", "hello"), 0);
  assert.equal(sharedPrefixEnd("hello wor", "hello world"), 9);
  assert.equal(sharedPrefixEnd("今天天汽", "今天天气很好"), 3);
  assert.equal(sharedPrefixEnd("so 😀", "so 😁"), 3);
  assert.equal(sharedPrefixEnd("same", "same"), 4);
});

test("a partial transcript replaces the one before it and the final one replaces them all", () => {
  const { session, heard, partial, final, lines } = openConversation();
  session.handle({ type: "input_audio_buffer.speech_started", item_id: "item_user_0", audio_start_ms: 0 });
  assert.equal(session.userCaption, null);
  partial("item_user_0", "What's the");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "", tail: "What's the", final: false });
  partial("item_user_0", "What's the whether");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "What's the", tail: " whether", final: false });
  partial("item_user_0", "What's the weather in");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "What's the w", tail: "eather in", final: false });
  assert.deepEqual(lines(), ["user: What's the weather in"]);
  final("item_user_0", "What's the weather in Paris?");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "What's the weather in Paris?", tail: "", final: true });
  partial("item_user_0", "late");
  assert.deepEqual(lines(), ["user: What's the weather in Paris?"]);
  assert.deepEqual(heard, ["item_user_0", "item_user_0", "item_user_0", "item_user_0"]);
});

test("final lines survive eviction from the live caption cache", () => {
  const { session, partial, final, lines } = openConversation();
  partial("first", "draft");
  final("first", "First.");
  for (let turn = 1; turn <= 20; turn++) final(String(turn), "Next.");
  assert.equal(session.userItems.has("first"), false);
  partial("first", "late");
  assert.equal(lines()[0], "user: First.");
  assert.equal(session.lines[0].final, true);
  assert.equal(session.userItems.has("first"), false);
});

test("a partial is shown without the punctuation its hypothesis ends with", () => {
  const { session, partial, final, lines } = openConversation();
  partial("item_user_0", "帮我把名。");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "", tail: "帮我把名", final: false });
  partial("item_user_0", "帮我把明天的meeting改。");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "帮我把", tail: "明天的meeting改", final: false });
  partial("item_user_0", "今天怎么样？适合。");
  assert.deepEqual(lines(), ["user: 今天怎么样？适合"]);
  partial("item_user_0", "Well, ");
  assert.equal(session.userCaption.tail, "Well");
  partial("item_user_1", "。");
  assert.deepEqual(lines(), ["user: Well"]);
  final("item_user_0", "帮我把明天的 meeting 改到 Friday。");
  assert.deepEqual(lines(), ["user: 帮我把明天的 meeting 改到 Friday。"]);
});

test("an utterance without words leaves no line, also when a partial had some", () => {
  const { session, partial, final, reply, lines } = openConversation();
  reply("resp_0", "Hello.");
  partial("item_user_0", "");
  assert.deepEqual(lines(), ["assistant: Hello."]);
  partial("item_user_0", "uh");
  assert.equal(session.userCaption.tail, "uh");
  final("item_user_0", "");
  assert.deepEqual(lines(), ["assistant: Hello."]);
  assert.equal(session.userCaption, null);
  final("item_user_1", "  ");
  assert.deepEqual(lines(), ["assistant: Hello."]);
});

test("a recognizer without partial transcripts shows each utterance once it is final", () => {
  const { session, final, reply, lines } = openConversation();
  final("item_user_0", "Hi there.");
  assert.deepEqual(session.userCaption, { id: "item_user_0", stable: "Hi there.", tail: "", final: true });
  reply("resp_0", "Hello!");
  assert.deepEqual(lines(), ["user: Hi there.", "assistant: Hello!"]);
});

test("the caption shows the user's words until a reply's text follows them, turn after turn", () => {
  const { session, partial, final, reply, lines } = openConversation();
  partial("item_user_0", "Tell me a");
  final("item_user_0", "Tell me a joke.");
  session.handle({ type: "response.created", response: { id: "resp_0" } });
  assert.equal(session.userCaption.stable, "Tell me a joke.");
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_0", delta: "Why did " });
  assert.equal(session.userCaption, null);
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_0", delta: "the chicken" });
  session.handle({ type: "response.done", response: { id: "resp_0", status: "completed" } });
  partial("item_user_1", "Another");
  assert.equal(session.userCaption.id, "item_user_1");
  final("item_user_1", "Another one.");
  reply("resp_1", "Sure.");
  assert.deepEqual(lines(), ["user: Tell me a joke.", "assistant: Why did the chicken", "user: Another one.", "assistant: Sure."]);
  assert.equal(session.userCaption, null);
});

test("words spoken over a reply follow it and its remaining text stays on its own line", () => {
  const { session, partial, final, reply, lines } = openConversation();
  final("item_user_0", "Count to ten.");
  reply("resp_0", "One, two, ");
  session.handle({ type: "input_audio_buffer.speech_started", item_id: "item_user_1", audio_start_ms: 4000 });
  partial("item_user_1", "Stop");
  session.handle({ type: "response.output_audio_transcript.delta", response_id: "resp_0", delta: "three" });
  assert.equal(session.userCaption.tail, "Stop");
  session.handle({ type: "response.done", response: { id: "resp_0", status: "cancelled" } });
  final("item_user_1", "Stop, please.");
  reply("resp_1", "Okay.");
  assert.deepEqual(lines(), ["user: Count to ten.", "assistant: One, two, three", "user: Stop, please.", "assistant: Okay."]);
});

test("an utterance that starts before the previous one is final keeps the two apart", () => {
  const { session, partial, final, lines } = openConversation();
  session.handle({ type: "input_audio_buffer.speech_started", item_id: "item_user_0", audio_start_ms: 0 });
  partial("item_user_0", "I was thinking");
  session.handle({ type: "input_audio_buffer.speech_stopped", item_id: "item_user_0", audio_end_ms: 900 });
  session.handle({ type: "input_audio_buffer.speech_started", item_id: "item_user_1", audio_start_ms: 1500 });
  final("item_user_0", "I was thinking.");
  partial("item_user_1", "maybe");
  assert.deepEqual(lines(), ["user: I was thinking.", "user: maybe"]);
  assert.deepEqual(session.userCaption, { id: "item_user_1", stable: "", tail: "maybe", final: false });
  final("item_user_1", "Maybe tomorrow.");
  assert.deepEqual(lines(), ["user: I was thinking.", "user: Maybe tomorrow."]);
  assert.equal(session.userItems.get("item_user_0").final, true);
});

test("the wait for an utterance's first words runs from the send of its first audio and lands in the trace", () => {
  const { session, clock, partial, final } = openConversation();
  // 80 ms packets sent at their own pace: the packet that starts at 160 ms leaves at 1160 ms.
  for (let index = 0; index < 5; index += 1) {
    clock.ms = 1000 + index * 80;
    session.pushInput(new Int16Array(1280));
  }
  clock.ms = 1500;
  session.handle({ type: "input_audio_buffer.speech_started", item_id: "item_user_0", audio_start_ms: 200 });
  clock.ms = 1900;
  partial("item_user_0", "");
  assert.equal(session.lastFirstTextMs, null);
  clock.ms = 2100;
  partial("item_user_0", "Hello");
  clock.ms = 2600;
  partial("item_user_0", "Hello there");
  final("item_user_0", "Hello there.");
  assert.equal(session.userItems.get("item_user_0").firstTextMs, 940);
  assert.equal(session.lastFirstTextMs, 940);
  const rows = JSON.parse(session.exportTrace()).trace.filter((row) => row.first_text_ms !== undefined);
  assert.deepEqual(rows.map((row) => [row.event.delta, row.first_text_ms]), [["Hello", 940]]);
  // A transcript whose utterance start the server never placed has no wait to report.
  final("item_user_1", "Bye.");
  assert.equal(session.userItems.get("item_user_1").firstTextMs, null);
  assert.equal(session.lastFirstTextMs, 940);
});

test("forced alignment waits for actual word boundaries after the span estimate", () => {
  const progress = [
    { textEnd: 10, audioMs: 720 },
    { textEnd: 3, audioMs: 510, aligned: true },
    { textEnd: 7, audioMs: 610, aligned: true },
    { textEnd: 10, audioMs: 710, aligned: true },
  ];
  assert.equal(playingTextEnd("One two go", progress, 500), 0);
  assert.equal(playingTextEnd("One two go", progress, 550), 3);
  assert.equal(playingTextEnd("One two go", progress, 609), 3);
  assert.equal(playingTextEnd("One two go", progress, 710), 10);
  assert.equal(playingTextEnd("One two go", [progress[0], progress[3]], 500), 0);
});


test("highlight sweeps through a Chinese word and holds across its short gap", () => {
  const { session } = openSession("😀今天开心。", []);
  const reply = session.reply("resp_0");
  for (const [text_start, text_end, audio_start_ms, audio_ms] of [
    [1, 2, 150, 250], [2, 3, 260, 360],
    [3, 4, 500, 550], [4, 5, 690, 800],
  ]) {
    session.handle({ type: "sglang.response.progress", response_id: "resp_0", aligned: true,
      text_start, text_end, audio_start_ms, audio_ms, span_text_end: 6 });
  }
  for (const [ms, expected] of [
    [1, null], [149, null], [150, { start: 2, end: 4, fill: 0 }],
    [200, { start: 2, end: 4, fill: 0.25 }],
    [250, { start: 2, end: 4, fill: 0.5 }],
    [255, { start: 2, end: 4, fill: 0.5 }],
    [260, { start: 2, end: 4, fill: 0.5 }],
    [310, { start: 2, end: 4, fill: 0.75 }], [360, null],
    [525, { start: 4, end: 5, fill: 0.5 }],
    [600, null], [690, { start: 5, end: 6, fill: 0 }],
  ]) {
    session.played("resp_0", ms, false);
    assert.deepEqual(currentCaptionWord(reply), expected);
    if (ms === 250) assert.equal(session.captionParts("resp_0").heard, "😀");
    if (ms === 360) assert.equal(session.captionParts("resp_0").heard, "😀今天");
  }
  session.played("resp_0", 730, true);
  assert.equal(currentCaptionWord(reply), null);
});

test("legacy or future anchors cannot guess a current word", () => {
  const reply = {
    text: "First. Later.", playedMs: 100,
    progress: [
      { textEnd: 6, audioMs: 500 },
      { textEnd: 6, audioMs: 400, aligned: true },
      { textStart: 7, textEnd: 12, audioStartMs: 700, audioMs: 900, aligned: true },
    ],
  };
  assert.equal(currentCaptionWord(reply), null);
  reply.playedMs = 700;
  assert.deepEqual(currentCaptionWord(reply), { start: 7, end: 12, fill: 0 });
});

test("an opening single character sweeps without flashing the next word", () => {
  const { session } = openSession("小兔子灰灰。", []);
  const reply = session.reply("resp_0");
  for (const [index, start, end] of [
    [0, 560, 800], [1, 800, 960], [2, 960, 1120], [3, 1120, 1280], [4, 1280, 1440],
  ]) {
    session.handle({ type: "sglang.response.progress", response_id: "resp_0", aligned: true,
      text_start: index, text_end: index + 1, audio_start_ms: start,
      audio_ms: end, span_text_end: 6 });
  }
  for (const [ms, expected] of [
    [559, null], [560, { start: 0, end: 1, fill: 0 }],
    [680, { start: 0, end: 1, fill: 0.5 }],
    [800, { start: 1, end: 3, fill: 0 }], [880, { start: 1, end: 3, fill: 0.25 }],
    [960, { start: 1, end: 3, fill: 0.5 }], [1040, { start: 1, end: 3, fill: 0.75 }],
    [1120, { start: 3, end: 5, fill: 0 }],
  ]) {
    session.played("resp_0", ms, false);
    assert.deepEqual(currentCaptionWord(reply), expected);
  }
});

function cameraSession(inputModalities) {
  const sent = [];
  const warnings = [];
  const session = new DuplexSession({ transport: (event) => sent.push(event), now: () => 0, listeners: { warning: (message) => warnings.push(message) } });
  session.handle({ type: "session.created", session: { id: "s" } });
  session.handle({ type: "session.updated", session: { sglang: { granted: { input_audio_format: { rate: 16000 }, native_unit_ms: 200, input_modalities: inputModalities, ...(inputModalities.includes("image") ? { input_image_format: { types: ["image/jpeg", "image/png"], max_bytes: 524288 } } : {}) } } } });
  return { session, warnings, frames: () => sent.filter((event) => event.type === "sglang.input_image.append"), settle: () => new Promise(setImmediate) };
}

test("a grant with image input sends one camera frame per unit on the media clock, drops a grab that finished after its unit or after its feed stopped, and keeps the JPEG out of the trace", async () => {
  const { session, frames, settle } = cameraSession(["audio", "image"]);
  session.frameFeed = new FrameFeed(async () => ({ base64: "/9j/", bytes: 3 }));
  for (let push = 0; push < 5; push += 1) {
    session.pushInput(new Int16Array(1280));
    await settle();
  }
  assert.deepEqual(frames().map((event) => [event.image, event.sglang.t_ms]), [["/9j/", 80], ["/9j/", 240], ["/9j/", 400]]);
  assert.equal(session.trace.find((row) => row.event.type === "sglang.input_image.append").event.image, "<3 bytes>");

  let finishGrab;
  session.frameFeed = new FrameFeed(() => new Promise((resolve) => { finishGrab = resolve; }));
  session.pushInput(new Int16Array(3200));
  await Promise.resolve();
  session.pushInput(new Int16Array(3200));
  finishGrab({ base64: "/9j/", bytes: 3 });
  await settle();
  assert.equal(frames().length, 3);
  const stopped = new FrameFeed(() => new Promise((resolve) => { finishGrab = resolve; }));
  session.frameFeed = stopped;
  session.pushInput(new Int16Array(1280));
  await Promise.resolve();
  stopped.stop();
  finishGrab({ base64: "/9j/", bytes: 3 });
  await settle();
  assert.equal(frames().length, 3);

  const blind = cameraSession(["audio"]);
  blind.session.frameFeed = new FrameFeed(async () => ({ base64: "/9j/", bytes: 3 }));
  blind.session.pushInput(new Int16Array(3200));
  await blind.settle();
  assert.equal(blind.session.image, null);
  assert.deepEqual(blind.frames(), []);
});

test("turning the camera off and on inside one unit sends no second frame for that unit", async () => {
  const { session, frames, settle } = cameraSession(["audio", "image"]);
  const camera = { active: false, async start() { this.active = true; }, stop() { this.active = false; }, grab: async () => ({ base64: "/9j/", bytes: 3 }) };
  const control = new CameraControl(camera, null);
  for (let restart = 0; restart < 2; restart += 1) {
    await control.start(session, () => true);
    session.pushInput(new Int16Array(1280));
    await settle();
    control.stop();
  }
  assert.deepEqual(frames().map((event) => event.sglang.t_ms), [80]);
});

test("a rejected camera frame raises no warning, while another error still does", async () => {
  const { session, warnings, frames, settle } = cameraSession(["audio", "image"]);
  session.frameFeed = new FrameFeed(async () => ({ base64: "/9j/", bytes: 3 }));
  session.pushInput(new Int16Array(1280));
  await settle();
  session.handle({ type: "error", error: { type: "invalid_request_error", code: "invalid_state", message: "frame unit already cut", event_id: frames()[0].event_id } });
  session.handle({ type: "error", error: { type: "invalid_request_error", code: "invalid_request", message: "bad append", event_id: "web-99" } });
  assert.deepEqual(warnings, ["invalid_request: bad append"]);
});
