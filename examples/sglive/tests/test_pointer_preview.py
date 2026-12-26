"""Check the preview cursor against reported gateway pointer events."""

import shutil
import subprocess
from pathlib import Path

import pytest

CLIENT_HTML = Path(__file__).resolve().parent.parent / "client" / "index.html"

HARNESS_JS = r"""
const assert = require("assert").strict;
const fs = require("fs");
const vm = require("vm");
const elements = new Map();
const drawing = [];
let nextFrame, socket, now = 0;
function element(id) {
  if (!elements.has(id)) elements.set(id, {
    style: {}, dataset: {}, textContent: "", children: [],
    prepend(child) { this.children.unshift(child); },
    appendChild(child) { this.children.push(child); },
    getContext() {
      return {
        canvas: { width: 1280, height: 800 },
        clearRect() {}, beginPath() {}, closePath() {},
        moveTo(...position) { drawing.push(["tip", ...position]); },
        lineTo(...position) { drawing.push(["edge", ...position]); },
        fill() { drawing.push(["fill", this.fillStyle]); },
        stroke() { drawing.push(["stroke", this.strokeStyle]); },
      };
    },
  });
  return elements.get(id);
}
class FakeWebSocket {
  static OPEN = 1;
  constructor() { this.readyState = 1; socket = this; }
  send() {}
  close(code = 1000) { this.readyState = 3; this.onclose({ code }); }
}
const sandbox = {
  document: { documentElement: {}, getElementById: element, createElement: () => element(Symbol()), querySelectorAll: () => [] },
  navigator: { language: "zh-CN" },
  location: { host: "localhost:8900" },
  localStorage: {},
  WebSocket: FakeWebSocket,
  addEventListener() {},
  requestAnimationFrame(callback) { nextFrame = callback; },
  performance: { now: () => now },
};
const html = fs.readFileSync(process.argv[1], "utf8");
vm.runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1], sandbox);
const emit = event => socket.onmessage({ data: JSON.stringify(event) });
function paint() { drawing.length = 0; nextFrame(); }
function tip() { return drawing.find(command => command[0] === "tip")?.slice(1); }
function arrowHeight() { return drawing.find(command => command[0] === "edge")[2] - tip()[1]; }
function screenSize(width, height) {
  const screen = element("screen");
  screen.naturalWidth = width;
  screen.naturalHeight = height;
  screen.onload();
}
function started(action, px, px_end) { emit({ type: "action_started", action, px, px_end }); }
function completed(action, px, status = "succeeded", px_end) {
  emit({ type: "action", action, px, px_end, status, model_ms: 1, exec_ms: 1, summary: {} });
}
const click = { action: "click", element: "button" };
const doubleClick = { action: "double_click", element: "button" };
const scroll = { action: "scroll", direction: "down" };
const drag = { action: "drag", element: "window" };
socket.onopen();
paint();
assert.equal(tip(), undefined);
emit({ type: "session_state", connected: true, px: [100, 100] });
screenSize(1600, 1000);
paint();
assert.deepEqual(tip(), [100, 100]);
assert.deepEqual(drawing.find(command => command[0] === "fill"), ["fill", "#fff"]);
assert.deepEqual(drawing.find(command => command[0] === "stroke"), ["stroke", "#171717"]);
emit({ type: "task", text: "Click the button" });
started(click, [800, 500]);
completed(click, [800, 500]);
paint();
assert.deepEqual(tip(), [100, 100]);
assert.equal(arrowHeight(), 16);
now += 110;
paint();
assert.ok(tip()[0] > 100 && tip()[0] < 800);
assert.ok(tip()[1] > 100 && tip()[1] < 500);
now += 110;
paint();
assert.deepEqual(tip(), [800, 500]);
assert.ok(arrowHeight() < 16);
now += 120;
paint();
assert.equal(arrowHeight(), 16);
started(doubleClick, [800, 500]);
completed(doubleClick, [800, 500]);
paint();
assert.ok(arrowHeight() < 16);
now += 120;
paint();
assert.equal(arrowHeight(), 16);
now += 30;
paint();
assert.ok(arrowHeight() < 16);
now += 110;
paint();
assert.equal(arrowHeight(), 16);
started(scroll, [500, 300]);
completed(scroll, [500, 300]);
now += 220;
paint();
assert.deepEqual(tip(), [500, 300]);
assert.equal(arrowHeight(), 16);
started(drag, [500, 300], [600, 400]);
completed(drag, [500, 300], "succeeded", [600, 400]);
paint();
assert.deepEqual(tip(), [600, 400]);
assert.equal(arrowHeight(), 16);
started(click, [400, 200]);
completed(click, [420, 210], "failed");
paint();
assert.deepEqual(tip(), [420, 210]);
assert.equal(arrowHeight(), 16);
started({ action: "wait" }, null);
completed({ action: "wait" }, null);
emit({ type: "done", answer: "" });
paint();
assert.deepEqual(tip(), [420, 210]);
started(click, [100, 500]);
now += 40;
paint();
const interrupted = tip();
assert.ok(interrupted[0] < 420 && interrupted[0] > 100);
element("stop").onclick();
emit({ type: "stopped", reason: "button", summary: {} });
now += 220;
paint();
assert.deepEqual(tip(), interrupted);
started(click, [700, 400]);
now += 40;
paint();
const declined = tip();
emit({ type: "declined" });
now += 220;
paint();
assert.deepEqual(tip(), declined);
started(click, [1100, 700]);
now += 40;
paint();
const skipped = tip();
emit({ type: "action_feedback", status: "skipped" });
now += 220;
paint();
assert.deepEqual(tip(), skipped);
assert.equal(arrowHeight(), 16);
emit({ type: "frame", jpeg: "", tabs: ["Another window"], active: 0 });
screenSize(1600, 1000);
paint();
assert.deepEqual(tip(), skipped);
screenSize(1280, 800);
paint();
assert.equal(tip(), undefined);
started(click, [200, 300]);
paint();
assert.deepEqual(tip(), [200, 300]);
socket.close(4001);
paint();
assert.equal(tip(), undefined);
assert.equal(element("mic").disabled, true);
assert.ok(element("status").textContent.includes("另一个 SGLive 页面正在使用"));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required")
def test_pointer_preview() -> None:
    subprocess.run(
        ["node", "-e", HARNESS_JS, str(CLIENT_HTML)],
        check=True,
        capture_output=True,
        text=True,
    )
