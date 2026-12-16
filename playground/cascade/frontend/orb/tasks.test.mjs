import assert from "node:assert/strict";
import test from "node:test";

import { Tasks } from "./tasks.js";

const STARTED = "DeepSeek is on it. It sees what we talked about and the files it opens.";

const part = () => ({ textContent: "", dataset: {}, children: [], replaceChildren(...children) { this.children = children; }, append(child) { this.children.push(child); child.remove = () => this.children.splice(this.children.indexOf(child), 1); }, animate() { return this.fading = {}; }, matches() { return false; }, addEventListener(name, listener) { this[name] = listener; } });

function newRow() {
  const parts = {};
  return { ...part(), querySelector: (name) => (parts[name] ||= part()) };
}

// The task list with a stream the test feeds and a bridge that answers a stop with the given response.
function createTasks(stopAnswer) {
  const streams = [];
  const posts = [];
  const board = [];
  const earlier = [];
  const warnings = [];
  const timers = [];
  const selection = { isCollapsed: true, containsNode: () => true };
  let now = 1000;
  Object.assign(globalThis, {
    document: { createElement: part },
    EventSource: class { static CLOSED = 2; constructor(url) { this.url = url; streams.push(this); } },
    matchMedia: () => ({ matches: true }),
    getSelection: () => selection,
    performance: { now: () => now },
    fetch: async (url, options) => { posts.push(`${options.method} ${url}`); return stopAnswer; },
  });
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = (callback) => timers.push(callback);
  const list = part();
  const tasks = new Tasks({ list, template: { content: { firstElementChild: { cloneNode: newRow } } }, show: (text) => board.push(text), markEarlier: () => earlier.push(board.at(-1)), warn: (text) => warnings.push(text) });
  tasks.open();
  return {
    tasks, list, streams, posts, board, earlier, warnings, timers, selection,
    pass: (seconds) => { now += seconds * 1000; tasks.tick(); },
    restore: () => { globalThis.setTimeout = realSetTimeout; },
    push: (...states) => streams.at(-1).onmessage({ data: JSON.stringify({ connected: true, tasks: states.map((state, index) => ({ id: `t${index}`, title: "A task", line: "", seconds: 5, shown: "", question: "", options: [], ...state })) }) }),
    line: (index = 0) => list.children[index].querySelector(".task-line").textContent,
    progress: () => list.children[0].querySelector(".task-progress").textContent,
    button: (index = 0) => list.children[index].querySelector("button"),
  };
}

test("open tasks have a row each with a stop button, and one that has ended says its result once and fades away", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const old = { state: "waiting", line: "Old result" };
  page.push(old, { state: "working", line: "Reading files" }, { state: "working", line: "Writing tests" });
  assert.deepEqual([page.line(0), page.line(1)], [STARTED, STARTED]);
  const failed = { state: "failed", line: "No network" };
  page.push(old, failed, { state: "working", line: "Writing more" });
  const [ended, open] = page.list.children;
  assert.deepEqual([ended, open].map((row) => row.dataset.state), ["ended", "working"]);
  assert.equal(page.line(0), "No network");
  page.pass(60);
  assert.equal(ended.fading, undefined, "it stays until the user says something");
  page.tasks.moveOn();
  page.pass(0);
  ended.fading.onfinish();
  page.push(old, failed, { state: "working", line: "Writing more" });
  assert.deepEqual(page.list.children, [open]);
  page.push(old, { ...failed, state: "working" }, { state: "waiting" });
  assert.equal(page.line(0), "Done");
  assert.equal(page.list.children.length, 2, "a task that goes on has a row again");
});

test("a card folds and a result goes in their time, but never from under the user", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const isCard = (row) => "card" in row.dataset;
  page.push({ state: "working" });
  const [row] = page.list.children;
  page.pass(4);
  assert.ok(isCard(row));
  row.matches = (selector) => selector === ":hover";
  page.pass(60);
  assert.ok(isCard(row), "the pointer is on it");
  row.matches = () => false;
  row.touchstart({ targetTouches: [{}] });
  page.pass(60);
  assert.ok(isCard(row), "a finger is on it");
  row.touchend({ targetTouches: [] });
  page.pass(0);
  assert.ok(!isCard(row));

  const done = { state: "waiting", line: "Sorted" };
  page.push(done);
  page.push(done, { state: "working" });
  page.pass(7);
  assert.equal(row.fading, undefined, "another task has started, but it stays eight seconds");
  page.selection.isCollapsed = false;
  page.pass(60);
  assert.equal(row.fading, undefined, "some of it is selected");
  page.selection.isCollapsed = true;
  page.pass(0);
  assert.ok(row.fading);

  page.push(done, { state: "waiting", line: "Written" });
  const open = page.list.children.at(-1);
  page.tasks.startOver();
  assert.ok(open.fading, "a new conversation does not wait");
});

test("a question shows with its options in place of the progress", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  page.push({ state: "working", line: "Reading files", shown: "Private code" });
  page.pass(6);
  assert.equal(page.progress(), "Reading files");
  assert.deepEqual(page.board, []);
  page.push({ state: "asking", line: "Reading files", question: "Which one?", options: ["Left", "Right"] });
  assert.equal(page.line(), "Which one?");
  assert.equal(page.progress(), "");
  assert.deepEqual(page.list.children[0].querySelector(".task-options").children.map((item) => item.textContent), ["Left", "Right"]);
  page.push({ state: "working", line: "Reading files" });
  assert.equal(page.progress(), "", "an old note does not return after an answer");
  assert.ok(!("card" in page.list.children[0].dataset));
  assert.equal(page.list.children[0].querySelector(".task-options").children.length, 0);
  page.push({ state: "working", line: "Writing" });
  page.push({ state: "working", line: "Writing" });
  assert.equal(page.progress(), "Writing");
  page.push({ state: "working", line: "Writing more" });
  assert.equal(page.progress(), "Writing more");
});

test("stop shows at once and holds until the task has ended, and a stop that did not go through can be tried again", async (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  page.push({ state: "working", line: "Reading files" });
  const row = page.list.children[0];
  const stopped = page.button().click();
  assert.equal(page.line(), "Stopping…");
  assert.equal(page.progress(), "");
  await stopped;
  page.push({ state: "working", line: "Reading more" });
  assert.equal(page.line(), "Stopping…");
  assert.equal(page.list.children[0], row, "an update keeps the row under the pointer");
  assert.deepEqual(page.posts, ["POST /tasks/t0/stop"]);
  page.push({ state: "stopping", line: "Reading more" });
  assert.equal(page.line(), "Stopping…");
  page.push({ state: "stopped", line: "Stopped halfway" });
  page.push({ state: "working", line: "Going on" });
  assert.equal(row.dataset.state, "working");

  const unreachable = createTasks({ ok: false });
  unreachable.push({ state: "working", line: "Reading files" });
  await unreachable.button().click();
  assert.deepEqual(unreachable.list.children[0].dataset, { state: "working" }, "a strip again");
  assert.equal(unreachable.button().disabled, false);
  assert.equal(unreachable.warnings.length, 1);
});

test("simultaneous results keep the source of each output without changing its content", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const results = [];
  page.tasks.show = (text, task) => results.push([text, task?.id, task?.title]);
  const a = { id: "a", state: "working", title: "甲任务" };
  const b = { id: "b", state: "working", title: "乙任务" };
  page.push(a, b);
  const end = (task, shown) => ({ ...task, state: "waiting", line: "完成", shown });
  page.push(end(a, "内容 A"), end(b, "内容 B"));
  page.push(end(a, "内容 A"), end(b, "内容 B"));
  assert.deepEqual(results, [["内容 A", "a", "甲任务"], ["内容 B", "b", "乙任务"]]);
});

test("what a task made goes to the board once, whole", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const script = "```sh\necho hi\n```\n".repeat(500);
  page.push({ state: "working" });
  page.push({ state: "waiting", line: "Written", shown: script });
  page.push({ state: "waiting", line: "Written", shown: script });
  assert.deepEqual(page.board, [script]);
  page.push({ state: "waiting", line: "Written", shown: script }, { state: "working" });
  assert.equal(page.earlier.at(-1), script);
  assert.deepEqual(page.board, [script], "the earlier result stays available");
  page.push({ id: "t1", state: "working" });
  assert.equal(page.tasks.snapshot.has("t0"), false, "discard old snapshots when the bridge retires them");
});

test("what a task made before the page opened stays off the board", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const old = { state: "waiting", shown: "old" };
  page.push(old);
  page.push(old, { state: "waiting", shown: "new" });
  assert.deepEqual(page.board, ["new"]);
});

test("a bridge that is not there is said and tried again", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  assert.equal(page.tasks.notice, "");
  page.streams[0].readyState = EventSource.CLOSED;
  page.streams[0].onerror();
  assert.notEqual(page.tasks.notice, "");
  page.timers[0]();
  assert.equal(page.streams.length, 2);
  page.push();
  assert.equal(page.tasks.notice, "");
});

test("review waits for readback and binds approvals to the displayed task and request", async (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const review = { prompt: "Write the report", key: "k1", ready: false };
  page.push({ state: "review", review });
  const row = page.list.children[0];
  const controls = row.querySelector(".task-controls");
  assert.deepEqual(controls.children.map((button) => button.textContent), ["Read again"]);
  page.push({ state: "review", review: { ...review, ready: true } });
  assert.equal(controls.children[0].textContent, "Start");
  await controls.children[0].click();
  const prompt = '<script>hello</script>' + "x".repeat(1000);
  page.push({ state: "asking", voice: "here", review: { prompt, key: "k2", tool: "bash", ready: true } });
  assert.equal(row.querySelector(".task-request").textContent, prompt);
  assert.deepEqual(controls.children.map((button) => button.textContent), ["Deny", "Allow once", "New task"]);
  await controls.children[1].click();
  assert.deepEqual(page.posts, ["POST /tasks/t0/decide/start", "POST /tasks/t0/decide/allow"]);
  page.push({ state: "working", voice: "other" });
  assert.equal(controls.children[0].textContent, "Talk to this task");
  assert.equal(row.querySelector(".task-request").textContent, "");
});

test("a lost task stream suspends stale controls and clears orphaned stops", async (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  const review = { prompt: "Check the file", ready: true, key: "first" };
  page.push({ state: "review", review }, { state: "working" });
  const controls = page.list.children[0].querySelector(".task-controls");
  const old = controls.children[0];
  await page.button(1).click();
  page.streams[0].onerror();
  assert.equal(old.disabled, true);
  page.push({ state: "review", review: { ...review, key: "second" } });
  assert.equal(page.tasks.stopping.size, 0);
  assert.notEqual(controls.children[0], old);
  assert.equal(!!controls.children[0].disabled, false);
});

test("a stop failure arriving after the final snapshot does not contradict it", async (context) => {
  const page = createTasks({ ok: false });
  context.after(page.restore);
  page.push({ state: "working" });
  const pending = page.button().click();
  page.push({ state: "stopped" });
  await pending;
  assert.equal(page.line(), "Stopped");
  page.push({ state: "working", id: "another" });
  const second = page.button(1).click();
  page.push({ state: "stopping", id: "another" });
  await second;
  assert.equal(page.line(1), "Stopping…");
  assert.deepEqual(page.warnings, []);
});

test("a response for an obsolete review does not disturb its replacement", async (context) => {
  const page = createTasks({ ok: false });
  context.after(page.restore);
  const review = { prompt: "Make notes", ready: true, key: "old" };
  page.push({ state: "review", review });
  const controls = page.list.children[0].querySelector(".task-controls");
  const pending = controls.children[0].click();
  page.push({ state: "review", review: { ...review, key: "new" } });
  await pending;
  assert.deepEqual(page.warnings, []);
  assert.equal(!!controls.children[0].disabled, false);
});

test("a stream outage does not imply a stop, and a lost active task needs a check before retry", async (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  page.push({ state: "working" }, { state: "working" });
  await page.button().click();
  page.streams[0].onerror();
  assert.match(page.tasks.notice, /may still be running/);
  page.tasks.receive({ connected: false, tasks: [...page.tasks.snapshot.values()] });
  assert.match(page.tasks.notice, /reconnecting/);
  assert.equal(page.warnings.length, 0);
  page.streams[0].onerror();
  page.push();
  assert.equal(page.tasks.notice, "");
  assert.equal(page.warnings.length, 1);
  assert.match(page.warnings[0], /before retrying/);
  page.push();
  assert.equal(page.warnings.length, 1);
});

test("a confirmed result after a stream outage needs no missing-task warning", (context) => {
  const page = createTasks({ ok: true });
  context.after(page.restore);
  page.push({ state: "working" });
  page.streams[0].onerror();
  page.push({ state: "waiting", line: "Saved" });
  assert.equal(page.line(), "Saved");
  page.push();
  assert.deepEqual(page.warnings, []);
});
