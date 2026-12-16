// The local bridge supplies task snapshots even when the voice server disconnects.

const RETRY_MS = 3000;
const LEAVE_MS = 450;
// How long a task that starts is a card before it folds into a strip, and how long a result stays at least.
const CARD_MS = 5000;
const RESULT_MS = 8000;
// What a card says of an end that came without words.
const ENDED = { waiting: "Done", incomplete: "Not finished", failed: "It didn't work", stopped: "Stopped", refused: "It can't do this one" };

export const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

// Nothing is taken from under the pointer or the finger, nor while some of it is selected.
function held(row) {
  const selection = getSelection();
  return row.touched || (row.matches(":hover") && matchMedia("(hover: hover)").matches) || (!selection.isCollapsed && selection.containsNode(row, true));
}

export class Tasks {
  constructor({ list, template, show, markEarlier, warn }) {
    Object.assign(this, { list, template, show, markEarlier, warn });
    this.rows = new Map();
    this.stopping = new Set();
    this.snapshot = new Map();
    this.receivedAt = 0;
    this.live = null;
    this.connected = null;
  }

  open() {
    const events = new EventSource("/tasks/events");
    events.onmessage = ({ data }) => this.receive(JSON.parse(data));
    events.onerror = () => {
      this.live = false;
      for (const { row } of this.rows.values()) {
        const controls = row.querySelector(".task-controls");
        for (const button of controls.children) button.disabled = true;
        controls.requestKey = null;
      }
      // The browser reconnects a stream that broke, but gives up on one that was refused.
      if (events.readyState === EventSource.CLOSED) setTimeout(() => this.open(), RETRY_MS);
    };
  }

  get notice() {
    if (this.live === false) return "Task updates are unavailable. Tasks may still be running.";
    if (this.connected === false) return "The task helper is reconnecting. Tasks may still be running.";
    return "";
  }

  receive({ connected, tasks }) {
    const first = !this.receivedAt;
    Object.assign(this, { connected, live: true, receivedAt: performance.now() });
    const previous = this.snapshot;
    this.snapshot = new Map(tasks.map((task) => [task.id, task]));
    for (const task of tasks) {
      const end = task.state in ENDED;
      if (end) {
        this.stopping.delete(task.id);
        const last = previous.get(task.id);
        if (first || (last?.state === task.state && last.line === task.line && last.shown === task.shown)) continue;
      }
      const known = this.rows.get(task.id);
      if (!known || known.task.state in ENDED) this.moveOn();
      if (end && task.shown) this.show(task.shown, task);
      // Keep the same button under the pointer across progress updates.
      const row = known?.row || this.newRow(task.id);
      // A snapshot can still carry the last progress note from before a question.
      let progress = "";
      if (task.state === "working") progress = known && task.line === known.task.line ? known.progress : task.line;
      this.rows.set(task.id, { row, task, progress, since: known && !end ? known.since : this.receivedAt });
      this.fill(task.id);
    }
    let missing = false;
    for (const [id, entry] of this.rows) {
      if (this.snapshot.has(id)) continue;
      this.stopping.delete(id);
      if (entry.task.state in ENDED) entry.over = true;
      else {
        // A restarted helper can lose a running task without reporting its outcome.
        missing = true;
        this.leave(id);
      }
    }
    if (missing) this.warn("Task status lost. Check your work before retrying.");
    this.tick();
  }

  // The user speaks or another task starts: the results so far have been said.
  moveOn() {
    this.markEarlier();
    for (const entry of this.rows.values()) entry.over = entry.task.state in ENDED;
  }

  // A new conversation starts without the results of the one before.
  startOver() {
    for (const [id, { task }] of this.rows) if (task.state in ENDED) this.leave(id);
  }

  // A card fades, and what is around it closes up meanwhile.
  leave(id) {
    const row = this.rows.get(id)?.row;
    if (!row) return;
    this.rows.delete(id);
    row.inert = true;
    const duration = matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : LEAVE_MS;
    row.animate({ height: [`${row.offsetHeight}px`, "0px"], marginTop: "0px", paddingBlock: "0px", opacity: 0 }, { duration, easing: "ease" }).onfinish = () => row.remove();
  }

  async stop(id) {
    this.stopping.add(id);
    this.fill(id);
    const answer = await fetch(`/tasks/${encodeURIComponent(id)}/stop`, { method: "POST" }).catch(() => null);
    // A final snapshot can arrive before the HTTP response.
    if (answer?.ok || !this.stopping.delete(id)) return;
    if (this.snapshot.get(id)?.state === "stopping") return;
    this.fill(id);
    this.warn("Could not stop it. Try again.");
  }

  // Only a click can use the one-time key. Never include it in a URL or voice event.
  async act(task, action, button) {
    const current = () => {
      const controls = this.rows.get(task.id)?.row.querySelector(".task-controls");
      if (!this.live || !controls || this.snapshot.get(task.id)?.review?.key !== task.review?.key) return false;
      return Array.from(controls.children).includes(button);
    };
    if (!current()) return;
    const voice = action === "focus" || action === "detach";
    const path = voice ? "voice" : "decide";
    const headers = { "X-Task-Action": voice ? "1" : task.review.key };
    button.disabled = true;
    const answer = await fetch(`/tasks/${encodeURIComponent(task.id)}/${path}/${action}`, { method: "POST", headers }).catch(() => null);
    if (!current()) return;
    if (!answer?.ok) this.warn("Could not apply that action. Check the task and try again.");
    if (!answer?.ok || voice || action === "repeat") button.disabled = false;
  }

  newRow(id) {
    const row = this.template.content.firstElementChild.cloneNode(true);
    row.querySelector("button").addEventListener("click", () => this.stop(id));
    // :active ends when a press becomes a long one.
    for (const name of ["touchstart", "touchend", "touchcancel"]) row.addEventListener(name, (event) => { row.touched = event.targetTouches.length > 0; }, { passive: true });
    row.dataset.card = "";
    this.list.append(row);
    return row;
  }

  fill(id) {
    const current = this.rows.get(id);
    if (!current) return; // The task may have disappeared while a stop was in flight.
    const { row, task } = current;
    const stopping = task.state === "stopping" || this.stopping.has(task.id);
    const asking = task.state === "asking" && !stopping;
    const put = (part, text) => {
      const element = row.querySelector(part);
      if (element.textContent !== text) element.textContent = text;
    };
    put(".task-title", task.voice === "here" ? "Voice · " + task.title : task.title);
    put(".task-progress", stopping ? "" : current.progress);
    row.querySelector("button").disabled = stopping;
    const before = row.dataset.state;
    row.dataset.state = task.state in ENDED ? "ended" : stopping ? "stopping" : task.state;
    if (stopping || (before === "asking" && task.state === "working")) delete row.dataset.card;
    const ended = task.state in ENDED && (task.line || ENDED[task.state]);
    const line = asking ? task.question : ended || "DeepSeek is on it. It sees what we talked about and the files it opens.";
    const review = stopping ? null : task.review;
    const controls = row.querySelector(".task-controls");
    const key = JSON.stringify([review?.key, review?.ready, task.voice, stopping]);
    if (controls.requestKey !== key) {
      controls.requestKey = key;
      controls.replaceChildren();
      const add = (action, label, primary = false) => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = label;
        if (primary) button.className = "confirm";
        button.addEventListener("click", () => this.act(task, action, button));
        controls.append(button);
      };
      if (review) {
        if (task.state === "review") {
          if (review.ready) add("start", "Start", true);
          else add("repeat", "Read again");
        } else {
          add("deny", "Deny");
          if (review.ready) add("allow", "Allow once", true);
        }
      }
      if (!stopping && task.voice && task.state !== "review") {
        if (task.voice === "here") add("detach", "New task");
        else add("focus", "Talk to this task");
      }
    }
    const checking = task.state === "review" ? (review?.ready ? "Start this task?" : "Waiting for readback…") : `Allow ${review?.tool}?`;
    put(".task-line", stopping ? "Stopping…" : review ? checking : line);
    // Make invisible direction markers visible in command arguments.
    const request = (review?.prompt || "").replace(/[\p{Cf}\p{Cc}]/gu, (char) => char === "\n" ? char : "\\u{" + char.codePointAt(0).toString(16) + "}");
    put(".task-request", request);
    row.querySelector(".task-options").replaceChildren(...(asking ? task.options || [] : []).map((option) => {
      const item = document.createElement("li");
      item.textContent = option;
      return item;
    }));
  }

  // Called four times a second: the bridge only sends snapshots on changes, and the cards close in between.
  tick() {
    this.list.dataset.live = String(this.live);
    const now = performance.now();
    for (const [id, { row, task, since, over }] of this.rows) {
      if (this.live) row.querySelector("time").textContent = clock(task.seconds + (now - this.receivedAt) / 1000);
      if (held(row)) continue;
      if (now - since >= CARD_MS) delete row.dataset.card;
      if (over && now - since >= RESULT_MS) this.leave(id);
    }
  }
}
