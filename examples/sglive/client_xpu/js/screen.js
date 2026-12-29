// The live browser screen: draws the pictures of /xpu/screen and sends the user's own mouse and keyboard there.

import { Connection } from "./connection.js";

const BUTTON_NAMES = ["left", "middle", "right"];
const MARK_MS = 2000;
const WHEEL_LINE_PIXELS = 40;

export function modifiersOf(event) {
  return (event.altKey ? 1 : 0) | (event.ctrlKey ? 2 : 0) | (event.metaKey ? 4 : 0) | (event.shiftKey ? 8 : 0);
}

export function keyMessage(event, isDown) {
  const hasCommand = event.ctrlKey || event.metaKey || event.altKey;
  // AltGr counts as Ctrl+Alt on Windows, and what it types is text.
  const types = event.key.length === 1 && (!hasCommand || event.getModifierState?.("AltGraph"));
  const text = event.key === "Enter" ? "\r" : types ? event.key : "";
  return { type: "key", is_down: isDown, key: event.key, code: event.code, key_code: event.keyCode, modifiers: types ? modifiersOf(event) & 8 : modifiersOf(event), text: isDown ? text : "" };
}

export class Screen {
  constructor(elements, url, onPage, onNotice) {
    Object.assign(this, elements);
    this.onPage = onPage;
    this.onNotice = onNotice;
    this.marks = [];
    this.move = null;
    this.drawing = false;
    this.connection = new Connection(url, (event) => this.receive(event), (state) => this.showState(state));
    this.listen();
  }

  connect() { this.connection.connect(); }
  disconnect() { this.connection.disconnect(); }
  send(message) { return this.connection.send(message); }

  showState(state) {
    if (state === "online") return;
    this.list.hidden = true;
    this.placeholder.textContent = state === "offline" ? "Disconnected" : "Waiting for the screen";
    this.stage.style.visibility = "hidden";
    this.placeholder.hidden = false;
  }

  async receive(event) {
    if (event instanceof Blob) return this.draw(event);
    if (event.type === "page") this.onPage(event);
    if (event.type === "list") this.showList(event);
    if (event.type === "opening") this.onNotice("Opening…");
    if (event.type === "opened") this.onNotice(event.problem);
  }

  async draw(blob) {
    const picture = await createImageBitmap(blob);
    const { canvas } = this.context;
    if (canvas.width !== picture.width || canvas.height !== picture.height) {
      canvas.width = picture.width;
      canvas.height = picture.height;
    }
    this.context.drawImage(picture, 0, 0);
    picture.close();
    this.stage.style.visibility = "visible";
    this.placeholder.hidden = true;
  }

  // Where the pointer is, in the pixels of the 1280 x 800 page.
  point(event) {
    const box = this.input.getBoundingClientRect();
    const { width, height } = this.marksContext.canvas;
    const inside = (value, size) => Math.max(0, Math.min(size - 1, value));
    return { x: inside((event.clientX - box.left) * width / box.width, width), y: inside((event.clientY - box.top) * height / box.height, height) };
  }

  mouse(type, event, more = {}) {
    return this.send({ type, ...this.point(event), modifiers: modifiersOf(event), ...more });
  }

  flushMove() {
    if (this.move) this.send(this.move);
    this.move = null;
  }

  listen() {
    const { input } = this;
    input.addEventListener("pointermove", (event) => {
      const button = event.buttons & 1 ? "left" : event.buttons & 2 ? "right" : event.buttons & 4 ? "middle" : "none";
      const first = !this.move;
      this.move = { type: "move", ...this.point(event), modifiers: modifiersOf(event), button };
      // At most one position per displayed picture, always the newest.
      if (first) requestAnimationFrame(() => this.flushMove());
    });
    input.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      input.focus();
      input.setPointerCapture(event.pointerId);
      this.list.hidden = true;
      this.flushMove();
      const now = performance.now();
      const again = this.lastDown && now - this.lastDown.at < 500 && this.lastDown.button === event.button && Math.hypot(event.clientX - this.lastDown.x, event.clientY - this.lastDown.y) < 6;
      this.clicks = again ? this.clicks % 3 + 1 : 1;
      this.lastDown = { at: now, x: event.clientX, y: event.clientY, button: event.button };
      this.mouse("down", event, { button: BUTTON_NAMES[event.button] ?? "none", clicks: this.clicks });
    });
    input.addEventListener("pointerup", (event) => {
      this.flushMove();
      this.mouse("up", event, { button: BUTTON_NAMES[event.button] ?? "none", clicks: this.clicks ?? 1 });
    });
    input.addEventListener("contextmenu", (event) => event.preventDefault());
    input.addEventListener("wheel", (event) => {
      event.preventDefault();
      const scale = event.deltaMode === 0 ? 1 : WHEEL_LINE_PIXELS;
      this.mouse("wheel", event, { dx: event.deltaX * scale, dy: event.deltaY * scale });
    }, { passive: false });
    input.addEventListener("keydown", (event) => {
      // Pasting and text composed with an input method arrive as text below.
      if (event.isComposing || event.key === "Process" || event.key === "Dead" || (event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "v") return;
      event.preventDefault();
      event.stopPropagation();
      this.send(keyMessage(event, true));
    });
    input.addEventListener("keyup", (event) => { if (!event.isComposing) this.send(keyMessage(event, false)); });
    input.addEventListener("paste", (event) => {
      event.preventDefault();
      this.send({ type: "text", text: event.clipboardData.getData("text/plain") });
    });
    input.addEventListener("compositionend", (event) => {
      if (event.data) this.send({ type: "text", text: event.data });
      input.value = "";
    });
    this.list.addEventListener("click", () => this.choose());
    this.list.addEventListener("keydown", (event) => {
      event.stopPropagation();
      if (event.key === "Enter") this.choose();
      if (event.key === "Escape") this.closeList();
    });
  }

  showList({ left, top, width, height, options, selected }) {
    const page = this.marksContext.canvas;
    this.list.replaceChildren(...options.map(({ text, disabled }) => Object.assign(new Option(text), { disabled })));
    this.list.size = Math.max(2, Math.min(8, options.length));
    this.list.selectedIndex = selected;
    Object.assign(this.list.style, { left: `${left / page.width * 100}%`, top: `${(top + height) / page.height * 100}%`, minWidth: `${width / page.width * 100}%` });
    this.list.hidden = false;
    this.list.focus();
  }

  choose() {
    this.send({ type: "choose", index: this.list.selectedIndex });
    this.closeList();
  }

  closeList() {
    this.list.hidden = true;
    this.input.focus();
  }

  mark(x, y, label) {
    this.marks.push({ x, y, label, at: performance.now() });
    if (!this.drawing) this.drawMarks();
  }

  drawMarks() {
    const { marksContext: context } = this;
    const now = performance.now();
    context.clearRect(0, 0, context.canvas.width, context.canvas.height);
    this.marks = this.marks.filter((mark) => now - mark.at < MARK_MS);
    for (const { x, y, label, at } of this.marks) {
      const age = (now - at) / MARK_MS;
      context.globalAlpha = 1 - age;
      context.lineWidth = 4;
      context.strokeStyle = "#ff4040";
      context.beginPath();
      context.arc(x, y, 12 + age * 24, 0, 2 * Math.PI);
      context.stroke();
      context.font = "600 16px system-ui";
      context.fillStyle = "#d1242f";
      context.fillText(label, x + 18, y - 14);
    }
    context.globalAlpha = 1;
    this.drawing = this.marks.length > 0;
    if (this.drawing) requestAnimationFrame(() => this.drawMarks());
  }
}
