const TEXT = {
  en: {
    app: "Documents", undo: "Undo", redo: "Redo", bold: "Bold", italic: "Italic", bullet: "• Bulleted list", open: "Find and replace", close: "Close",
    style: "Text style", text: "Text", title: "Title", heading: "Heading",
    find: "Find", with: "Replace with", one: "Replace", every: "Replace all",
    count: n => (n === 1 ? "1 match" : `${n} matches`), changed: n => `Replaced ${n}`,
  },
  zh: {
    app: "文档", undo: "撤销", redo: "重做", bold: "加粗", italic: "斜体", bullet: "• 项目列表", open: "查找和替换", close: "关闭",
    style: "文字样式", text: "正文", title: "大标题", heading: "小标题",
    find: "查找", with: "替换为", one: "替换", every: "全部替换",
    count: n => `找到 ${n} 处`, changed: n => `已替换 ${n} 处`,
  },
};
const DOCUMENTS = {
  concert: {
    lang: "en", name: "Untitled document",
    blocks: [
      ["title", "Spring concert at the library"],
      ["text", "The town choir sings on Saturday, May 23, in the main hall. Tickets are free, but please reply by May 20."],
      ["text", "Doors open at 6 PM and the music starts at 6:30."],
      ["text", "Program"],
      ["text", "Songs from the coast"],
      ["text", "Two pieces for piano"],
      ["text", "Community sing-along"],
      ["heading", "Contact"],
      ["text", "Questions? Write to concert@example.com or ask at the front desk."],
    ],
  },
  hike: {
    lang: "zh", name: "登山活动通知",
    blocks: [
      ["title", "秋季登山活动通知"],
      ["text", "各位同事：今年的登山活动定在下周三，请提前安排好手头的工作。"],
      ["heading", "集合"],
      ["text", "周三早上七点半在公司南门集合，八点准时发车，过时不候。"],
      ["heading", "行程"],
      ["text", "上午登山，中午在山顶餐厅吃饭，下午四点返回公司。"],
      ["text", "注意事项"],
      ["text", "请穿运动鞋，带一件外套，山上风大。"],
      ["text", "如果周三下雨，活动顺延一周，当天早上六点前通知大家。"],
      ["heading", "报名"],
      ["text", "想参加的同事请在这周之内告诉行政部的小吴。"],
    ],
  },
};
const find = id => document.getElementById(id);
const DOCUMENT = DOCUMENTS[new URLSearchParams(location.search).get("doc")];
const T = TEXT[DOCUMENT.lang];
const paper = find("paper");
const blocks = () => [...paper.children];
const done = [], undone = [];
let current = null, picked = [], from = null, typingIn = null;

function makeBlock(kind, html = "") {
  const block = document.createElement("div");
  block.className = "block";
  block.dataset.kind = kind;
  block.contentEditable = "true";
  block.spellcheck = false;
  block.innerHTML = html;
  return block;
}

function textNodes(block) {
  const walker = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  return nodes;
}

// The pieces of a block that are drawn unlike the rest of it, joined where they touch.
function marked(block, property) {
  const pieces = [], usual = getComputedStyle(block)[property];
  let open = false;
  for (const node of textNodes(block)) {
    const inside = getComputedStyle(node.parentElement)[property] !== usual;
    if (inside) pieces.push((open ? pieces.pop() : "") + plain(node.data));
    open = inside;
  }
  return pieces;
}

const plain = text => text.replace(/\u00a0/g, " ");
const read = () => blocks().map(block => ({
  kind: block.dataset.kind, text: plain(block.textContent).trim(), bold: marked(block, "fontWeight"), italic: marked(block, "fontStyle"),
}));

// Read by the benchmark; nothing on the page shows it.
function appState() {
  return {
    name: find("name").value, startName: DOCUMENT.name, blocks: read(), start: START, picked: picked.map(block => blocks().indexOf(block)),
    selection: String(getSelection()), panel: {open: !find("replace").hidden, old: find("old").value, new: find("new").value},
  };
}

const copy = () => blocks().map(block => [block.dataset.kind, block.innerHTML]);
function remember() {
  done.push(copy());
  undone.length = 0;
  typingIn = null;
  refresh();
}

function travel(source, to) {
  if (!source.length) return;
  to.push(copy());
  current = typingIn = null;
  pick([]);
  paper.replaceChildren(...source.pop().map(([kind, html]) => makeBlock(kind, html)));
  refresh();
  count();
}

function pick(chosen) {
  picked.forEach(block => block.classList.remove("picked"));
  picked = chosen;
  picked.forEach(block => block.classList.add("picked"));
}

function caret(block, atEnd) {
  block.focus();
  const range = document.createRange();
  range.selectNodeContents(block);
  range.collapse(!atEnd);
  getSelection().removeAllRanges();
  getSelection().addRange(range);
}

// Up and down also leave a block at its first or last line, as in a document that is one field.
function moveLine(block, down) {
  const height = () => getSelection().getRangeAt(0).getBoundingClientRect().top;
  const before = height(), next = down ? block.nextSibling : block.previousSibling;
  getSelection().modify("move", down ? "forward" : "backward", "line");
  if (next && Math.abs(height() - before) < 5) caret(next, !down);
}

const targets = () => (picked.length ? picked : current ? [current] : []);

function setKind(kind) {
  if (!targets().length) return;
  remember();
  for (const block of targets()) block.dataset.kind = kind;
  refresh();
}

function mark(command) {
  if (!targets().length) return;
  remember();
  if (!picked.length) document.execCommand(command);
  for (const block of picked) {
    block.focus();
    getSelection().selectAllChildren(block);
    document.execCommand(command);
    block.blur();
  }
  refresh();
}

function refresh() {
  const kinds = new Set(targets().map(block => block.dataset.kind));
  const kind = kinds.size === 1 ? [...kinds][0] : "text";
  find("style").value = kind === "bullet" ? "text" : kind;
  find("bullet").setAttribute("aria-pressed", kind === "bullet");
  for (const command of ["bold", "italic"]) find(command).setAttribute("aria-pressed", paper.contains(document.activeElement) && document.queryCommandState(command));
  find("undo").disabled = !done.length;
  find("redo").disabled = !undone.length;
}

// The caret's block is split in two; what stood after the caret moves on. At its start, the block stays as it is and moves down.
function split(block) {
  const kind = block.dataset.kind === "bullet" ? "bullet" : "text";
  if (block.textContent && atStart(block)) return block.before(makeBlock(kind));
  const range = getSelection().getRangeAt(0);
  range.deleteContents();
  const rest = document.createRange();
  rest.selectNodeContents(block);
  rest.setStart(range.endContainer, range.endOffset);
  const next = makeBlock(kind);
  next.append(rest.extractContents());
  block.after(next);
  caret(next, false);
}

function atStart(block) {
  const range = getSelection().getRangeAt(0).cloneRange();
  if (!range.collapsed) return false;
  range.setStart(block, 0);
  return !String(range);
}

function pressed(event) {
  const key = event.key, command = event.ctrlKey || event.metaKey, block = event.target.closest?.(".block");
  const act = command && {
    z: () => travel(done, undone), y: () => travel(undone, done), b: () => mark("bold"), i: () => mark("italic"),
    f: () => panel(true), h: () => panel(true),
  }[key.toLowerCase()];
  if (act && !event.target.matches("input")) act();
  else if (picked.length && !block && (key === "Backspace" || key === "Delete")) {
    remember();
    picked.forEach(one => one.remove());
    if (!paper.children.length) paper.append(makeBlock("text"));
    current = null;
    pick([]);
    refresh();
  } else if (key === "Escape") {
    pick([]);
    panel(false);
  } else if (block && key === "Enter" && !event.shiftKey) {
    remember();
    if (block.dataset.kind === "bullet" && !block.textContent) block.dataset.kind = "text";
    else split(block);
    refresh();
  } else if (block && key === "Backspace" && atStart(block) && (block.dataset.kind !== "text" || block.previousSibling)) {
    remember();
    const before = block.previousSibling;
    if (block.dataset.kind !== "text") block.dataset.kind = "text";
    else {
      caret(before, true);
      const {startContainer, startOffset} = getSelection().getRangeAt(0);
      before.append(...block.childNodes);
      block.remove();
      getSelection().collapse(startContainer, startOffset);
    }
    refresh();
  } else if (block && !command && !event.shiftKey && (key === "ArrowUp" || key === "ArrowDown")) moveLine(block, key === "ArrowDown");
  else return;
  event.preventDefault();
}

function panel(open) {
  find("replace").hidden = !open;
  if (open) find("old").focus();
  count();
}

function matches() {
  const old = find("old").value;
  return old ? blocks().flatMap(textNodes).reduce((sum, node) => sum + node.data.split(old).length - 1, 0) : 0;
}

function count(message) {
  find("found").textContent = message ?? (find("old").value ? T.count(matches()) : "");
  find("one").disabled = find("every").disabled = !matches();
}

function replace(limit) {
  const old = find("old").value, total = Math.min(limit, matches());
  if (!total) return;
  remember();
  let left = total;
  for (const node of blocks().flatMap(textNodes)) {
    const parts = node.data.split(old);
    let text = parts.shift();
    for (const part of parts) text += (left-- > 0 ? find("new").value : old) + part;
    if (text !== node.data) node.data = text;
  }
  count(T.changed(total));
}

paper.addEventListener("focusin", event => {
  current = event.target.closest(".block");
  refresh();
});
paper.addEventListener("beforeinput", event => {
  const block = event.target.closest(".block");
  if (event.inputType === "insertText" && event.data?.includes("\n")) {
    event.preventDefault();
    remember();
    getSelection().getRangeAt(0).deleteContents();
    event.data.replace(/\n+$/, "").split(/\n+/).forEach((line, i) => {
      if (i) split(document.activeElement);
      if (line) document.execCommand("insertText", false, line);
    });
    refresh();
  } else if (typingIn !== block) {
    remember();
    typingIn = block;
  }
});
paper.addEventListener("input", () => {
  refresh();
  count();
});
paper.addEventListener("paste", event => {
  event.preventDefault();
  document.execCommand("insertText", false, event.clipboardData.getData("text/plain").replace(/\s*\n\s*/g, " "));
});
paper.addEventListener("dragstart", event => event.preventDefault());
document.addEventListener("keydown", pressed);
document.addEventListener("selectionchange", refresh);

// Each block is a field of its own, so a drag over several of them picks whole blocks.
document.addEventListener("mousedown", event => {
  if (!event.target.closest(".tools")) pick([]);
  from = event.target.closest(".block");
  refresh();
});
document.addEventListener("mousemove", event => {
  if (!from || !(event.buttons & 1)) return;
  const over = document.elementFromPoint(event.clientX, event.clientY)?.closest(".block");
  if (!over) return;
  const all = blocks();
  const [first, last] = [all.indexOf(from), all.indexOf(over)].sort((a, b) => a - b);
  pick(first === last ? [] : all.slice(first, last + 1));
});
document.addEventListener("mouseup", () => {
  if (from && picked.length) {
    getSelection().removeAllRanges();
    document.activeElement.blur();
    refresh();
  }
  from = null;
});

for (const button of document.querySelectorAll(".tools button")) button.onmousedown = event => event.preventDefault();
find("undo").onclick = () => travel(done, undone);
find("redo").onclick = () => travel(undone, done);
find("style").onchange = () => setKind(find("style").value);
find("bold").onclick = () => mark("bold");
find("italic").onclick = () => mark("italic");
find("bullet").onclick = () => setKind(targets().every(block => block.dataset.kind === "bullet") ? "text" : "bullet");
find("open").onclick = () => panel(find("replace").hidden);
find("close").onclick = () => panel(false);
find("old").oninput = find("new").oninput = () => count();
find("one").onclick = () => replace(1);
find("every").onclick = () => replace(Infinity);

document.documentElement.lang = DOCUMENT.lang === "zh" ? "zh-CN" : "en";
document.title = T.app;
for (const element of document.querySelectorAll("[data-text]")) element.textContent = T[element.dataset.text];
find("close").setAttribute("aria-label", T.close);
find("style").setAttribute("aria-label", T.style);
find("style").append(...["text", "title", "heading"].map(kind => new Option(T[kind], kind)));
find("name").value = DOCUMENT.name;
paper.append(...DOCUMENT.blocks.map(([kind, text]) => {
  const block = makeBlock(kind);
  block.textContent = text;
  return block;
}));
const START = read();
refresh();
count();
