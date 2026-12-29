const COLUMNS = 9;
const TEXT = {
  en: {
    app: "Workbook", undo: "Undo", redo: "Redo", bold: "Bold", sum: "Σ Sum", filter: "Sort or filter", up: "Sort A to Z", down: "Sort Z to A",
    least: "Sort smallest to largest", most: "Sort largest to smallest", all: "Select all", none: "Clear", cancel: "Cancel", apply: "OK",
  },
  zh: {
    app: "表格", undo: "撤销", redo: "重做", bold: "加粗", sum: "Σ 求和", filter: "排序或筛选", up: "升序", down: "降序",
    least: "从小到大", most: "从大到小", all: "全选", none: "清空", cancel: "取消", apply: "确定",
  },
};
const find = id => document.getElementById(id);
const make = (tag, properties, ...children) => {
  const element = Object.assign(document.createElement(tag), properties);
  element.append(...children);
  return element;
};
const BOOK = BOOKS[new URLSearchParams(location.search).get("book")];
const T = TEXT[BOOK.lang];
const USED = BOOK.rows.length;
const ROWS = Math.max(26, USED + 4);
const letter = column => String.fromCharCode(65 + column);
const nameOf = (row, column) => letter(column) + (row + 1);

// id is the place a row had at the start, so a sorted row can still be compared with what it was.
let rows = Array.from({length: ROWS}, (_, i) => ({
  id: i,
  cells: Array.from({length: COLUMNS}, (_, column) => {
    const cell = BOOK.rows[i]?.[column] ?? "";
    return String(typeof cell === "function" ? cell(i + 1) : cell);
  }),
  bold: Array(COLUMNS).fill(i === 0 || (!!BOOK.total && i === USED - 1)),
}));
const START = structuredClone(rows);
let filters = {}, sorted = null;
let at = [0, 0], end = [0, 0], draft = null, tabbedFrom = null, menu = null;
const done = [], undone = [];

function number(text) {
  const plain = text.replace(/[$¥,，\s]/g, "");
  return plain !== "" && isFinite(plain) ? Number(plain) : null;
}

function result(row, column, asking = []) {
  const text = rows[row]?.cells[column] ?? "";
  if (!text.startsWith("=")) return number(text) ?? text;
  const here = nameOf(row, column);
  if (asking.includes(here)) return "#REF!";
  const place = name => [name.slice(1) - 1, name.charCodeAt(0) - 65];
  const amount = part => {
    const got = /^[A-Z]\d+$/.test(part) ? result(...place(part), [...asking, here]) : Number(part);
    return typeof got === "number" && isFinite(got) ? got : 0;
  };
  const spread = part => {
    const ends = part.match(/^([A-Z]\d+):([A-Z]\d+)$/);
    if (!ends) return [part];
    const [[top, left], [bottom, right]] = [place(ends[1]), place(ends[2])];
    const names = [];
    for (let i = top; i <= bottom; i++) for (let j = left; j <= right; j++) names.push(nameOf(i, j));
    return names;
  };
  const plain = text.slice(1).toUpperCase().replace(/[\s$]/g, "").replace(/：/g, ":").replace(/（/g, "(").replace(/）/g, ")")
    .replace(/SUM\(([^()]*)\)/g, (_, list) => `(${list.split(/[,，]/).flatMap(spread).reduce((sum, part) => sum + amount(part), 0)})`)
    .replace(/[A-Z]\d+/g, name => `(${amount(name)})`);
  if (!/^[\d.+\-*/()]+$/.test(plain)) return "#NAME?";
  try {
    return Math.round(Function(`return ${plain}`)() * 100) / 100;
  } catch {
    return "#ERROR!";
  }
}

function shown(row, column) {
  const got = result(row, column);
  if (typeof got !== "number") return got;
  const money = column === BOOK.money;
  return (money ? "$" : "") + got.toLocaleString("en-US", {minimumFractionDigits: money ? 2 : 0});
}

const passes = (row, i) => i === 0 || i >= USED || Object.entries(filters).every(([column, kept]) => kept.includes(row.cells[column]));

// Read by the benchmark; nothing on the page shows it.
function appState() {
  const changed = {}, values = {}, restyled = [];
  rows.forEach((row, i) => row.cells.forEach((text, column) => {
    const name = nameOf(row.id, column);
    if (text !== START[row.id].cells[column]) changed[name] = text;
    if (name in changed) values[name] = result(i, column);
    if (row.bold[column] !== START[row.id].bold[column]) restyled.push(name);
  }));
  return {
    changed, values, restyled, filters,
    visible: rows.filter((row, i) => i > 0 && row.cells.some(Boolean) && passes(row, i)).map(row => row.cells),
    selected: [nameOf(...at), nameOf(...end)],
    draft: draft === null || draft.trim() === rows[at[0]].cells[at[1]] ? null : draft,
    menu: menu && {column: menu.column, kept: [...menu.kept]},
  };
}

const corners = () => [
  [Math.min(at[0], end[0]), Math.min(at[1], end[1])],
  [Math.max(at[0], end[0]), Math.max(at[1], end[1])],
];

function draw() {
  const [[top, left], [bottom, right]] = corners();
  rows.forEach((row, i) => {
    const line = grid[i];
    line.element.hidden = !passes(row, i);
    line.element.classList.toggle("total", !!BOOK.total && row.id === USED - 1);
    line.head.classList.toggle("on", i >= top && i <= bottom);
    line.cells.forEach((cell, column) => {
      const text = shown(i, column);
      if (cell.firstChild.textContent !== text) cell.firstChild.textContent = text;
      cell.classList.toggle("number", typeof result(i, column) === "number");
      cell.classList.toggle("bold", row.bold[column]);
      const inside = i >= top && i <= bottom && column >= left && column <= right;
      cell.classList.toggle("picked", inside && (bottom > top || right > left));
    });
  });
  letters.forEach((head, column) => head.classList.toggle("on", column >= left && column <= right));
  mores.forEach((button, column) => {
    button.classList.toggle("on", column in filters || menu?.column === column);
    button.textContent = sorted?.column === column ? (sorted.falling ? "↓" : "↑") : "▾";
  });
  find("where").textContent = nameOf(...at);
  if (document.activeElement !== find("formula")) find("formula").value = draft ?? rows[at[0]].cells[at[1]];
  find("undo").disabled = !done.length;
  find("redo").disabled = !undone.length;
}

const copy = () => structuredClone({rows, filters, sorted});
function remember() {
  done.push(copy());
  undone.length = 0;
}

function travel(from, to) {
  drop();
  if (!from.length) return;
  to.push(copy());
  ({rows, filters, sorted} = from.pop());
  draw();
}

function put(row, column, text) {
  if (rows[row].cells[column] === text) return;
  remember();
  rows[row].cells[column] = text;
}

function drop() {
  draft = null;
  entry.value = "";
  entry.classList.remove("open");
}

function store() {
  if (draft !== null) put(...at, draft.trim());
  drop();
}

function select(row, column) {
  store();
  at = end = [row, column];
  const cell = grid[row].cells[column];
  if (entry.parentElement !== cell) cell.append(entry);
  entry.focus({preventScroll: true});
  cell.scrollIntoView({block: "nearest"});
  draw();
}

function edit(text) {
  end = at;
  draft = entry.value = text;
  entry.classList.add("open");
  entry.focus();
  draw();
}

function move(down, right) {
  let [row, column] = at;
  do row += down; while (down && row > 0 && row < ROWS && grid[row].element.hidden);
  column += right;
  if (row < 0 || row >= ROWS || column < 0 || column >= COLUMNS) select(...at);
  else select(row, column);
}

const MOVES = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]};
function pressed(event) {
  const {key, shiftKey} = event, command = event.ctrlKey || event.metaKey;
  const act = {z: () => travel(done, undone), y: () => travel(undone, done), b: embolden, a: () => draft !== null && entry.select()}[command && key.toLowerCase()];
  if (act) act();
  else if (key === "Enter") {
    const column = tabbedFrom ?? at[1];
    tabbedFrom = null;
    move(shiftKey ? -1 : 1, column - at[1]);
  } else if (key === "Tab") {
    tabbedFrom ??= at[1];
    move(0, shiftKey ? -1 : 1);
  } else if (key === "Escape") {
    drop();
    entry.focus();
    draw();
  } else if (draft !== null) return;
  else if (MOVES[key]) {
    tabbedFrom = null;
    move(...MOVES[key]);
  } else if (key === "Delete" || key === "Backspace") clear();
  else if (key === "F2") edit(rows[at[0]].cells[at[1]]);
  else return;
  event.preventDefault();
}

function eachPicked(change) {
  const [[top, left], [bottom, right]] = corners();
  for (let i = top; i <= bottom; i++) for (let j = left; j <= right; j++) change(rows[i], j);
  draw();
}

function clear() {
  remember();
  eachPicked((row, column) => { row.cells[column] = ""; });
}

function embolden() {
  const bold = !rows[at[0]].bold[at[1]];
  store();
  remember();
  eachPicked((row, column) => { row.bold[column] = bold; });
}

function sum() {
  const [[top, left], [bottom, right]] = corners();
  if (bottom > top && left === right) {
    const last = rows[bottom].cells[left] ? bottom : bottom - 1;
    put(last + 1, left, `=SUM(${nameOf(top, left)}:${nameOf(last, left)})`);
    select(last + 1, left);
  } else {
    const [row, column] = at;
    let first = row;
    while (first > 0 && typeof result(first - 1, column) === "number") first--;
    edit(first < row ? `=SUM(${nameOf(first, column)}:${nameOf(row - 1, column)})` : "=SUM()");
  }
}

function closeMenu() {
  menu = null;
  find("menu").hidden = true;
  draw();
}

function sortBy(column, falling) {
  remember();
  const keys = new Map(rows.map(row => [row, number(row.cells[column]) ?? row.cells[column]]));
  const order = (a, b) => (keys.get(a) < keys.get(b) ? -1 : keys.get(a) > keys.get(b) ? 1 : 0) * (falling ? -1 : 1);
  rows = [rows[0], ...rows.slice(1, USED).sort(order), ...rows.slice(USED)];
  sorted = {column, falling};
  closeMenu();
}

function openMenu(column, button) {
  store();
  const values = [...new Set(START.slice(1, USED).map(row => row.cells[column]))].sort();
  menu = {column, kept: new Set(filters[column] ?? values)};
  const numbers = number(values[0]) !== null;
  const boxes = values.map(value => {
    const box = make("input", {type: "checkbox", checked: menu.kept.has(value)});
    box.onchange = () => menu.kept[box.checked ? "add" : "delete"](value);
    return box;
  });
  const tick = checked => () => boxes.forEach(box => {
    box.checked = checked;
    box.onchange();
  });
  const apply = () => {
    remember();
    if (menu.kept.size === values.length) delete filters[column];
    else filters[column] = [...menu.kept];
    closeMenu();
  };
  find("menu").replaceChildren(
    make("button", {textContent: numbers ? T.least : T.up, onclick: () => sortBy(column, false)}),
    make("button", {textContent: numbers ? T.most : T.down, onclick: () => sortBy(column, true)}),
    make("div", {className: "pick"}, make("button", {textContent: T.all, onclick: tick(true)}), make("button", {textContent: T.none, onclick: tick(false)})),
    make("div", {className: "values"}, ...boxes.map((box, i) => make("label", {}, box, values[i]))),
    make("div", {className: "end"}, make("button", {textContent: T.cancel, onclick: closeMenu}), make("button", {className: "main", textContent: T.apply, onclick: apply})),
  );
  const place = button.getBoundingClientRect();
  Object.assign(find("menu").style, {position: "fixed", left: `${Math.max(8, place.right - 270)}px`, top: `${place.bottom + 4}px`});
  find("menu").hidden = false;
  draw();
}

const entry = make("input", {id: "at", autocomplete: "off", spellcheck: false});
entry.oninput = () => {
  if (draft === null) end = at;
  draft = entry.value;
  entry.classList.add("open");
  draw();
};
entry.onkeydown = pressed;

const widths = Array.from({length: COLUMNS}, (_, column) => BOOK.widths[column]);
const letters = widths.map((width, column) => {
  const head = make("th", {textContent: letter(column)});
  if (width) head.style.width = `${width}px`;
  return head;
});
const corner = make("th");
corner.style.width = "46px";
document.querySelector("thead").append(make("tr", {}, corner, ...letters));
const grid = rows.map((_, i) => {
  const head = make("th", {textContent: i + 1});
  const cells = widths.map(() => make("td", {}, make("span")));
  return {element: make("tr", {}, head, ...cells), head, cells};
});
document.querySelector("tbody").append(...grid.map(line => line.element));
const mores = BOOK.table ? BOOK.rows[0].map((name, column) => {
  const button = make("button", {className: "more"});
  button.setAttribute("aria-label", `${T.filter} ${name}`);
  button.onclick = () => (menu?.column === column ? closeMenu() : openMenu(column, button));
  grid[0].cells[column].append(button);
  return button;
}) : [];

function cellAt(target) {
  const cell = target.closest?.("td");
  const row = grid.findIndex(line => line.cells.includes(cell));
  return row < 0 ? null : [row, grid[row].cells.indexOf(cell)];
}

let dragging = false;
document.querySelector("tbody").addEventListener("mousedown", event => {
  const place = cellAt(event.target);
  if (!place || event.button || event.target.closest("button")) return;
  if (event.target === entry && draft !== null) return;
  event.preventDefault();
  tabbedFrom = null;
  if (event.shiftKey) {
    end = place;
    draw();
  } else {
    select(...place);
    dragging = true;
    if (event.detail === 2) edit(rows[place[0]].cells[place[1]]);
  }
});
document.addEventListener("mousemove", event => {
  const place = dragging && draft === null && event.buttons & 1 && cellAt(document.elementFromPoint(event.clientX, event.clientY) ?? document.body);
  if (!place || (place[0] === end[0] && place[1] === end[1])) return;
  end = place;
  draw();
});
document.addEventListener("mouseup", () => { dragging = false; });
document.addEventListener("mousedown", event => {
  if (menu && !event.target.closest("#menu, .more")) closeMenu();
});
document.addEventListener("keydown", event => {
  if (menu && event.key === "Escape") closeMenu();
  else if (document.activeElement === document.body && !menu) entry.focus({preventScroll: true});
});

const formula = find("formula");
formula.onfocus = () => {
  end = at;
  draft ??= rows[at[0]].cells[at[1]];
};
formula.oninput = () => {
  draft = entry.value = formula.value;
  entry.classList.add("open");
};
formula.onkeydown = pressed;
for (const button of document.querySelectorAll(".tools button")) button.onmousedown = event => event.preventDefault();
find("undo").onclick = () => travel(done, undone);
find("redo").onclick = () => travel(undone, done);
find("bold").onclick = embolden;
find("sum").onclick = sum;

document.documentElement.lang = BOOK.lang === "zh" ? "zh-CN" : "en";
document.title = document.querySelector(".name").textContent = BOOK.name;
for (const element of document.querySelectorAll("[data-text]")) element.textContent = T[element.dataset.text];
select(0, 0);
